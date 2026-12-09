"""Who may use the model relay, and where their calls may go
(docs/agent-without-litellm-plan.md §3.5).

Flight Deck sends the relay a snapshot of its agents with ``PUT
/control/snapshot``, which takes only the control token Flight Deck alone
holds. The snapshot lives in the relay's memory only. A relay that has none yet
(it just started) answers 503 until Flight Deck sends it, and the agent's
stand-in waits for that::

    {"version": "…",
     "secret_sha256": "<sha-256 of the deck's agent secret>",
     "agents": {"<sha-256 of an agent's web token>": {
         "slug": "…", "owner": "…",
         "endpoints": null | [["provider", "endpoint"], …]}}}

* **Who:** a call carries the agent's own web token in ``X-Agent-Auth``, and it
  must be one in the snapshot. An ``X-Agent-Secret`` it carries must be the
  deck's. This is ``flight_deck/agent_identity.py``'s rule; the relay listens
  on loopback only.
* **Where:** ``endpoints`` null lets the agent's calls go to any endpoint: a
  process agent on the deck's own host reaches any endpoint by itself anyway.
  A list holds them to those (provider, endpoint) pairs, compared as
  ``flight_deck/endpoints.endpoint_of`` spells them, "" being the provider's
  own. That is a served user's process: its sandbox lets it reach the relay, so
  the relay keeps it to its template's models, as the sandbox did.

Tokens and the secret are kept as SHA-256 hashes only.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from captain_claw.flight_deck.endpoints import endpoint_of


def token_hash(token: str) -> str:
    return hashlib.sha256(str(token or "").strip().encode()).hexdigest()


@dataclass(frozen=True)
class Caller:
    slug: str
    owner: str
    # None: any endpoint; else the (provider, endpoint) pairs it may call.
    endpoints: frozenset[tuple[str, str]] | None


class Refused(Exception):  # noqa: N818 — a refusal, not an error of the relay
    """A call the relay doesn't run: its HTTP status and the error's type."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.message = message


NOT_READY = "RelayNotReady"
UNKNOWN_AGENT = "RelayUnknownAgent"
TARGET_REFUSED = "RelayTargetRefused"


def call_endpoint(kwargs: Mapping[str, Any]) -> tuple[str, str]:
    """Where a LiteLLM call goes: its provider (the model's prefix, or
    ``custom_llm_provider``) and the endpoint LiteLLM uses, as ``endpoint_of``
    spells them. ``completion`` takes ``base_url`` over ``api_base``
    (litellm/main.py); the other calls take only ``api_base``, and the relay
    takes ``base_url`` out of them (``server.SIDE_CALLS``)."""
    provider = str(kwargs.get("custom_llm_provider") or "").strip()
    if not provider:
        model = str(kwargs.get("model") or "")
        provider = model.split("/", 1)[0] if "/" in model else model
    base = kwargs.get("base_url")
    if base is None:
        base = kwargs.get("api_base")
    return endpoint_of(provider, str(base or ""))


def _endpoints(raw: Any) -> frozenset[tuple[str, str]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("endpoints must be null or a list")
    out = set()
    for pair in raw:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
            raise ValueError("each endpoint is [provider, endpoint]")
        out.add(endpoint_of(str(pair[0] or ""), str(pair[1] or "")))
    return frozenset(out)


class Access:
    def __init__(self) -> None:
        self.version = ""
        self._secret = ""
        self._agents: dict[str, Caller] = {}

    @property
    def ready(self) -> bool:
        return bool(self.version)

    def __len__(self) -> int:
        return len(self._agents)

    def load(self, snapshot: Any) -> None:
        """Replace the snapshot; a bad one changes nothing (ValueError)."""
        if not isinstance(snapshot, dict):
            raise ValueError("the snapshot must be an object")
        version = str(snapshot.get("version") or "").strip()
        agents_raw = snapshot.get("agents")
        if not version or not isinstance(agents_raw, dict):
            raise ValueError("the snapshot needs a version and its agents")
        agents: dict[str, Caller] = {}
        for digest, info in agents_raw.items():
            if not isinstance(info, dict) or len(str(digest)) != 64:
                raise ValueError("each agent is keyed by its token's SHA-256")
            agents[str(digest).lower()] = Caller(
                slug=str(info.get("slug") or "")[:120], owner=str(info.get("owner") or "")[:120],
                endpoints=_endpoints(info.get("endpoints")))
        self._secret = str(snapshot.get("secret_sha256") or "").strip().lower()
        self._agents = agents
        self.version = version

    def caller(self, headers: Mapping[str, str]) -> Caller:
        """The agent making this call, or :class:`Refused`."""
        if not self.ready:
            raise Refused(503, NOT_READY, "The model relay is waiting for Flight Deck's list of agents")
        secret = str(headers.get("x-agent-secret") or "").strip()
        if secret and self._secret and not hmac.compare_digest(token_hash(secret), self._secret):
            raise Refused(403, UNKNOWN_AGENT, "Model relay: not this deck's agent secret")
        token = str(headers.get("x-agent-auth") or "").strip()
        found = self._agents.get(token_hash(token)) if token else None
        if found is None:
            raise Refused(403, UNKNOWN_AGENT,
                          "Model relay: this agent isn't one Flight Deck started (no known X-Agent-Auth)")
        return found

    @staticmethod
    def check_target(caller: Caller, kwargs: Mapping[str, Any]) -> None:
        """:class:`Refused` when *caller* may not send this call where it goes."""
        if caller.endpoints is None:
            return
        provider, endpoint = call_endpoint(kwargs)
        if (provider, endpoint) not in caller.endpoints:
            where = endpoint or f"{provider or '?'}'s own endpoint"
            raise Refused(403, TARGET_REFUSED,
                          f"Model relay: {where} isn't one of this agent's model endpoints")
