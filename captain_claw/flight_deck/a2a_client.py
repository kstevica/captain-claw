"""Flight Deck as an A2A client: it reads another agent's card and calls it.

Used by ``a2a_remotes`` (the agents an owner added, and the ``a2a`` tool's
routes). Speaks JSON-RPC in whichever generation the card offers, v1.0
first (``a2a_wire.endpoint_of``). Every address — the card's, any redirect,
the endpoint the card names — must be a public https one, as webhooks must
(``agent_link_http.address_problem``; plain and private addresses too with
``FD_LINK_PRIVATE_ADDRESSES=1``).

A send never holds a connection open for a whole task: it asks to be
answered at once (``returnImmediately``, v0.3's ``blocking: false``) and
then asks after the task until it ends or the caller's wait runs out.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from captain_claw.flight_deck import a2a_wire as w
from captain_claw.logging import get_logger

log = get_logger(__name__)

transport: httpx.AsyncBaseTransport | None = None     # tests swap in a MockTransport

CARD_MAX_BYTES = 512 * 1024
RESPONSE_MAX_BYTES = 40 * 1024 * 1024
MAX_REDIRECTS = 3
CALL_TIMEOUT_S = 60.0
POLL_S = 1.5
USER_AGENT = "Captain-A2A/1.0"


class A2AClientError(Exception):
    """Something to tell the owner or the agent, in plain words."""


async def _address_ok(url: str) -> None:
    from captain_claw.flight_deck.agent_link_http import address_problem

    problem = await address_problem(url)
    if problem:
        raise A2AClientError(problem)


def _client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport, timeout=timeout, follow_redirects=False,
                             headers={"User-Agent": USER_AGENT})


def auth_headers(remote: dict, key: str) -> dict:
    """The header the owner's key goes in: a bearer token, or the API-key
    header they named."""
    if not key:
        return {}
    header = str(remote.get("key_header") or "").strip()
    return {header: key} if header else {"Authorization": f"Bearer {key}"}


def card_candidates(url: str) -> list[str]:
    """Where a card may be, for what the owner pasted: the address itself
    when it names a .json file, else its well-known places."""
    url = url.strip()
    path = urlsplit(url).path
    if path.endswith(".json"):
        return [url]
    base = url.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    return [base + w.CARD_PATH, base + w.LEGACY_CARD_PATH]


async def _get(client: httpx.AsyncClient, url: str, headers: dict) -> httpx.Response:
    for _ in range(MAX_REDIRECTS + 1):
        await _address_ok(url)
        resp = await client.get(url, headers={"Accept": "application/json", **headers})
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            url = urljoin(url, resp.headers["location"])
            continue
        return resp
    raise A2AClientError("The card's address redirects too many times.")


async def fetch_card(url: str, headers: dict | None = None) -> tuple[dict, str, w.Endpoint]:
    """``(card, the address it was found at, where to call)``; A2AClientError
    with the reason otherwise."""
    if not url.strip():
        raise A2AClientError("Give the agent's card address.")
    last = ""
    async with _client(20.0) as client:
        for candidate in card_candidates(url):
            try:
                resp = await _get(client, candidate, headers or {})
            except httpx.HTTPError as exc:
                raise A2AClientError(f"Couldn't reach {urlsplit(candidate).hostname} ({type(exc).__name__}).") from None
            if resp.status_code in (401, 403):
                raise A2AClientError(f"The card needs a key (HTTP {resp.status_code}). Add the key, then try again.")
            if resp.status_code != 200:
                last = f"No Agent Card at {candidate} (HTTP {resp.status_code})."
                continue
            if len(resp.content) > CARD_MAX_BYTES:
                raise A2AClientError("That card is too large to be an Agent Card.")
            try:
                card = resp.json()
            except ValueError:
                last = f"{candidate} isn't JSON."
                continue
            if not isinstance(card, dict) or not card.get("name"):
                last = f"{candidate} isn't an Agent Card (it has no name)."
                continue
            try:
                endpoint = w.endpoint_of(card)
            except ValueError as exc:
                raise A2AClientError(str(exc)) from None
            await _address_ok(endpoint.url)
            return card, candidate, endpoint
    raise A2AClientError(last or "No Agent Card there.")


# ── Calls ─────────────────────────────────────────────────────────────────


def _params(method: str, params: dict, version: str) -> dict:
    """A v1.0 request's params, as the endpoint's version wants them."""
    if version == w.V1 or method != "SendMessage":
        return params
    out = dict(params)
    out["message"] = w.legacy_message(params["message"])
    conf = dict(params.get("configuration") or {})
    if "returnImmediately" in conf:
        conf["blocking"] = not conf.pop("returnImmediately")
    out["configuration"] = conf
    return out


async def call(endpoint: w.Endpoint, method: str, params: dict, headers: dict,
               timeout: float = CALL_TIMEOUT_S) -> Any:
    """One JSON-RPC call (``method`` named as v1.0 names it); its result.
    A2AClientError carries the agent's own error message."""
    await _address_ok(endpoint.url)
    name = method if endpoint.version == w.V1 else w.METHOD_V03_OF[method]
    body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": name,
            "params": _params(method, params, endpoint.version)}
    async with _client(timeout) as client:
        try:
            resp = await client.post(endpoint.url, json=body, headers={
                "Accept": "application/json", w.VERSION_HEADER: endpoint.version, **headers})
        except httpx.TimeoutException:
            raise A2AClientError("The agent didn't answer in time.") from None
        except httpx.HTTPError as exc:
            raise A2AClientError(f"Couldn't reach the agent ({type(exc).__name__}).") from None
    if resp.status_code in (401, 403):
        raise A2AClientError(f"The agent refused the key (HTTP {resp.status_code}). "
                             "The owner sets the key in Connections → A2A agents.")
    if len(resp.content) > RESPONSE_MAX_BYTES:
        raise A2AClientError("The agent's answer is too large.")
    try:
        data = resp.json()
    except ValueError:
        raise A2AClientError(f"The agent answered HTTP {resp.status_code}, not JSON-RPC.") from None
    if not isinstance(data, dict):
        raise A2AClientError("The agent's answer isn't JSON-RPC.")
    if isinstance(data.get("error"), dict):
        err = data["error"]
        raise A2AClientError(f"{str(err.get('message') or 'Error')[:300]} (A2A error {err.get('code')})")
    if "result" not in data:
        raise A2AClientError(f"The agent answered HTTP {resp.status_code} without a result.")
    return data["result"]


def user_message(text: str, files: list[tuple[str, bytes, str]], *, context_id: str = "",
                 task_id: str = "") -> dict:
    import base64

    parts: list[dict] = []
    if text:
        parts.append({"text": text})
    for name, blob, media in files:
        parts.append({"raw": base64.b64encode(blob).decode(), "filename": name, "mediaType": media})
    msg: dict[str, Any] = {"messageId": uuid.uuid4().hex, "role": w.ROLE_USER, "parts": parts}
    if context_id:
        msg["contextId"] = context_id
    if task_id:
        msg["taskId"] = task_id
    return msg


async def send(endpoint: w.Endpoint, headers: dict, message: dict, wait_s: float) -> dict:
    """Send *message*; then follow its task until it ends or *wait_s* pass.
    The answer as v1.0 has it: ``{"task": …}`` or ``{"message": …}``."""
    params = {"message": message, "configuration": {"returnImmediately": True,
                                                     "acceptedOutputModes": ["text/plain", "text/markdown",
                                                                             "application/json", "*/*"]}}
    got = w.modern(await call(endpoint, "SendMessage", params, headers), endpoint.version)
    if not got:
        raise A2AClientError("The agent's answer is neither a task nor a message.")
    return await follow(endpoint, headers, got, wait_s)


async def follow(endpoint: w.Endpoint, headers: dict, got: dict, wait_s: float) -> dict:
    """Ask after a task until it ends (or is waiting for an answer) or *wait_s* pass."""
    end = time.monotonic() + max(0.0, wait_s)
    while "task" in got:
        state = str(got["task"].get("status", {}).get("state") or "")
        if state in w.TERMINAL or state in w.INTERRUPTED or time.monotonic() >= end:
            break
        await asyncio.sleep(min(POLL_S, max(0.1, end - time.monotonic())))
        got = await get_task(endpoint, headers, str(got["task"].get("id") or ""))
    return got


async def get_task(endpoint: w.Endpoint, headers: dict, task_id: str) -> dict:
    result = await call(endpoint, "GetTask", {"id": task_id}, headers)
    task = w.modern(result if endpoint.version == w.V03 else {"task": result}, endpoint.version)
    if "task" not in task:
        raise A2AClientError("The agent's answer to GetTask isn't a task.")
    return task


async def cancel_task(endpoint: w.Endpoint, headers: dict, task_id: str) -> dict:
    result = await call(endpoint, "CancelTask", {"id": task_id}, headers)
    task = w.modern(result if endpoint.version == w.V03 else {"task": result}, endpoint.version)
    return task if "task" in task else {"task": {"id": task_id, "status": {"state": w.CANCELED}}}


# ── What came back, for an agent ─────────────────────────────────────────


def _texts(parts: list) -> list[str]:
    out: list[str] = []
    for p in parts or []:
        if not isinstance(p, dict):
            continue
        if isinstance(p.get("text"), str) and p["text"].strip():
            out.append(p["text"].strip())
        elif "data" in p:
            out.append("```json\n" + json.dumps(p["data"], ensure_ascii=False, indent=1)[:20_000] + "\n```")
    return out


def _files(parts: list) -> tuple[list[dict], list[dict]]:
    raws, links = [], []
    for p in parts or []:
        if not isinstance(p, dict):
            continue
        if isinstance(p.get("raw"), str):
            raws.append({"name": str(p.get("filename") or ""), "media_type": str(p.get("mediaType") or ""),
                         "data_base64": p["raw"]})
        elif isinstance(p.get("url"), str) and p["url"]:
            links.append({"name": str(p.get("filename") or ""), "url": p["url"],
                          "media_type": str(p.get("mediaType") or "")})
    return raws, links


STATE_WORDS = {w.SUBMITTED: "submitted", w.WORKING: "working", w.COMPLETED: "completed", w.FAILED: "failed",
               w.CANCELED: "canceled", w.REJECTED: "rejected", w.INPUT_REQUIRED: "input-required",
               w.AUTH_REQUIRED: "auth-required", w.UNSPECIFIED: "unknown"}


def outcome(got: dict) -> dict:
    """A task or message as the agent's tool reads it: its state, the reply's
    words, files that came inline and links to others, and — when the other
    agent is waiting — what it asks."""
    if "message" in got:
        msg = got["message"]
        raws, links = _files(msg.get("parts"))
        return {"state": "completed", "task_id": "", "context_id": str(msg.get("contextId") or ""),
                "reply": "\n\n".join(_texts(msg.get("parts"))), "files": raws, "links": links}
    task = got.get("task") or {}
    st = task.get("status") or {}
    state = str(st.get("state") or "")
    texts: list[str] = []
    raws: list[dict] = []
    links: list[dict] = []
    for art in task.get("artifacts") or []:
        if isinstance(art, dict):
            texts += _texts(art.get("parts"))
            r, lk = _files(art.get("parts"))
            raws += r
            links += lk
    if not texts:   # no artifacts: its last words in the history
        for msg in reversed(task.get("history") or []):
            if isinstance(msg, dict) and msg.get("role") == w.ROLE_AGENT:
                texts = _texts(msg.get("parts"))
                if texts:
                    break
    said = "\n\n".join(_texts((st.get("message") or {}).get("parts"))) if isinstance(st.get("message"), dict) else ""
    out = {"state": STATE_WORDS.get(state, state.lower() or "unknown"), "task_id": str(task.get("id") or ""),
           "context_id": str(task.get("contextId") or ""), "reply": "\n\n".join(texts), "files": raws,
           "links": links}
    if said and said not in out["reply"]:
        out["status_message"] = said
    return out
