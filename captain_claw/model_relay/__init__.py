"""The model relay: one LiteLLM per deck (docs/agent-without-litellm-plan.md).

An agent process builds its model calls exactly as before, but hands them to
:func:`captain_claw.llm.relay_client.acompletion` instead of LiteLLM's own.
That stand-in sends each call to this deck's relay, which runs it through the
same LiteLLM call with the same arguments and streams the answer back. So no
agent process imports LiteLLM (~150 MB each, about 0.8 s of CPU at its first
call), and tool calls, streaming, caching, thinking and usage behave as they
did.

The relay runs in a process of its own (``python -m captain_claw.model_relay``),
never inside the Flight Deck server: LiteLLM spends ~200 µs of CPU per streamed
chunk, and a busy relay there would stall the deck's UI. Flight Deck starts it,
watches it and tells the agents it spawns where it is
(``flight_deck/llm_relay.py``).

The wire (``POST /v1/acompletion``, JSON):

* the body is the OpenAI Chat Completions request (``messages``, ``tools``,
  ``stream`` …, plus the provider fields LiteLLM takes beside them), with
  ``route`` holding what only LiteLLM reads: the model with its provider
  prefix, ``api_base``, ``api_key``, ``extra_body``, ``extra_headers``,
  ``timeout`` and ``allowed_openai_params``; ``relay`` holds the relay's own
  flags (``sync``: run LiteLLM's sync ``completion`` in a thread, the Gemini
  path);
* not streamed: the response's ``model_dump()``, plus ``_relay`` with what the
  agent needs from the relay's side (the Anthropic tool-search blocks kept for
  this answer);
* streamed: SSE, one ``data:`` line per chunk's ``model_dump()``, then
  ``event: done`` with the same ``_relay`` extras; ``event: error`` when the
  call fails after its first chunk;
* an error before the first chunk is the provider's HTTP status with
  ``{"error": {"message", "type", "status_code", "headers"}}``.
"""

from __future__ import annotations

# Where an agent finds its deck's relay, and the token it shows it. Flight Deck
# sets both on the agents it spawns; without the URL an agent calls LiteLLM
# itself, as before.
URL_ENV = "CAPTAIN_LLM_RELAY_URL"
TOKEN_ENV = "CAPTAIN_LLM_RELAY_TOKEN"

# The keys of a LiteLLM call that are LiteLLM's routing, not the OpenAI request.
ROUTE_KEYS = frozenset({
    "model", "api_base", "base_url", "api_key", "api_version", "extra_body", "extra_headers",
    "timeout", "allowed_openai_params", "custom_llm_provider",
})

# The provider's response headers an error carries back (``retry-after`` for
# exceptions.retry_after, the rate-limit ones for the logs).
ERROR_HEADER_PREFIXES = ("retry-after", "x-ratelimit", "anthropic-ratelimit")

# Biggest request the relay takes. Agent prompts run 0.2–0.6 MB; images add more.
MAX_REQUEST_BYTES = 64 * 1024 * 1024

PROTOCOL = 1


def code_version() -> str:
    """What the relay runs: its own code, the tool-search hook it installs and
    LiteLLM's version. Flight Deck restarts a relay whose version differs from
    its own (an update), without importing LiteLLM to find out."""
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here.parent / "llm" / "anthropic_tool_search.py"]
    for path in files:
        try:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        except OSError:
            continue
    try:
        from importlib.metadata import version

        digest.update(version("litellm").encode())
    except Exception:  # noqa: BLE001 — no LiteLLM installed: the relay can't run anyway
        pass
    return digest.hexdigest()[:16]
