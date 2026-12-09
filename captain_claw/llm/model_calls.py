"""LiteLLM's calls besides the chat: a picture or audio read, an image made,
embeddings (docs/agent-without-litellm-plan.md, R4).

Through the deck's model relay when this process has one
(``relay_client.enabled()``), so it never loads LiteLLM; else LiteLLM in this
process, as before. Either way the caller gets what LiteLLM gives: an object it
reads with ``getattr`` or as a dict (``relay_client.Answer`` through the relay).

The chat path's ``acompletion`` has its own entry, ``llm._completion_entry()``.
"""

from __future__ import annotations

import asyncio
from typing import Any

from captain_claw.llm import relay_client


def on_relay() -> bool:
    return relay_client.enabled()


async def completion(**kwargs: Any) -> Any:
    """LiteLLM's sync ``completion(**kwargs)``, off this event loop."""
    if relay_client.enabled():
        return await relay_client.completion(**kwargs)
    import litellm

    return await asyncio.to_thread(litellm.completion, **kwargs)


async def image_generation(**kwargs: Any) -> Any:
    """LiteLLM's ``image_generation(**kwargs)``, off this event loop."""
    if relay_client.enabled():
        return await relay_client.image_generation(**kwargs)
    import litellm

    return await asyncio.to_thread(litellm.image_generation, **kwargs)


def embedding(**kwargs: Any) -> Any:
    """LiteLLM's ``embedding(**kwargs)``; sync, as the embedding providers call it."""
    if relay_client.enabled():
        return relay_client.embedding(**kwargs)
    import litellm

    return litellm.embedding(**kwargs)
