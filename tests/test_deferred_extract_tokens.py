"""Deferred list re-extraction gets room for a long list.

A sitemap of 217 article URLs, each listed and then given a context line, needs
~15k tokens. At the old 6000 cap the JSON was cut off mid-list, nothing parsed,
and the scale setup was dropped. The cap is now DEFERRED_EXTRACT_TOKENS, never
more than the agent's own model.max_tokens.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import captain_claw.agent_scale_detection_mixin as mixin_mod
from captain_claw.agent_scale_detection_mixin import AgentScaleDetectionMixin


class _Agent(AgentScaleDetectionMixin):
    def __init__(self):
        self.asked: list[int | None] = []

    def _scale_system_disabled(self):
        return False

    def _is_creation_request(self, text):
        return False

    def _input_suggests_large_scale(self, text):
        return True

    def _is_list_processing_request(self, text):
        return True

    def _collect_list_extraction_context(self, **kw):
        return "https://example.com/post-1/\n" * 300

    async def _generate_list_task_plan(self, *, max_tokens_override=None, **kw):
        self.asked.append(max_tokens_override)
        return {"enabled": False, "members": []}


@pytest.mark.parametrize(("model_max", "expected"), [
    (49152, mixin_mod.DEFERRED_EXTRACT_TOKENS),   # a roomy model: the deferred cap
    (8192, 8192),                                 # a small model: its own limit wins
])
@pytest.mark.asyncio
async def test_deferred_extract_asks_for_room(monkeypatch, model_max, expected):
    cfg = SimpleNamespace(model=SimpleNamespace(max_tokens=model_max))
    monkeypatch.setattr(mixin_mod, "get_config", lambda: cfg)
    agent = _Agent()
    await agent._deferred_scale_init("download every article on the site", {"enabled": False}, {})
    assert agent.asked == [expected]


def test_deferred_cap_fits_a_few_hundred_members():
    assert mixin_mod.DEFERRED_EXTRACT_TOKENS >= 16_000
