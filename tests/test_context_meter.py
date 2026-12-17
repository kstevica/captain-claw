"""The chat's context meter: the measurement splits the system prompt into
its parts, says when history is compacted, and session_info carries the last
one (a restarted agent falls back to the one its session kept)."""

from __future__ import annotations

from types import SimpleNamespace

from captain_claw.agent import Agent
from captain_claw.config import get_config
from captain_claw.llm import LLMProvider, LLMResponse
from captain_claw.session import Session
from captain_claw.web_server import _context_window_wire


class _StubProvider(LLMProvider):
    provider = "openai"
    model = "stub-model"

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len([part for part in text.split() if part]) or 1


def _agent() -> Agent:
    agent = Agent(provider=_StubProvider())
    agent.session = Session(id="s1", name="default")
    return agent


def test_part_tokens_count_only_blocks_in_the_prompt():
    agent = _agent()
    agent._system_prompt_parts = {
        "skills": ["alpha beta gamma"],
        "profile": ["owner profile here", "left out by the template"],
        "memory": ["", "   "],
    }
    prompt = "Instructions.\n\nowner profile here\n\nalpha beta gamma\n"

    assert agent._system_prompt_part_tokens(prompt) == {"skills": 3, "profile": 3}


def test_part_tokens_without_parts_is_empty():
    agent = _agent()
    agent._system_prompt_parts = None

    assert agent._system_prompt_part_tokens("anything") == {}


def test_measurement_carries_system_parts_and_compaction_threshold():
    agent = _agent()
    agent.session.add_message("user", "hello there")

    agent._build_messages(query="hello there")

    window = agent.last_context_window
    parts = window["system_parts"]
    assert isinstance(parts, dict)
    # The tool list is always in the prompt; no part outweighs the prompt.
    assert parts.get("tools", 0) > 0
    assert sum(parts.values()) <= window["system_tokens"]
    assert window["compaction_threshold"] == float(get_config().context.compaction_threshold)
    # Kept with the session, for the meter after a restart.
    assert agent.session.metadata["context_window"]["system_parts"] == parts


def test_session_info_wire_prefers_this_process_then_the_session():
    session = SimpleNamespace(metadata={"context_window": {"prompt_tokens": 7}})
    fresh = SimpleNamespace(last_context_window={}, session=session)
    assert _context_window_wire(fresh) == {"prompt_tokens": 7}

    measured = SimpleNamespace(last_context_window={"prompt_tokens": 9}, session=session)
    assert _context_window_wire(measured) == {"prompt_tokens": 9}

    empty = SimpleNamespace(last_context_window={}, session=SimpleNamespace(metadata={}))
    assert _context_window_wire(empty) == {}
    assert _context_window_wire(SimpleNamespace()) == {}
