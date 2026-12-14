"""A small write stays whole in the model's history while the context has room.

A research agent on a Qwen model wrote 13 short scripts in one run. After each
write the runtime replaced the call's ``content`` in history with
``[written to disk: <path>, N lines, K KB …]``, so a few writes in, every write
call the model could see of its own looked like that. It then sent NEW files the
same way: a made-up note as the file's text. ``write_guard`` refused each one
(5 of 18 writes), and each cost a step and a model call.

The run was at a quarter of its context and the scripts came to ~35 KB: the
shortening bought nothing. Now a write up to ``_KEEP_WRITE_CHARS`` stays whole
until the context is tight; a large one is shortened as before.
"""

import json

import pytest

from captain_claw import write_guard
from captain_claw.agent import Agent
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.session import Session
from captain_claw.tools.registry import ToolRegistry
from captain_claw.tools.write import WriteTool


class _Dummy(LLMProvider):
    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text)


class _DummySM:
    async def save_session(self, session) -> None:
        return None


def _agent(tmp_path, *, used=20_000, budget=200_000, dropped=0):
    agent = Agent(provider=_Dummy())
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _DummySM()
    registry = ToolRegistry(base_path=tmp_path)
    registry.register(WriteTool())
    agent.tools = registry
    agent._malformed_retry_count = 0
    agent._blind_write_paths = set()
    # Files go under the test's own folder, not the checkout's workspace/.
    agent.workspace_base_path = tmp_path
    _context(agent, used=used, budget=budget, dropped=dropped)
    return agent


def _context(agent, *, used, budget=200_000, dropped=0):
    agent.last_context_window = {
        "prompt_tokens": used, "context_budget_tokens": budget, "dropped_messages": dropped,
    }


SCRIPT = "import json\n\n" + "print(json.dumps({'done': 1}))\n" * 60          # ~1.9 KB
LONG_REPORT = "# Findings\n\n" + "| exhibit | licence | verdict |\n" * 400       # ~11 KB


def _model_writes(agent, call_id, path, content):
    agent.session.add_message("assistant", "", tool_calls=[{
        "id": call_id, "type": "function",
        "function": {"name": "write", "arguments": json.dumps({"path": path, "content": content})},
    }])
    return ToolCall(id=call_id, name="write", arguments={"path": path, "content": content})


def _stored(agent, call_id):
    for msg in agent.session.messages:
        for tc in msg.get("tool_calls") or []:
            if tc.get("id") == call_id:
                return json.loads(tc["function"]["arguments"])["content"]
    raise AssertionError(f"no stored call {call_id}")


async def _write(agent, call_id, path, content):
    results = await agent._handle_tool_calls([_model_writes(agent, call_id, path, content)])
    assert results[0].get("success") is True, results


def test_the_sizes_the_cases_rely_on():
    assert 200 < len(SCRIPT) <= Agent._KEEP_WRITE_CHARS < len(LONG_REPORT)


@pytest.mark.asyncio
async def test_a_run_of_small_scripts_stays_whole_in_history(tmp_path):
    agent = _agent(tmp_path)
    for i in range(6):
        await _write(agent, f"w{i}", f"step_{i}.py", SCRIPT + f"# {i}\n")
    agent._flush_write_compactions()                      # the turn ends
    for i in range(6):
        text = _stored(agent, f"w{i}")
        assert text == SCRIPT + f"# {i}\n"
        # Nothing in history for the model to copy as "how a write call looks".
        assert not write_guard.is_placeholder_content(text)


@pytest.mark.asyncio
async def test_a_large_write_is_still_shortened_one_write_late(tmp_path):
    agent = _agent(tmp_path)
    await _write(agent, "big", "findings.md", LONG_REPORT)
    assert _stored(agent, "big") == LONG_REPORT           # the model's next call sees its text
    await _write(agent, "small", "note.py", SCRIPT)
    assert _stored(agent, "big").startswith("[written to disk: findings.md")
    assert _stored(agent, "small") == SCRIPT


@pytest.mark.asyncio
async def test_a_large_write_is_shortened_at_the_end_of_the_turn(tmp_path):
    agent = _agent(tmp_path)
    await _write(agent, "big", "findings.md", LONG_REPORT)
    agent._flush_write_compactions()
    assert _stored(agent, "big").startswith("[written to disk: findings.md")


@pytest.mark.asyncio
async def test_kept_writes_are_shortened_once_the_context_is_tight(tmp_path):
    agent = _agent(tmp_path)
    for i in range(4):
        await _write(agent, f"w{i}", f"step_{i}.py", SCRIPT)
    assert all(_stored(agent, f"w{i}") == SCRIPT for i in range(4))

    _context(agent, used=120_000)                         # the next request is 60% full
    assert agent._shorten_kept_writes_if_tight() == 3
    for i in range(3):
        assert _stored(agent, f"w{i}").startswith(f"[written to disk: step_{i}.py")
    # The write just made is still what the model's next call sees.
    assert _stored(agent, "w3") == SCRIPT
    assert agent._shorten_kept_writes_if_tight() == 0     # nothing left to shorten


@pytest.mark.asyncio
async def test_with_a_tight_context_each_write_is_shortened_at_the_next_one(tmp_path):
    agent = _agent(tmp_path, used=150_000)
    await _write(agent, "w1", "a.py", SCRIPT)
    assert _stored(agent, "w1") == SCRIPT
    await _write(agent, "w2", "b.py", SCRIPT)
    assert _stored(agent, "w1").startswith("[written to disk: a.py")
    assert _stored(agent, "w2") == SCRIPT
    agent._flush_write_compactions()
    assert _stored(agent, "w2").startswith("[written to disk: b.py")


@pytest.mark.asyncio
async def test_history_already_being_left_out_counts_as_tight(tmp_path):
    agent = _agent(tmp_path)
    await _write(agent, "w1", "a.py", SCRIPT)
    await _write(agent, "w2", "b.py", SCRIPT)
    _context(agent, used=40_000, dropped=3)
    assert agent._shorten_kept_writes_if_tight() == 1
    assert _stored(agent, "w1").startswith("[written to disk: a.py")


@pytest.mark.asyncio
async def test_nothing_is_shortened_while_there_is_room(tmp_path):
    agent = _agent(tmp_path)
    await _write(agent, "w1", "a.py", SCRIPT)
    await _write(agent, "w2", "b.py", SCRIPT)
    _context(agent, used=99_000)                          # just under half
    assert agent._shorten_kept_writes_if_tight() == 0
    assert _stored(agent, "w1") == SCRIPT


def test_an_agent_that_built_no_request_yet_has_room(tmp_path):
    agent = _agent(tmp_path)
    agent.last_context_window = {}
    assert agent._context_share() == 0.0 and not agent._context_is_tight()


@pytest.mark.asyncio
async def test_only_write_calls_are_touched_and_a_note_is_not_shortened_twice(tmp_path):
    agent = _agent(tmp_path)
    await _write(agent, "w1", "a.py", SCRIPT)
    agent.session.add_message("assistant", "", tool_calls=[{
        "id": "s1", "type": "function",
        "function": {"name": "shell", "arguments": json.dumps({"command": "echo " + "x" * 900})},
    }])
    agent.session.add_message("assistant", "", tool_calls=[{
        "id": "broken", "type": "function", "function": {"name": "write", "arguments": "{not json"},
    }])
    await _write(agent, "w2", "b.py", SCRIPT)
    _context(agent, used=150_000)
    assert agent._shorten_kept_writes_if_tight() == 1
    note = _stored(agent, "w1")
    shell_call = next(
        tc for m in agent.session.messages for tc in (m.get("tool_calls") or []) if tc["id"] == "s1"
    )
    assert json.loads(shell_call["function"]["arguments"])["command"].endswith("x" * 900)
    assert agent._shorten_kept_writes_if_tight() == 0
    assert _stored(agent, "w1") == note
