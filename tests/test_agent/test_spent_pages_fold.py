"""File pages a turn read before its latest write fold to one line; a cut holds.

From a Pi run (2026-12-13): an agent on a local model judged a long list
chunk by chunk — four or five ``read`` pages of ~13k tokens, then one write of
what it made of them. The pages stayed in every following call until the
packer cut the whole history down (10 cuts in 110 calls, ~94k tokens a call),
and each cut also took the agent's own trail, so it spent steps finding its
place again. Once a later step wrote a file, those pages now fold to one line
with the read that brings them back — every agent, governor or not.

The plain packer also undid its own cut: when a write's arguments were
compacted and everything fit again it sent it all, then cut again on the next
call (two full re-reads of the prompt). A cut now holds for the turn.
"""

from __future__ import annotations

import os
import re
import types
from typing import Any

import pytest

from captain_claw.agent import Agent
from captain_claw.agent_context_governor_mixin import AgentContextGovernorMixin
from captain_claw.agent_tool_loop_mixin import duplicate_signature
from captain_claw.config import get_config, set_config
from captain_claw.llm import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from captain_claw.session import Session
from captain_claw.tools.read import ReadTool
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult


class _StubProvider(LLMProvider):
    provider = "openai"
    model = "stub-local"

    async def complete(self, messages: list[Message], tools: list[ToolDefinition] | None = None,
                       temperature: float | None = None, max_tokens: int | None = None) -> LLMResponse:
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


@pytest.fixture()
def window():
    old = get_config().model_copy(deep=True)

    def _set(tokens: int) -> None:
        cfg = old.model_copy(deep=True)
        cfg.context.max_tokens = tokens
        set_config(cfg)

    _set(10_000)
    yield _set
    set_config(old)


@pytest.fixture(autouse=True)
def _ungoverned(monkeypatch):
    for name in ("CLAW_CTX_GOVERNOR", "CLAW_VFS_PROJECT", "CLAW_VATRA_SESSION",
                 "CLAW_VATRA_SUBTASK", "CLAW_CODE_AGENT"):
        monkeypatch.delenv(name, raising=False)


def _agent(tmp_path) -> Agent:
    agent = Agent(provider=_StubProvider())
    agent.session = Session(id="s1", name="default")
    agent.workspace_base_path = tmp_path
    agent._build_env_now_text = lambda: ""
    agent._build_system_prompt = lambda: "system prompt"
    agent._last_tool_schema_tokens = 0
    return agent


def _step(agent: Agent, *calls: tuple[str, dict, str]) -> list[int]:
    """One assistant step making *calls* (name, args, result); returns the
    results' indexes."""
    base = len(agent.session.messages)
    agent.session.add_message("assistant", "", tool_calls=[
        {"id": f"c{base}_{k}", "type": "function", "function": {"name": name, "arguments": "{}"}}
        for k, (name, _, _) in enumerate(calls)])
    out = []
    for k, (name, args, content) in enumerate(calls):
        agent.session.add_message("tool", content, tool_call_id=f"c{base}_{k}",
                                  tool_name=name, tool_arguments=args)
        out.append(len(agent.session.messages) - 1)
    return out


def _page(path: str, a: int, b: int, words: int = 1_500) -> tuple[str, dict, str]:
    body = " ".join(["row"] * words)
    return ("read", {"path": path, "offset": a, "limit": b - a + 1},
            f"[/ws/{path} {len(body)} chars] [lines {a}-{b}]\n{body}")


def _write(path: str = "out.csv") -> tuple[str, dict, str]:
    return ("write", {"path": path, "content": "a,b\n1,2"}, f"Written 8 chars (2 lines) to /ws/{path}")


def _turn(agent: Agent) -> int:
    agent.session.add_message("user", "judge the chunks")
    return len(agent.session.messages) - 1


def test_pages_read_before_a_write_fold_to_one_line(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    (p1,) = _step(agent, _page("chunks/c1.txt", 1, 330))
    (p2,) = _step(agent, _page("chunks/c1.txt", 331, 660))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 2
    first = agent.session.messages[p1]
    assert first["_folded"] is True
    assert first["content"].startswith("[folded read chunks/c1.txt lines 1-330")
    assert 'read path="chunks/c1.txt" offset=1 limit=330' in first["content"]
    assert "you wrote out.csv after reading it" in first["content"]
    assert "offset=331 limit=330" in agent.session.messages[p2]["content"]
    assert "row row" not in first["content"]
    assert agent._ensure_message_token_count(first) < 60


def test_without_a_write_nothing_folds(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    assert agent._fold_spent_pages(start) == 0


def test_a_failed_write_does_not_count(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    _step(agent, ("write", {"path": "out.csv"}, "Error: Permission denied"))
    assert agent._fold_spent_pages(start) == 0


def test_pages_read_with_the_write_or_after_it_stay(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    (early,) = _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    same, _ = _step(agent, _page("c2.txt", 1, 330), _write())   # not seen when the write was made
    (after,) = _step(agent, _page("c2.txt", 331, 660))
    assert agent._fold_spent_pages(start) == 2
    assert agent.session.messages[early]["_folded"]
    assert not agent.session.messages[same].get("_folded")
    assert not agent.session.messages[after].get("_folded")


def test_a_fold_that_frees_too_little_waits(window, tmp_path):
    window(1_000_000)                     # two pages are far below 10% of this window
    agent = _agent(tmp_path)
    start = _turn(agent)
    _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 0


def test_short_reads_stay(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    (spec,) = _step(agent, _page("criteria.md", 1, 40, words=300))   # under 4,000 chars
    (page,) = _step(agent, _page("c1.txt", 1, 330))
    (page2,) = _step(agent, _page("c1.txt", 331, 660))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 2
    assert not agent.session.messages[spec].get("_folded")
    assert agent.session.messages[page]["_folded"] and agent.session.messages[page2]["_folded"]


def test_a_second_pass_folds_nothing_new(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 2
    assert agent._fold_spent_pages(start) == 0


def test_earlier_turns_are_left_alone(window, tmp_path):
    agent = _agent(tmp_path)
    _turn(agent)
    (old,) = _step(agent, _page("c0.txt", 1, 330))
    start = _turn(agent)
    _step(agent, _page("c1.txt", 1, 330))
    _step(agent, _page("c1.txt", 331, 660))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 2
    assert not agent.session.messages[old].get("_folded")


async def test_the_stubs_read_brings_the_same_lines_back(window, tmp_path):
    src = tmp_path / "chunk.txt"
    src.write_text("".join(f"line {i:04d} company profile text\n" for i in range(1, 1001)))
    first = await ReadTool().execute(path=str(src), offset=120, limit=330)
    second = await ReadTool().execute(path=str(src), offset=450, limit=330)
    assert first.success and len(first.content) > 4_000
    agent = _agent(tmp_path)
    start = _turn(agent)
    (p1,) = _step(agent, ("read", {"path": str(src), "offset": 120, "limit": 330}, first.content))
    _step(agent, ("read", {"path": str(src), "offset": 450, "limit": 330}, second.content))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 2
    stub = agent.session.messages[p1]["content"]
    found = re.search(r'read path="([^"]+)" offset=(\d+) limit=(\d+)', stub)
    assert found and found.group(1) == str(src)
    again = await ReadTool().execute(path=found.group(1), offset=int(found.group(2)),
                                     limit=int(found.group(3)))
    assert again.content == first.content


def test_a_re_read_of_a_folded_page_is_not_a_repeat(window, tmp_path):
    agent = _agent(tmp_path)
    start = _turn(agent)
    page = _page("c1.txt", 1, 330)
    _step(agent, page)
    _step(agent, _page("c1.txt", 331, 660))
    _step(agent, _write())
    sig = duplicate_signature("read", page[1])
    agent._turn_tool_call_counts = {sig: 1, "glob|pattern=*.txt": 1}
    agent._fold_spent_pages(start)
    assert sig not in agent._turn_tool_call_counts
    assert "glob|pattern=*.txt" in agent._turn_tool_call_counts


def test_a_code_agents_whole_file_re_read_is_served_again(window, tmp_path):
    agent = _agent(tmp_path)
    reader = types.SimpleNamespace(_served_full={"/ws/big.txt": (1, 2, 3), "/ws/other.txt": (1, 2, 3)})
    agent.tools = types.SimpleNamespace(get=lambda name: reader if name == "read" else None)
    start = _turn(agent)
    body = " ".join(["row"] * 2_500)
    _step(agent, ("read", {"path": "big.txt"}, f"[/ws/big.txt {len(body)} chars]\n{body}"))
    _step(agent, _write())
    assert agent._fold_spent_pages(start) == 1
    assert "/ws/big.txt" not in reader._served_full
    assert "/ws/other.txt" in reader._served_full
    stub = agent.session.messages[start + 2]["content"]
    assert stub.endswith('To see it again: read path="big.txt"]')


# ── through a whole turn ─────────────────────────────────────────────


class _Recording(LLMProvider):
    provider = "openai"
    model = "stub-local"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.seen: list[list[Any]] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.seen.append(list(messages))
        return self.responses.pop(0) if self.responses else LLMResponse(content="Done.")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


class _Pages(Tool):
    name = "read"
    description = "Read a file"
    parameters = {"type": "object", "properties": {
        "path": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}}}

    async def execute(self, path: str = "", offset: int = 1, limit: int = 100, **_: Any) -> ToolResult:
        body = " ".join([f"p{offset}"] * 4_000)
        return ToolResult(success=True, content=(
            f"[/ws/{path} {len(body)} chars] [lines {offset}-{offset + limit - 1}]\n{body}"))


class _Notes(Tool):
    name = "write"
    description = "Write a file"
    parameters = {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}

    async def execute(self, path: str = "", content: str = "", **_: Any) -> ToolResult:
        return ToolResult(success=True, content=f"Written {len(content)} chars to /ws/{path}")


class _NoSave:
    async def save_session(self, session) -> None:
        return None


def _text(messages: list[Any]) -> str:
    return "\n".join(str(getattr(m, "content", "") or "") for m in messages)


@pytest.mark.asyncio
async def test_a_turn_sends_the_folded_pages_after_the_write(window, tmp_path):
    window(60_000)
    provider = _Recording([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="r1", name="read", arguments={"path": "c1.txt", "offset": 1, "limit": 330})]),
        LLMResponse(content="", tool_calls=[
            ToolCall(id="r2", name="read", arguments={"path": "c1.txt", "offset": 331, "limit": 330})]),
        LLMResponse(content="", tool_calls=[
            ToolCall(id="w1", name="write", arguments={"path": "notes/judged.md", "content": "c1 judged"})]),
        LLMResponse(content="Chunk 1 is judged; notes/judged.md has it."),
    ])
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _NoSave()
    agent.workspace_base_path = tmp_path
    agent._build_env_now_text = lambda: ""
    registry = ToolRegistry(base_path=tmp_path)
    registry.register(_Pages())
    registry.register(_Notes())
    agent.tools = registry

    await agent.complete("Judge chunk c1.txt page by page and write what you find to notes/judged.md.")

    assert len(provider.seen) >= 4
    before_write, after_write = _text(provider.seen[2]), _text(provider.seen[3])
    assert "p1 p1 p1" in before_write and "p331 p331" in before_write
    assert "p1 p1 p1" not in after_write and "p331 p331" not in after_write
    assert 'read path="c1.txt" offset=1 limit=330' in after_write
    assert "you wrote notes/judged.md after reading it" in after_write


# ── the plain packer keeps its cut ───────────────────────────────────


class _Packer(AgentContextGovernorMixin):
    def __init__(self):
        self._turn_window = None

    def _forget_dropped_call_guards(self, messages):
        return []


def _history(n: int, size: int = 10):
    msgs = [{"role": ("user", "assistant", "tool")[i % 3], "content": f"m{i}", "_t": size}
            for i in range(n)]
    return msgs, list(range(n))


def _fill(packer, msgs, sidx, budget):
    selected: set[int] = set()
    used, dropped = packer._plain_fill(msgs, sidx, selected, 0, budget, None,
                                       lambda p: msgs[p]["_t"])
    return sorted(selected), used, dropped


def test_before_any_cut_everything_goes():
    packer = _Packer()
    msgs, sidx = _history(20)
    kept, used, dropped = _fill(packer, msgs, sidx, 250)
    assert kept == list(range(20)) and used == 200 and dropped == 0


def test_a_cut_holds_when_everything_fits_again():
    packer = _Packer()
    msgs, sidx = _history(30)
    first, _, dropped_first = _fill(packer, msgs, sidx, 250)
    assert first[0] > 0 and dropped_first > 0
    # A write's arguments were compacted: the whole history would fit again.
    for m in msgs[20:]:
        m["_t"] = 2
    assert sum(m["_t"] for m in msgs) <= 250
    kept, used, dropped = _fill(packer, msgs, sidx, 250)
    assert kept[0] == first[0]               # it used to send everything, then cut again
    assert dropped == dropped_first
    assert used <= 250
