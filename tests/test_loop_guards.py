"""The per-turn loop guards let iterative work through and still catch loops.

Real cohort001 users (2026-11-04) got false "done" results from both guards:
the write-loop STOP fired after two small edits to a script (the agent then
said "PDF built" without running it), the duplicate-call guard refused the
re-run after a fix, and a second line range of the same file was a
"duplicate" (a 496-page report read only as far as its front matter).
"""

from __future__ import annotations

import os
import re
import types
from pathlib import Path

import pytest

from captain_claw import loop_guards as lg
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

# ── Write-loop STOP: what counts ──────────────────────────────────────


def _tc(name: str, **args) -> types.SimpleNamespace:
    return types.SimpleNamespace(id=f"{name}-{len(args)}", name=name, arguments=args)


def test_edits_are_not_rewrites():
    assert lg.full_rewrite_path("edit", {"path": "build.py", "old_string": "a", "new_string": "b"}) == ""
    assert lg.full_rewrite_path("file_edit", {"path": "build.py"}) == ""
    assert lg.full_rewrite_path("write", {"path": "build.py", "content": "x"}) == "build.py"
    assert lg.full_rewrite_path("file_write", {"file_path": "build.py", "content": "x"}) == "build.py"


def test_an_append_is_not_a_rewrite():
    assert lg.full_rewrite_path("write", {"path": "notes.md", "content": "x", "append": True}) == ""
    assert lg.full_rewrite_path("write", '{"path": "notes.md", "content": "x", "append": "true"}') == ""


def test_two_edits_then_a_run_never_stop():
    counts: dict[str, int] = {}
    for iteration in (
        [_tc("write", path="build.py", content="v1")],
        [_tc("shell", command="python build.py")],
        [_tc("edit", path="build.py", old_string="a", new_string="b")],
        [_tc("edit", path="build.py", old_string="c", new_string="d")],
        [_tc("shell", command="python build.py")],
        [_tc("edit", path="build.py", old_string="e", new_string="f")],
    ):
        assert lg.write_loop_paths(iteration, counts, loop_at=2) == []
    assert counts == {"build.py": 1}


def test_the_same_whole_file_written_three_times_still_stops():
    counts: dict[str, int] = {}
    write = [_tc("write", path="report.md", content="# Report")]
    assert lg.write_loop_paths(write, counts, loop_at=2) == []
    # The second rewrite was refused by the blind-rewrite guard: loop_at 3.
    assert lg.write_loop_paths(write, counts, loop_at=3) == []
    assert lg.write_loop_paths(write, counts, loop_at=3) == ["report.md"]


def test_a_second_whole_rewrite_that_ran_stops_as_before():
    counts: dict[str, int] = {}
    write = [_tc("write", path="report.md", content="# Report")]
    assert lg.write_loop_paths(write, counts, loop_at=2) == []
    assert lg.write_loop_paths(write, counts, loop_at=2) == ["report.md"]


def test_an_iteration_with_other_work_does_not_stop():
    counts = {"report.md": 5}
    mixed = [_tc("write", path="report.md", content="x"), _tc("edit", path="report.md", old_string="a")]
    assert lg.write_loop_paths(mixed, counts, loop_at=2) == []


def test_writes_refused_before_the_file_was_ever_saved_do_not_count():
    # A CSV fragment refused twice for 8-field rows: nothing is on disk, so the
    # STOP's "the file is saved and complete" would be false.
    counts: dict[str, int] = {}
    write = [_tc("write", path="frag.tsv", content="rows")]
    refused = {write[0].id}
    assert lg.write_loop_paths(write, counts, loop_at=3, refused_ids=refused) == []
    assert lg.write_loop_paths(write, counts, loop_at=3, refused_ids=refused) == []
    assert counts == {}
    assert lg.write_loop_paths(write, counts, loop_at=2) == []           # saved: the first write
    assert counts == {"frag.tsv": 1}


def test_a_refused_rewrite_of_a_saved_file_still_counts():
    counts: dict[str, int] = {}
    write = [_tc("write", path="report.md", content="# Report")]
    assert lg.write_loop_paths(write, counts, loop_at=2) == []
    refused = {write[0].id}
    assert lg.write_loop_paths(write, counts, loop_at=3, refused_ids=refused) == []
    assert lg.write_loop_paths(write, counts, loop_at=3, refused_ids=refused) == ["report.md"]


# ── Duplicate signature: the read range ───────────────────────────────


def test_the_read_range_is_part_of_the_signature():
    declared = {"path", "offset", "limit", "force"}
    assert lg.range_signature({"path": "a"}, declared) == ""
    assert lg.range_signature({"path": "a", "offset": 1}, declared) == ""  # line 1 = the start
    assert lg.range_signature({"path": "a", "offset": 0}, declared) == ""
    assert lg.range_signature({"path": "a", "offset": 201, "limit": 100}, declared) == "|offset=201|limit=100"
    assert lg.range_signature({"path": "a", "offset": "201.0"}, declared) == "|offset=201"
    assert lg.range_signature({"path": "a", "limit": 50}, declared) == "|limit=50"


def test_a_range_the_tool_ignores_does_not_dodge_the_guard():
    # pdf_extract has no page range: a made-up `pages` returns the same text.
    declared = {"path", "max_chars", "max_pages"}
    assert lg.range_signature({"path": "r.pdf", "pages": "50-100"}, declared) == ""
    assert lg.range_signature({"path": "r.pdf", "max_chars": 90000}, declared) == ""
    assert lg.range_signature({"path": "r.pdf", "pages": "50-100"}, declared | {"pages"}) == "|pages=50-100"


def test_a_command_names_the_files_it_runs(tmp_path):
    (tmp_path / "build.py").write_text("print(1)\n")
    (tmp_path / "data.csv").write_text("a,b\n")
    files = lg.touched_files(
        "shell", {"command": "cd x; python build.py --input=data.csv && echo done.txt"},
        tmp_path, path_tools={"read"},
    )
    assert files == [(tmp_path / "build.py").resolve(), (tmp_path / "data.csv").resolve()]
    assert lg.touched_files("shell", {"command": "make test"}, tmp_path, path_tools={"read"}) == []


def test_a_tilde_word_in_a_command_is_not_a_home_folder(tmp_path):
    # "~1.5" and "~March" read as homes of users who don't exist, and Path
    # raised RuntimeError, which ended the agent's turn before the command ran.
    (tmp_path / "build.py").write_text("print(1)\n")
    command = ("cat > /tmp/draft.json <<'EOF'\n{\"content\": \"about ~1.5 weeks, ~60% done, "
               "launch ~March, ~$88,000.\"}\nEOF\npython build.py")
    files = lg.touched_files("shell", {"command": command}, tmp_path, path_tools={"read"})
    assert files == [(tmp_path / "build.py").resolve()]
    assert lg.touched_files("read", {"path": "~nosuchuser.txt"}, tmp_path, path_tools={"read"}) == []


def test_a_change_zeroes_runs_and_reads_of_that_file_but_not_the_edit():
    counts = {
        "shell|{\"command\": \"make\"}": 1,
        "read|path=/w/build.py": 1,
        "read|path=/w/saved/build.py|offset=40": 1,
        "read|path=/w/other.py": 1,
        "edit|{\"path\": \"build.py\", \"old_string\": \"a\"}": 1,
        "web_fetch|url=https://ex.com": 1,
    }
    lg.forget_repeats_after_change(counts, "build.py", path_tools={"read"})
    assert counts == {
        "shell|{\"command\": \"make\"}": 0,  # kept: the key says shell ran this turn
        "read|path=/w/build.py": 0,
        "read|path=/w/saved/build.py|offset=40": 0,
        "read|path=/w/other.py": 1,
        "edit|{\"path\": \"build.py\", \"old_string\": \"a\"}": 1,  # the same edit twice is a repeat
        "web_fetch|url=https://ex.com": 1,
    }


# ── In the tool loop ──────────────────────────────────────────────────


class _Provider(LLMProvider):
    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text)


class _NoSave:
    async def save_session(self, session) -> None:
        return None


class _Shell(Tool):
    """Records each command; `gen` rewrites out.txt, as a script's output would."""

    name = "shell"
    description = "run"
    parameters = {"type": "object", "properties": {"command": {"type": "string"}}}

    def __init__(self, base) -> None:
        self.base = base
        self.ran: list[str] = []

    async def execute(self, command: str = "", **kwargs) -> ToolResult:
        self.ran.append(command)
        if command.startswith("gen"):
            (self.base / "out.txt").write_text(f"run {len(self.ran)}\n")
        return ToolResult(success=True, content=f"exit 0 ({len(self.ran)})")


class _Browser(Tool):
    """A page that changes when it's acted on."""

    name = "browser"
    description = "browse"
    parameters = {"type": "object", "properties": {"action": {"type": "string"}, "ref": {"type": "string"},
                                                   "target": {"type": "string"}}}

    def __init__(self) -> None:
        self.page = 1

    async def execute(self, action: str = "", ref: str = "", **kwargs) -> ToolResult:
        if action == "click" and ref == "gone":
            return ToolResult(success=False, error="ref isn't on the page any more")
        if action not in lg.BROWSER_LOOK_ACTIONS:
            self.page += 1
        return ToolResult(success=True, content=f"page {self.page}")


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """The shipped duplicate limit (1), governor off, Jev review off."""
    from captain_claw.agent import Agent
    from captain_claw.config import get_config, set_config
    from captain_claw.session import Session
    from captain_claw.tools.edit import EditTool
    from captain_claw.tools.read import ReadTool
    from captain_claw.tools.write import WriteTool

    monkeypatch.setenv("CLAW_CTX_GOVERNOR", "off")
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    old_cfg = get_config()
    cfg = old_cfg.model_copy(deep=True)
    cfg.tools.duplicate_call_max = 1
    cfg.tools.jev.review_blocks = False
    set_config(cfg)

    a = Agent(provider=_Provider())
    a._initialized = True
    a.session = Session(id="s1", name="loop-guards")
    a.session_manager = _NoSave()
    registry = ToolRegistry(base_path=tmp_path)
    for tool in (ReadTool(), EditTool(), WriteTool()):
        registry.register(tool)
    shell = _Shell(tmp_path)
    registry.register(shell)
    registry.register(_Browser())
    a.tools = registry
    a._turn_tool_call_counts = {}
    a._turn_tool_call_fps = {}
    a._blind_write_paths = set()
    a._malformed_retry_count = 0
    a.shell = shell
    yield a
    set_config(old_cfg)


def _blocked(results) -> list[str]:
    return [str(r.get("content", "")) for r in results
            if str(r.get("content", "")).startswith("DUPLICATE CALL BLOCKED")]


async def _call(agent, name, **args):
    return await agent._handle_tool_calls([ToolCall(id=f"{name}-{os.urandom(3).hex()}", name=name,
                                                    arguments=args)])


SCRIPT = "import sys\n" + "".join(f"step_{i} = {i}\n" for i in range(40))


async def test_edit_then_rerun_runs_again(agent, tmp_path):
    (tmp_path / "build_pdf.py").write_text(SCRIPT)
    await _call(agent, "shell", command="python build_pdf.py")
    r = await _call(agent, "edit", path=str(tmp_path / "build_pdf.py"),
                    old_string="step_3 = 3", new_string="step_3 = 33")
    assert r[0]["success"], r
    r = await _call(agent, "shell", command="python build_pdf.py")
    assert not _blocked(r)
    assert agent.shell.ran == ["python build_pdf.py"] * 2


async def test_a_fix_rerun_through_a_command_that_does_not_name_the_file(agent, tmp_path):
    (tmp_path / "ted2.py").write_text(SCRIPT)
    await _call(agent, "shell", command="make data")
    await _call(agent, "edit", path=str(tmp_path / "ted2.py"),
                old_string="step_5 = 5", new_string="step_5 = 55")
    r = await _call(agent, "shell", command="make data")
    assert not _blocked(r)
    assert agent.shell.ran == ["make data"] * 2


async def test_two_edits_then_a_run(agent, tmp_path):
    r = await _call(agent, "write", path="build_pdf.py", content=SCRIPT)
    assert r[0]["success"], r
    # The write tool files it under saved/; the agent goes on with that path.
    written = Path(re.search(r" to (\S+build_pdf\.py)", r[0]["content"]).group(1))
    run = f"python {written}"
    await _call(agent, "shell", command=run)
    for old, new in (("step_1 = 1", "step_1 = 11"), ("step_2 = 2", "step_2 = 22")):
        r = await _call(agent, "edit", path=str(written), old_string=old, new_string=new)
        assert r[0]["success"] and not _blocked(r), r
    r = await _call(agent, "shell", command=run)
    assert not _blocked(r)
    assert agent.shell.ran == [run, run]
    assert "step_2 = 22" in written.read_text()


async def test_a_file_changed_outside_the_tools_makes_the_rerun_new(agent, tmp_path):
    script = tmp_path / "fetch.py"
    script.write_text(SCRIPT)
    await _call(agent, "shell", command="python fetch.py")
    # Fixed by another command (`sed -i`): the file's state shows it.
    script.write_text(SCRIPT.replace("step_7 = 7", "step_7 = 77"))
    st = script.stat()
    os.utime(script, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    r = await _call(agent, "shell", command="python fetch.py")
    assert not _blocked(r)
    assert len(agent.shell.ran) == 2


async def test_the_same_command_with_nothing_changed_is_still_blocked(agent, tmp_path):
    (tmp_path / "build_pdf.py").write_text(SCRIPT)
    await _call(agent, "shell", command="python build_pdf.py")
    r = await _call(agent, "shell", command="python build_pdf.py")
    assert _blocked(r)
    assert len(agent.shell.ran) == 1


async def test_a_command_that_rewrites_its_own_output_still_loops_out(agent, tmp_path):
    # Its own run changes out.txt; that alone must not make the repeat new.
    await _call(agent, "shell", command="gen > out.txt")
    r = await _call(agent, "shell", command="gen > out.txt")
    assert _blocked(r)
    assert len(agent.shell.ran) == 1


async def test_a_long_file_read_in_sections(agent, tmp_path):
    report = tmp_path / "report.txt"
    report.write_text("".join(f"page line {i}\n" for i in range(1, 1201)))
    for offset in (1, 301, 601, 901):
        r = await _call(agent, "read", path=str(report), offset=offset, limit=300)
        assert not _blocked(r), (offset, r)
        assert f"page line {offset}\n" in r[0]["content"] or f"page line {offset}" in r[0]["content"]
    # The same section again, unchanged, is a repeat.
    r = await _call(agent, "read", path=str(report), offset=301, limit=300)
    assert _blocked(r)


async def test_a_read_after_an_edit_of_that_file_is_new(agent, tmp_path):
    path = tmp_path / "build_pdf.py"
    path.write_text(SCRIPT)
    await _call(agent, "read", path=str(path))
    await _call(agent, "edit", path=str(path), old_string="step_9 = 9", new_string="step_9 = 99")
    r = await _call(agent, "read", path=str(path))
    assert not _blocked(r)
    assert "step_9 = 99" in r[0]["content"]


async def test_a_reread_of_regenerated_output_is_new(agent, tmp_path):
    await _call(agent, "shell", command="gen > out.txt")
    await _call(agent, "read", path=str(tmp_path / "out.txt"))
    out = tmp_path / "out.txt"
    out.write_text("run 2 — longer output\n")
    r = await _call(agent, "read", path=str(out))
    assert not _blocked(r)
    assert "longer output" in r[0]["content"]


async def test_the_same_read_with_nothing_changed_is_still_blocked(agent, tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Notes\n")
    await _call(agent, "read", path=str(path))
    r = await _call(agent, "read", path=str(path))
    assert _blocked(r)


async def test_the_same_edit_twice_is_still_a_repeat(agent, tmp_path):
    path = tmp_path / "a.py"
    path.write_text("x = 1\n")
    args = {"path": str(path), "old_string": "x = 1", "new_string": "x = 2"}
    await _call(agent, "edit", **args)
    path.write_text("x = 1\n")  # reverted behind its back
    r = await _call(agent, "edit", **args)
    assert _blocked(r)



# ── The browser: a page is live ───────────────────────────────────────


async def test_reading_the_page_after_each_step_is_never_a_repeat(agent):
    """A recorded process run on staging stopped at step 5 of 10: the fourth
    read_page — after a click — was refused as a duplicate."""
    look = {"action": "read_page", "target": "chrome"}
    for step in ({"action": "navigate"}, {"action": "click", "ref": "ref_23"}, {"action": "type", "ref": "ref_52"},
                 {"action": "click", "ref": "ref_209"}, {"action": "click", "ref": "ref_213"}, {"action": "wait"}):
        await _call(agent, "browser", target="chrome", **step)
        r = await _call(agent, "browser", **look)
        assert not _blocked(r), step
    assert r[0]["content"] == "page 7"


async def test_looking_again_with_nothing_done_is_still_a_repeat(agent):
    look = {"action": "read_page", "target": "chrome"}
    results = [await _call(agent, "browser", **look) for _ in range(4)]
    assert not _blocked(results[2]) and _blocked(results[3])    # browser's limit is 3
    # A step that failed changed nothing, and another kind of look doesn't either.
    await _call(agent, "browser", action="click", ref="gone", target="chrome")
    await _call(agent, "browser", action="screenshot", target="chrome")
    assert _blocked(await _call(agent, "browser", **look))
    await _call(agent, "browser", action="click", ref="ref_1", target="chrome")
    assert not _blocked(await _call(agent, "browser", **look))



# ── The fleet: a spawn makes the next agent list new ──────────────────


class _Fleet(Tool):
    """The deck's agents: a spawn adds one (up a moment later), a list lists them."""

    name = "flight_deck"
    description = "fleet"
    parameters = {"type": "object", "properties": {"action": {"type": "string"},
                                                   "agent_name": {"type": "string"}}}

    def __init__(self) -> None:
        self.agents: list[str] = ["Maker"]

    async def execute(self, action: str = "", agent_name: str = "", **kwargs) -> ToolResult:
        if action == "spawn_agent":
            if agent_name == "Taken":
                return ToolResult(success=False, error="already exists")
            self.agents.append(agent_name)
            return ToolResult(success=True, content=f"{agent_name} spawned")
        if action == "list_agents":
            return ToolResult(success=True, content=", ".join(self.agents))
        return ToolResult(success=True, content=f"{action} ok")


async def test_listing_the_agents_after_spawning_them_is_new(agent):
    """An agent that spawned seven helpers and then listed them, to see them
    running, was told list_agents "already ran"."""
    agent.tools.register(_Fleet())
    first = await _call(agent, "flight_deck", action="list_agents")
    assert first[0]["content"] == "Maker"
    for i in range(1, 3):
        await _call(agent, "flight_deck", action="spawn_agent", agent_name=f"Helper-{i}")
    after = await _call(agent, "flight_deck", action="list_agents")
    assert not _blocked(after) and after[0]["content"] == "Maker, Helper-1, Helper-2"
    # Handing out work changes the list too (asleep agents wake).
    await _call(agent, "flight_deck", action="task", agent_name="")
    assert not _blocked(await _call(agent, "flight_deck", action="list_agents"))


async def test_listing_again_with_nothing_done_is_still_a_repeat(agent):
    agent.tools.register(_Fleet())
    await _call(agent, "flight_deck", action="list_agents")
    assert _blocked(await _call(agent, "flight_deck", action="list_agents"))
    # A spawn that failed changed nothing; a report doesn't either.
    await _call(agent, "flight_deck", action="spawn_agent", agent_name="Taken")
    await _call(agent, "flight_deck", action="report", agent_name="")
    assert _blocked(await _call(agent, "flight_deck", action="list_agents"))


def test_what_a_fleet_change_forgets():
    counts = {'flight_deck|{"action": "list_agents"}': 1,
              'flight_deck|{"action": "list_agents", "agent_name": ""}': 1,
              'colleagues|{"action": "list"}': 1,
              'colleagues|{"action": "list_inbox"}': 1,
              'flight_deck|{"action": "spawn_agent", "agent_name": "A"}': 1,
              'shell|{"command": "ls"}': 1}
    lg.forget_fleet_looks_after_change(counts, "list_agents")
    assert len(counts) == 6
    lg.forget_fleet_looks_after_change(counts, "spawn_agent")
    assert sorted(counts) == ['colleagues|{"action": "list_inbox"}',
                              'flight_deck|{"action": "spawn_agent", "agent_name": "A"}',
                              'shell|{"command": "ls"}']


# ── The person's Mac: a window changes when it is worked ──────────────

class _Mac(Tool):
    """A window with a counter: a press adds one, a look reads it."""

    name = "mac"
    description = "mac"
    parameters = {"type": "object", "properties": {"action": {"type": "string"}, "app": {"type": "string"},
                                                   "ref": {"type": "string"}, "steps": {"type": "array"}}}
    # As the real tool says of itself: the screen changes by itself, and by what the person does.
    answers_change = True

    def __init__(self) -> None:
        self.count = 0

    async def execute(self, action: str = "", ref: str = "", steps=None, **kwargs) -> ToolResult:
        if action == "press":
            if ref == "gone":
                return ToolResult(success=False, error="That isn't in the window any more.")
            self.count += 1
        if action == "batch":
            for step in steps or []:
                if step.get("ref") == "gone":
                    return ToolResult(success=False, error="Stopped at a step.")
                self.count += 1
        return ToolResult(success=True, content=f"count {self.count}")


async def test_looking_at_a_window_after_working_it_is_new(agent):
    """An agent that looked, typed and pressed in one batch, then looked again
    to see what its presses did, was told the look "already ran"."""
    agent.tools.register(_Mac())
    first = await _call(agent, "mac", action="look", app="Notes")
    assert first[0]["content"] == "count 0"
    # The batch and the look after it, asked for in one reply.
    both = await agent._handle_tool_calls([
        ToolCall(id="m-1", name="mac", arguments={"action": "batch", "app": "Notes",
                                                  "steps": [{"action": "press", "ref": "e1"},
                                                            {"action": "press", "ref": "e1"}]}),
        ToolCall(id="m-2", name="mac", arguments={"action": "look", "app": "Notes"})])
    assert not _blocked(both) and both[-1]["content"] == "count 2"
    # A batch that stopped half-way did its first step: the next look is new too.
    await _call(agent, "mac", action="batch", app="Notes",
                steps=[{"action": "press", "ref": "e1"}, {"action": "press", "ref": "gone"}])
    after = await _call(agent, "mac", action="look", app="Notes")
    assert not _blocked(after) and after[0]["content"] == "count 3"


async def test_the_same_look_later_in_a_turn_is_a_new_look(agent):
    """The person went to another desktop while an agent worked: its next picture failed, and when it asked
    which apps are open — as it had at the start of the turn — it was told that "already ran". A screen
    changes by itself and by what the person does, so only looks in between is no reason to refuse one."""
    agent.tools.register(_Mac())
    first = await _call(agent, "mac", action="apps")
    await _call(agent, "mac", action="look", app="Notes")
    await _call(agent, "mac", action="shot", app="Notes")
    again = await _call(agent, "mac", action="apps")
    assert not _blocked(first) and not _blocked(again)


async def test_the_very_same_call_again_and_again_is_still_a_loop(agent):
    agent.tools.register(_Mac())
    look = {"action": "look", "app": "Notes"}
    runs = [await _call(agent, "mac", **look) for _ in range(lg.LIVE_REPEATS + 1)]
    assert not any(_blocked(r) for r in runs[:-1])
    refused = _blocked(runs[-1])
    assert refused and "in a row" in refused[0]
    # Still refused while nothing else is done; another call in between, and it is a new look.
    assert _blocked(await _call(agent, "mac", **look))
    await _call(agent, "mac", action="apps")
    assert not _blocked(await _call(agent, "mac", **look))


async def test_a_tool_that_does_not_say_its_answers_change_keeps_the_turn_count(agent):
    class _Still(_Mac):
        name = "still"
        answers_change = False

    agent.tools.register(_Still())
    await _call(agent, "still", action="look", app="Notes")
    await _call(agent, "still", action="apps")
    assert _blocked(await _call(agent, "still", action="look", app="Notes"))


def test_the_mac_tool_says_its_answers_change():
    from captain_claw.tools.mac import MacTool

    assert MacTool.answers_change is True
    assert lg.answers_change({"mac": MacTool}, "mac") and not lg.answers_change({}, "mac")
    assert not lg.answers_change(None, "mac")


def test_what_an_act_on_the_mac_forgets():
    counts = {'mac|{"action": "look", "app": "Notes"}': 1,
              'mac|{"action": "find", "app": "Notes", "find": "Send"}': 1,
              'browser|{"action": "read_page"}': 1,
              'shell|{"command": "ls"}': 1}
    for look in sorted(lg.MAC_LOOK_ACTIONS):
        lg.forget_mac_looks_after_act(counts, look)
    assert len(counts) == 4
    lg.forget_mac_looks_after_act(counts, "wait")
    assert sorted(counts) == ['browser|{"action": "read_page"}', 'shell|{"command": "ls"}']


# ── In a whole turn: a write the tool refused ─────────────────────────

ROW = "Company {i}\tCountry\t2026-01-0{d}\tr1\tr2\tr3\tr4\tr5\tnote {i}"


def _fragment(*, short_row: int | None = None, start: int = 1) -> str:
    rows = []
    for i in range(start, start + 5):
        row = ROW.format(i=i, d=i % 9 + 1)
        if i == short_row:
            row = row.rsplit("\t", 1)[0]                     # a dropped field: 8 of 9
        rows.append(row)
    return "\n".join(rows) + "\n"


class _Fragments(LLMProvider):
    """Writes a fragment the row check refuses twice, fixes it, writes the next."""

    def __init__(self) -> None:
        self.steps = [
            ToolCall(id="w1", name="write", arguments={"path": "frag_028.tsv", "content": _fragment(short_row=3)}),
            ToolCall(id="w2", name="write", arguments={"path": "frag_028.tsv", "content": _fragment(short_row=4)}),
            ToolCall(id="w3", name="write", arguments={"path": "frag_028.tsv", "content": _fragment()}),
            ToolCall(id="w4", name="write", arguments={"path": "frag_029.tsv", "content": _fragment(start=6)}),
        ]
        self.calls = 0

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls += 1
        if self.steps:
            return LLMResponse(content="", tool_calls=[self.steps.pop(0)])
        return LLMResponse(content="Wrote fragments 028 and 029.")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


async def test_rows_refused_twice_then_fixed_get_no_stop(agent, tmp_path, monkeypatch):
    agent.workspace_base_path = agent.runtime_base_path = tmp_path  # the turn's workspace
    agent.provider = _Fragments()
    agent._build_env_now_text = lambda: ""

    reply = await agent.complete("Write the judged fragments 028 and 029 as TSV.")

    refusals = [m for m in agent.session.messages
                if m.get("role") == "tool" and "table_rows_mismatch" in str(m.get("content", ""))]
    assert len(refusals) == 2                                       # the real row check refused both
    stops = [m for m in agent.session.messages if "STOP — you have already written" in str(m.get("content", ""))]
    assert stops == []                                              # it came on the second refusal
    assert "Wrote fragments 028 and 029." in reply
    saved = {p.name: p.read_text() for p in tmp_path.rglob("frag_0*.tsv")}
    assert saved == {"frag_028.tsv": _fragment(), "frag_029.tsv": _fragment(start=6)}


# ── Unknown-tool hint: a made-up tool name gets a useful answer ────────

def test_unknown_tool_suggests_the_closest_real_tool() -> None:
    avail = ["shell", "web_search", "read", "write", "edit", "mac"]
    msg = lg.unknown_tool_message("powershell", avail, seen=1)
    assert "powershell" in msg
    assert "`shell`" in msg  # the closest real tool
    assert "does not exist" not in msg.lower() or "No tool named" in msg
    assert "STOP" not in msg  # first time is a gentle nudge


def test_unknown_tool_says_stop_once_the_name_repeats() -> None:
    avail = ["shell", "read", "write"]
    msg = lg.unknown_tool_message("powershell", avail, seen=2)
    assert msg.startswith("STOP")
    assert "`shell`" in msg
    assert "will not appear" in msg


def test_unknown_tool_with_no_near_match_points_to_search_tools() -> None:
    avail = ["shell", "read", "write", "mac"]
    msg = lg.unknown_tool_message("frobnicate_xyz", avail, seen=1)
    assert "search_tools" in msg
    assert "frobnicate_xyz" in msg


def test_unknown_tool_handles_an_empty_toolset() -> None:
    # list_tools can come back empty; the hint must not crash.
    msg = lg.unknown_tool_message("powershell", [], seen=1)
    assert "powershell" in msg
    assert "search_tools" in msg
