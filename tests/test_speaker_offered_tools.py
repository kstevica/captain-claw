"""What a member's or visitor's turn is offered: tool definitions that say the
limits their tool rules enforce (``speaker.offered_definitions``).

A refused call has already cost a model round trip — seconds each on a small
local model that every visitor of a public page shares. So the definitions a
member's or visitor's turn gets carry the limits up front: an ``action`` enum
keeps only what ``apply_tool_rules`` lets through, parameters their calls
never use are left out, and the file tools say where their paths may point.
The refusals stay the guard: every action a definition offers passes the
rule, every one it leaves out is still refused, and a call that ignores the
description is refused as before.
"""

from __future__ import annotations

import copy
import types
from pathlib import Path

import pytest

from captain_claw import speaker
from captain_claw.config import get_config
from captain_claw.llm import LLMProvider, LLMResponse
from captain_claw.speaker import PATH_REFUSED_PREFIX, SAVED_CATEGORIES, Principal, SpeakerRoots
from captain_claw.tools.anonymize import AnonymizeTool
from captain_claw.tools.conversation_topics import TopicsTool
from captain_claw.tools.custom_tools import CustomToolsTool
from captain_claw.tools.datastore import DatastoreTool
from captain_claw.tools.document_extract import (
    DocxExtractTool,
    PdfExtractTool,
    PptxExtractTool,
    XlsxExtractTool,
)
from captain_claw.tools.docx_tool import DocxTool
from captain_claw.tools.edit import EditTool
from captain_claw.tools.glob import GlobTool
from captain_claw.tools.grep import GrepTool
from captain_claw.tools.insights import InsightsTool
from captain_claw.tools.playbooks import PlaybooksTool
from captain_claw.tools.pptx_tool import PptxTool
from captain_claw.tools.read import ReadTool
from captain_claw.tools.typesense import TypesenseTool
from captain_claw.tools.vfs import VfsTool
from captain_claw.tools.visitor_memory import VisitorMemoryTool
from captain_claw.tools.visitor_schedule import VisitorScheduleTool
from captain_claw.tools.write import WriteTool
from captain_claw.tools.xlsx_tool import XlsxTool

AGENT_REF = "process:helper:0123456789abcdef"
MEMBER = Principal("u-member", "Ana", "Olga", "A", AGENT_REF)
VISITOR = Principal("u-visitor", "Guest", "Olga", "A", AGENT_REF, kind="public")
SLUG = "spk-session-1"

ACTION_TOOLS = (InsightsTool, PlaybooksTool, TopicsTool, DatastoreTool, TypesenseTool,
                EditTool, CustomToolsTool, AnonymizeTool, VisitorMemoryTool, VisitorScheduleTool)
FILE_TOOLS = (ReadTool, WriteTool, EditTool, GlobTool, GrepTool, PdfExtractTool,
              DocxExtractTool, XlsxExtractTool, PptxExtractTool, DocxTool, XlsxTool, PptxTool)
# The file tools whose own `path` text points at vfs: folders.
VFS_PATH_TOOLS = (ReadTool, WriteTool, EditTool, GrepTool, DocxTool, XlsxTool, PptxTool)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Nothing here may reach the real ~/.captain-claw or a real FD data dir."""
    import captain_claw.conversation_topics as _ct
    from captain_claw import session as _session

    home = tmp_path / "home"
    (home / ".captain-claw").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FD_DATA_DIR", str(tmp_path / "fd-data"))
    for var in ("CLAW_VFS_ROOT", "CLAW_VFS_USER", "FD_OWNER_ID", "FD_URL", "CLAW_WRITE_DIRECT"):
        monkeypatch.delenv(var, raising=False)
    cfg = get_config()
    for section, attr in (
        ("memory", "path"), ("session", "path"), ("insights", "db_path"),
        ("conversation_topics", "db_path"), ("nervous_system", "db_path"),
        ("sister_session", "db_path"), ("cognitive_metrics", "db_path"),
        ("datastore", "path"), ("autonomous_work", "db_path"),
    ):
        monkeypatch.setattr(getattr(cfg, section), attr, str(home / ".captain-claw" / f"{section}.db"))
    monkeypatch.setattr(_session, "_manager", _session.SessionManager(home / ".captain-claw" / "s.db"))
    monkeypatch.setattr(_ct, "_MANAGER", None)
    monkeypatch.setattr(speaker, "_IN_FLIGHT", 0)
    monkeypatch.setattr(speaker, "_MAIN_LOOP", None)
    return home


def _definition(cls) -> dict:
    return {"name": cls.name, "description": cls.description, "parameters": cls.parameters}


def _offered(cls, p: Principal, *, with_memory: bool = True) -> dict:
    defs = [_definition(cls)]
    if with_memory:
        defs.append(_definition(VisitorMemoryTool))
    return speaker.offered_definitions(defs, p)[0]


def _props(d: dict) -> dict:
    return d["parameters"]["properties"]


def _speaker_agent(p: Principal):
    return types.SimpleNamespace(
        _speaker_scoped=True, _speaker_principal=p, _turn_grant="",
        session=types.SimpleNamespace(id=SLUG),
    )


# ── the owner: nothing changes ───────────────────────────────────────


def test_the_owner_sees_every_definition_as_it_is():
    defs = [_definition(cls) for cls in ACTION_TOOLS + FILE_TOOLS]
    out = speaker.offered_definitions(defs, None)
    assert out == defs and all(a is b for a, b in zip(out, defs))
    assert speaker.prompt_description("insights", None, "own line") == "own line"


# ── actions: only what the rule lets through ─────────────────────────


@pytest.mark.parametrize("p", [MEMBER, VISITOR], ids=["member", "visitor"])
@pytest.mark.parametrize("cls", ACTION_TOOLS, ids=lambda c: c.name)
def test_every_offered_action_passes_the_rule_and_every_other_is_refused(p, cls):
    """The definitions and apply_tool_rules agree: an offered action is never
    refused (that would be the wasted round trip again), and an action left
    out of the enum is still refused when a model calls it anyway."""
    if cls in (VisitorMemoryTool, VisitorScheduleTool) and p is MEMBER:
        pytest.skip(f"{cls.name}: the registry never lists it on a member's turn")
    before = _props(_definition(cls))["action"]["enum"]
    offered = _props(_offered(cls, p))["action"]["enum"]
    assert offered and set(offered) <= set(before)
    agent = _speaker_agent(p)
    tok = speaker.bind(p)
    try:
        for action in before:
            # A deep-memory delete names what it deletes (by reference).
            _args, err = speaker.apply_tool_rules(
                cls.name, {"action": action, "reference": "r-1"}, agent)
            if action in offered:
                assert err is None, (cls.name, action, err)
            else:
                assert err, (cls.name, action)
    finally:
        speaker.reset(tok)


def test_a_visitor_reads_the_agents_learnings_and_nothing_more():
    insights = _offered(InsightsTool, VISITOR)
    assert _props(insights)["action"]["enum"] == ["search", "list"]
    assert set(_props(insights)) == {"action", "query", "category", "limit"}
    assert "Read-only" in insights["description"] and "add" not in insights["description"]
    # The note about this visitor goes to visitor_memory — when it is offered.
    assert "visitor_memory" in insights["description"]
    assert "visitor_memory" not in _offered(InsightsTool, VISITOR, with_memory=False)["description"]

    playbooks = _offered(PlaybooksTool, VISITOR)
    assert _props(playbooks)["action"]["enum"] == ["list", "search", "info"]
    assert set(_props(playbooks)) == {"action", "query", "playbook_id", "task_type"}
    assert "rate" not in str(playbooks) and "update" not in str(playbooks)


def test_a_member_gets_no_owner_only_parameters():
    insights = _offered(InsightsTool, MEMBER)
    assert _props(insights)["action"]["enum"] == ["search", "list", "add"]
    assert not {"include_members", "insight_id"} & set(_props(insights))
    assert "content" in _props(insights)                      # add still works
    playbooks = _props(_offered(PlaybooksTool, MEMBER))
    assert not {"include_members", "session_id", "script_ids"} & set(playbooks)
    assert playbooks["action"]["enum"] == ["add", "list", "search", "info", "rate"]
    topics = _offered(TopicsTool, MEMBER)
    assert _props(topics)["action"]["enum"] == ["search", "list", "get"]
    assert not {"include_members", "turns"} & set(_props(topics))
    assert "pin" not in topics["description"] and "recall" not in topics["description"]
    for cls in (DocxTool, XlsxTool):
        assert "author" not in _props(_offered(cls, MEMBER))      # the rule names them
    assert "undo" not in _props(_offered(EditTool, MEMBER))["action"]["enum"]


# ── file tools: where their paths may point ──────────────────────────


@pytest.mark.parametrize("cls", FILE_TOOLS, ids=lambda c: c.name)
def test_file_tools_say_what_a_visitor_and_a_member_can_reach(cls):
    visitor = _offered(cls, VISITOR)
    assert visitor["description"].endswith(speaker._VISITOR_FILES_NOTE)
    assert "saved/" in visitor["description"] and "knowledge/" in visitor["description"]
    member = _offered(cls, MEMBER)
    assert member["description"].endswith(speaker._MEMBER_FILES_NOTE)
    assert "vfs:<project>" in member["description"]


@pytest.mark.parametrize("cls", VFS_PATH_TOOLS, ids=lambda c: c.name)
def test_a_visitors_path_never_points_at_folders(cls):
    assert "vfs:" in _props(_definition(cls))["path"]["description"]
    path = _props(_offered(cls, VISITOR))["path"]["description"]
    assert "vfs:" not in path and "saved/" in path or "'saved'" in path


def test_the_vfs_tool_itself_gets_no_note():
    d = _definition(VfsTool)
    assert speaker.offered_definitions([d], MEMBER)[0] is d


def test_glob_searches_saved_without_a_root_and_offers_no_scope():
    """A root-less glob searches the speaker's saved/ files
    (apply_tool_rules): the root is optional, and said to default."""
    visitor = _offered(GlobTool, VISITOR)
    assert "scope" not in _props(visitor)
    assert visitor["parameters"]["required"] == ["pattern"]
    assert "(the default)" in _props(visitor)["root"]["description"]
    assert "vfs:<project>" not in str(_props(visitor))
    assert "'saved'" in _props(visitor)["root"]["description"]
    member = _offered(GlobTool, MEMBER)
    assert "scope" not in _props(member)
    # A member's vfs: pattern needs no root (a schema can't say "unless").
    assert member["parameters"]["required"] == ["pattern"]
    assert "vfs:<project>/<glob>" in _props(member)["pattern"]["description"]
    assert "'saved'" in _props(member)["root"]["description"]
    assert "the default" in _props(member)["root"]["description"]


def test_grep_needs_a_path():
    for p in (MEMBER, VISITOR):
        grep = _offered(GrepTool, p)
        assert grep["parameters"]["required"] == ["pattern", "path"]
        assert "default workspace root" not in grep["description"]


@pytest.mark.parametrize("name,fixes", sorted(speaker._DESCRIPTION_FIXES.items()))
def test_description_fixes_still_match_the_tools_own_text(name, fixes):
    """A fix whose phrase left the tool's description does nothing: pinned."""
    cls = {c.name: c for c in FILE_TOOLS}[name]
    for old, _new in fixes:
        assert old in cls.description
        for p in (MEMBER, VISITOR):
            assert old not in _offered(cls, p)["description"]


# ── never the registry's own definitions; never raises ───────────────


def test_the_registrys_definitions_are_never_changed():
    defs = [_definition(cls) for cls in ACTION_TOOLS + FILE_TOOLS]
    before = copy.deepcopy(defs)
    for p in (MEMBER, VISITOR):
        speaker.offered_definitions(defs, p)
    assert defs == before
    assert _props(_definition(InsightsTool))["action"]["enum"] == [
        "search", "list", "add", "update", "delete"]


def test_odd_definitions_pass_through():
    odd = [None, "glob", {"name": 3}, {"name": "glob", "parameters": "bad"},
           {"name": "insights", "parameters": {"properties": {"action": {"enum": ["nope"]}}}}]
    out = speaker.offered_definitions(odd, VISITOR)
    assert len(out) == len(odd) and out[:3] == odd[:3]
    # Never an empty enum (a schema nothing could satisfy): left as it was.
    assert out[4]["parameters"]["properties"]["action"]["enum"] == ["nope"]
    assert speaker.offered_definitions(None, VISITOR) == []


# ── the guard: what the descriptions suggest passes, the rest is refused ──


@pytest.fixture
def roots(tmp_path):
    ws = (tmp_path / "workspace").resolve()
    saved = ws / "saved"
    (saved / "tmp" / SLUG).mkdir(parents=True)
    (saved / "tmp" / SLUG / "notes.md").write_text("visitor notes\n")
    (ws / "knowledge").mkdir()
    (ws / "knowledge" / "INDEX.md").write_text("owner knowledge\n")
    member_vfs = (tmp_path / "vfs" / "u-member").resolve()
    member_vfs.mkdir(parents=True)

    def make(p: Principal) -> SpeakerRoots:
        public = speaker.is_public_principal(p)
        return SpeakerRoots(
            vfs_root=None if public else member_vfs, saved_base=saved, session_slug=SLUG,
            saved_roots=tuple((saved / c / SLUG).resolve() for c in sorted(SAVED_CATEGORIES)),
            runtime_base=ws, speaker_id=p.speaker_id, public=public,
        )
    return make


@pytest.mark.parametrize("p", [MEMBER, VISITOR], ids=["member", "visitor"])
def test_the_roots_the_descriptions_suggest_pass_the_path_rules(roots, p):
    r = roots(p)
    for name, args in (("glob", {"pattern": "**/*.md", "root": "saved"}),
                       ("grep", {"pattern": "notes", "path": "saved"}),
                       ("read", {"path": f"saved/tmp/{SLUG}/notes.md"})):
        _args, err = speaker.check_tool_paths(name, args, r)
        assert err is None, (name, err)


@pytest.mark.parametrize("p", [MEMBER, VISITOR], ids=["member", "visitor"])
def test_the_refusals_stay(roots, p):
    r = roots(p)
    _a, err = speaker.check_tool_paths("glob", {"pattern": "knowledge/**"}, r)
    assert err == PATH_REFUSED_PREFIX + "give a root folder or a vfs: pattern"
    _a, err = speaker.check_tool_paths("read", {"path": "knowledge/INDEX.md"}, r)
    assert err and err.startswith(PATH_REFUSED_PREFIX)


def test_a_visitors_refusal_never_points_at_folders(roots):
    """A visitor has no vfs: folders: "only your VFS folders …" sent their
    next call to vfs: and bought a second refusal."""
    _a, err = speaker.check_tool_paths("read", {"path": "knowledge/INDEX.md"}, roots(VISITOR))
    assert "vfs:" not in err and "saved/" in err
    _a, err = speaker.check_tool_paths("write", {"path": "../x.md", "content": "x"}, roots(VISITOR))
    assert err and "vfs:" not in err
    _a, err = speaker.check_tool_paths("read", {"path": "knowledge/INDEX.md"}, roots(MEMBER))
    assert "vfs:<project>" in err                              # a member keeps theirs


# ── the agent: what the model is actually sent ───────────────────────


class _Provider(LLMProvider):
    def __init__(self):
        self.tools_seen: list[list[dict]] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.tools_seen.append(list(tools or []))
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text):
        return len(text.split()) or 1


def _agent(monkeypatch, tmp_path, provider=None, *, use_micro=False):
    import captain_claw.agent_context_mixin as acm
    from captain_claw.agent import Agent
    from captain_claw.instructions import InstructionLoader
    from captain_claw.session import Session

    monkeypatch.setattr("captain_claw.tools.registry._registry", None)
    agent = Agent(provider=provider or _Provider())
    agent.session = Session(id="s-visitor", name="spk-guest-A")
    agent.instructions = InstructionLoader(
        base_dir=Path(acm.__file__).resolve().parent / "instructions",
        personal_dir=tmp_path / "personal",
    )
    agent.instructions.use_micro = use_micro
    agent._build_playbook_context_note_sync = lambda q: ""
    agent._initialized = True
    agent.memory = None
    for cls in (InsightsTool, PlaybooksTool, GlobTool, ReadTool):
        agent.tools.register(cls())
    return agent


@pytest.fixture
async def closes_stores():
    """A real Agent turn opens aiosqlite stores (insights, datastore, …) whose
    worker threads would keep pytest from exiting: close them afterwards."""
    yield
    import gc

    import aiosqlite

    for obj in gc.get_objects():
        if isinstance(obj, aiosqlite.Connection):
            try:
                await obj.close()
            except Exception:
                pass


def _as_speaker(agent, p: Principal):
    agent._speaker_scoped = True
    agent._speaker_principal = p
    agent._speaker_profile = ("", "")
    return agent


async def test_a_visitors_turn_sends_the_offered_definitions(monkeypatch, tmp_path, closes_stores):
    provider = _Provider()
    agent = _as_speaker(_agent(monkeypatch, tmp_path, provider), VISITOR)
    agent.tools.register_speaker_session(agent.session.id)
    tok = speaker.bind(VISITOR)
    try:
        assert await agent.complete("what do you know about decks?") == "ok"
    finally:
        speaker.reset(tok)
    assert provider.tools_seen
    sent = {d["name"]: d for d in provider.tools_seen[0]}
    assert _props(sent["insights"])["action"]["enum"] == ["search", "list"]
    assert sent["glob"]["parameters"]["required"] == ["pattern"]
    assert sent["read"]["description"].endswith(speaker._VISITOR_FILES_NOTE)


async def test_the_owners_turn_sends_the_tools_as_they_are(monkeypatch, tmp_path, closes_stores):
    provider = _Provider()
    agent = _agent(monkeypatch, tmp_path, provider)
    assert await agent.complete("what do you know about decks?") == "ok"
    sent = {d["name"]: d for d in provider.tools_seen[0]}
    assert _props(sent["insights"])["action"]["enum"] == ["search", "list", "add", "update", "delete"]
    assert "scope" in _props(sent["glob"])


@pytest.mark.parametrize("use_micro", [False, True], ids=["full", "eco"])
def test_the_prompts_tool_list_says_the_limits(monkeypatch, tmp_path, use_micro):
    """Eco mode may send no definition at all: the line is what the model has."""
    agent = _agent(monkeypatch, tmp_path, use_micro=use_micro)
    owner = agent._build_tool_list()
    assert "insights: search, list; read-only" not in owner

    visitor = _as_speaker(agent, VISITOR)._build_tool_list()
    assert "read the agent's insights: search, list; read-only" in visitor
    assert "find this visitor's own files (under saved/)" in visitor
    assert "only this visitor's own saved/ files" in visitor
    assert "update" not in visitor and "delete" not in visitor

    member = _as_speaker(agent, MEMBER)._build_tool_list()
    assert "search, list, add; only the owner changes them" in member
    assert "this member's own saved/ files (the default) or a vfs: pattern" in member


def test_a_visitor_is_offered_their_own_chrome_and_what_the_rule_lets_through():
    from captain_claw.tools.browser import BrowserTool

    before = _definition(BrowserTool)
    offered = _offered(BrowserTool, VISITOR)
    props = _props(offered)
    assert props["target"]["enum"] == ["chrome"]
    assert set(props) <= speaker._VISITOR_BROWSER_PARAMS
    assert "OWN Chrome" in offered["description"] and "headless" not in offered["description"].lower()
    enum = props["action"]["enum"]
    assert enum and set(enum) <= speaker.VISITOR_BROWSER_ACTIONS
    tok = speaker.bind(VISITOR)
    try:
        for action in _props(before)["action"]["enum"]:
            _args, err = speaker.apply_tool_rules("browser", {"action": action}, None)
            assert (err is None) == (action in enum), (action, err)
    finally:
        speaker.reset(tok)


# ── visualize: a visitor's picture of the HTML visual the agent made ──


def test_a_visitor_is_offered_visualize_with_their_own_output_path():
    """A visitor asked for a picture of an HTML timeline; with no visualize the
    agent tried the browser (their own Chrome) and asked them to connect it
    (Studio, 2026-12-11). Now it is theirs, writing to their saved/ files."""
    from captain_claw.tools.visualize import VisualizeTool

    assert "visualize" in speaker.allowed_tools(VISITOR)
    assert "visualize" in speaker.allowed_tools(MEMBER)
    d = _offered(VisualizeTool, VISITOR)
    assert "this visitor's earlier render" in _props(d)["output_path"]["description"]
    assert {"html", "title", "libraries", "output_path"} <= set(_props(d))
    # The owner's definition is the tool's own.
    assert speaker.offered_definitions([_definition(VisualizeTool)], None)[0] == _definition(VisualizeTool)
    # The visitor's browser points picture-making at visualize.
    assert "visualize, not this" in speaker._VISITOR_DESCRIPTIONS["browser"]
    assert "SVG" in speaker._VISITOR_PROMPT_LINES["visualize"]
