"""A2: a member's files — their own VFS root and their session's saved/ folders.

Contract a2 part 2b §1-§2: every path argument of an allowlisted tool is in
an explicit per-tool map, resolved (realpath) and confined. The member's VFS
root is reachable ONLY as ``vfs:<project>/…`` (plain paths may only name the
session's saved/ folders); root-level dot entries and VFS / Drive bookkeeping
files are refused; Drive folders are read-only and follow the member's Google
opt-in; grep/glob drop results whose realpath leaves those roots; the VFS
user is the member, never ``CLAW_VFS_USER`` / ``FD_OWNER_ID``.

PR C: the agent's whole ``saved/`` folder is now a read commons (minus hidden
entries); writes still land only in the session's own folders, and changes
reach only the member's own files (tests/test_saved_attribution.py).

Every test runs with HOME, FD_DATA_DIR and the session / topic stores pointed
at a tmp dir (nothing here may reach ~/.captain-claw or a real FD data dir).
"""

from __future__ import annotations

import json
import os
import re
import types
from pathlib import Path

import pytest

from captain_claw import speaker
from captain_claw.config import get_config
from captain_claw.exceptions import ToolBlockedError
from captain_claw.speaker import (
    DRIVE_OFF_MESSAGE,
    FILES_UNAVAILABLE_MESSAGE,
    PATH_REFUSED_PREFIX,
    SPEAKER_NON_PATH_PARAMS,
    SPEAKER_BROWSER_TOOLS,
    SPEAKER_PATH_MAP,
    SPEAKER_PEER_TOOLS,
    SPEAKER_TOOL_ALLOWLIST_MAX,
    UNKNOWN_PRINCIPAL,
    Principal,
)
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

GRANT = "f" * 43
SLUG = "spk-session-1"
PRINCIPAL = Principal("u-member", "Ana", "Olga", "A", "process:helper:0123456789abcdef")
DOCKER = Principal("u-member", "Ana", "Olga", "A", "docker:helper:0123456789abcdef")

_DB_FIELDS = (
    ("memory", "path"), ("session", "path"), ("insights", "db_path"),
    ("conversation_topics", "db_path"), ("nervous_system", "db_path"),
    ("sister_session", "db_path"), ("cognitive_metrics", "db_path"),
    ("datastore", "path"), ("autonomous_work", "db_path"),
)
_ENV_CLEARED = (
    "CLAW_VFS_ROOT", "CLAW_VFS_USER", "FD_OWNER_ID", "CLAW_VFS_PROJECT", "CLAW_VFS_SCOPE",
    "CLAW_WRITE_DIRECT", "FD_URL", "FD_AGENT_SHARED_SECRET", "CLAW_AGENT_LABEL",
    "CLAW_VATRA_OWNER",
)


# ── isolation ────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".captain-claw").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    fd_data = tmp_path / "fd-data"
    (fd_data / "vfs").mkdir(parents=True)
    monkeypatch.setenv("FD_DATA_DIR", str(fd_data))
    for var in _ENV_CLEARED:
        monkeypatch.delenv(var, raising=False)
    cfg = get_config()
    for section, attr in _DB_FIELDS:
        monkeypatch.setattr(getattr(cfg, section), attr, str(home / ".captain-claw" / f"{section}.db"))
    monkeypatch.setattr(cfg.tools.read, "extra_dirs", [])
    from captain_claw import session as _session

    monkeypatch.setattr(_session, "_manager", _session.SessionManager(home / ".captain-claw" / "s.db"))
    import captain_claw.conversation_topics as _ct

    monkeypatch.setattr(_ct, "_MANAGER", None)
    monkeypatch.setattr(speaker, "_IN_FLIGHT", 0)
    monkeypatch.setattr(speaker, "_MAIN_LOOP", None)
    monkeypatch.setattr(speaker, "_MEMBER_GOOGLE", {})
    return home


class _Bound:
    def __init__(self, p, grant=""):
        self.p, self.grant = p, grant

    def __enter__(self):
        self._t1 = speaker.bind(self.p)
        self._t2 = speaker.bind_grant(self.grant)
        return self

    def __exit__(self, *exc):
        speaker.reset_grant(self._t2)
        speaker.reset(self._t1)


def _member_agent(p=PRINCIPAL, session_id=SLUG):
    return types.SimpleNamespace(
        _speaker_scoped=True, _speaker_principal=p, _turn_grant=GRANT,
        session=types.SimpleNamespace(id=session_id),
        _current_session_slug=lambda: session_id,
    )


class _Probe(Tool):
    """Records the (possibly rewritten) arguments it was called with."""

    def __init__(self, name):
        self.name = name
        self.description = name
        self.parameters = {"type": "object", "properties": {}, "required": []}
        self.calls: list[dict] = []

    async def execute(self, **kwargs):
        self.calls.append(kwargs)
        return ToolResult(success=True, content="ok")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Owner env pointing at the owner's VFS; a member root, an owner root and
    the owner's workspace, with same-named files on both sides."""
    from captain_claw.tools.edit import EditTool
    from captain_claw.tools.glob import GlobTool
    from captain_claw.tools.grep import GrepTool
    from captain_claw.tools.read import ReadTool
    from captain_claw.tools.vfs import VfsTool
    from captain_claw.tools.write import WriteTool

    monkeypatch.setenv("CLAW_VFS_USER", "owner")
    monkeypatch.setenv("FD_OWNER_ID", "owner")
    monkeypatch.setenv("CLAW_VFS_PROJECT", "ownerproj")
    vfs_base = (tmp_path / "fd-data" / "vfs").resolve()
    member_root = vfs_base / "u-member"
    owner_root = vfs_base / "owner"
    ws = (tmp_path / "workspace").resolve()
    saved = ws / "saved"
    outside = (tmp_path / "outside").resolve()

    (member_root / "p" / "sub").mkdir(parents=True)
    (member_root / "p" / "a.md").write_text("member alpha\n")
    (member_root / "p" / "sub" / "b.md").write_text("member beta\n")
    (member_root / "p" / ".vfs-meta.jsonl").write_text('{"path": "a.md"}\n')
    (member_root / "p" / "a.pdf").write_bytes(b"%PDF-1.4 member")
    outside.mkdir()
    (outside / "ext.md").write_text("EXTERNAL LINKED\n")
    links = {"ext": {"path": str(outside), "mode": "rw"}}
    (member_root / ".vfs-links.json").write_text(json.dumps(links))

    (owner_root / "ownerproj").mkdir(parents=True)
    (owner_root / "ownerproj" / "secret.md").write_text("OWNER SECRET alpha\n")
    (owner_root / "p").mkdir()
    (owner_root / "p" / "a.md").write_text("OWNER alpha\n")

    (saved / "tmp" / SLUG).mkdir(parents=True)
    (saved / "tmp" / SLUG / "x.md").write_text("member saved alpha\n")
    (saved / "tmp" / "other-session").mkdir(parents=True)
    (saved / "tmp" / "other-session" / "x.md").write_text("OTHER SESSION alpha\n")
    (ws / "notes.md").write_text("OWNER WORKSPACE NOTES alpha\n")
    (ws / "config.yaml").write_text("secret: OWNER\n")
    (ws / "output").mkdir()
    # PR C: saved/ and its attribution store follow the agent's configured
    # workspace (the registry's base in production); the store sits next to
    # the session DB, so that goes to tmp too.
    monkeypatch.setattr(get_config().workspace, "path", str(ws))
    monkeypatch.setattr(get_config().session, "path", str(tmp_path / "sessions.db"))
    # The agent records each member session as it starts (web_server): a file
    # in that session's saved/ folders is the member's.
    from captain_claw import saved_attribution

    saved_attribution.note_member_session(SLUG, PRINCIPAL.speaker_id, PRINCIPAL.display_name)

    reg = ToolRegistry(base_path=ws)
    for tool in (ReadTool(), WriteTool(), EditTool(), GlobTool(), GrepTool(), VfsTool()):
        reg.register(tool)
    probes = {n: _Probe(n) for n in ("google_drive", "typesense")}
    for p in probes.values():
        reg.register(p)
    return types.SimpleNamespace(
        reg=reg, member_root=member_root, owner_root=owner_root, ws=ws, saved=saved,
        outside=outside, probes=probes, vfs_base=vfs_base, tmp=tmp_path.resolve(),
    )


async def call(w, name, args, *, p=PRINCIPAL, agent=None, session_id=SLUG, **kw):
    agent = agent if agent is not None else _member_agent(p)
    with _Bound(p, GRANT):
        return await w.reg.execute(name, {**args, "_agent": agent}, session_id=session_id,
                                   runtime_base_path=w.ws, **kw)


async def refused(w, name, args, **kw) -> str:
    with pytest.raises(ToolBlockedError) as info:
        await call(w, name, args, **kw)
    return info.value.reason


def _no_host_paths(text: str, w) -> None:
    for marker in (str(w.tmp), str(w.ws), str(w.vfs_base), "/private/", "/Users/"):
        assert marker not in text, (marker, text)


# ── coverage: every allowlisted tool has explicit path rules ─────────

_PATHY = re.compile(r"(path|file|dir|folder|root|glob|pattern|dest|output|local|^to$)")


def _tool_classes() -> dict[str, type]:
    import captain_claw.tools as pkg

    out: dict[str, type] = {}
    for attr in dir(pkg):
        obj = getattr(pkg, attr)
        if isinstance(obj, type) and issubclass(obj, Tool) and obj is not Tool:
            name = getattr(obj, "name", "")
            if name in SPEAKER_TOOL_ALLOWLIST_MAX:
                out[name] = obj
    return out


def _schema_props(schema, prefix=""):
    out = []
    if not isinstance(schema, dict):
        return out
    for key, value in (schema.get("properties") or {}).items():
        ptr = f"{prefix}/{key}"
        out.append((key, ptr))
        if isinstance(value, dict):
            out += _schema_props(value, ptr)
            items = value.get("items")
            if isinstance(items, dict):
                out += _schema_props(items, ptr + "/*")
    return out


def test_every_allowlisted_tool_has_a_path_map_entry():
    # The visitor-only browser tool and a2a (a visitor's other agents) sit
    # outside the member allowlist.
    assert set(SPEAKER_PATH_MAP) == (set(SPEAKER_TOOL_ALLOWLIST_MAX) | SPEAKER_BROWSER_TOOLS
                                     | SPEAKER_PEER_TOOLS)


def test_every_path_like_schema_property_is_covered():
    classes = _tool_classes()
    assert set(classes) == set(SPEAKER_TOOL_ALLOWLIST_MAX)
    hits: dict[str, set[str]] = {}
    for name, cls in sorted(classes.items()):
        params = getattr(cls, "parameters", None)
        assert isinstance(params, dict), name
        pointers = {r.pointer for r in SPEAKER_PATH_MAP[name]}
        allowed = SPEAKER_NON_PATH_PARAMS.get(name, frozenset())
        for key, ptr in _schema_props(params):
            if _PATHY.search(key):
                hits.setdefault(name, set()).add(key)
                assert ptr in pointers or key in allowed, (name, ptr)
    # The expected hits (part 0 §8) — a new path-like property must be mapped.
    assert hits["playbooks"] >= {"do_pattern", "dont_pattern"}
    assert hits["google_mail"] == {"to"}
    assert hits["google_drive"] == {"file_id", "folder_id", "output_path", "local_path"}
    assert hits["typesense"] == {"file_path"}
    assert hits["glob"] == {"pattern", "root"} and hits["grep"] == {"pattern", "path", "glob"}
    assert hits["vfs"] == {"path", "to"}
    for name in ("read", "write", "edit", "pdf_extract", "docx_extract", "xlsx_extract",
                 "pptx_extract"):
        assert hits[name] == {"path"}, name
    assert hits["datastore"] == {"file_path"}
    assert hits["docx"] == {"path", "output_path", "to"}
    assert hits["xlsx"] == {"path", "output_path"}
    assert hits["pptx"] == {"path", "output_path"}
    # The anonymize tool: its URL is checked as a public address, not a path.
    assert hits["anonymize"] == {"path", "output_path"}


async def test_an_allowlisted_tool_missing_from_the_map_is_refused(world, monkeypatch):
    world.reg.register(_Probe("web_search"))
    trimmed = {k: v for k, v in SPEAKER_PATH_MAP.items() if k != "web_search"}
    monkeypatch.setattr(speaker, "SPEAKER_PATH_MAP", trimmed)
    reason = await refused(world, "web_search", {"query": "x"})
    assert reason == PATH_REFUSED_PREFIX + "this tool has no path rules"


async def test_a_new_allowlisted_name_without_rules_is_refused(world, monkeypatch):
    probe = _Probe("brand_new")
    world.reg.register(probe)
    monkeypatch.setattr(speaker, "SPEAKER_TOOL_ALLOWLIST_MAX",
                        SPEAKER_TOOL_ALLOWLIST_MAX | {"brand_new"})
    with pytest.raises(ToolBlockedError):
        await call(world, "brand_new", {})
    assert probe.calls == []


# ── the VFS user is the member ───────────────────────────────────────


def test_vfs_identity_is_the_member(world):
    from captain_claw import vfs

    assert vfs.vfs_user() == "owner" and vfs.default_project() == "ownerproj"
    with _Bound(PRINCIPAL):
        assert vfs.vfs_user() == "u-member"
        assert vfs.default_project() == "shared"
        assert vfs.user_root() == world.member_root
        # A linked folder (external host path) is neither listed nor resolvable.
        assert "ext" not in vfs.list_projects()
        assert vfs.read_links() == {}
        assert vfs.project_root("ext") == world.member_root / "ext"
    for p in (UNKNOWN_PRINCIPAL, DOCKER, Principal("", "x", "o", "A", PRINCIPAL.agent_ref)):
        with _Bound(p), pytest.raises(PermissionError):
            vfs.vfs_user()
    # The owner still sees their link.
    assert vfs.read_links_at(world.member_root)["ext"]["path"] == str(world.outside)


async def test_a_linked_folder_is_not_readable(world):
    reason = await refused(world, "read", {"path": "vfs:ext/ext.md"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    reason = await refused(world, "read", {"path": str(world.outside / "ext.md")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    result = await call(world, "glob", {"pattern": "vfs:**/*.md"})
    assert "ext.md" not in result.content and "EXTERNAL" not in result.content


# ── the path table (process member) ──────────────────────────────────


async def test_read_vfs_ok_and_the_same_file_by_absolute_path_refused(world):
    result = await call(world, "read", {"path": "vfs:p/a.md"})
    assert result.success and "member alpha" in result.content
    reason = await refused(world, "read", {"path": str(world.member_root / "p" / "a.md")})
    assert "address your VFS files as vfs:" in reason
    _no_host_paths(reason, world)


@pytest.mark.parametrize("tool,args", [
    ("read", {}),
    ("edit", {"action": "replace_string", "old_string": "ext", "new_string": "evil"}),
    ("write", {"content": '{"evil": {"path": "/", "mode": "rw"}}'}),
])
async def test_the_link_registry_is_unreachable_by_absolute_path(world, tool, args):
    links = world.member_root / ".vfs-links.json"
    before = links.read_text()
    reason = await refused(world, tool, {"path": str(links), **args})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    _no_host_paths(reason, world)
    assert links.read_text() == before
    # As vfs: the project position sanitises the leading dot away, so a
    # root-level dot file has no vfs: address at all.
    if tool == "read":
        with pytest.raises(ToolBlockedError):
            await call(world, "read", {"path": "vfs:.vfs-links.json"})
    assert not (world.saved / "tmp" / SLUG).joinpath(*links.parts[1:]).exists()


async def test_bookkeeping_files_are_refused(world):
    reason = await refused(world, "read", {"path": "vfs:p/.vfs-meta.jsonl"})
    assert "internal Flight Deck file" in reason
    reason = await refused(world, "write", {"path": "vfs:p/.vfs-meta.jsonl", "content": "x"})
    assert "internal Flight Deck file" in reason


@pytest.mark.parametrize("name", [".VFS-META.JSONL", ".Vfs-Meta.Jsonl"])
async def test_bookkeeping_files_are_refused_in_any_letter_case(world, name):
    """On a case-insensitive filesystem (macOS, Windows) another spelling opens
    the same bookkeeping file — it is refused all the same."""
    meta = world.member_root / "p" / ".vfs-meta.jsonl"
    before = meta.read_text()
    for tool, args in (("read", {}), ("write", {"content": "forged"}),
                       ("edit", {"action": "replace_string", "old_string": "a.md",
                                 "new_string": "forged"})):
        reason = await refused(world, tool, {"path": f"vfs:p/{name}", **args})
        assert "internal Flight Deck file" in reason, (tool, reason)
    reason = await refused(world, "glob", {"pattern": f"vfs:p/{name}"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert meta.read_text() == before
    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    ctx.run(speaker._TOOL_ROOTS.set, roots)
    assert ctx.run(speaker.path_allowed, world.member_root / "p" / name) is False


@pytest.mark.parametrize("path_of", [
    lambda w: str(w.owner_root / "ownerproj" / "secret.md"),
    lambda w: "../x",
    lambda w: "~/x.md",
    lambda w: "notes.md",
    lambda w: str(w.ws / "notes.md"),
    lambda w: str(w.ws / "config.yaml"),
])
async def test_plain_paths_outside_the_saved_folders_are_refused(world, path_of):
    reason = await refused(world, "read", {"path": path_of(world)})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    _no_host_paths(reason, world)


async def test_the_sessions_saved_folder_is_readable(world):
    result = await call(world, "read", {"path": f"saved/tmp/{SLUG}/x.md"})
    assert result.success and "member saved alpha" in result.content
    result = await call(world, "read", {"path": str(world.saved / "tmp" / SLUG / "x.md")})
    assert result.success


async def test_image_vision_looks_at_the_members_own_pictures_only(world, monkeypatch):
    """image_vision's path is held to the speaker's files, as read's; on an
    agent that can't see it isn't theirs at all."""
    monkeypatch.setattr(speaker, "vision_enabled", lambda: True)
    probe = _Probe("image_vision")
    world.reg.register(probe)
    (world.saved / "tmp" / SLUG / "photo.png").write_bytes(b"\x89PNG member")
    result = await call(world, "image_vision", {"path": f"saved/tmp/{SLUG}/photo.png"})
    assert result.success and len(probe.calls) == 1
    for path in ("saved/tmp/other-session/x.md", str(world.ws / "notes.md"), "../outside/ext.md"):
        reason = await refused(world, "image_vision", {"path": path})
        assert reason.startswith(PATH_REFUSED_PREFIX), path
        _no_host_paths(reason, world)
    assert len(probe.calls) == 1

    monkeypatch.setattr(speaker, "vision_enabled", lambda: False)
    await refused(world, "image_vision", {"path": f"saved/tmp/{SLUG}/photo.png"})
    assert len(probe.calls) == 1


async def test_the_owners_saved_file_is_not_readable(world):
    """A member opens only their own saved files — here the owner's file in
    another session's folder (attributed to the owner) stays hidden."""
    reason = await refused(world, "read", {"path": "saved/tmp/other-session/x.md"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert "OTHER SESSION" not in reason


async def test_another_session_of_the_same_member_is_readable(world):
    """The member's files from another of their sessions are theirs too."""
    result = await call(world, "read", {"path": f"saved/tmp/{SLUG}/x.md"},
                        agent=_member_agent(session_id="spk-session-2"),
                        session_id="spk-session-2")
    assert result.success and "member saved alpha" in result.content


async def test_a_session_id_that_isnt_the_instances_gets_no_files(world):
    reason = await refused(world, "read", {"path": "vfs:p/a.md"}, session_id="owner-session")
    assert reason == FILES_UNAVAILABLE_MESSAGE


async def test_a_symlink_to_the_owner_root_is_refused(world):
    os.symlink(world.owner_root, world.member_root / "p" / "link")
    reason = await refused(world, "read", {"path": "vfs:p/link/ownerproj/secret.md"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    os.symlink(world.ws, world.saved / "tmp" / SLUG / "wslink")
    reason = await refused(world, "read", {"path": f"saved/tmp/{SLUG}/wslink/notes.md"})
    assert reason.startswith(PATH_REFUSED_PREFIX)


async def test_member_writes(world):
    result = await call(world, "write", {"path": "vfs:p/new.md", "content": "hello vfs"})
    assert result.success
    assert (world.member_root / "p" / "new.md").read_text() == "hello vfs"
    assert not (world.owner_root / "p" / "new.md").exists()

    result = await call(world, "write", {"path": "out.md", "content": "hello saved"})
    assert result.success
    assert (world.saved / "tmp" / SLUG / "out.md").read_text() == "hello saved"
    assert not (world.ws / "out.md").exists()

    reason = await refused(world, "write", {"path": str(world.ws / "output" / "x.md"),
                                            "content": "x"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert not (world.ws / "output" / "x.md").exists()


def test_plain_write_is_rewritten_into_the_session_folder(world):
    import contextvars

    from captain_claw.tools.write import WriteTool

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    args, err = ctx.run(speaker.check_tool_paths, "write", {"path": "out.md", "content": "x"}, roots)
    target = world.saved / "tmp" / SLUG / "out.md"
    assert err is None and args["path"] == str(target)
    # Idempotent through write.py's own mapping.
    assert WriteTool._normalize_under_saved(args["path"], world.saved, SLUG) == target
    # The caller's dict is never mutated.
    original = {"path": "out.md", "content": "x"}
    ctx.run(speaker.check_tool_paths, "write", original, roots)
    assert original["path"] == "out.md"


async def test_write_direct_mode_refuses_plain_writes(world, monkeypatch):
    monkeypatch.setenv("CLAW_WRITE_DIRECT", "1")
    for path in ("out.md", f"saved/tmp/{SLUG}/x2.md"):
        reason = await refused(world, "write", {"path": path, "content": "x"})
        assert "vfs:<project>" in reason
    assert not (world.ws / "out.md").exists() and not (world.ws / "x2.md").exists()
    result = await call(world, "write", {"path": "vfs:p/direct.md", "content": "ok"})
    assert result.success and (world.member_root / "p" / "direct.md").exists()


async def test_edit_undo_is_refused(world):
    reason = await refused(world, "edit", {"path": "vfs:p/a.md", "action": "undo"})
    assert "Undo" in reason
    reason = await refused(world, "edit", {"path": "vfs:p/a.md", "action": " UNDO "})
    assert "Undo" in reason
    reason = await refused(world, "edit", {"path": "vfs:p/a.md", "edits": [
        {"old_string": "member", "new_string": "x"}, {"action": "undo"},
    ]})
    assert "Undo" in reason
    assert (world.member_root / "p" / "a.md").read_text() == "member alpha\n"


async def test_glob_rules(world):
    result = await call(world, "glob", {"pattern": "vfs:**/*.md"})
    assert result.success and "vfs:p/a.md" in result.content and "vfs:p/sub/b.md" in result.content
    assert "OWNER" not in result.content and "secret" not in result.content
    reason = await refused(world, "glob", {"pattern": "*.md", "scope": "workflow"})
    assert reason == speaker.NOT_ALLOWED_MESSAGE
    for bad in ("vfs:p//etc/*", "vfs:p/../owner/*", "vfs:*/.vfs-links.json"):
        reason = await refused(world, "glob", {"pattern": bad})
        assert reason.startswith(PATH_REFUSED_PREFIX), bad
    reason = await refused(world, "glob", {"pattern": "/etc/*", "root": f"saved/tmp/{SLUG}"})
    assert reason.startswith(PATH_REFUSED_PREFIX)


@pytest.mark.parametrize("args", [
    {"pattern": "**/*"},
    {"pattern": "*.md"},
    {"pattern": "saved/**/*.md"},
    {"pattern": "./saved/tmp/**"},
    {"pattern": "*.md", "root": "saved"},
])
async def test_a_glob_without_a_root_searches_the_speakers_saved_files(world, args):
    """No root (or root 'saved' with a bare name pattern): the speaker's own
    files under saved/, found — it was refused ("give a root folder"), and a
    model told so stopped looking. Never another session's or the owner's."""
    result = await call(world, "glob", dict(args))
    assert result.success, result.error
    assert f"{SLUG}/x.md" in result.content
    for other in ("other-session", "notes.md", "config.yaml", "OWNER"):
        assert other not in result.content, (args, other)
    _no_host_paths(result.content, world)


async def test_a_glob_without_a_root_still_reaches_nothing_else(world):
    """The default root changes where a glob looks, not what it may reach."""
    for bad in ("/etc/*", "../*", "saved/../notes.md"):
        reason = await refused(world, "glob", {"pattern": bad})
        assert reason.startswith(PATH_REFUSED_PREFIX), bad
    (world.ws / "knowledge").mkdir()
    (world.ws / "knowledge" / "INDEX.md").write_text("OWNER KNOWLEDGE\n")
    result = await call(world, "glob", {"pattern": "knowledge/**"})
    assert result.success and result.content.startswith("No files found"), result.content


@pytest.mark.parametrize("root,expected", [
    (f"saved/tmp/{SLUG}", {"x.md"}),
    ("vfs:p", {"a.md"}),
])
async def test_glob_root_is_rewritten_to_the_absolute_folder(world, monkeypatch, root, expected):
    # The process CWD holds same-named folders with different files: an
    # un-rewritten root would be globbed relative to it.
    cwd = world.tmp / "cwd"
    (cwd / "saved" / "tmp" / SLUG).mkdir(parents=True)
    (cwd / "saved" / "tmp" / SLUG / "cwd-only.md").write_text("cwd")
    (cwd / "vfs:p").mkdir()
    (cwd / "vfs:p" / "cwd-only.md").write_text("cwd")
    monkeypatch.chdir(cwd)

    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    args, err = ctx.run(speaker.check_tool_paths, "glob", {"pattern": "*.md", "root": root}, roots)
    assert err is None and Path(args["root"]).is_absolute() and Path(args["root"]).is_dir()

    result = await call(world, "glob", {"pattern": "*.md", "root": root})
    assert result.success
    found = {line.strip() for line in result.content.splitlines()[1:] if line.strip()}
    assert found == expected


async def test_grep_rules(world):
    reason = await refused(world, "grep", {"pattern": "alpha"})
    assert "path is required" in reason
    reason = await refused(world, "grep", {"pattern": "alpha", "path": "vfs:p", "glob": "a/b"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    result = await call(world, "grep", {"pattern": "alpha", "path": "vfs:p"})
    assert result.success and "member alpha" in result.content
    assert "OWNER" not in result.content


async def test_vfs_mv_outside_is_refused(world):
    for to in ("vfs:p/../../owner/ownerproj/stolen.md", "vfs:p/.vfs-meta.jsonl"):
        reason = await refused(world, "vfs", {"action": "mv", "path": "vfs:p/a.md", "to": to})
        assert reason.startswith(PATH_REFUSED_PREFIX), to
    assert (world.member_root / "p" / "a.md").exists()
    result = await call(world, "vfs", {"action": "mv", "path": "vfs:p/a.md", "to": "vfs:p/moved.md"})
    assert result.success and (world.member_root / "p" / "moved.md").exists()


async def test_google_drive_local_path_is_rewritten_to_the_members_file(world):
    result = await call(world, "google_drive", {"action": "upload", "local_path": "vfs:p/a.pdf"})
    assert result.success
    assert world.probes["google_drive"].calls[0]["local_path"] == str(world.member_root / "p" / "a.pdf")
    for bad in (str(world.ws / "config.yaml"), str(world.owner_root / "ownerproj" / "secret.md")):
        reason = await refused(world, "google_drive", {"action": "upload", "local_path": bad})
        assert reason.startswith(PATH_REFUSED_PREFIX)
    reason = await refused(world, "google_drive", {"action": "download", "file_id": "x",
                                                   "output_path": "vfs:p/x.pdf"})
    assert "saved/downloads" in reason
    reason = await refused(world, "google_drive", {"action": "download", "file_id": "x",
                                                   "output_path": "../x.pdf"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    ok = await call(world, "google_drive", {"action": "download", "file_id": "x",
                                            "output_path": "report.pdf"})
    assert ok.success


async def test_typesense_file_path_is_confined(world):
    reason = await refused(world, "typesense", {"action": "index",
                                                "file_path": str(world.ws / "config.yaml")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert world.probes["typesense"].calls == []
    ok = await call(world, "typesense", {"action": "index", "file_path": "vfs:p/a.md"})
    assert ok.success
    assert world.probes["typesense"].calls[0]["file_path"] == str(world.member_root / "p" / "a.md")


def test_check_tool_paths_rejects_non_text_and_nul(world):
    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    for value in (["vfs:p/a.md"], 7, "vfs:p/a.md\x00x"):
        _, err = ctx.run(speaker.check_tool_paths, "read", {"path": value}, roots)
        assert err and err.startswith(PATH_REFUSED_PREFIX), value
    _, err = ctx.run(speaker.check_tool_paths, "read", {"path": "vfs:p/a.md"}, None)
    assert err == FILES_UNAVAILABLE_MESSAGE
    _, err = ctx.run(speaker.check_tool_paths, "typesense", {"file_path": "vfs:p/a.md"}, None)
    assert err == FILES_UNAVAILABLE_MESSAGE
    args, err = ctx.run(speaker.check_tool_paths, "typesense", {"action": "search"}, None)
    assert err is None


# ── Drive mounts follow the member's Google opt-in ───────────────────


@pytest.fixture
def drive(world):
    from captain_claw.vfs_drive import MANIFEST_NAME, STATE_CLONED

    mount = world.member_root / ".drive" / "gd"
    mount.mkdir(parents=True)
    (mount / MANIFEST_NAME).write_text(json.dumps({
        "folder_id": "f1", "dirs": {}, "files": {"a.md": {"state": STATE_CLONED}},
    }))
    (mount / "a.md").write_text("drive alpha\n")
    return mount


def _google(enabled: bool):
    with _Bound(PRINCIPAL):
        speaker.note_member_google(True, enabled)


async def test_drive_mount_with_google_off(world, drive):
    from captain_claw import vfs

    _google(False)
    reason = await refused(world, "read", {"path": "vfs:gd/a.md"})
    assert reason == DRIVE_OFF_MESSAGE
    result = await call(world, "vfs", {"action": "list_projects"})
    assert "gd" not in result.content
    result = await call(world, "glob", {"pattern": "vfs:**/*.md"})
    assert "gd" not in result.content and "drive alpha" not in result.content
    with _Bound(PRINCIPAL):
        assert "gd" not in vfs.list_projects()


async def test_drive_mount_with_google_on(world, drive):
    _google(True)
    result = await call(world, "read", {"path": "vfs:gd/a.md"})
    assert result.success and "drive alpha" in result.content
    for tool, args in (("write", {"content": "x"}),
                       ("edit", {"action": "replace_string", "old_string": "drive",
                                 "new_string": "x"})):
        reason = await refused(world, tool, {"path": "vfs:gd/a.md", **args})
        assert "read-only" in reason
    reason = await refused(world, "edit", {"path": str(drive / "a.md"), "action": "replace_string",
                                           "old_string": "drive", "new_string": "x"})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    reason = await refused(world, "read", {"path": "vfs:gd/.drive-manifest.json"})
    assert "internal Flight Deck file" in reason
    reason = await refused(world, "read", {"path": "vfs:gd/.DRIVE-MANIFEST.JSON"})
    assert "internal Flight Deck file" in reason
    assert (drive / "a.md").read_text() == "drive alpha\n"


async def test_drive_opt_in_goes_stale(world, drive, monkeypatch):
    _google(True)
    real = speaker.time.time
    monkeypatch.setattr(speaker.time, "time", lambda: real() + speaker.SPEAKER_GOOGLE_STATUS_MAX_AGE_S + 5)
    reason = await refused(world, "read", {"path": "vfs:gd/a.md"})
    assert reason == DRIVE_OFF_MESSAGE


# ── symlinks never leak through grep / glob ──────────────────────────


async def test_symlinks_are_filtered_from_grep_and_glob(world):
    owner_dir = world.ws / "owner-dir"
    owner_dir.mkdir()
    (owner_dir / "plan.md").write_text("OWNER DIR PLAN alpha\n")
    (world.ws / "owner-secret.md").write_text("OWNER LINKED SECRET alpha\n")
    os.symlink(world.ws / "owner-secret.md", world.member_root / "p" / "filelink.md")
    os.symlink(owner_dir, world.member_root / "p" / "dirlink")
    result = await call(world, "grep", {"pattern": "alpha", "path": "vfs:p"})
    assert result.success and "member alpha" in result.content
    assert "OWNER" not in result.content
    result = await call(world, "grep", {"pattern": "alpha", "path": "vfs:p", "glob": "*"})
    assert "OWNER" not in result.content and ".vfs-meta" not in result.content
    for pattern in ("vfs:p/**/*", "vfs:**/*", "vfs:p/*"):
        result = await call(world, "glob", {"pattern": pattern})
        assert result.success, pattern
        assert "filelink" not in result.content and "dirlink" not in result.content, pattern
        assert "plan.md" not in result.content and "owner-secret" not in result.content
    # A plain root inside the member's saved folder with a link out.
    os.symlink(owner_dir, world.saved / "tmp" / SLUG / "out-link")
    result = await call(world, "glob", {"pattern": "**/*", "root": f"saved/tmp/{SLUG}"})
    assert "plan.md" not in result.content and "x.md" in result.content
    result = await call(world, "grep", {"pattern": "alpha", "path": f"saved/tmp/{SLUG}"})
    assert "OWNER" not in result.content and "member saved alpha" in result.content


def test_path_allowed(world):
    import contextvars

    assert speaker.path_allowed(world.owner_root / "ownerproj" / "secret.md") is True  # owner
    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    assert ctx.run(speaker.path_allowed, world.member_root / "p" / "a.md") is False  # no roots
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    ctx.run(speaker.check_tool_paths, "read", {"path": "vfs:p/a.md"}, roots)
    assert ctx.run(speaker.path_allowed, world.member_root / "p" / "a.md") is True
    assert ctx.run(speaker.path_allowed, world.saved / "tmp" / SLUG / "x.md") is True
    assert ctx.run(speaker.path_allowed, world.member_root / "p" / ".vfs-meta.jsonl") is False
    assert ctx.run(speaker.path_allowed, world.member_root / ".vfs-links.json") is False
    assert ctx.run(speaker.path_allowed, world.owner_root / "p" / "a.md") is False
    # The owner's file in another session's folder: not the member's.
    assert ctx.run(speaker.path_allowed, world.saved / "tmp" / "other-session" / "x.md") is False
    assert ctx.run(speaker.path_allowed, world.ws / "notes.md") is False
    assert ctx.run(speaker.path_allowed, "\x00bad") is False


# ── docx: a member's Word documents ──────────────────────────────────

_PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAA"
        "SUVORK5CYII=")


def _word_file(path: Path, text: str = "The term is 12 months.") -> Path:
    from captain_claw import docx_ops

    path.parent.mkdir(parents=True, exist_ok=True)
    doc, _ = docx_ops.build_document(text)
    doc.save(path)
    return path


@pytest.fixture
def docx_world(world):
    from captain_claw.tools.docx_tool import DocxTool

    world.reg.register(DocxTool())
    return world


async def test_member_creates_word_files_in_their_own_folders(docx_world):
    w = docx_world
    result = await call(w, "docx", {"action": "create", "path": "Offer", "content": "# Offer\n\nHi."})
    assert result.success, result.error
    assert (w.saved / "tmp" / SLUG / "Offer.docx").is_file()
    assert f"saved/tmp/{SLUG}/Offer.docx" in result.content
    _no_host_paths(result.content, w)
    result = await call(w, "docx", {"action": "create", "path": "vfs:p/Plan.docx", "content": "Plan."})
    assert result.success and (w.member_root / "p" / "Plan.docx").is_file()
    assert not (w.owner_root / "p" / "Plan.docx").exists()

    for path in (str(w.ws / "output" / "x.docx"), "../x.docx"):
        reason = await refused(w, "docx", {"action": "create", "path": path, "content": "x"})
        assert reason.startswith(PATH_REFUSED_PREFIX), path
        _no_host_paths(reason, w)
    assert not (w.ws / "output" / "x.docx").exists()
    # Any other absolute path is re-filed under their folder, as write does.
    result = await call(w, "docx", {"action": "create", "path": str(w.owner_root / "p" / "x"),
                                    "content": "x"})
    assert result.success and not (w.owner_root / "p" / "x.docx").exists()
    assert list((w.saved / "tmp" / SLUG).rglob("x.docx"))
    # Shown as their saved/ path (it echoes only the folders they typed).
    assert result.content.startswith(f"Created saved/tmp/{SLUG}/")


async def test_member_cannot_overwrite_someone_elses_file(docx_world):
    w = docx_world
    theirs = _word_file(w.saved / "tmp" / SLUG / "Theirs.docx")
    from captain_claw import saved_attribution

    saved_attribution.note_write(theirs, None)   # written by the owner (no member bound)
    before = theirs.read_bytes()
    reason = await refused(w, "docx", {"action": "create", "path": "Theirs.docx", "content": "x",
                                       "overwrite": True})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert theirs.read_bytes() == before


async def test_member_redline_of_their_upload_goes_to_their_folder(docx_world):
    w = docx_world
    upload = _word_file(w.saved / "downloads" / SLUG / "Contract.docx")
    before = upload.read_bytes()
    backups = w.ws / get_config().tools.edit.backup_dir
    result = await call(w, "docx", {
        "action": "edit", "path": f"saved/downloads/{SLUG}/Contract.docx", "author": "Olga",
        "edits": [{"op": "replace", "find": "12 months", "replace_with": "24 months"}],
    })
    assert result.success, result.error
    assert upload.read_bytes() == before
    copy = w.saved / "output" / SLUG / "Contract.docx"
    assert copy.is_file() and f"saved/output/{SLUG}/Contract.docx" in result.content
    _no_host_paths(result.content, w)
    # The member's own name, never the one they asked for.
    assert "Ana (via " in result.content and "Olga" not in result.content
    from captain_claw import docx_ops

    authors = {c.author for c in docx_ops.list_changes(docx_ops.open_document(copy))}
    assert len(authors) == 1 and authors.pop().startswith("Ana (via ")
    # Their copy is theirs: a second edit changes it in place, still no backup.
    again = await call(w, "docx", {"action": "edit", "path": f"saved/output/{SLUG}/Contract.docx",
                                   "edits": [{"op": "delete", "find": "The "}]})
    assert again.success and "Saved in place" in again.content
    assert not backups.exists() or not any(backups.rglob("*.bak"))


async def test_member_cannot_open_or_redline_an_owner_document(docx_world):
    w = docx_world
    owners = _word_file(w.saved / "output" / "other-session" / "Report.docx", "Revenue grew 20%.")
    before = owners.read_bytes()
    for args in ({"action": "read"},
                 {"action": "edit", "edits": [{"op": "replace", "find": "20%", "replace_with": "25%"}]},
                 {"action": "accept", "all": True}):
        reason = await refused(w, "docx", {**args, "path": "saved/output/other-session/Report.docx"})
        assert reason.startswith(PATH_REFUSED_PREFIX), args
        assert "Revenue" not in reason
    assert owners.read_bytes() == before
    assert not (w.saved / "output" / SLUG / "Report.docx").exists()


async def test_member_output_path_and_template_are_confined(docx_world):
    w = docx_world
    _word_file(w.saved / "tmp" / SLUG / "Mine.docx")
    edit = {"action": "edit", "path": f"saved/tmp/{SLUG}/Mine.docx",
            "edits": [{"op": "delete", "find": "The "}]}
    reason = await refused(w, "docx", {**edit, "output_path": str(w.ws / "output" / "n.docx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    assert not (w.ws / "output" / "n.docx").exists()
    result = await call(w, "docx", {**edit, "output_path": str(w.ws / "notes")})
    assert result.success and not (w.ws / "notes.docx").exists()
    assert list((w.saved / "tmp" / SLUG).rglob("notes.docx"))
    _word_file(w.ws / "house.docx")
    reason = await refused(w, "docx", {"action": "create", "path": "x.docx", "content": "x",
                                       "template": str(w.ws / "house.docx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    for path in (str(w.ws / "house.docx"), str(w.owner_root / "p" / "a.md")):
        reason = await refused(w, "docx", {"action": "read", "path": path})
        assert reason.startswith(PATH_REFUSED_PREFIX)
        _no_host_paths(reason, w)


async def test_member_pictures_are_their_own_only(docx_world):
    import base64

    from captain_claw import docx_ops

    w = docx_world
    png = base64.b64decode(_PNG)
    (w.saved / "tmp" / SLUG / "mine.png").write_bytes(png)
    (w.ws / "owner.png").write_bytes(png)
    (w.owner_root / "p" / "owner.png").write_bytes(png)
    content = (f"![mine](saved/tmp/{SLUG}/mine.png)\n\n![a]({w.ws / 'owner.png'})\n\n"
               f"![b]({w.owner_root / 'p' / 'owner.png'})\n\n![c](owner.png)")
    result = await call(w, "docx", {"action": "create", "path": "Pics.docx", "content": content})
    assert result.success, result.error
    assert result.content.count("skipped") == 3
    _no_host_paths(result.content.replace(str(w.ws / "owner.png"), "").replace(
        str(w.owner_root / "p" / "owner.png"), ""), w)
    doc = docx_ops.open_document(w.saved / "tmp" / SLUG / "Pics.docx")
    assert len(doc.inline_shapes) == 1


async def test_member_docx_errors_show_no_host_paths(docx_world):
    w = docx_world
    (w.saved / "tmp" / SLUG / "broken.docx").write_bytes(b"not a zip")
    result = await call(w, "docx", {"action": "read", "path": f"saved/tmp/{SLUG}/broken.docx"})
    assert not result.success
    _no_host_paths(result.error, w)


# ── edit: no backups, no host paths ──────────────────────────────────


async def test_member_edit_makes_no_backup_and_shows_no_host_path(world):
    backups = world.ws / get_config().tools.edit.backup_dir
    result = await call(world, "edit", {"path": "vfs:p/a.md", "action": "replace_string",
                                        "old_string": "member alpha", "new_string": "member gamma"})
    assert result.success, result.error
    assert (world.member_root / "p" / "a.md").read_text() == "member gamma\n"
    assert "File: vfs:p/a.md" in result.content
    _no_host_paths(result.content, world)
    result = await call(world, "edit", {"path": f"saved/tmp/{SLUG}/x.md", "edits": [
        {"old_string": "member saved", "new_string": "edited"},
    ]})
    assert result.success, result.error
    assert f"File: saved/tmp/{SLUG}/x.md" in result.content
    _no_host_paths(result.content, world)
    assert not backups.exists() or not any(backups.rglob("*.bak"))


async def test_owner_edit_still_backs_up(world):
    result = await world.reg.execute(
        "edit", {"path": "notes.md", "action": "replace_string", "old_string": "NOTES",
                 "new_string": "NOTES2"},
        session_id="owner", runtime_base_path=world.ws,
    )
    assert result.success and "Backup:" in result.content


# ── docker members: no files at all ──────────────────────────────────


async def test_docker_members_get_no_file_tools(world):
    for name, args in (("read", {"path": "vfs:p/a.md"}), ("write", {"path": "x.md", "content": "x"}),
                       ("glob", {"pattern": "vfs:**/*"}), ("vfs", {"action": "info"})):
        reason = await refused(world, name, args, p=DOCKER)
        assert reason == FILES_UNAVAILABLE_MESSAGE
    with _Bound(DOCKER):
        listed = world.reg.list_tools(session_id=SLUG)
    assert not set(listed) & speaker.SPEAKER_FILE_TOOLS
    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, DOCKER)
    assert ctx.run(speaker.speaker_roots, _member_agent(DOCKER), DOCKER, session_id=SLUG,
                   runtime_base=world.ws, saved_base=world.saved) is None


VISITOR = Principal("u-member", "Ana", "Olga", "A", "process:helper:0123456789abcdef", kind="public")


async def test_a_visitor_keeps_saved_files_but_never_folders(world):
    """A public page's visitor has no Flight Deck folders (vfs: refused with
    its own message) and still reads and writes their own saved/ files."""
    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, VISITOR)
    roots = ctx.run(speaker.speaker_roots, _member_agent(VISITOR), VISITOR, session_id=SLUG,
                    runtime_base=world.ws, saved_base=world.saved)
    assert roots is not None and roots.public and roots.vfs_root is None
    assert world.saved / "tmp" / SLUG in roots.saved_roots

    result = await call(world, "read", {"path": f"saved/tmp/{SLUG}/x.md"}, p=VISITOR)
    assert result.success and "member saved alpha" in result.content
    result = await call(world, "write", {"path": "visit.md", "content": "hello visitor"}, p=VISITOR)
    assert result.success
    assert (world.saved / "tmp" / SLUG / "visit.md").read_text() == "hello visitor"

    for name, args in (("read", {"path": "vfs:p/a.md"}), ("write", {"path": "vfs:p/n.md", "content": "x"}),
                       ("glob", {"pattern": "vfs:p/*"})):
        assert await refused(world, name, args, p=VISITOR) == speaker.PUBLIC_VFS_MESSAGE
    assert await refused(world, "vfs", {"action": "info"}, p=VISITOR) == speaker.PUBLIC_VFS_MESSAGE
    assert await refused(world, "typesense", {"action": "search", "query": "x"},
                         p=VISITOR) == speaker.PUBLIC_UNAVAILABLE_MESSAGE
    reason = await refused(world, "read", {"path": "saved/tmp/other-session/x.md"}, p=VISITOR)
    assert reason.startswith(PATH_REFUSED_PREFIX) and "OTHER SESSION" not in reason


def _office_tools(world):
    from captain_claw.tools.document_extract import (
        DocxExtractTool,
        PptxExtractTool,
        XlsxExtractTool,
    )
    from captain_claw.tools.docx_tool import DocxTool
    from captain_claw.tools.pptx_tool import PptxTool
    from captain_claw.tools.xlsx_tool import XlsxTool

    for tool in (DocxTool(), XlsxTool(), PptxTool(), DocxExtractTool(), XlsxExtractTool(),
                 PptxExtractTool()):
        world.reg.register(tool)


async def test_a_visitor_makes_word_excel_and_powerpoint_files_and_reads_them(world):
    """A visitor asked for a Word template: the agent makes it in this
    conversation's saved/ folder, and reads it (and the others) back."""
    _office_tools(world)
    made = await call(world, "docx", {"action": "create", "path": "Visit plan",
                                      "content": "# Visit\n\n| Item | Owner |\n|---|---|\n| Agenda | Ana |"},
                      p=VISITOR)
    assert made.success, made.error
    assert (world.saved / "tmp" / SLUG / "Visit plan.docx").is_file()
    _no_host_paths(made.content, world)
    for name, args, word in (
        ("docx_extract", {"path": f"saved/tmp/{SLUG}/Visit plan.docx"}, "Agenda"),
        ("docx", {"action": "read", "path": f"saved/tmp/{SLUG}/Visit plan.docx"}, "Agenda"),
    ):
        result = await call(world, name, args, p=VISITOR)
        assert result.success and word in result.content, (name, result.error)

    made = await call(world, "xlsx", {"action": "create", "path": "Budget",
                                      "sheets": [{"name": "Costs", "rows": [["Hall", 120]]}]}, p=VISITOR)
    assert made.success, made.error
    result = await call(world, "xlsx_extract", {"path": f"saved/tmp/{SLUG}/Budget.xlsx"}, p=VISITOR)
    assert result.success and "Hall" in result.content
    made = await call(world, "pptx", {"action": "create", "path": "Talk",
                                      "slides": [{"title": "Our club", "body": ["Projects"]}]}, p=VISITOR)
    assert made.success, made.error
    result = await call(world, "pptx_extract", {"path": f"saved/tmp/{SLUG}/Talk.pptx"}, p=VISITOR)
    assert result.success and "Our club" in result.content

    # Another conversation's document stays out of reach.
    other = world.saved / "tmp" / "other-session" / "Theirs.docx"
    other.write_bytes((world.saved / "tmp" / SLUG / "Visit plan.docx").read_bytes())
    for name in ("docx_extract", "docx"):
        args = {"path": "saved/tmp/other-session/Theirs.docx"}
        if name == "docx":
            args["action"] = "read"
        reason = await refused(world, name, args, p=VISITOR)
        assert reason.startswith(PATH_REFUSED_PREFIX), (name, reason)


class _FakeOcr:
    name = "fake"
    psm = 3

    def available(self) -> bool:
        return True

    def version(self) -> str:
        return "1.0"

    def recognize(self, image, lang):
        from PIL import Image

        from captain_claw.ocr.engines import Line, Recognition

        with Image.open(image) as im:
            w, h = im.size
        return Recognition(lines=[Line("MINUTES OF THE LAST VISIT", 94.0, (10, 10, 400, 40), 0)],
                           width=w, height=h)


async def test_a_visitor_reads_a_photo_of_a_page_and_opens_its_text_again(world, monkeypatch):
    """A scan or photo of a document: ocr_image reads it, and the text it
    saves is the visitor's own (they can open it again; nobody else can)."""
    from PIL import Image

    from captain_claw.ocr.engines import Choice
    from captain_claw.tools.ocr import OcrImageTool, OcrPdfTool

    monkeypatch.setattr("captain_claw.ocr.engines.pick_engine",
                        lambda *a, **k: Choice(_FakeOcr(), "eng"))
    world.reg.register(OcrImageTool())
    world.reg.register(OcrPdfTool())
    Image.new("L", (600, 200), 255).save(world.saved / "tmp" / SLUG / "minutes.png")
    Image.new("L", (600, 200), 255).save(world.saved / "tmp" / "other-session" / "minutes.png")

    result = await call(world, "ocr_image", {"path": f"saved/tmp/{SLUG}/minutes.png"}, p=VISITOR)
    assert result.success and "MINUTES OF THE LAST VISIT" in result.content, result.error
    saved_text = next((world.saved / "ocr" / SLUG).glob("minutes-*/minutes.md"))
    rel = saved_text.relative_to(world.ws).as_posix()
    again = await call(world, "read", {"path": rel}, p=VISITOR)
    assert again.success and "MINUTES OF THE LAST VISIT" in again.content
    stranger = Principal("u-stranger", "Bo", "Olga", "A", VISITOR.agent_ref, kind="public")
    assert (await refused(world, "read", {"path": rel}, p=stranger)).startswith(PATH_REFUSED_PREFIX)

    for name, path in (("ocr_image", "saved/tmp/other-session/minutes.png"),
                       ("ocr_pdf", "saved/tmp/other-session/x.pdf")):
        reason = await refused(world, name, {"path": path}, p=VISITOR)
        assert reason.startswith(PATH_REFUSED_PREFIX), (name, reason)


def test_speaker_roots_need_the_members_own_instance(world):
    import contextvars

    ctx = contextvars.copy_context()
    ctx.run(speaker.bind, PRINCIPAL)
    kw = {"runtime_base": world.ws, "saved_base": world.saved}
    assert ctx.run(speaker.speaker_roots, None, PRINCIPAL, session_id=SLUG, **kw) is None
    other = _member_agent(Principal("u-other", "B", "O", "A", PRINCIPAL.agent_ref))
    assert ctx.run(speaker.speaker_roots, other, PRINCIPAL, session_id=SLUG, **kw) is None
    assert ctx.run(speaker.speaker_roots, _member_agent(), UNKNOWN_PRINCIPAL,
                   session_id=SLUG, **kw) is None
    roots = ctx.run(speaker.speaker_roots, _member_agent(), PRINCIPAL, session_id=SLUG, **kw)
    assert roots.vfs_root == world.member_root and roots.session_slug == SLUG
    assert world.saved / "tmp" / SLUG in roots.saved_roots and len(roots.saved_roots) == 9
    # An instance without a session slugs to "default" — the saved/ bucket
    # every session-less (owner) tool call shares: never a member's folder.
    assert ctx.run(speaker.speaker_roots, _member_agent(session_id="default"), PRINCIPAL,
                   session_id="default", **kw) is None


# ── end to end: the member's files, never the owner's ────────────────


async def test_end_to_end_member_files_only(world):
    assert (await call(world, "write", {"path": "vfs:p/report.md", "content": "alpha report"})).success
    assert (world.member_root / "p" / "report.md").exists()
    assert not (world.owner_root / "p" / "report.md").exists()

    result = await call(world, "glob", {"pattern": "vfs:p/*.md"})
    assert "vfs:p/a.md" in result.content and "vfs:p/report.md" in result.content
    result = await call(world, "grep", {"pattern": "alpha", "path": "vfs:p"})
    assert "member alpha" in result.content and "OWNER" not in result.content
    result = await call(world, "read", {"path": "vfs:p/a.md"})
    assert "member alpha" in result.content

    # The owner, same process, same names: their own tree.
    owner = await world.reg.execute("read", {"path": "vfs:p/a.md"}, session_id="owner",
                                    runtime_base_path=world.ws)
    assert "OWNER alpha" in owner.content


async def test_vfs_info_shows_no_host_details(world):
    result = await call(world, "vfs", {"action": "info"})
    assert result.success
    text = result.content
    assert "Your VFS folders (shared chat)" in text and "default project: shared" in text
    assert "p" in text
    for leak in ("CLAW_VFS", "FD_OWNER_ID", "FD_DATA_DIR", str(world.tmp), "u-member", "owner"):
        assert leak not in text, leak


async def test_member_paths_never_reach_the_owner_tree_through_the_default_project(world):
    """The owner's CLAW_VFS_PROJECT is ignored for a member: vfs:/x is the
    member's shared/ project, not ownerproj."""
    assert (await call(world, "write", {"path": "vfs:/shared-note.md", "content": "hi"})).success
    assert (world.member_root / "shared" / "shared-note.md").exists()
    assert not (world.owner_root / "ownerproj" / "shared-note.md").exists()


# ── xlsx: a member's workbooks ───────────────────────────────────────


@pytest.fixture
def xlsx_world(world):
    from captain_claw.tools.xlsx_tool import XlsxTool

    world.reg.register(XlsxTool())
    return world


def _workbook_file(path: Path, value=1):
    from openpyxl import Workbook

    wb = Workbook()
    wb.active.title = "S"
    wb.active["A1"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


SHEETS = [{"name": "S", "rows": [[1, "=A1+1"]]}]


async def test_member_creates_workbooks_in_their_own_folders(xlsx_world):
    w = xlsx_world
    result = await call(w, "xlsx", {"action": "create", "path": "Budget", "sheets": SHEETS})
    assert result.success, result.error
    assert (w.saved / "tmp" / SLUG / "Budget.xlsx").is_file()
    assert f"saved/tmp/{SLUG}/Budget.xlsx" in result.content
    _no_host_paths(result.content, w)
    result = await call(w, "xlsx", {"action": "create", "path": "vfs:p/Plan.xlsx", "sheets": SHEETS})
    assert result.success and (w.member_root / "p" / "Plan.xlsx").is_file()
    assert not (w.owner_root / "p" / "Plan.xlsx").exists()
    for path in (str(w.ws / "output" / "x.xlsx"), "../x.xlsx"):
        reason = await refused(w, "xlsx", {"action": "create", "path": path, "sheets": SHEETS})
        assert reason.startswith(PATH_REFUSED_PREFIX), path
    assert not (w.ws / "output" / "x.xlsx").exists()


async def test_member_cannot_open_or_change_someone_elses_workbook(xlsx_world):
    w = xlsx_world
    theirs = _workbook_file(w.saved / "output" / "other-session" / "Theirs.xlsx")
    before = theirs.read_bytes()
    for args in ({"action": "read"},
                 {"action": "edit", "edits": [{"op": "set", "cell": "A1", "value": 2}]}):
        reason = await refused(w, "xlsx", {**args, "path": "saved/output/other-session/Theirs.xlsx"})
        assert reason.startswith(PATH_REFUSED_PREFIX), args
    assert theirs.read_bytes() == before
    assert not (w.saved / "output" / SLUG / "Theirs.xlsx").exists()


async def test_member_cannot_reach_outside_with_the_other_paths(xlsx_world):
    w = xlsx_world
    edit = {"action": "edit", "edits": [{"op": "set", "cell": "A1", "value": 2}]}
    await call(w, "xlsx", {"action": "create", "path": "Mine.xlsx", "sheets": SHEETS})
    reason = await refused(w, "xlsx", {**edit, "path": f"saved/tmp/{SLUG}/Mine.xlsx",
                                       "output_path": str(w.ws / "output" / "n.xlsx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    reason = await refused(w, "xlsx", {"action": "create", "path": "x.xlsx", "sheets": SHEETS,
                                       "template": str(w.ws / "secret.xlsx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)


async def test_a_members_notes_carry_their_own_name(xlsx_world):
    w = xlsx_world
    await call(w, "xlsx", {"action": "create", "path": "N.xlsx", "sheets": SHEETS})
    result = await call(w, "xlsx", {"action": "edit", "path": f"saved/tmp/{SLUG}/N.xlsx", "author": "Someone Else",
                                    "edits": [{"op": "comment", "cell": "A1", "text": "hi"}]})
    assert result.success, result.error
    from captain_claw import xlsx_ops as X

    book = X.Book((w.saved / "tmp" / SLUG / "N.xlsx").read_bytes())
    notes = X._notes_of(book, book.sheet("S"))
    assert "via" in notes[(1, 1)] and "Someone Else" not in notes[(1, 1)]


# ── pptx: a member's decks ───────────────────────────────────────────


@pytest.fixture
def pptx_world(world):
    from captain_claw.tools.pptx_tool import PptxTool

    world.reg.register(PptxTool())
    return world


def _deck_file(path: Path, title="Theirs"):
    from captain_claw import pptx_ops

    prs, _ = pptx_ops.build_deck([{"title": title}])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pptx_ops.deck_bytes(prs))
    return path


SLIDES = [{"title": "Mine", "body": "text"}]


async def test_member_creates_decks_in_their_own_folders(pptx_world):
    w = pptx_world
    result = await call(w, "pptx", {"action": "create", "path": "Pitch", "slides": SLIDES})
    assert result.success, result.error
    assert (w.saved / "tmp" / SLUG / "Pitch.pptx").is_file()
    assert f"saved/tmp/{SLUG}/Pitch.pptx" in result.content
    _no_host_paths(result.content, w)
    result = await call(w, "pptx", {"action": "create", "path": "vfs:p/Plan.pptx", "slides": SLIDES})
    assert result.success and (w.member_root / "p" / "Plan.pptx").is_file()
    assert not (w.owner_root / "p" / "Plan.pptx").exists()
    for path in (str(w.ws / "output" / "x.pptx"), "../x.pptx"):
        reason = await refused(w, "pptx", {"action": "create", "path": path, "slides": SLIDES})
        assert reason.startswith(PATH_REFUSED_PREFIX), path
    assert not (w.ws / "output" / "x.pptx").exists()


async def test_member_cannot_open_or_change_someone_elses_deck(pptx_world):
    w = pptx_world
    theirs = _deck_file(w.saved / "output" / "other-session" / "Theirs.pptx")
    before = theirs.read_bytes()
    for args in ({"action": "read"},
                 {"action": "edit",
                  "edits": [{"op": "set_text", "slide": 1, "shape": "title", "text": "Mine"}]}):
        reason = await refused(w, "pptx", {**args, "path": "saved/output/other-session/Theirs.pptx"})
        assert reason.startswith(PATH_REFUSED_PREFIX), args
    assert theirs.read_bytes() == before
    assert not (w.saved / "output" / SLUG / "Theirs.pptx").exists()


async def test_member_cannot_reach_outside_with_the_other_paths(pptx_world):
    w = pptx_world
    await call(w, "pptx", {"action": "create", "path": "Mine.pptx", "slides": SLIDES})
    edit = {"action": "edit", "path": f"saved/tmp/{SLUG}/Mine.pptx",
            "edits": [{"op": "set_text", "slide": 1, "shape": "title", "text": "x"}]}
    reason = await refused(w, "pptx", {**edit, "output_path": str(w.ws / "output" / "n.pptx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)
    reason = await refused(w, "pptx", {"action": "create", "path": "x.pptx", "slides": SLIDES,
                                       "template": str(w.ws / "secret.pptx")})
    assert reason.startswith(PATH_REFUSED_PREFIX)


async def test_a_member_can_only_put_in_pictures_they_may_read(pptx_world):
    from PIL import Image

    w = pptx_world
    secret = w.ws / "secret.png"
    Image.new("RGB", (10, 10)).save(secret)
    result = await call(w, "pptx", {"action": "create", "path": "P.pptx",
                                    "slides": [{"title": "x", "image": str(secret)}]})
    assert not result.success and "Can't read the picture" in result.error
    _no_host_paths(result.error, w)


# ── visualize: a visitor's render lands in their own saved/ files ─────


@pytest.fixture
def renders(world, monkeypatch):
    """visualize without a Chromium: a fake PNG for every render."""
    from captain_claw.tools import visualize as viz

    async def fake_render(self, document, render, **kw):
        return b"\x89PNG\r\n\x1a\nnot-blank", (400, 300, 800, 600)

    monkeypatch.setattr(viz.VisualizeTool, "_render", fake_render)
    monkeypatch.setattr(viz, "_is_blank", lambda png: False)
    world.reg.register(viz.VisualizeTool())
    return world


async def test_a_visitor_renders_a_visual_into_their_own_files(renders):
    world = renders
    svg = "<svg width='40' height='20'><rect width='40' height='20' fill='#2f6fed'/></svg>"
    result = await call(world, "visualize", {"html": svg, "title": "Timeline"}, p=VISITOR)
    assert result.success, result.error
    png = world.saved / "showcase" / SLUG / "timeline.png"
    assert png.read_bytes().startswith(b"\x89PNG") and png.with_suffix(".html").is_file()

    result = await call(world, "visualize", {"html": svg, "output_path": "Plan.html"}, p=VISITOR)
    assert result.success, result.error
    assert (world.saved / "tmp" / SLUG / "Plan.png").is_file()


@pytest.mark.parametrize("output_path", ["../notes.html", "vfs:p/chart.html"])
async def test_a_visitors_render_never_lands_outside_their_files(renders, output_path):
    world = renders
    reason = await refused(world, "visualize", {"html": "<p>x</p>", "output_path": output_path}, p=VISITOR)
    assert reason.startswith(PATH_REFUSED_PREFIX) or reason == speaker.PUBLIC_VFS_MESSAGE
    assert not (world.ws / "notes.html").exists()


async def test_another_sessions_folder_is_refiled_under_the_visitors_own(renders):
    """As the write tool does: the path is kept, inside their own folder."""
    world = renders
    result = await call(world, "visualize", {"html": "<p>x</p>", "output_path": "saved/tmp/other-session/x.html"},
                        p=VISITOR)
    assert result.success, result.error
    other = world.saved / "tmp" / "other-session"
    assert not (other / "x.html").exists() and not (other / "x.png").exists()
    assert (world.saved / "tmp" / SLUG / "other-session" / "x.png").is_file()
