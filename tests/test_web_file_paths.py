"""Which file a ``path`` names on the agent's file routes, and who may have it.

An agent writes pictures in its replies as ``saved/tmp/<session>/pic.png``:
relative to the workspace root, where its tools run. The routes must read such
a path the same way wherever the agent's process was started, and hold it to
the rules an absolute path is held to: nothing outside ``saved/``, ``output/``
and ``workflows/`` (by ``..`` or by a symlink), and a public visitor only
their own session's files.

Everything runs against a tmp workspace, from another current folder.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from captain_claw import saved_attribution
from captain_claw import session as session_module
from captain_claw.config import get_config
from captain_claw.file_registry import FileRegistry
from captain_claw.web import public_auth, rest_files

MINE, THEIRS = "sess-mine", "sess-theirs"
PIC = f"saved/tmp/{MINE}/mech-iso.png"
NOTE = f"saved/tmp/{MINE}/note.md"
READS = ("/api/files/view", "/api/files/download", "/api/files/content")


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """A workspace, with the process running in another folder that holds
    files of its own under the same relative names."""
    ws = (tmp_path / "workspace").resolve()
    cwd = tmp_path / "started-here"
    for root, text in ((ws, "workspace"), (cwd, "process folder")):
        _put(root / PIC, text)
        _put(root / NOTE, text)
    _put(ws / f"saved/tmp/{THEIRS}/note.md", "theirs")
    _put(ws / "config.yaml", "secret")
    _put(tmp_path / "outside" / "note.md", "secret")

    cfg = get_config()   # before the move: the first call keeps the config it finds here
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(cfg.workspace, "path", str(ws))
    monkeypatch.setattr(cfg.web, "public_run", False)

    async def nothing(*args, **kwargs):
        return []

    monkeypatch.setattr(session_module, "get_session_manager",
                        lambda: types.SimpleNamespace(list_registered_files=nothing))
    monkeypatch.setattr(saved_attribution, "ensure_member_sessions", nothing)
    return ws


@pytest.fixture
def registry() -> FileRegistry:
    return FileRegistry()


@pytest.fixture
async def client(workspace, registry):
    server = types.SimpleNamespace(
        agent=types.SimpleNamespace(_file_registry=registry), _orchestrator=None)

    def _route(fn):
        async def handler(request):
            return await fn(server, request)
        return handler

    app = web.Application()
    app.router.add_get("/api/files/view", _route(rest_files.view_file))
    app.router.add_get("/api/files/download", _route(rest_files.download_file))
    app.router.add_get("/api/files/content", _route(rest_files.get_file_content))
    app.router.add_post("/api/files/content", _route(rest_files.save_file_content))
    app.router.add_get("/api/media", _route(rest_files.serve_media))
    c = TestClient(TestServer(app))
    await c.start_server()
    try:
        yield c
    finally:
        await c.close()


def _put(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _public(monkeypatch, session_id: str | None) -> None:
    monkeypatch.setattr(public_auth, "get_request_session_id", lambda request: (True, session_id))


async def _read(client, route: str, path: str) -> tuple[int, str]:
    """(status, the file's text or "")."""
    resp = await client.get(route, params={"path": str(path)})
    if resp.status != 200:
        return resp.status, ""
    if route == "/api/files/content":
        return 200, (await resp.json())["content"]
    return 200, await resp.text()


async def _save(client, path: str, content: str = "changed") -> int:
    resp = await client.post("/api/files/content", json={"path": str(path), "content": content})
    return resp.status


# ── a relative path is the workspace's ───────────────────────────────


@pytest.mark.parametrize("route", [*READS, "/api/media"])
async def test_a_relative_path_is_read_against_the_workspace(client, workspace, route):
    assert await _read(client, route, PIC) == (200, "workspace")
    assert await _read(client, route, str(workspace / PIC)) == (200, "workspace")


async def test_a_relative_path_is_saved_in_the_workspace(client, workspace):
    assert await _save(client, NOTE) == 200
    assert (workspace / NOTE).read_text() == "changed"
    assert Path(NOTE).read_text() == "process folder"


@pytest.mark.parametrize("path", ["output/run/note.md", "workflows/note.md"])
async def test_output_and_workflows_are_reached_too(client, workspace, path):
    _put(workspace / path, "made")
    for route in READS:
        assert await _read(client, route, path) == (200, "made")


@pytest.mark.parametrize("route", READS)
async def test_a_file_only_in_the_process_folder_is_not_found(client, workspace, route):
    _put(Path("saved/only-here.md"), "process folder")
    assert await _read(client, route, "saved/only-here.md") == (404, "")


# ── nothing outside saved/, output/, workflows/ ──────────────────────


@pytest.mark.parametrize("path", [
    "config.yaml",
    "saved/../config.yaml",
    f"saved/tmp/{MINE}/../../../config.yaml",
    "../outside/note.md",
    "saved/../../outside/note.md",
    "output/../../outside/note.md",
    "saved",
    "saved/\x00.md",
])
async def test_dots_do_not_leave_the_folders(client, workspace, path):
    for route in READS:
        status, text = await _read(client, route, path)
        assert (status in (403, 404), text) == (True, ""), route
    assert await _save(client, path) in (403, 404)
    assert (workspace / "config.yaml").read_text() == "secret"
    assert (workspace.parent / "outside" / "note.md").read_text() == "secret"


@pytest.mark.parametrize("spelled", ["relative", "absolute"])
async def test_a_symlink_does_not_leave_the_folders(client, workspace, registry, spelled):
    # Also when the file it leads to is one the agent registered: a link is
    # not the path that file is listed under.
    outside = workspace.parent / "outside"
    registry.register("note.md", str(outside / "note.md"))
    (workspace / "saved" / "link.md").symlink_to(outside / "note.md")
    (workspace / "saved" / "folder").symlink_to(outside, target_is_directory=True)
    for name in ("saved/link.md", "saved/folder/note.md"):
        path = name if spelled == "relative" else str(workspace / name)
        for route in READS:
            assert await _read(client, route, path) == (403, ""), (route, path)
        assert await _save(client, path) == 403
    assert (outside / "note.md").read_text() == "secret"


async def test_a_symlink_inside_the_folders_is_followed(client, workspace):
    (workspace / "saved" / "latest.md").symlink_to(workspace / NOTE)
    for route in READS:
        assert await _read(client, route, "saved/latest.md") == (200, "workspace")


async def test_a_registered_file_is_reached_by_its_own_path_only(client, workspace, registry):
    outside = workspace.parent / "outside" / "note.md"
    registry.register("note.md", str(outside))
    for route in READS:
        assert await _read(client, route, str(outside)) == (200, "secret")
        assert await _read(client, route, "../outside/note.md") == (403, "")


# ── a public visitor: their own session's files ──────────────────────


async def test_a_visitor_reaches_their_own_files_by_a_relative_path(client, workspace, monkeypatch):
    _public(monkeypatch, MINE)
    _put(workspace / f"output/{MINE}/note.md", "workspace")
    for path in (NOTE, f"output/{MINE}/note.md"):
        for route in READS:
            assert await _read(client, route, path) == (200, "workspace")
    assert await _save(client, NOTE) == 200
    assert (workspace / NOTE).read_text() == "changed"


@pytest.mark.parametrize("path", [
    f"saved/tmp/{THEIRS}/note.md",
    f"saved/tmp/{MINE}/../{THEIRS}/note.md",
    f"saved/tmp/{MINE}/theirs.md",          # a symlink to it
    "saved/shared.md",
    "../outside/note.md",
])
async def test_a_visitor_never_reaches_another_sessions_files(client, workspace, monkeypatch, path):
    theirs = workspace / f"saved/tmp/{THEIRS}/note.md"
    (workspace / f"saved/tmp/{MINE}/theirs.md").symlink_to(theirs)
    _put(workspace / "saved/shared.md", "the owner's")
    _public(monkeypatch, MINE)
    for spelled in (path, str(workspace / path)):
        for route in READS:
            assert await _read(client, route, spelled) == (403, ""), (route, spelled)
        assert await _save(client, spelled) == 403
    assert theirs.read_text() == "theirs"


async def test_a_visitor_without_a_session_reaches_nothing(client, workspace, monkeypatch):
    _public(monkeypatch, None)
    for route in READS:
        assert await _read(client, route, NOTE) == (403, "")
    assert await _save(client, NOTE) == 403
