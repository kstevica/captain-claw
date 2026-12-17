"""vfs copy: one file between the agent's own files and its shared folders, any
type, without its contents going through the model. And the Mac tool's put_file
takes a vfs: path."""

from __future__ import annotations

import json
import types

import pytest

from captain_claw import deck_confine, speaker
from captain_claw.tools.vfs import COPY_MEMBER_REFUSED, VfsTool

PDF = b"%PDF-1.7\x00\xff\xfe binary bytes"


@pytest.fixture()
def place(tmp_path, monkeypatch):
    """A VFS root with a writable folder and a read-only Drive mount, and an
    agent workspace with one saved file."""
    root = tmp_path / "vfs"
    monkeypatch.setenv("CLAW_VFS_ROOT", str(root))
    monkeypatch.setenv("CLAW_VFS_USER", "local")
    for var in ("FD_OWNER_ID", "CLAW_VFS_SCOPE", "CLAW_VFS_PROJECT", "CLAW_CONFINE"):
        monkeypatch.delenv(var, raising=False)
    uroot = root / "local"
    (uroot / "reports").mkdir(parents=True)
    mount = uroot / ".drive" / "DRIVE"
    mount.mkdir(parents=True)
    (mount / "readme.txt").write_text("drive docs")
    (uroot / ".vfs-links.json").write_text(json.dumps({
        "DRIVE": {"path": str(mount), "mode": "ro", "kind": "gdrive"},
    }))
    ws = tmp_path / "ws"
    mine = ws / "saved" / "showcase" / "s-1" / "report.pdf"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(PDF)
    registered: list[dict] = []
    kw = {"_runtime_base_path": str(ws), "_saved_base_path": str(ws / "saved"), "_session_id": "s-1",
          "_file_registry": types.SimpleNamespace(register=lambda **k: registered.append(k),
                                                  resolve=lambda name: None)}
    return types.SimpleNamespace(uroot=uroot, ws=ws, mine=mine, kw=kw, registered=registered)


async def copy(place, **args):
    return await VfsTool().execute(action="copy", **args, **place.kw)


async def test_an_own_file_goes_into_a_shared_folder_byte_for_byte(place):
    got = await copy(place, path="saved/showcase/s-1/report.pdf", to="vfs:reports/")
    assert got.success, got.error
    assert (place.uroot / "reports" / "report.pdf").read_bytes() == PDF
    assert "saved/showcase/s-1/report.pdf -> vfs:reports/report.pdf" in got.content
    assert f"({len(PDF):,} bytes)" in got.content
    assert str(place.ws) not in got.content          # its own files as its tools show them
    # By its absolute path too, and under a new name; a folder that isn't there yet is made.
    got = await copy(place, path=str(place.mine), to="vfs:reports/2026/q4.pdf")
    assert got.success and (place.uroot / "reports" / "2026" / "q4.pdf").read_bytes() == PDF


async def test_a_shared_file_comes_among_its_own_files(place):
    (place.uroot / "reports" / "plan.xlsx").write_bytes(PDF)
    got = await copy(place, path="vfs:reports/plan.xlsx", to="plan.xlsx")
    kept = place.ws / "saved" / "tmp" / "s-1" / "plan.xlsx"
    assert got.success and kept.read_bytes() == PDF
    assert "vfs:reports/plan.xlsx -> saved/tmp/s-1/plan.xlsx" in got.content
    assert place.registered == [{"logical_path": "plan.xlsx", "physical_path": str(kept), "task_id": ""}]
    # Into a folder of its own, keeping the name.
    got = await copy(place, path="vfs:reports/plan.xlsx", to="saved/downloads/")
    assert got.success and (place.ws / "saved" / "downloads" / "s-1" / "plan.xlsx").read_bytes() == PDF
    # Between two shared folders.
    got = await copy(place, path="vfs:reports/plan.xlsx", to="vfs:archive/plan.xlsx")
    assert got.success and (place.uroot / "archive" / "plan.xlsx").read_bytes() == PDF


async def test_what_copy_refuses_and_says(place):
    async def refused(**args) -> str:
        got = await copy(place, **args)
        assert not got.success
        return got.error

    assert "one side is a vfs: path" in await refused(path="saved/showcase/s-1/report.pdf", to="other.pdf")
    assert "needs path" in await refused(path="", to="vfs:reports/")
    assert "No such file" in await refused(path="saved/nope.pdf", to="vfs:reports/")
    assert "No such file" in await refused(path="vfs:reports", to="x/")         # a folder isn't a file
    assert "cannot be changed" in await refused(path="saved/showcase/s-1/report.pdf", to="vfs:DRIVE/")
    assert "escapes" in await refused(path="saved/showcase/s-1/report.pdf", to="vfs:../../etc/x")
    # Never over a file that is there, unless asked.
    assert (await copy(place, path=str(place.mine), to="vfs:reports/r.pdf")).success
    (place.uroot / "reports" / "r.pdf").write_bytes(b"theirs")
    assert "already there" in await refused(path=str(place.mine), to="vfs:reports/r.pdf")
    assert (place.uroot / "reports" / "r.pdf").read_bytes() == b"theirs"
    assert (await copy(place, path=str(place.mine), to="vfs:reports/r.pdf", overwrite=True)).success
    assert (place.uroot / "reports" / "r.pdf").read_bytes() == PDF
    assert "the file itself" in await refused(path="vfs:reports/r.pdf", to="vfs:reports/r.pdf", overwrite=True)
    # A shared folder at `to`, without the trailing slash: the copy goes into it.
    (place.uroot / "reports" / "inner").mkdir()
    got = await copy(place, path=str(place.mine), to="vfs:reports/inner")
    assert got.success and (place.uroot / "reports" / "inner" / "report.pdf").exists()
    # A folder alone is the folder, there or not yet.
    got = await copy(place, path=str(place.mine), to="vfs:new-folder")
    assert got.success and (place.uroot / "new-folder" / "report.pdf").read_bytes() == PDF


async def test_a_shared_agent_member_never_copies(place, monkeypatch):
    monkeypatch.setattr(speaker, "member_bound", lambda: True)
    got = await copy(place, path=str(place.mine), to="vfs:reports/")
    assert not got.success and got.error == COPY_MEMBER_REFUSED
    assert not (place.uroot / "reports" / "report.pdf").exists()
    _, why = speaker.check_tool_paths("vfs", {"action": "copy", "path": "x", "to": "vfs:reports/"}, None)
    assert why and why.startswith(speaker.PATH_REFUSED_PREFIX)


def test_on_a_sign_in_deck_path_is_read_and_to_written():
    args = {"action": "copy", "path": "saved/a.pdf", "to": "vfs:reports/"}
    assert deck_confine._kind("vfs", "path", "vfs", args) == "read"
    assert deck_confine._kind("vfs", "to", "vfs", args) == "write"
    assert deck_confine._kind("vfs", "path", "vfs", {"action": "ls"}) == "vfs"   # the rest as before


def test_the_description_names_copy():
    assert "copy (path -> to" in VfsTool.description
    assert "copy" in VfsTool.parameters["properties"]["action"]["enum"]
