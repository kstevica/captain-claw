"""Files a turn writes in the shared folders (vfs:) get a card in the web chat.

The chat showed a card only for new files in the agent's own saved/ folder. A
report the agent wrote to ``vfs:<folder>/report.md`` was only a path in the
reply. Now every file in the shared folders that the turn wrote (write, edit,
docx, xlsx, pptx) or named in its reply and changed gets a card too, sent as
``vfs:<folder>/<path>`` so Flight Deck opens it through its folder routes.
"""

from __future__ import annotations

import json
import os
import time
import types
from pathlib import Path

import pytest

from captain_claw import turn_deliverables as td
from captain_claw.session import Session


@pytest.fixture
def world(tmp_path, monkeypatch):
    # The data dir is fd-data/; a linked folder lives outside it.
    monkeypatch.setenv("CLAW_VFS_ROOT", str(tmp_path / "fd-data" / "vfs"))
    monkeypatch.setenv("CLAW_VFS_USER", "owner1")
    for var in ("FD_OWNER_ID", "CLAW_VFS_SCOPE", "CLAW_VFS_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    saved = tmp_path / "workspace" / "saved"
    (saved / "output").mkdir(parents=True)
    vroot = tmp_path / "fd-data" / "vfs" / "owner1"
    (vroot / "gtm-prep").mkdir(parents=True)
    linked = tmp_path / "elsewhere" / "notes"
    linked.mkdir(parents=True)
    (vroot / ".vfs-links.json").write_text(json.dumps({"notes": {"path": str(linked), "mode": "rw"}}))
    session = Session(id="s1", name="t")
    session.add_message("user", "write the prep doc", origin="human", channel="web")
    agent = types.SimpleNamespace(
        session=session,
        tools=types.SimpleNamespace(get_saved_base_path=lambda create=False: saved),
        _current_session_slug=lambda: "s1",
    )
    return types.SimpleNamespace(saved=saved.resolve(), vroot=vroot.resolve(), linked=linked.resolve(),
                                 session=session, agent=agent, started=time.time() - 1, tmp=tmp_path)


def _write(path: Path, data: bytes = b"x" * 10, *, age: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if age:
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
    return path.resolve()


def _tool(world, tool: str, content: str) -> None:
    world.session.add_message("tool", content, tool_name=tool, tool_call_id=tool)


def _msgs(world) -> list[dict]:
    return list(world.session.messages)


# ── which files ────────────────────────────────────────────────────────────


def test_a_file_written_to_a_folder_is_found_as_its_vfs_path(world):
    doc = _write(world.vroot / "gtm-prep" / "prep.md")
    _tool(world, "write", f"Written 300 chars (9 lines) to {doc} (requested: vfs:gtm-prep/prep.md)")
    assert td.vfs_files_this_turn(_msgs(world), "Done.", world.started) == [("vfs:gtm-prep/prep.md", doc)]


def test_a_file_the_reply_names_and_the_turn_changed_is_found(world):
    # A script wrote it: no file tool said so, the reply names it.
    table = _write(world.vroot / "gtm-prep" / "data" / "leads.csv")
    reply = "The list is in `vfs:gtm-prep/data/leads.csv`."
    assert td.vfs_files_this_turn(_msgs(world), reply, world.started) == [
        ("vfs:gtm-prep/data/leads.csv", table)]


def test_a_file_the_reply_only_mentions_gets_nothing(world):
    _write(world.vroot / "gtm-prep" / "source.md", age=3600)
    reply = "I read vfs:gtm-prep/source.md in full."
    assert td.vfs_files_this_turn(_msgs(world), reply, world.started) == []


def test_documents_and_edits_in_a_folder_are_found(world):
    deck = _write(world.vroot / "gtm-prep" / "deck.pptx")
    memo = _write(world.vroot / "gtm-prep" / "memo.md")
    _tool(world, "pptx", f"Created {deck} (2,048 bytes, 6 slide(s)).")
    _tool(world, "edit", f"Replaced 1 occurrence\nFile: {memo}")
    got = td.vfs_files_this_turn(_msgs(world), "", world.started)
    assert got == [("vfs:gtm-prep/deck.pptx", deck), ("vfs:gtm-prep/memo.md", memo)]


def test_a_linked_folder_shows_as_its_name(world):
    note = _write(world.linked / "today.md")
    _tool(world, "write", f"Written 20 chars (1 lines) to {note} (requested: vfs:notes/today.md)")
    assert td.vfs_files_this_turn(_msgs(world), "", world.started) == [("vfs:notes/today.md", note)]


def test_each_file_once_whether_written_or_named(world):
    doc = _write(world.vroot / "gtm-prep" / "prep.md")
    _tool(world, "write", f"Written 300 chars (9 lines) to {doc} (requested: vfs:gtm-prep/prep.md)")
    reply = "Saved to vfs:gtm-prep/prep.md (also at vfs://gtm-prep/prep.md)."
    assert td.vfs_files_this_turn(_msgs(world), reply, world.started) == [("vfs:gtm-prep/prep.md", doc)]


def test_nothing_hidden_outside_or_climbing_out(world):
    _write(world.vroot / "gtm-prep" / ".vfs-meta.jsonl")
    _write(world.vroot / "gtm-prep" / ".cache" / "x.md")
    _write(world.vroot / "other" / "secret.md")
    outside = _write(world.tmp / "home" / "secret.md")
    saved = _write(world.saved / "output" / "r.md")
    _tool(world, "write", f"Written 9 chars (1 lines) to {outside}")
    _tool(world, "write", f"Written 9 chars (1 lines) to {saved}")
    reply = ("vfs:gtm-prep/.vfs-meta.jsonl vfs:gtm-prep/.cache/x.md "
             "vfs:gtm-prep/../../other/secret.md vfs:@pack/a.md")
    assert td.vfs_files_this_turn(_msgs(world), reply, world.started) == []


def test_a_failed_write_and_other_tools_name_nothing(world):
    doc = _write(world.vroot / "gtm-prep" / "prep.md")
    _tool(world, "write", f"Error: Written 0 chars (0 lines) to {doc}")
    _tool(world, "shell", f"Written 300 chars (9 lines) to {doc}")
    assert td.vfs_files_this_turn(_msgs(world), "", world.started) == []


def test_no_turn_start_means_nothing(world):
    _write(world.vroot / "gtm-prep" / "prep.md")
    assert td.vfs_files_this_turn([], "vfs:gtm-prep/prep.md", 0.0) == []


def test_many_files_keep_the_last_named(world):
    for i in range(4):
        _write(world.vroot / "gtm-prep" / f"f{i}.md")
    reply = " ".join(f"vfs:gtm-prep/f{i}.md" for i in range(4))
    got = td.vfs_files_this_turn(_msgs(world), reply, world.started, limit=2)
    assert [shown for shown, _p in got] == ["vfs:gtm-prep/f2.md", "vfs:gtm-prep/f3.md"]


# ── the web chat's cards ───────────────────────────────────────────────────


async def test_the_web_chat_gets_a_card_for_a_folder_file(world):
    from captain_claw.web.chat_handler import _send_reply_images

    doc = _write(world.vroot / "gtm-prep" / "prep.md", b"#" * 34)
    page = _write(world.vroot / "gtm-prep" / "brief.html")
    report = _write(world.saved / "output" / "r.xlsx")
    _tool(world, "write", f"Written 34 chars (1 lines) to {doc} (requested: vfs:gtm-prep/prep.md)")
    frames: list[dict] = []
    await _send_reply_images(frames.append, world.agent, 0,
                             "Done: vfs:gtm-prep/prep.md and vfs:gtm-prep/brief.html", world.started)
    assert [(f["role"], f["content"]) for f in frames] == [
        ("file", str(report)), ("file", "vfs:gtm-prep/prep.md"), ("html_file", "vfs:gtm-prep/brief.html")]
    assert frames[1]["name"] == "prep.md" and frames[1]["size"] == 34
    assert page.is_file()


async def test_a_members_or_visitors_turn_gets_no_folder_cards(world):
    from captain_claw.web.chat_handler import _send_reply_images

    doc = _write(world.vroot / "gtm-prep" / "prep.md")
    _tool(world, "write", f"Written 9 chars (1 lines) to {doc} (requested: vfs:gtm-prep/prep.md)")
    frames: list[dict] = []
    await _send_reply_images(frames.append, world.agent, 0, "vfs:gtm-prep/prep.md", world.started,
                             own_session_only=True)
    assert frames == []
