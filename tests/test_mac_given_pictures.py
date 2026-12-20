"""A picture of their Mac that the agent took for the person reaches them.

Asked from a phone for a screenshot of the Mac, an agent took pictures that
only it saw. ``mac`` shot with send=true keeps the picture apart and names it
on a line of its answer; every surface that shows or sends a turn's pictures
reads that line — the web chat as the turn runs, Telegram and the other chat
bridges, WhatsApp and the devices — and none of them sends the pictures the
agent took to see by.
"""

from __future__ import annotations

import os
import time
import types
from pathlib import Path

import pytest

from captain_claw import mac_ledger as ml
from captain_claw import platform_adapter as pa
from captain_claw import reply_images as ri
from captain_claw.session import Session


@pytest.fixture(autouse=True)
def _fresh_results():
    ri._RESULTS.clear()
    yield
    ri._RESULTS.clear()


@pytest.fixture
def world(tmp_path):
    saved = tmp_path / "workspace" / "saved"
    for sub in (f"{ml.GIVEN_DIR}/s1", "media/s1"):
        (saved / sub).mkdir(parents=True, exist_ok=True)
    session = Session(id="s1", name="t")
    session.add_message("user", "open the folder and send me a screenshot of it", origin="human", channel="web")
    agent = types.SimpleNamespace(
        session=session,
        tools=types.SimpleNamespace(get_saved_base_path=lambda create=False: saved),
        _current_session_slug=lambda: "s1",
    )
    return types.SimpleNamespace(saved=saved.resolve(), session=session, agent=agent, started=time.time() - 1)


def _picture(path: Path, *, age: float = 0.0) -> Path:
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"x" * 20)
    if age:
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
    return path.resolve()


def _shot(world, path: Path, *, given: bool) -> None:
    text = f"A picture of “Documents”.\nPath: {path}\n" + (f"{ml.GIVEN_MARK}{path}\n" if given else "")
    world.session.add_message("tool", text, tool_name="mac", tool_call_id="mac")


def _turn(world):
    own = _picture(world.saved / "media" / "s1" / "mac_1.jpg")
    given = _picture(world.saved / ml.GIVEN_DIR / "s1" / "screenshot-20260101-101010.jpg")
    _shot(world, own, given=False)
    _shot(world, given, given=True)
    return own, given


def test_the_chat_bridges_send_the_given_picture_and_not_the_agents_own(world):
    own, given = _turn(world)
    got = pa.collect_turn_generated_image_paths(world.session, 0, saved_root=world.saved, since=world.started)
    assert got == [given]
    assert pa.tool_picture_paths("mac", world.session.messages[-1]["content"], ("image_gen",)) == [given]
    assert pa.tool_picture_paths("mac", world.session.messages[-2]["content"], ("image_gen",)) == []
    assert pa.tool_picture_paths("mac", "Error: " + world.session.messages[-1]["content"], ("image_gen",)) == []
    assert pa.tool_picture_paths("image_gen", f"Path: {own}", ("image_gen",)) == [own]
    assert pa.tool_picture_paths("shell", f"Path: {own}", ("image_gen",)) == []


def test_a_given_picture_from_an_earlier_turn_is_not_sent_again(world):
    old = _picture(world.saved / ml.GIVEN_DIR / "s1" / "screenshot-20250101-101010.jpg", age=3600)
    _shot(world, old, given=True)
    assert pa.collect_turn_generated_image_paths(world.session, 0, saved_root=world.saved, since=world.started) == []


def test_a_line_that_names_a_file_that_isnt_there_gives_nothing(world):
    gone = world.saved / ml.GIVEN_DIR / "s1" / "screenshot-20260101-000000.jpg"
    assert pa.given_mac_pictures(f"{ml.GIVEN_MARK}{gone}") == []


async def test_whatsapp_and_the_devices_get_it_once(world, monkeypatch):
    from captain_claw.tools.whatsapp_send_file import collect_turn_media

    async def no_jev() -> bool:
        return False

    monkeypatch.setattr(ri, "ready", no_jev)
    own, given = _turn(world)
    got = await collect_turn_media(world.agent, 0, "Here is the screenshot of the folder.", world.started)
    assert [Path(p).resolve() for p in got] == [given]


async def test_the_reply_picture_finder_leaves_the_macs_pictures_alone_once_one_was_given(world, monkeypatch):
    seen: list[list[Path]] = []

    async def pick(request, reply, pictures, saved_root):
        seen.append(list(pictures))
        return pictures[0] if pictures else None

    monkeypatch.setattr(ri, "jev_pick", pick)
    own, given = _turn(world)
    assert await ri.find(world.agent, "Here is the screenshot.", 0, world.started) == []
    assert seen == []                                   # nothing left to choose among: Jev isn't asked


async def test_with_none_given_the_agents_own_pictures_stay_what_jev_may_pick_from(world, monkeypatch):
    # The net under an agent that took a picture and forgot to send it.
    async def pick(request, reply, pictures, saved_root):
        return pictures[0]

    monkeypatch.setattr(ri, "jev_pick", pick)
    own = _picture(world.saved / "media" / "s1" / "mac_1.jpg")
    _shot(world, own, given=False)
    assert await ri.find(world.agent, "Here is the screenshot.", 0, world.started) == [own]


def test_the_web_chat_doesnt_card_it_a_second_time(world):
    from captain_claw.web.chat_handler import _carded_this_turn

    own, given = _turn(world)
    assert _carded_this_turn(list(world.session.messages), world.saved.parent) == {str(given)}


def test_the_web_chat_shows_it_as_the_turn_runs():
    # Both tool-output callbacks hand the Mac's answers to the same reader.
    import inspect

    from captain_claw import web_server

    source = inspect.getsource(web_server)
    assert source.count("tool_picture_paths(normalized, str(output), self._CHAT_PICTURE_TOOLS)") == 2
    assert "mac" not in web_server.WebServer._CHAT_PICTURE_TOOLS
