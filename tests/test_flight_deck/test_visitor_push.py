"""Notifications on a public agent's visitor's devices (visitor_push.py).

* **What's sent** is encrypted for the device (RFC 8291, checked against the
  RFC's own example) and signed with the deck's key (RFC 8292), made once and
  kept owner-only.
* **Where**: only https on a browser's push service: Flight Deck posts nowhere
  else, whatever a visitor's browser (or anyone with their token) says.
* **Whose**: the visitor's own devices, on the page they turned them on for;
  another visitor's list, page or open chat never counts.
* **When**: a reply to the visitor (their own message, or one of their
  scheduled tasks) that no page of theirs shows: hidden, unfocused, on another
  chat, or closed while the agent was still answering (its agent socket stays
  until that reply ends, sending nothing, only for a page with notifications
  on). Never for a turn that isn't theirs, a replay, or a visit Flight Deck
  ended.
"""

# ruff: noqa: F811 — the fixtures come from test_public_agents
from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import time
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from captain_claw.flight_deck import fd_scheduler as fs
from captain_claw.flight_deck import public_schedules as ps
from captain_claw.flight_deck import visitor_push as vp
from test_flight_deck.test_agent_sharing import ADMIN, HTTP_FD, REF, _hdr, _recv
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _bearer,
    _guest_id,
    _make_code,
    _open_visitor,
    _visitor_token,
    pws,
)

PUSH = f"/fd/public/a/{SLUG}/push"
FCM = "https://fcm.googleapis.com/fcm/send/device-one"


@pytest.fixture(autouse=True)
def deck_key(tmp_path, monkeypatch):
    """The deck's key in this test's folder; nothing really posted."""
    monkeypatch.setattr(vp, "_key_dir", tmp_path)
    monkeypatch.setattr(vp, "_key", None)
    monkeypatch.setattr(vp, "_DECIDED", type(vp._DECIDED)())
    yield
    vp._WATCHING.clear()


def _device(endpoint: str = FCM) -> tuple[dict, ec.EllipticCurvePrivateKey]:
    """A browser's subscription, with the key only it holds."""
    key = ec.generate_private_key(ec.SECP256R1())
    return {"endpoint": endpoint,
            "keys": {"p256dh": vp._b64(vp._point(key.public_key())), "auth": vp._b64(os.urandom(16))}}, key


class Sent:
    """What would have gone to the push services: (endpoint, message)."""

    def __init__(self, monkeypatch, status: int = 201):
        self.items: list[tuple[str, dict]] = []
        self.status = status
        real = vp.encrypt

        def encrypt(payload, *a, **kw):
            self._last = json.loads(payload)
            return real(payload, *a, **kw)

        async def post(endpoint, body, auth):
            assert auth.startswith("vapid t=") and body
            self.items.append((endpoint, self._last))
            return self.status

        monkeypatch.setattr(vp, "encrypt", encrypt)
        monkeypatch.setattr(vp, "_post", post)

    def wait(self, n: int = 1, timeout: float = 5.0) -> list[tuple[str, dict]]:
        end = time.time() + timeout
        while time.time() < end and len(self.items) < n:
            time.sleep(0.02)
        assert len(self.items) >= n, self.items
        return self.items

    def none_for(self, seconds: float = 0.6) -> None:
        time.sleep(seconds)
        assert self.items == []


# ── What's sent ──────────────────────────────────────────────────────────


def test_encryption_matches_rfc_8291_example():
    """RFC 8291 §5: the same keys and salt give the RFC's body, byte for byte."""
    sender = ec.derive_private_key(
        int.from_bytes(vp._unb64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1())
    body = vp.encrypt(
        b"When I grow up, I want to be a watermelon",
        "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4",
        "BTBZMqHH6r4Tts7J_aSIgg", salt=vp._unb64("DGv6ra1nlYgDCS1FRnbzlw"), sender=sender)
    assert vp._b64(body) == (
        "DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6"
        "TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qul"
        "cy4a-fN")


def test_each_message_has_a_fresh_key_and_salt():
    sub, _key = _device()
    one = vp.encrypt(b"hello", sub["keys"]["p256dh"], sub["keys"]["auth"])
    two = vp.encrypt(b"hello", sub["keys"]["p256dh"], sub["keys"]["auth"])
    assert one[:16] != two[:16] and one[21:86] != two[21:86]


def test_the_request_is_signed_with_the_decks_key():
    header = vp.vapid_header("https://web.push.apple.com/abc?x=1", "https://deck.example", now=1000)
    t, k = header.removeprefix("vapid ").split(", ")
    token, key = t.removeprefix("t="), k.removeprefix("k=")
    assert key == vp.public_key()
    head, claims, sig = token.split(".")
    assert json.loads(vp._unb64(head)) == {"typ": "JWT", "alg": "ES256"}
    assert json.loads(vp._unb64(claims)) == {"aud": "https://web.push.apple.com", "exp": 1000 + 12 * 3600,
                                             "sub": "https://deck.example"}
    raw = vp._unb64(sig)
    der = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
    pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), vp._unb64(key))
    pub.verify(der, f"{head}.{claims}".encode(), ec.ECDSA(hashes.SHA256()))  # raises if not


def test_the_key_is_made_once_and_kept_owner_only(tmp_path, monkeypatch):
    first = vp.public_key()
    path = tmp_path / vp.KEY_FILE
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    monkeypatch.setattr(vp, "_key", None)  # a restart reads it back
    assert vp.public_key() == first
    assert len(base64.urlsafe_b64decode(first + "=")) == 65


def test_the_body_is_the_replys_first_words():
    text = "## Tides\n\n**High tide** at 09:12, see [the table](https://x.example/t).\n```\ncode\n```\nMore."
    assert vp.excerpt(text) == "Tides High tide at 09:12, see the table. More."
    long = vp.excerpt("word " * 100)
    assert len(long) == vp.BODY_MAX and long.endswith("…")


# ── Where ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("url", [
    "https://fcm.googleapis.com/fcm/send/abc",
    "https://web.push.apple.com/QGx",
    "https://updates.push.services.mozilla.com/wpush/v2/abc",
    "https://wns2-par02p.notify.windows.com/w/?token=abc",
    "https://FCM.googleapis.com:443/fcm/send/abc",
])
def test_a_browsers_push_service(url):
    assert vp.check_endpoint(url) == url


@pytest.mark.parametrize("url", [
    "http://fcm.googleapis.com/fcm/send/abc",                 # not https
    "https://localhost/fcm/send/abc",
    "https://127.0.0.1/x",
    "https://10.0.0.2:25080/fd/agents",
    "https://fcm.googleapis.com.example.com/x",               # only looks like one
    "https://examplepush.apple.com/x",
    "https://fcm.googleapis.com:8443/x",                      # another port
    "https://user:pw@fcm.googleapis.com/x",
    "file:///etc/passwd",
    "",
    "https://fcm.googleapis.com/" + "a" * 1100,
])
def test_nowhere_else(url):
    with pytest.raises(vp.DeviceRefused):
        vp.check_endpoint(url)


# ── Whose ────────────────────────────────────────────────────────────────


class FakeDB:
    def __init__(self):
        self.settings: dict[tuple[str, str], str] = {}
        self.rows: dict[str, dict] = {}

    async def get_setting(self, uid, key):
        return self.settings.get((uid, key))

    async def set_settings(self, uid, values):
        self.settings.update({(uid, k): v for k, v in values.items()})

    async def get_public_agent(self, ref):
        return self.rows.get(ref)


def _page(db: FakeDB, ref: str, slug: str, title: str = "Tide Helper", enabled: bool = True) -> None:
    db.rows[ref] = {"agent_ref": ref, "slug": slug, "enabled": enabled,
                    "settings": json.dumps({"title": title})}


async def test_a_visitors_devices_are_their_own():
    db = FakeDB()
    one, _ = _device()
    await vp.add(db, "guest-a", "ref-1", one, "https://deck.example")
    await vp.add(db, "guest-a", "ref-1", one, "https://deck.example")  # again: kept once
    assert [d["endpoint"] for d in await vp.devices(db, "guest-a")] == [FCM]
    assert (await vp.devices(db, "guest-a"))[0]["contact"] == "https://deck.example"
    assert await vp.devices(db, "guest-b") == []
    assert await vp.remove(db, "guest-b", "ref-1", FCM) is False  # someone else's: nothing
    assert await vp.has_devices(db, "guest-a", "ref-1")
    assert not await vp.has_devices(db, "guest-a", "ref-2")
    for i in range(vp.MAX_DEVICES + 2):
        await vp.add(db, "guest-a", "ref-1", _device(f"https://web.push.apple.com/d{i}")[0])
    kept = await vp.devices(db, "guest-a")
    assert len(kept) == vp.MAX_DEVICES and kept[-1]["endpoint"].endswith(f"d{vp.MAX_DEVICES + 1}")
    bad = {"endpoint": FCM, "keys": {"p256dh": "AAAA", "auth": "BBBB"}}
    with pytest.raises(vp.DeviceRefused):
        await vp.add(db, "guest-a", "ref-1", bad)


async def test_a_notification_goes_to_that_visitors_devices_on_that_page(monkeypatch):
    sent = Sent(monkeypatch)
    db = FakeDB()
    _page(db, "ref-1", "tides")
    _page(db, "ref-2", "other")
    await vp.add(db, "guest-a", "ref-1", _device("https://fcm.googleapis.com/a-on-1")[0])
    await vp.add(db, "guest-a", "ref-2", _device("https://fcm.googleapis.com/a-on-2")[0])
    await vp.add(db, "guest-b", "ref-1", _device("https://fcm.googleapis.com/b-on-1")[0])
    n = await vp.notify(db, "guest-a", "ref-1", "B", body="**High tide** at 09:12.")
    assert n == 1
    assert sent.items == [("https://fcm.googleapis.com/a-on-1", {
        "title": "Tide Helper", "body": "High tide at 09:12.", "url": "/a/tides#lane=B", "lane": "B",
        "tag": "tides:B", "icon": "/fd/public/a/tides/icon-192.png"})]
    # A page that's off sends nothing.
    _page(db, "ref-1", "tides", enabled=False)
    assert await vp.notify(db, "guest-a", "ref-1", "A", body="x") == 0


async def test_a_device_its_push_service_says_is_gone_is_forgotten(monkeypatch):
    sent = Sent(monkeypatch, status=410)
    db = FakeDB()
    _page(db, "ref-1", "tides")
    await vp.add(db, "guest-a", "ref-1", _device()[0])
    assert await vp.notify(db, "guest-a", "ref-1", "A", body="hi") == 0
    assert len(sent.items) == 1 and await vp.devices(db, "guest-a") == []


# ── When ─────────────────────────────────────────────────────────────────


class Page(SimpleNamespace):
    """A socket as visitor_push sees it (one object per socket, like _MemberConn)."""

    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _conn(sub="guest-a", ref="ref-1", lane="A", *, seen=True, public=True, outstanding=(),
          recheck=None, title=""):
    return Page(sub=sub, ref=ref, lane=lane, slug="helper", seen=seen, public=public,
                closed=False, outstanding=set(outstanding), push_reply="", push_title=title,
                recheck=recheck)


@pytest.fixture
def told(monkeypatch):
    calls: list[dict] = []

    async def notify(db, guest_id, ref, lane, *, body, title=""):
        calls.append({"guest": guest_id, "ref": ref, "lane": lane, "body": body, "title": title})
        return 1

    monkeypatch.setattr(vp, "notify", notify)
    monkeypatch.setattr("captain_claw.flight_deck.auth.get_db", lambda: None)
    return calls


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)
    if vp._TASKS:
        await asyncio.gather(*list(vp._TASKS))


def _reply(conn, tid: str, text: str = "High tide at 09:12.", **extra) -> None:
    vp.note(conn, json.dumps({"type": "chat_message", "role": "assistant", "content": text, **extra}))
    vp.note(conn, json.dumps({"type": "status", "status": "ready", "turn_end": tid}))


async def test_their_reply_with_no_page_showing_it(told):
    conn = _conn(outstanding={"t1"}, title="⏰ Tides")
    _reply(conn, "t1")
    await _settle()
    assert told == [{"guest": "guest-a", "ref": "ref-1", "lane": "A", "body": "High tide at 09:12.",
                     "title": "⏰ Tides"}]


async def test_not_while_a_page_of_theirs_shows_that_chat(told):
    page = _conn(seen=True)
    vp.attach("guest-a", page)
    try:
        _reply(_conn(outstanding={"t1"}), "t1")
        await _settle()
        assert told == []
        # Hidden, unfocused, or on another chat: it doesn't show it.
        vp.set_seen(page, False)
        _reply(_conn(outstanding={"t2"}), "t2")
        vp.set_seen(page, True)
        page.lane = "B"
        _reply(_conn(outstanding={"t3"}), "t3")
        page.lane, page.closed = "A", True
        _reply(_conn(outstanding={"t4"}), "t4")
        await _settle()
        assert len(told) == 3
    finally:
        vp.detach("guest-a", page)
    assert "guest-a" not in vp._PAGES


async def test_another_visitors_page_never_counts(told):
    theirs = _conn(sub="guest-b", seen=True)
    vp.attach("guest-b", theirs)
    try:
        _reply(_conn(outstanding={"t1"}), "t1")
        await _settle()
        assert [c["guest"] for c in told] == ["guest-a"]
    finally:
        vp.detach("guest-b", theirs)


async def test_only_their_own_turn_and_once(told):
    # A turn this socket didn't start, a replay, an automation lane's, an empty one: nothing.
    _reply(_conn(), "t-not-theirs")
    conn = _conn(outstanding={"t1", "t2", "t3"})
    _reply(conn, "t1", replay=True)
    _reply(conn, "t2", automation_lane="cron")
    vp.note(conn, json.dumps({"type": "status", "status": "ready", "turn_end": "t3"}))
    # A deck member's socket: never.
    _reply(_conn(public=False, outstanding={"t4"}), "t4")
    # The visitor's two pages both hear their reply end: one notification.
    a, b = _conn(outstanding={"t5"}), _conn(outstanding={"t5"})
    _reply(a, "t5")
    _reply(b, "t5")
    await _settle()
    assert len(told) == 1


async def test_not_for_a_visit_that_ended_meanwhile(told):
    async def refused():
        return 4403, "Access removed"

    _reply(_conn(outstanding={"t1"}, recheck=refused), "t1")
    await _settle()
    assert told == []


def test_a_closed_page_is_heard_out_only_with_notifications_on_and_a_reply_due():
    up = object()
    base = dict(public=True, push_on=True, close_code=None, upstream=up, sub="guest-a",
                sent={"t1"}, outstanding={"t1"})
    assert vp.may_watch(SimpleNamespace(**base))
    for change in ({"push_on": False}, {"public": False}, {"close_code": 4403}, {"upstream": None},
                   {"outstanding": set()}, {"sent": set()}):
        assert not vp.may_watch(SimpleNamespace(**{**base, **change})), change
    with vp.watching("guest-a"), vp.watching("guest-a"):
        assert not vp.may_watch(SimpleNamespace(**base))  # a few per visitor
    assert vp.may_watch(SimpleNamespace(**base))


# ── Through the page and the socket ──────────────────────────────────────


def _turn_on(env, token: str, endpoint: str = FCM) -> None:
    sub, _ = _device(endpoint)
    r = env.client.post(f"{HTTP_FD}{PUSH}", json={"subscription": sub, "origin": "https://deck.example"},
                        headers=_bearer(token))
    assert r.status_code == 200, r.text


def _chat(env, s, text: str = "Tide times?") -> tuple[int, dict]:
    """The visitor says *text*; the agent's socket it reached, and the frame."""
    s.send_json({"type": "chat", "content": text})
    end = time.time() + 5
    while time.time() < end:
        with env.agent._cv:
            hits = [(i, f) for i, f in env.agent.frames if f.get("type") == "chat" and f.get("content") == text]
        if hits:
            return hits[-1]
        time.sleep(0.02)
    raise AssertionError(env.agent.frames)


def _answer(env, idx: int, chat: dict, text: str = "High tide at 09:12.") -> None:
    env.agent.push(idx, {"type": "chat_message", "role": "assistant", "content": text})
    env.agent.push(idx, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})


def _agent_socket_open(env, idx: int) -> bool:
    return env.agent.conns[idx].state.name == "OPEN"


def _wait(cond, timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.02)
    assert cond()


class TestThePage:
    def test_turn_on_off_and_only_their_own(self, pws):
        token = _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        assert pws.client.get(f"{HTTP_FD}{PUSH}").status_code == 401
        r = pws.client.get(f"{HTTP_FD}{PUSH}", headers=_bearer(token))
        assert r.status_code == 200 and r.json()["key"] == vp.public_key()
        _turn_on(pws, token)
        stored = pws.portal.call(vp.devices, pws.db, guest)
        assert [(d["endpoint"], d["ref"]) for d in stored] == [(FCM, REF)]
        # Somewhere that isn't a push service: refused, nothing kept.
        bad, _ = _device("https://127.0.0.1:25080/fd/agents")
        r = pws.client.post(f"{HTTP_FD}{PUSH}", json={"subscription": bad}, headers=_bearer(token))
        assert r.status_code == 422
        # Another visitor turning "it" off touches only their own list.
        other = _make_code(pws)
        other_token = _visitor_token(pws, code=other, name="Ben")
        r = pws.client.post(f"{HTTP_FD}{PUSH}/off", json={"endpoint": FCM}, headers=_bearer(other_token))
        assert r.status_code == 200
        assert len(pws.portal.call(vp.devices, pws.db, guest)) == 1
        r = pws.client.post(f"{HTTP_FD}{PUSH}/off", json={"endpoint": FCM}, headers=_bearer(token))
        assert r.status_code == 200 and pws.portal.call(vp.devices, pws.db, guest) == []

    def test_the_service_worker(self, pws):
        r = pws.client.get(f"{HTTP_FD}/a/{SLUG}/sw.js")
        assert r.status_code == 200
        assert r.headers["service-worker-allowed"] == f"/a/{SLUG}"
        assert r.headers["content-type"].startswith("text/javascript")
        assert "showNotification" in r.text and "fetch" not in r.text  # it handles no requests
        assert pws.client.get(f"{HTTP_FD}/a/-x/sw.js").status_code == 404
        assert pws.client.get(f"{HTTP_FD}/a/..%2Fx/sw.js").status_code in (400, 404)


class TestTheSocket:
    def test_presence_is_kept_and_never_reaches_the_agent(self, pws, monkeypatch):
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        _turn_on(pws, token)
        cm, s, _w = _open_visitor(pws, token)
        try:
            s.send_json({"type": "fd_presence", "seen": False})
            idx, chat = _chat(pws, s)
            assert [f["type"] for f in pws.agent.wait_frames(2)] == ["fd_speaker_context", "chat"]
            _answer(pws, idx, chat)
            (endpoint, message), = sent.wait()
            assert endpoint == FCM and message["body"] == "High tide at 09:12."
            assert message["title"] == pws.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}").json()["title"]
            assert message["url"] == f"/a/{SLUG}"
        finally:
            cm.__exit__(None, None, None)

    def test_none_while_the_page_shows_it(self, pws, monkeypatch):
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        _turn_on(pws, token)
        cm, s, _w = _open_visitor(pws, token)
        try:
            s.send_json({"type": "fd_presence", "seen": True})
            idx, chat = _chat(pws, s)
            _answer(pws, idx, chat)
            _recv(s)  # the reply reached the page
            sent.none_for()
        finally:
            cm.__exit__(None, None, None)

    def test_a_page_closed_mid_reply_hears_it_end(self, pws, monkeypatch):
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        _turn_on(pws, token)
        cm, s, _w = _open_visitor(pws, token)
        idx, chat = _chat(pws, s)
        cm.__exit__(None, None, None)  # the visitor left; the agent is still at it
        time.sleep(0.3)
        assert _agent_socket_open(pws, idx)
        assert pws.agent.wait_frames(2)[-1] == chat  # nothing more went to the agent
        _answer(pws, idx, chat)
        (endpoint, message), = sent.wait()
        assert endpoint == FCM and message["body"] == "High tide at 09:12."
        _wait(lambda: not _agent_socket_open(pws, idx))  # and then it goes
        assert vp._WATCHING == {}

    def test_without_notifications_a_closed_page_drops_its_agent_socket(self, pws, monkeypatch):
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        cm, s, _w = _open_visitor(pws, token)
        idx, _chat_frame = _chat(pws, s)
        cm.__exit__(None, None, None)
        _wait(lambda: not _agent_socket_open(pws, idx))
        sent.none_for(0.2)

    def test_a_visit_flight_deck_ends_is_not_heard_out(self, pws, monkeypatch):
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        _turn_on(pws, token)
        cm, s, _w = _open_visitor(pws, token)
        try:
            idx, _chat_frame = _chat(pws, s)
            r = pws.client.patch(f"{HTTP_FD}/fd/public-agents/codes/{pws.code['id']}",
                                 json={"active": False}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            _wait(lambda: not _agent_socket_open(pws, idx))
        finally:
            cm.__exit__(None, None, None)
        sent.none_for(0.2)

    def test_a_scheduled_run_says_the_tasks_name(self, pws, monkeypatch, tmp_path):
        monkeypatch.setattr(fs, "_STORE", fs.SchedulerStore(tmp_path / "scheduler.db"))
        sent = Sent(monkeypatch)
        token = _visitor_token(pws, name="Ana")
        _turn_on(pws, token)
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        job = pws.portal.call(lambda: ps.create(
            pws.db, guest_id=guest, ref=REF, lane="A", code_id=pws.code["id"], agent_slug="helper",
            name="Tides", prompt="Tide times for Split.", schedule="daily 08:00"))
        r = pws.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/schedules/{job['id']}/run", headers=_bearer(token))
        assert r.status_code == 200, r.text
        chat = pws.agent.wait_frames(2)[-1]
        assert chat["content"].startswith(ps.MARK)
        _answer(pws, len(pws.agent.conns) - 1, chat)
        (_endpoint, message), = sent.wait()
        assert message["title"] == "⏰ Tides" and message["body"] == "High tide at 09:12."
