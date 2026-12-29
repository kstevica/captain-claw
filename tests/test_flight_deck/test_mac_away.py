"""Away mode — the Mac's questions reach its person where they are (mac_away.py).

Pinned here:

* a turn that didn't start at a computer (a chat app, the phone app, a
  schedule) reaches the Mac only while the Mac says away mode is on, and the
  Mac is told where the turn came from;
* while away mode is on, the Mac's question is put to ITS person — their
  Flight Deck dialog, their bell, and their Telegram with buttons — and to
  nobody else; the first answer goes back to the Mac, with where it came from;
* only the answers a question can have from away go through: an app "only
  now" / "not now", a step "once" / "don't"; "Don't answer" is a no;
* "for the next 30 min" and "always" are among them only when the computer
  offers them for that question and says what they cover;
* a question the Mac settled, or whose Mac is gone, is over: it leaves the
  dialog, the buttons go, and a late answer changes nothing;
* a Telegram button counts only from the person's own linked chat, and never
  reaches an agent;
* the asking agent doesn't answer for the person: when it goes on to change
  something in the person's browser its question is taken back first;
* on a deck without sign-in a page can't tell the person from anything else
  on the machine: the question is carried by Telegram alone, or not at all;
* a slow or failing Telegram never holds up the Mac's connection, and the Mac
  is told when a question of its isn't out;
* Flight Deck can turn away mode off on the person's Mac; it has no message
  that turns it on.
"""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException

from captain_claw.flight_deck import agent_identity, agent_names, ask_routes, line, person_asks, speaker_grants
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import browser_hands as bh
from captain_claw.flight_deck import mac_away
from captain_claw.flight_deck import mac_hands as mh
from captain_claw.flight_deck import telegram_shared as ts
from captain_claw.flight_deck.agent_identity import AgentCaller
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB

BOT = "123:abc"
TG_ALICE, TG_BOB = "5001", "5002"


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch):
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    for uid, name in (("alice", "Alice"), ("bob", "Bob")):
        await db._db.execute(
            "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
            f" VALUES ('{uid}', '{uid}@x.co', 'x', '{name}', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    for mod in (mh, bh):
        monkeypatch.setattr(mod, "_CONNS", {})
        monkeypatch.setattr(mod, "_ACTS", {})
        monkeypatch.setattr(mod, "_RECENT", {})
    monkeypatch.setattr(mh, "_PINNED", {})
    monkeypatch.setattr(mh, "_HEARD", {})
    speaker_grants._reset_for_tests()
    person_asks.reset_for_tests()
    mac_away.reset_for_tests()

    def _caller(request, *, what):
        raw = request.headers.get("X-Agent-Auth", "")
        owner, _, slug = raw.partition(":")
        if not slug:
            raise HTTPException(403, "Unknown agent")
        return AgentCaller(slug=slug, owner=owner)

    monkeypatch.setattr(agent_identity, "require_agent_caller", _caller)

    async def _name(slug, viewer_id=""):
        return {"scout": "Scout"}.get(slug, slug)

    monkeypatch.setattr(agent_names, "display_name", _name)

    # Telegram: the deck's bot, with nobody linked until a test links them.
    calls: list[dict] = []

    tg = {"delay": 0.0, "fail": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        _, bot, method = request.url.path.split("/", 2)
        calls.append({"method": method, "token": bot[3:], "body": json.loads(request.content or b"{}")})
        if tg["delay"] and method == "sendMessage":
            await asyncio.sleep(tg["delay"])
        if tg["fail"] and method == "sendMessage":
            return httpx.Response(200, json={"ok": False, "description": "Forbidden: bot was blocked by the user"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 700 + len(calls)}})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ts, "_http", lambda: httpx.AsyncClient(transport=transport))
    monkeypatch.setattr(ts, "_state", ts._State())

    def link_telegram(uid: str, tg: str, slug: str = "scout") -> None:
        row = {"user_id": uid, "tg_user_id": tg, "status": "approved", "agent_slug": slug, "agent_name": slug}
        ts._state.token = BOT
        ts._state.links_by_user[uid] = row
        ts._state.links_by_tg[tg] = row

    # The bell: what was rung, and whether the Line was told a phone has it already.
    rung: list[dict] = []
    real_add = db.add_notification

    async def add_notification(user_id, type, title, body="", ref_type="", ref_id="", **kw):
        rung.append({"user": user_id, "title": title, "body": body, "ref": ref_id, "phones_done": line.phones_done.get()})
        return await real_add(user_id, type, title, body, ref_type, ref_id, **kw)

    monkeypatch.setattr(db, "add_notification", add_notification)

    app = FastAPI()
    app.add_middleware(speaker_grants.GrantGuardMiddleware)
    app.include_router(mh.router)
    app.include_router(mh.agent_router)
    app.include_router(mh.owner_router)
    app.include_router(ask_routes.router)
    app.include_router(bh.agent_router)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=20)

    async def pat(uid="alice", name="Desktop · Studio Mac") -> str:
        raw = new_pat()
        await db.create_pat(uid, hash_token(raw), name)
        return raw

    try:
        yield {"client": client, "db": db, "ws": f"ws://127.0.0.1:{port}/fd/clip/desk/ws", "pat": pat,
               "jwt": {"Authorization": f"Bearer {create_access_token('alice')}"},
               "bob_jwt": {"Authorization": f"Bearer {create_access_token('bob')}"},
               "tg": calls, "tg_is": tg, "link_telegram": link_telegram, "rung": rung}
    finally:
        mac_away.reset_for_tests()
        person_asks.reset_for_tests()
        await client.aclose()
        server.should_exit = True
        await task
        await db.close()
        set_auth_db(prev)
        speaker_grants._reset_for_tests()


class FakeMac:
    """The app's side of the socket: says hello (away or not), answers requests, keeps what it is told."""

    def __init__(self, url: str, token: str, *, away: bool | None = True, hello: dict | None = None):
        self.url, self.token, self.away, self.hello = url, token, away, hello or {}
        self.welcome: dict = {}
        self.acts: list[dict] = []
        self.other: list[dict] = []
        self.ws = None
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url)
        hello = {"type": "hello", "token": self.token, "mac": "Studio Mac", "version": "0.4.0", "stopped": []}
        if self.away is not None:              # None: an app from before away mode says nothing about it
            hello["away"] = self.away
        hello.update(self.hello)
        await self.ws.send(json.dumps(hello))
        self.welcome = json.loads(await self.ws.recv())
        assert self.welcome["type"] == "welcome"
        self.task = asyncio.create_task(self._serve())
        return self

    async def _serve(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "act":
                    self.other.append(msg)
                    continue
                self.acts.append(msg)
                await self.ws.send(json.dumps({"type": "result", "id": msg["id"], "ok": True, "content": "done"}))
        except websockets.ConnectionClosed:
            pass

    async def send(self, msg: dict):
        await self.ws.send(json.dumps(msg))

    async def ask(self, qid="q_0123456789abcdef", kind="app", title="Let Scout use Mail?", **more):
        answers = [{"id": i, "title": t} for i, t in mac_away.ANSWERS.get(kind, ())]
        await self.send({"type": "ask", "id": qid, "agent": "scout", "kind": kind, "title": title,
                         "detail": "It could read what is in Mail's windows.", "keep": 600, "answers": answers, **more})

    def answers(self) -> list[dict]:
        return [m for m in self.other if m.get("type") == "answer"]

    def not_out(self) -> list[tuple[str, str]]:
        return [(m.get("id"), m.get("why")) for m in self.other if m.get("type") == "ask_closed"]

    async def pinged(self) -> None:
        """Everything sent before this was read by the deck."""
        n = sum(1 for m in self.other if m.get("type") == "pong")
        await self.send({"type": "ping"})
        await _until(lambda: sum(1 for m in self.other if m.get("type") == "pong") > n)

    async def __aexit__(self, *exc):
        await self.ws.close()
        if self.task:
            await asyncio.wait([self.task], timeout=2)
        await asyncio.sleep(0.05)


async def _act(c, origin="", *, owner="alice", slug="scout"):
    r = await c.post("/fd/mac-hands/agent/act", headers={"X-Agent-Auth": f"{owner}:{slug}"},
                     json={"action": "look", "args": {"app": "Notes"}, "wait": 5, "origin": origin})
    assert r.status_code == 200, r.text
    return r.json()


async def _until(what, tries=150):
    for _ in range(tries):
        got = what()
        if asyncio.iscoroutine(got):
            got = await got
        if got:
            return got
        await asyncio.sleep(0.02)
    raise AssertionError("it never happened")


async def _asks(c, headers) -> list[dict]:
    r = await c.get("/fd/asks", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["asks"]


async def _open(deck, mac, **kw) -> dict:
    await mac.ask(**kw)
    return (await _until(lambda: _asks(deck["client"], deck["jwt"])))[-1]


def _press(n: int, ask_id: str, tg_user: str, *, message_id: int | None = None, chat_type="private",
           which: int | None = None) -> dict:
    return {"update_id": 900 + n, "callback_query": {
        "id": f"cb{n}", "from": {"id": int(tg_user), "is_bot": False}, "data": f"mh:{ask_id}:{n % 2 if which is None else which}",
        "message": {"message_id": message_id, "chat": {"id": int(tg_user), "type": chat_type}}}}


# ── where a turn came from ────────────────────────────────────────────


def test_which_turns_are_not_at_a_computer():
    for origin in ("", "web", "line", "browser", "browser:mac", "Web"):
        assert mac_away.remote_word(origin) == "", origin
    assert mac_away.remote_word("telegram") == "Telegram"
    assert mac_away.remote_word("whatsapp") == "WhatsApp"
    assert mac_away.remote_word("app:android") == "the Captain app"
    assert mac_away.remote_word("scheduled") == "a scheduled task"
    assert mac_away.remote_word("agent") == "another agent"
    # A source nobody listed is not the person at their Mac.
    assert mac_away.remote_word("carrier-pigeon") == "somewhere else"


async def test_a_turn_from_the_phone_needs_away_mode_on_the_mac(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), away=False) as mac:
        for origin in ("telegram", "scheduled", "app:android", "whatsapp", "carrier-pigeon"):
            out = await _act(c, origin)
            assert out["ok"] is False and out["code"] == "away_off" and out["refused"] is True, out
            assert "away mode is off" in out["error"] and "Only the person turns it on" in out["error"]
        assert "Telegram" in (await _act(c, "telegram"))["error"]
        assert mac.acts == []                      # nothing reached the Mac
        # A turn in Flight Deck or at the Mac itself is as before, with no word about where it came from.
        for origin in ("", "web", "browser:mac"):
            assert (await _act(c, origin))["ok"] is True
        assert len(mac.acts) == 3 and all("from" not in a for a in mac.acts)
        # The Mac says away mode is on now: the phone's turn goes through, and the Mac hears where it is from.
        await mac.send({"type": "state", "working": None, "away": True})
        await _until(lambda: next(iter(mh._CONNS["alice"])).away)
        assert (await _act(c, "telegram"))["ok"] is True
        assert (await _act(c, "scheduled"))["ok"] is True
        assert [a.get("from") for a in mac.acts[3:]] == ["Telegram", "a scheduled task"]
        status = (await c.get("/fd/mac-hands/agent/status", headers={"X-Agent-Auth": "alice:scout"})).json()
        assert status["macs"][0]["away"] is True
        seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
        assert seen["macs"][0]["away"] is True
        await mac.send({"type": "state", "working": None, "away": False})
        await _until(lambda: not next(iter(mh._CONNS["alice"])).away)
        assert (await _act(c, "telegram"))["code"] == "away_off"


# ── the question, in Flight Deck ──────────────────────────────────────


async def test_the_macs_question_is_put_to_its_person_and_their_answer_goes_back(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac)
        assert mac.welcome.get("away") is True          # the deck says it knows away mode
        # The Mac hears that the question is with the person: only then does it tell its agent so.
        await _until(lambda: [m for m in mac.other if m.get("type") == "ask_out"])
        assert [m for m in mac.other if m.get("type") == "ask_out"] == [{"type": "ask_out", "id": "q_0123456789abcdef"}]
        # Shown as the agent's question (the dialog's words for it fit), under the Mac's name.
        assert ask["source"] == "agent" and ask["agent_name"] == "Scout" and ask["title"] == "Your Mac (Studio Mac)"
        assert ask["detail"] == {"kind": "mac_app", "mac": "Studio Mac"}
        q = ask["questions"][0]
        assert q["question"] == "Let Scout use Mail?" and q["choices"] == ["Not now", "Only now"]
        assert "“Always” and “Never” are said at the Mac" in q["help"]
        assert await _asks(c, deck["bob_jwt"]) == []                       # nobody else's
        assert deck["rung"] == [{"user": "alice", "title": "Let Scout use Mail?", "ref": ask["id"], "phones_done": False,
                                 "body": "Your Mac (Studio Mac) asks while you're away. Answer in Flight Deck, or at the Mac."}]
        # Not Bob's to answer; not with an answer it doesn't have.
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["bob_jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 404
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Always"}})
        assert r.status_code == 422 and mac.answers() == []
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 200
        await _until(mac.answers)
        assert mac.answers() == [{"type": "answer", "id": "q_0123456789abcdef", "answer": "once", "via": "Flight Deck"}]
        await _until(lambda: not mac_away._OPEN)
        assert await _asks(c, deck["jwt"]) == []


async def test_a_step_that_cant_be_taken_back_and_dont_answer(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac, qid="q_aaaaaaaaaaaaaaaa", kind="yes", title="Scout wants to press Send in Mail")
        assert ask["questions"][0]["choices"] == ["Don't", "Allow this once"]
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Allow this once"}})
        await _until(mac.answers)
        assert mac.answers()[-1] == {"type": "answer", "id": "q_aaaaaaaaaaaaaaaa", "answer": "yes", "via": "Flight Deck"}
        # "Skip it" in the dialog is a no, for either kind.
        ask = await _open(deck, mac, qid="q_bbbbbbbbbbbbbbbb", kind="yes", title="Scout wants to press Delete in Mail")
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"declined": True})
        await _until(lambda: len(mac.answers()) == 2)
        assert mac.answers()[-1]["answer"] == "no"
        ask = await _open(deck, mac, qid="q_cccccccccccccccc", kind="app")
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"declined": True})
        await _until(lambda: len(mac.answers()) == 3)
        assert mac.answers()[-1] == {"type": "answer", "id": "q_cccccccccccccccc", "answer": "not_now", "via": "Flight Deck"}


LONGER = [{"id": "no", "title": "Don't"}, {"id": "yes", "title": "Allow this once"},
          {"id": "half_hour", "title": "whatever the app calls it"}, {"id": "always", "title": "…"}]
COVERS = "“30 min” and “Always” cover every copy Scout takes of a file in ~, until you take it back in Settings."


async def test_a_yes_can_last_when_the_computer_offers_it_and_says_what_it_covers(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), hello={"os": "windows"}) as pc:
        ask = await _open(deck, pc, qid="q_aaaaaaaaaaaaaaa1", kind="yes", title="Scout wants to take a copy of “a.txt” in ~",
                          answers=LONGER, covers=COVERS)
        q = ask["questions"][0]
        assert q["choices"] == ["Don't", "Allow this once", "Allow for the next 30 min", "Always allow"]     # our words
        assert COVERS in q["help"] and "this one step, once" not in q["help"]
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Allow for the next 30 min"}})
        await _until(pc.answers)
        assert pc.answers()[-1] == {"type": "answer", "id": "q_aaaaaaaaaaaaaaa1", "answer": "half_hour", "via": "Flight Deck"}
        # An app: the same two, and "Never" stays at the computer.
        ask = await _open(deck, pc, qid="q_aaaaaaaaaaaaaaa2", kind="app", covers="“30 min” and “Always” hold in later tasks too.",
                          answers=[{"id": i} for i in ("not_now", "once", "half_hour", "always")])
        q = ask["questions"][0]
        assert q["choices"] == ["Not now", "Only now", "Allow for the next 30 min", "Always allow"]
        assert q["help"].endswith("hold in later tasks too. “Never” is said at the PC.")
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Always allow"}})
        await _until(lambda: len(pc.answers()) == 2)
        assert pc.answers()[-1]["answer"] == "always"
        # Skipped is still a no.
        ask = await _open(deck, pc, qid="q_aaaaaaaaaaaaaaa3", kind="yes", title="Scout wants to press Send", answers=LONGER, covers=COVERS)
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"declined": True})
        await _until(lambda: len(pc.answers()) == 3)
        assert pc.answers()[-1]["answer"] == "no"


async def test_a_longer_yes_is_never_offered_by_the_deck_itself(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        # Not offered by the computer; offered with no word about what it covers; answers that make no sense.
        for n, more in enumerate(({"covers": COVERS}, {"answers": LONGER}, {"answers": LONGER, "covers": " \n "},
                                  {"answers": "always", "covers": COVERS}, {"answers": [1, None, {"id": "forever"}], "covers": COVERS})):
            ask = await _open(deck, mac, qid=f"q_bbbbbbbbbbbbbbb{n}", kind="yes", title=f"Scout wants to press Send {n}", **more)
            q = ask["questions"][0]
            assert q["choices"] == ["Don't", "Allow this once"] and "this one step, once" in q["help"], more
            assert COVERS not in q["help"]
            r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Always allow"}})
            assert r.status_code == 422 and mac.answers() == []
            await mac.send({"type": "ask_over", "id": f"q_bbbbbbbbbbbbbbb{n}", "why": "answered_here"})
            await _until(lambda: _none(c, deck))
        # The longest words the computer may send still fit under the question, what it covers whole.
        long = "covers " + "y" * (mac_away.MAX_COVERS - 7)
        ask = await _open(deck, mac, qid="q_cccccccccccccccc", kind="app", answers=LONGER, covers=long, detail="d" * 400)
        assert long in ask["questions"][0]["help"] and len(ask["questions"][0]["help"]) <= person_asks.MAX_HELP


async def test_a_longer_yes_from_telegram(deck):
    deck["link_telegram"]("alice", TG_ALICE)
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac, kind="yes", title="Scout wants to press Send in Mail", answers=LONGER, covers=COVERS)
        sent = await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        assert COVERS in sent[0]["body"]["text"]
        keys = sent[0]["body"]["reply_markup"]["inline_keyboard"]
        assert [[k["text"] for k in row] for row in keys] == [["Don't", "Allow this once"], ["Allow for the next 30 min", "Always allow"]]
        assert [k["callback_data"] for row in keys for k in row] == [f"mh:{ask['id']}:{i}" for i in range(4)]
        message_id = mac_away._OPEN[ask["id"]].message
        assert await ts.route_update(deck["db"], _press(3, ask["id"], TG_ALICE, message_id=message_id, which=3)) == "mac_away:answered"
        await _until(mac.answers)
        assert mac.answers() == [{"type": "answer", "id": "q_0123456789abcdef", "answer": "always", "via": "Telegram"}]
        edit = await _until(lambda: [x for x in deck["tg"] if x["method"] == "editMessageText"])
        assert edit[0]["body"]["text"].endswith("You answered: Always allow.")
        # A press of a button the question doesn't have changes nothing.
        ask = await _open(deck, mac, qid="q_dddddddddddddddd", kind="yes", title="Scout wants to press Delete in Mail")
        await _until(lambda: mac_away._OPEN[ask["id"]].message)
        message_id = mac_away._OPEN[ask["id"]].message
        assert await ts.route_update(deck["db"], _press(5, ask["id"], TG_ALICE, message_id=message_id, which=3)) == "mac_away:over"
        assert len(mac.answers()) == 1 and len(await _asks(deck["client"], deck["jwt"])) == 1


async def test_what_isnt_a_question_from_away_is_never_put(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), away=False) as mac:
        await mac.ask()                                    # away mode is off on that Mac
        await mac.send({"type": "state", "working": None, "away": True})
        await _until(lambda: next(iter(mh._CONNS["alice"])).away)
        await mac.ask(qid="q_aaaaaaaaaaaaaaa1", kind="always")     # not a kind
        await mac.ask(qid="xa_0123456789abcdef")                   # not a Mac's id
        await mac.ask(qid="q_aaaaaaaaaaaaaaa2", title="  \n ")     # no words
        await mac.pinged()
        assert await _asks(c, deck["jwt"]) == [] and deck["rung"] == []
        # The Mac hears that they aren't out, so it doesn't tell its agent the person was asked.
        assert mac.not_out() == [("q_0123456789abcdef", "away_off"), ("q_aaaaaaaaaaaaaaa1", "bad"), ("q_aaaaaaaaaaaaaaa2", "bad")]
        # The same question twice is one; and a Mac holds a handful open at most.
        for n in range(mac_away.MAX_OPEN_PER_MAC + 2):
            await mac.ask(qid=f"q_{n:016x}", title=f"Let Scout use App {n}?")
            await mac.ask(qid=f"q_{n:016x}", title=f"Let Scout use App {n}?")
        await mac.pinged()
        await _until(lambda: _count(c, deck, mac_away.MAX_OPEN_PER_MAC))
        assert [why for _id, why in mac.not_out()[3:]] == ["too_many"] * 4
        # A number no clock holds doesn't end the Mac's connection.
        await mac.send({"type": "ask_over", "id": f"q_{0:016x}", "why": "answered_here"})
        await _until(lambda: _count(c, deck, mac_away.MAX_OPEN_PER_MAC - 1))
        await mac.ask(qid="q_ffffffffffffffff", title="Let Scout use Preview?", keep=10 ** 400)
        await _until(lambda: _count(c, deck, mac_away.MAX_OPEN_PER_MAC))
        await mac.pinged()
        # A long title or one with line breaks is one clipped line.
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _until(lambda: _none(c, deck))               # the first Mac's questions closed with it
        ask = await _open(deck, mac, title="Let Scout use\nMail?\x07 " + "x" * 400)
        text = ask["questions"][0]["question"]
        assert "\n" not in text and "\x07" not in text and len(text) <= mac_away.MAX_TITLE


async def _none(c, deck) -> bool:
    return await _asks(c, deck["jwt"]) == []


async def _count(c, deck, n: int) -> bool:
    return len(await _asks(c, deck["jwt"])) == n


async def test_a_question_settled_at_the_mac_or_whose_mac_is_gone_is_over(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac)
        await mac.send({"type": "ask_over", "id": "q_0123456789abcdef", "why": "answered_here"})
        await _until(lambda: _none(c, deck))
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 404 and mac.answers() == []
        # Away mode turned off at the Mac: what is open closes.
        await _open(deck, mac, qid="q_1111111111111111")
        await mac.send({"type": "state", "working": None, "away": False})
        await _until(lambda: _none(c, deck))
        await mac.send({"type": "state", "working": None, "away": True})
        await _until(lambda: next(iter(mh._CONNS["alice"])).away)
        ask = await _open(deck, mac, qid="q_2222222222222222")
    # The Mac went away with a question open.
    await _until(lambda: _none(c, deck))
    r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
    assert r.status_code == 404
    await _until(lambda: not mac_away._OPEN)


# ── the question, in Telegram ─────────────────────────────────────────


async def test_the_question_goes_to_the_persons_telegram_with_buttons(deck):
    deck["link_telegram"]("alice", TG_ALICE)
    deck["link_telegram"]("bob", TG_BOB, "ledger")
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac)
        sent = await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        assert len(sent) == 1 and sent[0]["token"] == BOT and sent[0]["body"]["chat_id"] == int(TG_ALICE)
        assert "Let Scout use Mail?" in sent[0]["body"]["text"] and "Studio Mac" in sent[0]["body"]["text"]
        keys = sent[0]["body"]["reply_markup"]["inline_keyboard"]
        assert [[k["text"] for k in row] for row in keys] == [["Not now", "Only now"]]
        assert [k["callback_data"] for k in keys[0]] == [f"mh:{ask['id']}:0", f"mh:{ask['id']}:1"]
        assert all(len(k["callback_data"].encode()) <= 64 for k in keys[0])
        # The buttons are the phone's ring: the Line is told not to send a plain message as well.
        assert deck["rung"][-1]["phones_done"] is True
        message_id = mac_away._OPEN[ask["id"]].message
        # Somebody else's press, a press in a group, a press on another message: nothing.
        assert await ts.route_update(deck["db"], _press(1, ask["id"], TG_BOB, message_id=message_id)) == "mac_away:over"
        assert await ts.route_update(deck["db"], _press(1, ask["id"], TG_ALICE, message_id=message_id, chat_type="group")) == "ignored:group"
        assert await ts.route_update(deck["db"], _press(1, ask["id"], TG_ALICE, message_id=5)) == "mac_away:over"
        assert await ts.route_update(deck["db"], _press(1, "xa_" + "0" * 16, TG_ALICE, message_id=message_id)) == "mac_away:over"
        assert mac.answers() == [] and len(await _asks(deck["client"], deck["jwt"])) == 1
        # The person's own press.
        assert await ts.route_update(deck["db"], _press(1, ask["id"], TG_ALICE, message_id=message_id)) == "mac_away:answered"
        await _until(mac.answers)
        assert mac.answers() == [{"type": "answer", "id": "q_0123456789abcdef", "answer": "once", "via": "Telegram"}]
        edit = await _until(lambda: [x for x in deck["tg"] if x["method"] == "editMessageText"])
        assert edit[0]["body"]["message_id"] == message_id and edit[0]["body"]["reply_markup"] == {"inline_keyboard": []}
        assert edit[0]["body"]["text"].endswith("You answered: Only now.")
        said = [x["body"]["text"] for x in deck["tg"] if x["method"] == "answerCallbackQuery"]
        assert said[-1] == "Only now." and said[:-1] == ["That question is over."] * 3
        # Pressed again: over. And none of it ever reached an agent's chat.
        assert await ts.route_update(deck["db"], _press(0, ask["id"], TG_ALICE, message_id=message_id)) == "mac_away:over"
        assert len(mac.answers()) == 1
        assert all(not box.queue for box in ts._state.boxes.values())


async def test_the_buttons_go_when_the_question_is_answered_elsewhere(deck):
    deck["link_telegram"]("alice", TG_ALICE)
    c = deck["client"]

    def edits():
        return [x["body"]["text"] for x in deck["tg"] if x["method"] == "editMessageText"]

    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac, kind="yes", title="Scout wants to press Send in Mail")
        await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Don't"}})
        await _until(lambda: len(edits()) == 1)
        assert edits()[-1] == "💻 Scout wants to press Send in Mail\nAnswered in Flight Deck: Don't."
        assert mac.answers()[-1]["answer"] == "no" and mac.answers()[-1]["via"] == "Flight Deck"
        await _open(deck, mac, qid="q_3333333333333333")
        await mac.send({"type": "ask_over", "id": "q_3333333333333333", "why": "answered_here"})
        await _until(lambda: len(edits()) == 2)
        assert edits()[-1].endswith("Answered at the Mac.")
        await _open(deck, mac, qid="q_4444444444444444")
        await mac.send({"type": "ask_over", "id": "q_4444444444444444", "why": "expired"})
        await _until(lambda: len(edits()) == 3)
        assert edits()[-1].endswith("Not answered in time.")
        assert len(mac.answers()) == 1


async def test_no_telegram_linked_the_bell_and_the_dialog_carry_it(deck):
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _open(deck, mac)
        assert deck["tg"] == [] and deck["rung"][-1]["phones_done"] is False
        # A button's data with nothing behind it is still Flight Deck's own, never an agent's.
        deck["link_telegram"]("alice", TG_ALICE)
        assert await ts.route_update(deck["db"], _press(1, "nonsense", TG_ALICE)) == "ignored"
        assert all(not box.queue for box in ts._state.boxes.values())


# ── off, from Flight Deck ─────────────────────────────────────────────


async def test_flight_deck_can_turn_away_mode_off_on_the_persons_mac(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _open(deck, mac)
        r = await c.post("/fd/mac-hands/away-off", headers=deck["bob_jwt"], json={})
        assert r.json() == {"ok": True, "macs": 0}                                # not Bob's Mac
        assert not any(m.get("type") == "away_off" for m in mac.other)
        r = await c.post("/fd/mac-hands/away-off", headers=deck["jwt"], json={})
        assert r.json() == {"ok": True, "macs": 1}
        await _until(lambda: any(m.get("type") == "away_off" for m in mac.other))
        await _until(lambda: _none(c, deck))
        assert (await _act(c, "telegram"))["code"] == "away_off"
        assert (await c.post("/fd/mac-hands/away-off", json={})).status_code in (401, 403)
        # What Flight Deck sent the Mac in all this: nothing but "off" (it has no message for "on").
        assert {m.get("type") for m in mac.other} <= {"away_off", "pong", "ask_out"}


# ── who may answer ────────────────────────────────────────────────────


async def test_the_asking_agents_own_browser_step_takes_its_question_back(deck):
    c = deck["client"]
    deck["link_telegram"]("alice", TG_ALICE)
    scout, ledger = {"X-Agent-Auth": "alice:scout"}, {"X-Agent-Auth": "alice:ledger"}

    async def browser(action: str, who: dict) -> None:
        await c.post("/fd/browser-hands/agent/act", headers=who, json={"action": action, "args": {}, "wait": 1})

    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac)
        message_id = (await _until(lambda: mac_away._OPEN.get(ask["id"]) and mac_away._OPEN[ask["id"]].message))
        # Reading a page, and another agent's click, change nothing.
        await browser("read_page", scout)
        await browser("click", ledger)
        moved = lambda: [m for m in mac.other if m.get("type") == "moved_on"]  # noqa: E731
        await mac.pinged()
        assert len(await _asks(c, deck["jwt"])) == 1 and moved() == [{"type": "moved_on", "agent": "ledger"}]
        # Scout goes on to click in the person's browser: its question is over first — here, on the
        # Mac (a yes it already holds for the step sent again included), and under the Telegram
        # message — so a press it makes there is nobody's answer.
        await browser("click", scout)
        assert await _asks(c, deck["jwt"]) == []
        await _until(lambda: moved()[-1] == {"type": "moved_on", "agent": "scout"})
        assert await ts.route_update(deck["db"], _press(1, ask["id"], TG_ALICE, message_id=message_id)) == "mac_away:over"
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 404 and mac.answers() == []
        edit = await _until(lambda: [x for x in deck["tg"] if x["method"] == "editMessageText"])
        assert edit[-1]["body"]["text"].endswith("No longer asked.")
        # While a step of Scout's that changes something is running in the browser, a question of
        # Scout's isn't put to the person at all (the step can't land on it); another agent's is.
        sends = lambda: len([x for x in deck["tg"] if x["method"] == "sendMessage"])  # noqa: E731
        n = sends()
        async with mac_away.acting("alice", "scout"):
            await mac.ask(qid="q_6666666666666666")
            await _until(lambda: ("q_6666666666666666", "moved_on") in mac.not_out())
            await mac.ask(qid="q_7777777777777777", agent="ledger")
            await _until(lambda: sends() == n + 1)
        assert not mac_away._ACTING and len(await _asks(c, deck["jwt"])) == 1
        await mac.ask(qid="q_8888888888888888")            # the step is over: asked as usual
        await _until(lambda: sends() == n + 2)


async def test_without_sign_in_the_pages_cant_answer_and_telegram_carries_it(deck, monkeypatch):
    c = deck["client"]
    monkeypatch.setattr(mac_away, "_pages_can_tell_the_person", lambda: False)
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        # No Telegram: there is nobody Flight Deck can be sure of, so the question stays at the Mac.
        await mac.ask()
        await _until(lambda: mac.not_out() == [("q_0123456789abcdef", "no_channel")])
        assert await _asks(c, deck["jwt"]) == [] and deck["rung"] == [] and not person_asks._ASKS
        # Telegram linked: it goes there, with buttons — and nowhere a page could answer it.
        deck["link_telegram"]("alice", TG_ALICE)
        await mac.ask(qid="q_5555555555555555")
        sent = await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        ask_id = sent[0]["body"]["reply_markup"]["inline_keyboard"][0][1]["callback_data"].split(":")[1]
        away = await _until(lambda: mac_away._OPEN.get(ask_id) if getattr(mac_away._OPEN.get(ask_id), "ask", None) else None)
        assert await _asks(c, deck["jwt"]) == [] and deck["rung"] == []
        r = await c.post(f"/fd/asks/{ask_id}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 404 and mac.answers() == []
        assert await ts.route_update(deck["db"], _press(1, ask_id, TG_ALICE, message_id=away.message)) == "mac_away:answered"
        await _until(mac.answers)
        assert mac.answers() == [{"type": "answer", "id": "q_5555555555555555", "answer": "once", "via": "Telegram"}]


async def test_a_question_kept_out_of_the_pages(deck):
    a = await person_asks.open_ask("alice", title="x", wait_s=60, page=False, quiet=True,
                                   questions=person_asks.check_questions({"id": "answer", "question": "?", "choices": ["A", "B"]}))
    assert person_asks.open_for("alice") == [] and not person_asks.asking("alice")
    with pytest.raises(KeyError):
        person_asks.answer(a.id, "alice", answers={"answer": "A"})
    with pytest.raises(KeyError):
        person_asks.answer(a.id, "bob", answers={"answer": "A"}, page=False)
    person_asks.answer(a.id, "alice", answers={"answer": "A"}, page=False)
    assert (await person_asks.wait_answer(a, 1)) == {"ok": True, "answers": {"answer": "A"}}


# ── Telegram is slow, or says no ──────────────────────────────────────


async def test_a_slow_telegram_doesnt_hold_up_the_macs_connection(deck):
    c = deck["client"]
    deck["link_telegram"]("alice", TG_ALICE)
    deck["tg_is"]["delay"] = 1.0
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await mac.ask()
        await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        t0 = asyncio.get_running_loop().time()
        await mac.pinged()                                   # read and answered while Telegram is still being told
        assert (await _act(c, "telegram"))["ok"] is True     # and its requests go through meanwhile
        assert asyncio.get_running_loop().time() - t0 < 0.8
        # The person clicks at the Mac before the question is even up here: it never comes up.
        await mac.send({"type": "ask_over", "id": "q_0123456789abcdef", "why": "answered_here"})
        edit = await _until(lambda: [x for x in deck["tg"] if x["method"] == "editMessageText"], tries=200)
        assert edit[-1]["body"]["text"].endswith("Answered at the Mac.")
        assert await _asks(c, deck["jwt"]) == [] and deck["rung"] == [] and not mac_away._OPEN


async def test_telegram_refuses_the_message_the_pages_and_the_line_carry_it(deck):
    deck["link_telegram"]("alice", TG_ALICE)
    deck["tg_is"]["fail"] = True
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        ask = await _open(deck, mac)
        # No buttons went out, so the Line isn't told a phone has it: its own messages go as the person set them.
        assert deck["rung"][-1]["phones_done"] is False and mac_away._OPEN[ask["id"]].message == 0
        assert mac.not_out() == []


# ── an app from before away mode ──────────────────────────────────────


async def test_an_older_app_gets_words_that_fit_it(deck):
    async with FakeMac(deck["ws"], await deck["pat"](), away=None) as mac:
        out = await _act(deck["client"], "telegram")
        assert out["code"] == "away_off" and "is older and has none" in out["error"] and "Settings" not in out["error"]
        assert (await _act(deck["client"], "web"))["ok"] is True and len(mac.acts) == 1


async def test_a_pcs_away_mode_speaks_of_the_pc(deck):
    """W5: Captain for Windows has away mode too. What the agent, the dialog, the bell and Telegram say names the
    PC and its app, never a Mac."""
    deck["link_telegram"]("alice", TG_ALICE)
    c = deck["client"]
    raw = await deck["pat"](name="Desktop · Desk PC")
    async with FakeMac(deck["ws"], raw, away=False, hello={"machine": "Desk PC", "os": "windows"}) as pc:
        out = await _act(c, "telegram")
        assert out["code"] == "away_off" and out["error"] == mh.AWAY_OFF_PC.format("Telegram") and out["os"] == "windows"
        assert pc.acts == []
        await pc.send({"type": "state", "working": None, "away": True})
        await _until(lambda: next(iter(mh._CONNS["alice"])).away)
        assert (await _act(c, "telegram"))["ok"] is True and pc.acts[-1].get("from") == "Telegram"
        ask = await _open(deck, pc)
        assert ask["title"] == "Your PC (Desk PC)" and ask["detail"] == {"kind": "mac_app", "mac": "Desk PC"}
        assert "“Always” and “Never” are said at the PC" in ask["questions"][0]["help"]
        assert deck["rung"][-1]["body"] == "Your PC (Desk PC) asks while you're away. Answer in Flight Deck, or at the PC."
        sent = await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        text = sent[0]["body"]["text"]
        assert "Your PC (Desk PC) asks while you're away" in text and "said at the PC" in text and "Mac" not in text
        await pc.send({"type": "ask_over", "id": "q_0123456789abcdef", "why": "answered_here"})
        edit = await _until(lambda: [x for x in deck["tg"] if x["method"] == "editMessageText"])
        assert edit[-1]["body"]["text"].endswith("Answered at the PC.")
    for words in (mh.AWAY_OFF_PC, mh.AWAY_PC):
        assert "Mac" not in words and "Captain for Windows" in words


async def test_a_pc_used_through_a_remote_connection_asks_with_away_mode_off(deck):
    """Windows passes a remote connection's clicks on as a program's, so the person looking at the PC through one
    can't answer its question there: the PC sends it here, away mode or not, saying so. Away mode going off leaves
    such a question; the connection ending closes it."""
    deck["link_telegram"]("alice", TG_ALICE)
    c = deck["client"]
    raw = await deck["pat"](name="Desktop · Desk PC")
    async with FakeMac(deck["ws"], raw, away=False, hello={"machine": "Desk PC", "os": "windows"}) as pc:
        await pc.ask(qid="q_aaaaaaaaaaaaaaa1", remote="yes")          # only a plain true says it
        await pc.pinged()
        assert pc.not_out() == [("q_aaaaaaaaaaaaaaa1", "away_off")] and await _asks(c, deck["jwt"]) == []
        ask = await _open(deck, pc, title="Let Scout use Command Prompt?", remote=True)
        assert ask["title"] == "Your PC (Desk PC)"
        q = ask["questions"][0]
        assert q["question"] == "Let Scout use Command Prompt?" and q["choices"] == ["Not now", "Only now"]
        assert "“Always” and “Never” are said at the PC" in q["help"]
        assert deck["rung"][-1]["body"] == ("Your PC (Desk PC) asks. You're using it through a remote connection, where a click "
                                            "on its question doesn't count. Answer in Flight Deck, or at the PC.")
        sent = await _until(lambda: [x for x in deck["tg"] if x["method"] == "sendMessage"])
        assert "through a remote connection" in sent[-1]["body"]["text"] and "while you're away" not in sent[-1]["body"]["text"]
        await _until(lambda: [m for m in pc.other if m.get("type") == "ask_out"])
        # The PC's state says away mode is off, as it is: the question stays.
        await pc.send({"type": "state", "working": None, "away": False})
        await pc.pinged()
        assert len(await _asks(c, deck["jwt"])) == 1
        # Flight Deck turning away mode off leaves it too.
        r = await c.post("/fd/mac-hands/away-off", headers=deck["jwt"], json={})
        assert r.json() == {"ok": True, "macs": 1}
        await pc.pinged()
        assert len(await _asks(c, deck["jwt"])) == 1
        r = await c.post(f"/fd/asks/{ask['id']}", headers=deck["jwt"], json={"answers": {"answer": "Only now"}})
        assert r.status_code == 200
        await _until(pc.answers)
        assert pc.answers() == [{"type": "answer", "id": "q_0123456789abcdef", "answer": "once", "via": "Flight Deck"}]
        await _until(lambda: not mac_away._OPEN)
        await _open(deck, pc, qid="q_bbbbbbbbbbbbbbbb", remote=True)
    # The PC went away with it open.
    await _until(lambda: _none(c, deck))
    await _until(lambda: not mac_away._OPEN)
