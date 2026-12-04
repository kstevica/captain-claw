"""Serving decks, lessons from users' chats (P6 of docs/serving-closed-agents-plan.md, §6.7).

A served user's process may draft a lesson from what its user wrote, only
when the template turns that on, never from an exchange that touched more
than the web, the template's documents or asking the user, and never with
personal details. It goes to the agent's manager, who approves it for every
user (``templates/<agent>/lessons/lessons.json``, read beside the template's
own lessons), dismisses it, takes it back, or exports the approved ones for
the dev deck. A real DB and FD_DATA_DIR per test.
"""

from __future__ import annotations

import json
import os
import time
import types
from pathlib import Path

import httpx
import pytest
import yaml

from captain_claw import lesson_proposals as lp
from captain_claw import lessons as lessons_mod
from captain_claw import serving
from captain_claw.flight_deck import serving_deck
from captain_claw.flight_deck import serving_lessons as sl

APP = "https://fd.test"
LINK_KEY = "cc_link_" + "l" * 40
OTHER_KEY = "cc_link_" + "m" * 40


# ── The agent: which exchanges may teach, and what leaves it ─────────


def _tool_turn(tool: str) -> list[dict]:
    return [
        {"role": "user", "content": "What did the shop write to me?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": tool}}]},
        {"role": "tool", "tool_name": tool, "content": "…"},
        {"role": "assistant", "content": "They wrote about your order."},
        {"role": "user", "content": "Too long — from now on answer in two lines."},
        {"role": "assistant", "content": "Understood."},
    ]


def test_only_an_exchange_that_kept_to_the_web_documents_and_questions_may_teach():
    for safe in ("web_search", "knowledge", "ask_user"):
        assert serving.lesson_turn_clean(lp.exchange_messages(_tool_turn(safe))), safe
    for unsafe in ("google_mail", "imap_mail", "microsoft_mail", "read", "insights", "contacts",
                   "datastore", "typesense", "some_tool_added_later", ""):
        assert not serving.lesson_turn_clean(lp.exchange_messages(_tool_turn(unsafe))), unsafe
    # The tool call alone (its result not stored yet) counts too.
    assert not serving.lesson_turn_clean([{"role": "assistant", "tool_calls": [{"function": {"name": "google_drive"}}]}])
    # Files the user sent.
    for content in ("Here [Attached file: /home/x/workspace/cv.pdf] — too long",
                    "[Attached image: /x.png] stop doing that",
                    [{"type": "image_url", "image_url": {"url": "data:…"}}, {"type": "text", "text": "never"}]):
        assert not serving.lesson_turn_clean([{"role": "user", "content": content}])
    assert serving.lesson_turn_clean([{"role": "user", "content": "Too long."}])


def test_the_exchange_checked_is_the_one_the_lesson_reads():
    earlier_mail = [*_tool_turn("google_mail")[:4],
                    {"role": "user", "content": "What are your opening hours?"},
                    {"role": "assistant", "content": "We're open 9 to 17."},
                    {"role": "user", "content": "Wrong — the shop is open until 18 now."},
                    {"role": "assistant", "content": "Thanks."}]
    window = lp.exchange_messages(earlier_mail)
    assert window[0]["content"] == "What are your opening hours?"
    assert serving.lesson_turn_clean(window)          # the mail turn before is outside what it reads
    # The answer the user wrote after came from a mail turn: inside.
    assert lp.exchange_messages(_tool_turn("google_mail"))[0]["content"] == "What did the shop write to me?"
    # No earlier answer: from their message on; a code-made note doesn't start it.
    lone = [{"role": "user", "content": "Never use emoji."}, {"role": "assistant", "content": "Ok."}]
    assert lp.exchange_messages(lone) == lone
    assert lp.exchange_messages([]) == []


def test_personal_details_are_found_and_masked():
    for text, found in (("Answer in two lines.", []),
                        ("The shop closes on 2026-12-24 and on 31.12.2026.", []),
                        ("Prices are 1.299,00 EUR; refunds take 14 days.", []),
                        ("Call +1 555 010 0199 first.", ["a phone or other long number"]),
                        ("Order 12345678 is late.", ["a phone or other long number"]),
                        ("Write to pat@example.com.", ["an email address"]),
                        ("See https://example.com/a/b.", ["a web address"])):
        assert serving.personal_details(text) == found, text
    assert serving.mask_personal("mail pat@example.com or call +1 555 010 0199 (order 12345678)") == (
        "mail … or call … (order …)")


@pytest.fixture
def serve(tmp_path, monkeypatch):
    template = tmp_path / "templates" / "helper" / "v1"
    (template / ".captain-claw").mkdir(parents=True)
    (template / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(template))
    monkeypatch.setenv(serving.AUTH_TOKEN_ENV, "process-token")
    return template.resolve()


def test_the_template_turns_proposals_on_and_they_reach_the_manager(serve):
    from captain_claw.config import Config

    assert serving.job_allowed("lesson_proposal")
    cfg = Config()
    cfg.lesson_proposals.enabled = True        # a template's own switch counts for nothing
    serving.apply_config(cfg)
    assert cfg.lesson_proposals.enabled is False
    cfg = Config()
    cfg.serving.lesson_proposals = True
    serving.apply_config(cfg)
    assert cfg.lesson_proposals.enabled is True
    assert serving.approved_lessons_file() == serve.parent / "lessons" / "lessons.json"


def test_a_served_users_turns_come_through_the_link(monkeypatch, tmp_path):
    link = types.SimpleNamespace(kind="link")
    cron = types.SimpleNamespace(kind="cron")
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    assert lp.person_turn(None) and not lp.person_turn(link) and not lp.person_turn(cron)
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(tmp_path))
    assert lp.person_turn(None) and lp.person_turn(link) and not lp.person_turn(cron)


class _Agent:
    def __init__(self, messages, reply):
        self.session = types.SimpleNamespace(id="sess-1", messages=messages)
        self.instructions = types.SimpleNamespace(load=lambda name: f"SYSTEM:{name}")
        self.reply = reply
        self.calls: list[dict] = []

    async def _complete_with_guards(self, **kw):
        self.calls.append(kw)
        return types.SimpleNamespace(content=self.reply)


_CORRECTION = [
    {"role": "user", "content": "How long do refunds take?"},
    {"role": "assistant", "content": "Refunds take 14 days."},
    {"role": "user", "content": "Wrong, from now on it's 30 days — call me on +1 555 010 0199 if unsure."},
    {"role": "assistant", "content": "Thanks, noted."},
]
_DRAFT = ('{"kind": "fact", "text": "Refunds take 30 days.", "always": false,'
          ' "quote": "from now on it\'s 30 days — call me on +1 555 010 0199"}')


@pytest.fixture
def proposing(serve, monkeypatch):
    from captain_claw import config as config_mod
    from captain_claw.config import LessonProposalsConfig

    sent: list[tuple[str, dict]] = []

    async def send(proposal, path=lp.PROPOSE_PATH):
        sent.append((path, proposal))
        return True

    cfg = types.SimpleNamespace(lesson_proposals=LessonProposalsConfig(enabled=True))
    monkeypatch.setattr(config_mod, "get_config", lambda: cfg)
    monkeypatch.setattr(lp, "_flight_deck_ready", lambda: True)
    monkeypatch.setattr(lp, "_send", send)
    monkeypatch.setattr(lp, "_near_lessons", lambda said: [])
    return types.SimpleNamespace(sent=sent, cfg=cfg)


async def test_a_users_correction_goes_to_the_manager_without_them(proposing):
    agent = _Agent(list(_CORRECTION), _DRAFT)
    got = await lp.maybe_propose_lesson(agent, channel="app")
    assert proposing.sent == [(lp.SERVING_PROPOSE_PATH, got)]
    # Only the lesson and the words it came from, their number masked: no message, answer or session.
    assert got == {"kind": "fact", "text": "Refunds take 30 days.", "always": False,
                   "quote": "from now on it's 30 days — call me on …"}
    [call] = agent.calls
    system, user = call["messages"]
    assert system.content == "SYSTEM:" + lp.SERVING_PROMPT
    assert "## What the user wrote" in user.content and "owner" not in user.content


async def test_no_draft_from_an_exchange_that_touched_the_users_things(proposing):
    agent = _Agent(_tool_turn("google_mail"), _DRAFT)
    assert await lp.maybe_propose_lesson(agent) is None
    assert agent.calls == [] and proposing.sent == []
    # A mail turn earlier in the chat, outside the exchange the lesson reads, doesn't stop it.
    agent = _Agent([*_tool_turn("google_mail")[:4], *_CORRECTION], _DRAFT)
    assert await lp.maybe_propose_lesson(agent) is not None and len(proposing.sent) == 1


async def test_a_draft_with_personal_details_goes_nowhere(proposing):
    agent = _Agent(list(_CORRECTION), '{"kind": "rule", "text": "Call +1 555 010 0199 before refunds.", '
                                      '"always": false, "quote": "call me"}')
    assert await lp.maybe_propose_lesson(agent) is None and proposing.sent == []
    proposing.cfg.lesson_proposals.enabled = False
    agent = _Agent(list(_CORRECTION), _DRAFT)
    assert await lp.maybe_propose_lesson(agent) is None and agent.calls == []


def _lessons_file(path: Path, *items: tuple[str, str]) -> None:
    from captain_claw.flight_deck import agent_lessons

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "lessons": [
        agent_lessons._lesson(kind, text, taught_by="served") for kind, text in items]}), encoding="utf-8")


def test_the_agent_reads_its_templates_lessons_and_the_approved_ones(serve):
    own = serve / ".captain-claw" / "lessons.json"
    approved = serving.approved_lessons_file()
    _lessons_file(own, ("fact", "Refunds take 14 days to reach the card."))
    book = lessons_mod.LessonBook(paths=[own, approved])
    assert [x["text"] for x in book.relevant("refunds card")] == ["Refunds take 14 days to reach the card."]
    _lessons_file(approved, ("fact", "Refunds take 14 days to reach the card."),
                  ("rule", "Mention the refund form when refunds come up."))
    time.sleep(0.01)
    got = [x["text"] for x in book.relevant("refunds form card")]
    assert sorted(got) == ["Mention the refund form when refunds come up.", "Refunds take 14 days to reach the card."]
    assert len(book.lessons) == 2                                 # the one in both counts once
    # The default book, while serving: both files.
    assert lessons_mod.LessonBook().paths[-1] == approved


# ── The deck: proposals to the manager ───────────────────────────────


async def _add_user(db, uid: str, role: str = "user") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')", (uid, f"{uid}@x.co", uid, role))
    await db._db.commit()


def _template(data: Path, serving_cfg: dict, agent: str = "helper", version: str = "v1") -> Path:
    folder = data / "templates" / agent / version
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.dump({"model": {"provider": "anthropic"}, "serving": serving_cfg}))
    (data / "templates" / agent / "current").write_text(version + "\n")
    return folder


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A serving deck: manager "mgr"'s link to agent "helper", whose template
    takes lesson proposals; users "u1" and "u2" of it; "mgr2" also has a link
    to helper (with users of their own), and "nobody" has none."""
    from captain_claw.flight_deck import agent_link as al
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck import rate_limiter, server, serving_routes
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    for uid in ("mgr", "mgr2", "nobody"):
        await _add_user(db, uid)
    await db.create_agent_link("mgr", name="Shop", agent_slug="helper", instructions="",
                               key_hash=fd_auth.hash_token(LINK_KEY), key_hint="llll")
    await db.create_agent_link("mgr2", name="Desk", agent_slug="helper", instructions="",
                               key_hash=fd_auth.hash_token(OTHER_KEY), key_hint="mmmm")
    data = tmp_path / "fd-data"
    data.mkdir()
    folder = _template(data, {"tools": ["web_search"], "lesson_proposals": True})
    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(serving_routes, "_locks", {})
    for name in ("_turns", "_queues", "_seen", "_workers", "_live", "_headless", "_http_waits", "_systems", "_served"):
        monkeypatch.setattr(al, name, {})
    callers = {"mgr-agent": (True, "mgr", "helper")}
    users = {}
    for manager, external in (("mgr", "u1"), ("mgr", "u2"), ("mgr2", "v1")):
        uid, _ = await serving_routes.ensure(manager, "helper", external, external.upper())
        users[external] = uid
        callers[f"proc-{external}"] = (True, uid, serving_deck.slug_for(serving_deck.user_key(manager, "helper",
                                                                                               external)))
    callers["proc-crossed"] = (True, users["u2"], callers["proc-u1"][2])   # one user's key, another's process
    monkeypatch.setattr(server, "_agent_caller_ok", lambda request: True)
    monkeypatch.setattr(server, "_find_agent_by_auth", lambda token: callers.get(token, (False, "", "")))
    try:
        yield types.SimpleNamespace(db=db, data=data, folder=folder, users=users)
    finally:
        await db.close()
        fd_auth._db = prev


def _client() -> httpx.AsyncClient:
    from captain_claw.flight_deck import server

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)),
                             base_url=APP)


def _as(uid: str) -> dict:
    from captain_claw.flight_deck.auth import create_access_token

    return {"Authorization": f"Bearer {create_access_token(uid)}"}


async def _propose(c, proc: str = "proc-u1", **body) -> httpx.Response:
    payload = {"kind": "fact", "text": "Refunds take 30 days.", "always": False,
               "quote": "it's 30 days, call +1 555 010 0199", **body}
    return await c.post("/fd/serving/lessons/propose", headers={"X-Agent-Auth": proc}, json=payload)


async def test_a_users_process_proposes_to_their_manager(deck):
    async with _client() as c:
        r = await _propose(c)
    assert r.status_code == 200 and r.json()["kept"] is True, r.text
    [item] = sl._load("helper")
    assert item["manager"] == "mgr" and item["state"] == "waiting"
    assert item["quote"] == "it's 30 days, call …"                            # masked on the deck too
    assert item["user"] == serving_deck.user_tag(deck.users["u1"]) and item["users"] == [item["user"]]
    assert deck.users["u1"] not in json.dumps(item) and "U1" not in json.dumps(item) and "u1" not in item["user"]
    # Never where a user's process could read it.
    assert not sl._store("helper").is_relative_to(deck.data / "templates")
    bells = await deck.db.list_notifications_by_ref("mgr", sl.BELL_REF, ["helper"])
    assert len(bells) == 1 and "Refunds take 30 days." in bells[0]["body"]
    assert await deck.db.list_notifications_by_ref(deck.users["u1"], sl.BELL_REF, ["helper"]) == []


async def test_only_a_served_users_own_process_proposes_and_only_when_the_template_says(deck, monkeypatch):
    async with _client() as c:
        assert (await _propose(c, proc="mgr-agent")).status_code == 403   # not a served user's process
        assert (await _propose(c, proc="stranger")).status_code == 403
        assert (await _propose(c, proc="proc-crossed")).status_code == 403
        (deck.folder / "config.yaml").write_text(yaml.dump({"serving": {"tools": ["web_search"]}}))
        assert (await _propose(c)).status_code == 409
        monkeypatch.delenv("FD_SERVING")
        assert (await _propose(c)).status_code == 404
    assert sl._load("helper") == []


_DISTINCT = (
    "Gift wrapping costs extra at the till.",
    "Loyalty points expire after one year.",
    "Store credit never turns back into cash.",
    "Sale items can be swapped but not returned.",
    "Bulk orders need a deposit first.",
)


async def test_what_isnt_kept(deck):
    async with _client() as c:
        personal = await _propose(c, text="Write to pat@example.com about refunds.")
        _lessons_file(deck.folder / ".captain-claw" / "lessons.json", ("fact", "Our shop is closed on Sundays."))
        shipped = await _propose(c, text="Our shop is closed on Sundays.")
        first = await _propose(c, text="Mention the refund form when refunds come up.", kind="rule")
        again = await _propose(c, proc="proc-u2", text="Mention the refund form when refunds come up.", kind="rule")
        theirs = await _propose(c, proc="proc-v1", text="Mention the refund form when refunds come up.", kind="rule")
    assert personal.json() == {"ok": True, "kept": False, "why": "personal"}
    assert shipped.json()["why"] == "known"
    assert first.json()["kept"] and again.json() == {"ok": True, "kept": True, "id": first.json()["id"], "also": True}
    # Another manager's users raise their own; the same user twice counts once.
    assert theirs.json()["id"] != first.json()["id"]
    mine = next(x for x in sl._load("helper") if x["id"] == first.json()["id"])
    assert len(mine["users"]) == 2
    # Too many from one user wait at once.
    async with _client() as c:
        for text in _DISTINCT[:sl.USER_WAITING_MAX]:
            assert (await _propose(c, proc="proc-u2", text=text)).json()["kept"]
        full = await _propose(c, proc="proc-u2", text="Couriers collect parcels twice a week on weekdays.")
    assert full.json()["why"] == "full"


async def test_the_manager_reviews_their_users_proposals(deck):
    async with _client() as c:
        pid = (await _propose(c)).json()["id"]
        theirs = (await _propose(c, proc="proc-v1", text="Mention the refund form.", kind="rule")).json()["id"]
        mine = (await c.get("/fd/serving/lessons", headers=_as("mgr"))).json()
        other = (await c.get("/fd/serving/lessons", headers=_as("mgr2"))).json()
        none = (await c.get("/fd/serving/lessons", headers=_as("nobody"))).json()
        # Another manager's, or someone with no link: nothing to approve.
        assert (await c.post(f"/fd/serving/lessons/helper/{theirs}/approve", headers=_as("mgr"))).status_code == 404
        assert (await c.post(f"/fd/serving/lessons/helper/{pid}/approve", headers=_as("nobody"))).status_code == 404
        r = await c.post(f"/fd/serving/lessons/helper/{pid}/approve", headers=_as("mgr"),
                         json={"text": "Refunds take 30 days from the return."})
        twice = await c.post(f"/fd/serving/lessons/helper/{pid}/approve", headers=_as("mgr"))
        after = (await c.get("/fd/serving/lessons", headers=_as("mgr"))).json()
    [agent] = mine["agents"]
    assert agent["agent"] == "helper" and [x["id"] for x in agent["waiting"]] == [pid] and mine["waiting"] == 1
    assert agent["waiting"][0]["users"] == 1 and "manager" not in agent["waiting"][0]
    assert [x["id"] for x in other["agents"][0]["waiting"]] == [theirs]
    assert none == {"agents": [], "waiting": 0}
    assert r.status_code == 200, r.text
    assert twice.status_code == 404
    lesson = r.json()["lesson"]
    assert lesson["text"] == "Refunds take 30 days from the return." and lesson["taught_by"] == "served"
    on_disk = json.loads(serving_deck.lessons_file(deck.data, "helper").read_text())["lessons"]
    assert [x["text"] for x in on_disk] == ["Refunds take 30 days from the return."]
    assert after["agents"][0]["waiting"] == [] and after["agents"][0]["learned"][0]["lesson"] == lesson["id"]
    assert [x["id"] for x in after["agents"][0]["lessons"]] == [lesson["id"]]
    # The bell is answered: nothing waits.
    bells = await deck.db.list_notifications_by_ref("mgr", sl.BELL_REF, ["helper"])
    assert bells and all(b["resolved"] for b in bells)
    # Every user's process reads it, beside the template's own.
    book = lessons_mod.LessonBook(paths=[deck.folder / ".captain-claw" / "lessons.json",
                                         serving_deck.lessons_file(deck.data, "helper")])
    assert [x["text"] for x in book.relevant("refunds return days")] == ["Refunds take 30 days from the return."]
    # Proposed again later: the agent has it.
    async with _client() as c:
        assert (await _propose(c, proc="proc-u2", text="Refunds take 30 days from the return.")).json()["why"] == "known"


async def test_dismiss_and_undo(deck):
    async with _client() as c:
        a = (await _propose(c, text="Mention the refund form.", kind="rule")).json()["id"]
        b = (await _propose(c, text="Refunds take 30 days.")).json()["id"]
        assert (await c.post(f"/fd/serving/lessons/helper/{a}/dismiss", headers=_as("mgr"))).status_code == 200
        again = await _propose(c, proc="proc-u2", text="Mention the refund form.", kind="rule")
        await c.post(f"/fd/serving/lessons/helper/{b}/approve", headers=_as("mgr"))
        assert (await c.post(f"/fd/serving/lessons/helper/{b}/undo", headers=_as("mgr2"))).status_code == 404
        undone = await c.post(f"/fd/serving/lessons/helper/{b}/undo", headers=_as("mgr"))
        listed = (await c.get("/fd/serving/lessons", headers=_as("mgr"))).json()
    assert again.json()["why"] == "dismissed"
    assert undone.status_code == 200 and undone.json()["proposal"]["state"] == "waiting"
    assert json.loads(serving_deck.lessons_file(deck.data, "helper").read_text())["lessons"] == []
    assert [x["id"] for x in listed["agents"][0]["waiting"]] == [b]


async def test_export_for_the_dev_deck(deck):
    async with _client() as c:
        pid = (await _propose(c, text="Mention the refund form.", kind="rule", always=True)).json()["id"]
        await c.post(f"/fd/serving/lessons/helper/{pid}/approve", headers=_as("mgr"))
        r = await c.get("/fd/serving/lessons/helper/export", headers=_as("mgr"))
        nope = await c.get("/fd/serving/lessons/helper/export", headers=_as("nobody"))
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    data = r.json()
    assert data["format"] == sl.EXPORT_FORMAT and data["agent"] == "helper"
    assert [(x["kind"], x["text"], x["always"]) for x in data["lessons"]] == [("rule", "Mention the refund form.", True)]
    assert nope.status_code == 404
    assert sl.importable(data) == [{"kind": "rule", "text": "Mention the refund form.", "always": True}]
    for bad in ({}, {"format": "other", "lessons": []}, {"format": sl.EXPORT_FORMAT, "lessons": "x"},
                {"format": sl.EXPORT_FORMAT, "lessons": [{}] * (sl.EXPORT_MAX + 1)}):
        with pytest.raises(ValueError):
            sl.importable(bad)
    assert sl.importable({"format": sl.EXPORT_FORMAT, "lessons": [
        {"kind": "whim", "text": "x"}, {"kind": "fact", "text": " ", "always": True},
        {"kind": "fact", "text": "Shop  opens at 9.", "always": True}]}) == [
        {"kind": "fact", "text": "Shop opens at 9.", "always": False}]


def test_the_wall_lets_the_review_through_and_keeps_import_out():
    assert not serving_deck.route_refused("GET", "/fd/serving/lessons")
    assert not serving_deck.route_refused("POST", "/fd/serving/lessons/helper/abc/approve")
    assert serving_deck.route_refused("POST", "/fd/agent-lessons/helper/import")
    assert serving_deck.route_refused("GET", "/fd/lesson-proposals")


def test_the_sandbox_reads_the_approved_lessons(tmp_path):
    lessons = tmp_path / "templates" / "helper" / "lessons"
    lessons.mkdir(parents=True)
    cmd = serving_deck.sandbox_command(["/bin/true"], home=tmp_path / "home", template=tmp_path / "templates" / "helper"
                                       / "v1", web_port=24001, connect=[443], protected=[], read_only=[],
                                       lessons=lessons)
    ro = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--ro"]
    rw = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--rw"]
    assert str(lessons.resolve()) in ro and str(lessons.resolve()) not in rw
    assert os.fspath(serving_deck.lessons_file(tmp_path, "helper")) == os.fspath(lessons / "lessons.json")
