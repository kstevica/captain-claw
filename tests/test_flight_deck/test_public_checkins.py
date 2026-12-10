"""Check-ins: a public agent writes to a visitor first, now and then
(public_checkins.py).

* **Rules** (decide): the page's switch, the visitor's own, someone to reach,
  the owner's gap (never under 12 hours), an answer to the last one, news
  since the last check, not mid-conversation nor gone cold, not at night in
  their time zone, their limits.
* **The answer** is kept only as ``QUESTION: …`` or ``FINDING: …``, short,
  no filler, never the last one again.
* **Who** is reached: an open page on this agent, notifications on a device,
  Telegram on the page's bot — only that visitor's.
* **Limits**: a check counts nothing at the door; a check-in that goes out
  counts one message on the visitor and the owner's pot.
* **The visitor** turns them off on the page or with /quiet on Telegram.
* **Through the relay**: the check goes as the visitor's own socket, signed
  as a check-in, never a page's turn, never waiting in the line.
"""

# ruff: noqa: F811 — the fixtures come from test_public_agents
from __future__ import annotations

import asyncio
import json
import time
import types
from datetime import datetime

import pytest

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_activity as activity
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_checkins as pc
from captain_claw.flight_deck import public_line, public_telegram, usage_quota, visitor_push
from test_flight_deck.test_agent_sharing import ADMIN, REF, _client
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _bearer,
    _codes,
    _guest_id,
    _guest_token,
    _open_visitor,
    _publish,
    _set,
    _visitor_token,
    pdeck,
    pws,
)

NOW = 1_780_000_000.0
H = 3600


def facts(**kw) -> pc.Facts:
    """A visitor every rule lets through, but for what *kw* changes."""
    base = dict(now=NOW, page_on=True, every_hours=24, ways=["push"], last_said=NOW - 4 * H,
                local_hour=12)
    base.update(kw)
    return pc.Facts(**base)


# ── Rules ────────────────────────────────────────────────────────────────


class TestRules:
    def test_a_visitor_every_rule_lets_through(self):
        assert pc.decide(facts()) == ""

    @pytest.mark.parametrize("change, why", [
        ({"page_on": False}, "page_off"),
        ({"off": True}, "visitor_off"),
        ({"ways": []}, "unreachable"),
        ({"last_said": 0.0}, "no_conversation"),
        ({"blocked": "pot"}, "limit"),
    ])
    def test_each_switch_holds_it(self, change, why):
        assert pc.decide(facts(**change)) == why

    def test_the_owners_gap(self):
        # Answered the last one (wrote after it), but the gap isn't over.
        sent = NOW - 23 * H
        assert pc.decide(facts(sent_at=sent, last_said=NOW - 4 * H)) == "too_soon"
        assert pc.decide(facts(sent_at=NOW - 25 * H, last_said=NOW - 4 * H)) == ""
        assert pc.decide(facts(every_hours=72, sent_at=NOW - 48 * H, last_said=NOW - 4 * H)) == "too_soon"

    def test_never_more_often_than_the_floor(self):
        # A gap under the floor (a stored value from before, a bug) still waits 12 hours.
        assert pc.decide(facts(every_hours=1, sent_at=NOW - 11 * H, last_said=NOW - 4 * H)) == "too_soon"
        assert pc.decide(facts(every_hours=1, sent_at=NOW - 13 * H, last_said=NOW - 4 * H)) == ""

    def test_never_again_before_they_answer(self):
        assert pc.decide(facts(sent_at=NOW - 30 * H, last_said=NOW - 31 * H)) == "unanswered"
        assert pc.decide(facts(sent_at=NOW - 30 * H, last_said=NOW - 30 * H)) == "unanswered"
        assert pc.decide(facts(sent_at=NOW - 30 * H, last_said=NOW - 29 * H)) == ""

    def test_one_look_per_stretch_of_their_activity(self):
        assert pc.decide(facts(checked_at=NOW - 3.5 * H, last_said=NOW - 4 * H)) == "nothing_new"
        assert pc.decide(facts(checked_at=NOW - 5 * H, last_said=NOW - 4 * H)) == ""

    def test_not_mid_conversation_nor_gone_cold(self):
        assert pc.decide(facts(last_said=NOW - 1 * H)) == "mid_conversation"
        assert pc.decide(facts(last_said=NOW - pc.IDLE_BEFORE_S + 60)) == "mid_conversation"
        assert pc.decide(facts(last_said=NOW - 15 * 86400)) == "cold"
        assert pc.decide(facts(last_said=NOW - 13 * 86400)) == ""

    @pytest.mark.parametrize("hour, quiet", [(20, False), (21, True), (23, True), (0, True),
                                             (8, True), (9, False), (12, False)])
    def test_quiet_hours(self, hour, quiet):
        assert pc.quiet_hour(hour) is quiet
        assert pc.decide(facts(local_hour=hour)) == ("quiet_hours" if quiet else "")

    def test_their_time_zone_else_the_decks(self):
        when = datetime(2026, 6, 1, 12, 0).astimezone()   # noon here
        now = when.timestamp()
        hour, label = pc.local_hour("Asia/Tokyo", now)
        assert hour == datetime.fromtimestamp(now, pc.ZoneInfo("Asia/Tokyo")).hour
        assert "(Asia/Tokyo)" in label
        for tz in ("", "Nowhere/Land"):
            hour, label = pc.local_hour(tz, now)
            assert hour == 12 and "(" not in label


class TestPageSetting:
    def test_off_until_the_owner_turns_it_on(self):
        assert pa.load_checkins({}) == {"on": False, "every_hours": 24}
        assert pa.page_view({"slug": SLUG, "settings": "{}"}, None)["checkins"] is False

    def test_the_owners_gap_is_within_range(self):
        assert pa.clean_checkins({"on": True}) == {"on": True, "every_hours": 24}
        assert pa.clean_checkins({"on": True, "every_hours": 12}) == {"on": True, "every_hours": 12}
        assert pa.clean_checkins({"on": 1, "every_hours": 720})["on"] is False   # only a real true
        for bad in ({"every_hours": 11}, {"every_hours": 721}, {"every_hours": "24"},
                    {"every_hours": True}, "on"):
            with pytest.raises(ValueError):
                pa.clean_checkins(bad)

    def test_a_stored_gap_reads_never_more_often(self):
        assert pa.load_checkins({"checkins": {"on": True, "every_hours": 2}})["every_hours"] == 12
        assert pa.load_checkins({"checkins": {"on": True, "every_hours": 9999}})["every_hours"] == 720
        assert pa.load_checkins({"checkins": {"on": True, "every_hours": "x"}})["every_hours"] == 24

    def test_the_settings_keep_the_rest(self):
        out = pa.clean_settings({"checkins": {"on": True, "every_hours": 48}}, base={"title": "Kelp"})
        assert out == {"title": "Kelp", "checkins": {"on": True, "every_hours": 48}}


# ── The answer ───────────────────────────────────────────────────────────


class TestTheAnswer:
    @pytest.mark.parametrize("text, kept", [
        ("QUESTION: Did the landlord answer about the deposit?", ("question", "Did the landlord answer about the deposit?")),
        ("FINDING: The ferry timetable changed: the 07:30 now leaves at 07:10.",
         ("finding", "The ferry timetable changed: the 07:30 now leaves at 07:10.")),
        ("**Question:**  Is the  dinner still on Friday?", ("question", "Is the dinner still on Friday?")),
        ('FINDING: "The museum is closed on Mondays."', ("finding", "The museum is closed on Mondays.")),
    ])
    def test_kept(self, text, kept):
        assert pc.parse_answer(text) == kept

    @pytest.mark.parametrize("text", [
        "NOTHING", "nothing", "NOTHING.", "", "   ",
        "Did the landlord answer?",                         # no shape: fail closed
        "QUESTION:", "QUESTION: ok?",                        # too short
        "QUESTION: " + "a" * 601,                            # too long
        "QUESTION: NOTHING to add here really",
        "REMINDER: Pay the rent tomorrow, it's due.",        # not one of the two
    ])
    def test_silent(self, text):
        assert pc.parse_answer(text) is None

    @pytest.mark.parametrize("filler", [
        "QUESTION: Just checking in — how are things going?",
        "QUESTION: Checking in to see how you are doing.",
        "QUESTION: Is there anything else I can help you with?",
        "FINDING: Hope you're doing well! Let me know if you need anything.",
        "QUESTION: How can I help you today?",
        "FINDING: Don't hesitate to reach out if you have questions.",
        "QUESTION: Feel free to ask me anything about your trip.",
        "QUESTION: Do you need any more help with the move?",
        "QUESTION: Samo provjeravam kako ste, je li sve u redu?",
        "QUESTION: Mogu li vam još nešto pomoći?",
    ])
    def test_filler_is_never_sent(self, filler):
        assert pc.parse_answer(filler) is None

    def test_never_the_last_one_again(self):
        last = "Did the landlord answer about the deposit?"
        assert pc.parse_answer(f"QUESTION: {last}", last) is None
        assert pc.parse_answer("QUESTION: did the landlord answer about the deposit", last) is None
        assert pc.parse_answer("QUESTION: Did the plumber come on Tuesday?", last) is not None


# ── The relay's side of it ───────────────────────────────────────────────


def test_only_a_visitors_socket_is_signed_as_a_check_in():
    kw = dict(speaker_id="g-1", name="Ana", owner="o-1", owner_name="Olga", ref=REF, lane="A", conn="c1")
    assert sharing.speaker_payload(kind="public", checkin=True, **kw)["checkin"] is True
    assert "checkin" not in sharing.speaker_payload(kind="public", **kw)
    assert "checkin" not in sharing.speaker_payload(checkin=True, **kw)           # a member: never
    assert "checkin" not in sharing.speaker_payload(kind="public", via="agent", via_name="Bot",
                                                    checkin=True, **kw)          # their AI agent: never


def test_a_check_in_socket_never_notifies_on_its_own():
    conn = types.SimpleNamespace(public=True, checkin=True, push_reply="", push_title="")
    visitor_push.note(conn, json.dumps({"type": "chat_message", "role": "assistant", "content": "x"}))
    assert conn.push_reply == ""
    page = types.SimpleNamespace(public=True, checkin=False, push_reply="", push_title="")
    visitor_push.note(page, json.dumps({"type": "chat_message", "role": "assistant", "content": "x",
                                        "checkin": {"kind": "question"}}))
    assert page.push_reply == ""                      # the check-in's own frame: delivered apart


# ── The visitor's state, opt-out, reach and delivery ─────────────────────


def _page(gid: str, ref: str = REF, *, seen: bool = True, lane: str = "A", closed: bool = False):
    return types.SimpleNamespace(ref=ref, lane=lane, seen=seen, closed=closed, checkin=False, sub=gid)


class TestTheVisitor:
    async def test_turning_them_off_is_theirs_and_this_pages_only(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _publish(c)
            a, b = await _codes(c, 2)
        ana, ben = await _guest_id(db, a["id"]), await _guest_id(db, b["id"])
        assert not await pc.is_off(db, ana, REF)
        await pc.set_off(db, ana, REF, True)
        assert await pc.is_off(db, ana, REF)
        assert not await pc.is_off(db, ben, REF)                       # another visitor
        assert not await pc.is_off(db, ana, "process:other:0123456789abcdef")   # another page
        await pc.set_off(db, ana, REF, False)
        assert not await pc.is_off(db, ana, REF)

    async def test_who_can_be_reached(self, pdeck, monkeypatch):
        db = pdeck.db
        row = {"agent_ref": REF, "telegram": ""}
        devices = {"g-push"}
        linked = {"code-tg"}

        async def has_devices(_db, sub, ref):
            return sub in devices and ref == REF

        async def tg_users(ref, code_id):
            return [{"chat_id": "1"}] if ref == REF and code_id in linked else []

        monkeypatch.setattr(visitor_push, "has_devices", has_devices)
        monkeypatch.setattr(db, "public_telegram_users_of_code", tg_users)
        monkeypatch.setattr(public_telegram, "bot_for_page", lambda r: object())
        monkeypatch.setattr(visitor_push, "_PAGES", {
            "g-page": [_page("g-page")],
            "g-elsewhere": [_page("g-elsewhere", ref="process:other:0123456789abcdef")],
            "g-gone": [_page("g-gone", closed=True)],
        })
        assert await pc.reachable(db, row, "g-page", "c1") == ["page"]
        assert await pc.reachable(db, row, "g-push", "c2") == ["push"]
        assert await pc.reachable(db, row, "g-tg", "code-tg") == ["telegram"]
        for gid in ("g-elsewhere", "g-gone", "g-nobody"):
            assert await pc.reachable(db, row, gid, "c3") == []
        # The page's bot not answering: Telegram reaches nobody.
        monkeypatch.setattr(public_telegram, "bot_for_page", lambda r: None)
        assert await pc.reachable(db, row, "g-tg", "code-tg") == []

    async def test_delivery_reaches_only_that_visitor(self, pdeck, monkeypatch):
        db = pdeck.db
        notified, telegrams = [], []

        async def notify(_db, sub, ref, lane, *, body, title=""):
            notified.append((sub, ref, lane, body))
            return 1

        async def deliver(_db, ref, code_id, text, *, title=""):
            telegrams.append((ref, code_id, text))
            return 1

        monkeypatch.setattr(visitor_push, "notify", notify)
        monkeypatch.setattr(public_telegram, "deliver", deliver)
        monkeypatch.setattr(visitor_push, "_PAGES", {"g-ben": [_page("g-ben")]})
        row = {"agent_ref": REF}
        went = await pc.deliver(db, row, "g-ana", "code-ana", "Did the landlord answer?")
        assert went == ["push", "telegram"]
        assert notified == [("g-ana", REF, "A", "Did the landlord answer?")]
        assert telegrams == [(REF, "code-ana", "Did the landlord answer?")]
        # Ben's page is open: it shows there, and nothing else goes.
        notified.clear(), telegrams.clear()
        assert await pc.deliver(db, row, "g-ben", "code-ben", "x" * 20) == ["page"]
        assert notified == [] and telegrams == []

    async def test_their_last_message_is_theirs_alone(self, monkeypatch):
        t = datetime.fromtimestamp

        def sessions(slug, guest_ids):
            assert guest_ids == ["g-ana"]                           # only theirs is asked for
            ana = activity.Digest(id="s1", guest_id="g-ana", lane="A", typed_name="", created_at="",
                                  updated_at="", asks=[(t(NOW - 9 * H).astimezone(), "hi", False),
                                                       (t(NOW - 1 * H).astimezone(), "⏰ Scheduled task: x", True)])
            ben = activity.Digest(id="s2", guest_id="g-ben", lane="A", typed_name="", created_at="",
                                  updated_at="", asks=[(t(NOW).astimezone(), "hey", False)])
            return [ana, ben]

        monkeypatch.setattr(activity, "sessions", sessions)
        # A scheduled task's run isn't them; another visitor's message isn't theirs.
        assert pc.last_said("helper", "g-ana") == pytest.approx(NOW - 9 * H)


# ── Limits ───────────────────────────────────────────────────────────────


class TestLimits:
    async def test_a_check_counts_nothing_a_sent_one_counts_one(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c, messages_per_day=2)
        guest = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, code["id"]))
        day = usage_quota.today()
        for _ in range(3):
            ok, _st = await usage_quota.admit_checkin(guest, agent_owner=ADMIN, agent_ref=REF)
            assert ok
        assert (await pdeck.db.get_daily_usage(guest["id"], day))["messages"] == 0
        pot = (await pdeck.db.get_visitor_usage(ADMIN, day))["messages"]
        await usage_quota.count_checkin(guest, agent_owner=ADMIN)
        assert (await pdeck.db.get_daily_usage(guest["id"], day))["messages"] == 1
        assert (await pdeck.db.get_visitor_usage(ADMIN, day))["messages"] == pot + 1

    async def test_their_spent_allowance_holds_it(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c, messages_per_day=1)
        guest = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, code["id"]))
        await usage_quota.count_checkin(guest, agent_owner=ADMIN)
        ok, st = await usage_quota.admit_checkin(guest, agent_owner=ADMIN, agent_ref=REF)
        assert not ok and st["blocked"] == "messages"

    async def test_the_pages_cap_holds_it(self, pdeck):
        async with _client() as c:
            await _publish(c, daily_message_cap=1)
            a, b = await _codes(c, 2)
        ga = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, a["id"]))
        gb = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, b["id"]))
        assert (await usage_quota.admit_message(ga, "hi", agent_owner=ADMIN, agent_ref=REF))[0]
        ok, st = await usage_quota.admit_checkin(gb, agent_owner=ADMIN, agent_ref=REF)
        assert not ok and st["blocked"] == "agent"

    async def test_only_a_visitor_is_ever_checked(self, pdeck):
        ok, _ = await usage_quota.admit_checkin(ADMIN, agent_owner=ADMIN, agent_ref=REF)
        assert not ok


# ── One visitor, end to end with the agent stood in for ──────────────────


class _Stand:
    """The agent and the visitor's devices, stood in for: what was asked,
    kept and delivered."""

    def __init__(self, monkeypatch, answer: str = "QUESTION: Did the landlord answer about the deposit?"):
        self.answer, self.problem = answer, ""
        self.asked, self.kept, self.delivered = [], [], []

        async def ask_agent(db, guest, row, code, when, **_kw):
            self.asked.append((guest["id"], when))
            page = pc._CheckinPage("{}")
            page.said, page.answer, page.problem = True, self.answer, self.problem
            return page

        async def store(db, guest, rec, kind, text):
            self.kept.append((guest["id"], kind, text))
            return True

        async def deliver(db, row, gid, cid, text):
            self.delivered.append((gid, cid, text))
            return ["push"]

        async def takes(rec):
            return True

        async def reachable(db, row, gid, cid):
            return ["push"]

        monkeypatch.setattr(pc, "ask_agent", ask_agent)
        monkeypatch.setattr(pc, "store", store)
        monkeypatch.setattr(pc, "deliver", deliver)
        monkeypatch.setattr(pc, "agent_takes_checkins", takes)
        monkeypatch.setattr(pc, "reachable", reachable)
        monkeypatch.setattr(pc, "last_said", lambda slug, gid: NOW - 5 * H)
        monkeypatch.setattr(pc, "local_hour", lambda tz, now: (12, "Monday 12:00"))


async def _one(pdeck, *, on: bool = True, **kw) -> tuple[dict, object, dict, dict]:
    async with _client() as c:
        await _publish(c, settings={"checkins": {"on": on, "every_hours": 24}})
        (code,) = await _codes(c, **kw)
    row = await pdeck.db.get_public_agent(REF)
    rec = types.SimpleNamespace(ref=REF, slug="helper", running=True, runtime="process", port=1)
    guest = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, code["id"]))
    return row, rec, code, guest


class TestOneVisitor:
    async def test_a_check_in_goes_out_and_counts_one(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch)
        row, rec, code, guest = await _one(pdeck)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "sent"
        text = "Did the landlord answer about the deposit?"
        assert stand.kept == [(guest["id"], "question", text)]
        assert stand.delivered == [(guest["id"], code["id"], text)]
        assert stand.asked == [(guest["id"], "Monday 12:00")]
        st = await pc.state(pdeck.db, guest["id"], REF)
        assert st == {"checked_at": NOW, "sent_at": NOW, "last": text}
        assert (await pdeck.db.get_daily_usage(guest["id"], usage_quota.today()))["messages"] == 1
        # Unanswered: the next look sends nothing, and asks nothing.
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW + 30 * H) == "unanswered"
        assert len(stand.asked) == 1

    async def test_nothing_worth_saying_leaves_no_trace_but_the_look(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch, answer="NOTHING")
        row, rec, code, guest = await _one(pdeck)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "silent"
        assert stand.kept == [] and stand.delivered == []
        assert await pc.state(pdeck.db, guest["id"], REF) == {"checked_at": NOW}
        assert (await pdeck.db.get_daily_usage(guest["id"], usage_quota.today()))["messages"] == 0
        # Nothing new from them since: no second look.
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW + H) == "nothing_new"
        assert len(stand.asked) == 1

    async def test_filler_is_silent(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch, answer="QUESTION: Just checking in, anything else I can help with?")
        row, rec, code, guest = await _one(pdeck)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "silent"
        assert stand.kept == [] and stand.delivered == []

    async def test_a_busy_chat_is_tried_again_later(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch)
        stand.problem = "busy"
        row, rec, code, guest = await _one(pdeck)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "busy"
        assert await pc.state(pdeck.db, guest["id"], REF) == {}            # not even looked
        stand.problem = public_line.FULL_CODE
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "busy"

    async def test_off_or_spent_asks_nothing(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch)
        row, rec, code, guest = await _one(pdeck, messages_per_day=1)
        await pc.set_off(pdeck.db, guest["id"], REF, True)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "visitor_off"
        await pc.set_off(pdeck.db, guest["id"], REF, False)
        await usage_quota.count_checkin(guest, agent_owner=ADMIN)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "limit"
        assert stand.asked == []

    async def test_a_page_with_them_off_asks_nothing(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch)
        row, rec, code, guest = await _one(pdeck, on=False)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "page_off"
        assert await pc.candidates(pdeck.db, NOW) == []
        assert stand.asked == []

    async def test_an_agent_from_before_is_never_asked(self, pdeck, monkeypatch):
        stand = _Stand(monkeypatch)

        async def old(rec):
            return False

        monkeypatch.setattr(pc, "agent_takes_checkins", old)
        row, rec, code, guest = await _one(pdeck)
        assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "agent_old"
        assert stand.asked == []


# ── The visitor, on the page and on Telegram ─────────────────────────────


class TestTheirSwitch:
    async def test_the_page_offers_it_and_keeps_their_choice(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["checkins"] is False
            assert (await _set(c, settings={"checkins": {"on": True, "every_hours": 48}})).status_code == 200
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["checkins"] is True
            r = await _set(c, settings={"checkins": {"on": True, "every_hours": 6}})
            assert r.status_code in (400, 422)                         # under the floor
            token = await _guest_token(c, code["code"])
            me = (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).json()
            assert me["checkins"] is True
            r = await c.post(f"/fd/public/a/{SLUG}/checkins", json={"on": False}, headers=_bearer(token))
            assert r.status_code == 200 and r.json() == {"on": False}
            me = (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).json()
            assert me["checkins"] is False
            assert (await c.post(f"/fd/public/a/{SLUG}/checkins", json={"on": False})).status_code == 401
        assert await pc.is_off(pdeck.db, await _guest_id(pdeck.db, code["id"]), REF)

    async def test_quiet_and_checkins_on_telegram(self, pdeck):
        async with _client() as c:
            await _publish(c, settings={"title": "Kelp", "checkins": {"on": True, "every_hours": 24}})
            (code,) = await _codes(c)
        row = await pdeck.db.get_public_agent(REF)
        guest = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, code["id"]))
        said = await pc.telegram_command(pdeck.db, row, None, guest, off=True)
        assert said == pc.TURNED_OFF.format(title="Kelp") and "/checkins" in said
        assert await pc.is_off(pdeck.db, guest["id"], REF)
        said = await pc.telegram_command(pdeck.db, row, None, guest, off=False)
        assert said == pc.TURNED_ON.format(title="Kelp") and "/quiet" in said
        assert not await pc.is_off(pdeck.db, guest["id"], REF)
        assert "/quiet" in public_telegram._help(row, None)
        async with _client() as c:
            await _set(c, settings={"checkins": {"on": False, "every_hours": 24}})
        row = await pdeck.db.get_public_agent(REF)
        assert "/quiet" not in public_telegram._help(row, None)
        said = await pc.telegram_command(pdeck.db, row, None, guest, off=True)
        assert said == pc.PAGE_OFF.format(title="Kelp")


# ── Through the relay, as the visitor's own socket ───────────────────────


def _check(pws, guest_id: str, when: str = "Monday 01 June 2026, 12:00"):
    """ask_agent on the deck's loop: a future of its _CheckinPage."""
    code = pws.code
    guest = pws.portal.call(pws.db.get_user_by_id, guest_id)
    row = pws.portal.call(pws.db.get_public_agent, REF)
    return pws.portal.start_task_soon(lambda: pc.ask_agent(pws.db, guest, row, code, when, timeout=20))


class TestThroughTheRelay:
    def test_signed_as_a_check_in_counting_nothing(self, pws):
        _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        done = _check(pws, guest)
        frames = pws.agent.wait_frames(2)
        p = pws.agent.requests[-1]["payload"]
        assert p["kind"] == "public" and p["checkin"] is True and p["sub"] == guest and p["lane"] == "A"
        chat = frames[-1]
        assert chat["type"] == "chat"
        assert json.loads(chat["content"]) == {"checkin": True, "local_time": "Monday 01 June 2026, 12:00"}
        idx = len(pws.agent.conns) - 1
        pws.agent.push(idx, {"type": "chat_message", "role": "assistant", "content": "QUESTION: Any news?"})
        pws.agent.push(idx, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
        page = done.result(timeout=20)
        assert page.answer == "QUESTION: Any news?" and not page.problem
        used = pws.portal.call(pws.db.get_daily_usage, guest, usage_quota.today())
        assert used["messages"] == 0

    def test_a_page_socket_is_never_a_check_in(self, pws):
        token = _visitor_token(pws, name="Ana")
        cm, _s, _w = _open_visitor(pws, token)
        try:
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p["kind"] == "public" and "checkin" not in p
        finally:
            cm.__exit__(None, None, None)

    def test_a_check_in_never_waits_in_the_line(self, pws, monkeypatch):
        _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        line = public_line.LINE
        monkeypatch.setitem(line.agent_limits, REF, 1)
        someone = types.SimpleNamespace(tid="t-other", ref=REF, sub="g-other", lane="A", conn=object(),
                                        state="running", key=(REF, "g-other", "A"))
        monkeypatch.setitem(line.running, "t-other", someone)
        page = _check(pws, guest).result(timeout=20)
        assert page.problem == public_line.FULL_CODE and page.answer == ""
        assert not [e for e in line.waiting.values() if e.sub == guest]
        assert not [f for f in pws.agent.frames if f[1].get("type") == "chat"]
        used = pws.portal.call(pws.db.get_daily_usage, guest, usage_quota.today())
        assert used["messages"] == 0

    def test_a_check_in_never_takes_a_waiting_message_of_theirs(self, pws, monkeypatch):
        # Their page dropped with a message waiting in the line: it keeps its
        # place for the page to come back, never moves onto the check-in.
        import asyncio

        _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        line = public_line.LINE
        monkeypatch.setitem(line.agent_limits, REF, 1)
        someone = types.SimpleNamespace(tid="t-other", ref=REF, sub="g-other", lane="A", conn=object(),
                                        state="running", key=(REF, "g-other", "A"))
        monkeypatch.setitem(line.running, "t-other", someone)

        async def waiting() -> public_line.Entry:
            return public_line.Entry(seq=999, tid="t-theirs", ref=REF, sub=guest, lane="A", conn=None,
                                     text="My waiting question", joined=time.monotonic(),
                                     outcome=asyncio.get_running_loop().create_future(),
                                     away_since=time.monotonic())

        theirs = pws.portal.call(waiting)
        monkeypatch.setitem(line.waiting, "t-theirs", theirs)
        on_check_in: list = []                     # who sat on the check-in's socket, ever
        real_back = line.conn_back

        def conn_back(conn, *, busy):
            moved = real_back(conn, busy=busy)
            if conn.checkin:
                on_check_in.extend(moved)
            return moved

        monkeypatch.setattr(line, "conn_back", conn_back)
        page = _check(pws, guest).result(timeout=20)
        assert page.problem == public_line.FULL_CODE
        assert on_check_in == []
        assert theirs.conn is None and line.waiting.get("t-theirs") is theirs


# ── A look takes a while: what changed meanwhile wins ────────────────────


async def test_turned_off_by_the_visitor_during_the_look_sends_nothing(pdeck, monkeypatch):
    stand = _Stand(monkeypatch)
    row, rec, code, guest = await _one(pdeck)
    asked = pc.ask_agent

    async def ask_then_quiet(db, g, r, c, when, **kw):
        page = await asked(db, g, r, c, when, **kw)
        await pc.set_off(db, g["id"], REF, True)     # /quiet while the agent looked
        return page

    monkeypatch.setattr(pc, "ask_agent", ask_then_quiet)
    assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "visitor_off"
    assert stand.kept == [] and stand.delivered == []
    assert (await pdeck.db.get_daily_usage(guest["id"], usage_quota.today()))["messages"] == 0


async def test_turned_off_by_the_owner_during_the_look_sends_nothing(pdeck, monkeypatch):
    stand = _Stand(monkeypatch)
    row, rec, code, guest = await _one(pdeck)
    asked = pc.ask_agent

    async def ask_then_page_off(db, g, r, c, when, **kw):
        page = await asked(db, g, r, c, when, **kw)
        async with _client() as cl:
            await _set(cl, settings={"checkins": {"on": False, "every_hours": 24}})
        return page

    monkeypatch.setattr(pc, "ask_agent", ask_then_page_off)
    assert await pc.check_visitor(pdeck.db, row, rec, code, guest, now=NOW) == "page_off"
    assert stand.kept == [] and stand.delivered == []


async def test_a_round_reads_each_visitors_facts_again_at_their_turn(pdeck, monkeypatch):
    # Facts read at the round's start go stale while a check waits its turn.
    stand = _Stand(monkeypatch)
    row, rec, code, guest = await _one(pdeck)
    monkeypatch.setattr(pc, "candidates", lambda db, now=None: _as_list([(row, rec, code, guest)]))
    first = pc.facts_for
    reads = []

    async def facts_for(db, r, rc, c, g, now):
        reads.append(g["id"])
        if len(reads) == 2:                            # their turn came: they turned them off
            await pc.set_off(db, g["id"], REF, True)
        return await first(db, r, rc, c, g, now)

    monkeypatch.setattr(pc, "facts_for", facts_for)
    monkeypatch.setattr(pa, "public_active", lambda: True)
    counts = await pc.run_once(pdeck.db, now=NOW)
    assert reads == [guest["id"], guest["id"]]
    assert counts == {"visitor_off": 1} and stand.asked == []


async def _as_list(items):
    return items


async def test_two_pages_keeping_one_visitors_state_at_once_both_keep(monkeypatch):
    class SlowDB:
        def __init__(self):
            self.kept = {}

        async def get_setting(self, gid, key):
            await asyncio.sleep(0.01)                  # the read and the write apart
            return self.kept.get((gid, key))

        async def set_settings(self, gid, values):
            await asyncio.sleep(0.01)
            for k, v in values.items():
                self.kept[(gid, k)] = v

    db = SlowDB()
    await asyncio.gather(pc._keep(db, "g-1", "ref-a", sent_at=1.0), pc._keep(db, "g-1", "ref-b", off=True),
                         pc.set_off(db, "g-1", "ref-c", True))
    assert await pc.state(db, "g-1", "ref-a") == {"sent_at": 1.0}
    assert await pc.is_off(db, "g-1", "ref-b") and await pc.is_off(db, "g-1", "ref-c")
