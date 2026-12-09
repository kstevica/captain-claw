"""The Arbiter doesn't say the same thing again in other words.

On a 180s pulse the ranker words one open loop afresh every time ("X is
waiting for a reply: Re: Terms" → "Reply to X before the terms go stale"), and
the exact-title check let each rewording through: one morning's AUTO lane
carried fourteen nudges in an hour, most of them four or five topics again.
Now a title that shares most of its topic words with an action from the last
``repeat_window_hours`` is dropped, and a pulse within
``nudge_min_gap_minutes`` of the loop's last nudge doesn't run (a manual run
still does)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from captain_claw.config import AutonomousWorkConfig
from captain_claw.flight_deck import action_catalog, arbiter, autonomy, events

UID = "user-alice"
_REFLECTION = {"intentions": ["Follow up on the partnership terms"]}
_AUTHOR = {"host": "localhost", "port": 1, "auth": "", "name": "a"}


# ── The topic check on its own ──────────────────────────────────────────

@pytest.mark.parametrize("new, old", [
    ("Reply to Ana Novák before her partnership terms message goes stale",
     "Ana Novak is waiting for a reply: Re: Partnership terms"),
    ("Ana Novák is waiting on your reply: Re: Partnership terms",
     "Ana Novak is waiting for a reply: Re: Partnership terms"),
    ("Prepare the agenda for the Orion screening on 10 Dec",
     "Orion screening on 10 Dec 13:00: prepare the agenda"),
    ("Write the go/no-go verdict section now, merging the three reviews",
     "Close the go/no-go memo by merging the open loops into one verdict section"),
    ("Read the Beacon deck before Friday's call and feed it into the memo",
     "Review the Beacon investor deck before Friday's call and feed it into the memo"),
    ("Đuro's invoice is overdue: chase it", "Chase Djuro about the overdue invoice"),
])
def test_rewordings_are_one_topic(new, old):
    assert arbiter._repeat_of(new, [old]) == old


@pytest.mark.parametrize("new, old", [
    # Different people, one shared word.
    ("Marko Horvat signed the CLA and waits for your countersignature",
     "Ana Novak is waiting for a reply: Re: CLA questions"),
    # The same date is not the same topic.
    ("Prepare for the 10 Dec calls with two founders",
     "Prepare the agenda for the Orion screening on 10 Dec"),
    ("Book the venue for the summer fair", "Prepare the agenda for the board meeting"),
])
def test_different_topics_stay_apart(new, old):
    assert arbiter._repeat_of(new, [old]) == ""


def test_topic_words_drop_filler_numbers_months_and_accents():
    assert arbiter._topic_words("Reply to Ana Novák before 10 Dec: the go/no-go memo") == {
        "ana", "novak", "go", "no", "memo"}


def test_a_title_of_one_topic_word_is_never_a_repeat():
    assert arbiter._repeat_of("Reply to Ana", ["Ana is waiting"]) == ""


# ── In an arbiter pass ──────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path, monkeypatch):
    s = autonomy.AutonomyStore(tmp_path / "autonomy.db")
    monkeypatch.setattr(autonomy, "_STORE", s)
    monkeypatch.setattr(autonomy, "global_defaults", lambda: AutonomousWorkConfig().model_dump())
    s.set_overrides(UID, {"enabled": True, "autonomy_level": "propose",
                          "quiet_hours_start": 0, "quiet_hours_end": 0})
    return s


@pytest.fixture
def ranker(monkeypatch):
    """The ranking LLM proposes ``ranker.title`` (a nudge, score 0.8)."""
    import captain_claw.games.remote_provider as rp

    class _Resp:
        def __init__(self, content):
            self.content = content

    class _Provider:
        calls = 0

        def __init__(self, **kw):
            pass

        async def complete(self, **kw):
            _Provider.calls += 1
            item = {"kind": "nudge", "title": _Provider.title, "rationale": "r",
                    "risk": "low", "domain": "general", "score": 0.8}
            if _Provider.follow_up_id:
                item["follow_up_id"] = _Provider.follow_up_id
            return _Resp(json.dumps([item]))

    _Provider.title = "Reply to Ana Novák before her partnership terms message goes stale"
    _Provider.follow_up_id = ""

    def _no_events():
        raise RuntimeError("no events store in this test")

    async def _no_runs(uid):
        return []

    monkeypatch.setattr(rp, "RemoteLLMProvider", _Provider)
    monkeypatch.setattr(events, "get_store", _no_events)
    monkeypatch.setattr(arbiter, "_gather_active_runs", _no_runs)
    monkeypatch.setattr(action_catalog, "list_catalog", lambda **kw: [])
    return _Provider


def _run(trigger="pulse"):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            arbiter.maybe_run_arbiter(UID, _REFLECTION, _AUTHOR, [], trigger=trigger))
    finally:
        loop.close()


def _done_nudge(store, title, *, minutes_old, source="reflection"):
    """A nudge the loop sent *minutes_old* ago."""
    row = store.add_action(UID, kind="nudge", title=title, status="done", source=source)
    ts = (datetime.now(timezone.utc) - timedelta(minutes=minutes_old)).isoformat()
    with store._lock:
        store._c().execute("UPDATE autonomous_actions SET created_at = ?, dispatched_at = ?"
                           " WHERE id = ?", (ts, ts, row["id"]))
        store._c().commit()
    return row


def test_config_defaults():
    cfg = AutonomousWorkConfig()
    assert cfg.repeat_window_hours == 12
    assert cfg.nudge_min_gap_minutes == 15


def test_a_reworded_repeat_is_dropped(store, ranker):
    _done_nudge(store, "Ana Novak is waiting for a reply: Re: Partnership terms", minutes_old=60)
    res = _run()
    assert res["ran"] is True and res.get("proposed") == 0, res
    assert any(r["event"] == "dropped: same topic as a recent action"
               for r in store.list_log(UID)) is False  # routine: quiet on a pulse
    res = _run(trigger="manual")
    assert res.get("proposed") == 0
    assert any(r["event"] == "dropped: same topic as a recent action" for r in store.list_log(UID))


def test_the_topic_may_come_back_after_the_window(store, ranker):
    _done_nudge(store, "Ana Novak is waiting for a reply: Re: Partnership terms",
                minutes_old=13 * 60)
    res = _run()
    assert res.get("proposed") == 1, res


def test_a_due_follow_up_reminder_is_not_a_repeat(store, ranker):
    _done_nudge(store, "Ana Novak is waiting for a reply: Re: Partnership terms", minutes_old=60)
    ranker.follow_up_id = "fu1"
    res = _run()
    assert res.get("proposed") == 1, res


def test_the_window_can_be_switched_off(store, ranker):
    store.set_overrides(UID, {"enabled": True, "autonomy_level": "propose",
                              "quiet_hours_start": 0, "quiet_hours_end": 0,
                              "repeat_window_hours": 0})
    _done_nudge(store, "Ana Novak is waiting for a reply: Re: Partnership terms", minutes_old=60)
    assert _run().get("proposed") == 1


def test_a_pulse_right_after_a_nudge_waits_without_asking_the_ranker(store, ranker):
    _done_nudge(store, "Book the venue for the summer fair", minutes_old=5)
    res = _run()
    assert res == {"ran": False, "reason": "nudge-gap"}
    assert ranker.calls == 0


def test_a_manual_run_ignores_the_gap(store, ranker):
    _done_nudge(store, "Book the venue for the summer fair", minutes_old=5)
    assert _run(trigger="manual").get("proposed") == 1


def test_after_the_gap_the_pulse_runs(store, ranker):
    _done_nudge(store, "Book the venue for the summer fair", minutes_old=20)
    assert _run().get("proposed") == 1


def test_a_taskboard_step_does_not_start_the_gap(store, ranker):
    _done_nudge(store, "Board step", minutes_old=5, source=autonomy.TASKBOARD_SOURCE)
    assert _run().get("proposed") == 1


def test_a_proposal_waiting_for_approval_does_not_start_the_gap(store, ranker):
    store.add_action(UID, kind="nudge", title="Book the venue for the summer fair",
                     status="awaiting_approval")
    assert _run().get("proposed") == 1
