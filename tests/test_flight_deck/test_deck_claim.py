"""Two decks of one account without FD_DATA_DIR share ~/.captain-claw: the
first claims it, a second refuses to start; and the loops that act for a user
skip users who aren't on this deck."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

from captain_claw.flight_deck import deck_claim


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """No FD_DATA_DIR and a home of our own: the shared folder is tmp_path/.captain-claw."""
    monkeypatch.delenv("FD_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / ".captain-claw" / deck_claim.CLAIM_NAME


def _hold(path, pid, data_dir):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid, "data_dir": str(data_dir), "port": "35080"}))


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_deck_with_its_own_data_dir_claims_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("FD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert deck_claim.claim(tmp_path / "data", 25080) is None
    assert not (tmp_path / ".captain-claw").exists()


def test_the_first_deck_claims_the_shared_folder(shared, tmp_path):
    path = deck_claim.claim(tmp_path / "fd-data", 25080)
    assert path == shared
    held = json.loads(shared.read_text())
    assert held["pid"] == os.getpid()
    assert held["data_dir"] == str((tmp_path / "fd-data").resolve())
    assert held["port"] == "25080"


def test_a_second_deck_refuses_while_the_first_runs(shared, tmp_path):
    _hold(shared, os.getppid(), tmp_path / "other" / "fd-data")  # a live process, not ours
    with pytest.raises(deck_claim.DeckClash) as err:
        deck_claim.claim(tmp_path / "fd-data", 35080)
    text = str(err.value)
    assert f"FD_DATA_DIR={(tmp_path / 'fd-data').resolve()}" in text
    assert "data_key" in text and "35080" in text
    assert json.loads(shared.read_text())["pid"] == os.getppid()  # the first deck keeps it


def test_a_dead_decks_claim_is_taken_over(shared, tmp_path):
    _hold(shared, _dead_pid(), tmp_path / "other" / "fd-data")
    assert deck_claim.claim(tmp_path / "fd-data") == shared
    assert json.loads(shared.read_text())["pid"] == os.getpid()


def test_the_same_deck_restarting_takes_its_claim_back(shared, tmp_path):
    data = (tmp_path / "fd-data").resolve()
    _hold(shared, os.getppid(), data)  # the old process, still shutting down
    assert deck_claim.claim(data) == shared
    _hold(shared, os.getpid(), tmp_path / "elsewhere")  # an update restarted in place
    assert deck_claim.claim(data) == shared


def test_a_broken_claim_file_is_replaced(shared, tmp_path):
    shared.parent.mkdir(parents=True)
    shared.write_text("not json")
    assert deck_claim.claim(tmp_path / "fd-data") == shared


def test_release_drops_only_this_processs_claim(shared, tmp_path):
    path = deck_claim.claim(tmp_path / "fd-data")
    deck_claim.release(path)
    assert not shared.exists()
    _hold(shared, os.getppid(), tmp_path / "other")
    deck_claim.release(shared)
    assert shared.exists()
    deck_claim.release(None)


# ── Behind the claim ───────────────────────────────────────────────────────


class _Users:
    def __init__(self, *ids, broken=False):
        self.ids, self.broken = set(ids), broken

    async def get_user_by_id(self, uid):
        if self.broken:
            raise RuntimeError("db closed")
        return {"id": uid} if uid in self.ids else None

    async def list_admin_ids(self):
        return ["admin1"]


@pytest.mark.asyncio
async def test_user_on_this_deck(monkeypatch):
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    db = _Users("u1")
    assert await deck_claim.user_on_this_deck("u1", db=db)
    assert not await deck_claim.user_on_this_deck("stranger", what="test work", db=db)
    assert await deck_claim.user_on_this_deck("", db=db)  # the deck's own work
    assert await deck_claim.user_on_this_deck("stranger", db=_Users(broken=True))  # unsure: as before
    monkeypatch.setenv("FD_AUTH_ENABLED", "false")
    assert await deck_claim.user_on_this_deck("stranger", db=db)


@pytest.mark.asyncio
async def test_course_asks_nobody_about_another_decks_goal(monkeypatch):
    from captain_claw.flight_deck import course_carrier

    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    db = _Users("u1")
    assert await course_carrier.reviewers(db, {"scope": "user", "owner_id": "u1"}) == ["u1"]
    assert await course_carrier.reviewers(db, {"scope": "user", "owner_id": "stranger"}) == []


@pytest.mark.asyncio
async def test_the_scheduler_leaves_another_decks_jobs_alone(monkeypatch):
    from captain_claw.flight_deck import auth, fd_scheduler

    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setattr(auth, "get_db", lambda: _Users("u1"))
    stop = asyncio.Event()
    jobs = [{"id": "job_ours", "owner_id": "u1", "schedule": "every 1h"},
            {"id": "job_theirs", "owner_id": "stranger", "schedule": "every 1h"},
            {"id": "job_system", "owner_id": "", "schedule": "every 1h"}]

    class _Store:
        def list_due(self, now):
            stop.set()  # one poll
            return jobs

        def mark_run(self, *a, **k):
            raise AssertionError("a skipped job is left as it is")

    ran: list[str] = []

    async def _run(store, job):
        ran.append(job["id"])

    monkeypatch.setattr(fd_scheduler, "get_store", lambda: _Store())
    monkeypatch.setattr(fd_scheduler, "_run_due_job", _run)
    await fd_scheduler.scheduler_loop(stop)
    for _ in range(3):
        await asyncio.sleep(0)
    assert sorted(ran) == ["job_ours", "job_system"]
