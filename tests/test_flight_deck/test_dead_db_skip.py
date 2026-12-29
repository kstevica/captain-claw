"""The deck's background scans leave a broken agent db alone until it changes."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def skip(tmp_path):
    mod = importlib.import_module("captain_claw.flight_deck.dead_db_skip")
    mod._state.clear()
    return mod


def _db(tmp_path, name="sessions.db"):
    p = tmp_path / name
    p.write_text("x")
    return p


def test_quarantine_after_threshold(skip, tmp_path):
    db = _db(tmp_path)
    assert skip.should_skip(db) is False
    for _ in range(skip._THRESHOLD - 1):
        skip.record_fail(db)
    assert skip.should_skip(db) is False  # not yet
    skip.record_fail(db)
    assert skip.should_skip(db) is True


def test_success_clears_state(skip, tmp_path):
    db = _db(tmp_path)
    for _ in range(skip._THRESHOLD):
        skip.record_fail(db)
    assert skip.should_skip(db) is True
    skip.record_ok(db)
    assert skip.should_skip(db) is False


def test_rearms_when_file_changes(skip, tmp_path):
    db = _db(tmp_path)
    for _ in range(skip._THRESHOLD):
        skip.record_fail(db)
    assert skip.should_skip(db) is True
    # The agent ran again and wrote to it: a changed mtime re-arms the read.
    import os
    import time

    future = time.time() + 10
    os.utime(db, (future, future))
    assert skip.should_skip(db) is False


def test_missing_file_is_not_skipped_forever(skip, tmp_path):
    # A file that never existed shouldn't wedge (mtime 0.0 both times); it is
    # skipped once quarantined, but a real db reappearing (mtime changes) re-arms.
    db = tmp_path / "gone.db"
    for _ in range(skip._THRESHOLD):
        skip.record_fail(db)
    assert skip.should_skip(db) is True
    db.write_text("back")
    assert skip.should_skip(db) is False
