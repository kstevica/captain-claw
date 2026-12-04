"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _record_of_written_files_in_tmp(tmp_path, monkeypatch):
    """The write tool remembers the files the agent wrote in a small database
    next to the session DB (written_by_agent): every test gets its own, so no
    test writes into a real ~/.captain-claw."""
    from captain_claw import written_by_agent

    monkeypatch.setattr(written_by_agent, "DB_PATH_OVERRIDE", tmp_path / "written_by_agent.db")
    yield
    with written_by_agent._LOCK:
        for conn in written_by_agent._CONNS.values():
            conn.close()
        written_by_agent._CONNS.clear()


@pytest.fixture(autouse=True)
def _deck_data_key_in_tmp(tmp_path, monkeypatch):
    """Flight Deck seals sign-in tokens with its data key (fd_crypto): every
    test gets a key of its own, so none reads or creates the real one. A test
    that names its own key file sets FD_DATA_KEY_FILE after this."""
    from captain_claw.flight_deck import fd_crypto

    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "data_key"))
    fd_crypto.reset_for_tests()
    yield
    fd_crypto.reset_for_tests()
