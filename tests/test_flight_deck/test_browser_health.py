"""Flight Deck's boot check of the host's Chromium (browser_health.py).

A deck whose Playwright was newer than the browsers on disk (another deck's,
on the same host) had no Chromium for its agents: a visitor's chart couldn't
render (Studio, 2026-12-11). The check installs a missing one, once, at boot.
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

pytest.importorskip("playwright")

from captain_claw.flight_deck import browser_health  # noqa: E402


class _FakePlaywright:
    chromium = object()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _patch(monkeypatch, launch):
    import playwright.async_api as pw_api

    monkeypatch.setattr(pw_api, "async_playwright", lambda: _FakePlaywright())
    monkeypatch.setattr("captain_claw.tools.browser_session.launch_chromium", launch)


def test_the_boot_probe_installs_a_missing_chromium(monkeypatch):
    seen = {}

    class _Browser:
        async def close(self):
            seen["closed"] = True

    async def launch(browser_type, **kw):
        seen.update(kw)
        return _Browser()

    _patch(monkeypatch, launch)
    assert asyncio.run(browser_health.probe()) == []
    assert seen["auto_install"] is True and seen["closed"]
    assert seen["install_timeout"] >= 600


def test_missing_libraries_still_reach_the_admins(monkeypatch):
    from captain_claw.tools.browser_session import BrowserUnavailable

    async def launch(browser_type, **kw):
        raise BrowserUnavailable("libs", ["libnss3.so"])

    _patch(monkeypatch, launch)
    assert asyncio.run(browser_health.probe()) == ["libnss3.so"]


def test_a_failed_install_is_nothing_to_tell(monkeypatch):
    async def launch(browser_type, **kw):
        raise RuntimeError("Chromium binary is missing and installing it failed (offline).")

    _patch(monkeypatch, launch)
    assert asyncio.run(browser_health.probe()) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the boot check runs on Linux only")
def test_check_on_boot_is_quiet_when_chromium_starts(monkeypatch, tmp_path):
    async def probe():
        return []

    monkeypatch.setattr(browser_health, "probe", probe)
    db = types.SimpleNamespace(list_admin_ids=None)
    asyncio.run(browser_health.check_on_boot(db, tmp_path, delay=0))
    assert (tmp_path / ".browser-health.json").read_text() == '{"missing": []}'
