"""Insights by tag: ``list_tagged`` gives the notes that carry one tag, whole.

What an agent works out about an app on the person's Mac is kept as an insight
tagged with the app (tools/mac.py, ``learned``), and read back by that tag. A
tag is matched whole: one app's notes never come back for another whose name
begins the same way, and a ``%`` or ``_`` in a tag is no wildcard.

Every test uses a tmp DB (nothing here may reach ~/.captain-claw).
"""

from __future__ import annotations

import pytest


@pytest.fixture
async def insights(tmp_path):
    from captain_claw.insights import InsightsManager

    mgr = InsightsManager(tmp_path / "insights.db")
    yield mgr
    await mgr.close()


@pytest.mark.asyncio
async def test_a_tag_is_matched_whole(insights):
    a = await insights.add(content="Board: the right-hand button ends the round.", category="workflow", tags="mac-app,mac-app-board")
    b = await insights.add(content="Boards: a card is dragged, never clicked.", category="workflow", tags="mac-app, mac-app-boards")
    await insights.add(content="Invoices go out on the 5th.", category="workflow", tags="billing")
    await insights.add(content="No tags at all here, only a plain fact about lunch.", category="fact")
    assert [r["id"] for r in await insights.list_tagged("mac-app-board")] == [a]
    assert [r["id"] for r in await insights.list_tagged("mac-app-boards")] == [b]
    assert {r["id"] for r in await insights.list_tagged("mac-app")} == {a, b}
    assert await insights.list_tagged("mac") == [] and await insights.list_tagged("") == []
    # No wildcards.
    assert await insights.list_tagged("mac-app-%") == [] and await insights.list_tagged("mac_app") == []


@pytest.mark.asyncio
async def test_the_newest_come_first_up_to_the_limit(insights):
    ids = []
    for n, text in enumerate(("The first key opens the hand.", "A long press splits a pile in two.", "Hints cost a point of the score each.")):
        ids.append(await insights.add(content=text, category="workflow", tags="mac-app-board"))
        await insights._db.execute("UPDATE insights SET created_at = ? WHERE id = ?", (f"2026-01-0{n + 1}T00:00:00+00:00", ids[-1]))
    await insights._db.commit()
    assert [r["id"] for r in await insights.list_tagged("mac-app-board", limit=2)] == [ids[2], ids[1]]
