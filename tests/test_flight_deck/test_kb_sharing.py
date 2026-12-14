"""Knowledge bases shared with other people on the deck (flight_deck/
knowledge_bases.py, share_routes.py): the sixth phase.

* the owner shares one to view or to edit (``/fd/shares``, kind ``kb``); the
  colleague sees it in their list, marked whose it is, and attaches it to
  their own agents, which search it from their next call;
* view can't add: no read into it, no stage, and nobody but its owner
  renames, replaces, shares or deletes it; edit adds, and still can't replace;
* nobody reaches another person's agents through it;
* stopping a share, leaving it or deleting the base: the colleague's agents
  stop searching it, and the grant goes.
"""

from __future__ import annotations

import pytest

from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.flight_deck.auth import get_db

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from . import test_knowledge_bases_agents as agent_tests
from .test_agent_preset import BOB, CAROL, _auth, _client, _model, _spawn
from .test_knowledge_bases import _FOUND, _apply, _new, _read_into, _seeded, _synced

deck = preset_tests.deck
_local_embeddings = kb_tests._local_embeddings
agents = agent_tests.agents
_attach, _detach = agent_tests._attach, agent_tests._detach

@pytest.fixture(autouse=True)
def _fresh_store():
    """A store per test: a passing test's tmp folder goes, and the next case of
    a parametrized test is given the same path — not the database cached for it."""
    kb._STORES.clear()
    yield
    kb._STORES.clear()


_PRICES = "# Prices\n\n## Plans\n\nThe Team plan costs 29 euros a month for ten seats.\n"


async def _priced() -> dict:
    base = await _new(BOB, "Pricing")
    _seeded(base["id"], {"prices.md": _PRICES})
    _synced(base["id"])
    return base


async def _share(owner: str, kb_id: str, grantee: str, permission: str = "view"):
    async with _client() as c:
        return await c.post("/fd/shares", headers=_auth(owner), json={
            "resource_type": "kb", "resource_id": kb_id, "grantee_id": grantee, "permission": permission})


async def _get(uid: str, path: str):
    async with _client() as c:
        return await c.get(path, headers=_auth(uid))


async def test_a_colleague_attaches_a_shared_knowledge_base_to_their_own_agent(deck, agents):
    base = await _priced()
    bobs = await _spawn(BOB, "Lead", 24341)
    carols = await _spawn(CAROL, "Helper", 24342)
    agents.add("tok-bob", BOB, bobs)
    agents.add("tok-carol", CAROL, carols)
    assert (await _attach(BOB, base["id"], bobs)).status_code == 200

    # Not shared: Carol doesn't see it, and can't attach it.
    assert (await _get(CAROL, f"/fd/kb/{base['id']}")).status_code == 404
    assert (await _get(CAROL, "/fd/kb")).json()["bases"] == []
    assert (await _attach(CAROL, base["id"], carols)).status_code == 404
    assert (await _share(CAROL, base["id"], BOB)).status_code == 404          # not hers to share

    r = await _share(BOB, base["id"], CAROL)
    assert r.status_code == 200, r.text
    notes = await get_db().list_notifications(CAROL)
    assert any("shared the knowledge base “Pricing” with you" in n["title"] for n in notes)

    listed = (await _get(CAROL, "/fd/kb")).json()["bases"]
    assert [(b["name"], b["access"], b["owner_name"], b["owner_id"]) for b in listed] == [
        ("Pricing", "view", BOB, BOB)]
    page = (await _get(CAROL, f"/fd/kb/{base['id']}")).json()
    assert page["access"] == "view" and page["agents"] == [] and page["others"] == 1    # not Bob's agents' names
    assert [d["title"] for d in page["documents"]] == ["Prices"]
    assert (await _get(CAROL, f"/fd/kb/{base['id']}/browse")).status_code == 200
    found = (await _get(CAROL, f"/fd/kb/{base['id']}/search?q=Team%20plan")).json()["passages"]
    assert found and "29 euros" in found[0]["text"]

    # She attaches it to her own agent, which searches it from its next call.
    r = await _attach(CAROL, base["id"], carols)
    assert r.status_code == 200 and [a["name"] for a in r.json()["kb"]["agents"]] == ["Helper"]
    tool = agents.tool("tok-carol")
    assert [(b["name"]) for b in await tool.bases(fresh=True)] == ["Pricing"]
    got = await tool.execute("search", query="How much is the Team plan?")
    assert got.success and "29 euros" in got.content and "Pricing" in got.content
    assert [b["name"] for b in (await _get(CAROL, f"/fd/kb/for/{carols}")).json()["bases"]] == ["Pricing"]
    owner_page = (await _get(BOB, f"/fd/kb/{base['id']}")).json()
    assert [a["name"] for a in owner_page["agents"]] == ["Lead"] and owner_page["others"] == 1
    assert owner_page["access"] == "owner" and owner_page["users"] == 2

    # Not through it to anyone else's agent.
    assert (await _attach(CAROL, base["id"], bobs)).status_code == 404
    async with _client() as c:
        assert (await c.delete(f"/fd/kb/{base['id']}/agents/{bobs}", headers=_auth(CAROL))).status_code == 404
    assert [b["name"] for b in await agents.tool("tok-bob").bases(fresh=True)] == ["Pricing"]


async def test_view_cant_add_and_only_the_owner_renames_replaces_shares_or_deletes(deck, monkeypatch):
    base = await _priced()
    await _share(BOB, base["id"], CAROL, "view")
    async with _client() as c:
        h = _auth(CAROL)
        assert (await c.patch(f"/fd/kb/{base['id']}", headers=h, json={"name": "Mine now"})).status_code == 403
        assert (await c.delete(f"/fd/kb/{base['id']}", headers=h)).status_code == 403
        r = await c.post(f"/fd/kb/{base['id']}/stage", headers=h, json={"docs": ["prices.md"]})
        assert r.status_code == 403 and "shared with you to view" in r.json()["detail"]
        r = await c.post("/fd/agent-preset/prepare", headers=h, json={"kb": base["id"], "instructions": "x", "docs": []})
        assert r.status_code == 403
        assert (await c.get(f"/fd/agent-preset/reader?kb={base['id']}", headers=h)).status_code == 403
        assert (await c.post("/fd/shares", headers=h, json={
            "resource_type": "kb", "resource_id": base["id"], "grantee_id": BOB, "permission": "edit"})).status_code == 404

    # Edit adds — its own read, on its own model — but can't replace what it holds.
    assert (await _share(BOB, base["id"], CAROL, "edit")).status_code == 200
    _model(monkeypatch, _FOUND)
    job = await _read_into(CAROL, base["id"], [("lease.md", b"# Lease\n\nThe lease runs until 31 March 2031.\n")])
    assert job["state"] == "done", job
    async with _client() as c:
        preset = {**job["result"]["preset"], "id": job["result"]["id"]}
        r = await c.post(f"/fd/kb/{base['id']}/apply", headers=_auth(CAROL), json={"preset": preset, "mode": "replace"})
        assert r.status_code == 403 and "only its owner" in r.json()["detail"]
    done = await _apply(CAROL, base["id"], job)
    assert sorted(d["title"] for d in done["kb"]["documents"]) == ["Head lease", "Prices"]
    async with _client() as c:
        assert (await c.patch(f"/fd/kb/{base['id']}", headers=_auth(CAROL), json={"name": "x"})).status_code == 403
    assert (await _get(BOB, f"/fd/kb/{base['id']}")).json()["docs"] == 2       # Bob sees what she added


@pytest.mark.parametrize("how", ["owner stops", "colleague leaves", "base deleted"])
async def test_when_a_share_ends_the_colleagues_agents_stop_searching_it(deck, agents, how):
    base = await _priced()
    carols = await _spawn(CAROL, "Helper", 24343)
    agents.add("tok-carol", CAROL, carols)
    await _share(BOB, base["id"], CAROL)
    await _attach(CAROL, base["id"], carols)
    tool = agents.tool("tok-carol")
    assert [b["name"] for b in await tool.bases(fresh=True)] == ["Pricing"]

    async with _client() as c:
        if how == "owner stops":
            r = await c.delete(f"/fd/shares?resource_type=kb&resource_id={base['id']}&grantee_id={CAROL}",
                               headers=_auth(BOB))
        elif how == "colleague leaves":
            r = await c.delete(f"/fd/shares/leave?resource_type=kb&resource_id={base['id']}&owner_id={BOB}",
                               headers=_auth(CAROL))
        else:
            r = await c.delete(f"/fd/kb/{base['id']}", headers=_auth(BOB))
    assert r.status_code == 200 and r.json()["ok"] is True

    assert await tool.bases(fresh=True) == []
    got = await tool.execute("search", query="How much is the Team plan?")
    assert "29 euros" not in (got.content or "")
    assert (await _get(CAROL, "/fd/kb")).json()["bases"] == []
    assert (await _get(CAROL, f"/fd/kb/{base['id']}")).status_code == 404
    assert await get_db().list_shares_for_grantee(CAROL, "kb") == []
    assert all(a["owner"] != CAROL for a in kb.store().agents(base["id"]))


async def test_a_grant_gone_by_any_way_stops_the_search_at_once(deck, agents):
    """However a grant goes, an attachment it allowed is never served on its own."""
    base = await _priced()
    carols = await _spawn(CAROL, "Helper", 24344)
    agents.add("tok-carol", CAROL, carols)
    await _share(BOB, base["id"], CAROL)
    await _attach(CAROL, base["id"], carols)
    await get_db().delete_share("kb", base["id"], BOB, CAROL)           # not through the routes
    assert [a["agent"] for a in kb.store().agents(base["id"])] == [carols]
    assert await agents.tool("tok-carol").bases(fresh=True) == []
