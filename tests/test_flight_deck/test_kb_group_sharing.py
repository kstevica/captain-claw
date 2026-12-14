"""Groups of knowledge bases shared with people (flight_deck/kb_groups.py,
knowledge_bases.py, share_routes.py): the ninth phase of
docs/shared-knowledge-plan.md (§11).

* the owner shares a group to view only (``/fd/shares``, kind ``kb_group``);
  the colleague sees it in their list and attaches it to their own agents;
* a group never passes on someone else's base: the colleague reaches the
  group owner's own bases in it, live; one shared with its owner only through
  their own share from that base's owner — named "not shared with you" else;
* only the owner changes, renames, shares or deletes it; a base it passes on
  goes with the group, never attached or grouped on its own;
* when the share ends (stopped, left, the group deleted), the colleague's
  agents lose the group;
* the limit on bases counts the owner's own agents; a colleague's agent past
  it searches the first twelve and is told which it leaves out.
"""

from __future__ import annotations

import pytest

from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.flight_deck.auth import get_db
from captain_claw.tools import knowledge as kn

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from . import test_knowledge_bases_agents as agent_tests
from .test_agent_preset import BOB, CAROL, _spawn
from .test_kb_groups import _base, _call, _group
from .test_kb_sharing import _share
from .test_knowledge_bases import _new

deck = preset_tests.deck
_local_embeddings = kb_tests._local_embeddings
agents = agent_tests.agents
_attach = agent_tests._attach

DAN = "user-dan"


@pytest.fixture(autouse=True)
def _fresh_store():
    kb._STORES.clear()
    yield
    kb._STORES.clear()


@pytest.fixture
async def dan(deck):
    """A third person on the deck: the owner of a base shared with the group's owner."""
    db = get_db()
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (DAN, f"{DAN}@x.co", DAN))
    await db._db.commit()
    return DAN


async def _share_group(owner: str, grp: str, grantee: str, permission: str = "view"):
    return await _call(owner, "POST", "/fd/shares", {
        "resource_type": "kb_group", "resource_id": grp, "grantee_id": grantee, "permission": permission})


async def test_a_colleague_reaches_only_the_group_owners_own_bases(deck, agents, dan):
    contracts = await _base(BOB, "Contracts", "A supplier contract runs for three years.")
    policies = await _base(BOB, "Policies", "Travel is booked through the office manager.")
    rates = await _base(DAN, "Rates", "The hourly rate is 90 euros.")
    assert (await _share(DAN, rates["id"], BOB)).status_code == 200
    legal = await _group(BOB, "Legal", [contracts["id"], rates["id"]])
    lead = await _spawn(BOB, "Lead", 24391)
    helper = await _spawn(CAROL, "Helper", 24392)
    agents.add("tok-carol", CAROL, helper)
    await _call(BOB, "POST", f"/fd/kb-groups/{legal['id']}/agents", {"agent": lead})

    # Not shared: Carol doesn't reach it, and it isn't hers to share.
    assert (await _call(CAROL, "GET", f"/fd/kb-groups/{legal['id']}")).status_code == 404
    assert (await _share_group(CAROL, legal["id"], DAN)).status_code == 404

    # Shared to view, whatever was asked; she is told.
    r = await _share_group(BOB, legal["id"], CAROL, "edit")
    assert r.status_code == 200, r.text
    mine = (await _call(CAROL, "GET", "/fd/shares/mine?resource_type=kb_group")).json()["shares"]
    assert [(s["resource_id"], s["permission"]) for s in mine] == [(legal["id"], "view")]
    notes = await get_db().list_notifications(CAROL)
    assert any("shared the group of knowledge bases “Legal” with you" in n["title"] for n in notes)

    kb.store().update(contracts["id"], docs=1)
    kb.store().update(rates["id"], docs=7)
    listed = (await _call(CAROL, "GET", "/fd/kb-groups")).json()["groups"]
    assert [(g["name"], g["access"], g["owner_name"]) for g in listed] == [("Legal", "view", BOB)]
    page = (await _call(CAROL, "GET", f"/fd/kb-groups/{legal['id']}")).json()
    assert [(b["name"], b.get("shared", True)) for b in page["bases"]] == [("Contracts", True), ("Rates", False)]
    assert page["docs"] == 1 and page["agents"] == [] and page["others"] == 1      # not Bob's agents' names
    # Its own bases are in the group, not in her list; she opens Contracts, not Dan's Rates.
    assert (await _call(CAROL, "GET", "/fd/kb")).json()["bases"] == []
    base_page = (await _call(CAROL, "GET", f"/fd/kb/{contracts['id']}")).json()
    assert base_page["access"] == "view" and base_page["via_group"] == {"id": legal["id"], "name": "Legal"}
    assert (await _call(CAROL, "GET", f"/fd/kb/{rates['id']}")).status_code == 404

    # Attached to her agent: it searches Contracts, never Rates — and Policies once Bob adds it.
    r = await _call(CAROL, "POST", f"/fd/kb-groups/{legal['id']}/agents", {"agent": helper})
    assert r.status_code == 200 and [a["name"] for a in r.json()["group"]["agents"]] == ["Helper"]
    tool = agents.tool("tok-carol")
    assert [(b["name"], b["groups"]) for b in await tool.bases(fresh=True)] == [("Contracts", ["Legal"])]
    got = await tool.execute("search", query="supplier contract years")
    assert got.success and "three years" in got.content
    got = await tool.execute("search", query="hourly rate euros")
    assert "90 euros" not in got.content
    assert (await _call(BOB, "POST", f"/fd/kb-groups/{legal['id']}/bases", {"kb": policies["id"]})).status_code == 200
    assert {b["name"] for b in await tool.bases(fresh=True)} == {"Contracts", "Policies"}
    agent_view = (await _call(CAROL, "GET", f"/fd/kb/for/{helper}")).json()
    assert agent_view["bases"] == [] and agent_view["searched"] == 2
    assert [(g["name"], g["access"]) for g in agent_view["groups"]] == [("Legal", "view")]

    # Only Bob changes it; what it passes on goes with the group.
    for method, path, body in (("PATCH", "", {"name": "Mine"}), ("DELETE", "", None),
                               ("POST", "/bases", {"kb": contracts["id"]}),
                               ("DELETE", f"/bases/{contracts['id']}", None)):
        r = await _call(CAROL, method, f"/fd/kb-groups/{legal['id']}{path}", body)
        assert r.status_code == 403 and "only they change it" in r.json()["detail"], (method, path)
    r = await _attach(CAROL, contracts["id"], helper)
    assert r.status_code == 409 and "through the group “Legal”" in r.json()["detail"]
    r = await _call(CAROL, "POST", "/fd/kb-groups", {"name": "Hers", "bases": [contracts["id"]]})
    assert r.status_code == 409
    # Nor through it to Bob's agent.
    assert (await _call(CAROL, "DELETE", f"/fd/kb-groups/{legal['id']}/agents/{lead}")).json()["detached"] is False

    # Bob's views: what the group doesn't pass on, his agents named, hers counted.
    owners = (await _call(BOB, "GET", f"/fd/kb-groups/{legal['id']}")).json()
    assert {b["name"]: b["passed_on"] for b in owners["bases"]} == {"Contracts": True, "Policies": True, "Rates": False}
    assert [a["slug"] for a in owners["agents"]] == [lead] and owners["others"] == 1 and owners["users"] == 2
    assert (await _call(BOB, "GET", f"/fd/kb/{contracts['id']}")).json()["users"] == 2
    assert (await _call(DAN, "GET", f"/fd/kb/{rates['id']}")).json()["users"] == 1     # Bob's agent only

    # Dan shares Rates with her himself: the group carries it for her too.
    assert (await _share(DAN, rates["id"], CAROL)).status_code == 200
    page = (await _call(CAROL, "GET", f"/fd/kb-groups/{legal['id']}")).json()
    assert all(b.get("shared", True) for b in page["bases"])
    got = await tool.execute("search", query="hourly rate euros")
    assert got.success and "90 euros" in got.content


async def test_when_the_share_ends_her_agents_lose_the_group(deck, agents):
    contracts = await _base(BOB, "Contracts", "A supplier contract runs for three years.")
    legal = await _group(BOB, "Legal", [contracts["id"]])
    helper = await _spawn(CAROL, "Helper", 24393)
    agents.add("tok-carol", CAROL, helper)
    tool = agents.tool("tok-carol")

    async def shared_and_attached() -> None:
        assert (await _share_group(BOB, legal["id"], CAROL)).status_code == 200
        r = await _call(CAROL, "POST", f"/fd/kb-groups/{legal['id']}/agents", {"agent": helper})
        assert r.status_code == 200
        assert [b["name"] for b in await tool.bases(fresh=True)] == ["Contracts"]

    async def gone() -> None:
        assert await tool.bases(fresh=True) == []
        assert kb.store().group_agents(legal["id"]) == []
        assert (await _call(CAROL, "GET", f"/fd/kb-groups/{legal['id']}")).status_code == 404
        assert (await _call(CAROL, "GET", f"/fd/kb/{contracts['id']}")).status_code == 404

    # She leaves it.
    await shared_and_attached()
    r = await _call(CAROL, "DELETE", f"/fd/shares/leave?resource_type=kb_group&resource_id={legal['id']}&owner_id={BOB}")
    assert r.status_code == 200 and r.json()["ok"] is True
    await gone()

    # Bob stops sharing it.
    await shared_and_attached()
    r = await _call(BOB, "DELETE", f"/fd/shares?resource_type=kb_group&resource_id={legal['id']}&grantee_id={CAROL}")
    assert r.json()["ok"] is True
    await gone()

    # A base taken out of it leaves her agent; deleting the group takes the share too.
    await shared_and_attached()
    await _call(BOB, "DELETE", f"/fd/kb-groups/{legal['id']}/bases/{contracts['id']}")
    assert await tool.bases(fresh=True) == []
    assert (await _call(CAROL, "GET", f"/fd/kb/{contracts['id']}")).status_code == 404
    assert (await _call(BOB, "DELETE", f"/fd/kb-groups/{legal['id']}")).status_code == 200
    assert (await _call(CAROL, "GET", "/fd/shares/mine?resource_type=kb_group")).json()["shares"] == []
    assert (await _call(CAROL, "GET", "/fd/kb-groups")).json()["groups"] == []


async def test_a_colleagues_agent_past_twelve_searches_the_first_and_is_told(deck, agents):
    helper = await _spawn(CAROL, "Helper", 24394)
    agents.add("tok-carol", CAROL, helper)
    for i in range(10):
        assert (await _attach(CAROL, (await _new(CAROL, f"Own {i:02}"))["id"], helper)).status_code == 200
    shared = [await _new(BOB, f"Shared {i}") for i in range(1, 4)]
    group = await _group(BOB, "Team", [b["id"] for b in shared])
    await _share_group(BOB, group["id"], CAROL)
    r = await _call(CAROL, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": helper})
    assert r.status_code == 409 and "13 knowledge bases" in r.json()["detail"]      # her own change: refused

    await _call(BOB, "DELETE", f"/fd/kb-groups/{group['id']}/bases/{shared[2]['id']}")
    assert (await _call(CAROL, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": helper})).status_code == 200
    # Bob's change isn't held back by her agent, nor names it to him: her agent searches the first twelve.
    r = await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/bases", {"kb": shared[2]["id"]})
    assert r.status_code == 200
    tool = agents.tool("tok-carol")
    bases = await tool.bases(fresh=True)
    assert len(bases) == 12 and "Shared 3" not in {b["name"] for b in bases}
    assert tool.left_out == ["Shared 3"]
    note = kn.bases_note(bases, tool.left_out)
    assert "Not searched: “Shared 3”" in note and "search at most 12" in note
    view = (await _call(CAROL, "GET", f"/fd/kb/for/{helper}")).json()
    assert view["searched"] == 12 and view["left_out"] == ["Shared 3"]
    assert kn.bases_note(bases) == kn.bases_note(bases, ())
    assert "Not searched" not in kn.bases_note(bases)
