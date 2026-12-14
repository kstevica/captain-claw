"""Groups of knowledge bases (flight_deck/kb_groups.py, knowledge_bases.py):
the eighth phase of docs/shared-knowledge-plan.md (§11).

* a group is a person's named set of knowledge bases; attached to an agent,
  the agent searches every base in it as it is at the time — a base added
  later reaches it at its next call, one taken out leaves it;
* the turn's note names the group, and the knowledge tool searches only one
  base or one group with ``within``;
* a base shared with the group's owner counts while the share holds, and
  leaves their groups when it ends; nobody puts a base they don't reach in a
  group, a data room's base is never in one, and nobody else reaches a group;
* an agent searches at most 12 bases, attached and through groups together.
"""

from __future__ import annotations

import json

import pytest

from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.tools import knowledge as kn

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from . import test_knowledge_bases_agents as agent_tests
from .test_agent_preset import BOB, CAROL, _auth, _client, _spawn
from .test_kb_sharing import _share
from .test_knowledge_bases import _new, _synced

deck = preset_tests.deck
_local_embeddings = kb_tests._local_embeddings
agents = agent_tests.agents
_attach = agent_tests._attach


@pytest.fixture(autouse=True)
def _fresh_store():
    kb._STORES.clear()
    yield
    kb._STORES.clear()


async def _base(uid: str, name: str, text: str) -> dict:
    """A base of *uid*'s holding one document of *text*, its index synced."""
    base = await _new(uid, name)
    doc = f"{name.lower()}.md"
    body = f"# {name}\n\n## Terms\n\n{text}\n"
    preset_id = ap.save_docs(uid, [{"name": doc, "text": body, "chars": len(body)}], "")
    kb.seed(kb.folder_of(base["id"]), uid, {**ap.normalise({}), "id": preset_id,
                                            "knowledge": [{"doc": doc, "title": name, "summary": ""}]})
    _synced(base["id"])
    return base


async def _call(uid: str, method: str, path: str, body: dict | None = None):
    async with _client() as c:
        return await c.request(method, path, headers=_auth(uid), json=body)


async def _group(uid: str, name: str, bases: list[str]) -> dict:
    r = await _call(uid, "POST", "/fd/kb-groups", {"name": name, "bases": bases})
    assert r.status_code == 200, r.text
    return r.json()


async def test_an_agent_searches_a_group_as_it_is_now(deck, agents):
    contracts = await _base(BOB, "Contracts", "A supplier contract runs for three years.")
    policies = await _base(BOB, "Policies", "Travel is booked through the office manager.")
    caselaw = await _base(BOB, "Caselaw", "The appeal was decided in favour of the tenant.")
    handbook = await _base(BOB, "Handbook", "Lunch is at noon in the kitchen.")
    lead = await _spawn(BOB, "Lead", 24381)
    agents.add("tok-lead", BOB, lead)
    legal = await _group(BOB, "Legal", [contracts["id"], policies["id"]])
    assert [b["name"] for b in legal["bases"]] == ["Contracts", "Policies"]

    r = await _call(BOB, "POST", f"/fd/kb-groups/{legal['id']}/agents", {"agent": lead})
    assert r.status_code == 200 and r.json()["attached"] is True
    assert (await _attach(BOB, handbook["id"], lead)).status_code == 200
    tool = agents.tool("tok-lead")
    bases = await tool.bases(fresh=True)
    assert {b["name"]: (b["direct"], b["groups"]) for b in bases} == {
        "Handbook": (True, []), "Contracts": (False, ["Legal"]), "Policies": (False, ["Legal"])}
    note = kn.bases_note(bases)
    assert "the group “Legal”: “Contracts” (1 document), “Policies” (1 document)" in note
    assert "within='<its name>'" in note
    got = await tool.execute("search", query="supplier contract years")
    assert got.success and "three years" in got.content

    # A base added to the group reaches the agent at its next call, with no new attach; one taken out leaves it.
    r = await _call(BOB, "POST", f"/fd/kb-groups/{legal['id']}/bases", {"kb": caselaw["id"]})
    assert r.status_code == 200 and r.json()["added"] is True
    await _call(BOB, "DELETE", f"/fd/kb-groups/{legal['id']}/bases/{policies['id']}")
    names = {b["name"] for b in await tool.bases(fresh=True)}
    assert names == {"Handbook", "Contracts", "Caselaw"}
    got = await tool.execute("search", query="appeal tenant")
    assert got.success and "favour of the tenant" in got.content

    # Within: one group, one base, or a name it doesn't have.
    got = await tool.execute("search", query="lunch kitchen noon", within="legal")
    assert got.success and "Lunch is at noon" not in got.content
    got = await tool.execute("search", query="lunch kitchen noon", within="Handbook")
    assert got.success and "Lunch is at noon" in got.content
    got = await tool.execute("search", query="lunch", within="Finance")
    assert "No knowledge base or group of yours is called 'Finance'" in got.content and "“Legal”" in got.content

    # Its owner's views: the agent's list, the base's page, the group's page.
    mine = (await _call(BOB, "GET", f"/fd/kb/for/{lead}")).json()
    assert [b["name"] for b in mine["bases"]] == ["Handbook"] and mine["searched"] == 3 and mine["max_bases"] == 12
    assert [g["name"] for g in mine["groups"]] == ["Legal"]
    page = (await _call(BOB, "GET", f"/fd/kb/{contracts['id']}")).json()
    assert page["groups"] == [{"id": legal["id"], "name": "Legal"}] and page["users"] == 1
    assert page["agents"] == [] and [a["slug"] for a in page["through_groups"]] == [lead]
    group = (await _call(BOB, "GET", f"/fd/kb-groups/{legal['id']}")).json()
    assert [a["slug"] for a in group["agents"]] == [lead] and group["users"] == 1

    # Detached, or deleted: none of its bases through it; the bases and the agent's own attachment stay.
    await _call(BOB, "DELETE", f"/fd/kb-groups/{legal['id']}/agents/{lead}")
    assert {b["name"] for b in await tool.bases(fresh=True)} == {"Handbook"}
    await _call(BOB, "POST", f"/fd/kb-groups/{legal['id']}/agents", {"agent": lead})
    assert (await _call(BOB, "DELETE", f"/fd/kb-groups/{legal['id']}")).status_code == 200
    assert {b["name"] for b in await tool.bases(fresh=True)} == {"Handbook"}
    assert (await _call(BOB, "GET", f"/fd/kb/{contracts['id']}")).status_code == 200


async def test_a_group_holds_only_what_its_owner_reaches(deck, agents):
    carols = await _base(CAROL, "Rates", "The hourly rate is 90 euros.")
    private = await _base(CAROL, "Private", "Nothing here is shared.")
    lead = await _spawn(BOB, "Lead", 24382)
    agents.add("tok-lead", BOB, lead)
    group = await _group(BOB, "Pricing", [])

    # Not shared with Bob: not his to put in a group.
    r = await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/bases", {"kb": private["id"]})
    assert r.status_code == 404
    assert (await _share(CAROL, carols["id"], BOB)).status_code == 200
    r = await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/bases", {"kb": carols["id"]})
    assert r.status_code == 200
    assert r.json()["group"]["bases"][0]["owner_name"]                       # marked whose it is
    await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": lead})
    tool = agents.tool("tok-lead")
    got = await tool.execute("search", query="hourly rate euros")
    assert got.success and "90 euros" in got.content

    # The share ends: the base leaves Bob's group, and his agent stops searching it.
    r = await _call(CAROL, "DELETE", f"/fd/shares?resource_type=kb&resource_id={carols['id']}&grantee_id={BOB}")
    assert r.status_code == 200, r.text
    assert (await _call(BOB, "GET", f"/fd/kb-groups/{group['id']}")).json()["bases"] == []
    assert await tool.bases(fresh=True) == []

    # Nobody else reaches Bob's group.
    carol_agent = await _spawn(CAROL, "Helper", 24383)
    assert (await _call(CAROL, "GET", f"/fd/kb-groups/{group['id']}")).status_code == 404
    assert (await _call(CAROL, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": carol_agent})).status_code == 404
    assert (await _call(CAROL, "GET", "/fd/kb-groups")).json()["groups"] == []
    # Nor does Bob attach his group to Carol's agent.
    assert (await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": carol_agent})).status_code == 404


async def test_a_data_rooms_base_is_never_in_a_group(deck):
    base = await _new(BOB, "Project Falcon")
    kb.store().update(base["id"], source=json.dumps({"room": "r_1", "vault": "v", "codename": "Project Falcon"}))
    r = await _call(BOB, "POST", "/fd/kb-groups", {"name": "Deals", "bases": [base["id"]]})
    assert r.status_code == 409 and "data room" in r.json()["detail"]
    group = await _group(BOB, "Deals", [])
    r = await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/bases", {"kb": base["id"]})
    assert r.status_code == 409


async def test_an_agent_searches_at_most_twelve_bases(deck):
    lead = await _spawn(BOB, "Lead", 24384)
    bases = [await _new(BOB, f"Base {i:02}") for i in range(14)]
    big = await _group(BOB, "Everything", [b["id"] for b in bases[:13]])
    r = await _call(BOB, "POST", f"/fd/kb-groups/{big['id']}/agents", {"agent": lead})
    assert r.status_code == 409 and "13 knowledge bases" in r.json()["detail"] and "at most 12" in r.json()["detail"]

    ten = await _group(BOB, "Ten", [b["id"] for b in bases[:10]])
    assert (await _call(BOB, "POST", f"/fd/kb-groups/{ten['id']}/agents", {"agent": lead})).status_code == 200
    assert (await _attach(BOB, bases[10]["id"], lead)).status_code == 200
    assert (await _attach(BOB, bases[0]["id"], lead)).status_code == 200       # already searched: still 11
    r = await _call(BOB, "POST", f"/fd/kb-groups/{ten['id']}/bases", {"kb": bases[11]["id"]})
    assert r.status_code == 200                                                # 12
    r = await _call(BOB, "POST", f"/fd/kb-groups/{ten['id']}/bases", {"kb": bases[12]["id"]})
    assert r.status_code == 409 and "Lead" in r.json()["detail"]
    assert (await _attach(BOB, bases[13]["id"], lead)).status_code == 409
    assert (await _call(BOB, "GET", f"/fd/kb/for/{lead}")).json()["searched"] == 12


async def test_names_are_the_owners_own_and_removed_agents_let_go(deck):
    lead = await _spawn(BOB, "Lead", 24385)
    base = await _new(BOB, "Contracts")
    group = await _group(BOB, "Legal", [base["id"]])
    r = await _call(BOB, "POST", "/fd/kb-groups", {"name": "legal"})
    assert r.status_code == 409
    assert (await _group(CAROL, "Legal", []))["name"] == "Legal"                 # hers is another
    r = await _call(BOB, "PATCH", f"/fd/kb-groups/{group['id']}", {"name": "Legal team"})
    assert r.status_code == 200 and r.json()["name"] == "Legal team"
    await _call(BOB, "POST", f"/fd/kb-groups/{group['id']}/agents", {"agent": lead})
    assert kb.store().users(base["id"]) == 1
    kb.forget_agent(lead)
    assert kb.store().group_agents(group["id"]) == [] and kb.store().users(base["id"]) == 0
    # A base deleted leaves its groups.
    assert (await _call(BOB, "DELETE", f"/fd/kb/{base['id']}")).status_code == 200
    assert (await _call(BOB, "GET", f"/fd/kb-groups/{group['id']}")).json()["bases"] == []


def test_loaded_indexes_stay_within_the_ram_budget(monkeypatch, tmp_path):
    """Twelve at most, and together no more than the budget: the least used let go first, the one asked for kept."""
    closed: list[str] = []

    class Index:
        _sync_running = False

        def __init__(self, folder):
            self.folder = str(folder)

        def close(self):
            closed.append(self.folder)

    monkeypatch.setattr(kb, "_make_index", Index)
    monkeypatch.setattr(kb, "_held", lambda index: 100)
    indexes = kb._Indexes()
    indexes.budget = 250
    for name in ("a", "b", "c", "d"):
        indexes.get(tmp_path / name)
    assert [p.rsplit("/", 1)[1] for p in indexes.loaded()] == ["c", "d"]
    assert [p.rsplit("/", 1)[1] for p in closed] == ["a", "b"]
    indexes.budget = 1 << 40
    for n in range(14):
        indexes.get(tmp_path / f"base{n}")
    assert len(indexes.loaded()) == kb._OPEN == 12
    monkeypatch.setattr(kb, "_held", lambda index: 1000)
    indexes.budget = 10
    indexes.get(tmp_path / "big")                       # over the budget on its own: still opened, the rest let go
    assert [p.rsplit("/", 1)[1] for p in indexes.loaded()] == ["big"]
