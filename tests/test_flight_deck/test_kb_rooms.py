"""A knowledge base from a data room (flight_deck/kb_from_room.py,
knowledge_bases.py): the seventh phase of docs/shared-knowledge-plan.md.

* the room's owner makes one from its released files: their anonymized text,
  paths and descriptions, a spreadsheet's anonymized copy for tables — no
  real value anywhere in the base's files; nobody else, and never under
  admin act-as;
* the agents it is attached to see tokens, and are told to keep them; an
  agent takes one data room's base;
* a reply is restored with the room's vault in the chat, for the room's owner
  only — not a colleague it is shared with, not under act-as;
* it takes nothing but its own room's text: no other document, no
  instructions; "Copy again" brings in the room as it is now and keeps its
  attachments; a file that still carries a real value is held back.

Made-up names and numbers only.
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from pathlib import Path

import httpx
import pytest

from captain_claw.anonymize import engine
from captain_claw.flight_deck import (
    agent_secret,
    anonymize_vault,
    fd_crypto,
    rooms_describe,
    rooms_job,
    rooms_mcp,
    rooms_store,
)
from captain_claw.flight_deck import kb_from_room as kbr
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.flight_deck.auth import ACT_AS_HEADER
from captain_claw.tools import knowledge as kn

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from . import test_knowledge_bases_agents as agent_tests
from .test_agent_preset import BOB, CAROL, _auth, _client, _spawn
from .test_knowledge_bases import _synced

deck = preset_tests.deck
_local_embeddings = kb_tests._local_embeddings
agents = agent_tests.agents
_attach = agent_tests._attach

EMAIL = "petra.babic@primjer-firma.hr"
REAL = ("Sokol Softver", "Sokol", "Petra Babić", "Babić", "Babic", EMAIL)
FILES = {
    "memo.txt": "Sokol Softver i Petra Babić dogovorili su cijenu od 40.000 EUR. Rok isporuke je 30. lipnja.",
    "kontakt.txt": f"Kontakt: {EMAIL}\nPetra Babić vodi projekt za Sokol Softver.",
    "placanja.csv": "Partner,Iznos\nSokol Softver,40000\nGaleb Tri,1200\n",
}


@pytest.fixture(autouse=True)
def _fresh_store():
    kb._STORES.clear()
    yield
    kb._STORES.clear()


@pytest.fixture
async def rooms(deck, tmp_path, monkeypatch):
    """Data rooms and their vaults on the deck (as test_rooms sets them up)."""
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    agent_secret.reset_cache_for_tests()
    fd_crypto.reset_for_tests()
    vaults = anonymize_vault.VaultStore(tmp_path / "anonymize.db")
    anonymize_vault.set_store(vaults)
    store = rooms_store.RoomStore(tmp_path / "data" / "rooms.db")
    rooms_store.set_store(store)
    monkeypatch.setattr(rooms_job, "_RUN_SLOT", asyncio.Semaphore(1))
    monkeypatch.setattr(rooms_describe, "_TASKS", {})
    try:
        yield store
    finally:
        for task in [*rooms_job._TASKS.values(), *rooms_describe._TASKS.values()]:
            task.cancel()
        for task in list(rooms_describe._TASKS.values()):
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 — winding down
                pass
        rooms_store.set_store(None)
        anonymize_vault.set_store(None)
        await store.close()
        await vaults.close()
        fd_crypto.reset_for_tests()


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data.encode())
    return buf.getvalue()


async def _run(c: httpx.AsyncClient, uid: str, room_id: str) -> None:
    r = await c.post(f"/fd/rooms/{room_id}/run", headers=_auth(uid), json={})
    assert r.status_code == 200, r.text
    for _ in range(400):
        room = (await c.get(f"/fd/rooms/{room_id}", headers=_auth(uid))).json()
        if not room["job"]["running"] and room["state"] != "running":
            break
        await asyncio.sleep(0.05)
    else:
        raise AssertionError("the room never finished")
    r = await c.post(f"/fd/rooms/{room_id}/release", headers=_auth(uid))
    assert r.status_code == 200, r.text


async def _room(uid: str = BOB, codename: str = "Project Falcon", files: dict[str, str] | None = None) -> dict:
    """A data room of *uid*'s, run and released: Sokol Softver and Petra Babić hidden."""
    async with _client() as c:
        r = await c.post("/fd/rooms", headers=_auth(uid), json={"codename": codename, "name": "Sokol prodaja"})
        assert r.status_code == 200, r.text
        room = r.json()
        r = await c.patch(f"/fd/rooms/{room['id']}", headers=_auth(uid),
                          json={"seed": {"orgs": ["Sokol Softver"], "people": ["Petra Babić"]}})
        assert r.status_code == 200, r.text
        r = await c.put(f"/fd/rooms/{room['id']}/zip", headers={**_auth(uid), "Content-Type": "application/zip"},
                        content=_zip(files or FILES))
        assert r.status_code == 200, r.text
        await _run(c, uid, room["id"])
    return room


async def _from_room(uid: str, room_id: str, name: str = "", headers: dict | None = None) -> httpx.Response:
    async with _client() as c:
        return await c.post("/fd/kb/from-room", headers={**_auth(uid), **(headers or {})},
                            json={"room": room_id, "name": name})


async def _reveal(uid: str, content: str, agent: str, headers: dict | None = None) -> httpx.Response:
    async with _client() as c:
        return await c.post("/fd/anonymize/reveal", headers={**_auth(uid), **(headers or {})},
                            json={"content": content, "agent": agent})


def _every_byte(folder: Path) -> bytes:
    return b"\n".join(p.read_bytes() for p in folder.rglob("*") if p.is_file())


async def test_a_room_becomes_a_knowledge_base_of_tokens_its_agents_keep(deck, rooms, agents):
    room = await _room()
    r = await _from_room(BOB, room["id"])
    assert r.status_code == 200, r.text
    made = r.json()
    base = made["kb"]
    assert base["name"] == "Project Falcon"                       # the codename: agents see the name
    assert made["copied"] == 3 and made["held"] == [] and made["tables_made"] == 1
    assert base["room"]["codename"] == "Project Falcon" and base["room"]["files"] == 3
    assert base["room"]["id"] == room["id"] and base["docs"] == 3

    # Nothing real anywhere in what it keeps: documents, tables, its record.
    _synced(base["id"])
    held = _every_byte(kb.folder_of(base["id"]))
    for value in REAL:
        assert value.encode() not in held, value
    assert "⟦ORG_".encode() in held and "⟦PERSON_".encode() in held

    # Its agent sees tokens, and is told to keep them.
    lead = await _spawn(BOB, "Lead", 24371)
    agents.add("tok-bob", BOB, lead)
    assert (await _attach(BOB, base["id"], lead)).status_code == 200
    tool = agents.tool("tok-bob")
    bases = await tool.bases()
    assert [b.get("tokens") for b in bases] == [True]
    note = kn.bases_note(bases)
    assert "“Project Falcon” is a data room anonymized" in note and "never guess who a token is" in note
    got = await tool.execute("search", query="cijena isporuke")
    assert got.success and "⟦ORG_" in got.content
    assert all(v not in got.content for v in REAL)


async def test_answers_get_the_real_names_back_for_the_rooms_owner_only(deck, rooms, agents):
    room = await _room()
    base = (await _from_room(BOB, room["id"])).json()["kb"]
    lead = await _spawn(BOB, "Lead", 24372)
    assert (await _attach(BOB, base["id"], lead)).status_code == 200
    org = next(t for t in (await _tokens_of(base["id"])) if t.startswith("⟦ORG_"))
    answer = f"The price was agreed with {org}."

    r = await _reveal(BOB, answer, lead)
    assert r.status_code == 200, r.text
    assert r.json()["output"] == "The price was agreed with Sokol Softver." and r.json()["restored"] == 1
    assert r.json()["vault"]["id"] == room["vault_id"]

    # Under admin act-as: refused, never restored.
    r = await _reveal(BOB, answer, lead, headers={ACT_AS_HEADER: BOB})
    assert r.status_code == 403

    # A colleague it is shared with attaches it to their agent: tokens only.
    async with _client() as c:
        r = await c.post("/fd/shares", headers=_auth(BOB), json={
            "resource_type": "kb", "resource_id": base["id"], "grantee_id": CAROL, "permission": "view"})
        assert r.status_code == 200, r.text
    carols = await _spawn(CAROL, "Helper", 24373)
    assert (await _attach(CAROL, base["id"], carols)).status_code == 200
    r = await _reveal(CAROL, answer, carols)
    assert r.status_code == 403 and "only the room's owner" in r.json()["detail"]
    # Nor through Bob's agent: not hers, so no room behind it for her — only her own gate's vault (she has none).
    r = await _reveal(CAROL, answer, lead)
    assert r.status_code in (200, 404) and "Sokol" not in r.text


async def _tokens_of(kb_id: str) -> list[str]:
    import re

    text = _every_byte(kb.folder_of(kb_id)).decode("utf-8", errors="replace")
    return sorted(set(re.findall(r"⟦[A-Z_]+_\d+⟧", text)))


async def test_only_its_owner_makes_or_copies_one_and_never_under_act_as(deck, rooms):
    room = await _room()
    assert (await _from_room(CAROL, room["id"])).status_code == 404               # not her room
    r = await _from_room(BOB, room["id"], headers={ACT_AS_HEADER: BOB})
    assert r.status_code == 403 and "act-as" in r.json()["detail"]
    async with _client() as c:
        r = await c.post("/fd/rooms", headers=_auth(BOB), json={"codename": "Empty", "name": "x"})
        empty = r.json()
    r = await _from_room(BOB, empty["id"])
    assert r.status_code == 400 and "released" in r.json()["detail"]

    base = (await _from_room(BOB, room["id"], name="Falcon")).json()["kb"]
    async with _client() as c:
        assert (await c.post(f"/fd/kb/{base['id']}/room/copy", headers={**_auth(BOB), ACT_AS_HEADER: BOB})
                ).status_code == 403
        # Shared to edit: still the owner's alone to copy again.
        await c.post("/fd/shares", headers=_auth(BOB), json={
            "resource_type": "kb", "resource_id": base["id"], "grantee_id": CAROL, "permission": "edit"})
        assert (await c.post(f"/fd/kb/{base['id']}/room/copy", headers=_auth(CAROL))).status_code == 403
        seen = (await c.get(f"/fd/kb/{base['id']}", headers=_auth(CAROL))).json()
    assert seen["room"]["codename"] == "Project Falcon" and "id" not in seen["room"]   # not the room's id


async def test_it_takes_nothing_but_its_own_rooms_text(deck, rooms, monkeypatch):
    room = await _room()
    base = (await _from_room(BOB, room["id"])).json()["kb"]
    staged = (await kb_tests._stage(BOB, [("names.txt", b"Sokol Softver is the seller.")]))["docs"]
    async with _client() as c:
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB),
                         json={"kb": base["id"], "instructions": "", "docs": [{"id": staged[0]["id"]}]})
        assert r.status_code == 400 and "anonymized files and nothing else" in r.json()["detail"]
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB),
                         json={"kb": base["id"], "instructions": "The seller is Sokol Softver.", "docs": []})
        assert r.status_code == 400

    # A read prepared for another base can't be applied to it either.
    other = await kb_tests._new(BOB, "Notes")
    preset_tests._model(monkeypatch, kb_tests._reply(knowledge=[]))
    job = await kb_tests._read_into(BOB, other["id"], [("names.txt", b"Sokol Softver is the seller.")])
    async with _client() as c:
        r = await c.post(f"/fd/kb/{base['id']}/apply", headers=_auth(BOB),
                         json={"preset": {**job["result"]["preset"], "id": job["result"]["id"]}, "mode": "add"})
    assert r.status_code == 400
    assert b"Sokol" not in _every_byte(kb.folder_of(base["id"]))
    # Its own documents, read again: allowed.
    kbr.only_its_own(base, [{"origin": "knowledge", "agent": f"kb:{base['id']}"}])


async def test_an_agent_takes_one_data_room(deck, rooms, agents):
    first = (await _from_room(BOB, (await _room())["id"])).json()["kb"]
    second = (await _from_room(BOB, (await _room(codename="Project Heron"))["id"])).json()["kb"]
    plain = await kb_tests._new(BOB, "Handbook")
    lead = await _spawn(BOB, "Lead", 24374)
    assert (await _attach(BOB, first["id"], lead)).status_code == 200
    r = await _attach(BOB, second["id"], lead)
    assert r.status_code == 409 and "one data room" in r.json()["detail"]
    assert (await _attach(BOB, plain["id"], lead)).status_code == 200            # other bases: as many as wanted
    assert (await _attach(BOB, first["id"], lead)).json()["attached"] is False    # the same one again: fine


async def test_copy_again_brings_the_room_as_it_is_now_and_holds_back_a_leak(deck, rooms, agents, monkeypatch):
    room = await _room()
    base = (await _from_room(BOB, room["id"])).json()["kb"]
    lead = await _spawn(BOB, "Lead", 24375)
    assert (await _attach(BOB, base["id"], lead)).status_code == 200

    # A name the vault learnt after the run, still in one released file: that file is held back.
    real_vault = rooms_mcp._vault

    async def vault_knows_more(r):
        row, needles, tokens = await real_vault(r)
        extra = rooms_job.needles(engine.VaultState([engine.Entity("⟦ORG_99⟧", "ORG", "galeb tri", "Galeb Tri")]))
        return row, [*needles, *extra], tokens

    monkeypatch.setattr(rooms_mcp, "_vault", vault_knows_more)
    async with _client() as c:
        r = await c.post(f"/fd/kb/{base['id']}/room/copy", headers=_auth(BOB))
    assert r.status_code == 200, r.text
    again = r.json()
    assert again["held"] == ["placanja.csv"] and again["copied"] == 2
    assert again["kb"]["room"]["held"] == ["placanja.csv"] and again["kb"]["version"] == base["version"] + 1
    assert again["kb"]["docs"] == 2
    # Gone from all an agent reaches: its documents and record, its tables, its search.
    folder = kb.folder_of(base["id"])
    assert not [p for p in folder.rglob("*") if p.is_file() and ".db" not in p.name and b"Galeb" in p.read_bytes()]
    assert kb.kbt.names(folder) == []
    _synced(base["id"])
    agents.add("tok-bob", BOB, lead)
    got = await agents.tool("tok-bob").execute("search", query="partner iznos 1200")
    assert "Galeb" not in (got.content or "")
    assert kb.store().attached(lead, kb.ap.owner_key(BOB))[0]["id"] == base["id"]  # still attached

    # The room gone: the base keeps its tokens; copying again and real names say so.
    monkeypatch.setattr(rooms_mcp, "_vault", real_vault)
    async with _client() as c:
        assert (await c.delete(f"/fd/rooms/{room['id']}?vault=true", headers=_auth(BOB))).status_code == 200
        r = await c.post(f"/fd/kb/{base['id']}/room/copy", headers=_auth(BOB))
        assert r.status_code == 404 and "is gone" in r.json()["detail"]
    r = await _reveal(BOB, "Agreed with ⟦ORG_1⟧.", lead)
    assert r.status_code == 404 and "is gone" in r.json()["detail"]
    assert (await _get_kb(BOB, base["id"]))["docs"] == 2


async def _get_kb(uid: str, kb_id: str) -> dict:
    async with _client() as c:
        return (await c.get(f"/fd/kb/{kb_id}", headers=_auth(uid))).json()
