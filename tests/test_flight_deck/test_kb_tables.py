"""A knowledge base's spreadsheet tables, queried by the agents it is
attached to (flight_deck/kb_tables.py, tools/datastore_kb.py): the fifth
phase.

* a specialist lists, describes, queries and SELECTs a base's table through
  its own datastore tool, as ``kb:<table>``, beside its own tables;
* a bare name it has no table of falls through to the base that has it, and
  a table of its own by that name still wins;
* the base's tables are read-only: no write reaches them, an SQL reads only
  them, and one that runs too long is stopped;
* two bases with one table name: the agent names the base;
* only the agents a base is attached to read its tables, and the turn's note
  names them.

The agent's calls go through its real knowledge tool's ``_deck``, as from its
own process (test_knowledge_bases_agents' ``agents``).
"""

from __future__ import annotations

import types

import pytest

from captain_claw import speaker
from captain_claw.datastore import DatastoreManager
from captain_claw.flight_deck import kb_tables as kbt
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.tools import datastore as dst
from captain_claw.tools import knowledge as kn
from captain_claw.tools.datastore import DatastoreTool

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from . import test_knowledge_bases_agents as agent_tests
from .test_agent_preset import BOB, CAROL, _spawn
from .test_knowledge_bases import _new

deck = preset_tests.deck
_local_embeddings = kb_tests._local_embeddings
agents = agent_tests.agents
_attach, _detach = agent_tests._attach, agent_tests._detach

_PLANS = {"name": "price_list_plans", "doc": "Price list.xlsx", "sheet": "Plans",
          "columns": [{"name": "plan", "type": "text"}, {"name": "seats", "type": "integer"},
                      {"name": "price", "type": "real"}],
          "rows": [["Starter", 3, 9.0], ["Team", 10, 29.0], ["Firm", 50, 99.0]]}
_ADD_ONS = {"name": "price_list_add_ons", "doc": "Price list.xlsx", "sheet": "Add-ons",
            "columns": [{"name": "add_on", "type": "text"}, {"name": "price", "type": "real"}],
            "rows": [["Archive", 5.0], ["Audit log", 12.0]]}


async def _base_with(uid: str, name: str, *tables: dict) -> dict:
    """A knowledge base holding *tables*, as a read into it leaves them."""
    base = await _new(uid, name)
    kb_dir = kb.folder_of(base["id"])
    made, warnings = await kb.write_tables(kb_dir, [], list(tables))
    assert made == len(tables) and not warnings
    record = kb.read_record(kb_dir)
    record["tables"] = [{k: t[k] for k in ("name", "doc", "sheet")} | {"rows": len(t["rows"])} for t in tables]
    kb._write_record(kb_dir, record)
    return base


class _Tools:
    def __init__(self, knowledge) -> None:
        self.knowledge = knowledge

    def has_tool(self, name: str) -> bool:
        return name == "knowledge"

    def get(self, name: str):
        return self.knowledge if name == "knowledge" else None


@pytest.fixture
async def own(tmp_path, monkeypatch):
    """The agent's own datastore, with a table of its own."""
    dm = DatastoreManager(db_path=tmp_path / "own.db")
    await dm.create_table("notes", [{"name": "body", "type": "text"}])
    monkeypatch.setattr(dst, "_resolve_datastore_manager", lambda _session: dm)
    yield dm
    await dm.close()


def _datastore(agents, token: str):
    """The agent's datastore tool: ``call(action, **kwargs)``, as its turn makes it."""
    knowledge = agents.tool(token)
    agent = types.SimpleNamespace(tools=_Tools(knowledge))

    async def call(action: str, **kwargs):
        return await DatastoreTool().execute(action, _agent=agent, **kwargs)

    return call, knowledge


async def _rows(kb_id: str, table: str) -> int:
    dm = DatastoreManager(kb.folder_of(kb_id) / "tables.db")
    try:
        return (await dm.describe_table(table)).row_count
    finally:
        await dm.close()


async def test_a_specialist_queries_a_knowledge_bases_spreadsheet(deck, agents, own):
    base = await _base_with(BOB, "Pricing", _PLANS, _ADD_ONS)
    lead = await _spawn(BOB, "Lead", 24331)
    agents.add("tok-lead", BOB, lead)
    assert (await _attach(BOB, base["id"], lead)).status_code == 200
    call, knowledge = _datastore(agents, "tok-lead")

    # The turn tells it the tables are there, and how to read them.
    note = kn.bases_note(await knowledge.bases(fresh=True))
    assert "tables kb:price_list_add_ons, kb:price_list_plans" in note
    assert "datastore tool as table='kb:<table>'" in note

    listed = await call("list_tables")
    assert listed.success and "**notes**" in listed.content
    assert "**kb:price_list_plans** (3 rows): plan (text), seats (integer), price (real)" in listed.content
    assert "“Pricing”, from Price list.xlsx, sheet “Plans”" in listed.content

    described = await call("describe", table="kb:price_list_plans")
    assert described.success and "in the knowledge base “Pricing”" in described.content
    assert "  - seats (integer)" in described.content

    got = await call("query", table="kb:price_list_plans", where={"plan": "Team"})
    assert got.success and "(From the knowledge base “Pricing” — read-only.)" in got.content
    assert "29" in got.content and "Starter" not in got.content

    got = await call("sql", sql_query="SELECT plan, price FROM kb:price_list_plans WHERE seats >= 10 ORDER BY price")
    assert got.success and got.content.index("Team") < got.content.index("Firm") and "Starter" not in got.content
    got = await call("sql", sql_query='SELECT p.plan, a.add_on FROM "kb:price_list_plans" p '
                                      'JOIN kb:price_list_add_ons a ON a.price < p.price WHERE p.plan = \'Starter\'')
    assert got.success and "Archive" in got.content and "Audit log" not in got.content

    # A bare name it has no table of: the base's, and it is told so.
    got = await call("query", table="price_list_add_ons", columns=["add_on"])
    assert got.success and "it is in the knowledge base “Pricing”" in got.content and "Audit log" in got.content
    got = await call("sql", sql_query="SELECT count(*) AS n FROM price_list_plans")
    assert got.success and "kb:price_list_plans" in got.content and "3" in got.content

    # Read-only: nothing it does writes to the base.
    for action, extra in (("insert", {"rows": [{"plan": "Free", "seats": 1, "price": 0}]}),
                          ("update", {"set_values": {"price": 1}, "where": {"plan": "Team"}}),
                          ("delete", {"where": {"plan": "Team"}}), ("drop_table", {})):
        got = await call(action, table="kb:price_list_plans", **extra)
        assert not got.success and "read-only" in got.error, action
    for sql in ("DELETE FROM kb:price_list_plans",
                "SELECT 1 FROM kb:price_list_plans; DROP TABLE kb:price_list_plans",
                "SELECT name FROM sqlite_master WHERE 1 OR kb:price_list_plans"):
        got = await call("sql", sql_query=sql)
        assert not got.success, sql
    got = await call("sql", sql_query="SELECT * FROM sqlite_master, kb:price_list_plans")
    assert not got.success and "a SELECT over them only" in got.error
    assert await _rows(base["id"], "price_list_plans") == 3

    # A table of its own by that name wins over the base's.
    await own.create_table("price_list_plans", [{"name": "plan", "type": "text"}])
    await own.insert_rows("price_list_plans", [{"plan": "Ours"}])
    got = await call("query", table="price_list_plans")
    assert got.success and "Ours" in got.content and "knowledge base" not in got.content
    got = await call("query", table="kb:price_list_plans")
    assert got.success and "Starter" in got.content


async def test_only_the_agents_a_knowledge_base_is_attached_to_read_its_tables(deck, agents, own):
    base = await _base_with(BOB, "Pricing", _PLANS)
    lead = await _spawn(BOB, "Lead", 24332)
    other = await _spawn(BOB, "Other", 24333)
    carols = await _spawn(CAROL, "Helper", 24334)
    for token, owner, slug in (("tok-lead", BOB, lead), ("tok-other", BOB, other), ("tok-carol", CAROL, carols)):
        agents.add(token, owner, slug)
    await _attach(BOB, base["id"], lead)

    for token in ("tok-other", "tok-carol"):
        call, _knowledge = _datastore(agents, token)
        got = await call("query", table="kb:price_list_plans")
        assert not got.success and "No knowledge base is attached to you" in got.error, token
        listed = await call("list_tables")
        assert "kb:" not in listed.content

    call, knowledge = _datastore(agents, "tok-lead")
    assert (await call("query", table="kb:price_list_plans")).success
    await _detach(BOB, base["id"], lead)
    got = await call("query", table="kb:price_list_plans")                # the next call, whatever it remembers
    assert not got.success and "No knowledge base is attached to you" in got.error

    # A public page's visitor reads none.
    await _attach(BOB, base["id"], lead)
    visitor = speaker.Principal(speaker_id="v1", display_name="Visitor", owner_name="Bob", lane="v1",
                                agent_ref=lead, kind=speaker.PUBLIC_KIND)
    token = speaker.bind(visitor)
    try:
        got = await call("query", table="kb:price_list_plans")
        assert not got.success and "not a public page's" in got.error
    finally:
        speaker.reset(token)


async def test_two_bases_with_one_table_name_the_agent_names_the_base(deck, agents, own):
    offices = {"name": "offices", "doc": "Offices.xlsx", "sheet": "",
               "columns": [{"name": "city", "type": "text"}], "rows": [["Zagreb"], ["Split"]]}
    pricing = await _base_with(BOB, "Pricing", _PLANS, _ADD_ONS)
    old = await _base_with(BOB, "Pricing 2025", {**_PLANS, "rows": [["Starter", 3, 7.0]]}, offices)
    lead = await _spawn(BOB, "Lead", 24335)
    agents.add("tok-lead", BOB, lead)
    for b in (pricing, old):
        await _attach(BOB, b["id"], lead)
    call, _knowledge = _datastore(agents, "tok-lead")

    got = await call("query", table="kb:price_list_plans")
    assert not got.success and "more than one knowledge base" in got.error and "“Pricing 2025”" in got.error
    got = await call("query", table="kb:price_list_plans", kb="Pricing 2025")
    assert got.success and "7" in got.content and "Team" not in got.content
    got = await call("sql", sql_query="SELECT plan FROM kb:price_list_plans", kb="pricing")
    assert got.success and "Team" in got.content

    got = await call("sql", sql_query="SELECT city FROM kb:offices")             # in one only: no name needed
    assert got.success and "Zagreb" in got.content
    got = await call("sql", sql_query="SELECT * FROM kb:offices, kb:price_list_plans")   # only one holds both
    assert got.success and "“Pricing 2025”" in got.content
    got = await call("sql", sql_query="SELECT plan FROM kb:price_list_plans")
    assert not got.success and "name the one you mean as 'kb'" in got.error
    got = await call("sql", sql_query="SELECT * FROM kb:offices, kb:price_list_add_ons")
    assert not got.success and "query them apart" in got.error
    got = await call("query", table="kb:nowhere")
    assert not got.success and "No table kb:nowhere" in got.error and "kb:offices" in got.error


async def test_an_sql_over_a_base_reads_its_columns_and_stops_when_too_long(deck, monkeypatch):
    rooms = {"name": "rooms", "doc": "Rooms.xlsx", "sheet": "",
             "columns": [{"name": "rooms", "type": "integer"}, {"name": "floor", "type": "text"}],
             "rows": [[4, "ground"], [6, "first"]]}
    base = await _base_with(BOB, "Building", rooms)
    row = {"id": base["id"], "name": "Building"}

    got = await kbt.select(row, "SELECT rooms FROM kb:rooms WHERE floor = 'first'", kb.folder_of)
    assert got == {"columns": ["rooms"], "rows": [[6]], "total": 1}      # the column, though it is named like its table
    got = await kbt.select(row, "SELECT * FROM rooms ORDER BY rooms", kb.folder_of)
    assert got["columns"] == ["_id", "rooms", "floor"] and [r[1] for r in got["rows"]] == [4, 6]
    got = await kbt.select(row, "SELECT floor FROM rooms WHERE floor = 'kb:rooms'", kb.folder_of)
    assert got["rows"] == []                                             # a string stays a string

    monkeypatch.setattr(kbt, "SQL_DEADLINE_S", 0.05)
    with pytest.raises(kbt.TableError, match="was stopped"):
        await kbt.select(row, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
                              "SELECT count(*) FROM n, rooms", kb.folder_of)
    with pytest.raises(kbt.TableError, match="only SELECT"):
        await kbt.select(row, "UPDATE rooms SET rooms = 0", kb.folder_of)
    assert await _rows(base["id"], "rooms") == 2
