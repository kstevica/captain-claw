"""Apps (public agents plan §5.16), the agent's side: an app's table.

An app's records go to one table of the owner's, opened for members' rows
(``DatastoreManager.set_open_rows``): every member (a shared agent's, a public
page's visitor) adds rows there and changes or deletes only their own; the
member view already hides everyone else's. The table itself (its columns, its
name, dropping it) stays the owner's, and a table with a UNIQUE key is never
opened (a clash would tell a member another one's row is there). Flight Deck
reaches the table for the person through ``/api/speaker/datastore/app/*``;
the agent stamps ``saved_at`` on each record, never the app.

Every test runs with HOME, FD_DATA_DIR, the config DB paths, the workspace and
the global datastore in a tmp dir (nothing here may reach ~/.captain-claw or
a real FD data dir).
"""

from __future__ import annotations

import json
import secrets
import time
import types

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from captain_claw import app_records as ar
from captain_claw import datastore as ds
from captain_claw import saved_attribution as sa
from captain_claw import speaker
from captain_claw.config import get_config
from captain_claw.datastore import DS_READ_ONLY, MemberDeniedError
from captain_claw.speaker import Principal
from captain_claw.tools import apps as apps_tool
from captain_claw.tools.apps import AppsTool
from captain_claw.tools.datastore import DatastoreTool
from captain_claw.tools.registry import ToolRegistry
from captain_claw.web import speaker_http as sh
from captain_claw.web.auth import create_auth_middleware

TOKEN = "agent-web-token"
REF = "process:helper:0123456789abcdef"
ANA = Principal("u-ana", "Ana", "Olga", "A", REF)
BOB = Principal("u-bob", "Bob", "Olga", "A", REF)
TABLE = "app_log"
COLS = [{"name": "activity", "type": "text"}, {"name": "minutes", "type": "integer"},
        {"name": "notes", "type": "text"}, {"name": "saved_at", "type": "datetime"}]

_DB_FIELDS = (
    ("memory", "path"), ("session", "path"), ("insights", "db_path"),
    ("conversation_topics", "db_path"), ("nervous_system", "db_path"),
    ("sister_session", "db_path"), ("cognitive_metrics", "db_path"),
    ("datastore", "path"), ("autonomous_work", "db_path"),
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".captain-claw").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (tmp_path / "fd-data" / "vfs").mkdir(parents=True)
    monkeypatch.setenv("FD_DATA_DIR", str(tmp_path / "fd-data"))
    for var in ("CLAW_VFS_ROOT", "CLAW_VFS_USER", "FD_OWNER_ID", "FD_URL", "CLAW_DATASTORE_VFS"):
        monkeypatch.delenv(var, raising=False)
    cfg = get_config()
    for section, attr in _DB_FIELDS:
        monkeypatch.setattr(getattr(cfg, section), attr, str(home / ".captain-claw" / f"{section}.db"))
    ws = (tmp_path / "workspace").resolve()
    (ws / "saved").mkdir(parents=True)
    monkeypatch.setattr(cfg.workspace, "path", str(ws))
    monkeypatch.setattr(cfg.web, "auth_token", TOKEN)
    monkeypatch.setattr(cfg.web, "public_run", False)
    from captain_claw import session as _session

    monkeypatch.setattr(_session, "_manager", _session.SessionManager(home / ".captain-claw" / "s.db"))
    import captain_claw.conversation_topics as _ct

    monkeypatch.setattr(_ct, "_MANAGER", None)
    monkeypatch.setattr(speaker, "_IN_FLIGHT", 0)
    monkeypatch.setattr(speaker, "_MAIN_LOOP", None)
    monkeypatch.setattr(sa, "_BACKFILLED", set())
    monkeypatch.setattr(ar, "_LIVE", {ar.PUBLIC: (), ar.MEMBER: ()})
    speaker._NONCES.clear()
    yield home
    speaker._NONCES.clear()
    with sa._LOCK:
        for conn in sa._CONNS.values():
            conn.close()
        sa._CONNS.clear()


@pytest.fixture
async def dm(tmp_path, monkeypatch):
    mgr = ds.DatastoreManager(db_path=tmp_path / "store" / "datastore.db")
    monkeypatch.setattr(ds, "_manager", mgr)
    yield mgr
    await mgr.close()


class bound:  # noqa: N801 — reads like a with-statement
    def __init__(self, p):
        self.p = p

    def __enter__(self):
        self.tok = speaker.bind(self.p)

    def __exit__(self, *exc):
        speaker.reset(self.tok)


async def _app_table(dm, *, open_rows: bool = True, owner_row: bool = True) -> None:
    await dm.create_table(TABLE, COLS)
    if owner_row:
        await dm.insert_rows(TABLE, [{"activity": "example", "minutes": 1}])
    if open_rows:
        await dm.set_open_rows(TABLE, True)


async def _activities(dm, where: dict | None = None) -> list[str]:
    result = await dm.query(TABLE, ["activity"], where, ["_id"], 100, 0)
    return [r[0] for r in result["rows"]]


# ── the datastore ────────────────────────────────────────────────────


async def test_each_member_adds_rows_and_sees_only_their_own_and_the_owners(dm):
    await _app_table(dm)
    with bound(ANA):
        ids: list[int] = []
        assert await dm.insert_rows(TABLE, [{"activity": "run", "minutes": 30},
                                            {"activity": "swim", "minutes": 20}], ids=ids) == 2
        assert len(ids) == 2 and ids[1] == ids[0] + 1
    with bound(BOB):
        await dm.insert_rows(TABLE, [{"activity": "bike", "minutes": 45}])
    with bound(ANA):
        assert await _activities(dm) == ["example", "run", "swim"]
        assert await _activities(dm, {"_mine": True}) == ["run", "swim"]
    with bound(BOB):
        assert await _activities(dm) == ["example", "bike"]
    assert await _activities(dm) == ["example", "run", "swim", "bike"]   # the owner: everyone's


async def test_a_member_changes_and_deletes_only_their_own_rows(dm):
    await _app_table(dm)
    with bound(ANA):
        await dm.insert_rows(TABLE, [{"activity": "run", "minutes": 30}])
    with bound(BOB):
        await dm.insert_rows(TABLE, [{"activity": "bike", "minutes": 45}])
        # Ana's row passes by unseen; the owner's is refused whole.
        assert await dm.update_rows(TABLE, {"minutes": 1}, {"activity": "run"}) == 0
        assert await dm.delete_rows(TABLE, {"activity": "run"}) == 0
        with pytest.raises(MemberDeniedError):
            await dm.update_rows(TABLE, {"minutes": 1}, {"activity": "example"})
        with pytest.raises(MemberDeniedError):
            await dm.delete_rows(TABLE, {"activity": "example"})
        assert await dm.update_rows(TABLE, {"minutes": 50}, {"_mine": True}) == 1
        assert await dm.delete_rows(TABLE, {"_mine": True}) == 1
    with bound(ANA):
        assert await _activities(dm, {"_mine": True}) == ["run"]
    result = await dm.query(TABLE, ["activity", "minutes"], None, ["_id"], 100, 0)
    assert [tuple(r) for r in result["rows"]] == [("example", 1), ("run", 30)]


async def test_the_table_itself_stays_the_owners(dm):
    await _app_table(dm)
    with bound(ANA):
        for call in (lambda: dm.add_column(TABLE, "extra", "text"),
                     lambda: dm.drop_table(TABLE),
                     lambda: dm.upsert_rows(TABLE, [{"activity": "run"}], ["activity"])):
            with pytest.raises(MemberDeniedError):
                await call()
        with pytest.raises(MemberDeniedError):
            await dm.set_open_rows(TABLE, False)
    assert [c.name for c in (await dm.describe_table(TABLE)).columns] == [c["name"] for c in COLS]


async def test_an_owner_table_not_opened_stays_read_only(dm):
    await _app_table(dm, open_rows=False)
    with bound(ANA):
        with pytest.raises(MemberDeniedError) as exc:
            await dm.insert_rows(TABLE, [{"activity": "run"}])
        assert str(exc.value) == DS_READ_ONLY
    await dm.set_open_rows(TABLE, True)
    await dm.set_open_rows(TABLE, False)          # closed again: read-only again
    with bound(ANA):
        with pytest.raises(MemberDeniedError):
            await dm.insert_rows(TABLE, [{"activity": "run"}])


async def test_what_can_be_opened(dm):
    await dm.create_table("keyed", [{"name": "k", "type": "text"}], unique=["k"])
    with pytest.raises(ValueError, match="unique key"):
        await dm.set_open_rows("keyed", True)
    with bound(ANA):
        await dm.create_table("anas", [{"name": "k", "type": "text"}])
    with pytest.raises(ValueError, match="owner"):
        await dm.set_open_rows("anas", True)
    await _app_table(dm)
    assert (await dm.describe_table(TABLE)).open_rows is True
    assert {t.name: t.open_rows for t in await dm.list_tables()} == {
        "anas": False, "keyed": False, TABLE: True}


async def test_the_owner_removes_one_members_rows(dm):
    await _app_table(dm)
    with bound(ANA):
        await dm.insert_rows(TABLE, [{"activity": "run"}, {"activity": "swim"}])
        await dm.create_table("anas", [{"name": "k", "type": "text"}])
        await dm.insert_rows("anas", [{"k": "mine"}])
        with pytest.raises(MemberDeniedError):
            await dm.purge_member_rows("u-bob")
    with bound(BOB):
        await dm.insert_rows(TABLE, [{"activity": "bike"}])
    assert await dm.purge_member_rows("u-ana") == 2
    assert await _activities(dm) == ["example", "bike"]
    assert (await dm.describe_table("anas")).row_count == 1   # her own table: purge_member's
    assert await dm.purge_member_rows("") == 0


async def test_the_tool_says_what_an_apps_table_is(dm):
    await _app_table(dm)
    tool = DatastoreTool()
    owner = (await tool.execute(action="list_tables")).content
    assert f"{TABLE}" in owner and "an app's table: members and visitors add their own rows" in owner
    with bound(ANA):
        mine = (await tool.execute(action="list_tables")).content
    assert "you may add rows and change or delete your own" in mine


# ── the member routes ────────────────────────────────────────────────


class StubServer:
    def __init__(self):
        self.config = get_config()

    async def _speaker_session(self, p):
        return types.SimpleNamespace(id=f"spk-{p.speaker_id}-{p.lane}")

    def _broadcast(self, msg):
        raise AssertionError("a member route never broadcasts")


@pytest.fixture
async def http(dm):
    stub = StubServer()
    app = web.Application(middlewares=[
        create_auth_middleware(stub.config.web), sh.create_speaker_http_middleware(stub),
    ])
    sh.register_speaker_routes(app, stub)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()
        from captain_claw.session import get_session_manager

        await get_session_manager().close()


def _assertion(method: str, path: str, p: Principal) -> str:
    now = int(time.time())
    payload = {"v": 1, "sub": p.speaker_id, "name": p.display_name, "owner": "u-owner",
               "owner_name": "Olga", "ref": p.agent_ref, "lane": p.lane,
               "conn": "http-" + secrets.token_hex(8), "iat": now, "exp": now + 60,
               "nonce": secrets.token_hex(8), "aud": "http", "m": method, "p": path}
    return speaker.sign_assertion(payload, TOKEN)


async def _call(client, method: str, tail: str = "", *, p: Principal = ANA, table: str = TABLE,
                params: dict | None = None, body=None):
    path = f"/api/speaker/datastore/app/{table}/rows{tail}"
    resp = await client.request(method, path, params={"token": TOKEN, **(params or {})},
                                headers={"X-FD-Speaker": _assertion(method, path, p)},
                                json=body)
    return resp.status, json.loads(await resp.read() or b"null")


async def test_a_person_keeps_their_records_through_the_routes(http, dm):
    await _app_table(dm)
    status, out = await _call(http, "POST", body={"rows": [
        {"activity": "run", "minutes": 30, "notes": {"how": "easy"}, "saved_at": "1999-01-01"},
        {"activity": "swim", "minutes": 20}]})
    assert status == 200, out
    run, swim = out["rows"]
    assert run["activity"] == "run" and json.loads(run["notes"]) == {"how": "easy"}
    assert run["saved_at"] != "1999-01-01" and run["saved_at"].startswith(str(time.gmtime().tm_year))
    assert "_created_by" not in run and swim["_id"] == run["_id"] + 1

    status, out = await _call(http, "GET")
    assert status == 200 and out["total"] == 2
    assert [r["activity"] for r in out["rows"]] == ["swim", "run"]          # newest first
    status, out = await _call(http, "GET", params={"order_dir": "asc", "limit": "1"})
    assert [r["activity"] for r in out["rows"]] == ["run"] and out["total"] == 2
    assert "saved_at" in [c["name"] for c in out["columns"]]

    status, out = await _call(http, "POST", "/update",
                              body={"id": run["_id"], "values": {"minutes": 35, "saved_at": "x"}})
    assert status == 200 and out["row"]["minutes"] == 35 and out["row"]["saved_at"] == run["saved_at"]
    status, out = await _call(http, "POST", "/delete", body={"id": swim["_id"]})
    assert status == 200 and out == {"ok": True}
    status, out = await _call(http, "GET")
    assert [r["activity"] for r in out["rows"]] == ["run"]


async def test_another_persons_records_are_not_there(http, dm):
    await _app_table(dm)
    _s, out = await _call(http, "POST", body={"rows": [{"activity": "run"}]})
    rid = out["rows"][0]["_id"]
    status, out = await _call(http, "GET", p=BOB)
    assert status == 200 and out["rows"] == [] and out["total"] == 0
    for tail, body in (("/update", {"id": rid, "values": {"minutes": 1}}), ("/delete", {"id": rid}),
                       ("/update", {"id": 1, "values": {"minutes": 1}}), ("/delete", {"id": 1})):
        status, out = await _call(http, "POST", tail, p=BOB, body=body)
        assert status == 404 and out == {"error": ar.NO_RECORD_MESSAGE}, (tail, body)
    _s, out = await _call(http, "GET")
    assert [(r["activity"], r["minutes"]) for r in out["rows"]] == [("run", None)]


async def test_what_the_routes_refuse(http, dm):
    await _app_table(dm)
    for body, message in (({"rows": []}, "Send 1 to"), ({"rows": [1]}, ar.BAD_RECORD_MESSAGE),
                          ({"rows": [{}]}, ar.BAD_RECORD_MESSAGE),
                          ({"rows": [{"nope": 1}]}, "Unknown field: nope"),
                          ({"rows": [{"notes": "x" * (ar.VALUE_MAX + 1)}]}, "too long"),
                          ({"rows": [{"activity": "a"}] * (ar.ROWS_MAX + 1)}, "Send 1 to"),
                          ("not json", "Send 1 to")):
        status, out = await _call(http, "POST", body=body)
        assert status == 400 and message in out["error"], (body, out)
    status, out = await _call(http, "POST", "/update", body={"id": True, "values": {"minutes": 1}})
    assert status == 404
    status, out = await _call(http, "GET", params={"order_dir": "sideways"})
    assert status == 400


async def test_only_an_owners_open_table_is_an_apps(http, dm):
    await dm.create_table("closed", COLS)
    with bound(ANA):
        await dm.create_table("anas", COLS)
    for table in ("closed", "anas", "ghost"):
        for method in ("GET", "POST"):
            status, out = await _call(http, method, table=table, body={"rows": [{"activity": "a"}]})
            assert status == 404 and out == {"error": ar.NO_TABLE_MESSAGE}, (table, method)
    status, _out = await _call(http, "GET", table="Bad-Name")
    assert status in (400, 404)


async def _owner(client, method: str, tail: str = "", *, table: str = TABLE, params: dict | None = None,
                 body=None, headers: dict | None = None):
    """The owner's own use of an app: the owner token, no member assertion."""
    resp = await client.request(method, f"/api/datastore/app/{table}/rows{tail}",
                                params={"token": TOKEN, **(params or {})}, headers=headers, json=body)
    return resp.status, json.loads(await resp.read() or b"null")


async def test_the_owner_uses_an_app_with_their_own_records(http, dm):
    await _app_table(dm)                                   # the owner's "example" row is there
    _s, out = await _call(http, "POST", body={"rows": [{"activity": "anas run"}]})
    ana_id = out["rows"][0]["_id"]

    status, out = await _owner(http, "POST", body={"rows": [{"activity": "owners swim", "minutes": 20}]})
    assert status == 200, out
    mine = out["rows"][0]
    assert mine["activity"] == "owners swim" and mine["saved_at"]
    status, out = await _owner(http, "GET")
    assert status == 200 and [r["activity"] for r in out["rows"]] == ["owners swim", "example"]
    # Stamped as the owner's: "You" in Entries, never a member's.
    stamped = await dm.query(TABLE, ["activity", "_created_by"], None, ["_id"], 100, 0)
    assert [tuple(r) for r in stamped["rows"]] == [("example", ""), ("anas run", "u-ana"), ("owners swim", "")]

    status, out = await _owner(http, "POST", "/update", body={"id": mine["_id"], "values": {"minutes": 25}})
    assert status == 200 and out["row"]["minutes"] == 25
    # A member's record isn't the owner's to change or delete here.
    for tail, body in (("/update", {"id": ana_id, "values": {"minutes": 1}}), ("/delete", {"id": ana_id})):
        status, out = await _owner(http, "POST", tail, body=body)
        assert status == 404 and out == {"error": ar.NO_RECORD_MESSAGE}, tail
    status, out = await _owner(http, "POST", "/delete", body={"id": mine["_id"]})
    assert status == 200 and out == {"ok": True}
    # Ana never saw the owner's; her own is untouched.
    _s, out = await _call(http, "GET")
    assert [(r["activity"], r["minutes"]) for r in out["rows"]] == [("anas run", None)]
    # The same rules as a member's.
    status, out = await _owner(http, "POST", body={"rows": [{"nope": 1}]})
    assert status == 400 and "Unknown field: nope" in out["error"]
    status, out = await _owner(http, "GET", table="ghost")
    assert status == 404 and out == {"error": ar.NO_TABLE_MESSAGE}


async def test_the_owner_routes_are_the_owners_only(http, dm):
    await _app_table(dm)
    path = f"/api/datastore/app/{TABLE}/rows"
    # A member's assertion never reaches an owner route…
    status, out = await _owner(http, "GET", headers={"X-FD-Speaker": _assertion("GET", path, ANA)})
    assert status == 403
    # …nor does anyone without the owner token.
    resp = await http.get(path)
    assert resp.status in (401, 403)
    # And a member route still needs the member.
    resp = await http.get(f"/api/speaker/datastore/app/{TABLE}/rows", params={"token": TOKEN})
    assert resp.status == 403


async def test_removing_a_visitor_takes_their_records_too(http, dm):
    await _app_table(dm)
    await _call(http, "POST", body={"rows": [{"activity": "run"}, {"activity": "swim"}]})
    await _call(http, "POST", p=BOB, body={"rows": [{"activity": "bike"}]})
    server = types.SimpleNamespace(_drop_speaker_agent=lambda key: None)
    out = await sh.purge_visitor(server, "u-ana")
    assert out["rows"] == 2
    assert await _activities(dm) == ["example", "bike"]


# ── the chat: the apps tool ──────────────────────────────────────────

VISITOR = Principal("u-guest", "Mira", "Olga", "A", REF, kind=speaker.PUBLIC_KIND)
IVO = Principal("u-ivo", "Ivo", "Olga", "A", REF, kind=speaker.PUBLIC_KIND)
DOCKER = Principal("u-dock", "Dee", "Olga", "A", "docker:helper:0123456789abcdef")
FIELDS = [{"name": "activity", "type": "text"}, {"name": "minutes", "type": "integer"},
          {"name": "notes", "type": "text"}]
LOG_APP = {"name": "Workout log", "description": "Log workouts", "table": TABLE, "fields": FIELDS}


def test_flight_decks_list_is_kept_per_audience_and_cleaned():
    shared = {**LOG_APP, "name": "Runs only", "fields": FIELDS[:1]}
    kept = ar.set_live(ar.MEMBER, [
        LOG_APP,
        {**LOG_APP, "name": "workout LOG"},                    # one per name
        shared,                                                # apps may share a table
        {"name": "No fields", "table": "app_x", "fields": []},  # keeps nothing
        {"name": "Bad table", "table": "App-X", "fields": FIELDS},
        {"name": "  ", "table": "app_y", "fields": FIELDS},
        {"name": "Odd fields", "table": "app_z",
         "fields": [{"name": "saved_at", "type": "datetime"}, {"name": "x", "type": "blob"}]},
        "not an app",
    ])
    assert kept == [LOG_APP, shared]
    assert ar.live_for(ANA) == [LOG_APP, shared]
    assert ar.find(ANA, "runs ONLY") == shared and ar.find(ANA, TABLE) == LOG_APP
    assert ar.live_for(VISITOR) == []                    # a public page's visitors: their own list
    assert ar.live_for(None) == [] and ar.live_for(DOCKER) == []   # the owner; a docker agent's member
    assert ar.set_live(ar.PUBLIC, [LOG_APP]) == [LOG_APP] and ar.live_for(VISITOR) == [LOG_APP]
    assert ar.set_live(ar.MEMBER, "junk") == [] and ar.live_for(ANA) == []
    assert ar.set_live("owner", [LOG_APP]) == []


def test_the_prompt_names_the_live_apps_and_their_fields():
    assert ar.prompt_block(ANA) == ""
    ar.set_live(ar.MEMBER, [LOG_APP])
    block = ar.prompt_block(ANA)
    assert "the apps tool" in block and "- Workout log — Log workouts." in block
    assert "activity (text), minutes (integer), notes (text)" in block
    assert ar.prompt_block(None) == "" and ar.prompt_block(VISITOR) == ""


def test_the_tool_is_listed_on_a_turn_with_a_live_app_only():
    reg = ToolRegistry()
    reg.register(AppsTool(), metadata={"requires_apps": True})

    def listed(p) -> bool:
        with bound(p):
            return "apps" in reg.list_tools()

    assert not listed(None) and not listed(ANA) and not listed(VISITOR)
    ar.set_live(ar.MEMBER, [LOG_APP])
    assert listed(ANA) and not listed(VISITOR) and not listed(None) and not listed(DOCKER)
    ar.set_live(ar.PUBLIC, [LOG_APP])
    assert listed(VISITOR)
    with bound(ANA):
        assert speaker.apply_tool_rules("apps", {"action": "add"}, None)[1] is None


async def test_what_they_say_in_the_chat_lands_in_their_app(http, dm):
    """"I ran 30 minutes": the agent adds it as the person's record — the
    same row the app would save, stamped the same way, which the app then
    lists (through its route) and the owner sees with everyone's."""
    await _app_table(dm)
    ar.set_live(ar.MEMBER, [LOG_APP])
    tool = AppsTool()
    with bound(ANA):
        out = await tool.execute(action="add", app="workout LOG",
                                 record={"activity": "run", "minutes": 30})
    assert out.success, out.error
    assert out.content.startswith("Saved the record in Workout log:")
    assert "activity: run; minutes: 30; notes: —" in out.content and "(saved 20" in out.content
    status, listed = await _call(http, "GET")       # the app, opened by Ana
    assert status == 200
    (row,) = listed["rows"]
    assert row["activity"] == "run" and row["minutes"] == 30 and row["saved_at"]
    with bound(ANA):   # the only live app may go unnamed; several at once
        out = await tool.execute(action="add", records=[{"activity": "swim"},
                                                         {"activity": "bike", "notes": "hills"}])
    assert out.success and "2 records" in out.content
    with bound(BOB):
        out = await tool.execute(action="list")
    assert out.success and out.content == "No records in Workout log yet."
    with bound(ANA):
        out = await tool.execute(action="list", app="Workout log", limit=2)
    assert out.content.startswith("Workout log: 3 records, the newest 2")
    assert "bike" in out.content and "swim" in out.content and "run" not in out.content
    assert await _activities(dm) == ["example", "run", "swim", "bike"]


async def test_the_chat_changes_and_deletes_only_their_own_records(dm):
    await _app_table(dm)                      # the owner's example row is _id 1
    ar.set_live(ar.PUBLIC, [LOG_APP])
    tool = AppsTool()
    with bound(VISITOR):
        rid = (await ar.add_records(TABLE, [{"activity": "run"}]))[0]["_id"]
        out = await tool.execute(action="update", app="Workout log", id=rid, record={"minutes": 45})
    assert out.success and "activity: run; minutes: 45" in out.content
    with bound(IVO):
        for kw in ({"action": "update", "record": {"minutes": 1}}, {"action": "delete"}):
            out = await tool.execute(app="Workout log", id=rid, **kw)
            assert not out.success and out.error == ar.NO_RECORD_MESSAGE, kw
    with bound(VISITOR):
        out = await tool.execute(action="delete", app="Workout log", id=1)
        assert not out.success and out.error == ar.NO_RECORD_MESSAGE
        out = await tool.execute(action="delete", app="Workout log", id=rid)
    assert out.success
    assert await _activities(dm) == ["example"]


async def test_what_the_chat_refuses(dm):
    await _app_table(dm)
    tool = AppsTool()
    out = await tool.execute(action="add", app="Workout log", record={"activity": "run"})
    assert not out.success and out.error == apps_tool.NOT_A_SPEAKER       # the owner's own turn
    with bound(ANA):
        out = await tool.execute(action="add", app="Workout log", record={"activity": "run"})
    assert not out.success and out.error == apps_tool.NO_APPS            # nothing live for them
    reading = {**LOG_APP, "name": "Reading", "table": "app_reading"}
    ar.set_live(ar.MEMBER, [LOG_APP, reading])
    with bound(ANA):
        out = await tool.execute(action="add", app="Diet", record={"activity": "run"})
        assert not out.success and "no live app called “Diet”" in out.error
        assert "Workout log, Reading" in out.error
        out = await tool.execute(action="add", record={"activity": "run"})   # two apps: say which
        assert not out.success and "no live app called" in out.error
        out = await tool.execute(action="add", app="Workout log", record={"distance": 5})
        assert not out.success and out.error == ar.UNKNOWN_FIELD_MESSAGE.format(field="distance")
        out = await tool.execute(action="add", app="Workout log", record="run")
        assert not out.success and out.error == ar.BAD_RECORD_MESSAGE
        out = await tool.execute(action="add", app="Workout log",
                                 record={"activity": "run", "saved_at": "1999-01-01"})
        assert out.success and "1999" not in out.content                  # saved_at is the agent's
        out = await tool.execute(action="add", app="Reading", record={"activity": "x"})
        assert not out.success and out.error == ar.NO_TABLE_MESSAGE       # live, but no table here
        out = await tool.execute(action="apps")
        assert out.success and "- Workout log — Log workouts" in out.content
        assert "fields: activity (text), minutes (integer), notes (text)" in out.content
    ar.set_live(ar.MEMBER, [])    # switched off: its table is still open, the chat can't reach it
    with bound(ANA):
        out = await tool.execute(action="list", app="Workout log")
    assert not out.success and out.error == apps_tool.NO_APPS
