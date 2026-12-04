"""Share an agent with everyone on this deck (agent_share_all).

Pinned here:

* the switch (``PUT /fd/shares/everyone``): on gives every account but the
  owner a chat-only member row marked ``via_all`` (served users and the
  synthetic local user aside) and tells each one; off removes only those rows,
  closes their sockets and tells them; people added by hand keep the agent,
  also when the hand share came after the switch; refusals (not yours, not an
  agent, sharing off, an agent that can't be shared); one members-file
  refresh per toggle, however many people it touched;
* new accounts: made by any path through ``create_user``, they are members at
  once and hear about it; served accounts are not; a hand-removed person stays
  removed; refreshes for new accounts are batched; a removed agent's switch
  goes with it; no bells while sharing is off;
* the owner's views: ``/fd/shares`` carries ``everyone`` and ``via_all``,
  ``/fd/shared-agents`` marks the agent ``everyone``, Google opt-ins read once.

The deck and its fake agents are test_agent_sharing's.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from captain_claw.flight_deck import agent_share_all
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import context_packs, speaker_grants
from test_flight_deck import test_agent_sharing as base
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    MEMBER,
    OTHER,
    OWNER,
    REF,
    _client,
    _hdr,
    _ref,
)

deck = base.deck  # the same deck fixture
EVERYONE_ELSE = {MEMBER, OTHER, ADMIN}
SHARED_TITLE = "Olga Owner shared the agent “Helper” with you"
STOPPED_TITLE = "Olga Owner stopped sharing “Helper” with you"


@pytest.fixture(autouse=True)
async def _batched_refreshes(monkeypatch):
    monkeypatch.setattr(agent_share_all, "REFRESH_DELAY_S", 3600.0)
    yield
    for _db, task in agent_share_all._PENDING.values():
        task.cancel()
    agent_share_all._PENDING.clear()


@pytest.fixture
def refreshes(monkeypatch):
    calls: list[str] = []

    async def fake_refresh(db, ref, *a, **kw):
        calls.append(ref)

    monkeypatch.setattr(context_packs, "refresh_agent", fake_refresh)
    return calls


@pytest.fixture
def closed(monkeypatch):
    calls: list = []

    async def fake_close(ref, user_id=None, *, code=4403, reason="Access removed"):
        calls.append((ref, user_id, code, reason))
        return 0

    monkeypatch.setattr(sharing, "close_member_sockets", fake_close)
    return calls


async def _switch(on: bool, uid: str = OWNER, ref: str = REF, rtype: str = "agent"):
    async with _client() as c:
        return await c.put("/fd/shares/everyone", headers=_hdr(uid),
                           json={"resource_type": rtype, "resource_id": ref, "on": on})


async def _members(db) -> dict[str, bool]:
    """grantee → via_all, for REF."""
    rows = await db.list_shares_for_resource("agent", REF, OWNER)
    return {r["grantee_id"]: bool(r["via_all"]) for r in rows}


async def _titles(db, uid: str) -> list[str]:
    return [n["title"] for n in await db.list_notifications(uid)]


async def _add_account(db, uid: str, metadata: dict) -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at,"
        " metadata) VALUES (?, ?, 'h', ?, 'user', '2026-01-02T00:00:00Z', '2026-01-02T00:00:00Z', ?)",
        (uid, f"{uid}@x.co", uid, json.dumps(metadata)))
    await db._db.commit()


# ── the switch ────────────────────────────────────────────────────────────


class TestSwitch:
    async def test_on_shares_with_everyone_but_the_owner(self, deck, refreshes):
        await _add_account(deck.db, "u-served", {"serving": {"agent": "a", "manager": OWNER}})
        await _add_account(deck.db, "u-local", {"local": True})
        r = await _switch(True)
        assert r.status_code == 200, r.text
        assert r.json() == {"ok": True, "everyone": True, "added": 3}
        assert await _members(deck.db) == {uid: True for uid in EVERYONE_ELSE}
        for uid in EVERYONE_ELSE:
            assert await deck.db.is_agent_member(REF, OWNER, uid)
            assert await _titles(deck.db, uid) == [SHARED_TITLE]
            share = await deck.db.get_share("agent", REF, OWNER, uid)
            assert share["permission"] == "view"
        for uid in ("u-served", "u-local", OWNER):
            assert not await deck.db.is_agent_member(REF, OWNER, uid)
            assert await _titles(deck.db, uid) == []
        assert refreshes == [REF]  # once for all three
        assert await deck.db.agent_ever_shared(REF, OWNER)
        # The process instance id is pinned, as for a share made by hand.
        assert base.server._load_process_registry()["helper"]["instance_id"] == REF.rsplit(":", 1)[1]

    async def test_on_again_adds_nobody_twice(self, deck, refreshes):
        await _switch(True)
        r = await _switch(True)
        assert r.json() == {"ok": True, "everyone": True, "added": 0}
        assert await _titles(deck.db, MEMBER) == [SHARED_TITLE]

    async def test_off_removes_only_what_it_added(self, deck, refreshes, closed):
        await deck.db.create_share("agent", REF, OWNER, MEMBER, "view")  # by hand
        await _switch(True)
        assert await _members(deck.db) == {MEMBER: False, OTHER: True, ADMIN: True}
        refreshes.clear()
        r = await _switch(False)
        assert r.status_code == 200, r.text
        assert r.json() == {"ok": True, "everyone": False, "removed": 2}
        assert await _members(deck.db) == {MEMBER: False}
        assert sorted(closed) == sorted([(REF, OTHER, 4403, "Access removed"),
                                         (REF, ADMIN, 4403, "Access removed")])
        assert refreshes == [REF]  # once for both
        assert await _titles(deck.db, OTHER) == [STOPPED_TITLE, SHARED_TITLE]
        assert await _titles(deck.db, MEMBER) == []  # had it by hand, never told
        assert not await deck.db.agent_shared_with_everyone(REF, OWNER)

    async def test_off_drops_the_removed_peoples_google_and_packs(self, deck, refreshes, closed):
        await _switch(True)
        await speaker_grants.set_google_optin(deck.db, OTHER, REF, OWNER, True)
        await _switch(False)
        assert not await speaker_grants.google_opted_in(deck.db, OTHER, REF, OWNER)

    async def test_a_hand_share_after_the_switch_survives_it(self, deck, refreshes, closed):
        await _switch(True)
        async with _client() as c:
            r = await c.post("/fd/shares", headers=_hdr(OWNER), json={
                "resource_type": "agent", "resource_id": REF, "grantee_id": OTHER})
        assert r.status_code == 200, r.text
        assert (await _members(deck.db))[OTHER] is False
        await _switch(False)
        assert await _members(deck.db) == {OTHER: False}

    async def test_a_removed_person_stays_removed_until_the_switch_goes_round(
            self, deck, refreshes, closed):
        db = deck.db
        db.add_user_created_listener(agent_share_all.on_user_created)
        await _switch(True)
        async with _client() as c:
            r = await c.delete("/fd/shares", headers=_hdr(OWNER), params={
                "resource_type": "agent", "resource_id": REF, "grantee_id": OTHER})
        assert r.json() == {"ok": True}
        await db.create_user("new@example.com", "h", "Jane Doe")
        assert OTHER not in await _members(db)
        await _switch(False)
        await _switch(True)
        assert OTHER in await _members(db)

    @pytest.mark.parametrize("uid,ref,rtype,on,status,detail", [
        (MEMBER, REF, "agent", True, 404, "Resource not found or not yours"),
        (MEMBER, REF, "agent", False, 404, "Resource not found or not yours"),
        (OWNER, REF, "vfs", True, 400, "Only an agent can be shared with everyone"),
        (OWNER, _ref("notoken", "3333333333333333"), "agent", True, 400,
         "This agent has no access token; respawn it to share it"),
        (OWNER, _ref("orphan", "2222222222222222"), "agent", True, 400,
         "Unowned agents can't be shared"),
        (OWNER, _ref("helper", "aaaaaaaaaaaaaaaa"), "agent", True, 404,
         "Resource not found or not yours"),
    ])
    async def test_refusals(self, deck, refreshes, uid, ref, rtype, on, status, detail):
        r = await _switch(on, uid, ref, rtype)
        assert r.status_code == status, r.text
        assert r.json()["detail"] == detail
        assert await deck.db.list_shares_for_grantee(OTHER, "agent") == []
        assert not await deck.db.agent_shared_with_everyone(ref, OWNER)

    async def test_sharing_off_refuses(self, deck, monkeypatch):
        monkeypatch.setattr(sharing, "SHARING_ENABLED", False)
        r = await _switch(True)
        assert r.status_code == 400
        assert await _members(deck.db) == {}

    async def test_off_works_on_an_agent_that_can_no_longer_be_shared(
            self, deck, refreshes, closed):
        await _switch(True)
        registry = base.server._load_process_registry()
        registry["helper"]["web_auth"] = ""  # lost its token
        base.server.PROCESS_REGISTRY_FILE.write_text(json.dumps(registry))
        r = await _switch(False)
        assert r.status_code == 200, r.text
        assert await _members(deck.db) == {}


# ── new accounts ──────────────────────────────────────────────────────────


class TestNewAccounts:
    @pytest.fixture(autouse=True)
    def _listening(self, deck):
        deck.db.add_user_created_listener(agent_share_all.on_user_created)

    async def test_an_account_made_later_is_a_member_at_once(self, deck, refreshes):
        await _switch(True)
        refreshes.clear()
        async with _client() as c:
            r = await c.post("/fd/admin/users", headers=_hdr(ADMIN), json={
                "email": "jane.doe@example.com", "password": "secret-1", "display_name": "Jane Doe"})
        assert r.status_code == 201, r.text
        uid = r.json()["user"]["id"]
        assert await deck.db.is_agent_member(REF, OWNER, uid)
        assert (await _members(deck.db))[uid] is True
        assert await _titles(deck.db, uid) == [SHARED_TITLE]
        assert refreshes == []  # batched, not yet
        await deck.db.create_user("john.roe@example.com", "h", "John Roe")
        assert list(agent_share_all._PENDING) == [REF]  # one batch for both
        await agent_share_all.flush()
        assert refreshes == [REF]
        assert agent_share_all._PENDING == {}

    async def test_served_and_local_accounts_are_not_members(self, deck, refreshes):
        await _switch(True)
        served = await deck.db.create_user(
            "served@example.com", "h", "Served", metadata={"serving": {"agent": "a", "manager": OWNER}})
        local = await deck.db.create_user("local@example.com", "h", "Local", metadata={"local": True})
        for user in (served, local):
            assert not await deck.db.is_agent_member(REF, OWNER, user["id"])
            assert await _titles(deck.db, user["id"]) == []

    async def test_the_owner_of_a_switch_is_never_their_own_member(self, deck, refreshes):
        await _switch(True)
        joined = await deck.db._transaction(
            lambda conn: deck.db._join_everyone_shares(conn, OWNER, {}, "2026-01-03T00:00:00Z"))
        assert joined == []
        assert OWNER not in await _members(deck.db)

    async def test_a_removed_agent_takes_its_switch_along(self, deck, refreshes, closed):
        await _switch(True)
        async with _client() as c:
            r = await c.delete("/fd/processes/helper", headers=_hdr(OWNER))
        assert r.status_code == 200, r.text
        assert not await deck.db.agent_shared_with_everyone(REF, OWNER)
        user = await deck.db.create_user("later@example.com", "h", "Later")
        assert await deck.db.list_shares_for_grantee(user["id"], "agent") == []

    async def test_no_bell_while_sharing_is_off(self, deck, refreshes, monkeypatch):
        await _switch(True)
        monkeypatch.setattr(sharing, "SHARING_ENABLED", False)
        user = await deck.db.create_user("quiet@example.com", "h", "Quiet")
        assert await _titles(deck.db, user["id"]) == []
        assert agent_share_all._PENDING == {}

    async def test_an_agent_that_changed_hands_tells_nobody(self, deck, refreshes):
        await _switch(True)
        registry = base.server._load_process_registry()
        registry["helper"]["owner"] = OTHER
        base.server.PROCESS_REGISTRY_FILE.write_text(json.dumps(registry))
        user = await deck.db.create_user("after@example.com", "h", "After")
        assert await _titles(deck.db, user["id"]) == []
        # Its row gives no access: membership is checked against the current owner.
        assert not await sharing.member_check(deck.db, REF, OTHER, user["id"], max_age=0)

    async def test_many_accounts_made_at_once_all_join(self, deck, refreshes):
        # A burst of sign-ups, with the listener writing bells in between:
        # every account is made, and every one is a member with its bell.
        await _switch(True)
        made = await asyncio.gather(
            *(deck.db.create_user(f"user{i}@example.com", "h", f"User {i}") for i in range(100)),
            return_exceptions=True)
        errors = [m for m in made if isinstance(m, BaseException)]
        assert errors == []
        members = await _members(deck.db)
        for user in made:
            assert members.get(user["id"]) is True, user["email"]
            assert await _titles(deck.db, user["id"]) == [SHARED_TITLE]

    async def test_a_failed_account_leaves_nothing_behind(self, deck, refreshes):
        await _switch(True)
        heard: list = []

        async def listener(db, user, everyone):
            heard.append(user["email"])

        deck.db.add_user_created_listener(listener)
        await deck.db._db.execute(
            "CREATE TRIGGER no_shares BEFORE INSERT ON resource_shares"
            " BEGIN SELECT RAISE(ABORT, 'no shares today'); END")
        await deck.db._db.commit()
        # Another coroutine's write, made but not yet committed on the shared connection.
        await deck.db._db.execute(
            "INSERT INTO system_settings (key, value, updated_at) VALUES ('k', 'v', 't')")
        with pytest.raises(sqlite3.IntegrityError):
            await deck.db.create_user("gone@example.com", "h", "Gone")
        assert await deck.db.get_user_by_email("gone@example.com") is None
        assert heard == []
        # Only the failed account's own statements were undone.
        rows = await deck.db._db.execute_fetchall("SELECT value FROM system_settings WHERE key = 'k'")
        assert [r[0] for r in rows] == ["v"]
        await deck.db._db.execute("DROP TRIGGER no_shares")
        await deck.db._db.commit()
        user = await deck.db.create_user("gone@example.com", "h", "Gone")
        assert (await _members(deck.db))[user["id"]] is True
        assert heard == ["gone@example.com"]

    async def test_a_failing_listener_never_fails_the_account(self, deck):
        async def broken(db, user, everyone):
            raise RuntimeError("boom")

        deck.db.add_user_created_listener(broken)
        user = await deck.db.create_user("fine@example.com", "h", "Fine")
        assert await deck.db.get_user_by_id(user["id"])


# ── what the owner sees ───────────────────────────────────────────────────


class TestOwnerViews:
    async def test_share_list_carries_the_switch_and_the_marks(self, deck, refreshes):
        await deck.db.create_share("agent", REF, OWNER, MEMBER, "view")
        await _switch(True)
        await speaker_grants.set_google_optin(deck.db, OTHER, REF, OWNER, True)
        await speaker_grants.set_google_optin(deck.db, ADMIN, REF, MEMBER, True)  # not the owner's
        async with _client() as c:
            r = await c.get("/fd/shares", headers=_hdr(OWNER),
                            params={"resource_type": "agent", "resource_id": REF})
        body = r.json()
        assert body["everyone"] is True
        rows = {s["grantee_id"]: (s["via_all"], s["google_enabled"]) for s in body["shares"]}
        assert rows == {MEMBER: (False, False), OTHER: (True, True), ADMIN: (True, False)}

    async def test_share_list_without_the_switch(self, deck):
        await deck.db.create_share("agent", REF, OWNER, MEMBER, "view")
        async with _client() as c:
            r = await c.get("/fd/shares", headers=_hdr(OWNER),
                            params={"resource_type": "agent", "resource_id": REF})
        assert r.json()["everyone"] is False
        assert r.json()["shares"][0]["via_all"] is False

    async def test_other_types_keep_their_shape(self, deck, monkeypatch):
        from captain_claw.flight_deck import share_routes

        async def mine(db, user_id, rtype, rid):
            return True

        monkeypatch.setattr(share_routes, "owns_resource", mine)
        await deck.db.create_share("vfs", "notes", OWNER, MEMBER, "edit")
        async with _client() as c:
            r = await c.get("/fd/shares", headers=_hdr(OWNER),
                            params={"resource_type": "vfs", "resource_id": "notes"})
        assert r.json() == {"shares": [{"grantee_id": MEMBER, "grantee_email": f"{MEMBER}@x.co",
                                        "grantee_name": "Mia Member", "permission": "edit"}]}

    async def test_shared_agents_marks_everyone_and_counts_google_once(
            self, deck, refreshes, monkeypatch):
        await _switch(True)
        await speaker_grants.set_google_optin(deck.db, OTHER, REF, OWNER, True)
        reads: list = []
        real = deck.db.get_setting_values

        async def counting(key):
            reads.append(key)
            return await real(key)

        monkeypatch.setattr(deck.db, "get_setting_values", counting)
        async with _client() as c:
            r = await c.get("/fd/shared-agents", headers=_hdr(OWNER))
        assert r.json()["mine"] == {REF: {"members": 3, "google": 1, "everyone": True}}
        assert reads == [speaker_grants.google_optin_key(REF)]
