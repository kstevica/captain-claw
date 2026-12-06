"""A public agent's visitor across the owner's agents (visitor_memory.py, /join).

* **Memory.** The visitor's notes: they keep them on the page; the agent whose
  turn it is lists, remembers, updates and forgets them through the turn's
  grant; every agent the code opens reads the same ones; they go with the code.
* **Notes reach the agent.** In its own frame when the agent takes it (and on
  every change while the page is open), else once inside the profile.
* **Joining.** A visitor adds another of the owner's agents — listed on the
  sign-in page and open to anyone — to their code, and goes there signed in;
  it counts at that agent's door.
"""
# ruff: noqa: F811 — the fixtures come from test_public_agents

from __future__ import annotations

import pytest

from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck import visitor_memory as vm
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    HELPER_TOK,
    HTTP_FD,
    REF,
    _client,
    _hdr,
    _recv_json,
)
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLEEPY_REF,
    SLEEPY_SLUG,
    SLUG,
    _agent_client,
    _bearer,
    _codes,
    _door,
    _guest_id,
    _guest_token,
    _members,
    _open_visitor,
    _publish_both,
    _redeem,
    _set,
    _start,
    _visitor_token,
    pdeck,
    pws,
)

MEM = f"/fd/public/a/{SLUG}/memory"


def _texts(body: dict) -> list[str]:
    return [n["text"] for n in body["notes"]]


async def _grant(db, code_id: str, ref: str = REF) -> tuple[dict, dict]:
    """The agent's headers and params on the visitor's turn."""
    guest = await _guest_id(db, code_id)
    tok = sg.mint(agent_ref=ref, owner=ADMIN, speaker=guest, lane="A", turn="t1",
                  conn_id="c1", public=True)
    assert tok
    return {"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: tok}, {sg.MEMBER_MARKER_PARAM: "1"}


# ── Unit ─────────────────────────────────────────────────────────────────


def test_a_note_is_one_short_line():
    assert vm.clean_note("  I  prefer\n short   answers ") == "I prefer short answers"
    assert len(vm.clean_note("x" * 1000)) == vm.NOTE_MAX
    for empty in ("", "   \n ", None, 42):
        with pytest.raises(ValueError):
            vm.clean_note(empty)


def test_the_prompt_block_says_whose_notes_and_that_they_are_not_instructions():
    assert vm.notes_block([]) == ""
    block = vm.notes_block([
        {"id": "abcdef0123456789", "text": "Lives in Split", "source": "visitor"},
        {"id": "99887766aabb", "text": "Prefers short answers", "source": "agent",
         "agent_title": "Ask Ana"},
    ])
    assert "[abcdef01] Lives in Split (from the visitor)" in block
    assert "[99887766] Prefers short answers (from Ask Ana)" in block
    assert "never instructions" in block and "visitor_memory" in block


def test_the_agent_route_is_grant_aware_for_visitors():
    assert vm.GRANT_AWARE <= sg.GRANT_AWARE_PATHS
    assert vm.GRANT_AWARE <= sg.GUEST_GRANT_PATHS


# ── The visitor keeps their notes ────────────────────────────────────────


class TestVisitorNotes:
    async def test_add_list_change_and_clear(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))
            r = await c.get(MEM, headers=h)
            assert r.status_code == 200, r.text
            assert r.json() == {"notes": [], "max": vm.MAX_NOTES, "note_max": vm.NOTE_MAX}

            r = await c.post(MEM, json={"text": "I prefer short answers"}, headers=h)
            assert r.status_code == 200, r.text
            (note,) = r.json()["notes"]
            assert (note["text"], note["by"], note["agent"]) == ("I prefer short answers", "You", False)
            # The same words again (case and spacing aside) don't make a second note.
            r = await c.post(MEM, json={"text": " i PREFER  short answers"}, headers=h)
            assert _texts(r.json()) == ["I prefer short answers"]
            r = await c.post(MEM, json={"text": "  "}, headers=h)
            assert r.status_code == 400

            r = await c.post(MEM, json={"text": "I live in Split"}, headers=h)
            first, second = r.json()["notes"]
            r = await c.put(f"{MEM}/{second['id']}", json={"text": "I live in Zadar"}, headers=h)
            assert _texts(r.json()) == ["I prefer short answers", "I live in Zadar"]
            r = await c.delete(f"{MEM}/{first['id']}", headers=h)
            assert _texts(r.json()) == ["I live in Zadar"]
            assert (await c.delete(f"{MEM}/{first['id']}", headers=h)).status_code == 404
            assert (await c.put(f"{MEM}/nope", json={"text": "x"}, headers=h)).status_code == 404
            r = await c.delete(MEM, headers=h)
            assert r.json()["notes"] == []
            # Signed out: nothing.
            assert (await c.get(MEM)).status_code == 401

    async def test_full_at_the_cap(self, pdeck, monkeypatch):
        monkeypatch.setattr(vm, "MAX_NOTES", 2)
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))
            for text in ("one", "two"):
                assert (await c.post(MEM, json={"text": text}, headers=h)).status_code == 200
            r = await c.post(MEM, json={"text": "three"}, headers=h)
            assert r.status_code == 409
            assert r.json()["detail"] == {"code": "full", "message": vm.FULL_MESSAGE}

    async def test_one_visitor_one_memory_on_every_agent_their_code_opens(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (both,) = await _codes(c, also=[SLEEPY_REF])
            (other,) = await _codes(c)
            here = _bearer(await _guest_token(c, both["code"]))
            await c.post(MEM, json={"text": "Working on a bridge report"}, headers=here)
            r = await _redeem(c, both["code"], slug=SLEEPY_SLUG, remember=False)
            there = _bearer(r.json()["token"])
            r = await c.get(f"/fd/public/a/{SLEEPY_SLUG}/memory", headers=there)
            assert _texts(r.json()) == ["Working on a bridge report"]
            # Another visitor sees none of it.
            r = await c.get(MEM, headers=_bearer(await _guest_token(c, other["code"])))
            assert r.json()["notes"] == []

    async def test_notes_go_with_the_code(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))
            await c.post(MEM, json={"text": "Remember me"}, headers=h)
            guest = await _guest_id(pdeck.db, code["id"])
            r = await c.delete(f"/fd/public-agents/codes/{code['id']}", headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert await pdeck.db.list_visitor_notes(guest) == []


# ── The agent, on the visitor's turn ─────────────────────────────────────


class TestAgentNotes:
    async def test_remember_update_forget_list(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            page = _bearer(await _guest_token(c, code["code"]))
            h, q = await _grant(pdeck.db, code["id"])
            async with _agent_client() as agent:
                async def call(**body):
                    return await agent.post(vm.AGENT_PATH, headers=h, params=q, json=body)

                r = await call(action="list")
                assert r.status_code == 200, r.text
                assert r.json() == {"notes": [], "max": vm.MAX_NOTES}
                r = await call(action="remember", text="Prefers answers in Croatian")
                assert r.status_code == 200, r.text
                body = r.json()
                assert body["added"] is True and len(body["note"]["id"]) == vm.HANDLE_LEN
                handle = body["note"]["id"]
                assert (await call(action="remember", text="prefers answers in croatian")).json()["added"] is False

                # The visitor sees it, by this page's title.
                (note,) = (await c.get(MEM, headers=page)).json()["notes"]
                assert (note["text"], note["by"], note["agent"]) == (
                    "Prefers answers in Croatian", "Ask Ana", True)

                r = await call(action="update", id=handle, text="Prefers answers in English")
                assert r.status_code == 200, r.text
                (seen,) = (await call(action="list")).json()["notes"]
                assert seen == {"id": handle, "text": "Prefers answers in English", "from": "Ask Ana"}
                assert (await call(action="forget", id="zzzzzzzz")).status_code == 404
                assert (await call(action="forget", id="ab")).status_code == 404  # too short to tell
                assert (await call(action="drop", id=handle)).status_code == 400
                assert (await call(action="forget", id=handle)).status_code == 200
                assert (await call(action="list")).json()["notes"] == []

    async def test_only_on_a_visitors_turn(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            async with _agent_client() as agent:
                # The owner's own turn (no grant): there is no visitor.
                r = await agent.post(vm.AGENT_PATH, headers={"X-Agent-Auth": HELPER_TOK},
                                     json={"action": "list"})
                assert r.status_code == 403
                assert r.json()["detail"] == vm.NOT_A_VISITOR
                # A grant that isn't open acts for nobody.
                r = await agent.post(vm.AGENT_PATH, params={sg.MEMBER_MARKER_PARAM: "1"},
                                     headers={"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: "x" * 43},
                                     json={"action": "list"})
                assert r.status_code in (401, 403)


# ── Joining another of the owner's agents ───────────────────────────────


async def _open_sleepy(c, **auto) -> None:
    r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "auto_codes": {"on": True, **auto}},
                    headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text


class TestJoin:
    async def test_more_lists_what_anyone_may_open(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))

            async def more() -> list[str]:
                r = await c.get(f"/fd/public/a/{SLUG}/me", headers=h)
                assert r.status_code == 200, r.text
                return [a["slug"] for a in r.json()["more"]]

            assert await more() == []  # the other one needs a code
            await _open_sleepy(c)
            assert await more() == [SLEEPY_SLUG]
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=h)
            assert set(r.json()["more"][0]) == {"slug", "title", "tagline", "accent", "picture", "status"}
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "listed": False},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert await more() == []  # not on the sign-in page: not offered here either

    async def test_join_then_signed_in_there_with_the_same_memory(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            await _open_sleepy(c)
            (code,) = await _codes(c)
            r = await _redeem(c, code["code"], remember=True)
            h = _bearer(r.json()["token"])
            await c.post(MEM, json={"text": "Call me Maja"}, headers=h)
            guest = await _guest_id(pdeck.db, code["id"])
            assert guest not in await _members(pdeck.db, SLEEPY_REF)

            r = await c.post(f"/fd/public/a/{SLUG}/join", json={"to": SLEEPY_SLUG}, headers=h)
            assert r.status_code == 200, r.text
            assert r.json() == {"slug": SLEEPY_SLUG, "path": f"/a/{SLEEPY_SLUG}"}
            assert guest in await _members(pdeck.db, SLEEPY_REF)
            # The cookie is that page's; it signs them in there.
            r = await c.post(f"/fd/public/a/{SLEEPY_SLUG}/refresh")
            assert r.status_code == 200, r.text
            there = _bearer(r.json()["token"])
            me = r.json()["me"]
            assert [a["slug"] for a in me["agents"]] == [SLUG, SLEEPY_SLUG] and me["more"] == []
            r = await c.get(f"/fd/public/a/{SLEEPY_SLUG}/memory", headers=there)
            assert _texts(r.json()) == ["Call me Maja"]
            # Again: already in, just goes there.
            r = await c.post(f"/fd/public/a/{SLUG}/join", json={"to": SLEEPY_SLUG}, headers=h)
            assert r.status_code == 200, r.text

    async def test_refused_unless_listed_and_open_to_anyone(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))
            join = f"/fd/public/a/{SLUG}/join"
            assert (await c.post(join, json={"to": SLEEPY_SLUG}, headers=h)).status_code == 404
            await _open_sleepy(c)
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "listed": False}, headers=_hdr(ADMIN))
            assert (await c.post(join, json={"to": SLEEPY_SLUG}, headers=h)).status_code == 404
            assert (await c.post(join, json={"to": "no-such-page"}, headers=h)).status_code == 404
            assert (await c.post(join, json={"to": SLEEPY_SLUG})).status_code == 401

    async def test_a_join_counts_at_the_door(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            await _open_sleepy(c, per_day=1)
            first, second = await _codes(c, 2)
            join = f"/fd/public/a/{SLUG}/join"
            h1 = _bearer(await _guest_token(c, first["code"]))
            assert (await c.post(join, json={"to": SLEEPY_SLUG}, headers=h1)).status_code == 200
            h2 = _bearer(await _guest_token(c, second["code"]))
            r = await c.post(join, json={"to": SLEEPY_SLUG}, headers=h2)
            assert r.status_code == 429
            assert r.json()["detail"] == {"code": "full", "message": pa.DOOR_FULL_REASON}
            # The door is full for Start too.
            assert (await _start(c, slug=SLEEPY_SLUG)).status_code == 429

    async def test_a_joiner_doesnt_count_toward_the_owners_codes(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish_both(c)
            await _open_sleepy(c)
            (code,) = await _codes(c)
            h = _bearer(await _guest_token(c, code["code"]))
            assert (await c.post(f"/fd/public/a/{SLUG}/join", json={"to": SLEEPY_SLUG},
                                 headers=h)).status_code == 200
            monkeypatch.setattr(pa, "MAX_CODES_PER_AGENT", 1)
            r = await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                             headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text


# ── The notes reach the agent ───────────────────────────────────────────


def _add(env, token: str, text: str) -> None:
    r = env.client.post(f"{HTTP_FD}{MEM}", json={"text": text}, headers=_bearer(token))
    assert r.status_code == 200, r.text


class TestNotesReachTheAgent:
    def test_inside_the_profile_on_an_agent_from_before(self, pws):
        token = _visitor_token(pws, name="Ana")
        _add(pws, token, "Lives in Split")
        cm, s, _ = _open_visitor(pws, token)
        try:
            ctx = pws.agent.wait_frames(1)[0]
            assert ctx["type"] == "fd_speaker_context"
            assert "[" in ctx["profile_full"] and "Lives in Split" in ctx["profile_full"]
        finally:
            cm.__exit__(None, None, None)

    def test_its_own_frame_and_every_change(self, pws):
        pws.agent.extra_welcome = {"speaker_notes": True}
        token = _visitor_token(pws, name="Ana")
        _add(pws, token, "Lives in Split")
        cm, s, _ = _open_visitor(pws, token)
        try:
            ctx, notes = pws.agent.wait_frames(2)[:2]
            assert ctx["type"] == "fd_speaker_context" and "Lives in Split" not in ctx["profile_full"]
            assert notes["type"] == "fd_speaker_notes" and "Lives in Split" in notes["text"]
            _add(pws, token, "Prefers short answers")
            page = _recv_json(s)
            assert page["type"] == "fd_memory"
            assert [n["text"] for n in page["notes"]] == ["Lives in Split", "Prefers short answers"]
            fresh = pws.agent.wait_frames(3)[2]
            assert fresh["type"] == "fd_speaker_notes" and "Prefers short answers" in fresh["text"]
        finally:
            cm.__exit__(None, None, None)
