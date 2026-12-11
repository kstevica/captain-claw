# ruff: noqa: F811 — `pdeck`, `deck` and `agent` are fixtures imported from other tests
"""Creators mode, C1 (docs/public-agents-creators-plan.md): who may publish.

Pinned here (C1, then C2, C3, C6, C4 and C5 at the end):

* who is a creator: the deck's ``creators_mode`` (off / all / selected), the
  per-user mark, admins always, a page's guest never; who is trusted;
* the owner's routes: a person who isn't a creator gets 403 on publishing and
  on making codes, but can still read their page and take it down; the
  sharing list says whether they may;
* a person approved from the waitlist as a creator publishes; "new users are
  creators" marks accounts made from now on;
* the plan's ``max_public_agents`` (an admin's override too), never for admins;
* addresses kept for the deck: its words, its name and an admin's list, for
  creators who aren't admins;
* held pages: someone who stops being a creator has their pages paused by
  the deck (visitors see "paused"; the owner's switch can't open it), and
  released when they are one again;
* a creator's page names them and the deck; the sign-in page lists admins'
  agents only;
* trust: an untrusted creator's app frame keeps windows it opens sandboxed,
  and the agent can't work in their visitors' Chrome.
* replies at once per creator (C2): publishing tells the visitor line whose
  agent it is and their plan's number; one agent's own limit can't pass it;
  plan, override and role changes reach the line; the admin sees each
  creator's replies in the line.
* who pays for visitors (C3): a creator's visitors spend from their plan's
  visitor pot, never the creator's own allowance (the spend ledger's floor
  leaves them out too); a spent pot stops their visitors and tells the
  creator once; it doesn't bind admins or a creator on their own keys; the
  deck breaker stops every non-admin creator's pages on the deck's keys,
  tells the admins once, and clears at midnight UTC.
* suspended creators (C6): an admin's suspension, with a reason, holds every
  page of theirs and refuses publishing and new codes in any creators mode;
  the creator reads the reason in their panel and on their Line; lifting
  opens the pages again, unless they're no longer a creator; admins can't be
  suspended, and only admins suspend.
* taking a page down (C6): an admin making someone else's page private takes
  it down with a reason the owner reads; the owner can't publish it again
  until an admin allows it; an admin's own page made private isn't taken down.
* reports (C6): a visitor reports a page to the admins (not its owner); a
  copy of their conversation goes only when they ticked the box, and only
  one of their own; each admin gets a Needs-you item that closing the report
  answers; closing deletes the copy; five a day per visitor.
* the Creators page (C6): each creator (not admins) with their pages against
  their plan, visitors and their tokens today, replies now, what their
  agents spent in the last seven days, open reports, trust and suspension;
  admins mark a creator trusted there.
* the audit log (C6): publishing, unpublishing, pausing and page edits (each
  field before and after; nothing for a change that changes nothing), take
  downs and suspensions with their reasons, trust, creator marks and limits
  from Users, accounts that start as creators and how they came, the deck's
  creators settings and the visitor line; admins only, by person, page and
  kind, paged; no visitor's report or conversation in it; a log that can't
  be written never stops the change; removed accounts by id only; old
  entries pruned.
* Studio (C4): who works in it — creators who aren't admins while the mode
  is on, and those who were (suspended, or with pages still); never admins
  or a page's guest — said at sign-in with whether the deck lets them open
  the full Captain (off until an admin turns it on, and audited); their
  agents, public first, with each page's state, visitors who wrote today and
  replies running, never someone else's agents or a run's workers; their use
  against their plan; the models a new agent may run on, never a key.
* creator pages (C5): a handle is one creator's, kept for the deck's words
  (admins aside), changed a few times a month, and held for its creator for
  30 days once let go (its address leading to the new one); the page shows
  their name, bio and picture and only their listed agents open now, nothing
  of their account; no page for a suspended creator or with the mode off;
  its shell wears their name and picture; each page's "Made by" leads there;
  the sign-in page shows admins' agents and the creators' an admin featured
  (while listed; featuring ends with the page; audited; the owner told); a
  visitor moves between one creator's agents with one code.
* measure (C8): each step of the creators' funnel is noted once, for people
  who aren't admins or a page's guest — becoming a creator (every way an
  account comes, an admin's mark, no longer an admin; not a creator from
  before who an admin changes), Studio, New public agent (the only step the
  page reports), a page made public, the 1st and 10th visitor message, back
  another day; never in the way; the admin's card counts the people who
  became creators in the period and the median time to publish against 5
  minutes. What visitors cost is read apart from the agents' calls (a
  member's turns stay the owner's; a speaker whose account is gone is a
  visitor), per agent in Studio and per creator on the Creators page.

The deck is ``test_public_agents``' (the admin's helper agent, OWNER's sleepy
agent, both on a real FlightDeckDB).
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import httpx
import pytest

from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import creator_terms, creators, usage_quota
from captain_claw.flight_deck import public_agent_routes as par
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import visitor_browsers as vb
from captain_claw.flight_deck.auth import hash_password
from test_flight_deck.test_agent_apps import _make, agent, deck  # noqa: F401
from test_flight_deck.test_agent_sharing import ADMIN, MEMBER, OTHER, OWNER, REF, _client, _hdr
from test_flight_deck.test_public_activity import _add, _sessions_db, _u
from test_flight_deck.test_public_agents import (  # noqa: F401
    SLEEPY_REF,
    SLUG,
    _bearer,
    _codes,
    _guest_id,
    _publish,
    _redeem,
    pdeck,
)
from test_flight_deck.test_public_owner import _store

SLEEPY = "sleepy"


@pytest.fixture(autouse=True)
def _terms_accepted(request, monkeypatch):
    """Tests from before C7 publish as a creator who accepted the deck's
    terms; C7's own tests ask for ``terms_gate`` and meet the real one."""
    if "terms_gate" in request.fixturenames:
        return

    async def _accepted(db, user, terms=None) -> int:
        return 0

    monkeypatch.setattr(creator_terms, "needed", _accepted)


@pytest.fixture
def terms_gate():
    """The deck's terms for creators, as they bind (C7)."""


@pytest.fixture(autouse=True)
def _fresh_line():
    """The visitor line is one per process: each test starts with a new one."""
    from captain_claw.flight_deck import public_line as pl

    pl.reset()
    usage_quota._POT_TOLD.clear()
    usage_quota._BREAKER_TOLD["day"] = ""
    yield
    pl.reset()


async def _mode(c: httpx.AsyncClient, mode: str, **more) -> dict:
    r = await c.put("/fd/admin/config", json={"creators_mode": mode, **more}, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


async def _mark(c: httpx.AsyncClient, uid: str = OWNER, **fields) -> None:
    r = await c.put(f"/fd/admin/users/{uid}", json=fields, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text


async def _owner_publish(c: httpx.AsyncClient, **kw) -> httpx.Response:
    return await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": True, **kw},
                       headers=_hdr(OWNER))


async def _owner_state(c: httpx.AsyncClient) -> dict:
    r = await c.get("/fd/public-agents", params={"ref": SLEEPY_REF}, headers=_hdr(OWNER))
    assert r.status_code == 200, r.text
    return r.json()


# ── Unit ─────────────────────────────────────────────────────────────────


class TestWho:
    def test_modes(self):
        plain = {"role": "user", "metadata": "{}"}
        marked = {"role": "user", "metadata": json.dumps({"creator": True})}
        admin = {"role": "admin", "metadata": "{}"}
        assert [creators.is_creator(plain, {"creators_mode": m}) for m in creators.MODES] == [False, True, False]
        assert [creators.is_creator(marked, {"creators_mode": m}) for m in creators.MODES] == [False, True, True]
        assert all(creators.is_creator(admin, {"creators_mode": m}) for m in creators.MODES)
        assert not creators.is_creator(None, {"creators_mode": "all"})
        assert creators.is_creator(plain, {}) is False  # no mode picked: admins only

    def test_a_guest_never(self):
        guest = {"role": "user", "metadata": json.dumps(
            {"public": {"ref": REF}, "creator": True, "creator_trusted": True})}
        assert not creators.is_creator(guest, {"creators_mode": "all"})
        assert not creators.is_trusted(guest)

    def test_trusted(self):
        assert creators.is_trusted({"role": "admin"})
        assert creators.is_trusted({"role": "user", "metadata": json.dumps({"creator_trusted": True})})
        assert not creators.is_trusted({"role": "user", "metadata": json.dumps({"creator": True})})
        assert not creators.is_trusted(None)

    def test_mode_must_be_known(self):
        assert creators.clean_mode("selected") == "selected"
        with pytest.raises(ValueError):
            creators.clean_mode("everyone")


class TestAddresses:
    CFG = {"instance_name": "Acme Deck", "creators_reserved": "bigco, ask-bigco"}

    def test_refused(self):
        refused = creators.refused_slug
        for slug in ("support", "support-bot", "my-admin", "official-help", "captain", "help",
                     "root", "acme-deck", "the-acme-deck-bot", "bigco", "ask-bigco", "x-ask-bigco-y"):
            assert refused(slug, self.CFG), slug
        for slug in ("homework-help", "helpdesk", "teams", "acme", "deck-builder", "ask", "", "bigcorp"):
            assert not refused(slug, self.CFG), slug

    def test_suggested_addresses_drop_the_kept_parts(self):
        assert creators.creator_slug("support-bot", self.CFG) == "bot"
        assert creators.creator_slug("captain", self.CFG) == "agent"
        assert creators.creator_slug("x-captain-y", self.CFG) == "x-y"
        assert creators.creator_slug("homework-help", self.CFG) == "homework-help"

    def test_an_admins_list(self):
        assert creators.clean_reserved("BigCo,  Ask BigCo\nbigco;Ünï") == "bigco, ask-bigco, n"
        assert creators.clean_reserved("") == ""
        with pytest.raises(ValueError):
            creators.clean_reserved(["x"])
        with pytest.raises(ValueError):
            creators.clean_reserved(",".join(f"w{i}" for i in range(creators.RESERVED_EXTRA_MAX + 1)))


def test_contained_frames_keep_popups_sandboxed():
    open_csp = apps.frame_headers(True)["Content-Security-Policy"]
    kept_csp = apps.frame_headers(False)["Content-Security-Policy"]
    assert "allow-popups-to-escape-sandbox" in open_csp
    assert "allow-popups-to-escape-sandbox" not in kept_csp
    assert "allow-popups" in kept_csp and "allow-scripts" in kept_csp


# ── Who may publish ──────────────────────────────────────────────────────


class TestPublishing:
    async def test_off_admins_only_and_the_owner_still_reads(self, pdeck):
        async with _client() as c:
            r = await _owner_publish(c)
            assert r.status_code == 403 and r.json()["detail"] == creators.NOT_CREATOR_DETAIL
            st = await _owner_state(c)
            assert st["public"] is None
            assert st["publishing"] == {"may": False, "admin": False, "trusted": False, "search": False,
                                        "cap": 1, "live": 0, "suspended": None, "handle": "",
                                        "terms": {"version": 1, "accepted": None, "needed": False}}
            r = await c.get("/fd/shared-agents", headers=_hdr(OWNER))
            assert r.json()["may_publish"] is False
            r = await c.get("/fd/shared-agents", headers=_hdr(ADMIN))
            assert r.json()["may_publish"] is True
            r = await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                             headers=_hdr(OWNER))
            assert r.status_code == 403

    async def test_everyone(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            r = await _owner_publish(c)
            assert r.status_code == 200, r.text
            assert r.json()["public"]["slug"] == SLEEPY
            assert r.json()["publishing"]["live"] == 1
            assert (await c.get("/fd/shared-agents", headers=_hdr(OWNER))).json()["may_publish"] is True

    async def test_selected_needs_the_mark(self, pdeck):
        async with _client() as c:
            await _mode(c, "selected")
            assert (await _owner_publish(c)).status_code == 403
            await _mark(c, creator=True)
            r = await _owner_publish(c)
            assert r.status_code == 200, r.text
            (code,) = (await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                                    headers=_hdr(OWNER))).json()["codes"]
            assert code["id"]

    async def test_waitlist_approval_makes_a_creator(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "selected")
            for email in ("one@example.com", "two@example.com"):
                await db.create_waitlist_entry(email=email, password_hash=hash_password("sixchars"),
                                               display_name=email.split("@")[0], cohort="",
                                               referrer_name="R", referrer_email="r@example.com")
            entries = {e["email"]: e for e in
                       (await c.get("/fd/admin/waitlist", headers=_hdr(ADMIN))).json()["entries"]}
            r = await c.post(f"/fd/admin/waitlist/{entries['one@example.com']['id']}/approve",
                             json={"creator": True}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["user"]["creator"] is True
            r = await c.post(f"/fd/admin/waitlist/{entries['two@example.com']['id']}/approve",
                             json={}, headers=_hdr(ADMIN))
            assert r.json()["user"]["creator"] is False
        one = await db.get_user_by_email("one@example.com")
        two = await db.get_user_by_email("two@example.com")
        assert creators.is_creator(one, {"creators_mode": "selected"})
        assert not creators.is_creator(two, {"creators_mode": "selected"})

    async def test_new_users_are_creators(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "selected", creators_new_users=True)
            await db.create_waitlist_entry(email="three@example.com", password_hash=hash_password("sixchars"),
                                           display_name="three", referrer_name="R", cohort="",
                                           referrer_email="r@example.com")
            (entry,) = (await c.get("/fd/admin/waitlist", headers=_hdr(ADMIN))).json()["entries"]
            r = await c.post(f"/fd/admin/waitlist/{entry['id']}/approve", json={}, headers=_hdr(ADMIN))
            assert r.json()["user"]["creator"] is True

    async def test_the_config_round_trip(self, pdeck):
        async with _client() as c:
            cfg = await _mode(c, "selected", creators_reserved="BigCo, Ask BigCo")
            assert cfg["creators_mode"] == "selected" and cfg["creators_reserved"] == "bigco, ask-bigco"
            assert cfg["public_agents_on"] is True
            r = await c.put("/fd/admin/config", json={"creators_mode": "everyone"}, headers=_hdr(ADMIN))
            assert r.status_code == 400
            r = await c.get("/fd/admin/config", headers=_hdr(ADMIN))
            assert r.json()["creators_mode"] == "selected"
            r = await c.put("/fd/admin/config", json={"creators_mode": "all"}, headers=_hdr(OWNER))
            assert r.status_code == 403


class TestCap:
    async def test_the_plan_caps_pages_at_once(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            await _mark(c, max_public_agents=0)
            r = await _owner_publish(c)
            assert r.status_code == 403 and "0 public pages" in r.json()["detail"]
            await _mark(c, max_public_agents=1)
            assert (await _owner_publish(c)).status_code == 200
            # Publishing again (or changing it) is the same page, not another.
            assert (await _owner_publish(c, settings={"title": "Desk"})).status_code == 200
            st = await _owner_state(c)
            assert st["publishing"]["cap"] == 1 and st["publishing"]["live"] == 1

    async def test_never_for_admins(self, pdeck):
        async with _client() as c:
            await _mark(c, ADMIN, max_public_agents=0)
            await _publish(c)
            r = await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.json()["publishing"]["cap"] is None


class TestReserved:
    async def test_a_creator_cant_pass_for_the_deck(self, pdeck):
        async with _client() as c:
            await _mode(c, "all", creators_reserved="bigco")
            for slug in ("support-desk", "bigco", "official"):
                r = await _owner_publish(c, slug=slug)
                assert r.status_code == 400 and r.json()["detail"] == creators.RESERVED_DETAIL, slug
            assert (await _owner_publish(c, slug="desk-of-sleep")).status_code == 200
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "slug": "admin-desk"},
                            headers=_hdr(OWNER))
            assert r.status_code == 400

    async def test_an_admin_may(self, pdeck):
        async with _client() as c:
            await _mode(c, "all", creators_reserved="bigco")
            st = await _publish(c, slug="support-desk")
            assert st["public"]["slug"] == "support-desk"


# ── Held pages ───────────────────────────────────────────────────────────


class TestHeld:
    async def test_a_former_creators_pages_pause_and_come_back(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            (code,) = (await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                                    headers=_hdr(OWNER))).json()["codes"]

            await _mode(c, "selected")
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["held"] == creators.HELD_NOT_CREATOR and not row["paused"]
            st = await _owner_state(c)
            assert st["public"]["held"] == creators.HELD_NOT_CREATOR
            assert st["public"]["held_text"] and st["page"]["status"] == "paused"
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["status"] == "paused"
            assert (await db.list_listed_public_agents()) == []
            # The owner's switch can't open it; they can still take it down.
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": False},
                            headers=_hdr(OWNER))
            assert r.status_code == 403
            # Turning a code off stays theirs; a new one doesn't.
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}",
                              json={"ref": SLEEPY_REF, "active": False}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}",
                              json={"ref": SLEEPY_REF, "active": True}, headers=_hdr(OWNER))
            assert r.status_code == 403

            # Marked again: released, as it was (the owner's own pause is theirs).
            await _mark(c, creator=True)
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["held"] == "" and not row["paused"]
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["status"] != "paused"

    async def test_an_admin_made_a_user_again(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mark(c, role="admin")
            assert (await _owner_publish(c)).status_code == 200
            await _mark(c, role="user")
            assert (await db.get_public_agent(SLEEPY_REF))["held"] == creators.HELD_NOT_CREATOR
            # Taking it down stays theirs.
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": False}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text

    async def test_another_reason_is_left_alone(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            await db.set_public_agent_held(SLEEPY_REF, "someone-else")
            assert await creators.sync_holds(db) == {"held": [], "released": []}
            assert (await db.get_public_agent(SLEEPY_REF))["held"] == "someone-else"

    async def test_resync_at_start_holds_what_changed_while_down(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
        await db.set_system_setting("fd:system-config", json.dumps({"creators_mode": "off"}))
        assert (await creators.resync(db))["held"] == [SLEEPY_REF]
        assert (await creators.resync(db)) == {"held": [], "released": []}


# ── What visitors see ────────────────────────────────────────────────────


class TestProvenance:
    async def test_a_creators_page_names_them_and_the_deck(self, pdeck):
        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            assert (await _owner_publish(c)).status_code == 200
            page = (await c.get(f"/fd/public/a/{SLEEPY}")).json()
            assert page["made_by"] == {"name": "Olga Owner", "deck": "Test Deck", "path": ""}
            assert page["trusted"] is False
            st = await _owner_state(c)
            assert st["page"]["made_by"] == page["made_by"]
            # An admin's page is the deck's own.
            await _publish(c)
            page = (await c.get("/fd/public/a/helper")).json()
            assert page["made_by"] is None and page["trusted"] is True

    async def test_the_sign_in_page_lists_admins_agents(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _owner_state(c))["public"]["listed"] is True
            await _publish(c)
            listed = (await c.get("/fd/public/agents")).json()["agents"]
            assert [a["slug"] for a in listed] == ["helper"]


# ── Trust ────────────────────────────────────────────────────────────────


class TestTrust:
    async def test_hands_only_for_trusted_owners(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            visitor = SimpleNamespace(row={"owner_id": OWNER})
            assert await vb.hands_allowed(visitor) is False
            await _mark(c, creator_trusted=True)
            assert await vb.hands_allowed(visitor) is True
            assert await vb.hands_allowed(SimpleNamespace(row={"owner_id": ADMIN})) is True
            assert await vb.hands_allowed(SimpleNamespace(row={"owner_id": "nobody"})) is False

    async def test_an_untrusted_owners_app_frame_is_contained(self, deck, agent):
        # In this deck the helper is OWNER's, a user the deck doesn't trust.
        async with _client() as c:
            app = (await _make(c))["app"]
            r = await c.get(apps.frame_url(app))
            assert r.status_code == 200
            assert "allow-popups-to-escape-sandbox" not in r.headers["content-security-policy"]
            await deck.db.update_user(OWNER, metadata=json.dumps({"creator_trusted": True}))
            r = await c.get(apps.frame_url(app))
            assert "allow-popups-to-escape-sandbox" in r.headers["content-security-policy"]


# ── Replies at once per creator (C2) ─────────────────────────────────────


class _Sock:
    """A visitor's socket as the line sees it (test_public_line.Conn)."""

    def __init__(self, sub: str, ref: str):
        self.sub, self.ref, self.lane, self.closed = sub, ref, "A", False

    async def send(self, frame: dict) -> None:
        pass


class TestRepliesAtOnce:
    async def test_publishing_tells_the_line_whose_agent_it_is(self, pdeck):
        from captain_claw.flight_deck import public_line as pl

        async with _client() as c:
            await _mode(c, "all")
            st = (await _owner_publish(c)).json()
            assert pl.LINE.owner_of[SLEEPY_REF] == OWNER
            assert pl.LINE.owner_caps[OWNER] == 2  # the free plan's
            assert st["line"]["owner"] == {"running": 0, "waiting": 0, "cap": 2, "plan": True}
            # The admin's agent: the deck's per_owner.
            await _publish(c)
            assert pl.LINE.owner_caps[ADMIN] is None

    async def test_one_agent_cant_have_more_than_the_plan(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            await _owner_publish(c)
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "line_limit": 3},
                            headers=_hdr(OWNER))
            assert r.status_code == 400 and r.json()["detail"] == par.REPLIES_PLAN_DETAIL.format(n=2)
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "line_limit": 2},
                            headers=_hdr(OWNER))
            assert r.status_code == 200 and r.json()["public"]["line_limit"] == 2
            # An admin isn't held to a plan.
            await _publish(c)
            r = await c.put("/fd/public-agents", json={"ref": REF, "line_limit": 40}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text

    async def test_the_plan_its_override_and_the_role_reach_the_line(self, pdeck):
        from captain_claw.flight_deck import public_line as pl
        from captain_claw.flight_deck import rate_limiter

        before = dict(rate_limiter.PLAN_LIMITS["free"])
        try:
            async with _client() as c:
                await _mode(c, "all")
                await _owner_publish(c)
                r = await c.put("/fd/admin/plans/free", json={"replies_at_once": 3}, headers=_hdr(ADMIN))
                assert r.status_code == 200, r.text
                assert pl.LINE.owner_caps[OWNER] == 3
                await _mark(c, replies_at_once=7)
                assert pl.LINE.owner_caps[OWNER] == 7
                await _mark(c, role="admin")
                assert pl.LINE.owner_caps[OWNER] is None
        finally:
            rate_limiter.PLAN_LIMITS["free"] = before

    async def test_the_admin_sees_each_creator_in_the_line(self, pdeck):
        from captain_claw.flight_deck import public_line as pl

        async with _client() as c:
            await _mode(c, "all")
            await _owner_publish(c)
            r = await c.put("/fd/public-agents/line", json={"per_owner": 4}, headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["settings"]["per_owner"] == 4
            for i in range(3):
                pl.LINE.enter(_Sock(f"guest-{i}", SLEEPY_REF), ref=SLEEPY_REF, sub=f"guest-{i}",
                              lane="A", tid=f"t-{i}", text="hello")
            line = (await c.get("/fd/public-agents/line", headers=_hdr(ADMIN))).json()
            assert line["running"] == 2 and line["waiting"] == 1
            assert line["owners"] == [{"owner": OWNER, "name": "Olga Owner", "admin": False,
                                       "running": 2, "waiting": 1, "cap": 2}]
            console = (await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))).json()
            assert console["line"]["owners"] == line["owners"]
            st = await _owner_state(c)
            assert st["line"]["owner"] == {"running": 2, "waiting": 1, "cap": 2, "plan": True}
            assert "guest-" not in json.dumps(line)


@pytest.fixture
def two_creators(tmp_path, monkeypatch):
    """Two creators' public agents on real sockets: OWNER's sleepy agent (their
    plan runs 1 reply at once) and OTHER's helper, both answered by one fake
    agent. One event loop (a portal) runs Flight Deck, the fake agent its own."""
    import anyio
    from fastapi.testclient import TestClient

    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck import server
    from captain_claw.flight_deck import speaker_grants as sg
    from captain_claw.flight_deck.auth import set_auth_db
    from captain_claw.flight_deck.db import FlightDeckDB
    from test_flight_deck.test_agent_sharing import (
        HELPER_TOK,
        HTTP_FD,
        OTHER,
        FakeAgent,
        _add_users,
        _patch_deck,
    )
    from test_flight_deck.test_public_agents import _public_env

    agent = FakeAgent(HELPER_TOK)
    prev = fd_auth._db
    try:
        with anyio.from_thread.start_blocking_portal() as portal:
            db = FlightDeckDB(tmp_path / "fd.db")
            portal.call(db.init)
            set_auth_db(db)
            portal.call(_add_users, db)
            env = _patch_deck(tmp_path, monkeypatch, agent.port)
            _public_env(tmp_path, monkeypatch)
            reg = server._load_process_registry()
            reg["helper"]["owner"] = OTHER
            reg["sleepy"].update(owner=OWNER, web_port=agent.port, web_auth=HELPER_TOK)
            server._save_process_registry(reg)
            env.running.add("sleepy")
            portal.call(db.set_system_setting, "fd:system-config", json.dumps({"creators_mode": "all"}))
            client = TestClient(server.app)
            env.db, env.portal, env.client, env.agent = db, portal, client, agent

            def ok(r):
                assert r.status_code == 200, r.text
                return r.json()

            ok(client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": SLEEPY_REF, "on": True, "slug": "sleepy"},
                          headers=_hdr(OWNER)))
            ok(client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "on": True, "slug": "helper"},
                          headers=_hdr(OTHER)))
            ok(client.put(f"{HTTP_FD}/fd/admin/users/{OWNER}", json={"replies_at_once": 1}, headers=_hdr(ADMIN)))
            ok(client.put(f"{HTTP_FD}/fd/public-agents/line", json={"max_running": 10}, headers=_hdr(ADMIN)))
            mine = ok(client.post(f"{HTTP_FD}/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 2},
                                  headers=_hdr(OWNER)))["codes"]
            theirs = ok(client.post(f"{HTTP_FD}/fd/public-agents/codes", json={"ref": REF, "count": 1},
                                    headers=_hdr(OTHER)))["codes"]

            def token(code: dict, slug: str) -> str:
                return ok(client.post(f"{HTTP_FD}/fd/public/a/{slug}/redeem",
                                      json={"code": code["code"], "remember": False}))["token"]

            env.tokens = {"a1": token(mine[0], "sleepy"), "a2": token(mine[1], "sleepy"),
                          "b1": token(theirs[0], "helper")}
            try:
                yield env
            finally:
                sg._reset_for_tests()
                portal.call(db.close)
    finally:
        fd_auth._db = prev
        agent.stop()


class TestTwoCreatorsOnSockets:
    def test_a_creator_at_their_number_doesnt_hold_up_another(self, two_creators):
        from test_flight_deck.test_agent_sharing import HTTP_FD, OTHER, _recv_json
        from test_flight_deck.test_public_agents import _open_visitor
        from test_flight_deck.test_public_line import _agent_chats, _agent_frames_now, _turn_end

        env = two_creators
        a1 = _open_visitor(env, env.tokens["a1"], slug="sleepy")
        a2 = _open_visitor(env, env.tokens["a2"], slug="sleepy")
        b1 = _open_visitor(env, env.tokens["b1"], slug="helper")
        try:
            a1[1].send_json({"type": "chat", "content": "a-one"})
            (idx, first), = _agent_chats(env.agent, 1)
            # OWNER's plan runs 1: their second visitor waits...
            a2[1].send_json({"type": "chat", "content": "a-two"})
            assert _recv_json(a2[1]) == {"type": "fd_line", "state": "waiting", "place": 1}
            # ...and OTHER's visitor, behind them in the line, starts at once.
            b1[1].send_json({"type": "chat", "content": "b-one"})
            chats = _agent_chats(env.agent, 2)
            assert [f["content"] for _, f in chats] == ["a-one", "b-one"]
            line = env.client.get(f"{HTTP_FD}/fd/public-agents/line", headers=_hdr(ADMIN)).json()
            owners = {o["owner"]: (o["running"], o["waiting"], o["cap"]) for o in line["owners"]}
            assert owners == {OWNER: (1, 1, 1), OTHER: (1, 0, 2)}
            # OWNER's first reply ends: their second visitor's goes.
            _turn_end(env, idx, first["_fd_turn"])
            assert _recv_json(a2[1]) == {"type": "fd_line", "state": "started"}
            chats = _agent_chats(env.agent, 3)
            assert [f["content"] for _, f in chats] == ["a-one", "b-one", "a-two"]
            assert [f["content"] for f in _agent_frames_now(env.agent) if f["type"] == "chat"].count("a-two") == 1
        finally:
            for v in (b1, a2, a1):
                v[0].__exit__(None, None, None)


# ── Who pays for visitors (C3) ───────────────────────────────────────────


async def _owner_codes(c: httpx.AsyncClient, count: int = 1) -> list[dict]:
    r = await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": count},
                     headers=_hdr(OWNER))
    assert r.status_code == 200, r.text
    return r.json()["codes"]


async def _creator_guest(env, c: httpx.AsyncClient) -> tuple[dict, dict]:
    """OWNER, a creator on the free plan, publishes their agent and makes a
    code: ``(code, its guest)``."""
    await _mode(c, "all")
    assert (await _owner_publish(c)).status_code == 200
    (code,) = await _owner_codes(c)
    return code, await env.db.get_user_by_id(await _guest_id(env.db, code["id"]))


async def _admin_guest(env, c: httpx.AsyncClient) -> dict:
    await _publish(c)
    (code,) = await _codes(c)
    return await env.db.get_user_by_id(await _guest_id(env.db, code["id"]))


async def _admit(guest: dict, owner: str = OWNER, ref: str = SLEEPY_REF) -> tuple[bool, dict]:
    return await usage_quota.admit_message(guest, "hello", agent_owner=owner, agent_ref=ref)


def _told(items: list[dict], title: str) -> list[dict]:
    return [i for i in items if i["title"] == title]


POT_TOLD = "Your public agents' visitors reached today's limit"
BREAKER_TOLD = "Creators' public pages are busy for today"


class TestVisitorCaps:
    def test_from_the_plan_never_for_admins(self, monkeypatch):
        from captain_claw.flight_deck import rate_limiter

        assert creators.visitor_caps({"role": "user", "plan": "free", "metadata": "{}"}) == (200, 1_000_000)
        assert creators.visitor_caps({"role": "user", "metadata": json.dumps(
            {"plan": "premium", "visitor_tokens_per_day": 5})}) == (2_000, 5)
        assert creators.visitor_caps({"role": "user", "metadata": json.dumps({"plan": "enterprise"})}) == (0, 0)
        assert creators.visitor_caps({"role": "admin", "metadata": "{}"}) is None
        assert creators.visitor_caps(None) is None
        monkeypatch.setattr(rate_limiter, "STANDALONE_MODE", True)
        assert creators.visitor_caps({"role": "user", "metadata": "{}"}) is None


class TestVisitorPot:
    async def test_visitors_never_touch_the_creators_own_allowance(self, pdeck):
        db, day = pdeck.db, usage_quota.today()
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
        for _ in range(3):
            assert (await _admit(guest))[0]
        await usage_quota.record_visitor_tokens(db, OWNER, 5_000)
        own = await usage_quota.status(db, OWNER)
        assert own["messages"]["used"] == 0 and own["tokens"]["used"] == 0
        assert await db.get_visitor_usage(OWNER, day) == {"messages": 3, "tokens": 5_000, "byok_tokens": 0}
        # The creator spent their own day: their visitors still come in.
        await db.add_daily_usage(OWNER, day, messages=own["messages"]["limit"],
                                 tokens=own["tokens"]["limit"])
        assert (await usage_quota.status(db, OWNER))["blocked"]
        ok, st = await _admit(guest)
        assert ok and not st["blocked"]

    async def test_the_ledger_floor_leaves_their_visitors_out(self, pdeck):
        db, day = pdeck.db, usage_quota.today()
        # The agent spent 7,000 tokens; 5,000 of them were its visitors'.
        await db.add_usage_spend("sleepy", OWNER, [{
            "day": day, "model": "m", "byok": 0, "input_tokens": 7_000, "output_tokens": 0,
            "cache_write_tokens": 0, "cache_read_tokens": 0, "calls": 3}], 3)
        await db.add_visitor_usage(OWNER, day, tokens=5_000)
        assert (await usage_quota.status(db, OWNER))["tokens"]["used"] == 2_000
        async with _client() as c:
            r = await c.get("/fd/admin/usage/today", headers=_hdr(ADMIN))
        row = r.json()["usage"][OWNER]
        assert row["tokens"] == 2_000
        assert row["visitors"] == {"messages": 0, "tokens": 5_000, "byok_tokens": 0}

    async def test_a_spent_pot_stops_their_visitors_and_tells_the_creator_once(self, pdeck):
        db, day = pdeck.db, usage_quota.today()
        async with _client() as c:
            code, guest = await _creator_guest(pdeck, c)
        pot = await usage_quota.visitor_pot(db, OWNER)
        assert (pot["messages"]["limit"], pot["tokens"]["limit"]) == (200, 1_000_000)  # the free plan's
        assert not pot["exempt"] and not pot["byok"] and pot["blocked"] is None
        await db.add_visitor_usage(OWNER, day, tokens=1_000_000)
        for _ in range(2):
            ok, st = await _admit(guest)
            assert not ok and st["blocked"] == "agent"
            assert st["message"].startswith("This agent has reached its limit for today.")
        assert (await db.get_visitor_usage(OWNER, day))["messages"] == 0  # refused: nothing counted
        assert (await db.get_daily_usage(guest["id"], day))["messages"] == 0
        (told,) = _told(await db.list_line_items(OWNER), POT_TOLD)
        assert "1M AI tokens on the Free plan" in told["body"]
        assert "Your own allowance isn't touched" in told["body"]
        assert not told["needs_you"]
        # The page says so before they type; the owner's panel shows the pot.
        async with _client() as c:
            token = (await _redeem(c, code["code"], slug=SLEEPY, remember=False)).json()["token"]
            me = (await c.get(f"/fd/public/a/{SLEEPY}/me", headers=_bearer(token))).json()
            assert me["quota"]["blocked"] == "agent"
            st = await _owner_state(c)
        assert st["visitors"]["blocked"] == "tokens"
        assert st["visitors"]["tokens"] == {"used": 1_000_000, "limit": 1_000_000, "remaining": 0}
        assert not st["visitors"]["busy"] and not st["visitors"]["exempt"]

    async def test_the_plan_and_an_override_set_it(self, pdeck):
        from captain_claw.flight_deck import rate_limiter

        before = dict(rate_limiter.PLAN_LIMITS["free"])
        try:
            async with _client() as c:
                await _mode(c, "all")
                r = await c.put("/fd/admin/plans/free", json={"visitor_messages_per_day": 3},
                                headers=_hdr(ADMIN))
                assert r.status_code == 200, r.text
                await _mark(c, visitor_tokens_per_day=50)
            pot = await usage_quota.visitor_pot(pdeck.db, OWNER)
            assert (pot["messages"]["limit"], pot["tokens"]["limit"]) == (3, 50)
        finally:
            rate_limiter.PLAN_LIMITS["free"] = before

    async def test_on_their_own_keys_neither_the_pot_nor_the_breaker_holds(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import byok

        async def yes(*_a, **_k):
            return True

        db, day = pdeck.db, usage_quota.today()
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
            await _mode(c, "all", creators_visitor_tokens_per_day=10)
        monkeypatch.setattr(byok, "allowed", yes)
        monkeypatch.setattr(byok, "active", yes)
        await db.add_visitor_usage(OWNER, day, messages=200, tokens=10)
        assert (await usage_quota.breaker(db))["tripped"]
        ok, st = await _admit(guest)
        assert ok, st
        assert (await usage_quota.visitor_pot(db, OWNER))["byok"]
        # Their own keys' tokens are kept apart and count for nothing.
        await usage_quota.record_visitor_tokens(db, OWNER, 70, byok=True)
        assert await db.get_visitor_usage(OWNER, day) == {"messages": 201, "tokens": 10, "byok_tokens": 70}

    async def test_an_admins_visitors_have_no_pot(self, pdeck):
        db, day = pdeck.db, usage_quota.today()
        async with _client() as c:
            guest = await _admin_guest(pdeck, c)
        await db.add_visitor_usage(ADMIN, day, messages=10_000, tokens=10**9)
        ok, _st = await _admit(guest, ADMIN, REF)
        assert ok
        pot = await usage_quota.visitor_pot(db, ADMIN)
        assert pot["exempt"] and pot["blocked"] is None and pot["messages"]["used"] == 10_001

    async def test_a_message_given_back_comes_off_the_pot_too(self, pdeck):
        db, day = pdeck.db, usage_quota.today()
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
        assert (await _admit(guest))[0]
        assert (await db.get_visitor_usage(OWNER, day))["messages"] == 1
        await usage_quota.give_back_message(guest["id"], day)
        assert (await db.get_visitor_usage(OWNER, day))["messages"] == 0
        assert (await db.get_daily_usage(guest["id"], day))["messages"] == 0


class TestDeckBreaker:
    async def test_it_stops_creators_pages_only_and_tells_the_admins_once(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
            admins_guest = await _admin_guest(pdeck, c)
            cfg = await _mode(c, "all", creators_visitor_tokens_per_day=1_000)
            assert cfg["creators_visitor_tokens_per_day"] == 1_000
            assert cfg["creators_visitor_tokens_today"] == 0
            # An admin's visitors don't count toward it.
            await usage_quota.record_visitor_tokens(db, ADMIN, 10**6)
            assert not (await usage_quota.breaker(db))["tripped"]
            assert (await _admit(guest))[0]
            # The creator's visitors reach it: the admins are told at once.
            await usage_quota.record_visitor_tokens(db, OWNER, 1_000)
            (told,) = _told(await db.list_line_items(ADMIN), BREAKER_TOLD)
            assert told["needs_you"] and "1k AI tokens" in told["body"]
            for _ in range(2):
                ok, st = await _admit(guest)
                assert not ok and st["blocked"] == "busy"
                assert st["message"].startswith("This agent is busy")
            assert len(_told(await db.list_line_items(ADMIN), BREAKER_TOLD)) == 1
            # The admin's own page goes on.
            assert (await _admit(admins_guest, ADMIN, REF))[0]
            cfg = (await c.get("/fd/admin/config", headers=_hdr(ADMIN))).json()
            assert cfg["creators_visitor_tokens_today"] == 1_000
            st = await _owner_state(c)
            assert st["visitors"]["busy"] and st["visitors"]["blocked"] is None
        # The creator wasn't sent the pot's notice: it's the deck's limit, not theirs.
        assert not _told(await db.list_line_items(OWNER), POT_TOLD)

    async def test_it_clears_at_midnight(self, pdeck, monkeypatch):
        from datetime import date, timedelta

        db = pdeck.db
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
            await _mode(c, "all", creators_visitor_tokens_per_day=1_000)
        await usage_quota.record_visitor_tokens(db, OWNER, 5_000)
        assert (await _admit(guest))[1]["blocked"] == "busy"
        tomorrow = (date.fromisoformat(usage_quota.today()) + timedelta(days=1)).isoformat()
        monkeypatch.setattr(usage_quota, "today", lambda: tomorrow)
        ok, st = await _admit(guest)
        assert ok, st

    async def test_off_until_an_admin_sets_it(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
            await usage_quota.record_visitor_tokens(db, OWNER, 999_999)
            assert (await _admit(guest))[0]
            assert (await usage_quota.breaker(db)) == {
                "limit": 0, "used": 999_999, "tripped": False, "resets_at": usage_quota.resets_at().isoformat()}
            r = await c.put("/fd/admin/config", json={"creators_visitor_tokens_per_day": -1},
                            headers=_hdr(ADMIN))
            assert r.status_code == 422
            r = await c.put("/fd/admin/config", json={"creators_visitor_tokens_per_day": 5},
                            headers=_hdr(OWNER))
            assert r.status_code == 403
            await _mode(c, "all", creators_visitor_tokens_per_day=5)
        stored = json.loads(await db.get_system_setting("fd:system-config"))
        assert stored["creators_visitor_tokens_per_day"] == 5
        assert "creators_visitor_tokens_today" not in stored and "public_agents_on" not in stored


# ── Suspended creators (C6) ─────────────────────────────────────────────


SUSPENDED_TOLD = "An admin suspended you as a creator"
LIFTED_TOLD = "You can make agents public again"
LIFTED_NOT_CREATOR_TOLD = "An admin lifted your suspension as a creator"


async def _suspend(c: httpx.AsyncClient, on: bool, reason: str = "", uid: str = OWNER,
                   by: str = ADMIN) -> httpx.Response:
    return await c.put(f"/fd/public-creators/{uid}", json={"suspended": on, "reason": reason},
                       headers=_hdr(by))


class TestSuspendUnit:
    def test_a_suspended_user_is_no_creator_in_any_mode(self):
        meta = {"creator": True, "creator_trusted": True,
                creators.SUSPENDED: {"reason": "x", "at": "2026-01-01T00:00:00+00:00", "by": "a"}}
        user = {"role": "user", "metadata": json.dumps(meta)}
        assert not any(creators.is_creator(user, {"creators_mode": m}) for m in creators.MODES)
        assert creators.suspension(user)["reason"] == "x"
        assert creators.refusal_detail(user) == creators.SUSPENDED_DETAIL
        # An admin's account is never suspended, whatever its metadata says.
        admin = {"role": "admin", "metadata": json.dumps(meta)}
        assert creators.suspension(admin) is None and creators.is_creator(admin, {})

    def test_the_reason_is_one_paragraph(self):
        assert creators.clean_reason("  Too many\n\ncomplaints.\t ") == "Too many complaints."
        assert len(creators.clean_reason("a" * 2000)) == creators.SUSPENSION_REASON_MAX
        assert creators.clean_reason(None) == ""

    def test_the_held_text_carries_the_reason(self):
        owner = {"role": "user", "metadata": json.dumps(
            {creators.SUSPENDED: {"reason": "Spam pages.", "at": "", "by": ""}})}
        text = creators.held_text(creators.HELD_SUSPENDED, owner)
        assert text.startswith(creators.HELD_TEXT[creators.HELD_SUSPENDED])
        assert "“Spam pages.”" in text and "Ask an admin" in text
        assert "reason" not in creators.held_text(creators.HELD_SUSPENDED, {"role": "user"})


class TestSuspend:
    async def test_suspend_pauses_every_page_and_refuses_publishing(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            (code,) = await _owner_codes(c)

            r = await _suspend(c, True, "Pages that\nsell things.")
            assert r.status_code == 200, r.text
            out = r.json()
            assert out["suspended"]["reason"] == "Pages that sell things."
            assert out["suspended"]["by"] == ADMIN and out["suspended"]["at"]
            assert (out["pages"], out["held"]) == (1, 1)

            # Held for the deck: visitors see "paused", it's off the sign-in page.
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["held"] == creators.HELD_SUSPENDED and not row["paused"]
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["status"] == "paused"
            assert (await db.list_listed_public_agents()) == []

            # The creator reads why, and may not publish or make codes.
            st = await _owner_state(c)
            assert st["public"]["held"] == creators.HELD_SUSPENDED
            assert "“Pages that sell things.”" in st["public"]["held_text"]
            assert st["publishing"]["may"] is False
            assert st["publishing"]["suspended"]["reason"] == "Pages that sell things."
            r = await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                             headers=_hdr(OWNER))
            assert r.status_code == 403 and r.json()["detail"] == creators.SUSPENDED_DETAIL
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": False},
                            headers=_hdr(OWNER))
            assert r.status_code == 403
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}",
                              json={"ref": SLEEPY_REF, "active": False}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text  # turning a code off stays theirs
            assert (await c.get("/fd/shared-agents", headers=_hdr(OWNER))).json()["may_publish"] is False

            # On their Line, with the reason.
            (told,) = _told(await db.list_line_items(OWNER), SUSPENDED_TOLD)
            assert "“Pages that sell things.”" in told["body"]
            assert "your 1 public page is paused" in told["body"]

            # The admin console names the suspension on each of their rows.
            rows = (await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))).json()["agents"]
            (mine,) = [a for a in rows if a["ref"] == SLEEPY_REF]
            assert mine["held"] == creators.HELD_SUSPENDED
            assert mine["owner"]["suspended"]["reason"] == "Pages that sell things."

            # Taking the page down stays theirs.
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": False}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text

    async def test_a_suspended_creator_cant_publish_a_new_page(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            assert (await _suspend(c, True)).status_code == 200
            r = await _owner_publish(c)
            assert r.status_code == 403 and r.json()["detail"] == creators.SUSPENDED_DETAIL
            st = await _owner_state(c)
            assert st["public"] is None and st["publishing"]["suspended"]["reason"] == ""

    async def test_lifting_opens_the_pages_again(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _suspend(c, True, "Look at your pages.")).status_code == 200
            r = await _suspend(c, False)
            assert r.status_code == 200, r.text
            assert r.json()["suspended"] is None and r.json()["held"] == 0
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["held"] == "" and not row["paused"]
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["status"] != "paused"
            st = await _owner_state(c)
            assert st["publishing"]["may"] is True and st["publishing"]["suspended"] is None
            assert (await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                                 headers=_hdr(OWNER))).status_code == 200
            # Lifting what isn't suspended changes nothing and tells nobody.
            assert (await _suspend(c, False)).status_code == 200
        items = await db.list_line_items(OWNER)
        assert len(_told(items, SUSPENDED_TOLD)) == 1
        (lifted,) = _told(items, LIFTED_TOLD)
        assert "open to visitors again" in lifted["body"]

    async def test_lifted_but_no_longer_a_creator_stays_held(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "selected")
            await _mark(c, creator=True)
            assert (await _owner_publish(c)).status_code == 200
            assert (await _suspend(c, True, "Wait for a review.")).status_code == 200
            # Unmarked while suspended: the suspension is what they read.
            await _mark(c, creator=False)
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["held"] == creators.HELD_SUSPENDED
            # Lifted: still not a creator, so the page stays held, for that reason.
            r = await _suspend(c, False)
            assert r.status_code == 200 and r.json()["held"] == 1
            assert (await db.get_public_agent(SLEEPY_REF))["held"] == creators.HELD_NOT_CREATOR
            st = await _owner_state(c)
            assert st["publishing"]["may"] is False and st["publishing"]["suspended"] is None
            r = await c.post("/fd/public-agents/codes", json={"ref": SLEEPY_REF, "count": 1},
                             headers=_hdr(OWNER))
            assert r.status_code == 403 and r.json()["detail"] == creators.NOT_CREATOR_DETAIL
        items = await db.list_line_items(OWNER)
        assert not _told(items, LIFTED_TOLD)
        (told,) = _told(items, LIFTED_NOT_CREATOR_TOLD)
        assert "stay paused" in told["body"]

    async def test_the_admin_mark_keeps_the_suspension(self, pdeck):
        """An admin saving the user's row (plan, creator boxes) leaves it."""
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "selected")
            await _mark(c, creator=True)
            assert (await _suspend(c, True, "Hold on.")).status_code == 200
            await _mark(c, creator_trusted=True, plan="premium")
        owner = await db.get_user_by_id(OWNER)
        assert creators.suspension(owner)["reason"] == "Hold on."

    async def test_resync_at_start_holds_a_suspended_creators_pages(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
        owner = await db.get_user_by_id(OWNER)
        meta = json.loads(owner.get("metadata") or "{}")
        meta[creators.SUSPENDED] = {"reason": "", "at": "", "by": ADMIN}
        await db.update_user(OWNER, metadata=json.dumps(meta))
        assert (await creators.resync(db))["held"] == [SLEEPY_REF]
        assert (await db.get_public_agent(SLEEPY_REF))["held"] == creators.HELD_SUSPENDED

    async def test_who_may_suspend_whom(self, pdeck):
        async with _client() as c:
            code, guest = await _creator_guest(pdeck, c)
            r = await _suspend(c, True, by=OWNER, uid=ADMIN)
            assert r.status_code == 403
            r = await _suspend(c, True, uid=ADMIN)
            assert r.status_code == 400 and r.json()["detail"] == creators.ADMIN_SUSPEND_DETAIL
            assert (await _suspend(c, True, uid="nobody")).status_code == 404
            assert (await _suspend(c, True, uid=str(guest["id"]))).status_code == 404
            r = await c.put(f"/fd/public-creators/{OWNER}", json={"suspended": True, "reason": "x" * 1001},
                            headers=_hdr(ADMIN))
            assert r.status_code == 422
        assert creators.suspension(await pdeck.db.get_user_by_id(OWNER)) is None


# ── Taking a page down (C6) ──────────────────────────────────────────────


TAKEN_DOWN_TOLD = "An admin took down your public page “sleepy”"
ALLOWED_TOLD = "You can make “sleepy” public again"


async def _admin(c: httpx.AsyncClient, by: str = ADMIN, **change) -> httpx.Response:
    return await c.put("/fd/public-agents/admin", json=change, headers=_hdr(by))


class TestTakeDown:
    async def test_taken_down_until_an_admin_allows_it(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            (code,) = await _owner_codes(c)

            r = await _admin(c, ref=SLEEPY_REF, on=False, reason="A page\nthat sells things.")
            assert r.status_code == 200, r.text
            out = r.json()
            assert SLEEPY_REF not in [a["ref"] for a in out["agents"]]
            (down,) = out["taken_down"]
            assert down["ref"] == SLEEPY_REF and down["slug"] == SLEEPY and down["title"] == SLEEPY
            assert down["owner"]["id"] == OWNER and down["owner"]["admin"] is False and not down["mine"]
            assert down["taken_down"]["reason"] == "A page that sells things."
            assert down["taken_down"]["by"] == ADMIN and down["taken_down"]["at"]

            # Private: its codes stop working.
            row = await db.get_public_agent(SLEEPY_REF)
            assert not row["enabled"] and pa.taken_down(row)["reason"] == "A page that sells things."
            assert (await _redeem(c, code["code"], slug=SLEEPY, remember=False)).status_code == 404

            # The owner reads why, and can't make it public again.
            st = await _owner_state(c)
            assert st["public"] is None
            assert st["taken_down"]["reason"] == "A page that sells things." and st["taken_down"]["at"]
            r = await _owner_publish(c)
            assert r.status_code == 403 and r.json()["detail"] == par.TAKEN_DOWN_DETAIL
            (told,) = _told(await db.list_line_items(OWNER), TAKEN_DOWN_TOLD)
            assert "“A page that sells things.”" in told["body"]
            assert "until an admin allows it" in told["body"]

            # An admin allows it: it stays private until the owner publishes it.
            r = await _admin(c, ref=SLEEPY_REF, allow=True)
            assert r.status_code == 200, r.text
            assert r.json()["taken_down"] == []
            row = await db.get_public_agent(SLEEPY_REF)
            assert row["taken_down"] == "" and not row["enabled"]
            assert (await _owner_state(c))["taken_down"] is None
            assert (await _owner_publish(c)).status_code == 200
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["status"] != "paused"
            # Allowing what isn't taken down is refused.
            r = await _admin(c, ref=SLEEPY_REF, allow=True)
            assert r.status_code == 404 and r.json()["detail"] == par.NOT_TAKEN_DOWN_DETAIL
        (allowed,) = _told(await db.list_line_items(OWNER), ALLOWED_TOLD)
        assert "stays private until you make it public" in allowed["body"]

    async def test_an_admins_own_page_made_private_isnt_taken_down(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _publish(c)
            r = await _admin(c, ref=REF, on=False, reason="ignored")
            assert r.status_code == 200 and r.json()["taken_down"] == []
            assert (await db.get_public_agent(REF))["taken_down"] == ""
            await _publish(c)  # theirs to publish again at once

    async def test_without_a_reason(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, on=False)).status_code == 200
            assert (await _owner_state(c))["taken_down"]["reason"] == ""
        (told,) = _told(await db.list_line_items(OWNER), TAKEN_DOWN_TOLD)
        assert "reason" not in told["body"]

    async def test_it_outlasts_a_suspension_and_a_restart(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="No.")).status_code == 200
            assert (await _suspend(c, True)).status_code == 200
            assert (await _suspend(c, False)).status_code == 200
            await creators.resync(db)
            assert pa.taken_down(await db.get_public_agent(SLEEPY_REF))["reason"] == "No."
            r = await _owner_publish(c)
            assert r.status_code == 403 and r.json()["detail"] == par.TAKEN_DOWN_DETAIL

    async def test_admins_only(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _admin(c, by=OWNER, ref=SLEEPY_REF, on=False)).status_code == 403
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="x" * 1001)).status_code == 422
            assert (await _admin(c, ref=SLEEPY_REF, on=False)).status_code == 200
            assert (await _admin(c, by=OWNER, ref=SLEEPY_REF, allow=True)).status_code == 403
            assert (await _admin(c, ref="process:nobody:1", allow=True)).status_code == 404
            # Only listed for admins.
            assert (await c.get("/fd/public-agents/all", headers=_hdr(OWNER))).status_code == 403


# ── Reports (C6) ─────────────────────────────────────────────────────────


REPORTED_TOLD = "A visitor reported “sleepy”"


async def _report(c: httpx.AsyncClient, token: str, slug: str = SLEEPY, **body) -> httpx.Response:
    return await c.post(f"/fd/public/a/{slug}/report", json={"reason": "It asked for my card number.", **body},
                        headers=_bearer(token))


async def _sleepy_visitor(env, c: httpx.AsyncClient) -> tuple[str, dict]:
    """A visitor on OWNER's (a creator's) page: ``(token, guest)``."""
    code, guest = await _creator_guest(env, c)
    token = (await _redeem(c, code["code"], slug=SLEEPY, remember=False)).json()["token"]
    return token, guest


class TestReport:
    async def test_a_report_without_the_box_carries_no_conversation(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            token, guest = await _sleepy_visitor(pdeck, c)
            r = await _report(c, token, reason="  It asked for\n\n\n\nmy card number.  ", session_id="s-any")
            assert r.status_code == 200, r.text
            assert r.json() == {"ok": True, "conversation": False}
            (row,) = await db.list_public_reports()
            assert row["reason"] == "It asked for\n\nmy card number."
            assert row["conversation"] == "" and row["guest_id"] == str(guest["id"])
            assert row["owner_id"] == OWNER and row["slug"] == SLEEPY and row["status"] == "open"

            # Each admin has it as Needs you; the visitor's words are marked as theirs.
            (item,) = _told(await db.list_line_items(ADMIN), REPORTED_TOLD)
            assert item["needs_you"] and not item["resolved_at"]
            assert (item["ref_type"], item["ref_id"]) == ("public_report", row["id"])
            assert item["trust"] == "untrusted" and "didn't include their conversation" in item["body"]
            # The page's owner isn't told.
            assert not [i for i in await db.list_line_items(OWNER) if i["ref_type"] == "public_report"]

            # The console lists it, and counts it on the page's row.
            out = (await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))).json()
            (rep,) = out["reports"]
            assert rep["id"] == row["id"] and rep["page"] == "live" and rep["conversation"] is False
            assert rep["owner"] == {"id": OWNER, "name": rep["owner"]["name"], "email": rep["owner"]["email"],
                                    "admin": False, "suspended": None}
            assert "transcript" not in rep
            (page,) = [a for a in out["agents"] if a["ref"] == SLEEPY_REF]
            assert page["reports"] == 1
            full = (await c.get(f"/fd/public-agents/reports/{row['id']}", headers=_hdr(ADMIN))).json()
            assert full["transcript"] is None

    async def test_the_box_copies_only_their_own_conversation(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _publish(c)
            mine, other = await _codes(c, 2)
            token = (await _redeem(c, mine["code"])).json()["token"]
            guest = await _guest_id(db, mine["id"])
            other_guest = await _guest_id(db, other["id"])
            _store(pdeck, guest)                       # s-old in lane A, s-new in lane B
            home = pdeck.data / "helper" / "data" / "home-config-parent" / ".captain-claw"
            conn = _sessions_db(home / "sessions.db")
            _add(conn, "s-theirs", [_u("Someone else's words", "2026-12-07T10:00:00+00:00")],
                 {"speaker_id": other_guest, "speaker_lane": "A"})
            conn.close()

            # Box not ticked: nothing is copied, even with a conversation open.
            r = await _report(c, token, slug=SLUG, session_id="s-old", lane="A")
            assert r.status_code == 200 and r.json()["conversation"] is False
            # The session their page shows.
            r = await _report(c, token, slug=SLUG, conversation=True, session_id="s-new")
            assert r.json()["conversation"] is True
            # No session id: their newest in that lane (s-new is newer, but in B).
            r = await _report(c, token, slug=SLUG, conversation=True, lane="A")
            assert r.json()["conversation"] is True
            # Someone else's session isn't theirs to send.
            r = await _report(c, token, slug=SLUG, conversation=True, session_id="s-theirs")
            assert r.status_code == 200 and r.json()["conversation"] is False

            newest_first = await db.list_public_reports()
            theirs, by_lane, by_id, unticked = newest_first
            assert theirs["conversation"] == "" and unticked["conversation"] == ""
            got = json.loads(by_id["conversation"])
            assert got["id"] == "s-new" and got["cut"] == 0
            assert got["items"][0]["kind"] == "user"
            assert got["items"][0]["text"] == "Do you have a vegan menu?"
            lane_a = json.loads(by_lane["conversation"])
            assert lane_a["id"] == "s-old"
            assert lane_a["items"][0]["text"] == "Make a tasting menu page from this menu"
            assert "Someone else's words" not in json.dumps(newest_first)
            (item, *_rest) = _told(await db.list_line_items(ADMIN), "A visitor reported “helper”")

            # An admin reads it in full, then closes it: the copy is deleted and
            # it leaves every admin's Needs you.
            full = (await c.get(f"/fd/public-agents/reports/{by_id['id']}", headers=_hdr(ADMIN))).json()
            assert full["transcript"]["items"] == got["items"] and full["conversation"] is True
            r = await c.put(f"/fd/public-agents/reports/{by_id['id']}", json={"closed": True},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert by_id["id"] not in [x["id"] for x in r.json()["reports"]]
            closed = await db.get_public_report(by_id["id"])
            assert closed["status"] == "closed" and closed["conversation"] == "" and closed["closed_by"] == ADMIN
            full = (await c.get(f"/fd/public-agents/reports/{by_id['id']}", headers=_hdr(ADMIN))).json()
            assert full["transcript"] is None and full["status"] == "closed"
            items = {i["ref_id"]: i for i in await db.list_line_items(ADMIN) if i["ref_type"] == "public_report"}
            assert items[by_id["id"]]["resolved_at"] and not items[by_lane["id"]]["resolved_at"]

    async def test_a_reason_and_five_a_day(self, pdeck):
        async with _client() as c:
            token, _guest = await _sleepy_visitor(pdeck, c)
            r = await _report(c, token, reason="   \n  ")
            assert r.status_code == 400 and r.json()["detail"] == par.REPORT_EMPTY_DETAIL
            for _ in range(par.REPORTS_PER_DAY):
                assert (await _report(c, token)).status_code == 200
            r = await _report(c, token)
            assert r.status_code == 429
            assert r.json()["detail"] == {"code": "reports_spent", "message": par.REPORTS_SPENT_DETAIL}
            assert (await c.post(f"/fd/public/a/{SLEEPY}/report", json={"reason": "x"})).status_code == 401
            r = await _report(c, token, reason="x" * (par.REPORT_REASON_MAX * 2 + 1))
            assert r.status_code == 422

    async def test_admins_only_and_the_page_as_it_stands(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            token, _guest = await _sleepy_visitor(pdeck, c)
            assert (await _report(c, token)).status_code == 200
            (row,) = await db.list_public_reports()
            for who in (OWNER,):
                assert (await c.get(f"/fd/public-agents/reports/{row['id']}", headers=_hdr(who))).status_code == 403
                r = await c.put(f"/fd/public-agents/reports/{row['id']}", json={"closed": True}, headers=_hdr(who))
                assert r.status_code == 403
            assert (await c.get("/fd/public-agents/reports/nope", headers=_hdr(ADMIN))).status_code == 404
            r = await c.put(f"/fd/public-agents/reports/{row['id']}", json={"closed": False}, headers=_hdr(ADMIN))
            assert r.status_code == 400
            # After a take-down and a suspension, the report says where things stand.
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="Reported.")).status_code == 200
            assert (await _suspend(c, True, "Reported twice.")).status_code == 200
            full = (await c.get(f"/fd/public-agents/reports/{row['id']}", headers=_hdr(ADMIN))).json()
            assert full["page"] == "taken_down"
            assert full["owner"]["suspended"]["reason"] == "Reported twice."
            # Closing twice is fine.
            for _ in range(2):
                r = await c.put(f"/fd/public-agents/reports/{row['id']}", json={"closed": True}, headers=_hdr(ADMIN))
                assert r.status_code == 200 and r.json()["reports"] == []


# ── The Creators page (C6) ───────────────────────────────────────────────


def _priced(monkeypatch) -> None:
    """Model "priced" costs a dollar a million tokens; any other has no price.
    The ledger isn't read again from agents' folders."""
    from captain_claw.flight_deck import usage_spend

    def cost(model, usage, override=None):
        tokens = sum(int(usage.get(k) or 0) for k in ("prompt_tokens", "completion_tokens",
                                                       "cache_creation_input_tokens"))
        return {"usd": tokens / 1_000_000 if model == "priced" else None}

    async def no_pass():
        return None

    monkeypatch.setattr(usage_spend.pricing, "cost_from_usage", cost)
    monkeypatch.setattr(usage_spend, "_catch_up", no_pass)


def _spent(day: str, model: str, tokens: int, byok: int = 0) -> dict:
    return {"day": day, "model": model, "byok": byok, "input_tokens": tokens, "output_tokens": 0,
            "cache_write_tokens": 0, "cache_read_tokens": 0, "calls": 1}


async def _creators(c: httpx.AsyncClient, by: str = ADMIN) -> httpx.Response:
    return await c.get("/fd/public-creators/all", headers=_hdr(by))


class TestCreatorsPage:
    async def test_each_creator_at_a_glance(self, pdeck, monkeypatch):
        from datetime import date, timedelta

        db, day = pdeck.db, usage_quota.today()
        _priced(monkeypatch)
        long_ago = (date.fromisoformat(day) - timedelta(days=par.SPEND_DAYS)).isoformat()
        week_start = (date.fromisoformat(day) - timedelta(days=par.SPEND_DAYS - 1)).isoformat()
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)     # OWNER, mode "all"
            await _publish(c)                                  # the admin's page: not on it
            await _mark(c, uid=OTHER, creator_trusted=True)    # marked, no page yet
            for _ in range(2):
                assert (await _admit(guest))[0]
            await usage_quota.record_visitor_tokens(db, OWNER, 12_000)
            # A second visitor who hasn't written today isn't counted.
            (quiet,) = await _owner_codes(c)
            await db.add_daily_usage(await _guest_id(db, quiet["id"]), day, messages=0, tokens=10)
            await db.add_usage_spend("sleepy", OWNER, [
                _spent(day, "priced", 2_000_000), _spent(week_start, "priced", 1_000_000),
                _spent(long_ago, "priced", 9_000_000), _spent(day, "local", 500),
                _spent(day, "priced", 4_000_000, byok=1)], 5)
            token = (await _redeem(c, _code["code"], slug=SLEEPY, remember=False)).json()["token"]
            assert (await _report(c, token)).status_code == 200

            r = await _creators(c)
            assert r.status_code == 200, r.text
            out = r.json()
            assert out["mode"] == "all" and out["day"] == day and out["spend_since"] == week_start
            by_id = {x["id"]: x for x in out["creators"]}
            assert set(by_id) == {OWNER, OTHER}           # admins aren't creators here; MEMBER has nothing
            owner, other = by_id[OWNER], by_id[OTHER]
            assert out["creators"][0]["id"] == OWNER       # the busiest first
            assert owner["creator"] and not owner["marked"] and not owner["trusted"]
            assert owner["suspended"] is None and owner["plan"] == "free"
            assert owner["pages"] == {"live": 1, "public": 1, "paused": 0, "held": 0, "taken_down": 0, "cap": 1}
            visitors = owner["visitors"]
            assert (visitors["people"], visitors["messages"], visitors["tokens"]) == (1, 2, 12_000)
            assert visitors["caps"] == {"messages": 200, "tokens": 1_000_000}
            assert owner["replies"] == {"running": 0, "waiting": 0, "cap": 2}   # the free plan's number
            # The last seven days only, on the deck's keys; a model with no price stays tokens.
            assert owner["spend"]["usd"] == pytest.approx(3.0)
            assert owner["spend"]["unpriced_tokens"] == 500 and owner["spend"]["tokens"] == 3_000_500
            assert owner["spend"]["own_usd"] == pytest.approx(4.0)
            assert owner["reports"] == 1 and owner["last_change"]
            assert other["trusted"] and other["pages"]["public"] == 0 and other["visitors"]["people"] == 0
            assert other["spend"]["usd"] == 0 and other["last_change"] == ""
            totals = out["totals"]
            assert (totals["creators"], totals["may_publish"], totals["live"], totals["visitors"]) == (2, 2, 1, 1)
            assert (totals["messages"], totals["tokens"], totals["reports"]) == (2, 12_000, 1)
            assert totals["usd"] == pytest.approx(3.0) and totals["unpriced_tokens"] == 500
            assert out["breaker"] == {"tokens_per_day": 0, "today": 12_000}

            # Admins only.
            assert (await _creators(c, by=OWNER)).status_code == 403

    async def test_suspended_held_and_taken_down(self, pdeck):
        async with _client() as c:
            await _mode(c, "selected")
            await _mark(c, creator=True)
            assert (await _owner_publish(c)).status_code == 200
            assert (await _suspend(c, True, "Look at your pages.")).status_code == 200
            (owner,) = (await _creators(c)).json()["creators"]
            assert owner["marked"] and not owner["creator"]
            assert owner["suspended"]["reason"] == "Look at your pages."
            assert owner["pages"]["held"] == 1 and owner["pages"]["live"] == 0
            assert (await _creators(c)).json()["totals"]["suspended"] == 1

            assert (await _suspend(c, False)).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="Shop links.")).status_code == 200
            (owner,) = (await _creators(c)).json()["creators"]
            assert owner["pages"]["public"] == 0 and owner["pages"]["taken_down"] == 1
            # Unmarked, they stay on the page while they have one.
            await _mark(c, creator=False)
            (owner,) = (await _creators(c)).json()["creators"]
            assert not owner["creator"] and not owner["marked"]

    async def test_admins_mark_a_creator_trusted(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            code, guest = await _creator_guest(pdeck, c)
            r = await c.put(f"/fd/public-creators/{OWNER}", json={"trusted": True}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["trusted"] is True and r.json()["suspended"] is None
            assert await creators.owner_trusted(db, OWNER)
            # Trust and suspension apart: suspending doesn't take trust away.
            assert (await _suspend(c, True)).status_code == 200
            assert creators.is_trusted(await db.get_user_by_id(OWNER))
            r = await c.put(f"/fd/public-creators/{OWNER}", json={"trusted": False}, headers=_hdr(ADMIN))
            assert r.json()["trusted"] is False and r.json()["suspended"] is not None
            assert not await creators.owner_trusted(db, OWNER)
            assert creators.TRUSTED not in creators._meta(await db.get_user_by_id(OWNER))
            # Admins always are; nothing to change.
            r = await c.put(f"/fd/public-creators/{ADMIN}", json={"trusted": False}, headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["trusted"] is True
            # Something to change, by an admin, of a person.
            r = await c.put(f"/fd/public-creators/{OWNER}", json={}, headers=_hdr(ADMIN))
            assert r.status_code == 400 and r.json()["detail"] == par.CREATOR_CHANGE_DETAIL
            assert (await c.put(f"/fd/public-creators/{OTHER}", json={"trusted": True},
                                headers=_hdr(OWNER))).status_code == 403
            assert (await c.put(f"/fd/public-creators/{guest['id']}", json={"trusted": True},
                                headers=_hdr(ADMIN))).status_code == 404


# ── Audit log (C6) ───────────────────────────────────────────────────────


async def _audit(c: httpx.AsyncClient, by: str = ADMIN, **q) -> httpx.Response:
    return await c.get("/fd/public-agents/audit", params=q, headers=_hdr(by))


async def _log(c: httpx.AsyncClient, **q) -> list[dict]:
    r = await _audit(c, **q)
    assert r.status_code == 200, r.text
    return r.json()["entries"]


def _acts(entries: list[dict]) -> list[str]:
    """Oldest first, as they happened."""
    return [e["action"] for e in reversed(entries)]


class TestAudit:
    async def test_publishing_and_page_edits(self, pdeck):
        async with _client() as c:
            await _creator_guest(pdeck, c)  # mode "all"; OWNER publishes sleepy
            put = {"ref": SLEEPY_REF}
            r = await c.put("/fd/public-agents", json={**put, "settings": {"title": "Sleepy helps"},
                                                       "daily_message_cap": 50}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text
            # The same again changes nothing: no entry.
            await c.put("/fd/public-agents", json={**put, "settings": {"title": "Sleepy helps"}},
                        headers=_hdr(OWNER))
            for paused in (True, False):
                await c.put("/fd/public-agents", json={**put, "paused": paused}, headers=_hdr(OWNER))
            await c.put("/fd/public-agents", json={**put, "on": False}, headers=_hdr(OWNER))

            entries = await _log(c)
            assert _acts(entries) == ["deck_settings", "publish", "edit", "pause", "resume", "unpublish"]
            deck, publish, edit, pause, _resume, unpublish = reversed(entries)
            assert deck["actor"]["id"] == ADMIN and deck["actor"]["admin"] and deck["owner"] is None
            assert deck["changes"] == {"creators_mode": ["off", "all"]} and deck["kind"] == "deck"
            assert publish["actor"] == {"id": OWNER, "name": publish["actor"]["name"],
                                        "email": publish["actor"]["email"], "admin": False, "removed": False}
            assert publish["owner"]["id"] == OWNER and publish["ref"] == SLEEPY_REF
            assert publish["slug"] == SLEEPY and publish["changes"] == {"slug": [None, SLEEPY]}
            assert publish["kind"] == "publishing" and edit["kind"] == "page"
            assert edit["changes"]["title"][1] == "Sleepy helps"
            assert edit["changes"]["daily_message_cap"][1] == 50
            assert set(edit["changes"]) == {"title", "daily_message_cap"}  # pausing is its own entry
            assert pause["changes"] == {} and unpublish["actor"]["id"] == OWNER

            # Admins only; a kind it knows.
            assert (await _audit(c, by=OWNER)).status_code == 403
            assert (await _audit(c, kind="secrets")).status_code == 400

    async def test_admins_changes_with_their_reasons(self, pdeck):
        async with _client() as c:
            await _creator_guest(pdeck, c)
            assert (await _admin(c, ref=SLEEPY_REF, paused=True)).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, paused=True)).status_code == 200  # no change
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="Shop links.")).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, allow=True)).status_code == 200
            assert (await _suspend(c, True, "Look at your pages.")).status_code == 200
            assert (await _suspend(c, True, "Again.")).status_code == 200  # a new reason: told again
            assert (await _suspend(c, False)).status_code == 200
            for on in (True, True, False):
                await c.put(f"/fd/public-creators/{OWNER}", json={"trusted": on}, headers=_hdr(ADMIN))
            await _publish(c)  # the admin's own page
            assert (await _admin(c, ref=REF, on=False)).status_code == 200

            about = await _log(c, owner=OWNER)
            assert _acts(about) == ["publish", "pause", "take_down", "allow", "suspend", "suspend",
                                    "lift", "trust", "untrust"]
            by = {e["action"]: e for e in about}
            assert by["take_down"]["note"] == "Shop links." and by["take_down"]["actor"]["id"] == ADMIN
            assert by["take_down"]["slug"] == SLEEPY and by["take_down"]["owner"]["id"] == OWNER
            assert [e["note"] for e in reversed(about) if e["action"] == "suspend"] == [
                "Look at your pages.", "Again."]
            assert by["lift"]["note"] == ""
            assert by["pause"]["actor"]["id"] == ADMIN
            # One page; one kind.
            assert _acts(await _log(c, ref=REF)) == ["publish", "unpublish"]
            own = (await _log(c, ref=REF))[0]
            assert own["note"] == "" and own["owner"]["id"] == ADMIN  # an admin's own page isn't taken down
            assert _acts(await _log(c, kind="creators")) == ["take_down", "allow", "suspend", "suspend",
                                                              "lift", "trust", "untrust"]

    async def test_users_waitlist_deck_and_line(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import auth_routes

        db = pdeck.db
        async with _client() as c:
            await _mark(c, creator=True)
            await _mark(c, creator_trusted=True)
            await _mark(c, plan="premium", max_public_agents=3)
            await _mark(c, display_name="Someone else")  # not about publishing: no entry
            await _mark(c, creator=False)
            about = await _log(c, owner=OWNER)
            assert _acts(about) == ["creator_on", "trust", "limits", "creator_off"]
            limits = about[1]
            assert limits["changes"] == {"plan": [None, "premium"], "max_public_agents": [None, 3]}
            assert all(e["actor"]["id"] == ADMIN for e in about)

            await _mode(c, "selected", creators_reserved="Shop", creators_new_users=True)
            await _mode(c, "selected", creators_reserved="Shop")  # the same: no entry
            r = await c.put("/fd/public-agents/line", json={"max_running": 9}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            deck = await _log(c, kind="deck")
            assert _acts(deck) == ["deck_settings", "line_settings"]
            assert deck[1]["changes"] == {"creators_mode": ["off", "selected"],
                                          "creators_new_users": [False, True],
                                          "creators_reserved": ["", "shop"]}
            assert deck[0]["changes"] == {"max_running": [6, 9]}

            # New accounts that start as creators, and how they came.
            r = await c.post("/fd/admin/users", json={"email": "made@example.com", "password": "sixchars",
                                                      "role": "user"}, headers=_hdr(ADMIN))
            assert r.status_code == 201, r.text
            made = r.json()["user"]["id"]
            r = await c.post("/fd/admin/users", json={"email": "plain@example.com", "password": "sixchars",
                                                      "role": "user", "creator": False}, headers=_hdr(ADMIN))
            plain = r.json()["user"]["id"]
            await db.create_waitlist_entry(email="wait@example.com", password_hash=hash_password("sixchars"),
                                           display_name="wait", cohort="", referrer_name="R",
                                           referrer_email="r@example.com")
            (entry,) = (await c.get("/fd/admin/waitlist", headers=_hdr(ADMIN))).json()["entries"]
            r = await c.post(f"/fd/admin/waitlist/{entry['id']}/approve", json={}, headers=_hdr(ADMIN))
            waited = r.json()["user"]["id"]
            monkeypatch.setenv("FD_REGISTRATION_OPEN", "1")
            monkeypatch.setattr(auth_routes, "_fd_auth_enabled", lambda: True)
            r = await c.post("/fd/auth/register", json={"email": "self@example.com", "password": "sixchars"})
            assert r.status_code == 200, r.text
            signed = r.json()["user"]["id"]
            new = {e["owner"]["id"]: e for e in await _log(c, kind="creators") if e["action"] == "creator_on"}
            assert new[made]["note"] == "New account" and new[made]["actor"]["id"] == ADMIN
            assert new[waited]["note"] == "Approved from the waitlist"
            assert new[signed]["note"] == "Signed up" and new[signed]["actor"] is None  # the deck's setting
            assert plain not in new  # not a creator: nothing to say

    async def test_no_visitor_data_and_never_in_the_way(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import public_audit as audit

        db = pdeck.db
        async with _client() as c:
            token, _guest = await _sleepy_visitor(pdeck, c)
            r = await _report(c, token, conversation=True)
            assert r.status_code == 200, r.text
            (report,) = await db.list_public_reports("open")
            r = await c.put(f"/fd/public-agents/reports/{report['id']}", json={"closed": True},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            (closed,) = [e for e in await _log(c) if e["action"] == "report_closed"]
            assert closed["owner"]["id"] == OWNER and closed["slug"] == SLEEPY
            assert closed["note"] == "" and closed["changes"] == {}
            raw = json.dumps(await db.list_public_audit(limit=200))
            assert "card number" not in raw and "code" not in json.dumps(
                [e["changes"] for e in await _log(c)])

            # Long text is cut short.
            long = "word " * 200
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "settings": {"welcome": long}},
                        headers=_hdr(OWNER))
            edit = (await _log(c))[0]
            assert edit["action"] == "edit"
            assert len(edit["changes"]["welcome"][1]) <= audit.TEXT_MAX + 1
            assert edit["changes"]["welcome"][1].endswith("…")

            # A log that can't be written doesn't stop the change.
            async def broken(**_kw):
                raise RuntimeError("disk full")

            with monkeypatch.context() as m:
                m.setattr(db, "add_public_audit", broken)
                r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": True},
                                headers=_hdr(OWNER))
            assert r.status_code == 200 and (await db.get_public_agent(SLEEPY_REF))["paused"]
            assert (await _log(c))[0]["action"] == "edit"
            await audit.record(db, None, "not_an_action")  # refused quietly
            assert (await _log(c))[0]["action"] == "edit"

            # A removed account: only its id was kept.
            await _mark(c, uid=OTHER, creator=True)
            assert await db.delete_user(OTHER)
            (gone,) = [e for e in await _log(c) if e["owner"] and e["owner"]["id"] == OTHER]
            assert gone["owner"] == {"id": OTHER, "name": "", "email": "", "admin": False, "removed": True}

    async def test_paging_and_prune(self, pdeck):
        from captain_claw.flight_deck import public_audit as audit

        db = pdeck.db
        admin = await db.get_user_by_id(ADMIN)
        for n in range(5):
            await audit.record(db, admin, "trust" if n % 2 else "untrust", owner_id=OWNER)
        async with _client() as c:
            first = (await _audit(c, limit=2)).json()
            assert len(first["entries"]) == 2 and first["next"] == first["entries"][-1]["id"]
            second = (await _audit(c, limit=2, before=first["next"])).json()
            third = (await _audit(c, limit=2, before=second["next"])).json()
            ids = [e["id"] for p in (first, second, third) for e in p["entries"]]
            assert len(ids) == 5 and ids == sorted(ids, reverse=True) and third["next"] is None
            assert len((await _audit(c, limit=0)).json()["entries"]) == 1   # at least one
            # Old entries go.
            await db._db.execute("UPDATE public_audit SET at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
                                 (ids[-1],))
            await db._db.commit()
            assert await audit.prune(db) == 1
            assert [e["id"] for e in await _log(c)] == ids[:-1]


# ── Studio (C4) ──────────────────────────────────────────────────────────


async def _studio(c: httpx.AsyncClient, by: str = OWNER) -> httpx.Response:
    return await c.get("/fd/studio", headers=_hdr(by))


async def _me(c: httpx.AsyncClient, uid: str = OWNER) -> dict:
    r = await c.get("/fd/auth/me", headers=_hdr(uid))
    assert r.status_code == 200, r.text
    return r.json()


class TestStudioUnit:
    def test_who_works_in_studio(self):
        plain = {"id": OWNER, "role": "user", "metadata": "{}"}
        marked = {"id": OWNER, "role": "user", "metadata": json.dumps({"creator": True})}
        suspended = {"id": OWNER, "role": "user", "metadata": json.dumps(
            {"creator_suspended": {"reason": "Look.", "at": "2026-01-01T00:00:00Z", "by": ADMIN}})}
        admin = {"id": ADMIN, "role": "admin", "metadata": "{}"}
        guest = {"id": "g", "role": "user", "metadata": json.dumps({"public": {"ref": REF}, "creator": True})}
        assert [creators.in_studio(plain, {"creators_mode": m}) for m in creators.MODES] == [False, True, False]
        assert [creators.in_studio(marked, {"creators_mode": m}) for m in creators.MODES] == [False, True, True]
        # Admins keep the console; a page's guest never gets here.
        assert not any(creators.in_studio(admin, {"creators_mode": m}) for m in creators.MODES)
        assert not creators.in_studio(guest, {"creators_mode": "all"})
        assert not creators.in_studio(guest, {"creators_mode": "all"}, has_pages=True)
        assert not creators.in_studio(None, {"creators_mode": "all"})
        # Those who were creators keep it while the mode is on: suspended, or with pages still.
        assert creators.suspension(suspended) is not None
        assert creators.in_studio(suspended, {"creators_mode": "selected"})
        assert creators.in_studio(plain, {"creators_mode": "selected"}, has_pages=True)
        assert not creators.in_studio(plain, {"creators_mode": "off"}, has_pages=True)
        assert not creators.in_studio(suspended, {"creators_mode": "off"})


class TestStudio:
    async def test_at_sign_in(self, pdeck):
        async with _client() as c:
            off = {"on": False, "full_captain": False}
            assert (await _me(c))["studio"] == off                     # no creators mode
            await _mode(c, "selected")
            assert (await _me(c))["studio"] == off                     # not marked
            await _mark(c, creator=True)
            assert (await _me(c))["studio"] == {"on": True, "full_captain": False}
            await _mode(c, "all", creators_full_captain=True)
            assert (await _me(c))["studio"] == {"on": True, "full_captain": True}
            assert (await _me(c, ADMIN))["studio"] == off              # admins keep the console
            # No public agents on the deck: no Studio either.
            with pytest.MonkeyPatch.context() as m:
                m.setattr(pa, "PUBLIC_ENABLED", False)
                assert (await _me(c))["studio"] == off

    async def test_their_agents_public_first(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import server as srv

        db = pdeck.db
        reg = srv._load_process_registry()
        reg["zeta-run-worker"] = {**reg["legacy"], "slug": "zeta-run-worker", "name": "Zeta worker",
                                  "instance_id": "6666666666666666", "run": "run-1"}
        reg["notoken"]["asleep"] = True   # stopped for being idle: it wakes when needed
        srv._save_process_registry(reg)
        (pdeck.data / "zeta-run-worker").mkdir()
        pdeck.running.add("legacy")
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)   # mode "all"; OWNER publishes sleepy
            await _publish(c)                                # the admin's page: not theirs
            for _ in range(2):
                assert (await _admit(guest))[0]
            # A visitor who hasn't written today isn't counted.
            (quiet,) = await _owner_codes(c)
            await db.add_daily_usage(await _guest_id(db, quiet["id"]), usage_quota.today(), messages=0, tokens=10)
            r = await _studio(c)
            assert r.status_code == 200, r.text
            out = r.json()
            slugs = [a["slug"] for a in out["agents"]]
            assert slugs[0] == SLEEPY                        # public first
            assert "helper" not in slugs and "others" not in slugs   # someone else's
            assert "zeta-run-worker" not in slugs            # a run's worker
            assert {"legacy", "notoken"} <= set(slugs)
            private = [a["name"].lower() for a in out["agents"][1:]]
            assert private == sorted(private)                # then by name
            sleepy = out["agents"][0]
            assert sleepy["ref"] == SLEEPY_REF and sleepy["runtime"] == "process"
            assert sleepy["avatar_key"] == "proc-sleepy" and sleepy["status"] == "stopped"
            page = sleepy["public"]
            assert page["slug"] == SLEEPY and page["path"] == f"/a/{SLEEPY}" and page["on"]
            assert not page["paused"] and page["held"] == "" and page["taken_down"] is None
            assert page["visitors_today"] == 1 and page["replies"] == {"running": 0, "waiting": 0}
            legacy = next(a for a in out["agents"] if a["slug"] == "legacy")
            assert legacy["public"] is None and legacy["status"] == "running"
            assert next(a for a in out["agents"] if a["slug"] == "notoken")["status"] == "asleep"
            # Their use against their plan (the free plan: one page, two replies at once).
            u = out["usage"]
            assert u["pages"] == {"public": 1, "cap": 1}
            assert u["replies"] == {"running": 0, "waiting": 0, "cap": 2}
            assert u["visitors_today"] == 1
            assert u["pot"]["messages"]["used"] == 2 and not u["pot"]["exempt"]
            assert set(u["spend_today"]) == {"usd", "unpriced_tokens"}
            # What teaching their agents may spend today, apart from their own allowance.
            assert u["training"]["tokens"] == {"used": 0, "remaining": 2_000_000, "limit": 2_000_000}
            assert not u["training"]["blocked"] and not u["training"]["exempt"]
            assert out["mode"] == "all" and out["full_captain"] is False
            assert out["publishing"]["may"] and out["publishing"]["live"] == 1
            # Nobody else's visitors on their page's count.
            assert (await db.count_visitors_by_agent(OTHER, usage_quota.today())) == {}

    async def test_page_states(self, pdeck):
        async with _client() as c:
            await _creator_guest(pdeck, c)

            async def page() -> dict:
                r = await _studio(c)
                assert r.status_code == 200, r.text
                return next(a for a in r.json()["agents"] if a["slug"] == SLEEPY)["public"]

            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": True}, headers=_hdr(OWNER))
            assert (await page())["paused"]
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": False}, headers=_hdr(OWNER))
            assert (await _suspend(c, True, "Look at your pages.")).status_code == 200
            assert (await page())["held"] == "suspended"
            assert (await _suspend(c, False)).status_code == 200
            assert (await page())["held"] == ""
            assert (await _admin(c, ref=SLEEPY_REF, on=False, reason="Shop links.")).status_code == 200
            down = await page()
            assert not down["on"] and down["taken_down"]["reason"] == "Shop links."

    async def test_models_never_keys(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import basna_routes

        async def tier_set(_db, uid):
            assert uid == OWNER
            return {"source": "own", "name": "Mine", "tiers": {
                "balanced": {"model": "maker/model-b", "provider": "maker", "api_key": "sk-secret-b"},
                "fast": {"model": "", "api_key": "sk-secret-f"},       # no model: not offered
                "micro": {"model": "maker/tiny", "api_key": "sk-secret-m"},  # housekeeping only
            }}

        monkeypatch.setattr(basna_routes, "owner_tier_set", tier_set)
        async with _client() as c:
            await _mode(c, "all")
            r = await _studio(c)
            assert r.status_code == 200, r.text
            assert "sk-secret" not in r.text
            out = r.json()
            assert out["keys"] == "own"
            assert out["tiers"] == [{"id": "balanced", "label": "Balanced", "use": out["tiers"][0]["use"],
                                     "model": "maker/model-b"}]

            async def broken(_db, _uid):
                raise RuntimeError("no settings")

            monkeypatch.setattr(basna_routes, "owner_tier_set", broken)
            out = (await _studio(c)).json()
            assert out["tiers"] == [] and out["keys"] == "none"

    async def test_who_may_open_it(self, pdeck):
        async with _client() as c:
            assert (await _studio(c)).status_code == 403              # no creators mode
            assert (await _studio(c, ADMIN)).status_code == 200       # admins may look
            await _mode(c, "selected")
            r = await _studio(c, MEMBER)
            assert r.status_code == 403 and r.json()["detail"] == par.STUDIO_DETAIL
            await _mark(c, creator=True)
            assert (await _owner_publish(c)).status_code == 200
            await _mark(c, creator=False)
            assert (await _studio(c)).status_code == 200              # their page is still theirs
            await _mark(c, uid=OTHER, creator=True)
            assert (await _suspend(c, True, "Look.", uid=OTHER)).status_code == 200
            await _mark(c, uid=OTHER, creator=False)
            assert (await _studio(c, OTHER)).status_code == 200       # suspended: still theirs to see
            await _mode(c, "off")
            assert (await _studio(c)).status_code == 403
            # A page's guest never.
            await _mode(c, "all")
            await _mark(c, creator=True)
            (code,) = await _owner_codes(c)
            token = (await _redeem(c, code["code"], slug=SLEEPY, remember=False)).json()["token"]
            assert (await c.get("/fd/studio", headers=_bearer(token))).status_code in (401, 403)

    async def test_full_captain_setting(self, pdeck):
        async with _client() as c:
            r = await c.put("/fd/admin/config", json={"creators_full_captain": True}, headers=_hdr(OWNER))
            assert r.status_code == 403
            assert (await _mode(c, "all"))["creators_full_captain"] is False   # off until an admin turns it on
            assert (await _mode(c, "all", creators_full_captain=True))["creators_full_captain"] is True
            r = await c.get("/fd/admin/config", headers=_hdr(ADMIN))
            assert r.json()["creators_full_captain"] is True
            assert (await _studio(c)).json()["full_captain"] is True
            changes = [e["changes"] for e in await _log(c, kind="deck")]
            assert {"creators_full_captain": [False, True]} in changes


# ── Creator pages (C5) ───────────────────────────────────────────────────

# The smallest PNG there is: the bytes a real picture starts with, and a body.
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


def _png_url(raw: bytes = PNG) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(raw).decode()


async def _profile(c: httpx.AsyncClient, by: str = OWNER, **change) -> httpx.Response:
    return await c.put("/fd/studio/profile", json=change, headers=_hdr(by))


async def _creator_page(c: httpx.AsyncClient, handle: str) -> httpx.Response:
    return await c.get(f"/fd/public/creators/{handle}")


def _legacy_ref() -> str:
    from captain_claw.flight_deck import agent_sharing as sharing
    from captain_claw.flight_deck import server as srv

    return sharing.process_ref("legacy", srv._load_process_registry()["legacy"])


async def _two_pages(env, c: httpx.AsyncClient) -> str:
    """OWNER, a creator with room for three pages, publishes sleepy, then
    legacy (both let anyone in): legacy's ref."""
    env.running.add("legacy")
    await _mode(c, "all", instance_name="Test Deck")
    await _mark(c, plan="premium", max_public_agents=3)
    auto = {"on": True, "messages_per_day": 20, "tokens_per_day": 0, "per_day": 0, "expires_days": 0}
    assert (await _owner_publish(c, auto_codes=auto)).status_code == 200
    legacy = _legacy_ref()
    r = await c.put("/fd/public-agents", json={"ref": legacy, "on": True, "slug": "legacy-desk",
                                               "auto_codes": auto, "settings": {"title": "Legacy desk"}},
                    headers=_hdr(OWNER))
    assert r.status_code == 200, r.text
    return legacy


class TestCreatorPagesUnit:
    def test_handles(self):
        from captain_claw.flight_deck import creator_pages as cp

        cfg = {"instance_name": "Test Deck"}
        assert cp.clean_handle("Ana-Desk", cfg, admin=False) == "ana-desk"
        assert cp.clean_handle("", cfg, admin=False) == "" and cp.clean_handle(None, cfg, admin=False) == ""
        for bad in ("a--b", "-ana", "ana desk", "x" * 49, "api", 7):
            with pytest.raises(ValueError):
                cp.clean_handle(bad, cfg, admin=False)
        # The deck's words and name are kept for it, except for its admins.
        for kept in ("support", "the-official-desk", "test-deck", "help"):
            with pytest.raises(ValueError, match="kept for the deck"):
                cp.clean_handle(kept, cfg, admin=False)
            assert cp.clean_handle(kept, cfg, admin=True) == kept

    def test_bio_and_picture(self):
        from captain_claw.flight_deck import creator_pages as cp

        assert cp.clean_bio("  I make\n agents   for shops ") == "I make agents for shops"
        assert len(cp.clean_bio("x" * 500)) == cp.BIO_MAX
        with pytest.raises(ValueError):
            cp.clean_bio(3)
        assert cp.clean_picture({"emoji": " 🦊 "}) == ({"emoji": "🦊"}, "")
        assert cp.clean_picture({}) == ({}, "") and cp.clean_picture(None) == ({}, "")
        picture, image = cp.clean_picture({"image": _png_url()})
        assert set(picture) == {"image"} and len(picture["image"]) == 32
        assert image.startswith("image/png;")
        for bad in ({"image": "data:image/svg+xml;base64,PHN2Zz4="},          # never SVG
                    {"image": "data:image/png;base64," + "QUJD"},             # not a PNG's bytes
                    {"image": _png_url(PNG * 20_000)},                        # too large
                    {"image": "0123456789abcdef0123456789abcdef"},            # someone's picture id
                    {"emoji": "x" * 40}, "🦊"):
            with pytest.raises(ValueError):
                cp.clean_picture(bad)
        assert cp.load_picture('{"image": "../x"}') == {} and cp.load_picture("nope") == {}


class TestCreatorPages:
    async def test_a_handle_is_one_creators_and_held_when_let_go(self, pdeck, monkeypatch):
        from datetime import timedelta

        from captain_claw.flight_deck import creator_pages as cp

        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            await _mode(c, "all")
            r = await _profile(c, handle="olga")
            assert r.status_code == 200, r.text
            assert r.json()["handle"] == "olga" and r.json()["path"] == "/u/olga"
            assert (await _creator_page(c, "olga")).json()["name"] == "Olga Owner"
            # Someone else can't take it, in any case.
            r = await _profile(c, OTHER, handle="OLGA")
            assert r.status_code == 409 and r.json()["detail"] == cp.TAKEN_DETAIL
            # Let go, it stays hers for a while, and its address leads to the new one.
            assert (await _profile(c, handle="olga-makes")).json()["handle"] == "olga-makes"
            assert (await _profile(c, OTHER, handle="olga")).status_code == 409
            assert (await _creator_page(c, "olga")).json() == {"moved": "olga-makes"}
            held = (await c.get("/fd/studio/profile", headers=_hdr(OWNER))).json()["held"]
            assert [h["handle"] for h in held] == ["olga"]
            # She may take it back.
            assert (await _profile(c, handle="olga")).json()["handle"] == "olga"
            assert (await _creator_page(c, "olga-makes")).json() == {"moved": "olga"}
            assert (await _profile(c, handle="olga-makes")).status_code == 200
            # Past the hold, it's anyone's: its old address leads nowhere first.
            real_now = cp._now
            monkeypatch.setattr(cp, "_now", lambda: real_now() + cp.HOLD + timedelta(minutes=1))
            assert (await _creator_page(c, "olga")).status_code == 404
            assert (await _profile(c, OTHER, handle="olga")).status_code == 200
            assert (await _creator_page(c, "olga")).json()["name"] != "Olga Owner"
            # Each change is in the audit log, the creator as the one who acted.
            entries = [e for e in await _log(c, kind="creators") if e["action"] == "handle"]
            assert entries[-1]["changes"] == {"handle": [None, "olga"]}
            assert {"handle": ["olga", "olga-makes"]} in [e["changes"] for e in entries]
            assert all(e["actor"]["id"] == e["owner"]["id"] for e in entries)

    async def test_changes_are_limited(self, pdeck, monkeypatch):
        from datetime import timedelta

        from captain_claw.flight_deck import creator_pages as cp

        async with _client() as c:
            await _mode(c, "all")
            assert (await _profile(c, handle="olga")).status_code == 200      # the first isn't a change
            for h in ("olga-1", "olga-2", "olga-3"):
                assert (await _profile(c, handle=h)).status_code == 200
            p = (await c.get("/fd/studio/profile", headers=_hdr(OWNER))).json()
            assert p["next_change"] and p["changes"] == {"max": 3, "days": 30, "hold_days": 30}
            r = await _profile(c, handle="olga-4")
            assert r.status_code == 429 and "3 times in 30 days" in r.json()["detail"]
            assert (await _profile(c, handle="")).status_code == 429          # taking it away is a change
            assert (await _profile(c, bio="Still here")).status_code == 200   # the rest isn't
            assert (await _profile(c, handle="olga-3")).status_code == 200    # nor keeping it
            real_now = cp._now
            monkeypatch.setattr(cp, "_now", lambda: real_now() + cp.WINDOW + timedelta(minutes=1))
            assert (await _profile(c, handle="olga-4")).status_code == 200

    async def test_who_may_have_one(self, pdeck):
        async with _client() as c:
            await _mode(c, "selected")
            # Not a creator: no Studio, so no page.
            assert (await c.get("/fd/studio/profile", headers=_hdr(OWNER))).status_code == 403
            assert (await _profile(c, handle="olga")).status_code == 403
            await _mark(c, creator=True)
            r = await _profile(c, handle="support")
            assert r.status_code == 400 and r.json()["detail"] == creators.RESERVED_DETAIL
            assert (await _profile(c, handle="olga")).status_code == 200
            # Suspended: no changes; their page goes until it's lifted.
            assert (await _suspend(c, True, "Look.")).status_code == 200
            r = await _profile(c, bio="hi")
            assert r.status_code == 403 and r.json()["detail"] == creators.SUSPENDED_DETAIL
            assert (await _creator_page(c, "olga")).status_code == 404
            assert (await _suspend(c, False)).status_code == 200
            # No longer a creator but with a page still: Studio, but no changes.
            assert (await _owner_publish(c)).status_code == 200
            await _mark(c, creator=False)
            r = await _profile(c, bio="hi")
            assert r.status_code == 403 and r.json()["detail"] == creators.NOT_CREATOR_DETAIL
            await _mark(c, creator=True)
            # An admin may take the deck's words.
            assert (await _profile(c, ADMIN, handle="support")).status_code == 200
            assert (await _creator_page(c, "support")).status_code == 200
            # A page's guest never.
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            (code,) = await _owner_codes(c)
            token = (await _redeem(c, code["code"], slug=SLEEPY, remember=False)).json()["token"]
            r = await c.put("/fd/studio/profile", json={"handle": "guest"}, headers=_bearer(token))
            assert r.status_code in (401, 403)

    async def test_the_page_shows_only_their_listed_open_agents(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            legacy = await _two_pages(pdeck, c)
            await _publish(c)                                    # the admin's: not on her page
            r = await _profile(c, handle="olga", bio="Agents for small shops", picture={"emoji": "🦊"})
            assert r.status_code == 200, r.text
            r = await _creator_page(c, "olga")
            assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
            view = r.json()
            assert {k: view[k] for k in ("handle", "path", "name", "bio", "picture", "deck")} == {
                "handle": "olga", "path": "/u/olga", "name": "Olga Owner", "bio": "Agents for small shops",
                "picture": {"emoji": "🦊"}, "deck": "Test Deck"}
            assert [a["slug"] for a in view["agents"]] == [SLEEPY, "legacy-desk"]
            assert view["agents"][1]["title"] == "Legacy desk" and view["agents"][1]["auto"] is True
            assert view["agents"][0]["path"] == f"/a/{SLEEPY}"
            # Only what anyone may see: no account, email or agent ref.
            for secret in ("olga@", OWNER, SLEEPY_REF, legacy, "u-"):
                assert secret not in r.text
            # Off her page, paused or private: not shown.
            await c.put("/fd/public-agents", json={"ref": legacy, "listed": False}, headers=_hdr(OWNER))
            assert [a["slug"] for a in (await _creator_page(c, "olga")).json()["agents"]] == [SLEEPY]
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "paused": True}, headers=_hdr(OWNER))
            assert (await _creator_page(c, "olga")).json()["agents"] == []
            # No page there, all the same way: unknown, a bad address, mode off, public agents off.
            gone = (await _creator_page(c, "nobody")).json()
            assert gone == {"detail": par.CREATOR_GONE}
            assert (await _creator_page(c, "Bad Handle")).json() == gone
            await _mode(c, "off")
            assert (await _creator_page(c, "olga")).json() == gone
            await _mode(c, "all")
            monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
            assert (await _creator_page(c, "olga")).status_code == 404

    async def test_the_shell_and_picture(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        static = pdeck.data / "static"
        static.mkdir(exist_ok=True)
        (static / par.PUBLIC_PAGE).write_text(
            '<html><head><title>Agent</title><link rel="icon" href="/icon-96.png" /></head></html>')
        monkeypatch.setattr(par, "STATIC_DIR", static)
        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            assert (await _profile(c, handle="olga", picture={"image": _png_url()})).status_code == 200
            view = (await _creator_page(c, "olga")).json()
            pic = view["picture"]["image"]
            assert pic.startswith("/fd/public/creators/olga/picture?v=")
            r = await c.get(pic)
            assert r.status_code == 200 and r.content == PNG and r.headers["content-type"] == "image/png"
            assert "sandbox" in r.headers["content-security-policy"]
            assert "immutable" in r.headers["cache-control"]
            # The shell wears her name and picture; an unknown address the plain shell.
            r = await c.get("/u/olga")
            assert r.status_code == 200 and "<title>Olga Owner · Test Deck</title>" in r.text
            assert 'href="/fd/public/creators/olga/picture?v=' in r.text
            assert "<title>Agent</title>" in (await c.get("/u/nobody")).text
            # Her agents' pictures are their own: changing one never takes hers away.
            assert (await _profile(c, picture={"emoji": "🦊"})).status_code == 200
            assert (await c.get("/fd/public/creators/olga/picture")).status_code == 404
            assert (await _profile(c, picture={"image": "data:text/html;base64,PGI+"})).status_code == 400

    async def test_a_shared_link_shows_her_picture(self, pdeck, monkeypatch):
        """A creator page's link in a chat app or on a social site: her name,
        bio and picture (a square PNG of it), never the deck's icon as hers."""
        import io

        from PIL import Image

        from test_flight_deck.test_public_agents import _real_png

        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        monkeypatch.delenv("FD_PUBLIC_URL", raising=False)
        static = pdeck.data / "static"
        static.mkdir(exist_ok=True)
        (static / par.PUBLIC_PAGE).write_text(
            '<html><head><title>Agent</title><link rel="icon" href="/icon-96.png" />'
            '<link rel="apple-touch-icon" href="/apple-touch-icon.png" /></head></html>')
        monkeypatch.setattr(par, "STATIC_DIR", static)
        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            r = await _profile(c, handle="olga", bio='Agents for "small" shops',
                               picture={"image": _png_url(_real_png((20, 120, 200, 255)))})
            assert r.status_code == 200, r.text
            page = (await c.get("/u/olga")).text
            touch = re.search(r'<link rel="apple-touch-icon" href="([^"]+)"', page).group(1)
            assert touch.startswith("/fd/public/creators/olga/icon-180.png?v=")
            v = touch.split("?v=")[1]
            assert '<meta property="og:title" content="Olga Owner · Test Deck" />' in page
            assert '<meta property="og:site_name" content="Test Deck" />' in page
            assert '<meta property="og:description" content="Agents for &quot;small&quot; shops" />' in page
            assert '<meta property="og:url" content="http://fd.test/u/olga" />' in page
            image = f"http://fd.test/fd/public/creators/olga/icon-512.png?v={v}"
            assert f'<meta property="og:image" content="{image}" />' in page

            r = await c.get(image.removeprefix("http://fd.test"))
            assert r.status_code == 200 and r.headers["content-type"] == "image/png"
            assert "immutable" in r.headers["cache-control"] and "sandbox" in r.headers["content-security-policy"]
            icon = Image.open(io.BytesIO(r.content))
            assert icon.size == (512, 512) and icon.mode == "RGB"
            assert icon.getpixel((256, 256)) == (20, 120, 200)
            assert (await c.get("/fd/public/creators/olga/icon-64.png")).status_code == 404
            assert (await c.get("/fd/public/creators/nobody/icon-512.png")).status_code == 404

            # The deck's public address wins; a forwarded host only when it's this deck's.
            r = await c.get("/u/olga", headers={"x-forwarded-proto": "https",
                                                "x-forwarded-host": "evil.example"})
            assert "evil.example" not in r.text and 'content="http://fd.test/u/olga"' in r.text
            r = await c.get("/u/olga", headers={"x-forwarded-proto": "https",
                                                "x-forwarded-host": "localhost:8443"})
            assert 'content="https://localhost:8443/u/olga"' in r.text
            monkeypatch.setenv("FD_PUBLIC_URL", "https://studio.example/")
            page = (await c.get("/u/olga")).text
            assert f'content="https://studio.example/fd/public/creators/olga/icon-512.png?v={v}"' in page

            # No picture: her name in the preview, no image, the deck's home-screen icon.
            assert (await _profile(c, picture={})).status_code == 200
            page = (await c.get("/u/olga")).text
            assert "og:title" in page and "og:image" not in page
            assert '<link rel="apple-touch-icon" href="/apple-touch-icon.png" />' in page
            assert (await c.get("/fd/public/creators/olga/icon-512.png")).status_code == 404
            # An address with no page: the plain shell, nothing to preview.
            assert "og:" not in (await c.get("/u/nobody")).text

    async def test_a_page_names_its_maker_with_a_link(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _profile(c, handle="olga")).status_code == 200
            page = (await c.get(f"/fd/public/a/{SLEEPY}")).json()
            assert page["made_by"] == {"name": "Olga Owner", "deck": "Test Deck", "path": "/u/olga"}
            assert (await _owner_state(c))["publishing"]["handle"] == "olga"
            assert (await _studio(c)).json()["page"]["path"] == "/u/olga"
            assert (await _profile(c, handle="")).status_code == 200
            assert (await c.get(f"/fd/public/a/{SLEEPY}")).json()["made_by"]["path"] == ""

    async def test_a_renamed_agents_page_follows(self, pdeck, monkeypatch):
        """Renamed (Studio's Name, the kiosk's Rename), an agent's page that
        showed its old name shows the new one; a name of the page's own stays."""
        from captain_claw.flight_deck import server as srv

        async def rename(name: str) -> None:
            r = await c.post(f"/fd/processes/{SLEEPY}/identity", json={"name": name}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text

        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            old = srv._load_process_registry()[SLEEPY]["name"]
            assert (await _owner_publish(c, settings={"title": old})).status_code == 200
            slug = (await _owner_state(c))["public"]["slug"]
            await rename("  Night   owl ")
            assert (await _owner_state(c))["public"]["settings"]["title"] == "Night owl"
            assert (await c.get(f"/fd/public/a/{slug}")).json()["title"] == "Night owl"
            # Its own name stays; only the agent's changes.
            assert (await _owner_publish(c, settings={"title": "Owl desk"})).status_code == 200
            await rename("Barn owl")
            assert srv._load_process_registry()[SLEEPY]["name"] == "Barn owl"
            assert (await _owner_state(c))["public"]["settings"]["title"] == "Owl desk"
            assert (await c.get(f"/fd/public/a/{slug}")).json()["title"] == "Owl desk"

    async def test_powered_by_follows_the_decks_branding(self, pdeck, monkeypatch):
        """"Powered by Captain" on the agent and creator pages, as on the
        sign-in page, until an admin turns it off there."""
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            await _mode(c, "all", instance_name="Test Deck")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _profile(c, handle="olga")).status_code == 200
            await _publish(c)
            pages = (f"/fd/public/a/{SLEEPY}", "/fd/public/a/helper", "/fd/public/creators/olga")
            for path in pages:
                assert (await c.get(path)).json()["powered_by"] is True, path
            await _mode(c, "all", show_powered_by=False)
            for path in pages:
                assert (await c.get(path)).json()["powered_by"] is False, path

    async def test_the_sign_in_page_shows_featured_creators_pages(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)

        async def shown() -> list[str]:
            return [a["slug"] for a in (await c.get("/fd/public/agents")).json()["agents"]]

        async def console_row() -> dict:
            r = await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))
            return next(a for a in r.json()["agents"] if a["ref"] == SLEEPY_REF)

        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            await _publish(c)
            assert await shown() == ["helper"]
            # Only an admin features, and only a creator's page.
            assert (await _admin(c, by=OWNER, ref=SLEEPY_REF, featured=True)).status_code == 403
            r = await _admin(c, ref=REF, featured=True)
            assert r.status_code == 400 and r.json()["detail"] == par.FEATURE_ADMIN_DETAIL
            assert (await _admin(c, ref=SLEEPY_REF, featured=True)).status_code == 200
            assert set(await shown()) == {"helper", SLEEPY}
            row = await console_row()
            assert row["featured"] is True and row["listed"] is True
            assert (await _admin(c, ref=SLEEPY_REF, featured=True)).status_code == 200   # no change, no entry
            # The creator keeps it off their page: off the sign-in page too.
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "listed": False}, headers=_hdr(OWNER))
            assert await shown() == ["helper"]
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "listed": True}, headers=_hdr(OWNER))
            assert set(await shown()) == {"helper", SLEEPY}
            # Featuring ends with the page.
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": False}, headers=_hdr(OWNER))
            assert (await _owner_publish(c)).status_code == 200
            assert await shown() == ["helper"] and (await console_row())["featured"] is False
            assert (await _admin(c, ref=SLEEPY_REF, featured=True)).status_code == 200
            assert (await _admin(c, ref=SLEEPY_REF, featured=False)).status_code == 200
            assert await shown() == ["helper"]
            acts = [e["action"] for e in await _log(c, kind="publishing") if e["action"].endswith("feature")]
            assert acts == ["unfeature", "feature", "feature"]                  # newest first
            # The owner hears of it.
            titles = [n["title"] for n in await pdeck.db.list_notifications(OWNER)]
            assert sum("on the deck’s sign-in page" in t for t in titles) == 2
            assert sum("off the deck’s sign-in page" in t for t in titles) == 1

    async def test_one_code_across_a_creators_agents(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            legacy = await _two_pages(pdeck, c)
            assert (await _profile(c, handle="olga")).status_code == 200
            view = (await _creator_page(c, "olga")).json()
            first, second = (a["slug"] for a in view["agents"])
            # A visitor picks the first agent on her page and starts...
            r = await c.post(f"/fd/public/a/{first}/start", json={"remember": True})
            assert r.status_code == 200, r.text
            token, me = r.json()["token"], r.json()["me"]
            assert [a["slug"] for a in me["more"]] == [second]
            # ...then goes to the second with the same code.
            r = await c.post(f"/fd/public/a/{first}/join", json={"to": second}, headers=_bearer(token))
            assert r.status_code == 200 and r.json()["path"] == f"/a/{second}"
            r = await c.post(f"/fd/public/a/{second}/refresh")
            assert r.status_code == 200, r.text
            assert {a["slug"] for a in r.json()["me"]["agents"]} == {first, second}
            codes = [cd for cd in (await pdeck.db.list_public_codes(SLEEPY_REF, OWNER, usage_quota.today()))]
            assert len(codes) == 1 and set(pa.code_refs(codes[0])) == {SLEEPY_REF, legacy}
            # Never to someone else's agent, listed or not.
            await _publish(c)
            r = await c.post(f"/fd/public/a/{second}/join", json={"to": "helper"},
                             headers=_bearer(r.json()["token"]))
            assert r.status_code == 404

    async def test_kept_briefly_but_fresh_after_a_change(self, pdeck, monkeypatch):
        async with _client() as c:
            await _mode(c, "all")
            assert (await _owner_publish(c)).status_code == 200
            assert (await _profile(c, handle="olga", bio="One")).status_code == 200
            assert (await _creator_page(c, "olga")).json()["bio"] == "One"
            # Kept a few seconds for everyone, like the sign-in page's list...
            await pdeck.db.set_creator_profile(OWNER, bio="Behind its back")
            assert (await _creator_page(c, "olga")).json()["bio"] == "One"
            # ...but her own changes, and her pages', show at once.
            assert (await _profile(c, bio="Two")).status_code == 200
            assert (await _creator_page(c, "olga")).json()["bio"] == "Two"
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "listed": False}, headers=_hdr(OWNER))
            assert (await _creator_page(c, "olga")).json()["agents"] == []

    async def test_a_removed_accounts_handle_is_held(self, pdeck, monkeypatch):
        from datetime import timedelta

        from captain_claw.flight_deck import creator_pages as cp

        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            await _mode(c, "all")
            assert (await _profile(c, handle="olga")).status_code == 200
            assert await pdeck.db.delete_user(OWNER)
            assert (await _creator_page(c, "olga")).status_code == 404
            assert (await _profile(c, OTHER, handle="olga")).status_code == 409
            real_now = cp._now
            monkeypatch.setattr(cp, "_now", lambda: real_now() + cp.HOLD + timedelta(minutes=1))
            assert (await _profile(c, OTHER, handle="olga")).status_code == 200


# ── Terms, visitors' data (C7) ───────────────────────────────────────────


from datetime import UTC, datetime, timedelta  # noqa: E402

from captain_claw.flight_deck import shared_workspace as sw  # noqa: E402
from captain_claw.flight_deck import visitor_retention as vr  # noqa: E402
from test_flight_deck import test_public_agents as tpa  # noqa: E402

NEW_TERMS = "Our terms\n\n1. Be kind to visitors.\n\n\n\n2. Nothing harmful."
DELETED_TOLD = "A visitor deleted their data on “Ask Ana”"


async def _terms(c: httpx.AsyncClient, by: str = OWNER) -> dict:
    r = await c.get("/fd/studio/terms", headers=_hdr(by))
    assert r.status_code == 200, r.text
    return r.json()


async def _accept(c: httpx.AsyncClient, version: int, by: str = OWNER) -> httpx.Response:
    return await c.post("/fd/studio/terms", json={"version": version}, headers=_hdr(by))


class TestTermsUnit:
    async def test_versions(self, pdeck):
        from captain_claw.flight_deck import creator_terms as ct

        db = pdeck.db
        now = await ct.current(db)
        assert (now["version"], now["custom"], now["at"]) == (1, False, "")
        assert now["text"].startswith("Terms for creators")
        assert await ct.save(db, ct.DEFAULT_TEXT, "admin-1") is None   # the same text: no new version
        assert await ct.save(db, NEW_TERMS, "admin-1") == (1, 2)
        assert await ct.save(db, NEW_TERMS + "\n\n", "admin-1") is None
        now = await ct.current(db)
        assert now["text"] == "Our terms\n\n1. Be kind to visitors.\n\n2. Nothing harmful."
        assert now["custom"] and now["version"] == 2 and now["at"]
        assert await ct.save(db, "   ", "admin-1") == (2, 3)          # back to the default: a new version
        assert not (await ct.current(db))["custom"]
        with pytest.raises(ValueError):
            ct.clean_text("x" * (ct.TEXT_MAX + 1))
        with pytest.raises(ValueError):
            ct.clean_text(["terms"])

    async def test_who_accepts(self, pdeck, terms_gate):
        from captain_claw.flight_deck import creator_terms as ct

        db = pdeck.db
        admin = await db.get_user_by_id(ADMIN)
        guest = {"id": "g", "role": "user", "metadata": json.dumps({"public": {"ref": REF}})}
        assert not ct.bound(admin) and not ct.bound(guest) and not ct.bound(None)
        assert await ct.needed(db, admin) == 0 and await ct.needed(db, guest) == 0
        owner = await db.get_user_by_id(OWNER)
        assert await ct.needed(db, owner) == 1
        with pytest.raises(ValueError, match="changed"):
            await ct.accept(db, owner, 2)                               # not the current version
        stored = await ct.accept(db, owner, 1)
        assert stored["version"] == 1 and stored["at"]
        assert await ct.needed(db, await db.get_user_by_id(OWNER)) == 0
        await ct.save(db, NEW_TERMS, ADMIN)
        assert await ct.needed(db, await db.get_user_by_id(OWNER)) == 2


class TestTerms:
    async def test_accepted_before_the_first_page_and_again_after_a_change(self, pdeck, terms_gate):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            r = await _owner_publish(c)
            assert r.status_code == 403, r.text
            assert r.json()["detail"] == {"code": "terms", "message": creator_terms.TERMS_DETAIL, "version": 1}
            assert (await db.get_public_agent(SLEEPY_REF)) is None
            assert (await _owner_state(c))["publishing"]["terms"] == {"version": 1, "accepted": None, "needed": True}
            shown = await _terms(c)
            assert shown["needed"] and shown["accepted"] is None and shown["version"] == 1
            assert shown["text"].startswith("Terms for creators")

            r = await _accept(c, 1)
            assert r.status_code == 200, r.text
            assert r.json()["needed"] is False and r.json()["accepted"]["version"] == 1
            assert (await _owner_publish(c)).status_code == 200

            # An admin changes them: a new version; the live page stays up.
            r = await c.put("/fd/admin/config", json={"creators_terms": NEW_TERMS}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            cfg = r.json()
            assert (cfg["creators_terms_version"], cfg["creators_terms_custom"]) == (2, True)
            assert cfg["creators_terms"].startswith("Our terms")
            stored = json.loads(await db.get_system_setting("fd:system-config"))
            assert not any(k.startswith("creators_terms") for k in stored)     # kept apart from the config
            assert (await db.get_public_agent(SLEEPY_REF))["enabled"]
            # The next publish waits for them.
            await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": False}, headers=_hdr(OWNER))
            r = await _owner_publish(c)
            assert r.status_code == 403 and r.json()["detail"]["version"] == 2
            # Accepting the version they read before is refused, with the new one to read.
            r = await _accept(c, 1)
            assert r.status_code == 409
            assert r.json()["detail"]["code"] == "terms_changed" and r.json()["detail"]["version"] == 2
            assert (await _accept(c, 2)).status_code == 200
            assert (await _owner_publish(c)).status_code == 200

            # The Creators page shows the version they accepted.
            page = (await _creators(c)).json()
            (row,) = [x for x in page["creators"] if x["id"] == OWNER]
            assert page["terms_version"] == 2
            assert row["terms"]["current"] is True and row["terms"]["accepted"]["version"] == 2

            # The audit log: who accepted which version; the deck's change as versions, not text.
            entries = await _log(c)
            acts = _acts(entries)
            assert acts.count("terms_accepted") == 2 and acts.count("terms") == 1
            (change,) = [e for e in entries if e["action"] == "terms"]
            assert change["kind"] == "deck" and change["changes"] == {"version": [1, 2]}
            assert "Be kind" not in json.dumps(entries)
            accepted = [e for e in entries if e["action"] == "terms_accepted"]
            assert accepted[0]["changes"] == {"version": [1, 2]} and accepted[0]["kind"] == "creators"

    async def test_admins_publish_without_them(self, pdeck, terms_gate):
        async with _client() as c:
            await _publish(c)                                           # an admin's own page
            r = await _accept(c, 1, by=ADMIN)
            assert r.status_code == 400 and r.json()["detail"] == par.TERMS_ADMIN_DETAIL
            assert (await _terms(c, ADMIN))["needed"] is False

    async def test_blank_terms_are_the_default_again(self, pdeck, terms_gate):
        async with _client() as c:
            await c.put("/fd/admin/config", json={"creators_terms": NEW_TERMS}, headers=_hdr(ADMIN))
            cfg = (await c.put("/fd/admin/config", json={"creators_terms": ""}, headers=_hdr(ADMIN))).json()
            assert (cfg["creators_terms_version"], cfg["creators_terms_custom"]) == (3, False)
            assert cfg["creators_terms"].startswith("Terms for creators")
            r = await c.put("/fd/admin/config", json={"creators_terms": "x" * 20_001}, headers=_hdr(ADMIN))
            assert r.status_code == 400


def _seen_bodies(monkeypatch) -> list:
    """Every call Flight Deck makes to an agent: ``(slug, guest, path, body)``."""
    calls: list = []

    async def call_agent(db, user, rec, method, path, *, json_body=None, timeout=0, **kw):
        calls.append((rec.slug, str(user["id"]), path, json_body))
        return SimpleNamespace(json=lambda: {"ok": True, "sessions": 1, "topics": 0})

    monkeypatch.setattr(sw, "call_agent", call_agent)
    return calls


async def _guest_rows(db, gid: str) -> dict[str, int]:
    """How many rows the deck keeps for one guest, table by table."""
    out = {}
    for table, col in (("users", "id"), ("public_codes", "user_id"), ("public_visitor_notes", "guest_id"),
                       ("user_settings", "user_id"), ("daily_usage", "user_id"), ("usage_logs", "user_id"),
                       ("notifications", "user_id"), ("line_items", "user_id"), ("line_cursors", "user_id")):
        rows = await db._db.execute_fetchall(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (gid,))
        out[table] = int(rows[0][0])
    return out


class TestDeleteMyData:
    async def test_nothing_of_theirs_is_left(self, pdeck, monkeypatch):
        """Their conversations, files, tables, memory notes and scheduled tasks
        on every agent their code opens, their code and what the deck kept of
        them; their report keeps only the reason."""
        from captain_claw.flight_deck import public_schedules

        db = pdeck.db
        seen: list = []
        tpa.TestDeletedCodePurge._fake_agent(monkeypatch, seen)
        schedules: list = []
        monkeypatch.setattr(public_schedules, "delete_all", lambda gid: schedules.append(gid))
        async with _client() as c:
            await tpa._publish_both(c)
            mine, other = await _codes(c, 2, also=[SLEEPY_REF])
            r = await _redeem(c, mine["code"], remember=True)           # a token, and this page's cookie
            token = r.json()["token"]
            gid = await _guest_id(db, mine["id"])
            other_gid = await _guest_id(db, other["id"])
            assert (await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Mira"}, headers=_bearer(token))).status_code == 200
            r = await c.post(f"/fd/public/a/{SLUG}/memory", json={"text": "I keep a monthly budget"},
                             headers=_bearer(token))
            assert r.status_code == 200, r.text
            report = await db.add_public_report(agent_ref=REF, owner_id=ADMIN, guest_id=gid, code_id=mine["id"],
                                                visitor="Mira", slug=SLUG, title="Ask Ana",
                                                reason="It asked for my card number.",
                                                conversation=json.dumps({"id": "s-1", "items": []}))
            now = datetime.now(UTC).isoformat()
            for sql, args in (
                ("INSERT INTO user_settings (user_id, key, value, updated_at) VALUES (?, 'fd:visitor-push', '[]', ?)", (gid, now)),
                ("INSERT INTO daily_usage (user_id, day, messages, tokens, updated_at) VALUES (?, '2026-12-08', 3, 900, ?)", (gid, now)),
                ("INSERT INTO usage_logs (user_id, event_type, detail, created_at) VALUES (?, 'chat', '{}', ?)", (gid, now)),
                ("INSERT INTO notifications (id, user_id, title, created_at) VALUES ('n-1', ?, 'Done', ?)", (gid, now)),
                ("INSERT INTO line_items (id, user_id, title, created_at) VALUES ('l-1', ?, 'Done', ?)", (gid, now)),
                ("INSERT INTO line_cursors (user_id, agent_slug, updated_at) VALUES (?, 'helper', ?)", (gid, now)),
            ):
                await db._db.execute(sql, args)
            await db._db.commit()
            kept_before = await _guest_rows(db, other_gid)

            r = await c.delete(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 200, r.text
            assert r.json() == {"ok": True}
            assert 'fd_pub=""' in r.headers.get("set-cookie", "") or "Max-Age=0" in r.headers.get("set-cookie", "")

            # Signed out: neither the token nor the cookie opens anything now.
            assert (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).status_code in (401, 403)
            assert (await c.post(f"/fd/public/a/{SLUG}/refresh")).status_code == 401

            # On the deck: nothing of theirs is left; the other visitor keeps everything.
            assert await _guest_rows(db, gid) == dict.fromkeys(kept_before, 0)
            assert await _guest_rows(db, other_gid) == kept_before
            assert await db.get_public_code(mine["id"]) is None
            rows = await db._db.execute_fetchall("SELECT COUNT(*) FROM public_guest_sessions")
            assert rows[0][0] == 0
            assert schedules == [gid]                                   # their scheduled tasks
            # Their report keeps the reason, without their name or their conversation.
            kept = await db.get_public_report(report["id"])
            assert kept["reason"] == "It asked for my card number."
            assert (kept["conversation"], kept["visitor"]) == ("", "") and kept["visitor_deleted"]
            (rep,) = (await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))).json()["reports"]
            assert rep["visitor_deleted"] and rep["conversation"] is False

        # Every agent the code opens: the running one now, the sleeping one when it wakes;
        # never with the name they typed.
        ((method, port, path, claims),) = seen
        assert (method, port, path, claims["sub"]) == ("POST", 24987, "/api/speaker/purge", gid)
        assert claims["name"] != "Mira"
        pending = json.loads(await db.get_system_setting(pa.PURGE_PENDING_KEY))
        assert [(p["ref"], p["guest"], p["name"]) for p in pending] == [(SLEEPY_REF, gid, "")]
        pdeck.running.add("sleepy")
        assert await pa.retry_purges(db) == 0
        assert (seen[-1][1], seen[-1][2], seen[-1][3]["sub"]) == (24901, "/api/speaker/purge", gid)

        # The owner is told, by the code's label (theirs), never the visitor's name.
        (told,) = _told(await db.list_line_items(ADMIN), DELETED_TOLD)
        assert "A visitor deleted their data" in told["body"] and "1 more of your agents" in told["body"]
        assert "Mira" not in json.dumps(await db.list_line_items(ADMIN))

    async def test_with_the_cookie_only_and_on_a_paused_page(self, pdeck, monkeypatch):
        db = pdeck.db
        tpa.TestDeletedCodePurge._fake_agent(monkeypatch, [])
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            assert (await _redeem(c, code["code"], remember=True)).status_code == 200
            gid = await _guest_id(db, code["id"])
            await db.update_public_agent(REF, ADMIN, paused=1)          # the page takes a break
            r = await c.delete(f"/fd/public/a/{SLUG}/me")               # no token: this page's cookie
            assert r.status_code == 200, r.text
            assert await db.get_user_by_id(gid) is None

    async def test_a_revoked_code_still_deletes_its_data(self, pdeck, monkeypatch):
        db = pdeck.db
        tpa.TestDeletedCodePurge._fake_agent(monkeypatch, [])
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = (await _redeem(c, code["code"], remember=False)).json()["token"]
            gid = await _guest_id(db, code["id"])
            await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False}, headers=_hdr(ADMIN))
            r = await c.delete(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 200, r.text
            assert await db.get_user_by_id(gid) is None

    async def test_only_their_own_on_this_page(self, pdeck, monkeypatch):
        db = pdeck.db
        seen: list = []
        tpa.TestDeletedCodePurge._fake_agent(monkeypatch, seen)
        async with _client() as c:
            await tpa._publish_both(c)
            (code,) = await _codes(c)                                   # helper only
            token = (await _redeem(c, code["code"], remember=False)).json()["token"]
            gid = await _guest_id(db, code["id"])
            c.cookies.clear()                                           # only the token names them now
            # Signed out, or the token of another page: nothing goes.
            assert (await c.delete(f"/fd/public/a/{SLUG}/me")).status_code == 401
            r = await c.delete(f"/fd/public/a/{tpa.SLEEPY_SLUG}/me", headers=_bearer(token))
            assert r.status_code == 401
            assert (await c.delete(f"/fd/public/a/{SLUG}/me", headers=_bearer("not-a-token"))).status_code == 401
            # A code someone else gave out never deletes on this owner's page.
            await db._db.execute("UPDATE public_codes SET owner_id = ? WHERE id = ?", (OTHER, code["id"]))
            await db._db.commit()
            assert (await c.delete(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).status_code == 401
            assert await db.get_user_by_id(gid) is not None and seen == []


class TestRetentionUnit:
    def test_choices_and_what_holds(self):
        assert [vr.clean_days(d) for d in vr.CHOICES] == [0, 30, 90, 365]
        for bad in (45, -1, "30", True, None, 30.0):
            with pytest.raises(ValueError):
                vr.clean_days(bad)
        assert vr.effective(0, 0) == 0
        assert vr.effective(30, 0) == 30 and vr.effective(0, 90) == 90
        assert vr.effective(365, 90) == 90 and vr.effective(30, 90) == 30

    def test_stale_guests_reads_only_old_conversations(self, pdeck):
        home = pdeck.data / "helper" / "data" / "home-config-parent" / ".captain-claw"
        conn = _sessions_db(home / "sessions.db")
        now = datetime.now(UTC)
        _add(conn, "s-1", [], {"speaker_id": "g-old"}, updated=(now - timedelta(days=40)).isoformat())
        _add(conn, "s-2", [], {"speaker_id": "g-new"}, updated=(now - timedelta(days=2)).isoformat())
        _add(conn, "s-3", [], {"speaker_id": "g-both"}, updated=(now - timedelta(days=2)).isoformat())
        _add(conn, "s-4", [], {"speaker_id": "g-both"}, updated="2020-01-01T00:00:00")  # no zone: UTC
        _add(conn, "s-5", [], {"speaker_id": "g-other"}, updated="2020-01-01T00:00:00+00:00")
        conn.close()
        before = now - timedelta(days=30)
        assert vr.stale_guests("helper", ["g-old", "g-new", "g-both"], before) == ["g-both", "g-old"]
        assert vr.stale_guests("helper", [], before) == []
        assert vr.stale_guests("no-such-agent", ["g-old"], before) is None


class TestRetention:
    async def test_studio_choice_within_the_deck_maximum(self, pdeck):
        async with _client() as c:
            await _mode(c, "all")
            view = (await c.get("/fd/studio/profile", headers=_hdr(OWNER))).json()["retention"]
            assert view == {"days": 0, "deck_max": 0, "effective": 0, "choices": [0, 30, 90, 365]}
            r = await _profile(c, retention_days=90)
            assert r.status_code == 200, r.text
            assert r.json()["retention"]["days"] == 90 and r.json()["handle"] == ""
            assert (await _profile(c, retention_days=45)).status_code == 400

            # The deck's maximum: shorter wins; longer can't be picked.
            r = await c.put("/fd/admin/config", json={"creators_retention_days": 30}, headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["creators_retention_days"] == 30
            assert (await c.put("/fd/admin/config", json={"creators_retention_days": 45},
                                headers=_hdr(ADMIN))).status_code == 400
            view = (await c.get("/fd/studio/profile", headers=_hdr(OWNER))).json()["retention"]
            assert view == {"days": 90, "deck_max": 30, "effective": 30, "choices": [0, 30]}
            r = await _profile(c, retention_days=90)
            assert r.status_code == 400 and r.json()["detail"] == par.RETENTION_DECK_DETAIL.format(n=30)

            # Suspended, they still choose how long their visitors' data is kept.
            await _suspend(c, True, "Spam")
            assert (await _profile(c, retention_days=30)).status_code == 200
            assert (await _profile(c, bio="Back soon")).status_code == 403

            entries = await _log(c)
            changes = [e["changes"] for e in entries if e["action"] == "retention"]
            assert changes == [{"retention_days": [90, 30]}, {"retention_days": [None, 90]}]
            deck = [e["changes"] for e in entries if e["action"] == "deck_settings"]
            assert {"creators_retention_days": [0, 30]} in deck

    async def test_a_round_asks_only_about_old_conversations(self, pdeck, monkeypatch):
        db = pdeck.db
        calls = _seen_bodies(monkeypatch)
        async with _client() as c:
            await _publish(c)
            old, new = await _codes(c, 2)
        old_g, new_g = await _guest_id(db, old["id"]), await _guest_id(db, new["id"])
        home = pdeck.data / "helper" / "data" / "home-config-parent" / ".captain-claw"
        conn = _sessions_db(home / "sessions.db")
        now = datetime.now(UTC)
        _add(conn, "s-1", [], {"speaker_id": old_g}, updated=(now - timedelta(days=45)).isoformat())
        _add(conn, "s-2", [], {"speaker_id": new_g}, updated=(now - timedelta(days=3)).isoformat())
        _add(conn, "s-3", [], {"speaker_id": "not-a-visitor-here"}, updated="2020-01-01T00:00:00+00:00")
        conn.close()

        assert await vr.run_once(db, now=now) == {"pages": 0, "visitors": 0, "sessions": 0}  # no limit yet
        assert calls == []
        cfg = json.loads(await db.get_system_setting("fd:system-config") or "{}")
        await db.set_system_setting("fd:system-config", json.dumps({**cfg, "creators_retention_days": 30}))
        assert await vr.run_once(db, now=now) == {"pages": 1, "visitors": 1, "sessions": 1}
        ((slug, uid, path, body),) = calls
        assert (slug, uid, path) == ("helper", old_g, vr.EXPIRE_PATH)
        assert body == {"before": (now - timedelta(days=30)).isoformat()}

        # A creator's shorter choice holds on their pages; a stopped agent waits.
        await db.set_creator_profile(ADMIN, retention_days=0)
        pdeck.running.discard("helper")
        calls.clear()
        assert (await vr.run_once(db, now=now))["visitors"] == 0 and calls == []
        pdeck.running.add("helper")
        cfg = json.loads(await db.get_system_setting("fd:system-config"))
        await db.set_system_setting("fd:system-config", json.dumps({**cfg, "creators_retention_days": 0}))
        await db.set_creator_profile(ADMIN, retention_days=30)
        assert (await vr.run_once(db, now=now + timedelta(days=10)))["visitors"] == 1
        assert (await vr.run_once(db, now=now + timedelta(days=30)))["visitors"] == 2

    async def test_a_round_every_few_hours(self, pdeck, monkeypatch):
        db = pdeck.db
        ran: list = []

        async def run_once(db_, now=None):
            ran.append(1)
            return {"pages": 0, "visitors": 0, "sessions": 0}

        monkeypatch.setattr(vr, "run_once", run_once)
        assert await vr.maybe_run(db) is not None and await vr.maybe_run(db) is None
        assert len(ran) == 1
        await db.set_system_setting(vr.LAST_RUN, str(datetime.now(UTC).timestamp() - vr.EVERY.total_seconds() - 1))
        assert await vr.maybe_run(db) is not None and len(ran) == 2


# ── Measure (C8) ─────────────────────────────────────────────────────────


from captain_claw.flight_deck import creator_funnel as cf  # noqa: E402
from captain_claw.flight_deck import usage_spend as us  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_funnel():
    """Who is past both visitor steps is kept per process."""
    cf._visitors_done.clear()
    yield
    cf._visitors_done.clear()


async def _steps(db, uid: str = OWNER) -> dict:
    return await db.funnel_steps(uid, cf.EVENT)


async def _event(db, uid: str, step: str, at: datetime) -> None:
    await db._db.execute(
        "INSERT INTO usage_logs (user_id, event_type, detail, created_at) VALUES (?, ?, ?, ?)",
        (uid, cf.EVENT, json.dumps({"step": step}), at.isoformat()))
    await db._db.commit()


async def _funnel(c: httpx.AsyncClient, days: int = 30, by: str = ADMIN) -> httpx.Response:
    return await c.get("/fd/public-creators/funnel", params={"days": days}, headers=_hdr(by))


async def _new_user(c: httpx.AsyncClient, email: str, **more) -> str:
    r = await c.post("/fd/admin/users", json={"email": email, "password": "sixchars", "role": "user", **more},
                     headers=_hdr(ADMIN))
    assert r.status_code == 201, r.text
    return r.json()["user"]["id"]


class TestFunnel:
    async def test_a_step_once_people_only_never_in_the_way(self, pdeck, monkeypatch):
        db = pdeck.db
        assert await cf.mark(db, OWNER, "published")
        assert not await cf.mark(db, OWNER, "published")        # the first time only
        assert set(await _steps(db)) == {"published"}
        assert not await cf.mark(db, ADMIN, "published")        # admins set the deck up
        assert not await cf.mark(db, "u-gone", "published")
        assert await _steps(db, ADMIN) == {} and await _steps(db, "u-gone") == {}
        with pytest.raises(ValueError):
            await cf.mark(db, OWNER, "liked_it")

        async def broken(*_a, **_k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(db, "log_usage", broken)
        assert not await cf.mark(db, OTHER, "published")

    async def test_becoming_a_creator(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import auth_routes

        db = pdeck.db
        async with _client() as c:
            early = await _new_user(c, "early@example.com")      # no creators mode: not a creator
            assert await _steps(db, early) == {}
            await _mode(c, "selected", creators_new_users=True)
            made = await _new_user(c, "made@example.com")
            plain = await _new_user(c, "plain@example.com", creator=False)
            boss = await _new_user(c, "boss@example.com", role="admin")
            await db.create_waitlist_entry(email="wait@example.com", password_hash=hash_password("sixchars"),
                                           display_name="wait", cohort="", referrer_name="R",
                                           referrer_email="r@example.com")
            (entry,) = (await c.get("/fd/admin/waitlist", headers=_hdr(ADMIN))).json()["entries"]
            r = await c.post(f"/fd/admin/waitlist/{entry['id']}/approve", json={}, headers=_hdr(ADMIN))
            waited = r.json()["user"]["id"]
            monkeypatch.setenv("FD_REGISTRATION_OPEN", "1")
            monkeypatch.setattr(auth_routes, "_fd_auth_enabled", lambda: True)
            r = await c.post("/fd/auth/register", json={"email": "self@example.com", "password": "sixchars"})
            assert r.status_code == 200, r.text
            signed = r.json()["user"]["id"]
            for uid in (made, waited, signed):
                assert set(await _steps(db, uid)) == {"signed_up"}, uid
            for uid in (plain, boss, early):
                assert await _steps(db, uid) == {}, uid

            # An admin marks one; an admin stops being one.
            await _mark(c, uid=plain, creator=True)
            await _mark(c, uid=boss, role="user", creator=True)
            assert "signed_up" in await _steps(db, plain) and "signed_up" in await _steps(db, boss)
            # A creator from before the deck counted doesn't join when an admin changes them.
            await _mode(c, "all")
            await _mark(c, uid=OWNER, plan="premium")
            await _mark(c, uid=early, display_name="Early")
            assert await _steps(db, OWNER) == {} and await _steps(db, early) == {}

    async def test_studio_back_another_day_and_new_agent(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            await _mode(c, "all")
            assert (await _studio(c)).status_code == 200
            assert set(await _steps(db)) == {"opened_studio"}
            assert (await _studio(c)).status_code == 200
            assert set(await _steps(db)) == {"opened_studio"}  # the same day: not back
            await db._db.execute("UPDATE usage_logs SET created_at = ? WHERE user_id = ? AND event_type = ?",
                                 ((datetime.now(UTC) - timedelta(days=1)).isoformat(), OWNER, cf.EVENT))
            await db._db.commit()
            assert (await _studio(c)).status_code == 200
            assert set(await _steps(db)) == {"opened_studio", "came_back"}
            assert (await _studio(c, ADMIN)).status_code == 200
            assert await _steps(db, ADMIN) == {}                 # admins may look, not counted

            async def step(name: str, by: str = OWNER) -> httpx.Response:
                return await c.post("/fd/studio/funnel", json={"step": name}, headers=_hdr(by))

            r = await step("started_agent")
            assert r.status_code == 200 and r.json() == {"ok": True, "noted": True}
            assert (await step("started_agent")).json()["noted"] is False
            r = await step("published")                          # the deck sees that itself
            assert r.status_code == 400 and r.json()["detail"] == cf.STEP_DETAIL
            assert "published" not in await _steps(db)
            assert (await step("started_agent", ADMIN)).json()["noted"] is False
            await _mode(c, "off")
            assert (await step("started_agent", MEMBER)).status_code == 403

    async def test_publishing_and_visitors(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)       # OWNER publishes sleepy
            assert "published" in await _steps(db)
            admin_guest = await _admin_guest(pdeck, c)            # the admin's page
            assert (await _admit(admin_guest, owner=ADMIN, ref=REF))[0]
            assert await _steps(db, ADMIN) == {} and ADMIN in cf._visitors_done
            assert (await _admit(guest))[0]
            steps = await _steps(db)
            assert "first_visitor" in steps and "tenth_visitor" not in steps
            for _ in range(8):
                assert (await _admit(guest))[0]
            assert "tenth_visitor" not in await _steps(db)       # nine so far
            assert OWNER not in cf._visitors_done
            assert (await _admit(guest))[0]
            assert "tenth_visitor" in await _steps(db) and OWNER in cf._visitors_done
            assert await _steps(db, guest["id"]) == {}          # a page's guest never
            assert not cf.counted(guest) and not await cf.mark(db, guest["id"], "opened_studio")

    async def test_the_card(self, pdeck):
        db = pdeck.db
        now = datetime(2026, 6, 30, 12, 0, tzinfo=UTC)
        for uid, joined, steps in (
            ("c-1", now - timedelta(days=2), {"opened_studio": 60, "published": 120, "first_visitor": 900,
                                              "came_back": 86_400}),
            ("c-2", now - timedelta(days=10), {"published": 600}),
            ("c-3", now - timedelta(days=20), {"opened_studio": 30}),
            ("c-4", now - timedelta(days=60), {"published": 60, "tenth_visitor": 7200}),
        ):
            await _event(db, uid, "signed_up", joined)
            for step, after in steps.items():
                await _event(db, uid, step, joined + timedelta(seconds=after))
        await _event(db, "c-old", "published", now - timedelta(days=1))   # a creator from before counting
        await _event(db, "c-1", "published", now)                          # not the first time: not taken

        out = await cf.view(db, 30, now=now)
        assert out["days"] == 30 and out["since"] == (now - timedelta(days=30)).isoformat()
        assert out["counting_since"] == (now - timedelta(days=60)).isoformat()
        assert {s["step"]: s["count"] for s in out["steps"]} == {
            "signed_up": 3, "opened_studio": 2, "started_agent": 0, "published": 2, "first_visitor": 1,
            "tenth_visitor": 0, "came_back": 1}
        assert [s["label"] for s in out["steps"]][0] == "Became a creator"
        assert out["publish"] == {"published": 2, "median_seconds": 360, "under_goal": 1, "goal_seconds": 300}
        assert (await cf.view(db, 7, now=now))["publish"] == {
            "published": 1, "median_seconds": 120, "under_goal": 1, "goal_seconds": 300}
        everyone = await cf.view(db, 0, now=now)
        assert everyone["since"] == "" and everyone["steps"][0]["count"] == 4
        assert everyone["publish"]["median_seconds"] == 120 and everyone["publish"]["under_goal"] == 2

    async def test_the_card_for_admins(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            r = await _funnel(c)
            assert r.status_code == 200, r.text
            out = r.json()
            assert out["counting_since"] == "" and [s["step"] for s in out["steps"]] == list(cf.STEPS)
            assert out["publish"] == {"published": 0, "median_seconds": None, "under_goal": 0, "goal_seconds": 300}
            await _event(db, OWNER, "signed_up", datetime.now(UTC) - timedelta(days=40))
            assert (await _funnel(c)).json()["steps"][0]["count"] == 0
            assert (await _funnel(c, days=90)).json()["steps"][0]["count"] == 1
            r = await _funnel(c, days=14)
            assert r.status_code == 400 and r.json()["detail"] == cf.PERIOD_DETAIL
            assert (await _funnel(c, by=OWNER)).status_code == 403


async def _calls_db(path, calls: list[tuple[str, str, int]]) -> None:
    """An agent's sessions.db with one call per ``(session, model, prompt tokens)``."""
    from captain_claw.session import SessionManager

    path.parent.mkdir(parents=True, exist_ok=True)
    sm = SessionManager(path)
    for sid, model, tokens in calls:
        await sm.record_llm_usage(session_id=sid, provider="openai", model=model, prompt_tokens=tokens,
                                  total_tokens=tokens)
    await sm.close()


class TestVisitorsCost:
    async def test_calls_apart_by_who_spoke(self, tmp_path):
        import sqlite3

        path = tmp_path / "sessions.db"
        await _calls_db(path, [("own", "m", 1000), ("member", "m", 2000), ("visit", "m", 4000),
                               ("gone", "m", 8000), ("no-row", "m", 16)])
        conn = _sessions_db(path)
        _add(conn, "own", [], {})
        _add(conn, "member", [], {"speaker_id": MEMBER})
        _add(conn, "visit", [], {"speaker_id": "guest-1"})
        _add(conn, "gone", [], {"speaker_id": "u-deleted"})
        conn.close()
        rows, newest, spoken = us._read_calls(path, 0)
        assert newest == 5 and sum(r["input_tokens"] for r in rows) == 15_016
        assert {r["speaker"]: r["input_tokens"] for r in spoken} == {MEMBER: 2000, "guest-1": 4000, "u-deleted": 8000}
        (part,) = us.visitor_part(spoken, {MEMBER})               # a member's turns stay the owner's
        assert (part["input_tokens"], part["calls"], part["model"]) == (12_000, 2, "m")
        assert us._read_calls(path, newest) == ([], newest, [])

        # An agent with no sessions table: every call is the owner's.
        bare = tmp_path / "bare.db"
        with sqlite3.connect(bare) as raw:
            raw.execute("CREATE TABLE llm_usage (session_id TEXT, provider TEXT, model TEXT, prompt_tokens INT,"
                        " completion_tokens INT, cache_creation_input_tokens INT, cache_read_input_tokens INT,"
                        " created_at TEXT)")
            raw.execute("INSERT INTO llm_usage VALUES ('s', 'openai', 'm', 10, 0, 0, 0, '2026-06-30T10:00:00')")
        rows, newest, spoken = us._read_calls(bare, 0)
        assert newest == 1 and rows[0]["input_tokens"] == 10 and spoken == []

    async def test_who_is_a_visitor(self, pdeck):
        db = pdeck.db
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)
        assert await db.deck_people({MEMBER, OWNER, guest["id"], "u-gone", ""}) == {MEMBER, OWNER}
        assert await db.deck_people(set()) == set()

    async def test_in_studio_and_on_the_creators_page(self, pdeck, monkeypatch):
        import sqlite3
        from datetime import date

        db, day = pdeck.db, usage_quota.today()
        _priced(monkeypatch)
        ago = lambda n: (date.fromisoformat(day) - timedelta(days=n)).isoformat()  # noqa: E731
        async with _client() as c:
            _code, guest = await _creator_guest(pdeck, c)       # mode "all": OTHER is a creator too
            path = pdeck.data / SLEEPY / "data" / "sessions" / "sessions.db"
            await _calls_db(path, [("own", "priced", 1_000_000), ("member", "priced", 2_000_000),
                                   ("visit", "priced", 3_000_000), ("visit-3", "priced", 1_000_000),
                                   ("visit-7", "priced", 5_000_000), ("gone", "local", 500)])
            with sqlite3.connect(path) as raw:
                raw.execute("UPDATE llm_usage SET created_at = ? WHERE session_id = 'visit-3'", (f"{ago(3)}T10:00:00",))
                raw.execute("UPDATE llm_usage SET created_at = ? WHERE session_id = 'visit-7'",
                            (f"{ago(par.SPEND_DAYS)}T10:00:00",))
            conn = _sessions_db(path)
            _add(conn, "own", [], {})
            _add(conn, "member", [], {"speaker_id": MEMBER})
            for sid in ("visit", "visit-3", "visit-7"):
                _add(conn, sid, [], {"speaker_id": guest["id"]})
            _add(conn, "gone", [], {"speaker_id": "u-deleted"})
            conn.close()
            assert await us.sync() == 6
            assert await us.sync() == 0                           # nothing taken twice
            await db.add_usage_spend("others", OTHER, [], 1, [_spent(day, "priced", 9_000_000)])

            out = (await _studio(c)).json()
            page = next(a for a in out["agents"] if a["slug"] == SLEEPY)["public"]
            for cost in (page["visitors_cost"], out["usage"]["visitors_cost"]):
                assert cost["today"]["usd"] == pytest.approx(3.0) and cost["today"]["unpriced_tokens"] == 500
                assert cost["week"]["usd"] == pytest.approx(4.0) and cost["week"]["unpriced_tokens"] == 500
            # Their own turns, a member's and the visitors' together, as before.
            assert out["usage"]["spend_today"]["usd"] == pytest.approx(6.0)
            other = (await _studio(c, OTHER)).json()["usage"]["visitors_cost"]
            assert other["week"]["usd"] == pytest.approx(9.0)
            assert (await _studio(c, MEMBER)).json()["usage"]["visitors_cost"] == {
                "today": us._blank(), "week": us._blank()}

            board = (await _creators(c)).json()
            owner = next(x for x in board["creators"] if x["id"] == OWNER)
            assert owner["visitors_cost"]["week"]["usd"] == pytest.approx(4.0)
            assert owner["visitors_cost"]["today"]["usd"] == pytest.approx(3.0)
            assert owner["spend"]["usd"] == pytest.approx(7.0)    # the week: theirs and their visitors'
            assert board["totals"]["visitors_usd"] == pytest.approx(4.0)
            assert board["totals"]["visitors_unpriced_tokens"] == 500
