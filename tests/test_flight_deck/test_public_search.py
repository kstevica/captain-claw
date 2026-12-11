# ruff: noqa: F811 — `pdeck` is a fixture imported from other tests
"""Public pages in search engines, and for AI readers (public_search.py).

Pinned here:

* the page setting ``search`` (only a real true turns it on) and the deck's
  ``creators_search`` (off by default; admins always may, creators only when
  it is on; refused on save otherwise, and a page saved on before stays out
  of search while the deck says no);
* a page that may be found: public, not held by the deck, not taken down
  (paused by its owner still counts), its owner allowed; anything else keeps
  public.html's noindex and its plain shell;
* its HTML: noindex gone, canonical address, description, a link to its
  llms.txt, and what anyone sees on it as escaped text in place of the
  loading pulse; a creator's page follows their pages;
* /robots.txt (lets crawlers in; names the sitemap only when it has pages),
  /sitemap.xml (pages and their creators' pages, escaped), /llms.txt and
  /a/<slug>/llms.txt (MCP and A2A only while AI agents may connect; 404 for a
  page that may not be found).

The deck is ``test_public_agents``' (the admin's helper agent, OWNER's sleepy
agent, both on a real FlightDeckDB).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from captain_claw.flight_deck import creator_terms
from captain_claw.flight_deck import public_agent_routes as par
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_search as ps
from test_flight_deck.test_agent_sharing import ADMIN, OWNER, REF, _client, _hdr
from test_flight_deck.test_public_agents import (  # noqa: F401
    SLEEPY_REF,
    SLUG,
    _publish,
    _set,
    pdeck,
)

SOURCE_SHELL = (Path(__file__).parents[2] / "flight-deck" / "public.html").read_text()
NOINDEX = '<meta name="robots" content="noindex, nofollow" />'


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """Each test reads the pages afresh; creators accepted the deck's terms."""
    ps.forget()
    monkeypatch.setattr(ps, "CACHE_TTL_S", 0.0)
    monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)

    async def _accepted(db, user, terms=None) -> int:
        return 0

    monkeypatch.setattr(creator_terms, "needed", _accepted)
    yield
    ps.forget()


@pytest.fixture
def shell(monkeypatch, tmp_path):
    """The page's shell as the source has it (not whichever bundle is built)."""
    (tmp_path / "public.html").write_text(SOURCE_SHELL)
    monkeypatch.setattr(par, "STATIC_DIR", tmp_path)


async def _mode(c: httpx.AsyncClient, mode: str, **more) -> dict:
    r = await c.put("/fd/admin/config", json={"creators_mode": mode, **more}, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


async def _owner_set(c: httpx.AsyncClient, **kw) -> httpx.Response:
    return await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, **kw}, headers=_hdr(OWNER))


async def _owner_state(c: httpx.AsyncClient) -> dict:
    r = await c.get("/fd/public-agents", params={"ref": SLEEPY_REF}, headers=_hdr(OWNER))
    assert r.status_code == 200, r.text
    return r.json()


def _found(page: str) -> bool:
    return NOINDEX not in page and ps.INDEX_ROBOTS in page


LOOK = {"title": "Ask <Ana> & co", "tagline": "Answers about \"sleep\"",
        "welcome": "Hi!\n\nAsk me about <naps>.", "starters": ["How long <should> a nap be?", "Why 3 am?"]}


# ── Units ─────────────────────────────────────────────────────────────────


class TestUnits:
    def test_the_setting(self):
        assert pa.clean_settings({"search": True}) == {"search": True}
        for value in (False, "true", 1, None, "yes"):
            assert pa.clean_settings({"search": value}) == {"search": False}
        assert pa.clean_settings({"title": "x"}, base={"search": True}) == {"search": True, "title": "x"}
        assert ps.search_on({"search": True}) and not ps.search_on({"search": "true"})
        assert not ps.search_on({}) and not ps.search_on(None)

    def test_the_deck_switch(self):
        assert ps.creators_may({"creators_search": True})
        assert not ps.creators_may({}) and not ps.creators_may({"creators_search": "on"})

    def test_the_shell_has_what_search_rewrites(self):
        assert NOINDEX in SOURCE_SHELL
        assert ps.ROBOTS_TAG.search(SOURCE_SHELL) and ps.BOOT.search(SOURCE_SHELL)
        assert ".pub-static" in SOURCE_SHELL  # the text's look before the script

    def test_a_page_is_dressed_and_escaped(self):
        view = {"slug": "ask", "title": "<b>Ask</b>", "tagline": "Line & <i>more</i>",
                "welcome": "One\n\nTwo <script>x</script>", "starters": ["Q <1>", ""]}
        made_by = {"name": "Ana <A>", "deck": "Deck & co", "path": "/u/ana"}
        out = ps.dress_page(SOURCE_SHELL, base="https://deck.example", view=view, made_by=made_by,
                            disclaimer="Not <advice>.")
        assert NOINDEX not in out and out.count(ps.INDEX_ROBOTS) == 1
        assert '<link rel="canonical" href="https://deck.example/a/ask" />' in out
        assert '<meta name="description" content="Line &amp; &lt;i&gt;more&lt;/i&gt;" />' in out
        assert '<link rel="alternate" type="text/markdown" href="/a/ask/llms.txt" />' in out
        assert "pub-boot" not in out.split("<body>")[1]
        main = re.search(r'<main class="pub-static">(.*?)</main>', out, re.S).group(1)
        assert "<h1>&lt;b&gt;Ask&lt;/b&gt;</h1>" in main
        assert "<p>One</p><p>Two &lt;script&gt;x&lt;/script&gt;</p>" in main
        assert "<li>Q &lt;1&gt;</li>" in main and main.count("<li>") == 1
        assert ('Made by <a href="/u/ana">Ana &lt;A&gt;</a> on Deck &amp; co. Not &lt;advice&gt;.'
                in main)
        assert "<script>" not in out.split("<body>")[1].split("</main>")[0]

    def test_a_maker_without_a_page_and_a_page_without_a_line(self):
        view = {"slug": "ask", "title": "Ask", "tagline": "", "welcome": "Welcome here", "starters": []}
        out = ps.dress_page(SOURCE_SHELL, base="", view=view,
                            made_by={"name": "Ana", "deck": "", "path": "/somewhere/else"})
        assert 'rel="canonical"' not in out  # no address to name
        assert '<meta name="description" content="Welcome here" />' in out
        assert "Made by Ana." in out and "<a href" not in out.split('<main class="pub-static">')[1]
        assert "<h2>" not in out

    def test_a_creator_page_is_dressed(self):
        view = {"handle": "ana", "path": "/u/ana", "name": "Ana <A>", "bio": "I make <helpers>.",
                "deck": "Deck", "agents": [{"path": "/a/ask", "title": "Ask & co", "tagline": "Answers"},
                                           {"path": "", "title": "Hidden"}]}
        out = ps.dress_creator(SOURCE_SHELL, base="https://deck.example", view=view)
        assert _found(out) and '<link rel="canonical" href="https://deck.example/u/ana" />' in out
        assert '<meta name="description" content="I make &lt;helpers&gt;." />' in out
        assert '<li><a href="/a/ask">Ask &amp; co</a>: Answers</li>' in out and "Hidden" not in out

    def test_robots_and_sitemap(self):
        assert ps.robots_txt("https://d.example", False) == "User-agent: *\nAllow: /\n"
        assert ps.robots_txt("", True) == "User-agent: *\nAllow: /\n"
        assert ps.robots_txt("https://d.example", True).endswith("\nSitemap: https://d.example/sitemap.xml\n")
        entries = [{"slug": "a-b", "updated": "2026-12-01", "made_by": {"path": "/u/ana"}},
                   {"slug": "c", "updated": "nonsense", "made_by": {"path": "/u/ana"}},
                   {"slug": "d", "updated": "", "made_by": {"path": "javascript:x"}}]
        xml = ps.sitemap_xml("https://d.example?x=<1>&y", entries)
        locs = re.findall(r"<loc>(.*?)</loc>", xml)
        base = "https://d.example?x=&lt;1&gt;&amp;y"
        assert locs == [f"{base}/a/a-b", f"{base}/a/c", f"{base}/a/d", f"{base}/u/ana"]
        assert xml.count("<lastmod>") == 1 and "<lastmod>2026-12-01</lastmod>" in xml
        assert ps.sitemap_xml("https://d.example", []).count("<url>") == 0

    def test_llms_txt(self):
        e = {"slug": "ask", "title": "Ask [beta]", "tagline": "Answers", "welcome": "Hi there.",
             "starters": ["Why?"], "disclaimer": "Not advice.", "auto": True, "mcp": "/a/ask/mcp",
             "made_by": {"name": "Ana", "deck": "Deck", "path": "/u/ana"}}
        root = ps.llms_txt("https://d.example", "Deck", [e])
        assert root.startswith("# Deck\n") and "- [Ask (beta)](https://d.example/a/ask/llms.txt): Answers" in root
        one = ps.agent_llms_txt("https://d.example", e)
        assert one.startswith("# Ask (beta)\n\n> Answers\n\nHi there.\n")
        assert "Made by [Ana](https://d.example/u/ana) on Deck." in one
        assert "- [Web page](https://d.example/a/ask): anyone can start" in one
        assert "(https://d.example/a/ask/mcp)" in one and "public:ask" in one
        assert "(https://d.example/a/ask/.well-known/agent-card.json)" in one
        assert "- Why?" in one and "- Not advice." in one
        closed = ps.agent_llms_txt("https://d.example", {**e, "auto": False, "mcp": "", "made_by": None})
        assert "needs an access code" in closed and "/mcp" not in closed and "agent-card" not in closed
        assert "Made by" not in closed


# ── An admin's page ───────────────────────────────────────────────────────


class TestAdminPage:
    async def test_out_of_search_until_its_owner_turns_it_on(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings=LOOK)
            page = (await c.get(f"/a/{SLUG}")).text
            assert NOINDEX in page and 'rel="canonical"' not in page and "pub-static\"" not in page
            assert (await c.get("/robots.txt")).text == "User-agent: *\nAllow: /\n"
            assert "<url>" not in (await c.get("/sitemap.xml")).text
            assert (await c.get("/llms.txt")).status_code == 404
            assert (await c.get(f"/a/{SLUG}/llms.txt")).status_code == 404
            # An admin may: the owner's state says so.
            r = await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.json()["publishing"]["search"] is True

            r = await _set(c, settings={"search": True})
            assert r.status_code == 200, r.text
            assert r.json()["public"]["settings"]["search"] is True
            assert r.json()["publishing"]["search"] is True
            page = (await c.get(f"/a/{SLUG}")).text
            assert _found(page)
            assert f'<link rel="canonical" href="http://fd.test/a/{SLUG}" />' in page
            assert '<meta name="description" content="Answers about &quot;sleep&quot;" />' in page
            main = re.search(r'<main class="pub-static">(.*?)</main>', page, re.S).group(1)
            assert "<h1>Ask &lt;Ana&gt; &amp; co</h1>" in main
            assert "<p>Ask me about &lt;naps&gt;.</p>" in main
            assert "<li>How long &lt;should&gt; a nap be?</li>" in main
            assert "Made by" not in main  # an admin's page names no maker

            robots = (await c.get("/robots.txt"))
            assert robots.headers["content-type"].startswith("text/plain")
            assert robots.text.endswith("Sitemap: http://fd.test/sitemap.xml\n")
            sitemap = await c.get("/sitemap.xml")
            assert sitemap.headers["content-type"].startswith("application/xml")
            assert re.findall(r"<loc>(.*?)</loc>", sitemap.text) == [f"http://fd.test/a/{SLUG}"]
            assert re.search(r"<lastmod>\d{4}-\d{2}-\d{2}</lastmod>", sitemap.text)
            root = (await c.get("/llms.txt")).text
            assert f"- [Ask <Ana> & co](http://fd.test/a/{SLUG}/llms.txt): Answers about \"sleep\"" in root
            one = (await c.get(f"/a/{SLUG}/llms.txt")).text
            assert one.startswith("# Ask <Ana> & co\n") and "needs an access code" in one
            assert "/mcp" not in one  # AI agents may not connect (yet)

            # AI agents may connect, and anyone may start: llms.txt says how.
            auto = {"on": True, "messages_per_day": 20, "tokens_per_day": 0, "per_day": 0, "expires_days": 0}
            r = await _set(c, agents={"on": True}, auto_codes=auto)
            assert r.status_code == 200, r.text
            one = (await c.get(f"/a/{SLUG}/llms.txt")).text
            assert f"(http://fd.test/a/{SLUG}/mcp)" in one and "agent-card.json" in one
            assert "anyone can start" in one

    async def test_paused_still_found_private_or_off_not(self, pdeck, shell, monkeypatch):
        async with _client() as c:
            await _publish(c, settings={**LOOK, "search": True})
            assert _found((await c.get(f"/a/{SLUG}")).text)
            assert (await _set(c, paused=True)).status_code == 200
            assert _found((await c.get(f"/a/{SLUG}")).text)  # a paused page still shows who it is
            assert "<url>" in (await c.get("/sitemap.xml")).text
            assert (await _set(c, paused=False, settings={"search": False})).status_code == 200
            assert NOINDEX in (await c.get(f"/a/{SLUG}")).text
            assert "<url>" not in (await c.get("/sitemap.xml")).text
            assert (await _set(c, settings={"search": True})).status_code == 200
            assert (await _set(c, on=False)).status_code == 200
            assert (await c.get(f"/a/{SLUG}/llms.txt")).status_code == 404
            assert "<url>" not in (await c.get("/sitemap.xml")).text
            assert (await c.get("/robots.txt")).text == "User-agent: *\nAllow: /\n"
            # Public agents off on the deck: nothing at all.
            await _publish(c)
            monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
            assert (await c.get("/llms.txt")).status_code == 404
            assert (await c.get(f"/a/{SLUG}/llms.txt")).status_code == 404
            assert "<url>" not in (await c.get("/sitemap.xml")).text

    async def test_held_or_taken_down_not_found(self, pdeck, shell):
        db = pdeck.db
        async with _client() as c:
            await _publish(c, settings={**LOOK, "search": True})
            await db._db.execute("UPDATE public_agents SET held = 'suspended' WHERE slug = ?", (SLUG,))
            await db._db.commit()
            ps.forget()
            assert NOINDEX in (await c.get(f"/a/{SLUG}")).text
            assert (await c.get(f"/a/{SLUG}/llms.txt")).status_code == 404
            await db._db.execute("UPDATE public_agents SET held = '', taken_down = ? WHERE slug = ?",
                                 (json.dumps({"reason": "No.", "at": "2026-12-01", "by": ADMIN}), SLUG))
            await db._db.commit()
            ps.forget()
            assert NOINDEX in (await c.get(f"/a/{SLUG}")).text
            assert "<url>" not in (await c.get("/sitemap.xml")).text


# ── A creator's page ──────────────────────────────────────────────────────


class TestCreatorPage:
    async def test_only_when_the_deck_lets_creators(self, pdeck, shell):
        async with _client() as c:
            cfg = await _mode(c, "all", instance_name="Test Deck")
            assert cfg["creators_search"] is False  # off until an admin turns it on
            auto = {"on": True, "messages_per_day": 20, "tokens_per_day": 0, "per_day": 0, "expires_days": 0}
            r = await _owner_set(c, on=True, listed=True, auto_codes=auto, settings=LOOK)
            assert r.status_code == 200, r.text
            assert r.json()["publishing"]["search"] is False
            r = await c.put("/fd/studio/profile", json={"handle": "olga", "bio": "I make <helpers>."},
                            headers=_hdr(OWNER))
            assert r.status_code == 200, r.text

            r = await _owner_set(c, settings={"search": True})
            assert r.status_code == 403 and r.json()["detail"] == ps.SEARCH_DETAIL
            assert not (await _owner_state(c))["public"]["settings"].get("search")
            slug = (await _owner_state(c))["public"]["slug"]
            assert NOINDEX in (await c.get(f"/a/{slug}")).text
            assert NOINDEX in (await c.get("/u/olga")).text
            # Turning it off is never refused.
            assert (await _owner_set(c, settings={"search": False})).status_code == 200

            # The admin lets creators: it's audited, and the creator may.
            await _mode(c, "all", creators_search=True)
            assert (await _owner_state(c))["publishing"]["search"] is True
            assert (await _owner_set(c, settings={"search": True})).status_code == 200
            page = (await c.get(f"/a/{slug}")).text
            assert _found(page)
            assert 'Made by <a href="/u/olga">Olga Owner</a> on Test Deck.' in page
            creator = (await c.get("/u/olga")).text
            assert _found(creator) and '<link rel="canonical" href="http://fd.test/u/olga" />' in creator
            assert f'<li><a href="/a/{slug}">Ask &lt;Ana&gt; &amp; co</a>' in creator
            locs = re.findall(r"<loc>(.*?)</loc>", (await c.get("/sitemap.xml")).text)
            assert locs == [f"http://fd.test/a/{slug}", "http://fd.test/u/olga"]
            one = (await c.get(f"/a/{slug}/llms.txt")).text
            assert "Made by [Olga Owner](http://fd.test/u/olga) on Test Deck." in one
            assert "anyone can start" in one
            assert "# Test Deck" in (await c.get("/llms.txt")).text
            r = await c.get("/fd/public-agents/audit", params={"kind": "deck"}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            changes = [e.get("changes") or {} for e in r.json()["entries"]]
            assert {"creators_search": [False, True]} in changes

            # The admin says no again: the page saved on stays out of search.
            await _mode(c, "all", creators_search=False)
            assert (await _owner_state(c))["public"]["settings"]["search"] is True
            assert NOINDEX in (await c.get(f"/a/{slug}")).text
            assert NOINDEX in (await c.get("/u/olga")).text
            assert "<url>" not in (await c.get("/sitemap.xml")).text
            assert (await c.get("/llms.txt")).status_code == 404

    async def test_an_admin_s_page_needs_no_deck_switch(self, pdeck, shell):
        async with _client() as c:
            cfg = await _mode(c, "all")
            assert cfg["creators_search"] is False
            await _publish(c, settings={"search": True})
            assert _found((await c.get(f"/a/{SLUG}")).text)


class TestKeptPages:
    async def test_a_change_shows_at_once(self, pdeck, shell, monkeypatch):
        """The pages are kept a while, but a saved page or a deck change reads them again."""
        monkeypatch.setattr(ps, "CACHE_TTL_S", 3600.0)
        async with _client() as c:
            await _publish(c, settings={**LOOK, "search": True})
            assert "<url>" in (await c.get("/sitemap.xml")).text
            assert (await _set(c, settings={"search": False})).status_code == 200
            assert "<url>" not in (await c.get("/sitemap.xml")).text
            assert (await _set(c, settings={"search": True})).status_code == 200
            assert "<url>" in (await c.get("/sitemap.xml")).text
            assert (await _set(c, on=False)).status_code == 200
            assert "<url>" not in (await c.get("/sitemap.xml")).text

    async def test_the_deck_switch_shows_at_once(self, pdeck, shell, monkeypatch):
        monkeypatch.setattr(ps, "CACHE_TTL_S", 3600.0)
        async with _client() as c:
            await _mode(c, "all", creators_search=True)
            assert (await _owner_set(c, on=True, settings={**LOOK, "search": True})).status_code == 200
            assert "<url>" in (await c.get("/sitemap.xml")).text
            # Only this switch (creators_mode reads the pages again on its own).
            r = await c.put("/fd/admin/config", json={"creators_search": False}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert "<url>" not in (await c.get("/sitemap.xml")).text
