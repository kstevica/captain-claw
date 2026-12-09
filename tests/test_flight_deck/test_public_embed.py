"""A public agent in a chat bubble on its owner's website (static/embed.js).

Pinned here:
* the setting (``settings.embed``): websites cleaned to origins, a strict
  switch, saved apart from the rest of the page's look;
* the page's ``frame-ancestors`` follow it: its own deck only while it's off;
* ``/a/<slug>/embed.js``: the page's address, name and allowed websites in
  the script while it's on; a console note while it's off, paused or unknown;
  a page title can't close the script tag;
* the origin guard serves the script and the picture to other websites, and
  nothing else of the page;
* a bubble's session: browsers hold back a third party's cookies, so a page
  in a bubble gets its session in the answer and sends it back in a header.
"""

# ruff: noqa: F811 — the imported pdeck fixture is a test argument
from __future__ import annotations

import json
import re

import pytest
from starlette.datastructures import Headers

from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import origin_guard
from captain_claw.flight_deck import public_agent_routes as par
from captain_claw.flight_deck import public_agents as pa
from test_flight_deck.test_agent_sharing import _client
from test_flight_deck.test_public_agents import (  # noqa: F401 — pdeck is a fixture
    SLUG,
    _codes,
    _door,
    _publish,
    _redeem,
    _set,
    _state,
    pdeck,
)

EMBED = {"X-FD-Embed": "1"}
# What a browser sends for <script src> / <img> on another website.
CROSS_SITE = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "script"}


def _config(js: str) -> dict:
    m = re.search(r"var CONFIG = (\{.*?\});\n", js)
    assert m, js[:200]
    return json.loads(m.group(1))


def _ancestors(r) -> str:
    csp = r.headers["content-security-policy"]
    return next(p.strip() for p in csp.split(";") if p.strip().startswith("frame-ancestors"))


@pytest.fixture
def shell(monkeypatch, tmp_path):
    """The page shell (public.html) and the real bubble script."""
    static = tmp_path / "static"
    static.mkdir()
    (static / "public.html").write_text("<!doctype html><title>x</title>")
    (static / "embed.js").write_text((par.Path(par.__file__).parent / "static" / "embed.js").read_text())
    monkeypatch.setattr(par, "STATIC_DIR", static)


# ── The setting ──────────────────────────────────────────────────────────


class TestCleaners:
    def test_sites_become_origins(self):
        assert pa.clean_embed_site("Example.com") == "https://example.com"
        assert pa.clean_embed_site("https://shop.example.com/help?x=1#y") == "https://shop.example.com"
        assert pa.clean_embed_site("https://*.example.com/") == "https://*.example.com"
        assert pa.clean_embed_site("https://example.com:8443") == "https://example.com:8443"
        assert pa.clean_embed_site("http://localhost:4321") == "http://localhost:4321"
        assert pa.clean_embed_site("http://127.0.0.1") == "http://127.0.0.1"

    @pytest.mark.parametrize("bad", [
        "", "http://example.com", "*", "https://*", "javascript:alert(1)", "https://exa mple.com",
        "https://example", "ftp://example.com", "https://*.*.example.com", "https://ex*ample.com",
        "data:text/html,x", "https://example.com:99999999",
    ])
    def test_bad_sites(self, bad):
        with pytest.raises(ValueError):
            pa.clean_embed_site(bad)

    def test_clean_embed(self):
        got = pa.clean_embed({"on": True, "sites": ["example.com", "https://example.com/x", "", "  "]})
        assert got == {"on": True, "sites": ["https://example.com"]}
        assert pa.clean_embed({}) == {"on": False, "sites": []}
        for bad in ({"on": "yes"}, {"on": 1}, {"sites": "example.com"}, "on", None,
                    {"on": True, "sites": [f"https://s{i}.example.com" for i in range(pa.EMBED_MAX_SITES + 1)]}):
            with pytest.raises(ValueError):
                pa.clean_embed(bad)

    def test_frame_ancestors(self):
        assert pa.frame_ancestors({}) == "'self'"
        assert pa.frame_ancestors({"embed": {"on": False, "sites": ["https://a.example"]}}) == "'self'"
        assert pa.frame_ancestors({"embed": {"on": True, "sites": []}}) == "'self' *"
        assert pa.frame_ancestors({"embed": {"on": True, "sites": ["https://a.example", "https://*.b.example"]}}) \
            == "'self' https://a.example https://*.b.example"
        # Something bad stored (by hand): off, never "*".
        assert pa.frame_ancestors({"embed": {"on": True, "sites": ["http://a.example"]}}) == "'self'"
        assert pa.frame_ancestors({"embed": "on"}) == "'self'"


class TestOwnerSetting:
    async def test_saved_apart_from_the_look(self, pdeck):
        async with _client() as c:
            await _publish(c, settings={"title": "Helper desk", "welcome": "Hi"})
            r = await _set(c, settings={"embed": {"on": True, "sites": ["Example.com/page", "https://*.shop.example"]}})
            assert r.status_code == 200, r.text
            settings = (await _state(c))["public"]["settings"]
            assert settings["embed"] == {"on": True, "sites": ["https://example.com", "https://*.shop.example"]}
            assert settings["title"] == "Helper desk" and settings["welcome"] == "Hi"
            # The look changes; the website setting stays.
            await _set(c, settings={"title": "Desk"})
            assert (await _state(c))["public"]["settings"]["embed"]["on"] is True

    async def test_refused(self, pdeck):
        async with _client() as c:
            await _publish(c)
            for bad in ({"on": "yes"}, {"on": True, "sites": ["http://example.com"]},
                        {"on": True, "sites": "example.com"}, "on",
                        {"on": True, "sites": [f"https://s{i}.example.com" for i in range(pa.EMBED_MAX_SITES + 1)]}):
                r = await _set(c, settings={"embed": bad})
                assert r.status_code == 400, bad
            assert "embed" not in (await _state(c))["public"]["settings"]


# ── The page in a frame ──────────────────────────────────────────────────


class TestFraming:
    async def test_frame_ancestors_follow_the_setting(self, pdeck, shell):
        async with _client() as c:
            await _publish(c)
            assert _ancestors(await c.get(f"/a/{SLUG}")) == "frame-ancestors 'self'"
            await _set(c, settings={"embed": {"on": True, "sites": ["https://example.com"]}})
            r = await c.get(f"/a/{SLUG}?embed=1")
            assert r.status_code == 200
            assert _ancestors(r) == "frame-ancestors 'self' https://example.com"
            assert "x-frame-options" not in r.headers
            await _set(c, settings={"embed": {"on": True, "sites": []}})
            assert _ancestors(await c.get(f"/a/{SLUG}")) == "frame-ancestors 'self' *"
            # Another address, the preview: their own deck only.
            assert _ancestors(await c.get("/a/elsewhere")) == "frame-ancestors 'self'"
            assert _ancestors(await c.get("/a/_preview")) == "frame-ancestors 'self'"
            await _set(c, settings={"embed": {"on": False, "sites": []}})
            assert _ancestors(await c.get(f"/a/{SLUG}")) == "frame-ancestors 'self'"

    async def test_unpublished_page_is_not_framed(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings={"embed": {"on": True, "sites": []}})
            assert _ancestors(await c.get(f"/a/{SLUG}")) == "frame-ancestors 'self' *"
            r = await _set(c, on=False)
            assert r.status_code == 200, r.text
            assert _ancestors(await c.get(f"/a/{SLUG}")) == "frame-ancestors 'self'"


# ── The bubble's script ──────────────────────────────────────────────────


class TestScript:
    async def test_off_until_the_owner_turns_it_on(self, pdeck, shell):
        async with _client() as c:
            await _publish(c)
            r = await c.get(f"/a/{SLUG}/embed.js")
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/javascript")
            assert r.text == par.EMBED_OFF_JS
            assert (await c.get("/a/no-such-page/embed.js")).text == par.EMBED_OFF_JS

    async def test_the_page_in_the_script(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings={"title": "Helper desk", "accent": "#0f766e",
                                        "embed": {"on": True, "sites": ["https://example.com"]}})
            r = await c.get(f"/a/{SLUG}/embed.js")
            assert r.status_code == 200
            assert r.headers["cross-origin-resource-policy"] == "cross-origin"
            assert r.headers["x-content-type-options"] == "nosniff"
            assert "max-age" in r.headers["cache-control"]
            cfg = _config(r.text)
            assert cfg["slug"] == SLUG and cfg["url"].endswith(f"/a/{SLUG}?embed=1")
            assert cfg["url"].startswith("http")
            assert cfg["title"] == "Helper desk" and cfg["accent"] == "#0f766e"
            assert cfg["sites"] == ["https://example.com"]
            # Nothing of the owner's or the agent's beyond the page itself.
            for secret in ("ref", "owner", "port", "token", "process:"):
                assert secret not in json.dumps(cfg)

    async def test_a_title_cannot_close_the_script(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings={"title": "Desk </script><script>alert(1)</script>",
                                        "embed": {"on": True, "sites": []}})
            r = await c.get(f"/a/{SLUG}/embed.js")
            line = next(x for x in r.text.splitlines() if "var CONFIG = " in x)
            assert "</" not in line and "<\\/script>" in line
            assert _config(r.text)["title"].startswith("Desk </script>")

    async def test_paused_page_has_no_bubble(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings={"embed": {"on": True, "sites": []}})
            assert (await c.get(f"/a/{SLUG}/embed.js")).text != par.EMBED_OFF_JS
            await _set(c, paused=True)
            assert (await c.get(f"/a/{SLUG}/embed.js")).text == par.EMBED_OFF_JS

    async def test_other_websites_may_load_it(self, pdeck, shell):
        async with _client() as c:
            await _publish(c, settings={"embed": {"on": True, "sites": []}})
            r = await c.get(f"/a/{SLUG}/embed.js", headers=CROSS_SITE)
            assert r.status_code == 200 and "var CONFIG = {" in r.text
            r = await c.get(f"/fd/public/a/{SLUG}/picture", headers={**CROSS_SITE, "Sec-Fetch-Dest": "image"})
            assert r.status_code != 403
            # Nothing else of the page answers another website.
            for path in (f"/fd/public/a/{SLUG}", f"/fd/public/a/{SLUG}/me", "/fd/public-agents"):
                assert (await c.get(path, headers=CROSS_SITE)).status_code == 403, path
            r = await c.post(f"/a/{SLUG}/embed.js", headers={**CROSS_SITE, "Origin": "https://evil.example"})
            assert r.status_code == 403


def test_embed_asset_route():
    ok = origin_guard.embed_asset_route
    assert ok("GET", "/a/helper/embed.js") and ok("HEAD", "/a/helper/embed.js")
    assert ok("GET", "/fd/public/a/helper/picture")
    for method, path in (("POST", "/a/helper/embed.js"), ("GET", "/a/helper/embed.jsx"),
                         ("GET", "/a/helper/../embed.js"), ("GET", "/a/helper/sw.js"),
                         ("GET", "/fd/public/a/helper/me"), ("GET", "/fd/public/a/helper/picture/x"),
                         ("GET", "/a/Helper/embed.js")):
        assert not ok(method, path), (method, path)
    # The guard still refuses the same request on any other path.
    assert origin_guard.browser_refusal("GET", Headers(CROSS_SITE)) == "cross-site"


# ── A bubble's session ───────────────────────────────────────────────────


class TestBubbleSession:
    async def test_session_in_the_answer_only_in_a_bubble(self, pdeck):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]["code"]
            r = await _redeem(c, code)
            assert r.status_code == 200 and "session" not in r.json()
            r = await c.post(f"/fd/public/a/{SLUG}/redeem", json={"code": code, "remember": True}, headers=EMBED)
            assert r.status_code == 200
            assert re.fullmatch(r"[A-Za-z0-9_-]{43}", r.json()["session"])

    async def test_header_instead_of_cookie(self, pdeck):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]["code"]
            r = await c.post(f"/fd/public/a/{SLUG}/redeem", json={"code": code, "remember": True}, headers=EMBED)
            session = r.json()["session"]
            c.cookies.clear()
            refresh = f"/fd/public/a/{SLUG}/refresh"
            assert (await c.post(refresh)).status_code == 401
            r = await c.post(refresh, headers={**EMBED, "X-FD-Session": session})
            assert r.status_code == 200, r.text
            assert r.json()["token"]
            # Not a session: refused, not looked up.
            for bad in ("x" * 20, session + "!", "a b"):
                assert (await c.post(refresh, headers={"X-FD-Session": bad})).status_code == 401
            # Signing out with the header ends it.
            r = await c.post(f"/fd/public/a/{SLUG}/signout", headers={"X-FD-Session": session})
            assert r.status_code == 200
            assert (await c.post(refresh, headers={"X-FD-Session": session})).status_code == 401

    async def test_cookie_wins_over_the_header(self, pdeck):
        async with _client() as c:
            await _publish(c)
            a, b = await _codes(c, 2)
            r = await c.post(f"/fd/public/a/{SLUG}/redeem", json={"code": b["code"]}, headers=EMBED)
            other = r.json()["session"]
            c.cookies.clear()
            await _redeem(c, a["code"], remember=True)  # sets this page's cookie
            r = await c.post(f"/fd/public/a/{SLUG}/refresh", headers={"X-FD-Session": other})
            assert r.status_code == 200
            assert fd_auth.decode_public_token(r.json()["token"])["cid"] == a["id"]

    async def test_new_visitor_in_a_bubble(self, pdeck):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            r = await c.post(f"/fd/public/a/{SLUG}/start", json={"remember": False}, headers=EMBED)
            assert r.status_code == 200, r.text
            session = r.json()["session"]
            c.cookies.clear()
            r = await c.post(f"/fd/public/a/{SLUG}/refresh", headers={"X-FD-Session": session})
            assert r.status_code == 200
