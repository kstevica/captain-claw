"""Public pages in search engines, and for AI readers (llms.txt).

A public agent's page (``/a/<slug>``) and a creator's page (``/u/<handle>``)
ask search engines not to index them (the robots tag in public.html). An
owner may turn on **Let search engines find it** (the page's
``settings.search``): an admin always, a creator when the deck lets creators
(``creators_search`` in the deck config, off until an admin turns it on).
While the page is public, not held by the deck and not taken down, it is then
made to be found:

* its HTML drops noindex, names its canonical address and a description, and
  carries what anyone sees on the page as text (its name, line, welcome,
  starter questions, maker and note) for readers that never run the page's
  script; the script replaces that text when it starts;
* ``/sitemap.xml`` lists it, with its creator's page, which follows its
  pages: indexed while one of them is;
* ``/llms.txt`` lists it, and ``/a/<slug>/llms.txt`` says in Markdown what it
  does and how people and other AI agents reach it (its MCP and A2A addresses
  when its owner lets AI agents connect).

``/robots.txt`` lets crawlers in, as having none did, and names the sitemap
when anything is in it. None of this ever holds what a visitor said or has:
only what the page shows anyone.
"""

from __future__ import annotations

import asyncio
import html
import re
import time
from xml.sax.saxutils import escape as xml_escape

from fastapi import APIRouter, Request
from fastapi.responses import Response

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import creators
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck.auth import get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["public-search"])

SEARCH_DETAIL = "Your deck's admin hasn't let creators show their pages in search engines."
# The pages that may be found, read again after this long (or when one changes).
CACHE_TTL_S = 60.0
DESCRIPTION_MAX = 200
_TEXT_HEADERS = {"Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff"}
_CREATOR_PATH = re.compile(r"^/u/[a-z0-9-]+$")

# public.html's pieces the page's HTML rewrites (tests check the shell has them).
ROBOTS_TAG = re.compile(r'<meta name="robots" content="[^"]*"\s*/?>')
BOOT = re.compile(r'<div class="pub-boot"[^>]*>\s*<span></span>\s*</div>')
INDEX_ROBOTS = '<meta name="robots" content="index, follow, max-image-preview:large" />'

_pages: tuple[float, list[dict]] | None = None


def forget() -> None:
    """A page, its owner or the deck changed: read the pages again."""
    global _pages
    _pages = None


# ── Who may be found ──────────────────────────────────────────────────────


def search_on(settings: object) -> bool:
    """The page's owner turned on "Let search engines find it"."""
    return isinstance(settings, dict) and settings.get("search") is True


def creators_may(cfg: dict) -> bool:
    """The deck lets creators who aren't admins show their pages in search."""
    return isinstance(cfg, dict) and cfg.get("creators_search") is True


async def owner_may(db, owner_id: str, cfg: dict | None = None) -> bool:
    if await creators.owner_admin(db, owner_id):
        return True
    return creators_may(cfg if cfg is not None else await creators.deck_config(db))


def shown(row: dict | None, rec: sharing.AgentRecord | None) -> bool:
    """Public now and showing who it is: on, not held by the deck, not taken
    down (paused by its owner still shows who it is)."""
    return (bool(row) and bool(row.get("enabled")) and not row.get("held")
            and pa.taken_down(row) is None and pa.page_status(row, rec) != "gone")


async def indexable(db, row: dict | None, rec: sharing.AgentRecord | None) -> bool:
    """Whether search engines may index this page now."""
    if not pa.public_active() or not row or row.get("slug") == "_preview":
        return False
    if not search_on(pa.load_settings(row.get("settings"))) or not shown(row, rec):
        return False
    return await owner_may(db, str(row.get("owner_id") or ""))


async def pages(db) -> list[dict]:
    """Every page that may be found, as anyone sees it (kept CACHE_TTL_S)."""
    global _pages
    now = time.monotonic()
    if _pages is not None and now - _pages[0] < CACHE_TTL_S:
        return _pages[1]
    out: list[dict] = []
    if pa.public_active():
        from captain_claw.flight_deck.public_agent_routes import _page_disclaimer

        cfg = await creators.deck_config(db)
        may: dict[str, bool] = {}
        for row in await db.list_public_agents():
            if not row.get("enabled") or row.get("held") or not search_on(pa.load_settings(row.get("settings"))):
                continue
            oid = str(row.get("owner_id") or "")
            if oid not in may:
                may[oid] = await owner_may(db, oid, cfg)
            if not may[oid]:
                continue
            try:
                rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
                if not shown(row, rec):
                    continue
                made_by, _trusted = await pa.provenance(db, row)
                view = pa.page_view(row, rec, disclaimer=await _page_disclaimer(rec), made_by=made_by)
            except Exception:  # noqa: BLE001 — one page's trouble never hides the others
                log.debug("Search: page skipped", slug=row.get("slug"), exc_info=True)
                continue
            out.append({**view, "updated": str(row.get("updated_at") or "")[:10]})
    _pages = (now, out)
    return out


async def creator_indexable(db, path: str) -> bool:
    """A creator's page follows their pages: indexed while one of them is."""
    return bool(path) and any((p.get("made_by") or {}).get("path") == path for p in await pages(db))


# ── The page's HTML ───────────────────────────────────────────────────────


def _description(*texts: str) -> str:
    for text in texts:
        line = pa.one_line(text, DESCRIPTION_MAX)
        if line:
            return line
    return ""


def _head(base: str, path: str, description: str, llms: str = "") -> str:
    lines = []
    if description:
        lines.append(f'    <meta name="description" content="{html.escape(description, quote=True)}" />')
    if base:
        lines.append(f'    <link rel="canonical" href="{html.escape(base + path, quote=True)}" />')
    if llms:
        lines.append(f'    <link rel="alternate" type="text/markdown" href="{html.escape(llms, quote=True)}" />')
    return "\n".join(lines)


def _paragraphs(text: str, cls: str = "") -> str:
    attr = f' class="{cls}"' if cls else ""
    return "".join(f"<p{attr}>{html.escape(p.strip())}</p>"
                   for p in re.split(r"\n\s*\n|\n", text or "") if p.strip())


def _indexed(text: str, head: str, body: str) -> str:
    text = ROBOTS_TAG.sub(lambda _m: INDEX_ROBOTS, text, count=1)
    if head:
        text = re.sub(r"<title>.*?</title>", lambda m: f"{m.group(0)}\n{head}", text, count=1, flags=re.S)
    return BOOT.sub(lambda _m: body, text, count=1)


def dress_page(text: str, *, base: str, view: dict, made_by: dict | None,
               disclaimer: str = "") -> str:
    """An agent's page made to be found: indexable, its canonical address and
    description, and what anyone sees on it as text."""
    slug = view["slug"]
    title = view.get("title") or "Agent"
    head = _head(base, f"/a/{slug}", _description(view.get("tagline", ""), view.get("welcome", "")),
                 f"/a/{slug}/llms.txt")
    parts = [f"<h1>{html.escape(title)}</h1>"]
    if view.get("tagline"):
        parts.append(f'<p class="pub-static-line">{html.escape(view["tagline"])}</p>')
    parts.append(_paragraphs(view.get("welcome", "")))
    starters = [s for s in view.get("starters") or [] if s]
    if starters:
        parts.append("<h2>Ask it</h2><ul>" + "".join(f"<li>{html.escape(s)}</li>" for s in starters) + "</ul>")
    note = []
    if made_by:
        name = html.escape(made_by.get("name") or "")
        path = made_by.get("path") or ""
        who = f'<a href="{html.escape(path)}">{name}</a>' if _CREATOR_PATH.fullmatch(path) else name
        deck = f" on {html.escape(made_by['deck'])}" if made_by.get("deck") else ""
        note.append(f"Made by {who}{deck}.")
    if disclaimer:
        note.append(html.escape(disclaimer))
    if note:
        parts.append(f'<p class="pub-static-note">{" ".join(note)}</p>')
    return _indexed(text, head, f'<main class="pub-static">{"".join(parts)}</main>')


def dress_creator(text: str, *, base: str, view: dict) -> str:
    """A creator's page made to be found: their name, bio and agents as text."""
    path = view.get("path") or ""
    head = _head(base, path, _description(view.get("bio", "")))
    parts = [f"<h1>{html.escape(view.get('name') or '')}</h1>"]
    if view.get("deck"):
        parts.append(f'<p class="pub-static-line">On {html.escape(view["deck"])}</p>')
    parts.append(_paragraphs(view.get("bio", "")))
    agents = [a for a in view.get("agents") or [] if a.get("path")]
    if agents:
        items = "".join(
            f'<li><a href="{html.escape(a["path"])}">{html.escape(a.get("title") or "Agent")}</a>'
            + (f": {html.escape(a['tagline'])}" if a.get("tagline") else "") + "</li>"
            for a in agents)
        parts.append(f"<h2>Agents</h2><ul>{items}</ul>")
    return _indexed(text, head, f'<main class="pub-static">{"".join(parts)}</main>')


# ── robots.txt, sitemap.xml, llms.txt ─────────────────────────────────────


def _base(request: Request) -> str:
    from captain_claw.flight_deck.public_agent_routes import _share_base

    return _share_base(request)


def robots_txt(base: str, has_pages: bool) -> str:
    lines = ["User-agent: *", "Allow: /"]
    if base and has_pages:
        lines += ["", f"Sitemap: {base}/sitemap.xml"]
    return "\n".join(lines) + "\n"


def sitemap_xml(base: str, entries: list[dict]) -> str:
    urls: list[str] = []
    seen: set[str] = set()

    def add(path: str, updated: str = "") -> None:
        if path in seen:
            return
        seen.add(path)
        mod = f"<lastmod>{xml_escape(updated)}</lastmod>" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated) else ""
        urls.append(f"  <url><loc>{xml_escape(base + path)}</loc>{mod}</url>")

    for e in entries:
        add(f"/a/{e['slug']}", e.get("updated", ""))
    for e in entries:
        path = (e.get("made_by") or {}).get("path") or ""
        if _CREATOR_PATH.fullmatch(path):
            add(path)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            + "".join(u + "\n" for u in urls) + "</urlset>\n")


def _md(text: str) -> str:
    """One line of the page's own text, safe inside Markdown link text."""
    return pa.one_line(text, 500).replace("[", "(").replace("]", ")")


def llms_txt(base: str, deck: str, entries: list[dict]) -> str:
    lines = [f"# {_md(deck)}", "",
             f"> AI agents people can chat with on {_md(deck)}. Each has a web page; some can also "
             "be reached by other AI agents over MCP or A2A. Its owner can read conversations with it.",
             "", "## Agents", ""]
    for e in entries:
        line = f"- [{_md(e.get('title') or 'Agent')}]({base}/a/{e['slug']}/llms.txt)"
        if e.get("tagline"):
            line += f": {_md(e['tagline'])}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def agent_llms_txt(base: str, e: dict) -> str:
    slug = e["slug"]
    lines = [f"# {_md(e.get('title') or 'Agent')}", ""]
    if e.get("tagline"):
        lines += [f"> {_md(e['tagline'])}", ""]
    welcome = (e.get("welcome") or "").strip()
    if welcome:
        lines += [welcome, ""]
    made_by = e.get("made_by") or {}
    if made_by.get("name"):
        path = made_by.get("path") or ""
        who = f"[{_md(made_by['name'])}]({base}{path})" if _CREATOR_PATH.fullmatch(path) else _md(made_by["name"])
        lines += [f"Made by {who}" + (f" on {_md(made_by['deck'])}" if made_by.get("deck") else "") + ".", ""]
    lines += ["## Chat with it", ""]
    door = ("anyone can start: press Start for a code of your own" if e.get("auto")
            else "a visitor needs an access code from its owner")
    lines.append(f"- [Web page]({base}/a/{slug}): {door}.")
    if e.get("mcp"):
        lines.append(f"- [MCP server]({base}/a/{slug}/mcp): for AI agents; sign in with an access code "
                     f"as a bearer key, or OAuth (scope `public:{slug}`).")
        lines.append(f"- [A2A agent card]({base}/a/{slug}/.well-known/agent-card.json): for AI agents "
                     "that speak Agent2Agent; the same sign-in.")
    lines.append("")
    starters = [s for s in e.get("starters") or [] if s]
    if starters:
        lines += ["## Ask it", ""] + [f"- {_md(s)}" for s in starters] + [""]
    lines += ["## Good to know", "",
              "- Each visitor's conversations are their own; the agent's owner can read them."]
    if e.get("disclaimer"):
        lines.append(f"- {_md(e['disclaimer'])}")
    return "\n".join(lines) + "\n"


def _text(body: str, media: str = "text/plain; charset=utf-8") -> Response:
    return Response(body, media_type=media, headers=_TEXT_HEADERS)


def _not_found() -> Response:
    return Response("Not found", status_code=404, media_type="text/plain; charset=utf-8")


@router.get("/robots.txt")
async def robots(request: Request) -> Response:
    entries = await pages(get_db()) if pa.public_active() else []
    return _text(robots_txt(_base(request), bool(entries)))


@router.get("/sitemap.xml")
async def sitemap(request: Request) -> Response:
    entries = await pages(get_db()) if pa.public_active() else []
    return _text(sitemap_xml(_base(request), entries), "application/xml; charset=utf-8")


@router.get("/llms.txt")
async def llms(request: Request) -> Response:
    if not pa.public_active():
        return _not_found()
    db = get_db()
    entries = await pages(db)
    if not entries:
        return _not_found()
    from captain_claw.flight_deck.public_agent_routes import _deck_name

    return _text(llms_txt(_base(request), await _deck_name(db), entries))


@router.get("/a/{slug}/llms.txt")
async def agent_llms(slug: str, request: Request) -> Response:
    if not pa.public_active():
        return _not_found()
    entry = next((e for e in await pages(get_db()) if e["slug"] == slug), None)
    if entry is None:
        return _not_found()
    return _text(agent_llms_txt(_base(request), entry))
