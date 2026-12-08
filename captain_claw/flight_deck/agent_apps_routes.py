"""HTTP routes for agent apps (``agent_apps.py``).

* ``/fd/agent-apps`` — the agent's owner: list, make, change, delete, preview,
  "Build it" (``/builds``: Code's pipeline writes the app, ``agent_app_builds``),
  a quick draft from the agent's own model (``/generate``), pick an HTML file
  the agent made, and read everyone's records (``/{id}/entries``, its pickers
  ``/{id}/entries/values``, CSV): searched, sorted and filtered from the
  agent's datastore file (``app_entries``), or from the agent, newest first.
* ``/fd/agent-apps/check`` — the app check on HTML the owner brought (``app_check``).
* ``/fd/agent-apps/skill`` — a zip for the owner's own coding agent (``app_skill``).
* ``/fd/agent-apps/live`` + ``/fd/agent-apps/{id}/open|records`` — the owner
  using their own apps like anyone else: their own records (the agent's
  owner routes ``/api/datastore/app/...``; rows stamped as the owner's).
* ``/fd/agent-apps/use`` — a member of a shared agent: its apps for members,
  a frame address, and their own records.
* ``/fd/app-frames/{id}`` — the app itself, for a signed address only, with the
  frame's own sandboxing policy.
* The visitor's half lives with the public page's routes
  (``/fd/public/a/<slug>/apps``), which call the record helpers here.

Records are always relayed as the person (``shared_workspace.call_agent``:
the agent's member routes, signed for them), so the agent decides what is
theirs; Flight Deck never reads another member's rows for them.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sqlite3
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, Response

from captain_claw.flight_deck import agent_app_builds as builds
from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import agent_idle, app_check, app_entries, app_skill
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import data_library as dl
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.flight_deck.auth import get_current_user, get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

owner_router = APIRouter(prefix="/fd/agent-apps", tags=["agent-apps"])
frame_router = APIRouter(tags=["agent-apps-frame"])

NO_APP = "No such app"
FRAME_GONE = ("<!doctype html><meta charset=utf-8><body style=\"font:15px system-ui;color:#666;"
              "padding:2rem\">This app's address has expired. Close it and open it again.</body>")
RECORDS_LIMIT_MAX = 500
CHECK_TIMEOUT_S = 90.0
# Each browser check starts a Chromium: a few at once per deck, the rest wait.
_BROWSER_CHECKS = asyncio.Semaphore(2)


def _fail(exc: apps.AppError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


def _require_on() -> None:
    if not sharing.sharing_active():
        raise HTTPException(400, sw.SHARING_OFF_DETAIL)


# ── the owner ─────────────────────────────────────────────────────────────


async def _owned(user: dict, ref: str) -> sharing.AgentRecord:
    """The caller's own agent ``ref`` (one that can be shared)."""
    _require_on()
    try:
        sharing.parse_ref(ref)
    except ValueError:
        raise HTTPException(400, "Invalid agent reference") from None
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None or rec.owner != str(user["id"]):
        raise HTTPException(404, "Agent not found")
    reason = sharing.check_shareable(rec, rec.owner)
    if reason:
        raise HTTPException(400, reason)
    return rec


async def _owned_app(user: dict, app_id: str) -> tuple[dict, sharing.AgentRecord]:
    if not apps.valid_id(app_id):
        raise HTTPException(404, NO_APP)
    app = await get_db().get_agent_app(app_id)
    if app is None or app.get("owner_id") != str(user["id"]):
        raise HTTPException(404, NO_APP)
    return app, await _owned(user, app["agent_ref"])


@owner_router.get("")
async def list_apps(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The agent's apps, and where they can run."""
    rec = await _owned(user, ref)
    db = get_db()
    page = await db.get_public_agent(rec.ref)
    rows = await db.list_agent_apps(rec.ref)
    return {"apps": [apps.view(a) for a in rows], "guide": apps.GUIDE,
            "process": rec.runtime == "process",
            "public": bool(page and page.get("owner_id") == rec.owner),
            "max": apps.APPS_PER_AGENT}


@owner_router.get("/guide")
async def guide(user: dict = Depends(get_current_user)) -> dict:
    """What an app's HTML must do: for the owner to hand to their agent."""
    return {"guide": apps.GUIDE}


@owner_router.get("/skill")
async def skill(ref: str = Query(...), user: dict = Depends(get_current_user)) -> Response:
    """A skill for the owner's own coding agent (``app_skill``): how to build an
    app, a checker, a local harness, an example, and this agent's apps as they are."""
    rec = await _owned(user, ref)
    rows = await get_db().list_agent_apps(rec.ref, with_html=True)
    data = await asyncio.to_thread(app_skill.build_zip, rec.name, rows)
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{app_skill.ZIP_NAME}"', "Cache-Control": "no-store"})


@owner_router.post("/check")
async def check_html(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """The app check (``app_check``) on HTML the owner pasted, uploaded or
    edited: the file, then the app in a browser at phone size when this deck
    has one. What "Build it" runs, for an app that wasn't built here."""
    await _owned(user, str(body.get("ref") or ""))
    html = str(body.get("html") or "")
    if not html.strip():
        raise HTTPException(400, "The app has no HTML yet")
    async with _BROWSER_CHECKS:
        report = await app_check.check_html(html, timeout=CHECK_TIMEOUT_S)
    return report.as_dict()


@owner_router.post("/manifest")
async def manifest(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """What an HTML file says about itself (its ``captain-app`` block)."""
    return {"manifest": apps.read_manifest(str(body.get("html") or "")[: apps.HTML_MAX * 2])}


@owner_router.post("/generate")
async def generate(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """A quick draft: the agent's own model writes (or changes) the app in one answer."""
    from captain_claw.flight_deck import public_owner

    rec = await _owned(user, str(body.get("ref") or ""))
    try:
        html, tokens = await apps.generate(rec, str(body.get("description") or ""),
                                           str(body.get("html") or ""))
    except apps.AppError as exc:
        raise _fail(exc) from None
    await public_owner._count(get_db(), str(user["id"]), rec.slug, tokens)
    log.info("An agent wrote an app", agent=rec.slug, tokens=tokens, chars=len(html))
    return {"html": html, "manifest": apps.read_manifest(html)}


@owner_router.post("/builds")
async def start_build(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """"Build it": Code's pipeline (plan, build, review, check, fix) writes the
    app, or changes it (``build``: one more turn of that build; ``html``: the
    app as the editor has it)."""
    rec = await _owned(user, str(body.get("ref") or ""))
    try:
        started = await builds.start(user, rec, str(body.get("description") or ""),
                                     str(body.get("html") or ""), str(body.get("build") or ""))
        return {"build": builds.status(user, rec, started["id"])}
    except apps.AppError as exc:
        raise _fail(exc) from None


@owner_router.get("/builds")
async def list_builds(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The agent's latest app builds."""
    rec = await _owned(user, ref)
    return {"builds": builds.recent(user, rec)}


@owner_router.get("/builds/{build_id}")
async def build_status(build_id: str, ref: str = Query(...),
                       user: dict = Depends(get_current_user)) -> dict:
    """A build's steps, log and spend; its app and check once it's done."""
    rec = await _owned(user, ref)
    try:
        return {"build": builds.status(user, rec, build_id)}
    except apps.AppError as exc:
        raise _fail(exc) from None


@owner_router.post("/builds/{build_id}/stop")
async def stop_build(build_id: str, ref: str = Query(...),
                     user: dict = Depends(get_current_user)) -> dict:
    rec = await _owned(user, ref)
    try:
        return await builds.stop(user, rec, build_id)
    except apps.AppError as exc:
        raise _fail(exc) from None


@owner_router.get("/files")
async def agent_files(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The agent's own HTML files, to make an app from one."""
    rec = await _owned(user, ref)
    try:
        rec = await apps.running_record(rec)
        return {"files": await apps.html_files(rec)}
    except apps.AppError as exc:
        raise _fail(exc) from None


@owner_router.get("/files/read")
async def agent_file(ref: str = Query(...), path: str = Query(..., max_length=4096),
                     user: dict = Depends(get_current_user)) -> dict:
    rec = await _owned(user, ref)
    try:
        rec = await apps.running_record(rec)
        out = await apps.read_html_file(rec, path)
    except apps.AppError as exc:
        raise _fail(exc) from None
    return {**out, "manifest": apps.read_manifest(out["html"])}


@owner_router.post("/preview")
async def preview(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """A frame address for the app as the owner's form has it now, saved or
    not: the console answers its bridge itself, so nothing is saved. Only
    for the owner of an agent that can have apps."""
    await _owned(user, str(body.get("ref") or ""))
    text = str(body.get("html") or "")
    if not text.strip():
        raise HTTPException(400, "The app has no HTML yet")
    if len(text.encode("utf-8")) > apps.HTML_MAX:
        raise HTTPException(400, f"The app's HTML is too large ({apps.HTML_MAX // 1000:,} KB at most)")
    try:
        columns = apps.clean_columns(body.get("columns")) if body.get("columns") else []
    except apps.AppError:
        columns = []
    name = " ".join(str(body.get("name") or "App").split())[: apps.NAME_MAX]
    url = apps.add_draft(str(user["id"]), name=name, html=text, columns=columns)
    return {"url": url, "fields": apps.table_columns(columns)}


def _stored(fields: dict) -> dict:
    out = dict(fields)
    if "columns" in out:
        out["columns"] = json.dumps(out["columns"], ensure_ascii=False)
    return out


@owner_router.post("")
async def create_app(body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """Make an app: its table on the agent first (made, opened for records)."""
    rec = await _owned(user, str(body.get("ref") or ""))
    db = get_db()
    have = await db.list_agent_apps(rec.ref)
    if len(have) >= apps.APPS_PER_AGENT:
        raise HTTPException(400, f"{apps.APPS_PER_AGENT} apps per agent at most")
    try:
        fields = apps.clean_fields(body, partial=False)
        rec = await apps.running_record(rec)
        notes = await apps.ensure_table(rec, fields["table_name"], fields["columns"])
    except apps.AppError as exc:
        raise _fail(exc) from None
    fields.setdefault("position", len(have))
    app = await db.add_agent_app(agent_ref=rec.ref, owner_id=str(user["id"]), fields=_stored(fields))
    log.info("Agent app made", agent=rec.slug, app=app["id"], table=app["table_name"])
    await apps.push(db, rec.ref)   # open chats keep it from now on (their apps tool)
    return {"app": apps.view(app, html=True), "notes": notes}


# ── the owner, using an app ───────────────────────────────────────────────


@owner_router.get("/live")
async def live_apps(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The owner's switched-on apps on their agent, to use them (not edit)."""
    rec = await _owned(user, ref)
    rows = await get_db().list_agent_apps(rec.ref)
    return {"apps": [apps.user_view(a) for a in rows if a.get("enabled")]}


async def _usable(user: dict, app_id: str) -> tuple[dict, sharing.AgentRecord]:
    app, rec = await _owned_app(user, app_id)
    if not app.get("enabled"):
        raise HTTPException(404, NO_APP)
    return app, rec


async def _own_rows(user: dict, app_id: str, method: str, tail: str = "", *,
                    params: dict | None = None, json_body: Any = None) -> dict:
    """One of the agent's owner app routes, for the owner's own records."""
    app, rec = await _usable(user, app_id)
    try:
        rec = await apps.running_record(rec)
        resp = await apps._owner_call(rec, method, f"/api/datastore/app/{app['table_name']}/rows{tail}",
                                      params=params, json_body=json_body)
    except apps.AppError as exc:
        raise _fail(exc) from None
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        if resp.status_code in (404, 405):
            raise HTTPException(409, apps.AGENT_OUTDATED)
        raise HTTPException(502, sw.AGENT_ERROR_DETAIL)
    if resp.status_code >= 400:
        raise HTTPException(resp.status_code if resp.status_code < 500 else 502,
                            str(data.get("error") or sw.AGENT_ERROR_DETAIL)[:300])
    return data


@owner_router.post("/{app_id}/open")
async def owner_open(app_id: str, user: dict = Depends(get_current_user)) -> dict:
    app, _rec = await _usable(user, app_id)
    return opened(app)


@owner_router.get("/{app_id}/records")
async def owner_records(app_id: str, limit: int = Query(100), offset: int = Query(0),
                        order: str = Query("newest"), user: dict = Depends(get_current_user)) -> dict:
    params = {"limit": max(1, min(int(limit), RECORDS_LIMIT_MAX)), "offset": max(0, int(offset)),
              "order_dir": "asc" if order == "oldest" else "desc"}
    data = await _own_rows(user, app_id, "GET", params=params)
    return {"rows": data.get("rows") or [], "total": int(data.get("total") or 0)}


@owner_router.post("/{app_id}/records")
async def owner_add(app_id: str, body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    rows = body.get("rows")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(400, "Send at least one record")
    data = await _own_rows(user, app_id, "POST", json_body={"rows": rows})
    return {"rows": data.get("rows") or []}


@owner_router.post("/{app_id}/records/{record_id}")
async def owner_update(app_id: str, record_id: int, body: dict = Body(...),
                       user: dict = Depends(get_current_user)) -> dict:
    data = await _own_rows(user, app_id, "POST", "/update",
                           json_body={"id": record_id, "values": body.get("values")})
    return {"row": data.get("row")}


@owner_router.post("/{app_id}/records/{record_id}/delete")
async def owner_delete(app_id: str, record_id: int, user: dict = Depends(get_current_user)) -> dict:
    await _own_rows(user, app_id, "POST", "/delete", json_body={"id": record_id})
    return {"ok": True}


@owner_router.get("/{app_id}")
async def get_app(app_id: str, user: dict = Depends(get_current_user)) -> dict:
    app, _rec = await _owned_app(user, app_id)
    return {"app": apps.view(app, html=True)}


@owner_router.put("/{app_id}")
async def update_app(app_id: str, body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    """Change an app; a new table or new fields reach the agent first."""
    app, rec = await _owned_app(user, app_id)
    notes: list[str] = []
    try:
        fields = apps.clean_fields(body, partial=True)
        if "table_name" in fields or "columns" in fields:
            table = fields.get("table_name", app["table_name"])
            columns = fields.get("columns", apps.columns_of(app))
            rec = await apps.running_record(rec)
            notes = await apps.ensure_table(rec, table, columns)
    except apps.AppError as exc:
        raise _fail(exc) from None
    db = get_db()
    out = await db.update_agent_app(app_id, _stored(fields))
    await apps.push(db, app["agent_ref"])
    return {"app": apps.view(out or app, html=True), "notes": notes}


@owner_router.delete("/{app_id}")
async def delete_app(app_id: str, user: dict = Depends(get_current_user)) -> dict:
    """Delete an app. Its records stay in its table on the agent."""
    app, _rec = await _owned_app(user, app_id)
    db = get_db()
    await db.delete_agent_app(app_id)
    await apps.push(db, app["agent_ref"])
    return {"ok": True, "table": app["table_name"]}




async def _names(db, rec: sharing.AgentRecord) -> dict[str, Any]:
    """Who each creator id is, for the owner: their page's visitors by code."""
    from captain_claw.flight_deck import public_activity, usage_quota

    page = await db.get_public_agent(rec.ref)
    if not page or page.get("owner_id") != rec.owner:
        return {}
    codes = await db.list_public_codes(rec.ref, rec.owner, usage_quota.today())
    return public_activity.visitors_of(codes)


async def _who(db, rec: sharing.AgentRecord, creator: Any, visitors: dict, cache: dict) -> dict:
    c = creator if isinstance(creator, dict) else {}
    if c.get("kind") != "member":
        return {"kind": "owner", "name": "You"}
    uid = str(c.get("user_id") or "")
    v = visitors.get(uid)
    if v is not None:
        return {"kind": "visitor", "name": v.shown(str(c.get("name") or "")), "code_id": v.code_id}
    return {"kind": "member", "name": await sw.creator_display_name(db, uid, str(c.get("name") or ""), cache)}


async def _entries_page(db, rec, app: dict, visitors: dict, cache: dict, *, limit: int, offset: int) -> dict:
    data = await apps.table_rows(rec, app["table_name"], limit=limit, offset=offset)
    rows = []
    for r in data.get("rows") or []:
        if not isinstance(r, dict):
            continue
        who = await _who(db, rec, r.get("_creator"), visitors, cache)
        rows.append({**{k: v for k, v in r.items() if k not in ("_creator", "_created_by", "_created_by_name")},
                     "_who": who})
    return {"columns": [c for c in data.get("columns") or [] if c not in ("_created_by", "_created_by_name")],
            "rows": rows, "total": int(data.get("total") or 0)}


async def _local(app: dict, rec: sharing.AgentRecord) -> tuple[Any, dict[str, dict]] | None:
    """The agent's datastore file when Entries can read the app's table from
    it, and who saved its rows (each creator id as Entries shows them)."""
    path = app_entries.store_path(rec)
    if path is None:
        return None
    try:
        people = await asyncio.to_thread(app_entries.creators, path, app["table_name"])
    except sqlite3.Error:
        return None
    if people is None:
        return None
    db = get_db()
    visitors, cache = await _names(db, rec), {}
    who = {}
    for p in people:
        creator = {"kind": "member" if p["user_id"] else "owner", "user_id": p["user_id"], "name": p["name"]}
        who[p["user_id"]] = await _who(db, rec, creator, visitors, cache)
    return path, who


def _view(q: str, sort: str, dir: str, filters: str) -> dict:
    return {"q": q, "sort": sort, "desc": dir == "desc", "filters": dl._parse_filters(filters)}


async def _read_local(path, app: dict, who: dict[str, dict], view: dict, *, limit: int, offset: int) -> dict | None:
    try:
        page = await asyncio.to_thread(app_entries.read, path, app["table_name"],
                                       {u: w["name"] for u, w in who.items()}, limit=limit, offset=offset, **view)
    except ValueError as exc:
        raise HTTPException(400, f"That filter can't be used: {exc}") from None
    except sqlite3.Error as exc:
        raise HTTPException(503, f"The records can't be read right now: {exc}") from None
    if page is None:
        return None
    for r in page["rows"]:
        r["_who"] = who.get(str(r.pop("__by", "")), {"kind": "member", "name": "Someone"})
    return {**page, "narrowing": True}


async def _from_agent(app: dict, rec: sharing.AgentRecord, *, limit: int, offset: int,
                      visitors: dict | None = None, cache: dict | None = None) -> dict:
    """Without the file: the agent's own rows, newest first, nothing narrowed."""
    try:
        rec = await apps.running_record(rec)
    except apps.AppError as exc:
        raise _fail(exc) from None
    db = get_db()
    visitors = await _names(db, rec) if visitors is None else visitors
    page = await _entries_page(db, rec, app, visitors, {} if cache is None else cache, limit=limit, offset=offset)
    return {**page, "narrowing": False}


@owner_router.get("/{app_id}/entries")
async def entries(app_id: str, limit: int = Query(100, ge=1), offset: int = Query(0, ge=0),
                  q: str = "", sort: str = "", dir: str = "asc", filters: str = "",
                  user: dict = Depends(get_current_user)) -> dict:
    """Everyone's records in the app's table, each with who saved it (a
    visitor by their code's name, a member, or you): searched (*q*, every
    word somewhere in the record or its "Saved by"), filtered (*filters*, a
    JSON list as the Data library takes, "Saved by" as ``_who``) and sorted
    by a column or ``_who`` (*sort*, *dir*); newest first without a sort.
    ``narrowing`` is false when the agent's datastore isn't on this machine:
    then the agent's rows come newest first, unsearched."""
    app, rec = await _owned_app(user, app_id)
    limit = min(limit, apps.ENTRIES_LIMIT_MAX)
    local = await _local(app, rec)
    if local is not None:
        page = await _read_local(local[0], app, local[1], _view(q, sort, dir, filters), limit=limit, offset=offset)
        if page is not None:
            return page
    return await _from_agent(app, rec, limit=limit, offset=offset)


@owner_router.get("/{app_id}/entries/values")
async def entry_values(app_id: str, col: str, kind: str = "text", q: str = "", filters: str = "",
                       search: str = "", limit: int = Query(200, ge=1, le=1000),
                       user: dict = Depends(get_current_user)) -> dict:
    """One column's values (or "Saved by"'s names, ``col=_who``) for its
    filter to pick from, among the records the search and the other
    filters leave, with counts and its range."""
    app, rec = await _owned_app(user, app_id)
    local = await _local(app, rec)
    if local is None:
        raise HTTPException(409, "Search and filters need the agent's records on this deck.")
    path, who = local
    try:
        out = await asyncio.to_thread(app_entries.values, path, app["table_name"],
                                      {u: w["name"] for u, w in who.items()}, col=col, kind=kind, q=q,
                                      filters=dl._parse_filters(filters), search=search, limit=limit)
    except ValueError as exc:
        raise HTTPException(400, f"That filter can't be used: {exc}") from None
    except sqlite3.Error as exc:
        raise HTTPException(503, f"The records can't be read right now: {exc}") from None
    if out is None:
        raise HTTPException(409, "Search and filters need the agent's records on this deck.")
    return out


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


@owner_router.get("/{app_id}/entries/export")
async def export_entries(app_id: str, q: str = "", sort: str = "", dir: str = "asc", filters: str = "",
                         user: dict = Depends(get_current_user)) -> Response:
    """The records Entries shows (the same search, filters and order) as CSV,
    a "Saved by" column first; cells that a spreadsheet would run as a
    formula are defused."""
    app, rec = await _owned_app(user, app_id)
    view = _view(q, sort, dir, filters)
    local = await _local(app, rec)
    rows: list[dict] = []
    columns: list[str] = []
    narrowing = local is not None
    visitors, cache = None, {}
    while len(rows) < apps.EXPORT_ROWS_MAX:
        page = None
        if narrowing:
            page = await _read_local(local[0], app, local[1], view, limit=apps.ENTRIES_LIMIT_MAX, offset=len(rows))
            narrowing = page is not None
        if page is None:
            if visitors is None:
                visitors = await _names(get_db(), rec)
            page = await _from_agent(app, rec, limit=apps.ENTRIES_LIMIT_MAX, offset=len(rows),
                                     visitors=visitors, cache=cache)
        columns = columns or page["columns"]
        rows.extend(page["rows"])
        if len(page["rows"]) < apps.ENTRIES_LIMIT_MAX:
            break
    buf = io.StringIO()
    out = csv.writer(buf)
    out.writerow(["Saved by", *columns])
    for r in rows:
        out.writerow([_cell(r["_who"]["name"]), *(_cell(r.get(c)) for c in columns)])
    name = apps.table_slug(app["name"]) or "app"
    return Response(content="\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})


# ── records, as the person (members here, visitors from the page's routes) ─


async def person_record(db, user: dict, ref: str) -> sharing.AgentRecord:
    """The shared agent for one of its members (a visitor too): woken first
    when it sleeps."""
    try:
        return await sw.member_target(db, user, ref, fresh=False)
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None or not await agent_idle.wake(rec.slug):
        raise HTTPException(409, "The agent is asleep or stopped. Try again in a moment.")
    return await sw.member_target(db, user, ref, fresh=False)


def _app_path(app: dict, tail: str = "") -> str:
    return f"/api/speaker/datastore/app/{app['table_name']}/rows{tail}"


def _body(resp) -> dict:
    try:
        data = resp.json()
    except ValueError:
        raise HTTPException(502, sw.AGENT_ERROR_DETAIL) from None
    if not isinstance(data, dict):
        raise HTTPException(502, sw.AGENT_ERROR_DETAIL)
    return data


async def records_list(user: dict, app: dict, *, limit: int, offset: int, order: str) -> dict:
    db = get_db()
    rec = await person_record(db, user, app["agent_ref"])
    params = {"limit": max(1, min(int(limit), RECORDS_LIMIT_MAX)), "offset": max(0, int(offset)),
              "order_dir": "asc" if order == "oldest" else "desc"}
    data = _body(await sw.call_agent(db, user, rec, "GET", _app_path(app), params=params))
    return {"rows": data.get("rows") or [], "total": int(data.get("total") or 0)}


async def records_add(user: dict, app: dict, rows: Any) -> dict:
    if not isinstance(rows, list) or not rows:
        raise HTTPException(400, "Send at least one record")
    db = get_db()
    rec = await person_record(db, user, app["agent_ref"])
    data = _body(await sw.call_agent(db, user, rec, "POST", _app_path(app), json_body={"rows": rows}))
    return {"rows": data.get("rows") or []}


async def record_update(user: dict, app: dict, record_id: int, values: Any) -> dict:
    db = get_db()
    rec = await person_record(db, user, app["agent_ref"])
    data = _body(await sw.call_agent(db, user, rec, "POST", _app_path(app, "/update"),
                                     json_body={"id": record_id, "values": values}))
    return {"row": data.get("row")}


async def record_delete(user: dict, app: dict, record_id: int) -> dict:
    db = get_db()
    rec = await person_record(db, user, app["agent_ref"])
    await sw.call_agent(db, user, rec, "POST", _app_path(app, "/delete"), json_body={"id": record_id})
    return {"ok": True}


def opened(app: dict) -> dict:
    """What the person's page needs to open an app."""
    return {"app": apps.user_view(app), "url": apps.frame_url(app), "fields": apps.table_columns(app)}


# ── a member of a shared agent ────────────────────────────────────────────

member_router = APIRouter(prefix="/fd/agent-apps/use", tags=["agent-apps-member"])


async def _member_app(user: dict, app_id: str) -> dict:
    _require_on()
    if not apps.valid_id(app_id):
        raise HTTPException(404, NO_APP)
    app = await get_db().get_agent_app(app_id)
    if app is None or not apps.open_for_members(app, app["agent_ref"]):
        raise HTTPException(404, NO_APP)
    rec = await asyncio.to_thread(sharing.resolve_agent_record, app["agent_ref"])
    if rec is None or str(user["id"]) == rec.owner:
        raise HTTPException(404, NO_APP)
    if not await sharing.member_check(get_db(), rec.ref, rec.owner, str(user["id"]),
                                      max_age=sharing.MEMBERSHIP_CACHE_TTL_S):
        raise HTTPException(404, NO_APP)
    return app


@member_router.get("")
async def member_apps(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """A shared agent's apps for its members (none for its owner)."""
    _require_on()
    try:
        sharing.parse_ref(ref)
    except ValueError:
        raise HTTPException(400, "Invalid agent reference") from None
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None or str(user["id"]) == rec.owner:
        return {"apps": []}
    if not await sharing.member_check(get_db(), ref, rec.owner, str(user["id"]),
                                      max_age=sharing.MEMBERSHIP_CACHE_TTL_S):
        raise HTTPException(404, sw.NOT_SHARED_DETAIL)
    rows = await get_db().list_agent_apps(ref)
    return {"apps": [apps.user_view(a) for a in rows if apps.open_for_members(a, ref)]}


@member_router.post("/{app_id}/open")
async def member_open(app_id: str, user: dict = Depends(get_current_user)) -> dict:
    return opened(await _member_app(user, app_id))


@member_router.get("/{app_id}/records")
async def member_records(app_id: str, limit: int = Query(100), offset: int = Query(0),
                         order: str = Query("newest"), user: dict = Depends(get_current_user)) -> dict:
    return await records_list(user, await _member_app(user, app_id), limit=limit, offset=offset, order=order)


@member_router.post("/{app_id}/records")
async def member_add(app_id: str, body: dict = Body(...), user: dict = Depends(get_current_user)) -> dict:
    return await records_add(user, await _member_app(user, app_id), body.get("rows"))


@member_router.post("/{app_id}/records/{record_id}")
async def member_update(app_id: str, record_id: int, body: dict = Body(...),
                        user: dict = Depends(get_current_user)) -> dict:
    return await record_update(user, await _member_app(user, app_id), record_id, body.get("values"))


@member_router.post("/{app_id}/records/{record_id}/delete")
async def member_delete(app_id: str, record_id: int, user: dict = Depends(get_current_user)) -> dict:
    return await record_delete(user, await _member_app(user, app_id), record_id)


# ── the frame ─────────────────────────────────────────────────────────────


@frame_router.get("/fd/app-frames/draft/{token}")
async def draft_frame(token: str) -> Response:
    """A draft the owner is previewing (its random address is the key)."""
    held = apps.draft(token)
    if held is None:
        return HTMLResponse(FRAME_GONE, status_code=404, headers=apps.FRAME_HEADERS)
    return HTMLResponse(apps.frame_html(held), headers=apps.FRAME_HEADERS)


@frame_router.get("/fd/app-frames/{app_id}")
async def frame(app_id: str, e: str = Query(""), s: str = Query("")) -> Response:
    """The app, for a signed address only, sandboxed by its own policy."""
    if not apps.check(app_id, e, s):
        return HTMLResponse(FRAME_GONE, status_code=403, headers=apps.FRAME_HEADERS)
    db = get_db()
    app = await db.get_agent_app(app_id)
    if app is None:
        return HTMLResponse(FRAME_GONE, status_code=404, headers=apps.FRAME_HEADERS)
    from captain_claw.flight_deck import creators

    trusted = await creators.owner_trusted(db, str(app.get("owner_id") or ""))
    return HTMLResponse(apps.frame_html(app), headers=apps.frame_headers(trusted))
