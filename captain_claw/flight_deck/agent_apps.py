"""Agent apps: small web apps an agent's owner makes for the people who use
the agent: its public page's visitors and the members it is shared with.

* **An app is one HTML file** (``HTML_MAX`` bytes at most). The owner pastes
  it, uploads it, picks one the agent made, or has the agent's own model write
  it from a description (``generate``). The file may declare its name and its
  record fields in a ``<script type="application/json" id="captain-app">``
  block (``read_manifest``), so an agent-made app fills the form by itself.
* **It runs in a frame of its own**, served at ``/fd/app-frames/<id>`` with a
  short-lived signed address (``sign`` / ``check``) and a CSP that sandboxes it
  (``FRAME_CSP``): an opaque origin (it never reads the page's sign-in, even
  when the address is opened on its own), no network calls (``connect-src
  'none'``), scripts, styles and pictures from https allowed.
* **Its only way out is the bridge**, ``window.captain`` (``BRIDGE_JS``, put in
  front of the app's own scripts): requests posted to the page that holds the
  frame, which answers each one through Flight Deck — the person's own records
  (list / save / update / remove), and ``send`` (a chat message, when the
  owner allows it). Requests carry a per-opening nonce from the frame's
  address, so a document the frame navigated to can't ask.
* **Records go to the app's table** in the agent's datastore: one table per
  app (``app_<name>``), the owner's, opened for members' rows
  (``ensure_table``). Each row is stamped with who added it; a visitor or a
  member reaches only their own rows (the agent's ``/api/speaker/datastore/
  app/...`` routes), the owner reads everyone's (``entries``) and uses the apps
  with their own rows (the agent's owner routes ``/api/datastore/app/...``).
* **The chat keeps them too**: each conversation of a visitor or a member
  tells its agent which apps are live for them (``fd_speaker_apps``: when it
  connects, and again whenever the owner changes an app — ``push``), and the
  agent's ``apps`` tool adds, lists, changes and deletes the person's own
  records there from what they say, under the same rules as the app.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html as html_mod
import json
import re
import secrets
import time
from typing import Any

import httpx

from captain_claw.flight_deck import agent_idle
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.logging import get_logger

log = get_logger(__name__)

NAME_MAX = 60
DESCRIPTION_MAX = 300
ICON_MAX = 8
HTML_MAX = 1_000_000                 # bytes (UTF-8)
COLUMNS_MAX = 40
APPS_PER_AGENT = 20
TYPES = ("text", "integer", "real", "boolean", "date", "datetime", "json")
TABLE_PREFIX = "app_"
# Every app's table has it: when the record was saved, set by the agent on
# each new record (the app can't write it).
STAMP_COLUMN = {"name": "saved_at", "type": "datetime"}
TICKET_TTL_S = 3600
ENTRIES_LIMIT_MAX = 500
EXPORT_ROWS_MAX = 20_000
GENERATE_DESCRIPTION_MAX = 4000
GENERATE_MAX_TOKENS = 16_000
GENERATE_TIMEOUT_S = 300
AGENT_TIMEOUT_S = 20.0

_TABLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,59}$")
_COLUMN_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_MANIFEST_RE = re.compile(
    r"<script\b[^>]*\bid\s*=\s*[\"']captain-app[\"'][^>]*>(.*?)</script\s*>", re.I | re.S)
_FENCE_RE = re.compile(r"```(?:html|HTML)?\s*\n(.*?)```", re.S)

# The frame's own policy (a response header, so it holds even when the address
# is opened on its own): sandboxed to an opaque origin, nothing fetched from
# script, scripts / styles / fonts / pictures from https or inline, no forms
# sent anywhere, framed only by this deck's own pages.
FRAME_SANDBOX = ("allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox "
                 "allow-modals allow-downloads")
FRAME_CSP = (
    "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' https:; "
    "style-src 'unsafe-inline' https:; img-src data: blob: https:; font-src data: https:; "
    "media-src data: blob: https:; connect-src 'none'; worker-src 'none'; form-action 'none'; "
    "base-uri 'none'; object-src 'none'; frame-ancestors 'self'; sandbox " + FRAME_SANDBOX)
FRAME_HEADERS = {"Content-Security-Policy": FRAME_CSP, "Cache-Control": "no-store",
                 "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"}
# The app of a creator an admin hasn't trusted (creators.py): its links open
# windows that stay sandboxed, so it can't open a page of its own choosing
# with full rights under the deck's name.
CONTAINED_SANDBOX = FRAME_SANDBOX.replace("allow-popups-to-escape-sandbox ", "")
CONTAINED_HEADERS = {**FRAME_HEADERS, "Content-Security-Policy": FRAME_CSP.replace(
    FRAME_SANDBOX, CONTAINED_SANDBOX)}


def frame_headers(trusted: bool) -> dict[str, str]:
    """The frame's headers: its owner trusted (an admin, or a creator an admin
    trusts) or not."""
    return FRAME_HEADERS if trusted else CONTAINED_HEADERS

NOT_PROCESS = ("Apps keep their records in the agent's datastore, which only an agent "
               "running as a process shares. This agent can't have apps.")
AGENT_STOPPED = "The agent is stopped. Start it, then save the app (it keeps the app's records)."
AGENT_OUTDATED = "This agent needs an update before it can keep an app's records."


class AppError(Exception):
    """Why an app can't be saved or run, as said to the person (``status`` for the route)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ── the form ──────────────────────────────────────────────────────────────


def valid_id(app_id: object) -> bool:
    return isinstance(app_id, str) and bool(_ID_RE.fullmatch(app_id))


def _one_line(value: object, cap: int) -> str:
    return " ".join(str(value or "").split())[:cap]


def table_slug(text: str) -> str:
    """A table name from any text: lowercase letters, digits and _."""
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    if s and not s[0].isalpha():
        s = "t_" + s
    return s[:40] or "records"


def full_table(name: str) -> str:
    """The datastore table of an app named *name* (``app_`` in front once)."""
    s = table_slug(name)
    return s if s.startswith(TABLE_PREFIX) else (TABLE_PREFIX + s)[:60]


def clean_columns(raw: Any) -> list[dict]:
    """``[{name, type}]`` from a list of those or a ``{name: type}`` map."""
    if isinstance(raw, dict):
        raw = [{"name": k, "type": v} for k, v in raw.items()]
    if not isinstance(raw, list) or not raw:
        raise AppError("Give the app at least one record field")
    out: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise AppError("A record field has a name and a type")
        name = str(item.get("name") or "").strip()
        kind = str(item.get("type") or "text").strip().lower()
        if not _COLUMN_RE.fullmatch(name):
            raise AppError(f"“{name[:40]}” can't be a field name: lowercase letters, digits and _, "
                           "starting with a letter")
        if kind not in TYPES:
            raise AppError(f"“{name}” has an unknown type “{kind[:20]}” ({', '.join(TYPES)})")
        if name in seen:
            raise AppError(f"“{name}” is there twice")
        seen.add(name)
        if name == STAMP_COLUMN["name"]:
            continue   # every app's table has it anyway
        out.append({"name": name, "type": kind})
    if not out:
        raise AppError("Give the app at least one record field")
    if len(out) > COLUMNS_MAX:
        raise AppError(f"{COLUMNS_MAX} record fields at most")
    return out


def clean_fields(body: dict, *, partial: bool) -> dict:
    """The app's fields from the owner's form, checked; only those given when
    *partial*. Raises :class:`AppError`."""
    out: dict = {}
    if "name" in body or not partial:
        name = _one_line(body.get("name"), NAME_MAX)
        if not name:
            raise AppError("Give the app a name")
        out["name"] = name
    if "description" in body:
        out["description"] = str(body.get("description") or "").strip()[:DESCRIPTION_MAX]
    if "icon" in body:
        out["icon"] = _one_line(body.get("icon"), ICON_MAX)
    if "html" in body or not partial:
        text = str(body.get("html") or "")
        if not text.strip():
            raise AppError("The app has no HTML yet")
        if len(text.encode("utf-8")) > HTML_MAX:
            raise AppError(f"The app's HTML is too large ({HTML_MAX // 1000:,} KB at most)")
        out["html"] = text
    if "table" in body or not partial:
        raw = str(body.get("table") or "").strip() or out.get("name", "")
        table = full_table(raw)
        if not _TABLE_RE.fullmatch(table):
            raise AppError("That table name can't be used")
        out["table_name"] = table
    if "columns" in body or not partial:
        out["columns"] = clean_columns(body.get("columns"))
    for flag in ("visitors", "members", "chat", "enabled"):
        if flag in body:
            out[flag] = 1 if body.get(flag) else 0
    return out


def read_manifest(text: str) -> dict:
    """What an app's HTML says about itself (its ``captain-app`` block):
    ``{name, description, icon, table, columns}``, each only when given and
    usable. Never raises."""
    m = _MANIFEST_RE.search(text or "")
    if not m:
        return {}
    try:
        data = json.loads(html_mod.unescape(m.group(1)).strip() or "{}")
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict = {}
    if data.get("name"):
        out["name"] = _one_line(data["name"], NAME_MAX)
    if data.get("description"):
        out["description"] = str(data["description"]).strip()[:DESCRIPTION_MAX]
    if data.get("icon"):
        out["icon"] = _one_line(data["icon"], ICON_MAX)
    if data.get("table"):
        out["table"] = full_table(str(data["table"]))
    fields = data.get("fields", data.get("columns"))
    if fields:
        try:
            out["columns"] = clean_columns(fields)
        except AppError:
            pass
    return out


def view(app: dict, *, html: bool = False) -> dict:
    """An app as its owner's console shows it."""
    out = {k: app.get(k) for k in ("id", "agent_ref", "name", "description", "icon", "table_name",
                                   "position", "version", "created_at", "updated_at")}
    out["columns"] = columns_of(app)
    for flag in ("visitors", "members", "chat", "enabled"):
        out[flag] = bool(app.get(flag))
    if html:
        out["html"] = app.get("html") or ""
    return out


def columns_of(app: dict) -> list[dict]:
    """The fields the owner declared (without ``saved_at``)."""
    raw = app.get("columns")
    if isinstance(raw, list):
        return raw
    try:
        cols = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return cols if isinstance(cols, list) else []


def table_columns(app_or_columns: dict | list) -> list[dict]:
    """The app's table's fields: the declared ones and ``saved_at``."""
    cols = app_or_columns if isinstance(app_or_columns, list) else columns_of(app_or_columns)
    return [*cols, dict(STAMP_COLUMN)]


def user_view(app: dict) -> dict:
    """An app as the people who use it see it (no HTML, no table)."""
    return {"id": app["id"], "name": app.get("name") or "", "icon": app.get("icon") or "",
            "description": app.get("description") or "", "chat": bool(app.get("chat")),
            "version": int(app.get("version") or 1)}


def open_for_visitors(app: dict, agent_ref: str) -> bool:
    return bool(app.get("enabled")) and bool(app.get("visitors")) and app.get("agent_ref") == agent_ref


def open_for_members(app: dict, agent_ref: str) -> bool:
    return bool(app.get("enabled")) and bool(app.get("members")) and app.get("agent_ref") == agent_ref


def speaker_apps(rows: list[dict], agent_ref: str, *, public: bool) -> list[dict]:
    """The apps live for a visitor (*public*) or a member of *agent_ref*, as
    its agent gets them for the chat (``fd_speaker_apps``): name, what it is,
    its table and its fields (``saved_at`` is the agent's). Apps without
    fields keep nothing, so the chat gets none of them."""
    live = open_for_visitors if public else open_for_members
    out = []
    for app in rows:
        cols = columns_of(app)
        if live(app, agent_ref) and cols:
            out.append({"name": app.get("name") or "", "description": app.get("description") or "",
                        "table": app.get("table_name") or "",
                        "fields": [{"name": c.get("name"), "type": c.get("type")} for c in cols
                                   if isinstance(c, dict)]})
    return out


# The conversations open on each agent (a visitor's or a member's), for push.
_OPEN: dict[str, set[Any]] = {}


def attach(conn: Any) -> None:
    _OPEN.setdefault(conn.ref, set()).add(conn)


def detach(conn: Any) -> None:
    conns = _OPEN.get(conn.ref)
    if conns is not None:
        conns.discard(conn)
        if not conns:
            _OPEN.pop(conn.ref, None)


async def send_live(db: Any, conn: Any) -> None:
    """One conversation's agent gets the apps live for its person. Never
    raises: a conversation never fails on its apps."""
    up = getattr(conn, "upstream", None)
    if up is None or getattr(conn, "closed", False) or not getattr(conn, "apps_live", False):
        return
    if getattr(conn, "runtime", "") != "process":
        return
    try:
        rows = await db.list_agent_apps(conn.ref)
        frame = {"type": "fd_speaker_apps",
                 "apps": speaker_apps(rows, conn.ref, public=bool(getattr(conn, "public", False)))}
        await up.send(json.dumps(frame))
    except Exception as exc:  # noqa: BLE001 — the agent's socket closing, an unreadable list
        log.info("Could not tell the agent its live apps", agent=getattr(conn, "slug", ""),
                 error=type(exc).__name__)


async def push(db: Any, agent_ref: str) -> None:
    """The owner changed an app: every open conversation on the agent gets
    the fresh list."""
    for conn in list(_OPEN.get(agent_ref, ())):
        await send_live(db, conn)


# ── the frame ─────────────────────────────────────────────────────────────

_KEY = secrets.token_bytes(32)   # per process: an address outlives no restart


def _sig(app_id: str, exp: int) -> str:
    return hmac.new(_KEY, f"{app_id}|{exp}".encode(), hashlib.sha256).hexdigest()[:40]


def frame_url(app: dict, *, now: float | None = None) -> str:
    """The frame's signed address, good for TICKET_TTL_S."""
    exp = int((now if now is not None else time.time()) + TICKET_TTL_S)
    return f"/fd/app-frames/{app['id']}?v={int(app.get('version') or 1)}&e={exp}&s={_sig(app['id'], exp)}"


def check(app_id: str, exp: str, sig: str, *, now: float | None = None) -> bool:
    try:
        e = int(exp)
    except (TypeError, ValueError):
        return False
    if e < (now if now is not None else time.time()):
        return False
    return valid_id(app_id) and hmac.compare_digest(_sig(app_id, e), str(sig or ""))


# Drafts: the owner's console previews an app before it is saved. Held here
# for TICKET_TTL_S under a random token (the address is the capability),
# DRAFTS_MAX at most (the oldest go first).
DRAFTS_MAX = 64
_DRAFTS: dict[str, tuple[float, dict]] = {}


def add_draft(owner_id: str, *, name: str, html: str, columns: list[dict],
              now: float | None = None) -> str:
    """Hold a draft app; its frame's address."""
    t = now if now is not None else time.time()
    for key in [k for k, (exp, _a) in _DRAFTS.items() if exp < t]:
        _DRAFTS.pop(key, None)
    while len(_DRAFTS) >= DRAFTS_MAX:
        _DRAFTS.pop(next(iter(_DRAFTS)))
    token = secrets.token_urlsafe(24)
    _DRAFTS[token] = (t + TICKET_TTL_S, {"id": "draft", "owner_id": owner_id, "name": name,
                                         "html": html, "columns": columns})
    return f"/fd/app-frames/draft/{token}"


def draft(token: str, *, now: float | None = None) -> dict | None:
    held = _DRAFTS.get(str(token or ""))
    if held is None:
        return None
    if held[0] < (now if now is not None else time.time()):
        _DRAFTS.pop(token, None)
        return None
    return held[1]


# Put in front of the app's own scripts. ES5, no dependencies. The page that
# holds the frame answers; the nonce comes from the frame's address (#cc=…).
BRIDGE_JS = r"""(function(){
var n=(String(location.hash).match(/[#&]cc=([A-Za-z0-9_-]{8,64})/)||[])[1]||"";
var seq=0,wait={};
function call(op,args){return new Promise(function(ok,no){var id=++seq;wait[id]=[ok,no];
try{parent.postMessage({cc:"captain-app",n:n,id:id,op:op,args:args||{}},"*")}catch(e){delete wait[id];no(e)}})}
addEventListener("message",function(e){if(e.source!==parent)return;var d=e.data;
if(!d||d.cc!=="captain-app"||d.n!==n||!wait[d.re])return;var w=wait[d.re];delete wait[d.re];
if(d.ok)w[0](d.data);else w[1](new Error(d.error||"That didn't work"))});
var c={app:__APP__,fields:__FIELDS__,
me:function(){return call("me")},
list:function(o){return call("list",o||{})},
save:function(r){return call("save",{rows:[r]}).then(function(x){return x[0]})},
saveMany:function(r){return call("save",{rows:r})},
update:function(id,v){return call("update",{id:id,values:v})},
remove:function(id){return call("remove",{id:id})},
send:function(t){return call("send",{text:String(t==null?"":t)})},
close:function(){return call("close")}};
try{Object.freeze(c)}catch(e){}
window.captain=c;call("ready",{}).catch(function(){});
})();"""


def _js(value: Any) -> str:
    # JSON in a <script>: "</" and U+2028/9 can't end the script or the string.
    return (json.dumps(value, ensure_ascii=False).replace("</", "<\\/")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def frame_html(app: dict) -> str:
    """The app's HTML with the bridge in front of its own scripts."""
    bridge = (BRIDGE_JS.replace("__APP__", _js({"name": app.get("name") or "", "id": app["id"]}))
              .replace("__FIELDS__", _js(table_columns(app))))
    tag = "<script>" + bridge + "</script>"
    text = str(app.get("html") or "")
    for pattern in (r"<head\b[^>]*>", r"<html\b[^>]*>", r"<!doctype[^>]*>"):
        m = re.search(pattern, text, re.I)
        if m:
            return text[:m.end()] + tag + text[m.end():]
    return tag + text


# ── the agent, as its owner ──────────────────────────────────────────────


async def running_record(rec: sharing.AgentRecord) -> sharing.AgentRecord:
    """*rec* awake (an idle process agent is woken), or AppError."""
    if rec.runtime != "process":
        raise AppError(NOT_PROCESS)
    if not rec.running and await agent_idle.wake(rec.slug):
        rec = await asyncio.to_thread(sharing.resolve_agent_record, rec.ref) or rec
    if not rec.running or not rec.port:
        raise AppError(AGENT_STOPPED, 409)
    return rec


async def _owner_call(rec: sharing.AgentRecord, method: str, path: str, *, json_body: Any = None,
                      params: dict | None = None, timeout: float = AGENT_TIMEOUT_S) -> httpx.Response:
    """One of the agent's owner routes, with the token Flight Deck keeps for it."""
    query = dict(params or {})
    if rec.web_auth:
        query["token"] = rec.web_auth
    agent_idle.touch(rec.slug)
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            return await client.request(method, f"http://localhost:{int(rec.port)}{path}",
                                        params=query, json=json_body)
    except httpx.HTTPError:
        raise AppError("The agent isn't answering. Check that it's running and try again.", 502) from None


def _agent_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return ""
    return str(data.get("error") or "")[:300] if isinstance(data, dict) else ""


async def ensure_table(rec: sharing.AgentRecord, table: str, columns: list[dict]) -> list[str]:
    """The app's table on the agent: made when missing, fields it lacks added
    (never one dropped or retyped), and opened for members' rows. Returns notes
    for the owner (a field kept with another type)."""
    columns = table_columns(columns)
    resp = await _owner_call(rec, "GET", f"/api/datastore/tables/{table}")
    notes: list[str] = []
    if resp.status_code == 200:
        info = resp.json()
        if isinstance(info, dict) and (info.get("created_by") or {}).get("kind") == "member":
            raise AppError("A member's table already has that name. Pick another table name.")
        have = {c.get("name"): c.get("type") for c in (info.get("columns") or [])
                if isinstance(c, dict)}
        for col in columns:
            if col["name"] not in have:
                r = await _owner_call(rec, "POST", f"/api/datastore/tables/{table}/columns",
                                      json_body={"name": col["name"], "type": col["type"]})
                if r.status_code >= 300:
                    raise AppError(f"Couldn't add “{col['name']}” to the table: {_agent_error(r)}")
            elif have[col["name"]] != col["type"]:
                notes.append(f"“{col['name']}” stays {have[col['name']]} (the table already has it)")
    else:
        r = await _owner_call(rec, "POST", "/api/datastore/tables",
                              json_body={"name": table, "columns": columns})
        if r.status_code >= 300:
            raise AppError(f"Couldn't make the app's table: {_agent_error(r) or r.status_code}")
    r = await _owner_call(rec, "POST", f"/api/datastore/tables/{table}/open", json_body={"open": True})
    if r.status_code in (404, 405):
        raise AppError(AGENT_OUTDATED, 409)
    if r.status_code >= 300:
        raise AppError(f"Couldn't open the table for records: {_agent_error(r) or r.status_code}")
    return notes


async def table_rows(rec: sharing.AgentRecord, table: str, *, limit: int, offset: int) -> dict:
    """A page of everyone's rows in the app's table, newest first, each with
    its ``_creator``; empty when the table isn't there."""
    resp = await _owner_call(rec, "GET", f"/api/datastore/tables/{table}/rows",
                             params={"limit": limit, "offset": offset, "order_by": "_id",
                                     "order_dir": "DESC"})
    if resp.status_code != 200:
        return {"columns": [], "rows": [], "total": 0}
    data = resp.json()
    return data if isinstance(data, dict) else {"columns": [], "rows": [], "total": 0}


async def html_files(rec: sharing.AgentRecord) -> list[dict]:
    """The agent's own HTML files (the owner's, not a member's), newest first."""
    resp = await _owner_call(rec, "GET", "/api/files")
    try:
        files = resp.json() if resp.status_code == 200 else []
    except ValueError:
        files = []
    out = []
    for f in files if isinstance(files, list) else []:
        if not isinstance(f, dict):
            continue
        name = str(f.get("filename") or "")
        if not name.lower().endswith((".html", ".htm")):
            continue
        creator = f.get("created_by") if isinstance(f.get("created_by"), dict) else {}
        if creator.get("kind") not in (None, "", "owner"):
            continue
        out.append({"path": str(f.get("physical") or ""), "name": name,
                    "logical": str(f.get("logical") or name),
                    "size": int(f.get("size") or 0), "modified": f.get("modified")})
    out.sort(key=lambda f: float(f.get("modified") or 0), reverse=True)
    return out[:200]


async def read_html_file(rec: sharing.AgentRecord, path: str) -> dict:
    """One of :func:`html_files` (only those), its text."""
    if path not in {f["path"] for f in await html_files(rec)}:
        raise AppError("No such HTML file on the agent", 404)
    resp = await _owner_call(rec, "GET", "/api/files/content", params={"path": path})
    data = resp.json() if resp.status_code == 200 else {}
    text = str(data.get("content") or "") if isinstance(data, dict) else ""
    if not text:
        raise AppError(_agent_error(resp) or "Couldn't read that file", 502 if resp.status_code >= 500 else 400)
    return {"name": path.rsplit("/", 1)[-1], "html": text}


# ── "Describe it": the agent's model writes the app ─────────────────────

GUIDE = """Build one HTML file: a small app for the people who use an agent on Captain Claw (its public page's visitors, its team members).

Rules
- One self-contained HTML file: inline <style> and <script>. Libraries may come from https CDNs (for example https://cdn.jsdelivr.net), but the app can't call any network API: fetch, XHR and WebSockets are blocked.
- It runs in a sandboxed frame: full screen on phones, a large window on computers. Mobile first, responsive, no fixed widths, large tap targets. System fonts. Readable in light and dark (prefers-color-scheme).
- No localStorage, sessionStorage, cookies or IndexedDB: they don't work in the frame. Keep data through window.captain.
- Never ask for passwords, card numbers or other secrets.

The bridge: window.captain is ready before the app's own scripts run. Every call returns a Promise; a failure rejects with an Error whose message can be shown as it is.
- captain.me() -> {name, kind: "visitor" | "member" | "owner" | "preview"}
- captain.list({limit?, offset?, order?: "newest" | "oldest"}) -> {rows: [{_id, ...fields}], total}: only this person's own records
- captain.save({field: value, ...}) -> the saved record, with its _id
- captain.saveMany([{...}, ...]) -> the saved records (50 at most)
- captain.update(_id, {field: value, ...}) -> the changed record
- captain.remove(_id) -> true
- captain.send("text") -> puts the text in this person's chat with the agent, as their message; the agent answers there. For buttons like "Ask the agent about my entries". It rejects when the owner doesn't allow it.
- captain.close() -> closes the app
- captain.fields -> the record fields, [{name, type}]
Values are text, numbers, true/false, null, or objects/arrays for json fields. Dates as "YYYY-MM-DD", date-times as ISO strings. A field the app didn't declare is refused.
Load the person's records with captain.list() when the app opens; show an empty state when there are none. Records also come from the chat (the person tells the agent and it saves them), so never assume the app wrote every record: show what list() gives, and leave out fields a record doesn't have.

Declare the app and its record fields once, in <head>:
<script type="application/json" id="captain-app">
{"name": "Workout log", "description": "Log workouts and see your week", "icon": "🏃",
 "table": "workouts",
 "fields": {"day": "date", "activity": "text", "minutes": "integer", "notes": "text"}}
</script>
Field names: lowercase letters, digits and _, starting with a letter. Types: text, integer, real, boolean, date, datetime, json.
Every record also has saved_at (a datetime: when it was saved), set for you: don't declare or write it; read it to show or sort by date.
The agent reads, adds and changes each person's records from the chat too (its apps tool: they say "I ran 5 km today" and it saves the record), so name fields plainly: the agent goes by their names."""


def generate_messages(description: str, current_html: str = "") -> list[dict]:
    system = ("You write small, polished, self-contained web apps. Follow the brief and the rules "
              "below exactly.\n\n" + GUIDE + "\n\nAnswer with the complete HTML file only, in one "
              "```html block, nothing before or after it.")
    if current_html.strip():
        user = (f"Change this app: {description}\n\nThe app as it is now:\n```html\n"
                f"{current_html}\n```")
    else:
        user = f"Make this app: {description}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def html_from_reply(text: str) -> str:
    """The HTML file in the model's answer (its ```html block, or the answer
    itself when it starts like a document)."""
    text = str(text or "").strip()
    blocks = _FENCE_RE.findall(text)
    if blocks:
        best = max(blocks, key=len).strip()
        if "<" in best:
            return best
    low = text.lower()
    start = min([i for i in (low.find("<!doctype"), low.find("<html")) if i >= 0], default=-1)
    return text[start:].strip() if start >= 0 else ""


async def generate(rec: sharing.AgentRecord, description: str, current_html: str = "") -> tuple[str, int]:
    """The agent's model writes (or changes) an app: ``(html, tokens)``."""
    description = str(description or "").strip()[:GENERATE_DESCRIPTION_MAX]
    if not description:
        raise AppError("Describe the app first")
    if len(current_html.encode("utf-8")) > HTML_MAX:
        raise AppError("The app is too large to change this way")
    rec = await running_record(rec)
    url = f"http://localhost:{int(rec.port)}/api/llm/complete"
    agent_idle.touch(rec.slug)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(GENERATE_TIMEOUT_S + 30, connect=5.0),
                                     trust_env=False) as client:
            resp = await client.post(url, params={"token": rec.web_auth} if rec.web_auth else {},
                                     json={"messages": generate_messages(description, current_html),
                                           "temperature": 0.4, "max_tokens": GENERATE_MAX_TOKENS,
                                           "timeout": GENERATE_TIMEOUT_S})
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise AppError("The agent isn't answering. Check that it's running and try again.", 409) from None
    except httpx.TimeoutException:
        raise AppError("The agent took too long. Try a shorter description, or again.", 504) from None
    finally:
        agent_idle.touch(rec.slug)
    try:
        data = resp.json()
    except ValueError:
        data = None
    if resp.status_code in (401, 403, 404) or not isinstance(data, dict):
        raise AppError("This agent can't write apps (it may need an update).", 409)
    if not data.get("ok"):
        raise AppError(f"The agent's model said: {str(data.get('error') or resp.status_code)[:300]}", 502)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    tokens = int(usage.get("total_tokens") or 0) or (
        int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
    out = html_from_reply(str(data.get("content") or ""))
    if not out:
        raise AppError("The agent's answer had no HTML in it. Try again, or describe it differently.", 502)
    if len(out.encode("utf-8")) > HTML_MAX:
        raise AppError("The agent wrote an app that's too large. Ask for a simpler one.", 502)
    return out, tokens
