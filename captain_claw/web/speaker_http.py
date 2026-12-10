"""Shared-agent member HTTP routes: the member's own saved/ files and the datastore (PR C).

Flight Deck reaches a member's Files and Datastore panels through
``/api/speaker/*`` — the ONLY HTTP paths that accept ``X-FD-Speaker`` (the
WebSocket handshake verifies its own). Each request carries the owner token
(the auth middleware, which runs first) AND a fresh HTTP assertion bound to
this one request (``aud="http"``, method, path; single-use nonce):
:func:`speaker.verify_http_assertion`. Every response after a successful
verify carries ``X-FD-Speaker-Ack``, so Flight Deck can tell a PR C agent
from an older one.

Payloads name files by their path below ``saved/`` and creators by kind, Flight
Deck user id and name snapshot — never a host path, host, port or token
(contract part 0b §2.2, G-C4). Ownership is decided here, on the agent, from
the verified principal (G-C2): Flight Deck's ``can_delete`` is display only.

Depends only on ``server.config`` and ``await server._speaker_session(p)``,
so tests can pass a stub server.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aiohttp import web

from captain_claw import app_records, saved_attribution, speaker
from captain_claw.logging import get_logger

log = get_logger(__name__)

# ── constants (contract part 0b §4) ──────────────────────────────────

MEMBER_UPLOAD_EXTENSIONS = (".csv", ".xlsx", ".xls", ".pdf", ".docx", ".doc", ".pptx", ".ppt",
                            ".md", ".txt", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
                            ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")
MEMBER_UPLOAD_MAX_BYTES = 25 * 1024 * 1024        # 26214400 — FD and agent
MEMBER_UPLOAD_QUOTA_BYTES = 200 * 1024 * 1024     # sum of valid stamped files of that member
MEMBER_DOWNLOAD_MAX_BYTES = 50 * 1024 * 1024
MEMBER_FILES_LIST_MAX = 2000
MEMBER_FILES_SCAN_MAX = 10_000
TABLE_NAME_RE = r"^[a-z0-9_]{1,128}$"
ORDER_BY_RE = r"^_?[a-z0-9_]{1,128}$"
FILE_ID_MAX = 1024
EXPORT_FORMATS = ("csv", "json", "xlsx")
_ROWS_LIMIT_MAX = 500
_UPLOAD_CHUNK = 64 * 1024

_TABLE_RE = re.compile(TABLE_NAME_RE)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

ONLY_MEMBERS_MESSAGE = "This route is only for Flight Deck shared-agent members"
HEADER_ELSEWHERE_MESSAGE = "X-FD-Speaker is only accepted on /api/speaker/ routes"
ASSERTION_REFUSED_MESSAGE = "speaker assertion refused"
PUBLIC_AGENT_MESSAGE = "Not available on a public agent"
NOT_AVAILABLE_MESSAGE = "Files and data aren't available in shared chats on this agent."
INTERNAL_MESSAGE = "internal error"
BAD_FILE_MESSAGE = "Invalid file"
NO_FILE_MESSAGE = "No such file"
DOWNLOAD_TOO_LARGE_MESSAGE = "That file is too large to open here (50 MB at most)"
BAD_TYPE_MESSAGE = "That kind of file can't be uploaded here"
UPLOAD_TOO_LARGE_MESSAGE = "That file is too large (25 MB at most)"
EMPTY_MESSAGE = "That file is empty"
QUOTA_MESSAGE = "You've used your 200 MB for files on this agent — delete some first."
NO_UPLOAD_MESSAGE = "No file in the upload"
BAD_FOLDER_MESSAGE = "Invalid upload folder"
NO_FREE_NAME_MESSAGE = "Try again in a second"
BAD_TABLE_MESSAGE = "Invalid table name"
PURGE_PATH = "/api/speaker/purge"
PURGE_VISITORS_ONLY_MESSAGE = "Only a public page's visitor is removed this way"
# A visitor's conversations past the owner's (or the deck's) retention.
EXPIRE_PATH = "/api/speaker/expire"
EXPIRE_BAD_MESSAGE = "Name a time: conversations last written before it go"
OWNER_MESSAGE_PATH = "/api/speaker/owner_message"
# The owner's own records in an app (owner token, never X-FD-Speaker).
OWNER_APP_ROWS = "/api/datastore/app/{name}/rows"
OWNER_MESSAGE_WAIT_S = 60.0
OWNER_MESSAGE_VISITORS_ONLY = "Only a public page's visitor gets the owner's messages this way"
OWNER_MESSAGE_EMPTY = "Write a message first (4,000 characters at most)"
OWNER_MESSAGE_BUSY = "They're in the middle of a reply. Try again in a minute."
CHECKIN_MESSAGE_PATH = "/api/speaker/checkin_message"
CHECKIN_MESSAGE_MAX = 1200
CHECKIN_KINDS = frozenset({"question", "finding"})
CHECKIN_VISITORS_ONLY = "Only a public page's visitor gets check-ins"
CHECKIN_BAD = "A check-in is a question or a finding, in a few sentences"
CHECKIN_BUSY = "They're in the middle of a reply."
NO_TABLE_MESSAGE = "No such table"
UNKNOWN_COLUMN_MESSAGE = "Unknown column"
BAD_PAGE_MESSAGE = "Invalid limit, offset or order"
BAD_FORMAT_MESSAGE = "Unsupported format"
def _error(message: str, status: int) -> web.Response:
    return web.json_response({"error": message}, status=status)


# ── middleware ───────────────────────────────────────────────────────


def create_speaker_http_middleware(server: Any):
    """Honour ``X-FD-Speaker`` on ``/api/speaker/*`` only (and pass ``/ws``
    through untouched — its handshake verifies the header itself).

    Appended AFTER the auth / public middleware, so the owner token is still
    required first. It only ever refuses or binds: owner traffic without the
    header reaches its handler unchanged.
    """

    @web.middleware
    async def middleware(request: web.Request, handler) -> web.StreamResponse:
        header = request.headers.get(speaker.SPEAKER_HEADER)
        member_path = request.path.startswith(speaker.SPEAKER_HTTP_PREFIX)
        if not header:
            if member_path:
                return _error(ONLY_MEMBERS_MESSAGE, 403)
            return await handler(request)
        if request.path == "/ws":
            # Verifying here would burn the single-use nonce.
            return await handler(request)
        if not member_path:
            # Never reaches an owner route (/ws/stt included).
            return _error(HEADER_ELSEWHERE_MESSAGE, 403)
        try:
            p = speaker.verify_http_assertion(
                header, str(server.config.web.auth_token or ""), request.method, request.path,
            )
        except speaker.SpeakerAuthError as exc:
            log.info("Speaker HTTP assertion refused", reason=str(exc))
            return _error(ASSERTION_REFUSED_MESSAGE, 401)

        ack = speaker.speaker_ack_for(header)
        resp = await _run_member_handler(server, request, handler, p)
        resp.headers[speaker.SPEAKER_ACK_HEADER] = ack
        return resp

    return middleware


async def _run_member_handler(
    server: Any, request: web.Request, handler, p: speaker.Principal,
) -> web.StreamResponse:
    if server.config.web.public_run:
        return _error(PUBLIC_AGENT_MESSAGE, 403)
    if not p.speaker_id or (speaker.runtime_of(p) != "process"
                            and request.path not in (PURGE_PATH, EXPIRE_PATH, OWNER_MESSAGE_PATH)):
        # (A visitor's conversations are removed or expire, and the owner
        # writes to them, on every runtime.)
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    request["fd_speaker"] = p
    tok = speaker.bind(p)
    try:
        return await handler(request)
    except web.HTTPException as exc:
        # An unknown /api/speaker/ path (404), a wrong method (405), …
        return _error(exc.reason, exc.status)
    except Exception as exc:
        log.error("Speaker HTTP route failed", route=request.path, error=type(exc).__name__)
        return _error(INTERNAL_MESSAGE, 500)
    finally:
        speaker.reset(tok)


def _principal(request: web.Request) -> speaker.Principal | None:
    """The member the middleware verified (defense in depth: None → 403)."""
    p = request.get("fd_speaker")
    return p if isinstance(p, speaker.Principal) else None


# ── files ────────────────────────────────────────────────────────────


def valid_file_id(raw: object) -> bool:
    """A file id (contract part 0b §4): a relative posix path below saved/,
    1..1024 chars, no backslash or control char, no empty / dot / hidden part."""
    if not isinstance(raw, str) or not 1 <= len(raw) <= FILE_ID_MAX:
        return False
    if "\\" in raw or _CONTROL_RE.search(raw) or raw.startswith("/"):
        return False
    for part in raw.split("/"):
        if not part or part in (".", "..") or part.startswith("."):
            return False
    return True


def _resolve_id(raw: str, p: speaker.Principal) -> Path | None:
    """The file an id names, when this member may see it; else None."""
    base = saved_attribution.saved_base()
    real = (base / raw).resolve()
    try:
        real.relative_to(base)
    except ValueError:
        return None
    if not saved_attribution.visible_to_member(real, p.speaker_id):
        return None
    return real if real.is_file() else None


def _agent_file(path: Path, rel: str, st: os.stat_result, creator: dict[str, str]) -> dict:
    from captain_claw.web.rest_files import _is_text_file

    return {
        "id": rel,
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size": st.st_size,
        "modified": st.st_mtime,
        "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        "is_text": _is_text_file(path),
        "created_by": creator,
    }


def _scan_saved(base: Path) -> tuple[list[tuple[str, str, os.stat_result]], bool]:
    """Regular files under *base* as ``(path, rel, stat)``: no hidden entries,
    no skip dirs, no symlinks; at most MEMBER_FILES_SCAN_MAX (→ truncated)."""
    from captain_claw.web.rest_files import _SCAN_SKIP_DIRS

    found: list[tuple[str, str, os.stat_result]] = []
    stack: list[tuple[str, str]] = [(str(base), "")]
    while stack:
        folder, prefix = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in _SCAN_SKIP_DIRS:
                            stack.append((entry.path, prefix + entry.name + "/"))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if len(found) >= MEMBER_FILES_SCAN_MAX:
                        return found, True
                    try:
                        found.append((entry.path, prefix + entry.name,
                                      entry.stat(follow_symlinks=False)))
                    except OSError:
                        continue
        except OSError:
            continue
    return found, False


async def list_files(request: web.Request) -> web.Response:
    """GET /api/speaker/files — the member's own saved files, newest first
    (never the owner's or another member's: ``saved_attribution.member_sees``)."""
    p = _principal(request)
    if p is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    await saved_attribution.ensure_member_sessions()
    base = saved_attribution.saved_base()
    if not base.is_dir():
        return web.json_response({"files": [], "truncated": False})
    found, truncated = await asyncio.to_thread(_scan_saved, base)
    # On the loop, after the scan (the attribution DB is shared with the loop).
    creators = saved_attribution.creators_for([path for path, _rel, _st in found])
    mine = [(path, rel, st, c) for path, rel, st in found
            if (c := creators.get(path)) is not None
            and saved_attribution.member_sees(c, p.speaker_id)]
    mine.sort(key=lambda item: item[2].st_mtime, reverse=True)
    if len(mine) > MEMBER_FILES_LIST_MAX:
        mine = mine[:MEMBER_FILES_LIST_MAX]
        truncated = True
    files = [_agent_file(Path(path), rel, st, c.as_dict()) for path, rel, st, c in mine]
    return web.json_response({"files": files, "truncated": truncated})


async def raw_file(request: web.Request) -> web.Response:
    """GET /api/speaker/files/raw?id= — a file's bytes."""
    p = _principal(request)
    if p is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    raw = request.query.get("id", "")
    if not valid_file_id(raw):
        return _error(BAD_FILE_MESSAGE, 400)
    # Folder attribution needs the member sessions recorded (a raw request can
    # come first after a restart, before any listing or socket).
    await saved_attribution.ensure_member_sessions()
    real = _resolve_id(raw, p)
    if real is None:
        return _error(NO_FILE_MESSAGE, 404)
    try:
        size = real.stat().st_size
    except OSError:
        return _error(NO_FILE_MESSAGE, 404)
    if size > MEMBER_DOWNLOAD_MAX_BYTES:
        return _error(DOWNLOAD_TOO_LARGE_MESSAGE, 413)
    try:
        body = await asyncio.to_thread(real.read_bytes)
    except OSError:
        return _error(NO_FILE_MESSAGE, 404)
    if len(body) > MEMBER_DOWNLOAD_MAX_BYTES:
        return _error(DOWNLOAD_TOO_LARGE_MESSAGE, 413)
    return web.Response(body=body, content_type="application/octet-stream")


def _write_new(dest: Path, data: bytes) -> bool:
    """Create *dest* with O_CREAT|O_EXCL — never through an existing name or
    symlink; False when the name is taken."""
    try:
        with open(dest, "xb") as f:
            f.write(data)
        return True
    except FileExistsError:
        return False


async def _read_upload(request: web.Request) -> tuple[str, bytes] | web.Response:
    """The multipart ``file`` part: ``(name, bytes)`` or an error response."""
    try:
        reader = await request.multipart()
    except Exception:
        return _error(NO_UPLOAD_MESSAGE, 400)
    part = None
    while True:
        try:
            field = await reader.next()
        except Exception:
            return _error(NO_UPLOAD_MESSAGE, 400)
        if field is None:
            break
        if getattr(field, "name", None) == "file":
            part = field
            break
    if part is None:
        return _error(NO_UPLOAD_MESSAGE, 400)
    name = str(part.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if Path(name).suffix.lower() not in MEMBER_UPLOAD_EXTENSIONS:
        return _error(BAD_TYPE_MESSAGE, 400)
    data = bytearray()
    while True:
        chunk = await part.read_chunk(_UPLOAD_CHUNK)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > MEMBER_UPLOAD_MAX_BYTES:
            return _error(UPLOAD_TOO_LARGE_MESSAGE, 413)
    if not data:
        return _error(EMPTY_MESSAGE, 400)
    return name, bytes(data)


def make_upload_handler(server: Any):
    # speaker_id → lock held from the quota check to the stamp, so parallel
    # uploads of one member can't each pass the check and overrun the quota.
    quota_locks: dict[str, asyncio.Lock] = {}

    async def upload_file(request: web.Request) -> web.Response:
        """POST /api/speaker/files/upload — into the member's own lane folder."""
        p = _principal(request)
        if p is None:
            return _error(NOT_AVAILABLE_MESSAGE, 403)
        got = await _read_upload(request)
        if isinstance(got, web.Response):
            return got
        name, data = got
        async with quota_locks.setdefault(p.speaker_id, asyncio.Lock()):
            return await _store_upload(server, p, name, data)

    return upload_file


async def _store_upload(server: Any, p: speaker.Principal, name: str, data: bytes) -> web.Response:
    """Quota check, the member's lane folder, an O_EXCL name, the stamp."""
    if saved_attribution.member_bytes(p.speaker_id) + len(data) > MEMBER_UPLOAD_QUOTA_BYTES:
        return _error(QUOTA_MESSAGE, 413)

    session = await server._speaker_session(p)
    saved_attribution.note_member_session(session.id, p.speaker_id, p.display_name)
    from captain_claw.tools.write import WriteTool

    slug = WriteTool._normalize_session_id(session.id)
    ext = Path(name).suffix.lower()
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(name).stem)[:60]
    stem = stem.lstrip(".") or "upload"
    base = saved_attribution.saved_base()
    folder = base / "downloads" / slug
    if (base / "downloads").is_symlink() or folder.is_symlink():
        return _error(BAD_FOLDER_MESSAGE, 400)       # never mkdir through a link
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != base.resolve() / "downloads" / slug:
        return _error(BAD_FOLDER_MESSAGE, 400)       # a symlinked folder
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    candidates = [f"{stem}-{stamp}{ext}"] + [f"{stem}-{stamp}-{i}{ext}" for i in range(2, 10)]
    dest: Path | None = None
    for candidate in candidates:
        if await asyncio.to_thread(_write_new, folder / candidate, data):
            dest = folder / candidate
            break
    if dest is None:
        return _error(NO_FREE_NAME_MESSAGE, 409)
    saved_attribution.note_write(dest, None)      # the bound member's stamp
    rel = saved_attribution.rel_key(dest) or f"downloads/{slug}/{dest.name}"
    creator = saved_attribution.creator_of(dest).as_dict()
    return web.json_response(_agent_file(dest, rel, dest.stat(), creator))


async def delete_file(request: web.Request) -> web.Response:
    """POST /api/speaker/files/delete {"id"} — only the member's own file."""
    p = _principal(request)
    if p is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    try:
        body = await request.json()
    except Exception:
        return _error(BAD_FILE_MESSAGE, 400)
    raw = body.get("id") if isinstance(body, dict) else None
    if not valid_file_id(raw):
        return _error(BAD_FILE_MESSAGE, 400)
    await saved_attribution.ensure_member_sessions()
    real = _resolve_id(raw, p)
    if real is None:
        return _error(NO_FILE_MESSAGE, 404)
    if not saved_attribution.member_may_change(real, p.speaker_id):
        return _error(speaker.FILE_DELETE_NOT_YOURS, 403)
    rel = saved_attribution.rel_key(real)
    try:
        real.unlink()
    except FileNotFoundError:
        return _error(NO_FILE_MESSAGE, 404)
    saved_attribution.note_delete(real, rel)
    return web.json_response({"ok": True})


# ── datastore (the agent's global store, read-only here) ─────────────
# A member sees only their own tables and the owner's, and in each only their
# own rows and the owner's (``DatastoreManager``'s member view); another
# member's tables and rows read as not found / not there.


def _table_payload(t: Any) -> dict:
    from captain_claw.datastore import creator_dict

    return {
        "name": t.name,
        "columns": [{"name": c.name, "type": c.col_type, "position": c.position}
                    for c in t.columns],
        "row_count": t.row_count,
        "created_at": t.created_at,
        "updated_at": t.updated_at,
        "created_by": creator_dict(t.created_by, t.created_by_name),
    }


async def list_tables(request: web.Request) -> web.Response:
    """GET /api/speaker/datastore/tables — the tables the member sees (their
    own and the owner's, by the names the member knows), with the creator."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    from captain_claw.datastore import get_datastore_manager

    tables = await get_datastore_manager().list_tables()
    return web.json_response({"tables": [_table_payload(t) for t in tables]})


def _int_param(raw: str, default: int) -> int | None:
    if raw in ("", None):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


async def table_rows(request: web.Request) -> web.Response:
    """GET /api/speaker/datastore/tables/{name}/rows — a page of the rows the
    member sees, each with ``_creator`` (the owner or the member). Sorted by
    ``_id`` or a column of the table — never by who added a row."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    from captain_claw.datastore import get_datastore_manager

    name = request.match_info.get("name", "")
    if not _TABLE_RE.fullmatch(name):
        return _error(BAD_TABLE_MESSAGE, 400)
    limit = _int_param(request.query.get("limit", ""), 100)
    offset = _int_param(request.query.get("offset", ""), 0)
    order_by = request.query.get("order_by", "") or "_id"
    order_dir = (request.query.get("order_dir", "") or "asc").lower()
    if limit is None or offset is None or offset < 0 or order_dir not in ("asc", "desc"):
        return _error(BAD_PAGE_MESSAGE, 400)
    limit = max(1, min(limit, _ROWS_LIMIT_MAX))
    dm = get_datastore_manager()
    try:
        info = await dm.describe_table(name)
    except ValueError:
        return _error(NO_TABLE_MESSAGE, 404)
    if order_by != "_id" and order_by not in {c.name for c in info.columns}:
        return _error(UNKNOWN_COLUMN_MESSAGE, 400)
    try:
        result = await dm.query(
            name, None, None, [("-" if order_dir == "desc" else "") + order_by],
            limit, offset, include_creator=True,
        )
    except ValueError as exc:
        if str(exc).startswith("Table not found"):
            return _error(NO_TABLE_MESSAGE, 404)
        return _error(str(exc)[:200], 400)
    cols = result["columns"]
    creators = result.get("creators") or []
    rows = []
    for i, row in enumerate(result["rows"]):
        item = {cols[j]: v for j, v in enumerate(row) if j < len(cols)}
        item["_creator"] = creators[i] if i < len(creators) else {"kind": "owner", "user_id": "",
                                                                  "name": ""}
        rows.append(item)
    return web.json_response({
        "columns": cols, "rows": rows, "total": result["total"],
        "offset": result["offset"], "limit": result["limit"],
    }, dumps=_json_dumps)


async def export_table(request: web.Request) -> web.Response:
    """GET /api/speaker/datastore/tables/{name}/export?format= — the rows the
    member sees; every cell that could run as a spreadsheet formula is
    defused (J13)."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    from captain_claw.datastore import get_datastore_manager

    name = request.match_info.get("name", "")
    fmt = (request.query.get("format", "") or "csv").lower()
    if fmt not in EXPORT_FORMATS:
        return _error(BAD_FORMAT_MESSAGE, 400)
    if not _TABLE_RE.fullmatch(name):
        return _error(BAD_TABLE_MESSAGE, 400)
    dm = get_datastore_manager()
    try:
        await dm.describe_table(name)
    except ValueError:
        return _error(NO_TABLE_MESSAGE, 404)
    exporter = {"csv": dm.export_csv, "json": dm.export_json, "xlsx": dm.export_xlsx}[fmt]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"{name}.{fmt}"
        try:
            await exporter(name, out, neutralize="all")
        except ValueError as exc:
            if str(exc).startswith("Table not found"):
                return _error(NO_TABLE_MESSAGE, 404)
            return _error(str(exc)[:200], 400)
        body = await asyncio.to_thread(out.read_bytes)
    return web.Response(body=body, content_type="application/octet-stream")


# ── an app's records (Flight Deck's agent apps) ──────────────────────
# An app's table is one of the owner's tables, opened for members' rows
# (``DatastoreManager.set_open_rows``). Through these routes the app (Flight
# Deck, as the person: a shared agent's member, a public page's visitor)
# lists, adds, changes and deletes only their OWN rows there. The rules are
# app_records', the same ones the chat's ``apps`` tool keeps.
#
# The owner uses the same apps through ``/api/datastore/app/...`` (owner token,
# no X-FD-Speaker — the middleware refuses that header off /api/speaker/*):
# the same handlers, in the owner's context, so their rows are stamped ''
# and they too reach only their own.


def _app_failed(exc: Exception) -> web.Response:
    return _error(exc.message, exc.status) if isinstance(exc, app_records.RecordError) else \
        _error(str(exc)[:300], 400)


async def _app_body(request: web.Request) -> dict | None:
    try:
        body = await request.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


async def _rows(request: web.Request) -> web.Response:
    limit = _int_param(request.query.get("limit", ""), 100)
    offset = _int_param(request.query.get("offset", ""), 0)
    order_dir = (request.query.get("order_dir", "") or "desc").lower()
    if limit is None or offset is None or offset < 0 or order_dir not in ("asc", "desc"):
        return _error(BAD_PAGE_MESSAGE, 400)
    try:
        out = await app_records.list_records(request.match_info.get("name", ""), limit=limit,
                                             offset=offset, newest=order_dir == "desc")
    except app_records.RecordError as exc:
        return _app_failed(exc)
    return web.json_response(out, dumps=_json_dumps)


async def app_rows(request: web.Request) -> web.Response:
    """GET /api/speaker/datastore/app/{name}/rows — the member's own records
    in an app's table, newest first unless ``order_dir=asc``."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    return await _rows(request)


async def _add_rows(request: web.Request) -> web.Response:
    body = await _app_body(request)
    try:
        rows = await app_records.add_records(request.match_info.get("name", ""),
                                             body.get("rows") if body else None)
    except app_records.RecordError as exc:
        return _app_failed(exc)
    return web.json_response({"rows": rows}, dumps=_json_dumps)


async def app_add_rows(request: web.Request) -> web.Response:
    """POST /api/speaker/datastore/app/{name}/rows — ``{"rows": [{…}]}``: add
    the member's records (at most app_records.ROWS_MAX); answers them as stored."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    return await _add_rows(request)


async def _update_row(request: web.Request) -> web.Response:
    body = await _app_body(request) or {}
    try:
        row = await app_records.update_record(request.match_info.get("name", ""),
                                              body.get("id"), body.get("values"))
    except app_records.RecordError as exc:
        return _app_failed(exc)
    return web.json_response({"row": row}, dumps=_json_dumps)


async def app_update_row(request: web.Request) -> web.Response:
    """POST /api/speaker/datastore/app/{name}/rows/update — ``{"id", "values"}``:
    change one of the member's own records; answers it as stored."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    return await _update_row(request)


async def _delete_row(request: web.Request) -> web.Response:
    body = await _app_body(request) or {}
    try:
        await app_records.delete_record(request.match_info.get("name", ""), body.get("id"))
    except app_records.RecordError as exc:
        return _app_failed(exc)
    return web.json_response({"ok": True})


async def app_delete_row(request: web.Request) -> web.Response:
    """POST /api/speaker/datastore/app/{name}/rows/delete — ``{"id"}``: delete
    one of the member's own records."""
    if _principal(request) is None:
        return _error(NOT_AVAILABLE_MESSAGE, 403)
    return await _delete_row(request)


def _owner_only(request: web.Request) -> web.Response | None:
    return _error(NOT_AVAILABLE_MESSAGE, 403) if _principal(request) is not None else None


async def owner_app_rows(request: web.Request) -> web.Response:
    """GET /api/datastore/app/{name}/rows — the owner's own records in one of
    their apps (Flight Deck, for the owner using the app)."""
    return _owner_only(request) or await _rows(request)


async def owner_app_add_rows(request: web.Request) -> web.Response:
    """POST /api/datastore/app/{name}/rows — ``{"rows": [{…}]}`` as the owner."""
    return _owner_only(request) or await _add_rows(request)


async def owner_app_update_row(request: web.Request) -> web.Response:
    """POST /api/datastore/app/{name}/rows/update — ``{"id", "values"}`` on one
    of the owner's own records."""
    return _owner_only(request) or await _update_row(request)


async def owner_app_delete_row(request: web.Request) -> web.Response:
    """POST /api/datastore/app/{name}/rows/delete — ``{"id"}``: one of the
    owner's own records."""
    return _owner_only(request) or await _delete_row(request)


def _json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, default=str)


# ── a deleted visitor ────────────────────────────────────────────────


async def _forget_learnings(speaker_id: str, session_ids: Any = None) -> int:
    """What the agent learned from a visitor's chats (learning_scope stamps
    each as theirs): their insights, playbooks and topic messages — all of
    them, or only those sessions' topic messages. Best effort; how many went."""
    n = 0
    if session_ids is None:
        try:
            from captain_claw.insights import get_insights_manager

            n += await get_insights_manager().delete_member(speaker_id)
        except Exception as exc:
            log.warning("Couldn't remove a visitor's insights", error=type(exc).__name__)
        try:
            from captain_claw.session import get_session_manager

            n += await get_session_manager().delete_member_playbooks(speaker_id)
        except Exception as exc:
            log.warning("Couldn't remove a visitor's playbooks", error=type(exc).__name__)
    try:
        from captain_claw.conversation_topics import get_topics_manager

        n += await asyncio.to_thread(get_topics_manager().forget_speaker, speaker_id, session_ids)
    except Exception as exc:
        log.warning("Couldn't remove a visitor's topic messages", error=type(exc).__name__)
    return n


async def purge_visitor(server: Any, speaker_id: str) -> dict[str, int]:
    """Remove everything a public page's visitor has on this agent: their
    conversations (and the pointers to them), their saved/ files and their
    tables, what the agent learned from them, and any instance still held for
    them. Runs as the owner (no principal bound). Each part is best effort;
    the counts say what went."""
    from captain_claw.session import get_session_manager

    out = {"sessions": 0, "files": 0, "tables": 0, "rows": 0, "learnings": 0}
    for lane in ("A", "B", "C"):
        try:
            server._drop_speaker_agent((speaker_id, lane))
        except Exception:  # noqa: BLE001
            pass
        getattr(server, "_speaker_lane_locks", {}).pop((speaker_id, lane), None)
    getattr(server, "_speaker_session_locks", {}).pop(speaker_id, None)

    sm = get_session_manager()
    try:
        await sm._ensure_db()
        async with sm._db.execute(
                "SELECT id FROM sessions WHERE (CASE WHEN json_valid(metadata) THEN "
                "json_extract(metadata, '$.speaker_id') END) = ?", (speaker_id,)) as cur:
            ids = {str(r[0]) for r in await cur.fetchall()}
        try:
            listed = json.loads(await sm.get_app_state(f"speaker_sessions:{speaker_id}") or "[]")
        except (TypeError, ValueError):
            listed = []
        if isinstance(listed, list):
            ids.update(i for i in listed if isinstance(i, str) and i)
        for sid in sorted(ids):
            session = await sm.load_session(sid)
            if session is not None and (session.metadata or {}).get("speaker_id") not in (None, speaker_id):
                continue  # never anyone else's
            if await sm.delete_session(sid):
                out["sessions"] += 1
        for lane in ("A", "B", "C"):
            await sm.delete_app_state(f"speaker_session:{speaker_id}|{lane}")
        await sm.delete_app_state(f"speaker_sessions:{speaker_id}")
    except Exception as exc:
        log.warning("Couldn't remove a visitor's conversations", error=type(exc).__name__)

    out["files"] = await asyncio.to_thread(saved_attribution.purge_member, speaker_id)
    try:
        from captain_claw.datastore import get_datastore_manager

        out["tables"] = await get_datastore_manager().purge_member(speaker_id)
    except Exception as exc:
        log.warning("Couldn't remove a visitor's tables", error=type(exc).__name__)
    try:
        from captain_claw.datastore import get_datastore_manager

        # Their records in the owner's tables (apps' tables).
        out["rows"] = await get_datastore_manager().purge_member_rows(speaker_id)
    except Exception as exc:
        log.warning("Couldn't remove a visitor's records", error=type(exc).__name__)
    out["learnings"] = await _forget_learnings(speaker_id)
    return out


def _when(value: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(value or ""))
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


async def expire_visitor(server: Any, speaker_id: str, before: datetime) -> dict[str, int]:
    """Delete a public page's visitor's conversations last written before
    *before* (the owner's retention, or the deck's): each such session, the
    pointers to it, any instance held on it and its topic messages. A lane
    that's mid-reply or open on a page now is left for the next round.
    Their files, tables and memory stay. Runs as the owner."""
    from captain_claw.session import get_session_manager

    out = {"sessions": 0, "topics": 0}
    sm = get_session_manager()
    await sm._ensure_db()
    async with sm._db.execute(
            "SELECT id, updated_at FROM sessions WHERE (CASE WHEN json_valid(metadata) THEN "
            "json_extract(metadata, '$.speaker_id') END) = ?", (speaker_id,)) as cur:
        rows = await cur.fetchall()
    old = {str(r[0]) for r in rows if (at := _when(r[1])) is not None and at < before}
    if not old:
        return out
    lanes: dict[str, str] = {}  # session id -> the lane that rejoins it
    for lane in ("A", "B", "C"):
        sid = await sm.get_app_state(server._speaker_state_key(speaker_id, lane))
        if sid:
            lanes[str(sid)] = lane
    gone: list[str] = []
    for sid in sorted(old):
        lane = lanes.get(sid)
        if lane is None:  # an older session of theirs: nothing rejoins it
            if await sm.delete_session(sid):
                gone.append(sid)
            continue
        key = (speaker_id, lane)
        async with server._speaker_locks.setdefault(key, asyncio.Lock()):
            agent = server._speaker_agents.get(key)
            if (agent is not None and getattr(agent, "_lane_busy", False)) or any(
                    not ws.closed for ws in server._speaker_sockets.get(key, ())):
                continue
            server._drop_speaker_agent(key)
            if await sm.delete_session(sid):
                gone.append(sid)
            await sm.delete_app_state(server._speaker_state_key(speaker_id, lane))
    if not gone:
        return out
    list_key = server._speaker_sessions_key(speaker_id)
    async with server._speaker_session_locks.setdefault(speaker_id, asyncio.Lock()):
        try:
            listed = json.loads(await sm.get_app_state(list_key) or "[]")
        except (TypeError, ValueError):
            listed = []
        if isinstance(listed, list):
            kept = [i for i in listed if i not in gone]
            if kept != listed:
                if kept:
                    await sm.set_app_state(list_key, json.dumps(kept))
                else:
                    await sm.delete_app_state(list_key)
    out["sessions"] = len(gone)
    out["topics"] = await _forget_learnings(speaker_id, gone)
    return out


def make_expire_handler(server: Any):
    async def expire(request: web.Request) -> web.Response:
        """``POST /api/speaker/expire`` ``{"before"}``: Flight Deck's retention
        — this visitor's conversations last written before then go."""
        p = _principal(request)
        if p is None:
            return _error(ONLY_MEMBERS_MESSAGE, 403)
        if not speaker.is_public_principal(p):
            return _error(PURGE_VISITORS_ONLY_MESSAGE, 403)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        before = _when(body.get("before")) if isinstance(body, dict) else None
        if before is None or before > datetime.now(UTC):
            return _error(EXPIRE_BAD_MESSAGE, 400)
        tok = speaker.bind(None)  # the owner's own clean-up, not the visitor's call
        try:
            out = await expire_visitor(server, p.speaker_id, before)
        finally:
            speaker.reset(tok)
        if out["sessions"]:
            log.info("Expired a public page visitor's conversations", **out)
        return web.json_response({"ok": True, **out})

    return expire


def make_purge_handler(server: Any):
    async def purge(request: web.Request) -> web.Response:
        """``POST /api/speaker/purge``: Flight Deck deleted this visitor's code."""
        p = _principal(request)
        if p is None:
            return _error(ONLY_MEMBERS_MESSAGE, 403)
        if not speaker.is_public_principal(p):
            return _error(PURGE_VISITORS_ONLY_MESSAGE, 403)
        tok = speaker.bind(None)  # the owner's own clean-up, not the visitor's call
        try:
            out = await purge_visitor(server, p.speaker_id)
        finally:
            speaker.reset(tok)
        log.info("Removed a public page visitor's data", **out)
        return web.json_response({"ok": True, **out})

    return purge


# ── the owner's message to a visitor ─────────────────────────────────


async def add_owner_message(server: Any, p: speaker.Principal, text: str, *,
                            wait_s: float = OWNER_MESSAGE_WAIT_S) -> dict | None:
    """Put the owner's message in visitor *p*'s conversation on *p*'s lane:
    kept as a note the model reads in front of their next message
    (``msg_origin.owner_note_content``), and shown at once on any page of
    theirs that is open. Never while their instance is mid-turn — a note
    between a tool call and its result breaks the turn — so it waits up to
    *wait_s* for the reply to end; None when it didn't."""
    from captain_claw import msg_origin
    from captain_claw.session import get_session_manager

    key = (p.speaker_id, p.lane)
    name = " ".join(str(p.owner_name or "").split())[:80]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, wait_s)
    while True:
        agent = server._speaker_agents.get(key)
        if agent is None or not getattr(agent, "_lane_busy", False):
            # The instance lock: an instance built meanwhile would load the
            # session from before this message and save over it.
            async with server._speaker_locks.setdefault(key, asyncio.Lock()):
                agent = server._speaker_agents.get(key)
                if agent is None or not getattr(agent, "_lane_busy", False):
                    session = agent.session if agent is not None else await server._speaker_session(p)
                    mid = session.add_message(
                        "assistant", msg_origin.owner_note_content(name, text),
                        origin="system_note", origin_detail=msg_origin.OWNER_NOTE_DETAIL)
                    stored = session.messages[-1]
                    stored["owner_note"] = {"name": name, "text": text}
                    await get_session_manager().save_session(session)
                    break
        if loop.time() >= deadline:
            return None
        await asyncio.sleep(0.5)
    live = any(not ws.closed for ws in server._speaker_sockets.get(key, ()))
    server._speaker_send(key)({
        "type": "owner_message", "id": mid, "name": name, "content": text,
        "timestamp": stored.get("timestamp") or datetime.now(UTC).isoformat(),
        "session_id": session.id,
    })
    return {"id": mid, "session_id": session.id, "live": live,
            "timestamp": stored.get("timestamp") or ""}


def make_owner_message_handler(server: Any):
    async def owner_message(request: web.Request) -> web.Response:
        """``POST /api/speaker/owner_message`` ``{"text"}``: Flight Deck relays
        what the owner wrote to this visitor (signed for the visitor, with
        the owner's name)."""
        from captain_claw import msg_origin

        p = _principal(request)
        if p is None:
            return _error(ONLY_MEMBERS_MESSAGE, 403)
        if not speaker.is_public_principal(p):
            return _error(OWNER_MESSAGE_VISITORS_ONLY, 403)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        text = str((body or {}).get("text") or "").strip() if isinstance(body, dict) else ""
        if not text or len(text) > msg_origin.OWNER_NOTE_MAX:
            return _error(OWNER_MESSAGE_EMPTY, 400)
        tok = speaker.bind(None)  # the owner's own action, not the visitor's
        try:
            out = await add_owner_message(server, p, text)
        finally:
            speaker.reset(tok)
        if out is None:
            return _error(OWNER_MESSAGE_BUSY, 409)
        log.info("The owner wrote to a public page's visitor", lane=p.lane, live=out["live"])
        return web.json_response({"ok": True, **out})

    return owner_message


# ── a check-in, into the visitor's chat ──────────────────────────────


async def add_checkin_message(server: Any, p: speaker.Principal, text: str, kind: str, *,
                              wait_s: float = OWNER_MESSAGE_WAIT_S) -> dict | None:
    """Put the agent's check-in (Flight Deck kept it: checkin_turn) in visitor
    *p*'s conversation on *p*'s lane, as the agent's own message — they reply
    to it as to any — and show it at once on any page of theirs that is open.
    Never mid-turn (as :func:`add_owner_message`); None when their reply
    didn't end within *wait_s*."""
    from captain_claw.session import get_session_manager

    key = (p.speaker_id, p.lane)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, wait_s)
    while True:
        agent = server._speaker_agents.get(key)
        if agent is None or not getattr(agent, "_lane_busy", False):
            async with server._speaker_locks.setdefault(key, asyncio.Lock()):
                agent = server._speaker_agents.get(key)
                if agent is None or not getattr(agent, "_lane_busy", False):
                    session = agent.session if agent is not None else await server._speaker_session(p)
                    mid = session.add_message("assistant", text, origin="model", origin_detail="checkin")
                    stored = session.messages[-1]
                    stored["checkin"] = {"kind": kind}
                    await get_session_manager().save_session(session)
                    break
        if loop.time() >= deadline:
            return None
        await asyncio.sleep(0.5)
    live = any(not ws.closed for ws in server._speaker_sockets.get(key, ()))
    server._speaker_send(key)({
        "type": "chat_message", "role": "assistant", "content": text,
        "timestamp": stored.get("timestamp") or datetime.now(UTC).isoformat(),
        "checkin": {"kind": kind}, "id": mid,
    })
    return {"id": mid, "session_id": session.id, "live": live,
            "timestamp": stored.get("timestamp") or ""}


def make_checkin_message_handler(server: Any):
    async def checkin_message(request: web.Request) -> web.Response:
        """``POST /api/speaker/checkin_message`` ``{"text", "kind"}``: Flight
        Deck keeps a check-in the agent wrote for this visitor."""
        p = _principal(request)
        if p is None:
            return _error(ONLY_MEMBERS_MESSAGE, 403)
        if not speaker.is_public_principal(p):
            return _error(CHECKIN_VISITORS_ONLY, 403)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        body = body if isinstance(body, dict) else {}
        text = str(body.get("text") or "").strip()
        kind = str(body.get("kind") or "")
        if not text or len(text) > CHECKIN_MESSAGE_MAX or kind not in CHECKIN_KINDS:
            return _error(CHECKIN_BAD, 400)
        tok = speaker.bind(None)  # Flight Deck's own delivery, not a turn of the visitor's
        try:
            out = await add_checkin_message(server, p, text, kind)
        finally:
            speaker.reset(tok)
        if out is None:
            return _error(CHECKIN_BUSY, 409)
        log.info("A check-in went to a public page's visitor", lane=p.lane, live=out["live"], kind=kind)
        return web.json_response({"ok": True, **out})

    return checkin_message


# ── wiring ───────────────────────────────────────────────────────────


def register_speaker_routes(app: web.Application, server: Any) -> None:
    """The member routes (contract part 0b §2.2) — reachable only through
    :func:`create_speaker_http_middleware`."""
    app.router.add_get("/api/speaker/files", list_files)
    app.router.add_get("/api/speaker/files/raw", raw_file)
    app.router.add_post("/api/speaker/files/upload", make_upload_handler(server))
    app.router.add_post("/api/speaker/files/delete", delete_file)
    app.router.add_get("/api/speaker/datastore/tables", list_tables)
    app.router.add_get("/api/speaker/datastore/tables/{name}/rows", table_rows)
    app.router.add_get("/api/speaker/datastore/tables/{name}/export", export_table)
    app.router.add_get("/api/speaker/datastore/app/{name}/rows", app_rows)
    app.router.add_post("/api/speaker/datastore/app/{name}/rows", app_add_rows)
    app.router.add_post("/api/speaker/datastore/app/{name}/rows/update", app_update_row)
    app.router.add_post("/api/speaker/datastore/app/{name}/rows/delete", app_delete_row)
    # The owner's own use of the same apps (owner token; not a member route).
    app.router.add_get(OWNER_APP_ROWS, owner_app_rows)
    app.router.add_post(OWNER_APP_ROWS, owner_app_add_rows)
    app.router.add_post(OWNER_APP_ROWS + "/update", owner_app_update_row)
    app.router.add_post(OWNER_APP_ROWS + "/delete", owner_app_delete_row)
    app.router.add_post(PURGE_PATH, make_purge_handler(server))
    app.router.add_post(EXPIRE_PATH, make_expire_handler(server))
    app.router.add_post(OWNER_MESSAGE_PATH, make_owner_message_handler(server))
    app.router.add_post(CHECKIN_MESSAGE_PATH, make_checkin_message_handler(server))
