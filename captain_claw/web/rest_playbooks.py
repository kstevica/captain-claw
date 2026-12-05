"""REST handlers for Playbook CRUD."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from aiohttp import web

from captain_claw.session import get_session_manager

if TYPE_CHECKING:
    from captain_claw.web_server import WebServer

_JSON_DUMPS = lambda obj: json.dumps(obj, default=str)


async def list_playbooks(server: WebServer, request: web.Request) -> web.Response:
    """GET /api/playbooks — list all playbooks, optionally filtered by task_type."""
    sm = get_session_manager()
    task_type = request.query.get("task_type") or None
    items = await sm.list_playbooks(limit=200, task_type=task_type, scope=None)
    return web.json_response(
        [_playbook_dict(p) for p in items],
        dumps=_JSON_DUMPS,
    )


async def search_playbooks(server: WebServer, request: web.Request) -> web.Response:
    """GET /api/playbooks/search?q=... — keyword search."""
    sm = get_session_manager()
    query = request.query.get("q", "").strip()
    task_type = request.query.get("task_type") or None
    if not query:
        return web.json_response({"error": "q parameter is required"}, status=400)
    items = await sm.search_playbooks(query, limit=50, task_type=task_type, scope=None)
    return web.json_response(
        [_playbook_dict(p) for p in items],
        dumps=_JSON_DUMPS,
    )


async def get_playbook(server: WebServer, request: web.Request) -> web.Response:
    """GET /api/playbooks/{id} — get one playbook by ID."""
    sm = get_session_manager()
    pid = request.match_info.get("id", "")
    item = await sm.load_playbook(pid, scope=None)
    if not item:
        return web.json_response({"error": "Playbook not found"}, status=404)
    return web.json_response(_playbook_dict(item), dumps=_JSON_DUMPS)


async def create_playbook(server: WebServer, request: web.Request) -> web.Response:
    """POST /api/playbooks — create a new playbook."""
    sm = get_session_manager()
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    name = str(body.get("name", "")).strip()
    task_type = str(body.get("task_type", "")).strip()
    if not name:
        return web.json_response({"error": "name is required"}, status=400)
    if not task_type:
        return web.json_response({"error": "task_type is required"}, status=400)

    do_pattern = str(body.get("do_pattern", "")).strip()
    dont_pattern = str(body.get("dont_pattern", "")).strip()
    if not do_pattern and not dont_pattern:
        return web.json_response(
            {"error": "At least one of do_pattern or dont_pattern is required"},
            status=400,
        )

    item = await sm.create_playbook(
        name=name,
        task_type=task_type,
        rating=str(body.get("rating", "good")).strip() or "good",
        do_pattern=do_pattern,
        dont_pattern=dont_pattern,
        trigger_description=str(body.get("trigger_description", "")).strip(),
        reasoning=str(body.get("reasoning", "")).strip() or None,
        tags=str(body.get("tags", "")).strip() or None,
        examples=str(body.get("examples", "")).strip() or None,
        script_ids=str(body.get("script_ids", "")).strip() or None,
        source_session=str(body.get("source_session", "")).strip() or None,
    )
    return web.json_response(_playbook_dict(item), status=201, dumps=_JSON_DUMPS)


async def update_playbook(server: WebServer, request: web.Request) -> web.Response:
    """PATCH /api/playbooks/{id} — update a playbook."""
    sm = get_session_manager()
    pid = request.match_info.get("id", "")
    item = await sm.load_playbook(pid, scope=None)
    if not item:
        return web.json_response({"error": "Playbook not found"}, status=404)

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    fields: dict[str, Any] = {}
    for key in (
        "name", "task_type", "rating", "do_pattern", "dont_pattern",
        "trigger_description", "reasoning", "tags", "examples", "script_ids",
    ):
        if key in body:
            val = body[key]
            fields[key] = str(val).strip() if val is not None else None

    if not fields:
        return web.json_response({"error": "No fields to update"}, status=400)

    ok = await sm.update_playbook(item.id, **fields)
    if not ok:
        return web.json_response({"error": "Update failed"}, status=500)

    updated = await sm.load_playbook(item.id, scope=None)
    return web.json_response(
        _playbook_dict(updated) if updated else {"ok": True},
        dumps=_JSON_DUMPS,
    )


async def delete_playbook(server: WebServer, request: web.Request) -> web.Response:
    """DELETE /api/playbooks/{id} — delete a playbook."""
    sm = get_session_manager()
    pid = request.match_info.get("id", "")
    item = await sm.load_playbook(pid, scope=None)
    if not item:
        return web.json_response({"error": "Playbook not found"}, status=404)
    ok = await sm.delete_playbook(item.id)
    if not ok:
        return web.json_response({"error": "Delete failed"}, status=500)
    return web.Response(status=204)


# ── Export / Import ──────────────────────────────────────────────────

_EXPORT_FIELDS = (
    "name", "task_type", "rating", "do_pattern", "dont_pattern",
    "trigger_description", "reasoning", "tags", "examples", "script_ids",
)


def _export_dict(p: Any) -> dict[str, Any]:
    """Portable playbook representation (no internal IDs or timestamps)."""
    return {k: getattr(p, k) for k in _EXPORT_FIELDS}


async def export_playbook(server: WebServer, request: web.Request) -> web.Response:
    """GET /api/playbooks/{id}/export — export a single playbook as JSON."""
    sm = get_session_manager()
    pid = request.match_info.get("id", "")
    item = await sm.load_playbook(pid, scope=None)
    if not item:
        return web.json_response({"error": "Playbook not found"}, status=404)
    payload = _export_dict(item)
    return web.Response(
        body=json.dumps(payload, indent=2, default=str),
        content_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="playbook-{item.name.replace(" ", "-").lower()}.json"',
        },
    )


async def export_all_playbooks(server: WebServer, request: web.Request) -> web.Response:
    """GET /api/playbooks-export — export all playbooks as a JSON array."""
    sm = get_session_manager()
    task_type = request.query.get("task_type") or None
    items = await sm.list_playbooks(limit=1000, task_type=task_type, scope=None)
    payload = [_export_dict(p) for p in items]
    return web.Response(
        body=json.dumps(payload, indent=2, default=str),
        content_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="playbooks-export.json"',
        },
    )


async def import_playbooks(server: WebServer, request: web.Request) -> web.Response:
    """POST /api/playbooks-import — import playbooks from JSON (single object or array)."""
    sm = get_session_manager()
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    # Accept single object or array.
    items = body if isinstance(body, list) else [body]
    created = []
    errors = []

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            errors.append({"index": idx, "error": "Expected a JSON object"})
            continue

        name = str(entry.get("name", "")).strip()
        task_type = str(entry.get("task_type", "")).strip()
        do_pattern = str(entry.get("do_pattern", "")).strip()
        dont_pattern = str(entry.get("dont_pattern", "")).strip()

        if not name:
            errors.append({"index": idx, "error": "name is required"})
            continue
        if not task_type:
            errors.append({"index": idx, "error": "task_type is required"})
            continue
        if not do_pattern and not dont_pattern:
            errors.append({"index": idx, "error": "At least one of do_pattern or dont_pattern is required"})
            continue

        try:
            item = await sm.create_playbook(
                name=name,
                task_type=task_type,
                rating=str(entry.get("rating", "good")).strip() or "good",
                do_pattern=do_pattern,
                dont_pattern=dont_pattern,
                trigger_description=str(entry.get("trigger_description", "")).strip(),
                reasoning=str(entry.get("reasoning", "")).strip() or None,
                tags=str(entry.get("tags", "")).strip() or None,
                examples=str(entry.get("examples", "")).strip() or None,
                script_ids=str(entry.get("script_ids", "")).strip() or None,
            )
            created.append(_playbook_dict(item))
        except Exception as exc:
            errors.append({"index": idx, "error": str(exc)})

    return web.json_response(
        {"imported": len(created), "errors": errors, "playbooks": created},
        status=201 if created else 400,
        dumps=_JSON_DUMPS,
    )


# ── Helpers ──────────────────────────────────────────────────────────


def _playbook_dict(p: Any) -> dict[str, Any]:
    """Convert a PlaybookEntry to a JSON-friendly dict."""
    return {
        "id": p.id,
        "name": p.name,
        "task_type": p.task_type,
        "rating": p.rating,
        "do_pattern": p.do_pattern,
        "dont_pattern": p.dont_pattern,
        "trigger_description": p.trigger_description,
        "reasoning": p.reasoning,
        "tags": p.tags,
        "examples": p.examples,
        "script_ids": p.script_ids,
        "use_count": p.use_count,
        "last_used_at": p.last_used_at,
        "source_session": p.source_session,
        "created_at": p.created_at,
        "updated_at": p.updated_at,
        "creator": getattr(p, "creator", ""),
    }
