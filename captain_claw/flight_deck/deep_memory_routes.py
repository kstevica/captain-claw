"""Flight Deck REST surface for deep memory.

Two families of caller, one tenancy chokepoint:

* **Dashboard** — ``Depends(get_current_user)`` + ``_eff_owner()``, mirroring
  ``vfs_routes``, so a share row is what grants cross-user access.
* **Agents** — the ``/agent/*`` routes. An agent never holds a Typesense key;
  it proves it is an FD-spawned process with ``X-Agent-Secret`` and identifies
  *which* agent with its unique ``web_auth`` token, from which FD looks the
  owner up in the process registry. The owner is therefore never something the
  agent asserts. During a shared-agent member's turn (``X-FD-Speaker-Grant``,
  see ``speaker_grants``) the pool is the MEMBER's instead — no grid tags or
  narrowing, and deletes only by reference.

Every caller-supplied ``filter_by`` goes through ``deep_memory_filter`` first,
so it can't regroup the expression around the tenant scope.
"""

from __future__ import annotations

import hmac
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from captain_claw.flight_deck import context_packs, serving_deck, speaker_grants
from captain_claw.flight_deck import deep_memory_service as svc
from captain_claw.flight_deck.auth import get_current_user, get_db
from captain_claw.flight_deck.deep_memory_filter import FilterByError, validate_filter_by
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/deep-memory", tags=["deep-memory"])


# ---------------------------------------------------------------------------
# Tenancy
# ---------------------------------------------------------------------------


async def _eff_owner(caller_id: str, project: str, owner: str, *, write: bool) -> str:
    """Resolve whose archive this request acts on. The only place an owner id
    is chosen — mirrors ``vfs_routes._eff_owner``."""
    owner = (owner or "").strip()
    if not owner or owner == caller_id:
        return caller_id
    share = await get_db().get_share_for_grantee("vfs", project, caller_id, owner)
    if not share:
        raise HTTPException(404, "not found")
    if write and str(share.get("permission")) != "edit":
        raise HTTPException(403, "read-only share")
    return owner


def _agent_owner(request: Request) -> str:
    """Resolve the owner behind an agent-tool request, or 403.

    Identity comes from FD's own records, never from the agent's claim: the
    per-agent ``web_auth`` token (unique, stored in the registry and Docker
    label at spawn) first, then the source port. The shared ``X-Agent-Secret``
    only proves the caller is *an* FD-spawned agent — it cannot distinguish
    one agent from another, so it is a gate, not an identity.
    """
    from captain_claw.flight_deck.agent_secret import get_or_create_agent_secret
    from captain_claw.flight_deck.server import (
        _resolve_agent_owner,
        _resolve_agent_owner_by_auth,
    )

    expected = get_or_create_agent_secret()
    provided = request.headers.get("X-Agent-Secret", "")
    client_host = getattr(getattr(request, "client", None), "host", "") or ""
    loopback = client_host in ("127.0.0.1", "::1", "localhost")
    if expected and provided:
        if not hmac.compare_digest(expected, provided):
            raise HTTPException(403, "bad agent secret")
    elif not loopback:
        raise HTTPException(403, "agent secret required")

    owner = ""
    token = request.headers.get("X-Agent-Auth", "")
    if token:
        owner = _resolve_agent_owner_by_auth(token) or ""
    # An older agent that sends no token: its source port. Never on a serving
    # deck, where each user's process names itself with its own token.
    if not owner and not serving_deck.active():
        port = getattr(getattr(request, "client", None), "port", 0) or 0
        try:
            owner = _resolve_agent_owner(int(port)) or ""
        except Exception:
            owner = ""
    if not owner:
        raise HTTPException(403, "could not resolve calling agent's owner")
    return owner


def _checked_filter(raw: str) -> str:
    """A caller's ``filter_by``, stripped, or 400 when it is outside the grammar
    ``deep_memory_filter`` accepts (it would be ANDed with the tenant scope)."""
    try:
        return validate_filter_by(raw)
    except FilterByError as exc:
        raise HTTPException(400, f"Invalid filter_by: {exc}") from None


def _agent_grid(request: Request) -> tuple[list[str], str]:
    """The calling agent's deep-memory grid config — (memory_tags, recall_mode) —
    resolved from FD's own records the same way :func:`_agent_owner` resolves the
    owner (web_auth token first, then source port). Returns ``([], "")`` for a
    non-grid agent, so the proxy writes untagged and reads the whole owner pool
    exactly as before. Purely a within-tenant refinement: tags never widen access
    past the server-resolved owner, so this never needs the identity gate.
    """
    from captain_claw.flight_deck.server import (
        _resolve_agent_grid,
        _resolve_agent_grid_by_auth,
    )

    token = request.headers.get("X-Agent-Auth", "")
    if token:
        return _resolve_agent_grid_by_auth(token)
    port = getattr(getattr(request, "client", None), "port", 0) or 0
    try:
        return _resolve_agent_grid(int(port))
    except Exception:
        return [], ""


# ---------------------------------------------------------------------------
# Bodies
# ---------------------------------------------------------------------------


class IndexFileBody(BaseModel):
    project: str
    path: str
    owner: str = ""
    summarize: bool = False
    force: bool = False


class IndexProjectBody(BaseModel):
    project: str
    owner: str = ""
    summarize: bool = False
    force: bool = False


class IndexingToggleBody(BaseModel):
    project: str
    enabled: bool
    owner: str = ""


class DropBody(BaseModel):
    project: str
    path: str = ""
    owner: str = ""
    recursive: bool = False


class ConnectionBody(BaseModel):
    enabled: bool = True
    host: str = "localhost"
    port: int = 8108
    protocol: str = "http"
    api_key: str = ""
    collection_name: str = "captain_claw_deep_memory"


class AgentSearchBody(BaseModel):
    query: str
    max_results: int = 10
    filter_by: str = ""
    # Context packs: also search the deep memory others shared on this agent
    # (new agents only; default False keeps old agents on the A2 response).
    packs: bool = False


class AgentIndexBody(BaseModel):
    text: str = ""
    reference: str = ""
    source: str = "agent"
    summarize: bool = False


class AgentDeleteBody(BaseModel):
    reference: str = ""
    filter_by: str = ""


# ---------------------------------------------------------------------------
# Connection (Connections → Typesense)
# ---------------------------------------------------------------------------

_MASK = "••••••••"


async def load_connection() -> None:
    """Prime the service's settings cache from the FD database.

    Called at server startup so the first request — which may well be an agent's
    — sees the configured connection rather than the config.yaml fallback.
    """
    try:
        raw = await get_db().get_system_setting(svc.SETTINGS_KEY)
    except Exception as exc:
        log.debug("Deep memory connection not loaded", error=str(exc))
        return
    if raw:
        try:
            svc.apply_settings(json.loads(raw))
        except ValueError:
            log.warning("Stored deep memory connection is not valid JSON")


@router.get("/connection")
async def get_connection(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Current connection, with the key masked — never echo a secret back."""
    s = svc.current_settings()
    return {
        "enabled": bool(s.get("enabled")),
        "host": s.get("host", ""),
        "port": s.get("port", 8108),
        "protocol": s.get("protocol", "http"),
        "collection_name": s.get("collection_name", ""),
        "api_key": _MASK if str(s.get("api_key") or "") else "",
        "has_api_key": bool(str(s.get("api_key") or "")),
        "configured": svc.configured(),
    }


async def _deck_admin(user: dict = Depends(get_current_user)) -> dict:
    """The connection is the whole deck's: every user's deep memory lives
    there. Only an admin sets it (with auth off, the local user is one)."""
    if user.get("role") != "admin":
        raise HTTPException(403, "Only an admin sets up deep memory for the deck.")
    return user


@router.put("/connection")
async def put_connection(
    body: ConnectionBody, user: dict = Depends(_deck_admin)
) -> dict[str, Any]:
    """Save the connection. Flight Deck owns it; agents never see these values."""
    current = svc.current_settings()
    values = body.model_dump()
    # The GET masks the key, so an unchanged form posts the mask back. Treat
    # that as "leave it alone" rather than overwriting the real key with dots.
    if values.get("api_key") in (_MASK, ""):
        values["api_key"] = current.get("api_key", "")
    await get_db().set_system_setting(svc.SETTINGS_KEY, json.dumps(values))
    svc.apply_settings(values)
    return {"ok": True, "configured": svc.configured(), **(svc.probe() if svc.configured() else {})}


@router.post("/connection/test")
async def test_connection(user: dict = Depends(_deck_admin)) -> dict[str, Any]:
    """Reach the configured Typesense and report what came back."""
    return svc.probe()


# ---------------------------------------------------------------------------
# Dashboard routes
# ---------------------------------------------------------------------------


@router.get("/status")
async def status(user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Enabled state plus the vector health that hid the original bug."""
    index = svc.get_index()
    if index is None:
        return {"enabled": False}
    out: dict[str, Any] = {
        "enabled": True,
        "collection": index.collection_name,
        "vectors_disabled": index._vectors_disabled,  # noqa: SLF001
    }
    try:
        index.ensure_collection()
        out["embedding_dims"] = index._embedding_dims  # noqa: SLF001
        out["provider_dims"] = index._probe_chain_dims()  # noqa: SLF001
        # Pre-tenancy documents: present but invisible to owner-scoped search.
        out["unowned"] = index.unowned_count()
    except Exception as exc:
        out["error"] = str(exc)
    return out


@router.post("/claim-unowned")
async def claim_unowned(user: dict = Depends(_deck_admin)) -> dict[str, Any]:
    """Take ownership of documents indexed before tenancy existed."""
    index = svc.get_index()
    if index is None:
        raise HTTPException(503, "deep memory is not configured")
    return {"ok": True, "claimed": index.claim_unowned(user["id"])}


@router.get("/projects")
async def list_projects(
    owner: str = "", user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    oid = await _eff_owner(user["id"], "", owner, write=False)
    return {"projects": svc.read_registry(oid)}


@router.post("/indexing")
async def toggle_indexing(
    body: IndexingToggleBody, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    """Turn automatic indexing on/off for a project.

    Switching it off leaves already-indexed content in place — use the drop
    endpoint to remove it, so a toggle is never silently destructive.
    """
    oid = await _eff_owner(user["id"], body.project, body.owner, write=True)
    entry = svc.set_indexing(oid, body.project, body.enabled)
    return {"ok": True, "project": body.project, **entry}


@router.post("/index-file")
async def index_file(
    body: IndexFileBody, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    oid = await _eff_owner(user["id"], body.project, body.owner, write=True)
    return svc.index_file(
        oid, body.project, body.path, summarize=body.summarize, force=body.force
    )


@router.post("/index-project")
async def index_project(
    body: IndexProjectBody, user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    oid = await _eff_owner(user["id"], body.project, body.owner, write=True)
    return svc.index_project(
        oid, body.project, summarize=body.summarize, force=body.force
    )


@router.post("/drop")
async def drop(body: DropBody, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    oid = await _eff_owner(user["id"], body.project, body.owner, write=True)
    if body.recursive or not body.path:
        return svc.drop_prefix(oid, body.project, body.path)
    return svc.drop_file(oid, body.project, body.path)


@router.get("/search")
async def search(
    q: str,
    max_results: int = 10,
    filter_by: str = "",
    owner: str = "",
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    oid = await _eff_owner(user["id"], "", owner, write=False)
    filter_by = _checked_filter(filter_by)
    return {"results": svc.search(oid, q, max_results=max_results, filter_by=filter_by)}


# ---------------------------------------------------------------------------
# Agent routes — no Typesense key ever leaves Flight Deck
# ---------------------------------------------------------------------------


def _require_connection() -> None:
    """Agents are told Typesense is always available, so a missing connection is
    Flight Deck's problem to explain — not something the agent should have to
    diagnose or configure on its side."""
    if not svc.configured():
        raise HTTPException(
            503,
            "Deep memory is not configured in Flight Deck. "
            "Open Flight Deck → Connections → Typesense and set the connection.",
        )
    if svc.get_index() is None:
        probe = svc.probe()
        raise HTTPException(503, f"Deep memory is unavailable: {probe.get('error', 'unknown error')}")


@router.post("/agent/search")
async def agent_search(body: AgentSearchBody, request: Request) -> dict[str, Any]:
    acting = await speaker_grants.acting_member(request)
    owner = acting.user_id if acting else _agent_owner(request)
    _require_connection()
    combined = _checked_filter(body.filter_by)
    own_extra = ""
    if acting is None:
        # Narrow recall by the agent's grid recall_mode (pool → no narrowing).
        # ANDed onto any caller-supplied filter; the owner scope is ANDed again
        # inside the index, so this can only narrow within the tenant, never
        # widen past it. A member's own pool is never narrowed by the owner's grid.
        from captain_claw.flight_deck.archetype_compose import recall_filter

        tags, recall = _agent_grid(request)
        own_extra = recall_filter(recall, tags)
    packs, vfs_packs = [], []
    if body.packs:
        # Context packs: the deep memory others shared on this agent, computed
        # live (never raises — no packs on any error).
        packs, vfs_packs = await context_packs.deep_memory_packs(get_db(), request, acting, owner)
    if not packs:  # the A2 path: byte-identical query and response
        if own_extra:
            combined = f"({combined}) && {own_extra}" if combined else own_extra
        return {
            "results": svc.search(
                owner, body.query, max_results=body.max_results, filter_by=combined
            )
        }
    # The grid narrowing applies to the caller's own pool only; each shared
    # pool is narrowed to its slice; the caller's filter is ANDed onto all.
    scopes = [(owner, own_extra)] + [
        (p.pack_owner, context_packs.slice_filter(p.tags)) for p in packs]
    hits = svc.search_scoped(scopes, body.query, max_results=body.max_results,
                             filter_by=combined)
    log.info("Deep-memory search with shared packs", owner=owner, packs=len(packs))
    return {"results": context_packs.decorate_hits(hits, owner, packs, vfs_packs)}


@router.post("/agent/index")
async def agent_index(body: AgentIndexBody, request: Request) -> dict[str, Any]:
    """Index free text an agent produced (not a VFS file — that path is
    automatic). Stamped with the resolved owner, never a claimed one."""
    acting = await speaker_grants.acting_member(request)
    owner = acting.user_id if acting else _agent_owner(request)
    _require_connection()
    index = svc.get_index()
    if not body.text.strip():
        raise HTTPException(400, "text is required")
    import hashlib

    # Grid agents stamp their axis tags (agent:<fn>, domain:<dm>) so a user's pool
    # is sliceable by agent/domain on read. When the grid is on, an agent with no
    # domain of its own (a non-grid / cross-cutting agent) is marked domain:general
    # so its output stays visible to every domain specialist's narrowed recall.
    from captain_claw.flight_deck.archetype_compose import (
        GENERAL_DOMAIN_TAG,
        grid_enabled,
    )

    tags: list[str] = []
    if acting is None:  # a member's own pool carries no owner-grid tags
        tags, _recall = _agent_grid(request)
        if grid_enabled() and not any(str(t).startswith("domain:") for t in tags):
            tags = [*tags, GENERAL_DOMAIN_TAG]
    digest = hashlib.sha256(body.text.encode()).hexdigest()
    reference = body.reference or f"agent:{digest[:16]}"
    index.delete_by_reference(reference, owner_id=owner)
    chunks = index.index_document(
        doc_id=hashlib.sha1(f"{owner}:{reference}".encode()).hexdigest()[:16],
        text=body.text.strip(),
        source=body.source or "agent",
        reference=reference,
        path=reference,
        owner_id=owner,
        content_hash=digest,
        tags=tags or None,
        summarize=body.summarize,
    )
    return {"ok": True, "reference": reference, "chunks": chunks}


@router.post("/agent/delete")
async def agent_delete(body: AgentDeleteBody, request: Request) -> dict[str, Any]:
    """Delete from the caller's own archive.

    The owner filter is applied inside ``DeepMemoryIndex``, so a caller-supplied
    ``filter_by`` can narrow the deletion but never widen it past its own tenant.
    During a member's turn only a delete by reference is allowed (their pool
    can't be wiped by a filter).
    """
    acting = await speaker_grants.acting_member(request)
    owner = acting.user_id if acting else _agent_owner(request)
    if acting is not None and not body.reference.strip():
        raise HTTPException(400, speaker_grants.MEMBER_DELETE_DETAIL)
    _require_connection()
    index = svc.get_index()
    if body.reference.strip():
        deleted = index.delete_by_reference(body.reference.strip(), owner_id=owner)
    elif body.filter_by.strip():
        filter_by = _checked_filter(body.filter_by)
        scope = f"owner_id:={index.escape_filter_value(owner)}"
        deleted = index.delete_by_filter(f"({filter_by}) && {scope}")
    else:
        raise HTTPException(400, "reference or filter_by is required")
    return {"ok": True, "deleted": deleted}
