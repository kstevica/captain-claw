"""First Mate routes: the caller's factories, their versions and their runs.

See docs/first-mate-plan.md §11 and §14.

* ``GET  /fd/first-mate``                          may the caller use it (and why not), their
                                                   preferences, the deck's settings, counts
* ``PUT  /fd/first-mate/prefs``                    the caller's preferences
* ``GET  /fd/first-mate/templates``                the starter factories
* ``GET  /fd/first-mate/factories``                the caller's factories, each with its live
                                                   version, its draft and its latest run
* ``POST /fd/first-mate/factories``                a new factory, as a draft (from a template,
                                                   fields, or both)
* ``GET  /fd/first-mate/factories/{id}``           one factory: versions, recent runs, history
* ``PATCH /fd/first-mate/factories/{id}``          name, budget share, priority, Course goal
* ``DELETE /fd/first-mate/factories/{id}``         a draft or a retired factory, for good
* ``POST /fd/first-mate/factories/{id}/draft``     a new draft from the live version
* ``PATCH /fd/first-mate/factories/{id}/draft``    change the open draft
* ``POST /fd/first-mate/factories/{id}/submit``    send the draft for approval
* ``POST /fd/first-mate/factories/{id}/approve``   ``{version, sha}``: the version as the owner saw it
* ``POST /fd/first-mate/factories/{id}/decline``   ``{version, reason}``
* ``POST /fd/first-mate/factories/{id}/state``     ``{state, reason}``: running · paused · stopped · retired
* ``POST /fd/first-mate/factories/{id}/trust``     ``{level, pin}``
* ``POST /fd/first-mate/factories/{id}/run``       Run now, ``{note}``
* ``GET  /fd/first-mate/factories/{id}/runs``      its runs, going ones brought up to date
* ``POST /fd/first-mate/runs/{run_id}/stop``       stop a going run
* ``GET/PUT /fd/admin/first-mate/settings``        the deck switch, admins only, the caps (admin)

Who may use it: the deck switch must be on, and while it's set to admins only
(through Phase 3), only admins. ``GET /fd/first-mate`` answers either way, so
the page can say why; everything else is a 403 for a caller who may not.

Plain ``get_current_user``, as on the Course routes: an admin's ``X-FD-Act-As``
doesn't reach another user's factories, and someone else's factory or run is a
404. There is no admin view of a user's factories.

The rules (versions, approval, trust, runs) live in :mod:`first_mate_store`;
starting and following runs in :mod:`first_mate_runs`.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from captain_claw.flight_deck import first_mate_data as fm_data
from captain_claw.flight_deck import first_mate_runs as runs
from captain_claw.flight_deck import first_mate_store as fms
from captain_claw.flight_deck import first_mate_templates as templates
from captain_claw.flight_deck.admin_routes import require_admin
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.flight_deck.first_mate_store import FirstMateError

router = APIRouter(tags=["first-mate"])
log = logging.getLogger(__name__)

# The states an owner may set by hand. paused_budget is the deck's, and a
# factory leaves draft only through approval.
OWNER_STATES = ("running", "paused", "stopped", "retired")
_CREATE_FIELDS = ("template", "title", "charter", "runner", "runner_config", "triggers", "grants",
                  "budget", "checks", "goal_id", "share", "priority", "note")
_VERSION_FIELDS = ("charter", "runner", "runner_config", "triggers", "grants", "budget", "checks")
_FACTORY_FIELDS = ("title", "share", "priority", "goal_id", "run_tokens", "run_ceiling")


def _uid(user: dict) -> str:
    return fms.norm_user(str(user.get("id") or ""))


def _is_admin(user: dict) -> bool:
    return user.get("role") == "admin"


def _err(exc: Exception) -> HTTPException:
    text = str(exc)
    return HTTPException(status_code=404 if text.startswith("no such") else 400, detail=text)


def _object(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a JSON object")
    return body


def _only(body: dict[str, Any], allowed: tuple[str, ...]) -> None:
    extra = sorted(set(body) - set(allowed))
    if extra:
        raise HTTPException(400, f"unknown fields: {', '.join(extra)}")


def access(user: dict) -> tuple[bool, str]:
    """May ``user`` use First Mate on this deck, and if not, why not."""
    settings = fms.get_store().settings()
    if not settings["enabled"]:
        return False, "First Mate is off on this deck. An admin can turn it on in Settings."
    if settings["admins_only"] and not _is_admin(user):
        return False, "First Mate is open to admins only on this deck for now."
    return True, ""


async def allowed_user(user: dict = Depends(get_current_user)) -> dict:
    ok, why = access(user)
    if not ok:
        raise HTTPException(403, why)
    return user


def _mine(factory_id: str, user: dict) -> dict[str, Any]:
    store = fms.get_store()
    factory = store.get_owned(factory_id, _uid(user))
    if factory is None:
        raise HTTPException(404, "no such factory")
    return store.view(factory_id)


def _check_goal(goal_id: Any, user: dict) -> None:
    """A Course goal a factory may serve: the caller's own or a deck-wide one."""
    if not goal_id:
        return
    from captain_claw.flight_deck import course
    goal = course.get_store().get(str(goal_id))
    if goal is None or not (goal["scope"] == "instance" or goal["owner_id"] == _uid(user)):
        raise HTTPException(400, "that Course goal isn't one of yours")


def _week(store: fms.FirstMateStore, owner: str, now: datetime) -> dict[str, Any]:
    """What a card needs from the owner's whole week: when it started, each
    factory's share, and the events waiting in each factory's batch."""
    from captain_claw.flight_deck import first_mate_events, first_mate_loop
    factories = store.list_factories(owner)
    evs = first_mate_events._events_store()
    pending = Counter(str((e.get("metadata") or {}).get("fm_factory") or "")
                      for e in (evs.list_claimed(owner) if evs is not None else []))
    return {"start": first_mate_loop.week_start(now),
            "shares": first_mate_loop.shares(store.prefs(owner), factories),
            "pending": pending}


def _next_at(store: fms.FirstMateStore, view: dict[str, Any], now: datetime) -> str | None:
    """When its schedules next fire (the loop's saved time, or worked out for
    one it hasn't seen yet). Past = due now."""
    from captain_claw.flight_deck import first_mate_loop
    live = view.get("live")
    schedules = [t for t in (live or {}).get("triggers", []) if t.get("kind") == "schedule"]
    if not schedules:
        return None
    saved = store.trigger_state(view["id"])
    times = []
    for t in schedules:
        st = saved.get(first_mate_loop.trigger_key(t))
        nxt = st["next_at"] if st else first_mate_loop.next_fire(t["schedule"], t.get("tz", ""), now)
        if nxt:
            times.append(nxt)
    return datetime.fromtimestamp(min(times), UTC).isoformat() if times else None


def _with_intents(store: fms.FirstMateStore, runs_: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs, each rehearsal with what it would have done (the words, not the arguments)."""
    return [{**r, "thumbs": store.thumbs(r["id"]),
             "intents": [{**{k: i[k] for k in ("id", "kind", "tool", "what", "status")},
                          "detail": runs.intent_detail(i)}
                         for i in store.intents(r["id"])] if r["kind"] == "rehearsal" else []}
            for r in runs_]


async def _runs_shown(store: fms.FirstMateStore, factory_id: str, limit: int,
                      archived: bool = False) -> list[dict[str, Any]]:
    """A factory's runs as the page lists them (not archived ones, or only those),
    newest first; the newest, if it stopped, says whether it can go on where it
    stopped (``can_continue``)."""
    listed = _with_intents(store, store.list_runs(factory_id, limit=limit, kinds=fms.WORK_KINDS, archived=archived))
    if listed and not archived and listed[0]["status"] in ("failed", "cancelled"):
        try:
            can = not await runs.why_not_continue(listed[0])
        except Exception:  # noqa: BLE001 — the page still lists its runs
            log.warning("first mate: couldn't tell whether a run can go on", exc_info=True)
            can = False
        listed[0] = {**listed[0], "can_continue": can}
    return listed


def _card(store: fms.FirstMateStore, view: dict[str, Any], week: dict[str, Any], now: datetime) -> dict[str, Any]:
    latest = store.list_runs(view["id"], limit=1, kinds=fms.WORK_KINDS)
    waiting = store.open_proposals(view["id"])
    proposal = None
    if waiting:
        count = sum(1 for i in store.intents(waiting[0]) if i["status"] == "open")
        proposal = {"run_id": waiting[0], "count": count}
    from captain_claw.flight_deck import first_mate_score
    card = first_mate_score.scorecard(store, view, now)
    return {**view, "last_run": latest[0] if latest else None, "proposal": proposal,
            "health": card["health"], "health_why": card["health_why"], "satisfaction": card["satisfaction"],
            "next_at": _next_at(store, view, now),
            "week_tokens": store.tokens_since(view["id"], week["start"]),
            "share_tokens": week["shares"].get(view["id"], 0),
            "pending_events": week["pending"].get(view["id"], 0)}


# ── status and preferences ─────────────────────────────────────────────

@router.get("/fd/first-mate")
async def status(user: dict = Depends(get_current_user)):
    store = fms.get_store()
    ok, why = access(user)
    uid = _uid(user)
    factories = store.list_factories(uid) if ok else []
    from captain_claw.flight_deck import first_mate_loop
    start = first_mate_loop.week_start(fms._utcnow())
    prefs = store.prefs(uid)
    return {
        "available": ok,
        "reason": why,
        "is_admin": _is_admin(user),
        "settings": store.settings(),
        "prefs": prefs,
        "counts": {"factories": len(factories),
                   "running": sum(1 for f in factories if f["state"] == "running"),
                   "runs_going": len(store.active_runs(uid)) if ok else 0},
        "week": {"start": start.isoformat(), "budget": prefs["weekly_tokens"],
                 "used": sum(store.tokens_since(f["id"], start) for f in factories)},
        "calibration": _calibration(store, uid) if ok else None,
    }


def _calibration(store: fms.FirstMateStore, uid: str) -> dict[str, Any]:
    from captain_claw.flight_deck import first_mate_trust
    cal = first_mate_trust.calibration(store, uid)
    return {k: cal[k] for k in ("n", "kappa", "agreement", "ready", "why", "labels_bar", "kappa_bar")}


@router.put("/fd/first-mate/prefs")
async def put_prefs(body: Any = Body(...), user: dict = Depends(allowed_user)):
    """The caller's preferences. Turning ``on`` off pauses their running
    factories and stops their going runs; turning it on again resumes the
    ones the switch paused."""
    from captain_claw.flight_deck import first_mate_loop

    store = fms.get_store()
    uid = _uid(user)
    was_on = store.prefs(uid)["on"]
    body = _object(body)
    try:
        if body.get("agent"):
            from captain_claw.flight_deck import first_mate_agent
            first_mate_agent.check_pick(uid, str(body["agent"]))
        saved = store.set_prefs(uid, body)
    except FirstMateError as exc:
        raise _err(exc) from None
    if was_on and not saved["on"]:
        await first_mate_loop.switch_off(uid)
    elif saved["on"] and not was_on:
        await first_mate_loop.switch_on(uid)
    if "run_tokens" in body:
        await runs.sync_caps(uid)  # going runs on the default cap follow it now
    return saved


@router.get("/fd/first-mate/my-agent")
async def my_agent(user: dict = Depends(allowed_user)):
    """The agent that is the caller's First Mate, and the agents they may pick."""
    from captain_claw.flight_deck import first_mate_agent
    uid = _uid(user)
    return {"current": first_mate_agent.current(fms.get_store(), uid), "agents": first_mate_agent.mine(uid)}


@router.post("/fd/first-mate/my-agent")
async def make_my_agent(user: dict = Depends(allowed_user)):
    """Make the caller an agent called First Mate and point First Mate at it."""
    from captain_claw.flight_deck import first_mate_agent
    try:
        made = await first_mate_agent.create(fms.get_store(), user)
    except FirstMateError as exc:
        raise _err(exc) from None
    return {**made, "current": first_mate_agent.current(fms.get_store(), _uid(user))}


@router.post("/fd/first-mate/draft")
async def draft_factory(body: Any = Body(...), user: dict = Depends(allowed_user)):
    """A new factory drafted by a model from the owner's words, or from one of
    their Course goals. It waits for their approval, with a card on the Line."""
    from captain_claw.flight_deck import first_mate_drafting
    body = _object(body)
    _only(body, ("words", "goal_id", "rephrase"))
    if not isinstance(body.get("rephrase", True), bool):
        raise HTTPException(400, "rephrase must be true or false")
    words = body.get("words") or ""
    if not isinstance(words, str):
        raise HTTPException(400, "words must be text")
    goal = None
    if body.get("goal_id"):
        _check_goal(body["goal_id"], user)
        from captain_claw.flight_deck import course
        goal = course.get_store().get(str(body["goal_id"]))
    try:
        return await first_mate_drafting.draft(fms.get_store(), _uid(user), words, goal=goal, by="owner",
                                               rephrase=body.get("rephrase", True))
    except FirstMateError as exc:
        raise _err(exc) from None


@router.get("/fd/first-mate/templates")
async def list_templates(user: dict = Depends(allowed_user)):
    return {"templates": templates.listing()}


# ── factories ──────────────────────────────────────────────────────────

@router.get("/fd/first-mate/factories")
async def list_factories(include_retired: bool = False, archived: bool = False, user: dict = Depends(allowed_user)):
    """The owner's factories on their list, or (``archived``) the archived and
    retired ones; ``archived_count`` says how many those are."""
    uid = _uid(user)
    await runs.refresh_owner(uid)
    store = fms.get_store()
    now = fms._utcnow()
    week = _week(store, uid, now)
    from captain_claw.flight_deck import first_mate_results
    listed = store.list_factories(uid, archived=True) if archived else \
        store.list_factories(uid, include_retired=include_retired)
    cards = [_card(store, store.view(f["id"]), week, now) for f in listed]
    for card in cards:  # its newest result, a click from the page
        try:
            card["latest_result"] = await first_mate_results.latest(card["id"])
        except Exception:  # noqa: BLE001 — the list never fails on it
            log.warning("first mate: couldn't read a factory's latest result", exc_info=True)
            card["latest_result"] = None
    return {"factories": cards, "archived_count": store.archived_factories(uid)}


@router.post("/fd/first-mate/factories")
async def create_factory(body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, _CREATE_FIELDS)
    fields: dict[str, Any] = {}
    if body.get("template"):
        base = templates.fields_for(str(body["template"]))
        if base is None:
            raise HTTPException(400, "no such template")
        fields.update(base)
    fields.update({k: v for k, v in body.items() if k != "template" and v is not None})
    _check_goal(fields.get("goal_id"), user)
    try:
        view = fms.get_store().create(_uid(user), created_by="owner", **fields)
    except TypeError as exc:  # a required field is missing
        raise HTTPException(400, "title and charter are required") from exc
    except FirstMateError as exc:
        raise _err(exc) from None
    return view


@router.get("/fd/first-mate/factories/{factory_id}")
async def get_factory(factory_id: str, user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_score
    view = _mine(factory_id, user)
    store = fms.get_store()
    for run in store.list_runs(factory_id, limit=5):
        if run["status"] in fms.ACTIVE_RUN:
            await runs.refresh(run["id"])
    return {**view,
            "versions": store.versions(factory_id),
            "runs": await _runs_shown(store, factory_id, 20),
            "archived_runs": store.archived_runs(factory_id),
            "check": store.active_check(factory_id),
            "run_cap": runs.run_cap(store, view, store.live(factory_id)),
            "safety_stop": _safety_stop(),
            "data": fm_data.items(factory_id),
            "events": store.events(factory_id, limit=50),
            "satisfaction": store.satisfaction(factory_id),
            "scorecard": first_mate_score.scorecard(store, view, fms._utcnow()),
            "ladder": _ladder(store, view),
            "signals": store.signals(factory_id, limit=20),
            "drafts": [{k: d[k] for k in ("id", "run_id", "subject", "status", "similarity", "created_at")}
                       for d in store.drafts(factory_id, limit=20)]}


def _safety_stop() -> dict[str, Any]:
    """What a run with no cap stops at when its factory sets no ceiling (the
    deck's, 0 = never), and the range a factory may set."""
    from captain_claw.flight_deck import bat_loop
    return {"deck": bat_loop.token_ceiling(), "range": list(fms.CEILING_RANGE)}


def _ladder(store: fms.FirstMateStore, view: dict[str, Any]) -> dict[str, Any]:
    """The factory's record at its trust level, and the owner's calibration."""
    from captain_claw.flight_deck import first_mate_trust
    cal = first_mate_trust.calibration(store, view["owner_id"])
    rec = first_mate_trust.record(store, view, cal)
    return {**{k: rec[k] for k in ("level", "next", "counted", "needed", "value", "bar", "doubts", "pinned",
                                   "eligible", "why")},
            "calibration": {k: cal[k] for k in ("n", "kappa", "ready", "why", "labels_bar", "kappa_bar")}}


@router.patch("/fd/first-mate/factories/{factory_id}")
async def patch_factory(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, _FACTORY_FIELDS)
    _mine(factory_id, user)
    if "goal_id" in body:
        _check_goal(body["goal_id"], user)
    try:
        saved = fms.get_store().update_factory(factory_id, "owner", **body)
    except FirstMateError as exc:
        raise _err(exc) from None
    if "run_tokens" in body or "run_ceiling" in body:
        await runs.sync_caps(_uid(user), factory_id)  # its going run follows the new cap / ceiling now
    return saved


@router.delete("/fd/first-mate/factories/{factory_id}")
async def delete_factory(factory_id: str, user: dict = Depends(allowed_user)):
    _mine(factory_id, user)
    try:
        ok = fms.get_store().delete(factory_id, _uid(user))
    except FirstMateError as exc:
        raise _err(exc) from None
    if ok:
        fm_data.drop_all(factory_id)
    return {"ok": ok}


# ── extra data: the factory's, and one run's ───────────────────────────

def _staged_ids(body: Any, allowed: tuple[str, ...] = ("ids",)) -> list[str]:
    body = _object(body)
    _only(body, allowed)
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise HTTPException(400, "ids must be a list of staged upload ids")
    return ids


def _raw_uid(user: dict) -> str:
    """Whose staged uploads: as /fd/context kept them."""
    return str(user.get("id") or "")


@router.get("/fd/first-mate/factories/{factory_id}/data")
async def factory_data(factory_id: str, user: dict = Depends(allowed_user)):
    """The extra data every run of the factory gets in its folder."""
    _mine(factory_id, user)
    return {"items": fm_data.items(factory_id), "limits": {"files": fm_data.MAX_FILES, "bytes": fm_data.MAX_BYTES}}


@router.post("/fd/first-mate/factories/{factory_id}/data", status_code=201)
async def add_factory_data(factory_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """Staged uploads (``/fd/context``) become the factory's: runs from now on get them."""
    _mine(factory_id, user)
    try:
        added = fm_data.add(_raw_uid(user), factory_id, _staged_ids(body))
    except FirstMateError as exc:
        raise _err(exc) from None
    fms.get_store().note_event(factory_id, "owner", "data_added", {"files": [a["name"] for a in added]})
    return {"added": added, "items": fm_data.items(factory_id)}


@router.get("/fd/first-mate/factories/{factory_id}/data/{item_id}/file")
async def factory_data_file(factory_id: str, item_id: str, download: bool = False, user: dict = Depends(allowed_user)):
    _mine(factory_id, user)
    try:
        path, meta = fm_data.file_of(factory_id, item_id)
    except FirstMateError as exc:
        raise _err(exc) from None
    kind = str(meta.get("type") or "application/octet-stream")
    # Shown in the page only as text, a picture or a PDF; anything else is a download.
    inline = not download and (kind.startswith(("text/", "image/")) and kind != "image/svg+xml"
                               or kind in ("application/pdf", "application/json"))
    headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"}
    return FileResponse(path, media_type=kind if inline else "application/octet-stream",
                        filename=meta["name"], content_disposition_type="inline" if inline else "attachment",
                        headers=headers)


@router.delete("/fd/first-mate/factories/{factory_id}/data/{item_id}")
async def drop_factory_data(factory_id: str, item_id: str, user: dict = Depends(allowed_user)):
    _mine(factory_id, user)
    try:
        _, meta = fm_data.file_of(factory_id, item_id)
        fm_data.drop(factory_id, item_id)
    except FirstMateError as exc:
        raise _err(exc) from None
    fms.get_store().note_event(factory_id, "owner", "data_removed", {"file": meta["name"]})
    return {"items": fm_data.items(factory_id)}


# ── what its runs already checked (first_mate_ledger) ──────────────────

@router.get("/fd/first-mate/factories/{factory_id}/checked")
async def factory_checked(factory_id: str, user: dict = Depends(allowed_user)):
    """How much the factory's record of checked items holds."""
    from captain_claw.flight_deck import first_mate_ledger
    _mine(factory_id, user)
    return first_mate_ledger.counts(factory_id)


@router.get("/fd/first-mate/factories/{factory_id}/checked/file")
async def factory_checked_file(factory_id: str, user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_ledger
    _mine(factory_id, user)
    path = first_mate_ledger.path(factory_id)
    if not path.is_file():
        raise HTTPException(404, "nothing checked yet")
    return FileResponse(path, media_type="text/csv", filename="already-checked.csv",
                        content_disposition_type="attachment", headers={"X-Content-Type-Options": "nosniff"})


@router.delete("/fd/first-mate/factories/{factory_id}/checked")
async def forget_factory_checked(factory_id: str, user: dict = Depends(allowed_user)):
    """Forget what its runs checked: the next run looks at every item again."""
    from captain_claw.flight_deck import first_mate_ledger
    _mine(factory_id, user)
    had = first_mate_ledger.counts(factory_id)["items"]
    first_mate_ledger.forget(factory_id)
    if had:
        fms.get_store().note_event(factory_id, "owner", "checked_forgotten", {"items": had})
    return first_mate_ledger.counts(factory_id)


# ── its pinned recipe (first_mate_recipe) ──────────────────────────────

def _recipe_version(factory_id: str) -> dict[str, Any] | None:
    store = fms.get_store()
    return store.live(factory_id) or (store.versions(factory_id) or [None])[0]


@router.get("/fd/first-mate/factories/{factory_id}/recipe")
async def factory_recipe(factory_id: str, user: dict = Depends(allowed_user)):
    """The recipe a list factory's runs follow, as built or edited."""
    from captain_claw.flight_deck import first_mate_recipe
    _mine(factory_id, user)
    return first_mate_recipe.view(factory_id, _recipe_version(factory_id))


@router.put("/fd/first-mate/factories/{factory_id}/recipe")
async def edit_factory_recipe(factory_id: str, body: dict, user: dict = Depends(allowed_user)):
    """A hand edit: rules, the columns a row must fill, filters."""
    from captain_claw.flight_deck import first_mate_recipe
    _mine(factory_id, user)
    version = _recipe_version(factory_id)
    try:
        first_mate_recipe.edit(factory_id, version, body if isinstance(body, dict) else {})
    except fms.FirstMateError as e:
        raise HTTPException(400, str(e)) from None
    fms.get_store().note_event(factory_id, "owner", "recipe_edited", {})
    return first_mate_recipe.view(factory_id, version)


@router.delete("/fd/first-mate/factories/{factory_id}/recipe")
async def forget_factory_recipe(factory_id: str, user: dict = Depends(allowed_user)):
    """Forget the pinned recipe: the next run builds a new one."""
    from captain_claw.flight_deck import first_mate_recipe
    _mine(factory_id, user)
    if first_mate_recipe.forget(factory_id):
        fms.get_store().note_event(factory_id, "owner", "recipe_forgotten", {})
    return first_mate_recipe.view(factory_id, _recipe_version(factory_id))


def _own_run(run_id: str, user: dict) -> dict[str, Any]:
    run = fms.get_store().get_run(run_id)
    if run is None or run["owner_id"] != _uid(user):
        raise HTTPException(404, "no such run")
    return run


@router.get("/fd/first-mate/factories/{factory_id}/results")
async def factory_results(factory_id: str, user: dict = Depends(allowed_user)):
    """What the factory's newest runs made, each sorted: the result first, then
    the other files, then the working ones."""
    from captain_claw.flight_deck import first_mate_results
    _mine(factory_id, user)
    return {"runs": await first_mate_results.factory_results(factory_id)}


@router.get("/fd/first-mate/runs/{run_id}/data")
async def run_data(run_id: str, user: dict = Depends(allowed_user)):
    """The extra data in one run's folder (``extra/``)."""
    return fm_data.run_items(_own_run(run_id, user))


@router.post("/fd/first-mate/runs/{run_id}/data", status_code=201)
async def add_run_data(run_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """Staged uploads go into the run's folder; its next steps see them (a stopped
    run's when it goes on)."""
    run = _own_run(run_id, user)
    try:
        added = fm_data.add_to_run(_raw_uid(user), run, _staged_ids(body))
    except FirstMateError as exc:
        raise _err(exc) from None
    return {"added": added, **fm_data.run_items(run)}


@router.delete("/fd/first-mate/runs/{run_id}/data")
async def drop_run_data(run_id: str, path: str, user: dict = Depends(allowed_user)):
    run = _own_run(run_id, user)
    try:
        fm_data.drop_from_run(run, path)
    except FirstMateError as exc:
        raise _err(exc) from None
    return fm_data.run_items(run)


# ── versions ───────────────────────────────────────────────────────────

@router.post("/fd/first-mate/factories/{factory_id}/draft")
async def new_draft(factory_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, (*_VERSION_FIELDS, "note"))
    _mine(factory_id, user)
    try:
        return fms.get_store().new_draft(factory_id, "owner", **body)
    except FirstMateError as exc:
        raise _err(exc) from None


@router.patch("/fd/first-mate/factories/{factory_id}/draft")
async def edit_draft(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, (*_VERSION_FIELDS, "note"))
    view = _mine(factory_id, user)
    before = (view.get("draft") or {}).get("sha", "")
    try:
        after = fms.get_store().edit_draft(factory_id, "owner", **body)
    except FirstMateError as exc:
        raise _err(exc) from None
    if before and (after.get("draft") or {}).get("sha") != before:
        from captain_claw.flight_deck import first_mate_line
        await first_mate_line.charter_settled(_uid(user), factory_id, before)  # its card shows the old draft
    return after


@router.post("/fd/first-mate/factories/{factory_id}/submit")
async def submit(factory_id: str, user: dict = Depends(allowed_user)):
    _mine(factory_id, user)
    try:
        return fms.get_store().submit(factory_id, "owner")
    except FirstMateError as exc:
        raise _err(exc) from None


@router.post("/fd/first-mate/factories/{factory_id}/approve")
async def approve(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    """Approve the waiting draft as the owner saw it (``sha``). A factory that
    is live and has cases checks the draft on them first: it goes live when the
    check passes (``check`` in the answer), unless ``skip_check``."""
    from captain_claw.flight_deck import first_mate_cases
    body = _object(body)
    _only(body, ("version", "sha", "skip_check"))
    view = _mine(factory_id, user)
    try:
        version = int(body.get("version") or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, "version must be a number") from None
    store = fms.get_store()
    sha = str(body.get("sha") or "")
    draft = store.version(factory_id, version)
    gated = (view["version"] and not body.get("skip_check") and draft is not None
             and draft["status"] in fms.OPEN_VERSION and version == view["draft_version"] and sha == draft["sha"]
             and view["state"] != "retired" and first_mate_cases.cases(store, factory_id))
    from captain_claw.flight_deck import first_mate_line
    try:
        if gated:
            check = first_mate_cases.start_check(store, factory_id, version=version, purpose="approve")
            await first_mate_line.charter_settled(_uid(user), factory_id, sha)
            return {**store.view(factory_id), "check": check}
        approved = store.approve(factory_id, version, sha, _uid(user))
    except FirstMateError as exc:
        raise _err(exc) from None
    await first_mate_line.charter_settled(_uid(user), factory_id, sha)
    return approved


@router.post("/fd/first-mate/factories/{factory_id}/decline")
async def decline(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, ("version", "reason"))
    view = _mine(factory_id, user)
    try:
        version = int(body.get("version") or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, "version must be a number") from None
    sha = (view.get("draft") or {}).get("sha", "")
    try:
        declined = fms.get_store().decline(factory_id, version, _uid(user), str(body.get("reason") or ""))
    except FirstMateError as exc:
        raise _err(exc) from None
    if sha:
        from captain_claw.flight_deck import first_mate_line
        await first_mate_line.charter_settled(_uid(user), factory_id, sha)
    return declined


# ── state and trust ────────────────────────────────────────────────────

@router.post("/fd/first-mate/factories/{factory_id}/state")
async def set_state(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, ("state", "reason"))
    _mine(factory_id, user)
    state = str(body.get("state") or "")
    if state not in OWNER_STATES:
        raise HTTPException(400, f"state must be one of: {', '.join(OWNER_STATES)}")
    try:
        view = fms.get_store().set_state(factory_id, state, "owner", str(body.get("reason") or ""))
    except FirstMateError as exc:
        raise _err(exc) from None
    if state == "running":
        from captain_claw.flight_deck import first_mate_line
        await first_mate_line.factory_resumed(_uid(user), factory_id)  # its "paused" item leaves Needs you
    return view


@router.post("/fd/first-mate/factories/{factory_id}/trust")
async def set_trust(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    body = _object(body)
    _only(body, ("level", "pin"))
    _mine(factory_id, user)
    pin = body.get("pin")
    if pin is not None and not isinstance(pin, bool):
        raise HTTPException(400, "pin must be true or false")
    store = fms.get_store()
    try:
        view = store.set_trust(factory_id, str(body.get("level") or ""), "owner", pin=pin)
    except FirstMateError as exc:
        raise _err(exc) from None
    # Setting trust by hand is the owner's answer to a doubtful carry-out.
    from captain_claw.flight_deck import first_mate_line
    doubted = [r["id"] for r in store.list_runs(factory_id, limit=100)
               if r["kind"] == "carry_out" and (r.get("proof") or {}).get("state") == "doubt"]
    await first_mate_line.proofs_seen(_uid(user), doubted)
    return view


# ── runs ───────────────────────────────────────────────────────────────

@router.post("/fd/first-mate/factories/{factory_id}/run")
async def run_now(factory_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """``data``: staged uploads (``/fd/context``) for this run alone, beside the
    factory's own extra data. ``record``: a list funnel run keeps what it searched
    and read (``shared/funnel/tape/``), to replay as a test set."""
    body = _object(body)
    _only(body, ("note", "data", "record"))
    _mine(factory_id, user)
    note = body.get("note") or ""
    if not isinstance(note, str):
        raise HTTPException(400, "note must be text")
    data = body.get("data") or []
    if not isinstance(data, list) or not all(isinstance(i, str) for i in data):
        raise HTTPException(400, "data must be a list of staged upload ids")
    try:
        if not isinstance(body.get("record", False), bool):
            raise HTTPException(400, "record must be true or false")
        return await runs.start(factory_id, _uid(user), trigger="manual", note=note,
                                data=data or None, uploader=_raw_uid(user),
                                extra={"funnel_record": True} if body.get("record") else None)
    except FirstMateError as exc:
        raise _err(exc) from None


# ── the weekly report ──────────────────────────────────────────────────

@router.get("/fd/first-mate/report")
async def week_report(week: str = "last", user: dict = Depends(allowed_user)):
    """The owner's week: ``last`` (the one the Monday report is about) or ``this`` so far."""
    from captain_claw.flight_deck import first_mate_report
    if week not in ("last", "this"):
        raise HTTPException(400, "week is last or this")
    store = fms.get_store()
    now = fms._utcnow()
    start, end = first_mate_report.period(now, week)
    report = first_mate_report.build(store, _uid(user), start, end, now)
    title, text = first_mate_report.text(report)
    return {**report, "title": title, "text": text, "sent": first_mate_report.last_sent(store, _uid(user))}


# ── improvement runs (Captain Swarm) ───────────────────────────────────

_IMPROVE_FIELDS = ("budget_tokens", "budget_hours", "budget_max_experiments", "per_round", "parallel", "repeat",
                   "holdout_repeat")


@router.post("/fd/first-mate/factories/{factory_id}/improve")
async def improve_factory(factory_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """An improvement run of the factory: Captain Swarm tries better charters
    and steps on its cases. Its best becomes a draft only on the owner's say."""
    from captain_claw.flight_deck import captain_swarm_loop, first_mate_improve
    from captain_claw.flight_deck.captain_swarm_objective import ObjectiveError
    body = _object(body)
    _only(body, _IMPROVE_FIELDS)
    _mine(factory_id, user)
    if captain_swarm_loop.get_store() is None:
        raise HTTPException(503, "Captain Swarm isn't running on this deck.")
    try:
        run = await first_mate_improve.start(user, factory_id, body)
    except ObjectiveError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"run_id": run["id"], "status": run["status"], "title": run["title"]}


@router.get("/fd/first-mate/factories/{factory_id}/improvements")
async def list_improvements(factory_id: str, user: dict = Depends(allowed_user)):
    """The factory's improvement runs (Captain Swarm), newest first, whether
    each one's best became a draft, and whether one can start now."""
    from captain_claw.flight_deck import captain_swarm_routes as csr
    from captain_claw.flight_deck import first_mate_improve
    _mine(factory_id, user)
    store = fms.get_store()
    drafted = {str((e.get("detail") or {}).get("run") or "") for e in store.events(factory_id, limit=500)
               if e["event"] == "improvement_drafted"}
    def iso(t: Any) -> str | None:  # Captain Swarm keeps epoch seconds; the page reads ISO
        return datetime.fromtimestamp(float(t), UTC).isoformat() if isinstance(t, (int, float)) and t > 0 else None

    runs_ = []
    for r in await first_mate_improve.runs_for(csr._uid(user), factory_id):
        summary = csr._run_summary(r)
        runs_.append({**summary, "created_at": iso(summary["created_at"]), "started_at": iso(summary["started_at"]),
                      "finished_at": iso(summary["finished_at"]), "drafted": r["id"] in drafted,
                      "going": r["status"] in first_mate_improve.ACTIVE})
    ok, why = await first_mate_improve.can_improve(user, factory_id)
    from captain_claw.flight_deck import captain_swarm_loop
    try:
        await csr.admin_user(user)
        available = captain_swarm_loop.get_store() is not None
    except HTTPException:
        available = False  # not an admin, or the desktop app: Captain Swarm isn't theirs here
    return {"runs": runs_, "can": {"ok": ok, "why": why}, "available": available}


@router.post("/fd/first-mate/factories/{factory_id}/improvements/{run_id}/draft")
async def improvement_draft(factory_id: str, run_id: str, user: dict = Depends(allowed_user)):
    """A finished improvement run's best as the factory's new draft, when it
    couldn't become one as the run ended (a draft was open then)."""
    from captain_claw.flight_deck import captain_swarm_loop, first_mate_improve, first_mate_line
    _mine(factory_id, user)
    cs = captain_swarm_loop.get_store()
    run = await cs.get_run(run_id) if cs is not None else None
    subj = ((run or {}).get("objective") or {}).get("subject") or {}
    if run is None or fms.norm_user(run["owner_id"]) != _uid(user) or subj.get("factory_id") != factory_id:
        raise HTTPException(404, "no such improvement run")
    if run["status"] in ("awaiting_go", "baseline", "running"):
        raise HTTPException(409, "that improvement run is still going")
    try:
        view = await first_mate_improve.draft_from(run)
    except FirstMateError as exc:
        raise _err(exc) from None
    kept = [e["hypothesis"] for e in await cs.list_experiments(run_id) if e.get("status") == "kept"]
    await first_mate_line.improvement_drafted(view, run, kept)
    return view


# ── cases and checks ───────────────────────────────────────────────────

_CASE_FIELDS = ("title", "input", "expect", "sealed")


@router.get("/fd/first-mate/factories/{factory_id}/cases")
async def list_cases(factory_id: str, user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_cases
    _mine(factory_id, user)
    store = fms.get_store()
    return {"cases": first_mate_cases.cases(store, factory_id), "checks": store.checks(factory_id, limit=20),
            "max": first_mate_cases.CASES_MAX}


@router.post("/fd/first-mate/factories/{factory_id}/cases")
async def add_case(factory_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_cases
    body = _object(body)
    _only(body, (*_CASE_FIELDS, "from_run"))
    _mine(factory_id, user)
    store = fms.get_store()
    from_run = str(body.get("from_run") or "")
    if from_run:
        run = store.get_run(from_run)
        if run is None or run["factory_id"] != factory_id:
            raise HTTPException(404, "no such run")
    try:
        return first_mate_cases.add_case(store, factory_id, title=body.get("title"), input=body.get("input"),
                                         expect=body.get("expect"), sealed=body.get("sealed", True),
                                         origin="run" if from_run else "owner", from_run=from_run)
    except FirstMateError as exc:
        raise _err(exc) from None


@router.patch("/fd/first-mate/factories/{factory_id}/cases/{case_id}")
async def update_case(factory_id: str, case_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_cases
    body = _object(body)
    _only(body, _CASE_FIELDS)
    _mine(factory_id, user)
    try:
        return first_mate_cases.update_case(fms.get_store(), factory_id, case_id, **body)
    except FirstMateError as exc:
        raise _err(exc) from None


@router.delete("/fd/first-mate/factories/{factory_id}/cases/{case_id}")
async def delete_case(factory_id: str, case_id: str, user: dict = Depends(allowed_user)):
    from captain_claw.flight_deck import first_mate_cases
    _mine(factory_id, user)
    try:
        first_mate_cases.delete_case(fms.get_store(), factory_id, case_id)
    except FirstMateError as exc:
        raise _err(exc) from None
    return {"ok": True}


@router.get("/fd/first-mate/runs/{run_id}/case-draft")
async def case_draft(run_id: str, user: dict = Depends(allowed_user)):
    """A case started from a past run: its fixed input and its contract."""
    from captain_claw.flight_deck import first_mate_cases
    store = fms.get_store()
    run = store.get_run(run_id)
    if run is None or run["owner_id"] != _uid(user) or run["kind"] == "check":
        raise HTTPException(404, "no such run")
    return first_mate_cases.case_draft(store, run)


@router.post("/fd/first-mate/factories/{factory_id}/check")
async def check_now(factory_id: str, user: dict = Depends(allowed_user)):
    """Check the live version on every case now."""
    from captain_claw.flight_deck import first_mate_cases
    view = _mine(factory_id, user)
    if not view["version"]:
        raise HTTPException(400, "a factory is checked once its charter is approved")
    try:
        return first_mate_cases.start_check(fms.get_store(), factory_id, version=view["version"], purpose="manual")
    except FirstMateError as exc:
        raise _err(exc) from None


@router.delete("/fd/first-mate/factories/{factory_id}/check")
async def stop_check(factory_id: str, user: dict = Depends(allowed_user)):
    """Stop the check going; a draft it was checking stays waiting."""
    _mine(factory_id, user)
    store = fms.get_store()
    going = store.active_check(factory_id)
    if going is None:
        raise HTTPException(404, "nothing is being checked")
    finished = store.finish_check(going["id"], "void", note="stopped by you")
    for res in going["results"].values():
        run = store.get_run(res.get("run_id") or "")
        if run is not None and run["status"] in fms.ACTIVE_RUN:
            try:
                await runs.stop(run["id"], _uid(user))
            except FirstMateError:
                pass
    return finished


@router.get("/fd/first-mate/factories/{factory_id}/runs")
async def list_runs(factory_id: str, limit: int = 50, archived: bool = False, user: dict = Depends(allowed_user)):
    _mine(factory_id, user)
    store = fms.get_store()
    for run in store.list_runs(factory_id, limit=max(1, min(limit, 200))):
        if run["status"] in fms.ACTIVE_RUN:
            await runs.refresh(run["id"])
    return {"runs": await _runs_shown(store, factory_id, max(1, min(limit, 200)), archived=archived),
            "archived_runs": store.archived_runs(factory_id)}


# ── archiving: off the lists, kept whole, restorable ───────────────────

def _flag(body: Any) -> bool:
    body = _object(body)
    _only(body, ("archived",))
    on = body.get("archived", True)
    if not isinstance(on, bool):
        raise HTTPException(400, "archived must be true or false")
    return on


@router.post("/fd/first-mate/factories/{factory_id}/archive")
async def archive_factory(factory_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """``{"archived": true}`` archives it (a running one is paused first);
    false restores it, paused."""
    _mine(factory_id, user)
    try:
        return fms.get_store().archive(factory_id, "owner", on=_flag(body))
    except FirstMateError as exc:
        raise _err(exc) from None


@router.post("/fd/first-mate/runs/{run_id}/archive")
async def archive_run(run_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    _own_run(run_id, user)
    try:
        return fms.get_store().archive_run(run_id, on=_flag(body))
    except FirstMateError as exc:
        raise _err(exc) from None


@router.post("/fd/first-mate/factories/{factory_id}/runs/archive-finished")
async def archive_finished_runs(factory_id: str, user: dict = Depends(allowed_user)):
    """Every finished run of the factory off its Runs and Results."""
    _mine(factory_id, user)
    store = fms.get_store()
    return {"archived": store.archive_finished(factory_id), "archived_runs": store.archived_runs(factory_id)}


@router.post("/fd/first-mate/runs/{run_id}/approve")
async def approve_run(run_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """Carry out what a rehearsal would have done: all of it, or ``ids``. One
    carry-out run, with exactly the charter's grants; the rest is rejected."""
    body = _object(body)
    _only(body, ("ids",))
    ids = body.get("ids")
    if ids is not None and (not isinstance(ids, list) or not all(isinstance(i, int) for i in ids)):
        raise HTTPException(400, "ids must be a list of intent ids")
    try:
        return await runs.carry_out(run_id, _uid(user), ids)
    except FirstMateError as exc:
        raise _err(exc) from None


@router.post("/fd/first-mate/runs/{run_id}/reject")
async def reject_run(run_id: str, user: dict = Depends(allowed_user)):
    try:
        return await runs.reject(run_id, _uid(user))
    except FirstMateError as exc:
        raise _err(exc) from None


@router.post("/fd/first-mate/runs/{run_id}/thumbs")
async def thumbs(run_id: str, body: Any = Body(...), user: dict = Depends(allowed_user)):
    """The owner's 👍/👎 on a run's result (``{kind: up | down | ""}``): one per run."""
    body = _object(body)
    _only(body, ("kind",))
    kinds = {"up": "thumbs_up", "down": "thumbs_down", "": ""}
    kind = body.get("kind")
    if kind not in kinds:
        raise HTTPException(400, "kind must be up, down or empty")
    store = fms.get_store()
    run = store.get_run(run_id)
    if run is None or run["owner_id"] != _uid(user):
        raise HTTPException(404, "no such run")
    if run["status"] not in fms.TERMINAL_RUN:
        raise HTTPException(400, "a run is rated once it has finished")
    try:
        store.set_thumbs(run["factory_id"], run_id, kinds[kind])
    except FirstMateError as exc:
        raise _err(exc) from None
    return {"thumbs": store.thumbs(run_id), "satisfaction": store.satisfaction(run["factory_id"])}


@router.post("/fd/first-mate/runs/{run_id}/continue")
async def continue_run(run_id: str, user: dict = Depends(allowed_user)):
    """A run its cap or its owner stopped goes on where it stopped, with the
    factory's cap per run again."""
    try:
        return await runs.continue_run(run_id, _uid(user))
    except FirstMateError as exc:
        raise _err(exc) from None


@router.get("/fd/first-mate/runs/{run_id}/progress")
async def run_progress(run_id: str, since: int = 0, user: dict = Depends(allowed_user)):
    """What one of the owner's runs is doing: its steps, its events from
    ``since`` (``next`` is where the following read starts), the agents working
    for it now, and its files' folder."""
    run = fms.get_store().get_run(run_id)
    if run is None or run["owner_id"] != _uid(user):
        raise HTTPException(404, "no such run")
    try:
        return await runs.progress(run, since=since)
    except FirstMateError as exc:
        raise _err(exc) from None


MESSAGE_KEYS = ("text", "ids")


@router.post("/fd/first-mate/runs/{run_id}/messages", status_code=201)
async def send_run_message(run_id: str, body: Any = Body(default={}), user: dict = Depends(allowed_user)):
    """A message from the owner to a run that is going (or stopped and can go on):
    ``text``, staged uploads in ``ids`` (they go into its folder's ``extra/``), or
    both. The step working now gets it at once; every step after it does too."""
    body = _object(body)
    _only(body, MESSAGE_KEYS)
    text = body.get("text", "")
    ids = body.get("ids") or []
    if not isinstance(text, str):
        raise HTTPException(400, "text must be a string")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise HTTPException(400, "ids must be a list of staged upload ids")
    try:
        message = await runs.send_message(run_id, _uid(user), _raw_uid(user), text, ids)
    except FirstMateError as exc:
        raise _err(exc) from None
    return {"message": message}


@router.post("/fd/first-mate/runs/{run_id}/stop")
async def stop_run(run_id: str, user: dict = Depends(allowed_user)):
    try:
        return await runs.stop(run_id, _uid(user))
    except FirstMateError as exc:
        raise _err(exc) from None


# ── a rehearsal's intents (the worker's guard calls this) ─────────────

INTENTS_PER_RUN = 300


class AgentIntentReq(BaseModel):
    source_port: int = 0
    web_auth: str = ""
    owner_id: str = ""
    tag: str = Field("", max_length=80)
    kind: str = Field("intent", max_length=10)
    tool: str = Field("", max_length=80)
    what: str = Field("", max_length=500)
    args: dict[str, Any] = Field(default_factory=dict)


@router.post("/fd/first-mate/agent/intent")
async def agent_intent(body: AgentIntentReq) -> dict:
    """A rehearsing worker's intent or commit point (rehearsal_turn): kept with
    its run. Only the run's own owner's agents can add to it, only while the
    run goes, only for a rehearsal. The guard has already refused the call
    itself; this only keeps what it would have been."""
    from captain_claw.flight_deck.basna_routes import _AgentReq, _resolve_owner
    from captain_claw.flight_deck.captain_swarm_routes import _agent_slug
    if body.kind not in ("intent", "commit"):
        return {"ok": False, "why": "not an intent"}
    owner = fms.norm_user(_resolve_owner(_AgentReq(source_port=body.source_port, web_auth=body.web_auth,
                                                   owner_id=body.owner_id)) or "local")
    store = fms.get_store()
    run = store.get_run(body.tag)
    if run is None or run["owner_id"] != owner or run["kind"] not in ("rehearsal", "check"):
        return {"ok": False, "why": "no such rehearsal"}
    if run["status"] not in fms.ACTIVE_RUN:
        return {"ok": False, "why": "that run is over"}
    if len(store.intents(run["id"])) >= INTENTS_PER_RUN:
        return {"ok": False, "why": "too many intents for one run"}
    try:
        iid = store.add_intent(run["id"], kind=body.kind, tool=body.tool, what=body.what, args=body.args,
                               agent=_agent_slug(body.source_port))
    except FirstMateError as exc:
        return {"ok": False, "why": str(exc)}
    return {"ok": True, "id": iid}


# ── the first_mate tool (an agent's turn for its owner) ─────────────────

AGENT_ACTIONS = ("list", "status", "runs", "run", "pause", "resume", "report", "draft")
AGENT_RUNS_SHOWN = 8
AGENT_FILES_SHOWN = 8
_STATE_WORDS = {"draft": "a draft", "awaiting_charter": "waiting for your approval", "running": "running",
                "paused": "paused", "paused_budget": "over budget", "stopped": "stopped"}


class AgentToolReq(BaseModel):
    source_port: int = 0
    web_auth: str = ""
    owner_id: str = ""
    action: str = Field("", max_length=20)
    factory: str = Field("", max_length=200)
    note: str = Field("", max_length=500)
    week: str = Field("last", max_length=10)
    words: str = Field("", max_length=2000)


def find_factory(store: fms.FirstMateStore, owner: str, name: str) -> dict[str, Any]:
    """One of the owner's factories by id or by name: exact, then the only one
    whose name holds it. Refused with the names when it isn't one."""
    mine = store.list_factories(owner)
    want = (name or "").strip()
    if not want:
        raise FirstMateError("say which factory")
    for f in mine:
        if f["id"] == want or f["title"].casefold() == want.casefold():
            return f
    hits = [f for f in mine if want.casefold() in f["title"].casefold()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(f["title"] for f in (hits or mine)) or "none yet"
    if hits:
        raise FirstMateError(f"more than one factory fits \"{want}\": {names}")
    raise FirstMateError(f"no factory called \"{want}\"; yours: {names}")


def _line_of(store: fms.FirstMateStore, card: dict[str, Any]) -> str:
    from captain_claw.flight_deck import first_mate_report as report
    bits = [_STATE_WORDS.get(card["state"], card["state"].replace("_", " ")),
            report._TRUST_WORDS.get(card["trust"], card["trust"]),
            report._HEALTH_WORDS.get(card["health"], card["health"])]
    last = card.get("last_run")
    if last:
        bits.append(f"last run {last['status']} {str(last['created_at'])[:16].replace('T', ' ')} UTC")
    if card.get("next_at"):
        bits.append(f"next {str(card['next_at'])[:16].replace('T', ' ')} UTC")
    if card.get("proposal"):
        n = card["proposal"]["count"]
        bits.append(f"{n} {'action' if n == 1 else 'actions'} waiting for your yes")
    return f"- {card['title']}: " + " · ".join(bits)


def _status_text(store: fms.FirstMateStore, card: dict[str, Any], now: datetime) -> str:
    from captain_claw.flight_deck import (
        first_mate_cases,
        first_mate_report,
        first_mate_score,
        first_mate_trust,
    )
    f = store.view(card["id"])
    live = f.get("live") or {}
    sc = first_mate_score.scorecard(store, f, now)
    lines = [f"{f['title']} (version {f['version'] or 'none yet'}, {f['state'].replace('_', ' ')}, "
             f"{first_mate_report._TRUST_WORDS.get(f['trust'], f['trust'])})"]
    if f["state_reason"]:
        lines.append(f"Why: {f['state_reason']}")
    if live:
        lines.append("Charter: " + live["charter"][:600])
        sched = [t["schedule"] for t in live.get("triggers") or [] if t.get("kind") == "schedule"]
        evs = [t.get("source", "") for t in live.get("triggers") or [] if t.get("kind") == "events"]
        lines.append("Starts: " + (", ".join(sched + [f"on new {e}" for e in evs]) or "only when you press Run now"))
    if f.get("draft"):
        lines.append(f"Draft version {f['draft']['version']} waits for your approval on First Mate.")
    why = sc["health_why"].rstrip(".")
    lines.append(f"Health: {first_mate_report._HEALTH_WORDS.get(sc['health'], sc['health'])}"
                 + (f" ({why[:1].lower() + why[1:]})" if why else "") + ".")
    w = sc["week"]
    share = (f" of its {first_mate_report.tokens_text(card['share_tokens'])} share" if card["share_tokens"] > 0
             else " (no weekly limit)" if fms.unlimited(card["share_tokens"]) else "")
    lines.append(f"This week: {w['runs']} runs, {w['done']} done, {first_mate_report.tokens_text(card['week_tokens'])}"
                 f"{share}."
                 + (f" Satisfaction {sc['satisfaction']:.0%} ({sc['signals']} signals)." if sc["satisfaction"] is not None
                    else ""))
    rec = first_mate_trust.record(store, f, first_mate_trust.calibration(store, f["owner_id"]))
    if rec["why"]:
        lines.append(f"Trust: {rec['why']}")
    n = len(first_mate_cases.cases(store, f["id"]))
    if n:
        k = sc.get("check")
        lines.append(f"Cases: {n}" + (f"; latest check {k['score']:.0%} ({k['purpose']})" if k and k.get("score") is not None
                                      else "") + ".")
    last = card.get("last_run")
    if last:
        lines.append(f"Last run: {last['status']} at {str(last['created_at'])[:16].replace('T', ' ')} UTC"
                     + (f". {str(last.get('result') or last.get('error') or '')[:400]}" if last.get("result") or last.get("error")
                        else "."))
    for rid in store.open_proposals(f["id"])[:3]:
        waiting = [i["what"] for i in store.intents(rid) if i["status"] == "open"]
        lines.append("Waiting for your yes on First Mate or the Line: " + "; ".join(waiting[:6])
                     + (f"; and {len(waiting) - 6} more" if len(waiting) > 6 else ""))
    return "\n".join(lines)


async def _runs_text(store: fms.FirstMateStore, f: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """A factory's newest runs for its owner's agent: how each went and where
    its files are, as ``vfs:`` paths the file tools read."""
    from captain_claw import vfs
    from captain_claw.flight_deck import first_mate_results as rr
    from captain_claw.flight_deck.vfs_routes import _user_root
    listed = store.list_runs(f["id"], limit=AGENT_RUNS_SHOWN, archived=False)
    if not listed:
        return f"{f['title']} hasn't run yet.", []
    lines, out = [f"{f['title']}: its newest {len(listed)} run{'' if len(listed) == 1 else 's'}, newest first."], []
    for run in listed:
        got = await rr.run_results(run)
        working = run["status"] in fms.ACTIVE_RUN
        held = bool(got) and vfs.run_lock_at(_user_root(run["owner_id"]), got["project"]).is_file()
        head = [str(run["created_at"])[:16].replace("T", " ") + " UTC", run["status"].replace("_", " "),
                "a rehearsal" if run["kind"] == "rehearsal" else ""]
        took = rr.timing_line((got or {}).get("timing"))
        lines.append("- " + " · ".join(b for b in head if b) + (f" · {took[:1].lower() + took[1:]}" if took else ""))
        words = str(run.get("result") or run.get("error") or "").strip()
        if words:
            lines.append(f"  {words[:300]}")
        files = []
        if got and got["total"]:
            root = f"vfs:{got['project']}/"
            lines.append(f"  Files in {root}" + (" (read-only while it works)" if held else "") + ":")
            for item in (got["main"] + got["other"])[:AGENT_FILES_SHOWN]:
                rows = item.get("rows")
                bits = ([f"{rows:,} row{'' if rows == 1 else 's'}"] if rows is not None else []) + [rr.size_text(item["size"])]
                lines.append(f"    {root}{item['path']} ({', '.join(bits)})")
                files.append(root + item["path"])
            rest = got["total"] - len(files)
            if rest > 0:
                lines.append(f"    and {rest} more: the vfs tool's tree shows them")
            look = rr.worth_a_look(got)
            if look:
                lines.append(f"  {look}")
        elif not working:
            lines.append("  It left no files.")
        out.append({"run_id": run["id"], "status": run["status"], "created_at": run["created_at"],
                    "project": (got or {}).get("project", ""), "files": files})
    return "\n".join(lines), out


@router.post("/fd/first-mate/agent/tool")
async def agent_tool(body: AgentToolReq) -> dict:
    """The ``first_mate`` tool: an agent, for its own owner, lists their
    factories, reads one and its runs' files, runs, pauses or resumes it, or reads the week. It
    never approves, carries out or raises trust: those are the owner's own."""
    from captain_claw.flight_deck import crew_runner
    from captain_claw.flight_deck.basna_routes import _AgentReq, _resolve_owner
    owner = fms.norm_user(_resolve_owner(_AgentReq(source_port=body.source_port, web_auth=body.web_auth,
                                                   owner_id=body.owner_id)) or "local")
    user = await crew_runner._user_of(owner)
    if not user:
        raise HTTPException(403, "this agent's owner could not be resolved")
    ok, why = access(user)
    if not ok:
        raise HTTPException(403, why)
    if body.action not in AGENT_ACTIONS:
        raise HTTPException(400, f"action is one of: {', '.join(AGENT_ACTIONS)}")
    store = fms.get_store()
    now = fms._utcnow()
    try:
        if body.action == "report":
            from captain_claw.flight_deck import first_mate_report
            week = body.week if body.week in ("last", "this") else "last"
            rep = first_mate_report.build(store, owner, *first_mate_report.period(now, week), now)
            title, text = first_mate_report.text(rep)
            return {"ok": True, "text": f"{title}\n\n{text}"}
        if body.action == "draft":
            from captain_claw.flight_deck import first_mate_drafting
            made = await first_mate_drafting.draft(store, owner, body.words or body.note, by="first_mate")
            d = made.get("draft") or {}
            starts = ", ".join([t["schedule"] for t in d.get("triggers") or [] if t.get("kind") == "schedule"]
                               + ["on new mail" for t in d.get("triggers") or [] if t.get("kind") == "events"])
            return {"ok": True, "id": made["id"],
                    "text": (f"Drafted \"{made['title']}\". It waits for your approval on the Line and on First Mate; "
                             f"nothing runs before that.\nWhat it does: {d.get('charter', '')[:600]}\n"
                             f"Starts: {starts or 'only when you press Run now'}."
                             + (f"\nIt came with {made['cases']} sealed test cases." if made.get("cases") else ""))}
        week = _week(store, owner, now)
        if body.action == "list":
            cards = [_card(store, f, week, now) for f in store.list_factories(owner)]
            if not cards:
                return {"ok": True, "text": "You have no factories yet. Set one up on First Mate.", "factories": []}
            on = store.prefs(owner)["on"]
            head = (f"You have {len(cards)} {'factory' if len(cards) == 1 else 'factories'}. Running on their own: "
                    f"{'on' if on else 'off (they run only when you press Run now)'}.")
            return {"ok": True, "text": "\n".join([head] + [_line_of(store, c) for c in cards]),
                    "factories": [{"id": c["id"], "title": c["title"], "state": c["state"]} for c in cards]}
        f = find_factory(store, owner, body.factory)
        if body.action == "status":
            return {"ok": True, "text": _status_text(store, _card(store, f, week, now), now), "id": f["id"]}
        if body.action == "runs":
            text, listed = await _runs_text(store, f)
            return {"ok": True, "text": text, "id": f["id"], "runs": listed}
        if body.action == "run":
            run = await runs.start(f["id"], owner, trigger="manual", note=body.note)
            how = ("a rehearsal: nothing outside happens until you approve what it would do"
                   if run["kind"] == "rehearsal" else "it acts directly")
            return {"ok": True, "text": f"Started a run of {f['title']} ({how}). It shows on First Mate.",
                    "run_id": run["id"]}
        if body.action == "pause":
            store.set_state(f["id"], "paused", "owner", body.note or "paused by you, through your agent")
            return {"ok": True, "text": f"Paused {f['title']}. It won't start on its own until you resume it."}
        store.set_state(f["id"], "running", "owner", body.note)
        from captain_claw.flight_deck import first_mate_line
        await first_mate_line.factory_resumed(owner, f["id"])
        return {"ok": True, "text": f"{f['title']} is running again."}
    except FirstMateError as exc:
        return {"ok": False, "why": str(exc)}


# ── the deck's settings (admins) ───────────────────────────────────────

@router.get("/fd/admin/first-mate/settings")
async def get_settings(admin: dict = Depends(require_admin)):
    return {**fms.get_store().settings(), "defaults": dict(fms.DEFAULT_DECK)}


@router.put("/fd/admin/first-mate/settings")
async def put_settings(body: Any = Body(...), admin: dict = Depends(require_admin)):
    try:
        return fms.get_store().set_settings(_object(body))
    except FirstMateError as exc:
        raise _err(exc) from None
