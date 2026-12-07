"""App builds: an agent app made by Code's full pipeline, not by one answer.

"Build it" in the owner's app editor starts a build. Code (``code_routes``)
runs it like any big coding job, in a folder of its own in the owner's
``agent-apps`` Code project: an architect plans, a developer builds, three
reviewers (code, security, QA) read the result, the app check
(``app_check.py``, the project's test command) opens it in a browser, and fix
rounds close what they found. The editor shows the steps and the log while it
runs and takes ``index.html`` when it's done. "Change it" is one more turn in
the same build; a change the router sizes small goes to a developer straight
away, and when the app check then fails a debugger fixes it.

A build runs on the owner's Code models (their tier set), like any Code run,
and its cost is kept with Code's. Builds live in this process: one that a
restart cut off shows as stopped and can be continued.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import app_check, code_git, code_verify
from captain_claw.flight_deck import code_routes as code
from captain_claw.flight_deck.archetypes import merged_archetypes
from captain_claw.flight_deck.auth import get_db
from captain_claw.flight_deck.quality_profile import QualityProfile
from captain_claw.logging import get_logger

log = get_logger(__name__)

PROJECT = "agent-apps"
ENTRY = app_check.ENTRY
BRIEF = "APP.md"
RESULT_FILE = "app_build.json"        # in the session folder: last check + spend
DESCRIPTION_MAX = 4000
MAX_RUNNING = 2                       # builds one owner runs at once
LOG_TAIL = 400
MESSAGE_TEXT_MAX = 8000
LIST_MAX = 20
CHECK_TIMEOUT_S = 180
SLIM_STAGES = ("phase", "action", "narration", "note", "route", "cost")

NO_BUILD = "No such app build"
BUSY = "This build is still running. Wait for it, or stop it."
TOO_MANY = f"You have {MAX_RUNNING} app builds running. Wait for one to finish, or stop one."
NO_DESCRIPTION = "Describe the app first"
TOO_LARGE = "The app is too large to build on"

_RUNNING: dict[str, set[str]] = {}    # owner → their builds running in this process
_STARTING: dict[str, asyncio.Lock] = {}  # owner → one start at a time (the limit holds)


def check_command() -> str:
    """The app check as a shell command (run in the build's folder)."""
    return f"{shlex.quote(sys.executable)} -P -m captain_claw.flight_deck.app_check {ENTRY}"


def brief() -> str:
    return f"""# Building an app for an agent's people

The deliverable is **`{ENTRY}`** at the top of this folder: the whole app in one file. Only that file ships; anything else here is for building and checking it, and stays here.

## Check it

Run this from this folder. It is the build's test command, and the reviews treat a failure as a blocking fault:

    {check_command()}

It reads {ENTRY}, then opens it in a headless browser at phone size under the app frame's own policy, with a stand-in `window.captain` that keeps records in memory: with no records, with sample records (one missing fields, as records from the chat can be), and after filling in the form and pressing its button. It reports a missing or broken manifest, anything the frame blocks, script errors, a field the app didn't declare and a page wider than the phone. Run it after each change and fix every error before you finish; fix the warnings too when you can.

## The rules (the same ones the owner's editor gives)

{apps.GUIDE}
"""


def build_text(description: str, *, changing: bool) -> str:
    """What the build's turn asks Code for."""
    if changing:
        head = (f"Change the app in `{ENTRY}` as asked below. Keep the manifest's table and the names "
                "and types of the fields it has: records people saved already use them (adding "
                "fields is fine).")
    else:
        head = f"Build the app described below, as one file: `{ENTRY}` at the top of this folder."
    return (f"{head} Read `{BRIEF}` first: it has the rules the app must follow (one HTML file, records "
            "only through window.captain, the manifest block, what the app's frame blocks) and the "
            "command that checks the app. The work is done only when that check passes.\n\n"
            f"The app: {description}")


# ── where a build lives ───────────────────────────────────────────────────


def _arm(uid: str) -> str:
    """The owner's ``agent-apps`` project, with the app check as its test gate."""
    project = code._ensure_project(uid, PROJECT)
    data = code._read_project(uid, project)
    current = QualityProfile.from_dict(data.get("quality")).to_dict()
    want = {"test_gate": True, "test_command": check_command()}
    if any(current.get(k) != v for k, v in want.items()):
        data["quality"] = QualityProfile.from_dict({**current, **want}).to_dict()
        code._write_project(uid, project, data)
    return project


def _session(uid: str, build_id: str, ref: str) -> dict:
    """The owner's build ``build_id`` of agent ``ref``; raises :class:`apps.AppError`."""
    if not build_id or not build_id.isalnum() or len(build_id) > 16:
        raise apps.AppError(NO_BUILD, 404)
    try:
        sess = code._sget(uid, PROJECT, build_id)
    except Exception:  # noqa: BLE001 — no project yet, or a bad name
        sess = None
    if not sess or sess.get("app_ref") != ref:
        raise apps.AppError(NO_BUILD, 404)
    return sess


def _where(uid: str, build_id: str) -> tuple[Path, Path, str]:
    _sess, repo, sdir, pkey = code._sctx(uid, PROJECT, build_id)
    return repo, sdir, pkey


def _read_entry(repo: Path) -> str:
    path = repo / ENTRY
    try:
        if path.is_file() and path.stat().st_size <= apps.HTML_MAX:
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return ""


def _result(sdir: Path) -> dict:
    return code._read_json(sdir / RESULT_FILE, {})


def _save_result(sdir: Path, **change: Any) -> None:
    (sdir / RESULT_FILE).write_text(json.dumps({**_result(sdir), **change}, indent=2))


def _spend(cost: dict | None) -> tuple[float, int]:
    """``(usd, tokens)`` of one of Code's run-cost blocks."""
    cost = cost or {}
    t = cost.get("tokens") or {}
    tokens = int(t.get("total_tokens") or 0) or (
        int(t.get("prompt_tokens") or 0) + int(t.get("completion_tokens") or 0))
    return float(cost.get("usd") or 0), tokens


def _add_spend(sdir: Path, pkey: str) -> None:
    """Fold the turn Code just finished into the build's spend."""
    usd, tokens = _spend(code._run_cost(pkey))
    spent = _result(sdir)
    _save_result(sdir, usd=round(float(spent.get("usd") or 0) + usd, 6),
                 tokens=int(spent.get("tokens") or 0) + tokens)


# ── starting and running ──────────────────────────────────────────────────


async def start(user: dict, rec: Any, description: str, html: str = "", build_id: str = "") -> dict:
    """Start a build of agent ``rec``'s app (or one more turn of ``build_id``)."""
    uid = str(user["id"])
    description = str(description or "").strip()[:DESCRIPTION_MAX]
    if not description:
        raise apps.AppError(NO_DESCRIPTION)
    html = str(html or "")
    if len(html.encode("utf-8")) > apps.HTML_MAX:
        raise apps.AppError(TOO_LARGE)
    async with _STARTING.setdefault(uid, asyncio.Lock()):
        return await _start(uid, rec, description, html, build_id)


async def _start(uid: str, rec: Any, description: str, html: str, build_id: str) -> dict:
    running = _RUNNING.setdefault(uid, set())
    if build_id and build_id in running:
        raise apps.AppError(BUSY, 409)
    if len(running) >= MAX_RUNNING:
        raise apps.AppError(TOO_MANY, 429)
    project = _arm(uid)
    if build_id:
        _session(uid, build_id, rec.ref)
        repo, sdir, _pkey = _where(uid, build_id)
        if html.strip() and html != _read_entry(repo):
            (repo / ENTRY).write_text(html, encoding="utf-8")
            await code_git.git_commit(repo, "[owner] the app as the editor has it")
    else:
        folder = await code._ensure_folder(uid, project, f"{rec.slug}-{uuid.uuid4().hex[:6]}")
        repo = code._folder_repo(uid, project, folder)
        (repo / BRIEF).write_text(brief(), encoding="utf-8")
        if html.strip():
            (repo / ENTRY).write_text(html, encoding="utf-8")
        await code_git.git_commit(repo, "[app] the brief" + (" and the app as it is" if html.strip() else ""))
        title = description.splitlines()[0][:70]
        sess = code._ensure_session(uid, project, folder, f"App: {title}", "app",
                                    extra={"app_ref": rec.ref, "app_name": rec.name})
        build_id = sess["id"]
        _repo, sdir, _pkey = _where(uid, build_id)
    changing = (repo / ENTRY).is_file()
    running.add(build_id)
    code._write_state(sdir, {"status": "running"})
    _save_result(sdir, check=None, started=time.time())
    asyncio.create_task(_run(uid, project, build_id, build_text(description, changing=changing),
                             size="" if changing else "big"))
    log.info("An app build started", agent=rec.slug, build=build_id, changing=changing)
    return {"id": build_id}


async def _run(uid: str, project: str, build_id: str, text: str, *, size: str) -> None:
    repo, sdir, pkey = _where(uid, build_id)
    try:
        user = await get_db().get_user_by_id(uid) or {"id": uid}
        req = code._stub_request(uid)
        out = await code.message(code.MessageReq(project=project, session=build_id, text=text, size=size),
                                 req, user)  # type: ignore[arg-type]
        _add_spend(sdir, pkey)
        if out.get("status") == "awaiting_plan":
            await code._approve_and_build(uid, project, build_id, req, user, text, out,
                                          note="✓ Plan approved for the app build — building.")
            _add_spend(sdir, pkey)
        elif (out.get("route") or {}).get("size") == "small" and not code._cancelled(pkey):
            await _debug_if_failing(uid, project, build_id, req, user, text)
    except Exception as exc:  # noqa: BLE001 — the build says so, never a silent stop
        log.warning("An app build failed", build=build_id, error=str(exc))
        code._append_chat(sdir, "assistant", f"⚠️ The build stopped: {exc}", kind="note", ok=False)
    finally:
        try:
            if not code._cancelled(pkey) and (repo / ENTRY).is_file():
                await _final_check(repo, sdir)
        except Exception as exc:  # noqa: BLE001
            log.warning("The app check after a build failed", build=build_id, error=str(exc))
        if code._read_state(sdir).get("status") == "running":
            code._write_state(sdir, {"status": "idle"})
        _RUNNING.get(uid, set()).discard(build_id)


async def _debug_if_failing(uid: str, project: str, build_id: str, req: Any, user: dict, text: str) -> None:
    """After a quick change: when the app check fails, a debugger fixes it (and
    the review loop checks the fix), instead of leaving a broken app."""
    repo, sdir, pkey = _where(uid, build_id)
    result = await code_verify.run_tests(repo, check_command())
    if result.get("ok"):
        return
    db = get_db()
    archetypes = await merged_archetypes(db, uid)
    by_id = {a["id"]: a for a in archetypes}
    tiers_map, env_vars = await code._load_owner_tiers(db, uid)
    seed = (f"The app check fails after the last change. Fix `{ENTRY}` so it passes; run "
            f"`{check_command()}` to see it.\n\n{result.get('output', '')}")
    code._append_chat(sdir, "user", "▶ The app check failed after the change — debugging it.",
                      kind="approval")
    await code._run_build_loop(req, user, pkey, repo, sdir, text, by_id, tiers_map, env_vars,
                               code._load_registry(), seed_fix=seed,
                               quality=code._load_quality(uid, project), seed_fixer="debugger",
                               seed_label="the app check", domain="frontend")
    _add_spend(sdir, pkey)


async def _final_check(repo: Path, sdir: Path) -> None:
    report = await asyncio.wait_for(app_check.check(repo / ENTRY), CHECK_TIMEOUT_S)
    _save_result(sdir, check={**report.as_dict(), "at": time.time()})


async def stop(user: dict, rec: Any, build_id: str) -> dict:
    uid = str(user["id"])
    _session(uid, build_id, rec.ref)
    if build_id not in _RUNNING.get(uid, set()):
        return {"stopping": False}
    await code.stop_run(PROJECT, build_id, user=user)
    return {"stopping": True}


# ── what the editor shows ─────────────────────────────────────────────────


def _slim(e: dict) -> dict | None:
    stage = e.get("stage")
    if stage not in SLIM_STAGES:
        return None
    out = {"ts": e.get("ts"), "stage": stage, "message": str(e.get("message") or "")[:600]}
    if e.get("agent"):
        out["agent"] = e["agent"]
    if e.get("tool"):
        out["tool"] = e["tool"]
    return out


def build_log(sdir: Path, pkey: str) -> list[dict]:
    """Everything the build's turns did: the finished turns' traces, then the
    running one's events."""
    out = [s for e in code._read_trace(sdir) if e.get("type") == "event" and (s := _slim(e))]
    live = code._PROGRESS.get(pkey)
    if live and live.get("active"):
        out += [s for e in list(live.get("events") or []) if (s := _slim(e))]
    return out


def _messages(sdir: Path) -> list[dict]:
    out = []
    for m in code._read_chat(sdir):
        item = {"role": m.get("role"), "kind": m.get("kind") or "", "ts": m.get("ts"),
                "text": str(m.get("text") or "")[:MESSAGE_TEXT_MAX]}
        for key in ("archetype", "ok", "round", "size"):
            if key in m:
                item[key] = m[key]
        out.append(item)
    return out


def _state(uid: str, build_id: str, sdir: Path) -> str:
    if build_id in _RUNNING.get(uid, set()):
        return "running"
    # "running" on disk with nothing running here: a restart cut it off.
    return "stopped" if code._read_state(sdir).get("status") == "running" else "done"


def status(user: dict, rec: Any, build_id: str) -> dict:
    uid = str(user["id"])
    sess = _session(uid, build_id, rec.ref)
    repo, sdir, pkey = _where(uid, build_id)
    state = _state(uid, build_id, sdir)
    events = build_log(sdir, pkey)
    phase = next((e["message"] for e in reversed(events) if e["stage"] == "phase"), "")
    result = _result(sdir)
    usd, tokens = float(result.get("usd") or 0), int(result.get("tokens") or 0)
    if state == "running":
        live_usd, live_tokens = _spend(code._run_cost(pkey))
        usd, tokens = usd + live_usd, tokens + live_tokens
    out = {"id": build_id, "title": sess.get("title") or "", "created": sess.get("created"),
           "started": result.get("started"), "status": state, "phase": phase,
           "log": events[-LOG_TAIL:], "log_total": len(events), "messages": _messages(sdir),
           "usd": round(usd, 4), "tokens": tokens, "project": PROJECT,
           "check": result.get("check") if state != "running" else None}
    if state != "running":
        html = _read_entry(repo)
        out["html"] = html
        out["manifest"] = apps.read_manifest(html) if html else {}
    return out


def recent(user: dict, rec: Any) -> list[dict]:
    """The agent's latest builds, newest first."""
    uid = str(user["id"])
    try:
        sessions = code._read_sessions(uid, PROJECT)
    except Exception:  # noqa: BLE001 — no project yet
        return []
    mine = [s for s in sessions if s.get("app_ref") == rec.ref]
    mine.sort(key=lambda s: float(s.get("created") or 0), reverse=True)
    out = []
    for s in mine[:LIST_MAX]:
        _repo, sdir, _pkey = _where(uid, s["id"])
        out.append({"id": s["id"], "title": s.get("title") or "", "created": s.get("created"),
                    "status": _state(uid, s["id"], sdir)})
    return out
