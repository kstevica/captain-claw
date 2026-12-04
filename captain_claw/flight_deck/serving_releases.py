"""Releases on a serving deck: install one, point the agent at it, roll back
(P7 of docs/serving-closed-agents-plan.md, §6.11).

A release is a ``.captain`` bundle exported on the dev deck (agent_bundle/)
with who the agent is, its onboarding and what it learned — no
conversations, files, data tables, schedules or keys — signed by that deck.
On a serving deck an admin:

    GET    /fd/serving/releases                       each agent's versions, which is current, the history
    POST   /fd/serving/releases                       install one (multipart: file, agent, and optionally
                                                      serving, expect_sha256, make_current)
    POST   /fd/serving/releases/{agent}/current       point the agent at a version: promote, or roll back
    DELETE /fd/serving/releases/{agent}/{version}     remove a version no process runs

**Installing** checks the file (agent_bundle/archive.py: paths, sizes, every
part's sha256), its signature — this deck's or a deck its admin trusts
(``/fd/agent-bundle/signing``), nothing else — and what it carries, then
builds the template a user's process reads (captain_claw/serving.py) in
``templates/<agent>/<version>/``:

    config.yaml                          its model and tools, and the serving profile
    .captain-claw/personality.md …       who it is (personality, how it thinks, eco mode…)
    .captain-claw/fleet_instructions.md  the instructions its manager gave it
    .captain-claw/lessons.json, skills/  its onboarding
    .captain-claw/reflections/           its latest reflection
    .captain-claw/insights.db            what it learned — never about people, their
                                         preferences, projects or deadlines
    .captain-claw/sessions.db            its playbooks, nothing else
    workspace/knowledge/                 its documents

Nothing else in the file lands. The serving profile (``serving`` in the
config: tools, scopes, lesson proposals) is given with the install, else the
current version's is kept.

**The version** is ``r`` + 10 digits of the file's sha256 + ``-`` + 6 of the
profile's: the same file with the same profile is the same version on
staging and on prod, and ``expect_sha256`` makes sure prod installs the very
file staging checked. A new profile is a new version.

**Pointing** the agent at a version writes ``templates/<agent>/current``. A
user moves to it when their process next starts: one asleep when it wakes,
one running at its first quiet moment (agent_idle). Rolling back is pointing
back. A release made on a newer Captain than this deck runs is refused:
Captain updates come first, on the same staging-then-prod path.

What each version is, and who pointed the agent where, is kept in
``templates/<agent>/releases.json``, outside every version (a user's process
reads only its own version and the lessons folder).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from captain_claw.flight_deck import serving_deck
from captain_claw.flight_deck.agent_bundle import archive, catalog, review, signing, stores
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/fd/serving/releases", tags=["serving-releases"])

# What a release may carry: who the agent is, its onboarding, what it learned.
RELEASE_CATEGORIES = frozenset({"identity", "onboarding", "memory"})
# What it learned that every user may get: never about people, their
# preferences, projects or deadlines (those were the dev deck's own).
TEMPLATE_INSIGHTS = frozenset({"fact", "workflow", "decision", "reference", "feedback"})
# Where each part of a bundle lands in a template; any other part doesn't.
PLACES = {
    "personality": ".captain-claw/personality.md",
    "cognitive_mode": ".captain-claw/cognitive_mode.txt",
    "mrav_mode": ".captain-claw/mrav_mode.txt",
    "nano_mode": ".captain-claw/nano_mode.txt",
    "lessons": ".captain-claw/lessons.json",
    "skills": ".captain-claw/skills",
    "legacy_skills": ".captain-claw/skills",
    "reflections": ".captain-claw/reflections",
    "knowledge": "workspace/knowledge",
}
STORES = {"insights": ".captain-claw/insights.db", "sessions": ".captain-claw/sessions.db"}
_MODEL_FIELDS = ("provider", "model", "temperature", "max_tokens", "base_url", "vision")
PROFILE_MAX = 16 << 10
HISTORY_MAX = 50
_SHA = re.compile(r"^[0-9a-f]{64}$")
_locks: dict[str, asyncio.Lock] = {}


class ReleaseError(ValueError):
    """A release this deck won't take; the message is for the admin, the
    status for the answer (403: who signed it)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _srv():
    from captain_claw.flight_deck import server

    return server


def _lock(agent: str) -> asyncio.Lock:
    return _locks.setdefault(agent, asyncio.Lock())


def _serving_only() -> None:
    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)


async def _admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin" or serving_deck.is_serving_user(user):
        raise HTTPException(403, "Only an admin installs and promotes releases.")
    return user


def deck_version() -> str:
    from captain_claw.flight_deck.agent_bundle.export import _version

    return _version()


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", str(version or ""))[:4])


def newer(made_on: str, runs: str) -> bool:
    """Whether a release made on Captain *made_on* needs a newer one than *runs*."""
    if not _version_key(made_on) or not _version_key(runs):
        return False
    return _version_key(made_on) > _version_key(runs)


def profile_hash(profile: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(profile, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def version_for(sha256: str, profile: dict[str, Any]) -> str:
    """The version a file with *profile* installs as, the same on every deck."""
    return f"r{sha256[:10]}-{profile_hash(profile)[:6]}"


def serving_profile(raw: str, carried: dict[str, Any]) -> dict[str, Any]:
    """The serving profile given with an install (JSON), else *carried*."""
    if not str(raw or "").strip():
        return dict(carried)
    if len(raw) > PROFILE_MAX:
        raise ReleaseError("The serving profile is too big.")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ReleaseError("The serving profile isn't JSON.") from exc
    if not isinstance(data, dict):
        raise ReleaseError("The serving profile is an object, such as {\"tools\": [\"web_search\"]}.")
    tools = data.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, str) for t in tools)):
        raise ReleaseError("The serving profile's tools are a list of tool names.")
    return data


def check_release(manifest: dict[str, Any], judged: dict[str, Any]) -> None:
    """Refuse a file that isn't a release this deck takes: not signed by this
    deck or one its admin trusts, carrying keys, or carrying more than who
    the agent is, its onboarding and what it learned."""
    if judged.get("state") == "invalid":
        raise ReleaseError("The file was changed after it was signed.", 403)
    if judged.get("state") != "valid":
        raise ReleaseError("A release must be signed by the deck it was made on; this file isn't signed.", 403)
    if not judged.get("trusted"):
        raise ReleaseError(f"A release must come from a deck this deck's admin trusts; this one is signed by "
                           f"{judged.get('fingerprint') or 'an unknown key'}. Add it to the trusted decks on "
                           "the Releases page (/fd/agent-bundle/signing).",
                           403)
    if manifest.get("secrets"):
        raise ReleaseError("A release carries no keys; this file is a sealed backup.")
    more = sorted(set(manifest.get("categories") or []) - RELEASE_CATEGORIES)
    if more:
        raise ReleaseError("A release carries who the agent is, its onboarding and what it learned, nothing "
                           f"else; this file also carries {', '.join(more)}. Export it again without those.")


def _plain(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) and not isinstance(value, bytes)


def template_config(agent: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """The template's config.yaml: the model (never a key), tools, context
    window and runtime from the bundle's ``fd/agent.json``, and *profile*."""
    settings = agent.get("settings") if isinstance(agent.get("settings"), dict) else {}
    model = {k: settings[k] for k in _MODEL_FIELDS if k in settings and _plain(settings[k])}
    if not str(model.get("provider") or "").strip() or not str(model.get("model") or "").strip():
        raise ReleaseError("The release names no model.")
    cfg: dict[str, Any] = {"model": model}
    try:
        context = int(settings.get("max_context") or 0)
    except (TypeError, ValueError):
        context = 0
    if context > 0:
        cfg["context"] = {"max_tokens": context}
    tools = settings.get("tools")
    if isinstance(tools, list):
        cfg["tools"] = {"enabled": [str(t) for t in tools if _plain(t)]}
    if settings.get("runtime") == "mrav":
        cfg["mrav"] = {"enabled": True}
    cfg["serving"] = profile
    return cfg


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def build_template(bundle: archive.Bundle, dest: Path, profile: dict[str, Any]) -> dict[str, Any]:
    """Build the template from *bundle* in *dest* (a new folder): only the
    parts :data:`PLACES` and :data:`STORES` name. What it holds, by kind."""
    dest.mkdir(parents=True)
    agent = bundle.read_json("fd/agent.json", {})
    if not isinstance(agent, dict):
        raise ReleaseError("The release has no agent in it.")
    (dest / ".captain-claw").mkdir()
    (dest / "config.yaml").write_text(
        yaml.safe_dump(template_config(agent, profile), sort_keys=False, allow_unicode=True), encoding="utf-8")
    got: dict[str, int] = {}
    later: list[tuple[str, Path]] = []        # older skills folder: only what the skills don't have
    reflections: list[tuple[str, str]] = []   # (file name, entry): the newest goes in
    for name in sorted(bundle.names("agent/")):
        rel = name[len("agent/"):]
        part = catalog.part_for_path(rel)
        if part is None or part.key not in PLACES:
            continue
        inner = rel[len(part.path):].lstrip("/")
        if part.key == "reflections":
            if inner.endswith(".md") and "/" not in inner:
                reflections.append((inner, name))
            continue
        target = dest / PLACES[part.key] / inner if inner else dest / PLACES[part.key]
        if not _inside(target, dest):
            continue
        if part.key == "legacy_skills":
            later.append((name, target))
            continue
        bundle.extract(name, target)
        got[part.key] = got.get(part.key, 0) + 1
    for name, target in later:
        if not target.exists():
            bundle.extract(name, target)
            got["skills"] = got.get("skills", 0) + 1
    if reflections:
        newest, name = max(reflections)
        bundle.extract(name, dest / PLACES["reflections"] / newest)
        got["reflections"] = 1
    hc = dest / ".captain-claw"
    mode = str(agent.get("cognitive_mode") or "").strip()[:40]
    if mode and not (hc / "cognitive_mode.txt").exists():
        (hc / "cognitive_mode.txt").write_text(mode, encoding="utf-8")
    eco = str(agent.get("eco_mode") or "").strip()[:10]
    if eco:
        (hc / "eco_mode.txt").write_text(eco, encoding="utf-8")
    from captain_claw import serving as agent_serving

    instructions = str(agent.get("fleet_instructions") or "").strip()[:agent_serving.INSTRUCTIONS_MAX]
    if instructions:
        (hc / agent_serving.INSTRUCTIONS_FILE).write_text(instructions + "\n", encoding="utf-8")
        got["instructions"] = 1
    work = dest / ".stores"
    try:
        for key, place in STORES.items():
            name = f"stores/{key}.db"
            if not bundle.has(name):
                continue
            db = work / f"{key}.db"
            bundle.extract(name, db)
            try:
                stores.check(db)
            except stores.StoreError as exc:
                raise ReleaseError(str(exc)) from exc
            if key == "insights":
                kept = review.filter_insights(db, categories=set(TEMPLATE_INSIGHTS), exclude=set())
                stores.keep_only(db, set(stores.tables(db)))   # vacuumed: nothing dropped stays
            else:
                stores.keep_only(db, {"playbooks"})
                kept = stores.counts(db).get("playbooks", 0)
            if kept:
                db.replace(dest / place)
                got["insights" if key == "insights" else "playbooks"] = kept
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return got


# ── What is installed ────────────────────────────────────────────────


def _records(agent: str) -> dict[str, Any]:
    try:
        data = json.loads(serving_deck.releases_file(_srv().DATA_DIR, agent).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    versions = data.get("versions") if isinstance(data.get("versions"), dict) else {}
    history = data.get("history") if isinstance(data.get("history"), list) else []
    return {"versions": versions, "history": history}


def _save_records(agent: str, data: dict[str, Any]) -> None:
    path = serving_deck.releases_file(_srv().DATA_DIR, agent)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _current(agent: str) -> str:
    found = serving_deck.current_template(_srv().DATA_DIR, agent)
    return found[0] if found is not None else ""


def _users(agent: str) -> dict[str, dict[str, int]]:
    """version → how many users' processes are recorded on it, and how many run."""
    srv = _srv()
    out: dict[str, dict[str, int]] = {}
    for slug, entry in srv._load_process_registry().items():
        if not serving_deck.is_serving_entry(entry):
            continue
        name, _, version = str(entry.get("template") or "").partition("@")
        if name != agent:
            continue
        row = out.setdefault(version, {"users": 0, "running": 0})
        row["users"] += 1
        if srv._process_is_alive(slug):
            row["running"] += 1
    return out


def _agents() -> list[str]:
    root = serving_deck.templates_dir(_srv().DATA_DIR)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and serving_deck.valid_agent(p.name))


def overview_of(agent: str) -> dict[str, Any]:
    records, users, current = _records(agent), _users(agent), _current(agent)
    rows = []
    for version in serving_deck.versions(_srv().DATA_DIR, agent):
        record = records["versions"].get(version) if isinstance(records["versions"].get(version), dict) else {}
        counts = users.get(version, {"users": 0, "running": 0})
        rows.append({"version": version, "current": version == current, **counts,
                     "sha256": str(record.get("sha256") or ""), "package": record.get("package"),
                     "captain_version": str(record.get("captain_version") or ""),
                     "made": record.get("made"), "signed_by": record.get("signed_by"),
                     "installed_at": record.get("installed_at"), "serving": record.get("serving"),
                     "contents": record.get("contents")})
    rows.sort(key=lambda r: (float(r.get("installed_at") or 0), r["version"]), reverse=True)
    return {"agent": agent, "current": current, "versions": rows, "history": records["history"][-20:][::-1]}


async def _names(ids: set[str]) -> dict[str, str]:
    """Each admin's name (else email) by id, for the history; an account
    removed since has none."""
    from captain_claw.flight_deck.auth import get_db

    out: dict[str, str] = {}
    try:
        db = get_db()
        for uid in sorted(i for i in ids if i):
            row = await db.get_user_by_id(uid)
            if row:
                out[uid] = str(row.get("display_name") or row.get("email") or "")
    except Exception:  # no names: still the history, by id
        log.debug("serving releases: no names for the history", exc_info=True)
    return out


@router.get("")
async def overview(user: dict = Depends(_admin)) -> dict:
    """Each agent's versions (newest first), which one is current, and the
    pointer's history (with who: ``by_name``); the Captain version this deck runs."""
    _serving_only()
    agents = await asyncio.to_thread(lambda: [overview_of(a) for a in _agents()])
    names = await _names({str(h.get("by") or "") for a in agents for h in a["history"]})
    for a in agents:
        for h in a["history"]:
            h["by_name"] = names.get(str(h.get("by") or ""), "")
    return {"agents": agents, "deck": {"captain_version": deck_version(),
                                       "fingerprint": await asyncio.to_thread(signing.own_fingerprint)}}


# ── Installing ───────────────────────────────────────────────────────


def _uploads() -> Path:
    return _srv().DATA_DIR / "serving-releases" / "uploads"


@router.post("")
async def install(file: UploadFile = File(...), agent: str = Form(...), serving: str = Form(""),
                  expect_sha256: str = Form(""), make_current: bool = Form(False),
                  user: dict = Depends(_admin)) -> dict:
    """Install a release as a version of *agent* (made when it is new here).
    The same file with the same profile again changes nothing."""
    _serving_only()
    agent = str(agent or "").strip()
    if not serving_deck.valid_agent(agent):
        raise HTTPException(400, "An agent's name is lowercase letters, digits and dashes.")
    expect = str(expect_sha256 or "").strip().lower()
    if expect and not _SHA.match(expect):
        raise HTTPException(400, "expect_sha256 is the file's sha256: 64 hex digits.")
    uploads = _uploads()
    await asyncio.to_thread(archive.sweep, uploads, 86400)
    upload = uploads / f"{secrets.token_hex(8)}{archive.EXTENSION}"
    try:
        try:
            await asyncio.to_thread(archive.save_stream, file.file, upload)
            sha = await asyncio.to_thread(archive.sha256_file, upload)
            if expect and expect != sha:
                raise HTTPException(409, f"This isn't the file expected: its sha256 is {sha}.")
            bundle = await asyncio.to_thread(archive.open_bundle, upload)
        except archive.BundleError as exc:
            raise HTTPException(400, str(exc)) from exc
        judged = await signing.judge(signing.verify(bundle.manifest_bytes, bundle.signature))
        try:
            check_release(bundle.manifest, judged)
        except ReleaseError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        async with _lock(agent):
            out = await asyncio.to_thread(_install, agent, bundle, sha, judged, serving, str(user.get("id") or ""))
            if make_current:
                try:
                    out["pointed"] = await asyncio.to_thread(_point, agent, out["version"],
                                                             str(user.get("id") or ""))
                except HTTPException as exc:   # installed all the same; not current
                    out["pointed"] = {"changed": False, "error": exc.detail}
        return out
    finally:
        upload.unlink(missing_ok=True)


def _install(agent: str, bundle: archive.Bundle, sha: str, judged: dict[str, Any], raw_profile: str,
             by: str) -> dict[str, Any]:
    data_dir = _srv().DATA_DIR
    found = serving_deck.current_template(data_dir, agent)
    carried = serving_deck.template_serving(found[1] if found is not None else None)
    try:
        profile = serving_profile(raw_profile, carried)
    except ReleaseError as exc:
        raise HTTPException(400, str(exc)) from exc
    version = version_for(sha, profile)
    root = serving_deck.templates_dir(data_dir) / agent
    folder = root / version
    records = _records(agent)
    if folder.is_dir():
        known = records["versions"].get(version) if isinstance(records["versions"].get(version), dict) else {}
        if known.get("sha256") != sha:
            raise HTTPException(409, f"{version} is already here, made from another file.")
        return {"agent": agent, "version": version, "sha256": sha, "installed": False}
    root.mkdir(parents=True, exist_ok=True)
    building = root / f".incoming-{secrets.token_hex(6)}"
    try:
        try:
            contents = build_template(bundle, building, profile)
        except (ReleaseError, archive.BundleError) as exc:
            raise HTTPException(400, str(exc)) from exc
        os.rename(building, folder)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    from captain_claw.flight_deck.agent_bundle import provenance

    manifest = bundle.manifest
    record = {
        "sha256": sha,
        "package": provenance.bundle_package(manifest),
        "captain_version": str(manifest.get("captain_version") or "")[:40],
        "made": manifest.get("made"),
        "source": str(((manifest.get("agent") or {}) if isinstance(manifest.get("agent"), dict) else {})
                      .get("name") or "")[:120],
        "signed_by": {"deck": str(judged.get("deck") or "")[:120], "fingerprint": judged.get("fingerprint", ""),
                      "own": bool(judged.get("own"))},
        "serving": profile,
        "contents": contents,
        "installed_at": time.time(),
        "installed_by": by,
    }
    records["versions"][version] = record
    _save_records(agent, records)
    log.info("serving releases: installed", agent=agent, version=version, sha256=sha[:12])
    return {"agent": agent, "version": version, "sha256": sha, "installed": True, "contents": contents}


# ── Pointing the agent at a version ──────────────────────────────────


class PointBody(BaseModel):
    version: str = Field(..., max_length=64)


def _point(agent: str, version: str, by: str) -> dict[str, Any]:
    data_dir = _srv().DATA_DIR
    if not serving_deck.valid_version(version) or version not in serving_deck.versions(data_dir, agent):
        raise HTTPException(404, f"{agent} has no version {version[:64]} here.")
    records = _records(agent)
    record = records["versions"].get(version) if isinstance(records["versions"].get(version), dict) else {}
    made_on, runs = str(record.get("captain_version") or ""), deck_version()
    if newer(made_on, runs):
        raise HTTPException(409, f"{version} was made on Captain {made_on}; this deck runs {runs}. "
                                 "Update the deck first.")
    previous = _current(agent)
    users = _users(agent)
    behind = {"running": sum(c["running"] for v, c in users.items() if v != version),
              "not_running": sum(c["users"] - c["running"] for v, c in users.items() if v != version)}
    if previous == version:
        return {"agent": agent, "current": version, "previous": previous, "changed": False, **behind}
    serving_deck.write_current(data_dir, agent, version)
    records["history"] = [*records["history"], {"at": time.time(), "by": by, "from": previous, "to": version}][
        -HISTORY_MAX:]
    _save_records(agent, records)
    log.info("serving releases: pointed", agent=agent, version=version, previous=previous)
    return {"agent": agent, "current": version, "previous": previous, "changed": True, **behind}


@router.post("/{agent}/current")
async def point(agent: str, body: PointBody, user: dict = Depends(_admin)) -> dict:
    """Make *version* the one every user of the agent runs — a promotion,
    or a rollback. Users move as their process next starts: ``running`` of
    them at their first quiet moment, ``not_running`` when they wake."""
    _serving_only()
    if not serving_deck.valid_agent(agent):
        raise HTTPException(404, "No such agent here.")
    async with _lock(agent):
        return await asyncio.to_thread(_point, agent, body.version.strip(), str(user.get("id") or ""))


# ── Removing a version ───────────────────────────────────────────────


def _remove(agent: str, version: str) -> dict[str, Any]:
    srv = _srv()
    data_dir = srv.DATA_DIR
    if not serving_deck.valid_version(version) or version not in serving_deck.versions(data_dir, agent):
        raise HTTPException(404, f"{agent} has no version {version[:64]} here.")
    current = _current(agent)
    if version == current:
        raise HTTPException(409, f"{version} is the current version; point the agent at another first.")
    if not current:
        raise HTTPException(409, f"{agent} has no current version to move its users to.")
    tag = f"{agent}@{version}"
    registry = srv._load_process_registry()
    on_it = [slug for slug, e in registry.items() if serving_deck.is_serving_entry(e) and e.get("template") == tag]
    running = [slug for slug in on_it if srv._process_is_alive(slug)]
    if running:
        raise HTTPException(409, f"{len(running)} user(s) still run {version}; they move to {current} at their "
                                 "first quiet moment.")
    # Asleep or stopped: they'd move as they start anyway; recorded on the current one now.
    for slug in on_it:
        registry[slug]["template"] = f"{agent}@{current}"
    if on_it:
        srv._save_process_registry(registry)
    shutil.rmtree(serving_deck.templates_dir(data_dir) / agent / version)
    records = _records(agent)
    records["versions"].pop(version, None)
    _save_records(agent, records)
    log.info("serving releases: removed", agent=agent, version=version, moved=len(on_it))
    return {"agent": agent, "removed": version, "moved": len(on_it)}


@router.delete("/{agent}/{version}")
async def remove(agent: str, version: str, user: dict = Depends(_admin)) -> dict:
    """Remove a version no process runs (never the current one). Users
    recorded on it and not running are moved to the current one."""
    _serving_only()
    if not serving_deck.valid_agent(agent):
        raise HTTPException(404, "No such agent here.")
    async with _lock(agent):
        return await asyncio.to_thread(_remove, agent, version)
