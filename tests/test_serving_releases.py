"""Releases on a serving deck (P7 of docs/serving-closed-agents-plan.md):
a signed bundle from the dev deck installed as a template version, the agent
pointed at it (and back), users moving to it as their process next starts,
and the manager's instructions travelling in the template."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import types
import zipfile
from pathlib import Path

import httpx
import pytest
import yaml

from captain_claw import serving
from captain_claw.flight_deck import agent_idle, serving_deck
from captain_claw.flight_deck import serving_releases as sr
from captain_claw.flight_deck.agent_bundle import archive, export, signing

APP = "https://fd.test"
HC = "data/home-config-parent/.captain-claw"
INSTRUCTIONS = "Answer the shop's customers politely, in two lines at most."


# ── A release, made the way the dev deck makes one ──────────────────


@contextlib.contextmanager
def _deck_key(path: Path):
    """Sign as the deck whose key is at *path*."""
    before = signing._key_path
    signing._key_path = lambda: path
    try:
        yield
    finally:
        signing._key_path = before


def _dev_agent(root: Path) -> Path:
    """A dev deck's agent folder, at the paths agents keep their parts."""
    files = {
        f"{HC}/personality.md": "You are the shop's helper.",
        f"{HC}/cognitive_mode.txt": "neutra",
        f"{HC}/lessons.json": json.dumps({"lessons": [{"id": "l1", "kind": "fact", "text": "Refunds take 30 days."}]}),
        f"{HC}/skills/refunds/SKILL.md": "the refunds skill",
        "data/skills/refunds/SKILL.md": "an older refunds skill",
        "data/skills/returns/SKILL.md": "the returns skill",
        f"{HC}/reflections/2026-11-01.md": "an older reflection",
        f"{HC}/reflections/2026-11-20.md": "the newest reflection",
        f"{HC}/reflections/imported/x/2026-12-01.md": "an imported one",
        "data/workspace/knowledge/handbook.md": "# Handbook\n\nReturns within 30 days.",
        "data/workspace/notes.txt": "the trainer's own notes",
        ".owner-setup.json": "{}",
        "practice.json": "{}",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    with contextlib.closing(sqlite3.connect(root / HC / "insights.db")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE insights (id TEXT PRIMARY KEY, category TEXT, content TEXT)")
        db.execute("CREATE TABLE insights_pending (id TEXT, content TEXT)")
        db.executemany("INSERT INTO insights VALUES (?, ?, ?)", [
            ("i1", "fact", "The shop opens at 9."), ("i2", "workflow", "Check the order before a refund."),
            ("i3", "contact", "A colleague of the trainer handles invoices."),
            ("i4", "preference", "The trainer likes short answers."), ("i5", None, "Parcels ship on weekdays."),
            ("i6", "deadline", "The trainer's report is due Friday.")])
        db.execute("INSERT INTO insights_pending VALUES ('p1', 'waiting for review')")
        db.commit()
    (root / "data/sessions").mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(root / "data/sessions/sessions.db")) as db:
        db.execute("CREATE TABLE sessions (id TEXT, title TEXT)")
        db.execute("CREATE TABLE playbooks (id INTEGER PRIMARY KEY, name TEXT, steps TEXT)")
        db.execute("CREATE TABLE scripts (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("CREATE TABLE contacts (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("INSERT INTO sessions VALUES ('s1', 'A chat with the trainer')")
        db.execute("INSERT INTO playbooks (name, steps) VALUES ('refund', 'check, then refund')")
        db.execute("INSERT INTO scripts (name) VALUES ('cleanup')")
        db.execute("INSERT INTO contacts (name) VALUES ('Someone the trainer knows')")
        db.commit()
    return root


def _release(tmp: Path, name: str = "r1", *, key: Path | None = None, unsigned: bool = False,
             categories=("identity", "onboarding", "memory"), sealed: bool = False, captain: str = "1.2.0",
             instructions: str = INSTRUCTIONS, model: str = "claude-haiku-5-5") -> Path:
    """A release bundle: the agent's parts staged by the exporter, its
    agent.json and manifest, signed by the deck whose key is *key*."""
    agent_dir = tmp / "dev" / "helper-dev"
    if not agent_dir.is_dir():
        _dev_agent(agent_dir)
    staging = tmp / f"staging-{name}"
    staged = export.stage(agent_dir, staging, set(categories), workspace_moved=False)
    (staging / "fd").mkdir(parents=True, exist_ok=True)
    (staging / "fd" / "agent.json").write_text(json.dumps({
        "name": "Helper", "slug": "helper-dev", "description": "",
        "settings": {"provider": "anthropic", "model": model, "temperature": 0.2, "max_context": 100000,
                     "tools": ["web_search", "knowledge"],
                     "allowed": [{"provider": "openai", "model": "other"}]},
        "cognitive_mode": "neutra", "eco_mode": "on", "fleet_instructions": instructions}), encoding="utf-8")
    manifest = {"format": archive.FORMAT, "format_version": archive.FORMAT_VERSION, "made": 1.0e9,
                "captain_version": captain, "made_by": "someone", "preset": "template",
                "categories": sorted(categories), "agent": {"name": "Helper", "slug": "helper-dev"},
                "parts": staged["parts"], "secrets": sealed,
                "package": {"id": "0123456789abcdef", "name": "Helper", "version": 2}}
    out = tmp / f"{name}.captain"
    with _deck_key(key or tmp / "dev-key" / "key"):
        archive.write(staging, manifest, out, None if unsigned else (lambda raw: signing.sign(raw, "Dev deck")))
    return out


def _fingerprint(key: Path) -> str:
    with _deck_key(key):
        return signing.own_fingerprint()


# ── The serving deck ─────────────────────────────────────────────────


async def _add_user(db, uid: str, role: str = "user") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')", (uid, f"{uid}@x.co", uid, role))
    await db._db.commit()


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A serving deck: admin "adm", manager "mgr"; agent "helper" with a
    hand-placed v1 as current; its own signing key; Captain 1.2.0."""
    from captain_claw.flight_deck import agent_secret, rate_limiter, server
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    await _add_user(db, "adm", role="admin")
    await _add_user(db, "mgr")
    data = tmp_path / "fd-data"
    v1 = data / "templates" / "helper" / "v1"
    (v1 / ".captain-claw").mkdir(parents=True)
    (v1 / "config.yaml").write_text(yaml.dump({"model": {"provider": "anthropic", "model": "claude-haiku-5-5"},
                                               "serving": {"tools": ["web_search"], "lesson_proposals": True}}))
    (data / "templates" / "helper" / "current").write_text("v1\n")
    # What its users taught it (P6), beside the versions: never one.
    (data / "templates" / "helper" / "lessons").mkdir()
    (data / "templates" / "helper" / "lessons" / "lessons.json").write_text('{"lessons": []}')
    # A folder elsewhere, with a config, linked in: never one either.
    (tmp_path / "elsewhere" / ".captain-claw").mkdir(parents=True)
    (tmp_path / "elsewhere" / "config.yaml").write_text("model: {provider: anthropic, model: m}\n")
    (data / "templates" / "helper" / "linked").symlink_to(tmp_path / "elsewhere")
    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.setenv("FD_SERVING_SANDBOX", "off")
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(signing, "_key_path", lambda: tmp_path / "deck-key" / "key")
    monkeypatch.setattr(sr, "_locks", {})
    monkeypatch.setattr(sr, "deck_version", lambda: "1.2.0")
    agent_secret.reset_cache_for_tests()
    running: set[str] = set()
    monkeypatch.setattr(server, "_process_is_alive", lambda slug: slug in running)
    started: dict = {}

    class FakeProc:
        pid = 99_999_999

        def poll(self):
            return None

    def popen(argv, *, cwd, env, **_kw):
        started.update(argv=argv, cwd=cwd, env=env)
        return FakeProc()

    monkeypatch.setattr(server.subprocess, "Popen", popen)
    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "/opt/cc/bin/captain-claw-web")
    users = {}
    for key in ("k1", "k2", "k3"):
        home = serving_deck.home_for(data, "helper", key)
        serving_deck.make_home(home)
        users[key] = await server.register_serving_process(key=key, agent="helper", version="v1",
                                                           user_id=f"user-{key}", manager_id="mgr", home=home)
    try:
        yield types.SimpleNamespace(db=db, data=data, root=data / "templates" / "helper", users=users,
                                    running=running, started=started, tmp=tmp_path)
    finally:
        await db.close()
        fd_auth._db = prev
        agent_secret.reset_cache_for_tests()


def _client() -> httpx.AsyncClient:
    from captain_claw.flight_deck import server

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)),
                             base_url=APP)


def _as(uid: str) -> dict:
    from captain_claw.flight_deck.auth import create_access_token

    return {"Authorization": f"Bearer {create_access_token(uid)}"}


async def _install(c, path: Path, uid: str = "adm", **form) -> httpx.Response:
    data = {"agent": "helper", **{k: str(v) for k, v in form.items()}}
    return await c.post("/fd/serving/releases", headers=_as(uid), data=data,
                        files={"file": (path.name, path.read_bytes(), "application/octet-stream")})


async def _trust_dev(deck) -> None:
    await signing.save_trust([{"fingerprint": _fingerprint(deck.tmp / "dev-key" / "key"), "label": "Dev"}], False)


def _db_rows(path: Path, sql: str) -> list:
    with contextlib.closing(sqlite3.connect(serving.read_only_uri(path), uri=True)) as db:
        return db.execute(sql).fetchall()


# ── Installing ───────────────────────────────────────────────────────


async def test_a_trusted_release_becomes_a_template_of_only_what_a_template_holds(deck):
    await _trust_dev(deck)
    bundle = _release(deck.tmp)
    async with _client() as c:
        r = await _install(c, bundle)
    assert r.status_code == 200, r.text
    got = r.json()
    version, sha = got["version"], archive.sha256_file(bundle)
    assert got["installed"] and got["sha256"] == sha and version.startswith("r" + sha[:10] + "-")
    folder = deck.root / version
    # Not current until someone says so; the users stay where they are.
    assert serving_deck.current_template(deck.data, "helper")[0] == "v1"

    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    assert cfg["model"] == {"provider": "anthropic", "model": "claude-haiku-5-5", "temperature": 0.2}
    assert cfg["context"] == {"max_tokens": 100000} and cfg["tools"] == {"enabled": ["web_search", "knowledge"]}
    # No profile given: the current version's is kept.
    assert cfg["serving"] == {"tools": ["web_search"], "lesson_proposals": True}
    hc = folder / ".captain-claw"
    assert (hc / "personality.md").read_text() == "You are the shop's helper."
    assert (hc / "fleet_instructions.md").read_text().strip() == INSTRUCTIONS
    assert (hc / "eco_mode.txt").read_text() == "on" and (hc / "cognitive_mode.txt").read_text() == "neutra"
    assert json.loads((hc / "lessons.json").read_text())["lessons"][0]["text"] == "Refunds take 30 days."
    assert (hc / "skills/refunds/SKILL.md").read_text() == "the refunds skill"     # the newer folder wins
    assert (hc / "skills/returns/SKILL.md").read_text() == "the returns skill"
    assert [p.name for p in (hc / "reflections").iterdir()] == ["2026-11-20.md"]  # only the newest
    assert (folder / "workspace/knowledge/handbook.md").is_file()
    everything = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert not any("notes.txt" in p or "owner-setup" in p or "practice" in p or p.endswith(("-wal", "-shm"))
                   for p in everything)
    # What it learned, never about people; playbooks, nothing else of sessions.db.
    assert sorted(_db_rows(hc / "insights.db", "SELECT id FROM insights")) == [("i1",), ("i2",), ("i5",)]
    assert _db_rows(hc / "insights.db", "SELECT count(*) FROM insights_pending") == [(0,)]
    assert _db_rows(hc / "sessions.db", "SELECT name FROM playbooks") == [("refund",)]
    for table in ("sessions", "scripts", "contacts"):
        assert _db_rows(hc / "sessions.db", f"SELECT count(*) FROM {table}") == [(0,)]
    assert _db_rows(hc / "insights.db", "PRAGMA journal_mode") == [("delete",)]
    assert b"trainer" not in (hc / "insights.db").read_bytes() and b"trainer" not in (hc / "sessions.db").read_bytes()

    # Its record, beside the versions — never inside one.
    record = json.loads(serving_deck.releases_file(deck.data, "helper").read_text())["versions"][version]
    assert record["sha256"] == sha and record["captain_version"] == "1.2.0"
    assert record["package"] == {"id": "0123456789abcdef", "name": "Helper", "version": 2}
    assert record["signed_by"]["deck"] == "Dev deck" and not record["signed_by"]["own"]
    assert record["installed_by"] == "adm" and "someone" not in json.dumps(record)
    assert not (folder / serving_deck.RELEASES_FILE).exists()
    assert not list(deck.root.glob(".incoming-*"))


async def test_the_same_file_is_the_same_version_everywhere(deck):
    bundle = _release(deck.tmp, key=deck.tmp / "deck-key" / "key")   # this deck's own: trusted
    profile = {"tools": ["web_search", "knowledge"]}
    async with _client() as c:
        first = (await _install(c, bundle)).json()
        again = await _install(c, bundle)
        given = (await _install(c, bundle, serving=json.dumps(profile))).json()
        given_again = (await _install(c, bundle, serving=json.dumps(profile))).json()
        expected = await _install(c, bundle, expect_sha256=first["sha256"])
        wrong = await _install(c, bundle, expect_sha256="0" * 64)
        bad = await _install(c, bundle, expect_sha256="nope")
    assert again.status_code == 200 and again.json()["installed"] is False and again.json()["version"] == first["version"]
    # The version is the file's and the profile's: the same pair names the same version on every deck.
    assert first["version"] == sr.version_for(first["sha256"], {"tools": ["web_search"], "lesson_proposals": True})
    assert given["version"] == sr.version_for(first["sha256"], profile) != first["version"]
    assert given_again["version"] == given["version"] and not given_again["installed"]
    assert yaml.safe_load((deck.root / given["version"] / "config.yaml").read_text())["serving"] == profile
    assert expected.status_code == 200 and wrong.status_code == 409 and bad.status_code == 400
    assert first["sha256"] in wrong.json()["detail"]
    # A folder by that name, from another file: never taken for this one.
    records_file = serving_deck.releases_file(deck.data, "helper")
    records = json.loads(records_file.read_text())
    records["versions"][first["version"]]["sha256"] = "f" * 64
    records_file.write_text(json.dumps(records))
    async with _client() as c:
        taken = await _install(c, bundle)
    assert taken.status_code == 409 and "another file" in taken.json()["detail"]


async def test_only_releases_signed_by_a_trusted_deck(deck):
    dev = _release(deck.tmp)                                # the dev deck's key, not trusted yet
    unsigned = _release(deck.tmp, "plain", unsigned=True)
    # Signed, then changed: another manifest under the first one's signature.
    changed = _release(deck.tmp, "changed", unsigned=True, instructions="Something else entirely.")
    with zipfile.ZipFile(dev) as zf:
        sig = zf.read(archive.SIGNATURE)
    with zipfile.ZipFile(changed, "a") as zf:
        zf.writestr(archive.SIGNATURE, sig)
    async with _client() as c:
        untrusted = await _install(c, dev)
        plain = await _install(c, unsigned)
        tampered = await _install(c, changed)
        await _trust_dev(deck)
        trusted = await _install(c, dev)
    assert untrusted.status_code == 403 and _fingerprint(deck.tmp / "dev-key" / "key") in untrusted.json()["detail"]
    assert plain.status_code == 403 and "isn't signed" in plain.json()["detail"]
    assert tampered.status_code == 403 and "changed" in tampered.json()["detail"]
    assert trusted.status_code == 200
    assert serving_deck.versions(deck.data, "helper") == sorted(["v1", trusted.json()["version"]])


async def test_a_release_carries_no_conversations_data_or_keys(deck):
    await _trust_dev(deck)
    async with _client() as c:
        chats = await _install(c, _release(deck.tmp, "chats", categories=("identity", "onboarding", "conversations")))
        data = await _install(c, _release(deck.tmp, "data", categories=("identity", "data")))
        sealed = await _install(c, _release(deck.tmp, "sealed", sealed=True))
        nomodel = await _install(c, _release(deck.tmp, "nomodel", model=""))
        profile = await _install(c, _release(deck.tmp, "p"), serving='{"tools": "all"}')
        junk = await c.post("/fd/serving/releases", headers=_as("adm"), data={"agent": "helper"},
                            files={"file": ("x.captain", b"not a zip", "application/octet-stream")})
        name = await _install(c, _release(deck.tmp, "n"), agent="../helper")
    assert chats.status_code == 400 and "conversations" in chats.json()["detail"]
    assert data.status_code == 400 and "data" in data.json()["detail"]
    assert sealed.status_code == 400 and "keys" in sealed.json()["detail"]
    assert nomodel.status_code == 400 and "model" in nomodel.json()["detail"]
    assert profile.status_code == 400 and junk.status_code == 400 and name.status_code == 400
    assert serving_deck.versions(deck.data, "helper") == ["v1"]
    assert not list(deck.root.glob(".incoming-*")) and not list((deck.data / "serving-releases" / "uploads").iterdir())


async def test_only_an_admin_on_a_serving_deck(deck, monkeypatch):
    bundle = _release(deck.tmp, key=deck.tmp / "deck-key" / "key")
    async with _client() as c:
        assert (await _install(c, bundle, uid="mgr")).status_code == 403
        assert (await c.get("/fd/serving/releases", headers=_as("mgr"))).status_code == 403
        assert (await c.post("/fd/serving/releases/helper/current", headers=_as("mgr"),
                             json={"version": "v1"})).status_code == 403
        assert (await c.delete("/fd/serving/releases/helper/v1", headers=_as("mgr"))).status_code == 403
        monkeypatch.delenv("FD_SERVING")
        assert (await c.get("/fd/serving/releases", headers=_as("adm"))).status_code == 404
    assert not serving_deck.route_refused("POST", "/fd/serving/releases")
    assert not serving_deck.route_refused("PUT", "/fd/agent-bundle/signing")
    assert serving_deck.route_refused("POST", "/fd/agent-bundle/upload")


# ── Pointing the agent at a version, and back ────────────────────────


async def test_promote_and_roll_back(deck):
    from captain_claw.flight_deck import server

    bundle = _release(deck.tmp, key=deck.tmp / "deck-key" / "key")
    deck.running.add(deck.users["k1"])
    async with _client() as c:
        got = (await _install(c, bundle, make_current="true")).json()
        new = got["version"]
        same = (await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": new})).json()
        back = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": "v1"})
        nope = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": "v9"})
        evil = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"),
                            json={"version": "../helper"})
        lessons = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": "lessons"})
        linked = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": "linked"})
        await deck.db.update_user("adm", display_name="Jane Doe")
        listed = (await c.get("/fd/serving/releases", headers=_as("adm"))).json()
        status = (await c.get("/fd/auth/status")).json()
    # Promoted: one user running (moves at its first quiet moment), two not (move when they start).
    assert got["pointed"] == {"agent": "helper", "current": new, "previous": "v1", "changed": True,
                              "running": 1, "not_running": 2}
    assert same["changed"] is False
    assert back.status_code == 200 and back.json()["previous"] == new
    assert serving_deck.current_template(deck.data, "helper")[0] == "v1"
    assert nope.status_code == 404 and evil.status_code in (404, 422)
    assert lessons.status_code == 404 and linked.status_code == 404
    [agent] = listed["agents"]
    assert {v["version"] for v in agent["versions"]} == {"v1", new}
    assert agent["current"] == "v1" and [h["to"] for h in agent["history"]] == ["v1", new]
    assert agent["history"][0]["by"] == "adm" and agent["history"][0]["by_name"] == "Jane Doe"
    # The console knows it's on a serving deck: its serving pages, never the kiosk.
    assert status["serving"] is True
    rows = {v["version"]: v for v in agent["versions"]}
    assert rows["v1"]["users"] == 3 and rows["v1"]["running"] == 1 and rows[new]["users"] == 0
    assert rows[new]["sha256"] == archive.sha256_file(bundle) and rows[new]["contents"]["playbooks"] == 1
    assert listed["deck"]["captain_version"] == "1.2.0"
    assert server._load_process_registry()[deck.users["k1"]]["template"] == "helper@v1"


async def test_a_release_for_a_newer_captain_waits_for_the_deck(deck):
    bundle = _release(deck.tmp, captain="1.3.0", key=deck.tmp / "deck-key" / "key")
    async with _client() as c:
        got = (await _install(c, bundle, make_current="true")).json()
        r = await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": got["version"]})
    assert got["installed"] and got["pointed"]["changed"] is False and "1.3.0" in got["pointed"]["error"]
    assert r.status_code == 409 and serving_deck.current_template(deck.data, "helper")[0] == "v1"
    assert sr.newer("1.10.0", "1.9.2") and not sr.newer("1.2.0", "1.2.0") and not sr.newer("", "1.0")


# ── Users move as their process next starts ──────────────────────────


async def test_a_process_starts_on_the_current_version(deck):
    from captain_claw.flight_deck import server

    bundle = _release(deck.tmp, key=deck.tmp / "deck-key" / "key")
    async with _client() as c:
        new = (await _install(c, bundle, make_current="true")).json()["version"]
    slug = deck.users["k2"]
    entry = server._load_process_registry()[slug]
    assert entry["template"] == "helper@v1"
    assert serving_deck.release_target(deck.data, entry) == f"helper@{new}"
    server._do_start_process(slug)
    assert server._load_process_registry()[slug]["template"] == f"helper@{new}"
    assert deck.started["env"]["CLAW_TEMPLATE_DIR"] == str((deck.root / new).resolve())
    # Rolled back: the next start is on v1 again.
    serving_deck.write_current(deck.data, "helper", "v1")
    deck.started.clear()
    registry = server._load_process_registry()
    registry[slug]["stopped"] = True
    server._save_process_registry(registry)
    server._do_start_process(slug)
    assert server._load_process_registry()[slug]["template"] == "helper@v1"
    assert deck.started["env"]["CLAW_TEMPLATE_DIR"] == str((deck.root / "v1").resolve())
    # Not a served entry, or no current version: as recorded.
    assert serving_deck.release_target(deck.data, {"template": "x@v1"}) == ""
    (deck.root / "current").unlink()
    assert serving_deck.release_target(deck.data, server._load_process_registry()[slug]) == "helper@v1"


async def test_a_running_process_goes_down_at_its_first_quiet_moment(deck, monkeypatch):
    from captain_claw.flight_deck import server

    registry = server._load_process_registry()
    for slug in deck.users.values():
        registry[slug].pop("stopped", None)
        deck.running.add(slug)
    server._save_process_registry(registry)
    (deck.root / "v2" / ".captain-claw").mkdir(parents=True)
    (deck.root / "v2" / "config.yaml").write_text("model: {provider: anthropic, model: m}\n")
    quiet, busy, chatting = deck.users["k1"], deck.users["k2"], deck.users["k3"]
    now = 1_000_000.0
    monkeypatch.setattr(agent_idle, "_last_active", {quiet: now - 300, busy: now - 300, chatting: now - 30})
    monkeypatch.setattr(agent_idle, "_STARTED_AT", 0.0)
    slept: list[str] = []

    async def put_to_sleep(slug, idle_s=0.0):
        slept.append(slug)
        return True

    async def activity(entry):
        return {"busy": entry["slug"] == busy}

    async def idle():
        return 0.0   # the admin's idle setting is off: releases go down all the same

    monkeypatch.setattr(agent_idle, "put_to_sleep", put_to_sleep)
    monkeypatch.setattr(agent_idle, "_agent_activity", activity)
    monkeypatch.setattr(agent_idle, "idle_seconds", idle)
    monkeypatch.setattr(agent_idle, "_scheduler_next_runs", lambda: {})
    # Everyone on the current version: nothing happens.
    assert (await agent_idle.tick(now))["new_version"] == [] and slept == []
    serving_deck.write_current(deck.data, "helper", "v2")
    done = await agent_idle.tick(now)
    assert done["new_version"] == [quiet] and slept == [quiet]
    # No current version (being set up by hand): everyone stays where they are.
    (deck.root / "current").unlink()
    slept.clear()
    assert (await agent_idle.tick(now))["new_version"] == [] and slept == []


async def test_a_version_no_process_runs_can_go(deck):
    from captain_claw.flight_deck import server

    bundle = _release(deck.tmp, key=deck.tmp / "deck-key" / "key")
    async with _client() as c:
        new = (await _install(c, bundle)).json()["version"]
        current = await c.delete("/fd/serving/releases/helper/v1", headers=_as("adm"))   # nobody runs it
        deck.running.add(deck.users["k1"])
        await c.post("/fd/serving/releases/helper/current", headers=_as("adm"), json={"version": new})
        in_use = await c.delete("/fd/serving/releases/helper/v1", headers=_as("adm"))
        deck.running.clear()
        gone = await c.delete("/fd/serving/releases/helper/v1", headers=_as("adm"))
        missing = await c.delete("/fd/serving/releases/helper/v1", headers=_as("adm"))
    assert current.status_code == 409 and "current version" in current.json()["detail"]
    assert in_use.status_code == 409 and "1 user" in in_use.json()["detail"]
    assert gone.status_code == 200 and gone.json()["moved"] == 3 and missing.status_code == 404
    assert not (deck.root / "v1").exists()
    assert {e["template"] for e in server._load_process_registry().values()} == {f"helper@{new}"}
    # No current version: nowhere to move its users to.
    (deck.root / "current").unlink()
    async with _client() as c:
        nowhere = await c.delete(f"/fd/serving/releases/helper/{new}", headers=_as("adm"))
    assert nowhere.status_code == 409 and (deck.root / new).is_dir()


# ── The agent: its manager's instructions, from the template ─────────


def test_a_served_agent_reads_its_instructions_from_the_template(tmp_path, monkeypatch):
    from captain_claw.agent_context_mixin import fleet_instructions_given

    monkeypatch.setattr(serving, "_instructions", {})
    given = types.SimpleNamespace(session=types.SimpleNamespace(metadata={"fleet_instructions": "From the deck."}),
                                  _fleet_instructions="Also from the deck.")
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    assert serving.template_instructions() == ""
    assert fleet_instructions_given(given) == "From the deck."
    template = tmp_path / "template"
    (template / ".captain-claw").mkdir(parents=True)
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(template))
    assert fleet_instructions_given(given) == ""          # none in the template: none at all
    monkeypatch.setattr(serving, "_instructions", {})
    (template / ".captain-claw" / serving.INSTRUCTIONS_FILE).write_text(f"  {INSTRUCTIONS}\n")
    assert serving.template_instructions() == INSTRUCTIONS
    assert fleet_instructions_given(given) == INSTRUCTIONS
