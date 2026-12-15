"""An agent's "way of working" setup (``/fd/agent-preset``), opened right after it is created.

* a model's reply is cleaned per group (clipped, deduplicated, unknown
  categories fall back, intent names become skill ids), and the whole items of
  a cut-off reply are kept; a part with nothing in it is not a failure;
* a document is read in full when it is added (a Library pick too — not the
  Library's own 10 pages) and staged with its pages and tokens, for its owner
  only, without the model; text is split at pages and headings within a byte
  limit, losing nothing;
* the material is read in steps sized to the model's window — small
  documents share one, a long one spans many, knowledge-only documents are not
  read, more than a setup reads is left out with a note — and the parts are
  merged by the model; a step whose answer can't be read is skipped, none
  readable fails the read, a spent allowance stops it but keeps what was read;
  a read can be stopped, and only its owner follows it;
* a read runs on with the dialog closed and rings the bell when it ends,
  then waits on disk for its review, which the dialog opens on; one that
  Flight Deck stopped mid-way goes on at its next start without reading a
  step twice; Stop, or a new read for the same agent, drops it; a read waits
  the pause its person chose between parts, and one person's reads share it;
* the person's note on a document (what it is, how to use it) reaches the
  model and the agent's knowledge; the agent being set up frames the read
  with its archetype, and only its owner can name it;
* apply gives an existing agent the reviewed preset: one SKILL.md per intent
  (in the skills folder the agent reads), every document whole in knowledge/ —
  a long one as an overview plus parts under semantic memory's 256 KB limit —
  with an index, glossary and the full rules, and a capped rules block after
  its instructions — stored for the owner and returned; another person's
  preset id brings no documents, another person's agent is a 404;
* rules, when-to-ask and facts become the agent's lessons (agent_lessons):
  its instructions keep only those marked always, the rest reach it with the
  messages they bear on — an agent running from before lessons keeps every
  rule that fits in its instructions until it's restarted;
* a spreadsheet's sheets become datastore tables, without a model: values
  keep their kind (a code keeps its zeros), a title above the header is left
  out, names come from the document and sheet and never take a table the
  agent keeps for itself; the index and the document's own file name them;
  a running agent gets them through its REST, one that is off at its next
  start; given again they replace their tables, replace mode drops them all.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from pathlib import Path

import httpx
import pytest

from captain_claw.datastore import DatastoreManager, import_pending_tables
from captain_claw.flight_deck import agent_lessons, rate_limiter, server, usage_quota
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_docs as pdocs
from captain_claw.flight_deck import agent_preset_tables as ptables
from captain_claw.flight_deck import archetypes as arch_mod
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck.auth import create_access_token, set_auth_db
from captain_claw.flight_deck.data_library import datastore_file
from captain_claw.flight_deck.db import FlightDeckDB
from captain_claw.flight_deck.file_library import ModelReply
from captain_claw.skills import _parse_frontmatter
from captain_claw.tools import document_extract as dx

BOB = "user-bob"
CAROL = "user-carol"
INSTR = "fd:process-fleet-instructions"
_ARCH = {"id": "support", "role": "Customer Support", "tier": "balanced",
         "tools": ["read"], "fleet_instructions": "You answer customers kindly."}
_TIER = {"provider": "ollama", "model": "test-model", "base_url": "http://127.0.0.1:1"}

_REPLY = {
    "rules": [{"text": "Always answer in Croatian.", "source": {"doc": "policy.txt", "section": "Tone"}},
              {"text": "always answer in croatian.", "source": {}},
              {"text": "  ", "source": {}}],
    "intents": [{"name": "Refund Request!", "when": "A customer asks for money back.",
                 "steps": ["Check the order date.", "Refund within 14 days."],
                 "examples": ["I want a refund"], "source": {"doc": "policy.txt", "section": "Refunds"}},
                {"name": "refund request", "when": "Second refund flow.", "steps": ["x"]},
                {"name": "", "when": "", "steps": []}],
    "facts": [{"content": "Refund window is 14 days.", "category": "policy", "importance": 42,
               "source": {"doc": "policy.txt"}},
              {"content": "Support email is help@acme.test", "category": "contact", "importance": "x"}],
    "escalation": [{"text": "Ask before refunding more than 200 EUR.", "source": {"doc": "policy.txt"}}],
    "templates": [{"name": "Refund reply", "body": "Dear [name],\n\nYour refund…", "source": {}},
                  {"name": "Empty", "body": ""}],
    "glossary": [{"term": "RMA", "meaning": "Return merchandise authorisation"}],
    "knowledge": [{"doc": "policy.txt", "title": "Refund policy", "summary": "How refunds work."},
                  {"doc": "invented.pdf", "title": "Made up", "summary": "Not uploaded."}],
    "conflicts": ["14 days in one place, 30 in another."],
    "warnings": [],
}


class _FakePopen:
    calls: list[str] = []

    def __init__(self, args, cwd=None, env=None, stdout=None, stderr=None, start_new_session=None,
                 creationflags=0):
        _FakePopen.calls.append(Path(cwd).name)
        self.pid = 424242
        if stdout is not None:
            stdout.close()

    def poll(self):
        return None


deck_indexed: list[tuple] = []


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Auth-enabled deck with Bob and Carol; spawns never start a process."""
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    for uid in (BOB, CAROL):
        await db._db.execute(
            "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
            " VALUES (?, ?, 'h', ?, 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (uid, f"{uid}@x.co", uid))
    await db._db.commit()

    data = tmp_path / "fd-data"
    data.mkdir()
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.setenv("FD_PORT", "25999")
    monkeypatch.setenv("FD_SPAWN_SETTLE_S", "0")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fd-env-key")
    monkeypatch.setenv("FD_SETUP_PAUSE_S", "0")              # no pause between parts; the pacing tests set their own

    def _no_docker():
        raise RuntimeError("docker unavailable in tests")

    monkeypatch.setattr(server, "get_docker", _no_docker)
    _FakePopen.calls = []
    monkeypatch.setattr(server.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(server, "_is_port_available", lambda port: True)
    monkeypatch.setattr(server, "_schedule_fleet_notify", lambda *a, **k: None)
    monkeypatch.setattr(rate_limiter, "_spawn_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())

    async def fake_merged(_db, _uid):
        return [dict(_ARCH)]

    monkeypatch.setattr(arch_mod, "merged_archetypes", fake_merged)

    async def fake_tier(_uid, prefer=()):
        return dict(_TIER)

    monkeypatch.setattr(ap, "_resolve_tier", fake_tier)

    async def not_spent(_uid, *_a, **_k):
        return False

    monkeypatch.setattr(ap, "_quota_spent", not_spent)
    monkeypatch.setattr(ap, "_training_spent", not_spent)
    # The owner's tier reads, unless a test gives the agent a model of its own (_own_model).
    monkeypatch.setattr(ap, "agent_reader", lambda slug, entry: None)
    # Apply asks a running agent to index its knowledge: recorded here, never sent (test_agent_preset_outline).
    deck_indexed.clear()
    monkeypatch.setattr(ap, "schedule_index", lambda slug, port_of, token: deck_indexed.append((slug, port_of(), token)))

    async def no_answer(slug):                 # what a running agent can do: not asked here (none answers)
        return None

    monkeypatch.setattr(agent_lessons, "capabilities", no_answer)
    server._save_process_registry({})
    try:
        yield db
    finally:
        await db.close()
        fd_auth._db = prev


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)), base_url="http://fd.test")


def _auth(uid: str) -> dict:
    return {"Authorization": f"Bearer {create_access_token(uid)}"}


def _model(monkeypatch, *replies: str) -> list[dict]:
    """The model answers with ``replies`` in turn (the last one again after
    that); the calls it got."""
    calls: list[dict] = []

    async def fake_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        calls.append({"system": system, "user": user, "owner": owner_id, "max_tokens": max_tokens})
        return ModelReply(replies[min(len(calls), len(replies)) - 1], 100)

    monkeypatch.setattr(ap, "model_reply", fake_call)
    return calls


async def _stage(uid: str, files: list[tuple[str, bytes]] = (), library: list | None = None) -> dict:
    async with _client() as c:
        r = await c.post("/fd/agent-preset/documents", headers=_auth(uid),
                         data={"library": json.dumps(library or [])},
                         files=[("files", (n, b, "text/plain")) for n, b in files] or None)
    assert r.status_code == 200, r.text
    return r.json()


async def _start(uid: str, docs: list[dict], instructions: str = "Be brief.", **extra) -> httpx.Response:
    async with _client() as c:
        return await c.post("/fd/agent-preset/prepare", headers=_auth(uid), json={
            "archetype": "support", "instructions": instructions, "docs": docs, **extra})


async def _wait(uid: str, job_id: str) -> dict:
    async with _client() as c:
        for _ in range(500):
            r = await c.get(f"/fd/agent-preset/prepare/{job_id}", headers=_auth(uid))
            assert r.status_code == 200, r.text
            if r.json()["state"] != "running":
                return r.json()
            await asyncio.sleep(0.01)
    raise AssertionError("the read never finished")


async def _prepare(uid: str, files: list[tuple[str, bytes]], instructions: str = "Be brief.",
                   notes: list[dict] | None = None, **extra) -> dict:
    """Stage *files*, read them (with *notes* per file), and wait: the job."""
    staged = (await _stage(uid, files))["docs"]
    docs = [{"id": d["id"], **((notes or [])[i] if i < len(notes or []) else {})} for i, d in enumerate(staged)]
    r = await _start(uid, docs, instructions, **extra)
    assert r.status_code == 200, r.text
    return await _wait(uid, r.json()["id"])


async def _spawn(uid: str, name: str, port: int) -> str:
    async with _client() as c:
        r = await c.post("/fd/spawn-process", headers=_auth(uid), json={
            "name": name, "archetype": "support", "botport_enabled": False,
            "web_enabled": True, "web_port": port})
    assert r.status_code == 200, r.text
    return r.json()["slug"]


# ── Cleaning ──────────────────────────────────────────────────────────


def test_normalise_cleans_every_group():
    p = ap.normalise(_REPLY)
    assert [r["text"] for r in p["rules"]] == ["Always answer in Croatian."]
    assert p["rules"][0]["source"] == {"doc": "policy.txt", "section": "Tone"}
    assert [i["name"] for i in p["intents"]] == ["refund-request", "refund-request-2"]
    assert p["intents"][0]["steps"] == ["Check the order date.", "Refund within 14 days."]
    assert p["facts"][0]["category"] == "fact" and p["facts"][0]["importance"] == 10
    assert p["facts"][1]["importance"] == 5 and p["facts"][1]["source"]["doc"] == "instructions"
    assert [t["name"] for t in p["templates"]] == ["Refund reply"]
    assert "\n" in p["templates"][0]["body"]
    assert p["conflicts"] == ["14 days in one place, 30 in another."]
    assert set(p) == {*ap.GROUPS, "conflicts", "warnings"}


def test_a_note_given_as_an_object_is_its_text():
    p = ap.normalise({"warnings": [{"text": "Only part of it was read."}, {"other": 1}, "Plain."],
                      "conflicts": [{"conflict": "14 days here, 30 there."}]})
    assert p["warnings"] == ["Only part of it was read.", "Plain."] and p["conflicts"] == ["14 days here, 30 there."]


def test_normalise_caps_one_steps_answer_but_not_a_setup():
    p = ap.normalise({"rules": [{"text": f"Rule {n}"} for n in range(100)]})
    assert len(p["rules"]) == ap.STEP_LIMITS["rules"]
    assert len(ap.normalise({"rules": [{"text": f"Rule {n}"} for n in range(100)]}, ap.CEILINGS)["rules"]) == 100


def test_parse_reads_a_fenced_reply():
    p = ap.parse_preset(f"Here you go:\n```json\n{json.dumps(_REPLY)}\n```")
    assert p["escalation"][0]["text"].startswith("Ask before refunding")


def test_parse_keeps_the_whole_items_of_a_cut_off_reply():
    full = json.dumps(_REPLY)
    cut = full[:full.index('"facts"') + 80]   # ends mid-way through the second fact
    p = ap.parse_preset(cut)
    assert [r["text"] for r in p["rules"]] == ["Always answer in Croatian."]
    assert [i["name"] for i in p["intents"]] == ["refund-request", "refund-request-2"]
    assert len(p["facts"]) <= 1


def test_parse_refuses_a_reply_with_nothing():
    with pytest.raises(ValueError):
        ap.parse_preset('{"rules": [], "intents": []}')
    with pytest.raises(ValueError):
        ap.parse_preset("I could not find anything.")


def test_a_part_with_nothing_in_it_is_not_a_failure():
    assert ap._parse_part('{"rules": []}')["rules"] == []
    assert ap._parse_part("I could not find anything.") is None


# ── The documents: read in full, split, staged ────────────────────────


def _pdf_text(pages: int, chars_per_page: int = 2000) -> str:
    """What the PDF extractor makes of a document of *pages* pages: short
    words, about 4 characters a token."""
    words = ("abc " * (chars_per_page // 4 + 1))[:chars_per_page - 1]
    return "\n".join(["# big.pdf", ""] + [f"## Page {n}\n\n" + words + "\n" for n in range(1, pages + 1)])


def test_split_cuts_at_pages_and_says_which():
    text = _pdf_text(100)
    parts = pdocs.split_text(text, 50_000)
    assert len(parts) > 1 and "".join(p["text"] for p in parts) == text
    assert all(len(p["text"].encode()) <= 50_000 for p in parts)
    assert parts[0]["label"].startswith("pages 1–") and parts[-1]["label"].endswith("–100")
    assert all(p["text"].lstrip().startswith(("#", "## Page")) for p in parts)


def test_split_cuts_a_block_too_big_on_its_own():
    text = "# Title\n\n" + ("word " * 60_000) + "\n\nend"
    parts = pdocs.split_text(text, 20_000)
    assert "".join(p["text"] for p in parts) == text
    assert all(len(p["text"].encode()) <= 20_000 for p in parts)
    multibyte = "č" * 30_000
    assert all(len(p["text"].encode()) <= 10_000 for p in pdocs.split_text(multibyte, 10_000))


def test_pages_are_counted_or_estimated():
    assert pdocs.pages_of(_pdf_text(7)) == (7, True)
    assert pdocs.pages_of("## Slide 1\nA\n## Slide 2\nB") == (2, True)
    assert pdocs.pages_of("y" * 9001) == (4, False)


def test_a_library_file_is_read_in_full(monkeypatch, tmp_path):
    asked: list = []

    def fake_pdf(path, max_pages):
        asked.append(max_pages)
        return _pdf_text(3), None

    monkeypatch.setattr(dx, "_extract_pdf_markdown", fake_pdf)
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    text, why = pdocs.extract(tmp_path / "a.pdf")
    assert why == "" and "## Page 3" in text and asked == [3000]   # not the Library's 10 pages
    assert pdocs.extract(tmp_path / "x.exe") == ("", "not a kind of document the setup reads")


def _docx(*paragraphs: str) -> bytes:
    """A minimal Word file with these paragraphs."""
    import io
    import zipfile
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml",
                   '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                   f"<w:body>{body}</w:body></w:document>")
    return buf.getvalue()


def test_an_upload_is_read_under_its_own_name():
    raw = _docx("Refunds within 14 days.")
    text, why = pdocs.extract_bytes(raw, ".docx", "Refund policy.docx")
    assert why == "" and text.startswith("# Refund policy.docx\n") and "Refunds within 14 days." in text
    # Only its last part, nothing a file system refuses, and the kind it is read as.
    assert pdocs.extract_bytes(raw, ".docx", "../../etc/Re:fund?.docx")[0].startswith("# Re_fund_.docx\n")
    assert pdocs.extract_bytes(raw, ".docx", "C:\\Users\\bob\\Policy.DOCX")[0].startswith("# Policy.DOCX\n")
    assert pdocs.extract_bytes(raw, ".docx", "policy")[0].startswith("# policy.docx\n")
    assert dx.safe_file_name("x" * 400 + ".docx", ".docx") == "x" * 195 + ".docx"
    assert dx.safe_file_name("..", ".docx") == dx.safe_file_name(".docx", ".docx") == ""
    # Without a name (or with nothing left of it) it is still read, under a temporary one.
    for name in ("", ".."):
        text, why = pdocs.extract_bytes(raw, ".docx", name)
        assert why == "" and "Refunds within 14 days." in text and text.startswith("# tmp")


async def test_a_word_upload_is_staged_under_its_own_name(deck, monkeypatch):
    _model(monkeypatch, json.dumps(_REPLY))
    out = await _stage(BOB, [("Refund policy.docx", _docx("Refunds within 14 days."))])
    [doc] = out["docs"]
    text = pdocs.load_staged(ap.owner_root(BOB), doc["id"])["text"]
    assert doc["name"] == "Refund policy.docx" and text.startswith("# Refund policy.docx\n")
    assert "tmp" not in text


async def test_documents_are_staged_with_their_size_and_no_model(deck, monkeypatch):
    calls = _model(monkeypatch, json.dumps(_REPLY))
    big = _pdf_text(40).encode()
    out = await _stage(BOB, [("policy.md", big), ("empty.txt", b""), ("scan.txt", b"   \n  ")])
    [doc] = out["docs"]
    assert doc["name"] == "policy.md" and doc["pages"] == 40 and doc["pages_exact"] is True
    assert doc["chars"] == len(big.decode()) and 0.95 < doc["tokens"] / (doc["chars"] / 4) < 1.05
    assert any("empty.txt" in w for w in out["warnings"]) and any("scan.txt" in w for w in out["warnings"])
    assert pdocs.load_staged(ap.owner_root(BOB), doc["id"])["text"] == big.decode()
    assert pdocs.load_staged(ap.owner_root(CAROL), doc["id"]) is None
    assert calls == []


async def test_library_picks_are_staged_from_the_persons_own_agents_only(deck, monkeypatch):
    from captain_claw.flight_deck import file_library as fl
    monkeypatch.setattr(fl, "_STORE", fl.LibraryStore(server.DATA_DIR / "file_library.db"))
    server._save_process_registry({"bob-agent": {"slug": "bob-agent", "name": "Bob's agent", "owner": BOB}})
    faq = server.DATA_DIR / "bob-agent" / "data" / "workspace" / "faq.md"
    faq.parent.mkdir(parents=True)
    faq.write_text("# FAQ\n\nWe ship within 3 days.\n")
    fl.get_store().sync_agent("bob-agent", fl.walk_workspace("bob-agent"))
    file_id = fl.LibraryStore.file_id("bob-agent", "faq.md")

    out = await _stage(BOB, library=[file_id])
    assert [(d["name"], d["origin"], d["agent"]) for d in out["docs"]] == [("faq.md", "library", "Bob's agent")]
    out = await _stage(CAROL, library=[{"id": file_id}])
    assert out["docs"] == [] and "no longer there" in out["warnings"][0]


def _folder(uid: str, project: str, files: dict[str, bytes]) -> Path:
    """A shared folder of *uid*'s with *files* (path → bytes) in it."""
    root = server.DATA_DIR / "vfs" / uid / project
    for rel, raw in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(raw)
    return root


async def _stage_folders(uid: str, picks: list) -> dict:
    async with _client() as c:
        r = await c.post("/fd/agent-preset/documents", headers=_auth(uid), data={"folders": json.dumps(picks)})
    assert r.status_code == 200, r.text
    return r.json()


async def test_files_in_the_shared_folders_are_staged_from_the_persons_own_or_shared_ones(deck):
    _folder(BOB, "Policies", {"eu/refunds.md": b"# Refunds\n\nWithin 14 days.\n", "logo.png": b"\x89PNG..."})
    _folder(BOB, "Private", {"notes.md": b"# Not for the setup"})

    out = await _stage_folders(BOB, [{"project": "Policies", "path": "eu/refunds.md"}])
    [doc] = out["docs"]
    assert (doc["name"], doc["origin"], doc["agent"]) == ("refunds.md", "folder", "Policies")
    assert "Within 14 days." in pdocs.load_staged(ap.owner_root(BOB), doc["id"])["text"]

    # Not a document, not there, or out of the folder: left out, and said why.
    out = await _stage_folders(BOB, [{"project": "Policies", "path": "logo.png"},
                                     {"project": "Policies", "path": "eu/gone.md"},
                                     {"project": "Policies", "path": "../Private/notes.md"},
                                     {"project": "", "path": "x.md"}, "nonsense"])
    assert out["docs"] == [] and len(out["warnings"]) == 5
    assert "not a document" in out["warnings"][0] and "no longer in your folders" in out["warnings"][1]

    # Carol reaches Bob's folder only once he shares it with her.
    pick = {"project": "Policies", "path": "eu/refunds.md", "owner": BOB}
    assert (await _stage_folders(CAROL, [pick]))["docs"] == []
    assert (await _stage_folders(CAROL, [{"project": "Policies", "path": "eu/refunds.md"}]))["docs"] == []
    await deck.create_share("vfs", "Policies", BOB, CAROL, "view")
    [doc] = (await _stage_folders(CAROL, [pick]))["docs"]
    assert doc["name"] == "refunds.md" and pdocs.load_staged(ap.owner_root(CAROL), doc["id"]) is not None


async def test_a_folder_lists_the_documents_in_it_and_its_folders(deck):
    _folder(BOB, "Handbook", {
        "intro.md": b"# Hi", "hr/leave.pdf": b"%PDF", "hr/b/benefits.DOCX": b"x", "hr/photo.jpg": b"x",
        ".hidden/secret.md": b"x", "node_modules/pkg/readme.md": b"x", "big.txt": b"x" * (pdocs.MAX_FILE_BYTES + 1),
    })
    async with _client() as c:
        r = await c.get("/fd/agent-preset/folder-docs", params={"project": "Handbook"}, headers=_auth(BOB))
        assert r.status_code == 200, r.text
        got = r.json()
        assert [f["path"] for f in got["files"]] == ["hr/b/benefits.DOCX", "hr/leave.pdf", "intro.md"]
        assert (got["skipped"], got["too_big"], got["truncated"]) == (1, 1, False)

        r = await c.get("/fd/agent-preset/folder-docs", params={"project": "Handbook", "path": "hr/"}, headers=_auth(BOB))
        assert [f["path"] for f in r.json()["files"]] == ["hr/b/benefits.DOCX", "hr/leave.pdf"]

        bad = await c.get("/fd/agent-preset/folder-docs", params={"project": "Handbook", "path": "../.."}, headers=_auth(BOB))
        assert bad.status_code == 400
        missing = await c.get("/fd/agent-preset/folder-docs", params={"project": "Handbook", "path": "nope"}, headers=_auth(BOB))
        assert missing.status_code == 404
        # Someone else's folder: not without a share.
        other = await c.get("/fd/agent-preset/folder-docs", params={"project": "Handbook", "owner": BOB}, headers=_auth(CAROL))
        assert other.status_code == 404


def test_a_drive_mount_lists_its_google_docs_too():
    assert ap.readable_in_folder("Budget 2026", in_mount=True)
    assert not ap.readable_in_folder("Budget 2026", in_mount=False)
    assert not ap.readable_in_folder("photo.jpg", in_mount=True)
    assert ap.readable_in_folder("Notes.MD", in_mount=False)


def test_old_presets_and_staged_documents_are_pruned(deck):
    old = ap.save_docs(BOB, [{"name": "a.txt", "text": "a"}], "support")
    new = ap.save_docs(BOB, [{"name": "b.txt", "text": "b"}], "support")
    meta = ap._preset_dir(BOB, old) / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "created": time.time() - ap._TTL - 5}))
    staged = pdocs.stage(ap.owner_root(BOB), "c.txt", "c", "upload")
    smeta = ap.owner_root(BOB) / "staged" / staged["id"] / "meta.json"
    smeta.write_text(json.dumps({**json.loads(smeta.read_text()), "created": time.time() - pdocs.TTL - 5}))
    assert ap.load_docs(BOB, old) == [] and pdocs.load_staged(ap.owner_root(BOB), staged["id"]) is None
    assert ap.prune() == 2
    assert not ap._preset_dir(BOB, old).exists() and ap._preset_dir(BOB, new).exists()
    assert ap.load_docs(BOB, "../../etc") == [] and ap._preset_dir(BOB, "../x") is None


# ── Planning the steps ────────────────────────────────────────────────


def _doc(name: str, text: str, read: bool = True) -> dict:
    return {"name": name, "text": text, "read": read, "description": "", "usage": "auto"}


def test_steps_share_small_documents_and_split_long_ones():
    long = _pdf_text(100)            # ~200k characters
    steps, notes = ap.plan_steps("Be brief.", [_doc("a.txt", "A" * 100), _doc("b.txt", "B" * 100),
                                               _doc("big.pdf", long), _doc("ref.csv", "R" * 100, read=False)],
                                 step_tok=10_000)      # 40k characters a step
    assert notes == []
    assert [p["doc"]["name"] for p in steps[0]["pieces"]][:2] == ["a.txt", "b.txt"]
    assert all(sum(len(p["text"]) for p in s["pieces"]) <= 40_000 for s in steps)
    assert len(steps) >= 5 and "big.pdf, pages" in steps[-1]["label"]
    assert not any(p["doc"]["name"] == "ref.csv" for s in steps for p in s["pieces"])


def test_instructions_alone_are_one_step_and_knowledge_only_none(monkeypatch):
    steps, _ = ap.plan_steps("Be brief.", [], step_tok=10_000)
    assert len(steps) == 1 and steps[0]["label"] == "your instructions"
    assert ap.plan_steps("", [_doc("r.csv", "x", read=False)], step_tok=10_000)[0] == []
    # More than the budget: its best sections, not its start (test_agent_preset_select).
    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 250})
    steps, notes = ap.plan_steps("", [_doc("a.md", "# A\n\n" + "Words, words and words. " * 200)],
                                 step_tok=10_000, budget="quick")
    assert sum(len(p["text"]) for s in steps for p in s["pieces"]) <= 1000
    assert notes and notes[0].startswith("a.md: read ")


def test_a_step_is_sized_from_the_models_window():
    assert ap.step_tokens({"provider": "ollama", "input_ctx": 32768}) == 32768 // 2 - ap._PROMPT_TOKENS
    assert ap.step_tokens({"provider": "ollama"}) == 32768 // 2 - ap._PROMPT_TOKENS
    assert ap.step_tokens({"provider": "ollama", "input_ctx": 4096}) == 4000
    # However big the window, a call stays small: 16k of material, under ~20k with its prompt.
    assert ap.step_tokens({"provider": "anthropic", "input_ctx": 1_000_000}) == 16_000
    assert ap.step_tokens({"provider": "anthropic"}) == 16_000


def test_every_call_of_a_long_read_stays_under_20k_tokens():
    big = _doc("manual.md", _pdf_text(120))                 # ~240k characters: many steps
    step_tok = ap.step_tokens({"provider": "anthropic", "input_ctx": 1_000_000})
    steps, _ = ap.plan_steps("Be brief. " * 200, [big], step_tok)
    assert len(steps) > 3
    prompts = [ap.step_prompt(dict(_ARCH), "Be brief. " * 200, s, n, len(steps)) for n, s in enumerate(steps, 1)]
    system = ap._PROMPT_FILE.read_text(encoding="utf-8")
    assert max(len(system) + len(p) for p in prompts) // pdocs.CHARS_PER_TOKEN <= 20_000


def test_a_read_pauses_between_parts_unless_its_model_runs_here(monkeypatch):
    monkeypatch.delenv("FD_SETUP_PAUSE_S", raising=False)
    monkeypatch.delenv("FD_SETUP_TOKENS_PER_MIN", raising=False)
    assert ap._PAUSE == 5 and ap.PAUSES == (0, 1, 3, 5, 10, 20)
    assert ap.default_pause({"provider": "anthropic", "model": "claude-haiku-4-5"}) == 5
    assert ap.default_pause({"provider": "ollama", "model": "gemma4:31b-cloud"}) == 5
    assert ap.default_pause({"provider": "ollama", "model": "glm-5:cloud"}) == 5
    # … through the local daemon, as Ollama's cloud models are called:
    assert ap.default_pause({"provider": "ollama", "model": "gemma4:31b-cloud",
                             "base_url": "http://localhost:11434"}) == 5
    assert ap.default_pause({"provider": "ollama", "model": "qwen3:8b"}) == 0         # local Ollama
    assert ap.default_pause({"provider": "openai", "model": "m", "base_url": "http://localhost:1234/v1"}) == 0
    monkeypatch.setenv("FD_SETUP_PAUSE_S", "2")
    assert ap.default_pause({"provider": "anthropic", "model": "m"}) == 2
    monkeypatch.setenv("FD_SETUP_PAUSE_S", "0")
    assert ap.default_pause({"provider": "anthropic", "model": "m"}) == 0
    monkeypatch.delenv("FD_SETUP_PAUSE_S")
    monkeypatch.setenv("FD_SETUP_TOKENS_PER_MIN", "0")           # the old switch still means "don't wait"
    assert ap.default_pause({"provider": "anthropic", "model": "m"}) == 0
    monkeypatch.setenv("FD_SETUP_TOKENS_PER_MIN", "40000")
    assert ap.default_pause({"provider": "anthropic", "model": "m"}) == 5


def test_the_persons_pause_wins_over_the_readers(monkeypatch):
    monkeypatch.delenv("FD_SETUP_PAUSE_S", raising=False)
    cloud, local = {"provider": "anthropic", "model": "m"}, {"provider": "ollama", "model": "qwen3:8b"}
    assert ap.pause_of(cloud, ap.ReadJob(id="j", owner="o")) == 5            # not chosen: the reader's
    assert ap.pause_of(cloud, ap.ReadJob(id="j", owner="o", pause=0)) == 0   # "None" is a choice
    assert ap.pause_of(cloud, ap.ReadJob(id="j", owner="o", pause=20)) == 20
    assert ap.pause_of(local, ap.ReadJob(id="j", owner="o", pause=3)) == 3
    assert ap.pause_of(cloud, object()) == 5                                 # an exam has no choice of its own


async def test_a_part_waits_the_pause_after_the_one_before_ended_and_the_wait_shows(monkeypatch):
    monkeypatch.setattr(ap, "_NEXT_CALL", {})
    monkeypatch.setattr(ap, "pause_of", lambda _reader, job: job.pause)
    cloud = {"provider": "anthropic", "model": "m"}
    job = ap.ReadJob(id="j", owner="o", pause=0.3)
    start = time.monotonic()
    await ap._pace(cloud, job)                                   # the first goes at once …
    assert time.monotonic() - start < 0.1 and job.waiting is None
    await asyncio.sleep(0.2)                                     # … takes a while to answer …
    ap._paced(cloud, job)
    ended = time.monotonic()
    second = asyncio.create_task(ap._pace(cloud, job))           # … and the next starts 0.3 s after it ended
    await asyncio.sleep(0.05)
    assert job.waiting and job.waiting["why"] == "pacing" and job.waiting["until"] > time.time()
    await second
    assert time.monotonic() - ended >= 0.25 and job.waiting is None
    none = ap.ReadJob(id="n", owner="o", pause=0)
    ap._paced(cloud, job)
    start = time.monotonic()
    await ap._pace(cloud, none)                                  # a read with no pause never waits
    assert time.monotonic() - start < 0.05


async def test_a_reads_calls_are_paused_and_its_pause_is_kept(deck, monkeypatch):
    paced: list[float | None] = []
    monkeypatch.setattr(ap, "_NEXT_CALL", {})
    real = ap.pause_of

    def quick(reader, job):
        paced.append(job.pause)
        return real(reader, job) and 0.01
    monkeypatch.setattr(ap, "pause_of", quick)
    _model(monkeypatch, json.dumps(_REPLY))
    job = await _prepare(BOB, [("policy.txt", b"Refunds within 14 days.")], pause=10)
    assert job["state"] == "done" and job["pause"] == 10 and paced and set(paced) == {10}
    kept = json.loads((ap._folder(ap._JOBS[job["id"]]) / ap._JOB_FILE).read_text(encoding="utf-8"))
    assert ap._job_from(kept).pause == 10                                   # a restart goes on with it
    unsaid = await _prepare(BOB, [("policy.txt", b"Refunds within 14 days.")])
    assert unsaid["pause"] is None
    r = await _start(BOB, [], "Be brief.", pause=7)                         # not one of the choices
    assert r.status_code == 422


# ── Reading ───────────────────────────────────────────────────────────


async def test_prepare_reads_with_the_owners_model_and_keeps_the_documents(deck, monkeypatch):
    calls = _model(monkeypatch, json.dumps(_REPLY))
    job = await _prepare(BOB, [("policy.txt", b"Refunds within 14 days."), ("prices.txt", b"Basic plan 10 EUR.")])
    assert job["state"] == "done", job
    body = job["result"]
    assert len(calls) == 1 and calls[0]["owner"] == BOB and "Customer Support" in calls[0]["user"]
    assert "Refunds within 14 days." in calls[0]["user"] and "Be brief." in calls[0]["user"]
    assert "Reading in parts" not in calls[0]["user"]
    # Every document has a knowledge entry; the invented one is gone.
    assert [k["doc"] for k in body["preset"]["knowledge"]] == ["policy.txt", "prices.txt"]
    assert body["preset"]["knowledge"][1] == {"doc": "prices.txt", "title": "prices", "summary": ""}
    assert [d["name"] for d in body["docs"]] == ["policy.txt", "prices.txt"] and body["steps"] == 1
    assert body["tokens"] == 100 and job["tokens"] == 100
    assert [d["name"] for d in ap.load_docs(BOB, body["id"])] == ["policy.txt", "prices.txt"]
    assert ap.load_docs(CAROL, body["id"]) == []


async def test_the_persons_notes_reach_the_model_and_fill_a_missing_summary(deck, monkeypatch):
    calls = _model(monkeypatch, json.dumps(_REPLY))
    notes = [{"description": "Our EU refund policy, 2026", "usage": "rules"},
             {"description": "Price list for the Basic plan", "usage": "bogus"}]
    job = await _prepare(BOB, [("policy.txt", b"Refunds within 14 days."), ("prices.txt", b"Basic 10 EUR.")],
                         notes=notes)
    body = job["result"]
    prompt = calls[0]["user"]
    assert "### policy.txt\nThe owner says: Our EU refund policy, 2026\nUse it as: rules and policies" in prompt
    assert "### prices.txt\nThe owner says: Price list for the Basic plan\nBasic 10 EUR." in prompt
    assert [(d["description"], d["usage"], d["origin"]) for d in body["docs"]] == [
        ("Our EU refund policy, 2026", "rules", "upload"), ("Price list for the Basic plan", "auto", "upload")]
    assert [k["summary"] for k in body["preset"]["knowledge"]] == ["How refunds work.", "Price list for the Basic plan"]
    assert ap.load_docs(BOB, body["id"])[0]["usage"] == "rules"


async def test_a_long_document_is_read_in_steps_and_the_parts_merged(deck, monkeypatch):
    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}   # 8k-token steps

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    merged = {**_REPLY, "rules": [{"text": "Merged rule."}],
              "knowledge": [{"doc": "big.md", "title": "The big one", "summary": "All of it."}]}
    part = {"rules": [{"text": "A rule from a part."}], "knowledge": [{"doc": "big.md", "title": "Big", "summary": "Some."}]}
    replies = [json.dumps(part)] * 3 + [json.dumps(merged)]
    calls = _model(monkeypatch, *replies)
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])       # ~80k characters: 3 steps
    assert job["state"] == "done", job
    reads = [c for c in calls if "Merging an agent setup" not in c["system"]]
    merges = [c for c in calls if "Merging an agent setup" in c["system"]]
    assert len(reads) == 3 and len(merges) == 1 and job["steps"] == 3
    assert "This is part 2 of 3" in reads[1]["user"] and "Be brief." not in reads[1]["user"]
    assert "### big.md — pages" in reads[0]["user"] and "(part 1 of 3 of this document)" in reads[0]["user"]
    assert job["result"]["preset"]["rules"] == [{"text": "Merged rule.", "always": False,
                                                 "source": {"doc": "instructions", "section": ""}}]
    assert job["result"]["preset"]["knowledge"][0]["title"] == "The big one"
    assert job["result"]["tokens"] == 400
    assert job["result"]["found"]["rules"] == 1                          # the parts' one rule, found three times


def test_a_merge_that_copied_one_parts_summary_gets_all_of_them():
    parts = [ap.normalise({"knowledge": [{"doc": "h.md", "title": "Handbook", "summary": "Quotes and approvals."}]}),
             ap.normalise({"knowledge": [{"doc": "h.md", "title": "Handbook", "summary": "Monthly close."}]})]
    copied = ap.normalise({"knowledge": [{"doc": "h.md", "title": "Handbook", "summary": "Quotes and approvals."}]})
    assert ap.whole_summaries(copied, parts)["knowledge"][0]["summary"] == "Quotes and approvals. Monthly close."
    rewritten = ap.normalise({"knowledge": [{"doc": "h.md", "title": "Handbook", "summary": "The whole handbook."}]})
    assert ap.whole_summaries(rewritten, parts)["knowledge"][0]["summary"] == "The whole handbook."


async def test_a_step_that_cant_be_read_is_skipped_and_none_readable_fails(deck, monkeypatch):
    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    good = json.dumps({"rules": [{"text": "Kept."}]})
    _model(monkeypatch, "no", "still no", good, good, good)   # part 1 fails twice; then the rest
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    assert job["state"] == "done"
    assert any(w.startswith("Part 1 of 3") for w in job["result"]["preset"]["warnings"])
    assert [r["text"] for r in job["result"]["preset"]["rules"]] == ["Kept."]

    _model(monkeypatch, "no")
    job = await _prepare(BOB, [("p.txt", b"Refunds.")])
    assert job["state"] == "error" and "couldn't be read" in job["error"]
    assert ap.load_docs(BOB, job["id"]) == []


async def test_running_out_of_training_allowance_keeps_what_was_read(deck, monkeypatch):
    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    calls = _model(monkeypatch, json.dumps({"rules": [{"text": "From part one."}]}))
    checks = {"n": 0}

    async def spent_after_first(_uid, *_a, **_k):
        checks["n"] += 1
        return checks["n"] > 1        # the check before reading is fine, the one before part 2 isn't

    monkeypatch.setattr(ap, "_training_spent", spent_after_first)
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    assert job["state"] == "done" and len(calls) == 1
    assert any("training allowance ran out after part 1 of 3" in w for w in job["result"]["preset"]["warnings"])
    assert job["result"]["preset"]["rules"][0]["text"] == "From part one."


async def test_reading_documents_spends_the_training_allowance(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24376)
    seen: list[tuple[bool, bool]] = []

    async def fake_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        seen.append((usage_quota.in_training(), usage_quota.agent_training(slug)))
        await usage_quota.record_tokens(deck, owner_id, 100)      # as the owner's model counts its call
        return ModelReply(json.dumps(_REPLY), 100)

    monkeypatch.setattr(ap, "model_reply", fake_call)
    job = await _prepare(BOB, [("p.txt", b"Refunds.")], agent=slug)
    assert job["state"] == "done" and seen and all(seen)
    day = usage_quota.today()
    # On the training allowance, not the day's own tokens.
    assert (await deck.get_training_usage(BOB, day))["tokens"] == 100 * len(seen)
    assert (await deck.get_daily_usage(BOB, day))["tokens"] == 0
    assert not usage_quota.in_training()


async def test_knowledge_only_documents_cost_nothing(deck, monkeypatch):
    calls = _model(monkeypatch, json.dumps(_REPLY))

    async def no_tier(_uid, prefer=()):
        return None

    monkeypatch.setattr(ap, "_resolve_tier", no_tier)       # not needed: nothing is read
    staged = (await _stage(BOB, [("prices.csv", b"plan,price\nBasic,10\n")]))["docs"]
    r = await _start(BOB, [{"id": staged[0]["id"], "usage": "reference", "read": False,
                            "description": "Price list"}], instructions="")
    job = await _wait(BOB, r.json()["id"])
    assert job["state"] == "done" and calls == [] and job["result"]["steps"] == 0
    assert job["result"]["preset"]["knowledge"] == [{"doc": "prices.csv", "title": "prices", "summary": "Price list"}]
    assert job["result"]["docs"][0]["read"] is False


async def test_a_read_can_be_stopped_and_only_its_owner_follows_it(deck, monkeypatch):
    started = asyncio.Event()

    async def slow_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        started.set()
        await asyncio.sleep(30)
        return ModelReply(json.dumps(_REPLY), 100)

    monkeypatch.setattr(ap, "model_reply", slow_call)
    staged = (await _stage(BOB, [("p.txt", b"Refunds.")]))["docs"]
    job_id = (await _start(BOB, [{"id": staged[0]["id"]}])).json()["id"]
    await asyncio.wait_for(started.wait(), 5)
    async with _client() as c:
        assert (await c.get(f"/fd/agent-preset/prepare/{job_id}", headers=_auth(CAROL))).status_code == 404
        r = await c.delete(f"/fd/agent-preset/prepare/{job_id}", headers=_auth(BOB))
    assert r.json()["state"] == "cancelled"
    assert ap.load_docs(BOB, job_id) == []


# ── In the background ─────────────────────────────────────────────────


def _gated(monkeypatch, reply: dict) -> asyncio.Event:
    """The model answers *reply* once the returned gate is open."""
    gate = asyncio.Event()

    async def fake_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        await gate.wait()
        return ModelReply(json.dumps(reply), 100)

    monkeypatch.setattr(ap, "model_reply", fake_call)
    return gate


async def _latest(uid: str, slug: str) -> dict | None:
    async with _client() as c:
        r = await c.get(f"/fd/agent-preset/prepare?agent={slug}", headers=_auth(uid))
    assert r.status_code == 200, r.text
    return r.json()["job"]


async def test_a_read_outlives_the_dialog_rings_the_bell_and_waits_for_its_review(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24371)
    gate = _gated(monkeypatch, _REPLY)
    staged = (await _stage(BOB, [("policy.txt", b"Refunds within 14 days.")]))["docs"]
    r = await _start(BOB, [{"id": staged[0]["id"]}], agent=slug, budget="quick", focus="refunds")
    job = ap._JOBS[r.json()["id"]]
    assert (job.agent, job.agent_name, job.budget, job.focus) == (slug, "Helpdesk", "quick", "refunds")
    running = await _latest(BOB, slug)
    assert running["id"] == job.id and running["state"] == "running" and running["docs"] == [
        {"name": "policy.txt", "read": True}]
    job.watched = 0                         # the dialog was closed
    gate.set()
    await job.task
    assert job.state == "done"
    folder = ap._folder(job)
    assert json.loads((folder / "job.json").read_text())["state"] == "done" and (folder / "result.json").is_file()
    (bell,) = await deck.list_notifications(BOB)
    assert (bell["type"], bell["ref_type"], bell["ref_id"]) == ("agent_setup", "agent_setup", slug)
    assert bell["title"] == "Helpdesk's way of working is ready to review"
    assert await deck.list_notifications(CAROL) == []
    # Opening the dialog again — after Flight Deck forgot it, from disk — goes straight to the review.
    ap._JOBS.clear()
    done = await _latest(BOB, slug)
    assert done["id"] == job.id and done["state"] == "done" and done["result"]["preset"]["rules"]
    assert await _latest(CAROL, slug) is None
    # Applied, it is gone.
    r = await _apply(BOB, slug, {**done["result"]["preset"], "id": job.id})
    assert r.status_code == 200, r.text
    assert await _latest(BOB, slug) is None and job.id not in ap._JOBS


async def test_a_read_someone_follows_rings_no_bell(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24372)
    _model(monkeypatch, json.dumps(_REPLY))
    job = await _prepare(BOB, [("policy.txt", b"Refunds.")], agent=slug)
    assert job["state"] == "done" and await deck.list_notifications(BOB) == []


async def test_a_read_that_stopped_with_flight_deck_goes_on_from_where_it_was(deck, monkeypatch):
    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}   # 8k-token steps: 3 of them

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    slug = await _spawn(BOB, "Helpdesk", 24373)
    calls: list[dict] = []
    second = asyncio.Event()

    async def fake_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        calls.append({"system": system, "user": user, "training": usage_quota.in_training()})
        if len(calls) == 2 and not second.is_set():
            second.set()
            await asyncio.sleep(30)          # Flight Deck stops during part 2
        return ModelReply(json.dumps({"rules": [{"text": f"Rule from call {len(calls)}."}]}), 100)

    monkeypatch.setattr(ap, "model_reply", fake_call)
    staged = (await _stage(BOB, [("big.md", _pdf_text(40).encode())]))["docs"]
    r = await _start(BOB, [{"id": staged[0]["id"]}], agent=slug)
    job = ap._JOBS[r.json()["id"]]
    await asyncio.wait_for(second.wait(), 5)
    job.task.cancel()                        # a shutdown: nobody pressed Stop
    with pytest.raises(asyncio.CancelledError):
        await job.task
    folder = ap._folder(job)
    on_disk = json.loads((folder / "job.json").read_text())
    assert on_disk["state"] == "running" and on_disk["step"] == 2 and on_disk["steps"] == 3
    assert (folder / "parts" / "1.json").is_file() and not (folder / "parts" / "2.json").exists()
    assert [d["name"] for d in ap.load_docs(BOB, job.id)] == ["big.md"]

    # It goes on with a model that takes half as much at once: the rest is cut again to fit it.
    async def smaller_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 4000 * 2 + 2 * ap._PROMPT_TOKENS}

    monkeypatch.setattr(ap, "_resolve_tier", smaller_tier)
    ap._JOBS.clear()
    calls.clear()
    assert await ap.resume_reads(delay=0) == 1
    again = ap._JOBS[job.id]
    await again.task
    assert again.state == "done", again.error
    reads = [c for c in calls if "Merging an agent setup" not in c["system"]]
    merges = [c for c in calls if "Merging an agent setup" in c["system"]]
    assert again.steps > 3 and len(reads) == again.steps - 1                   # part 1 isn't read twice
    assert f"This is part 2 of {again.steps}" in reads[0]["user"]
    assert all(len(r["user"].split("## The owner's documents\n", 1)[1]) <= 4000 * 4 + 200 for r in reads)
    assert len(merges) == 1 and "Rule from call 1." in merges[0]["user"]       # but what it found is kept
    assert all(c["training"] for c in calls)                                   # still teaching it
    assert any("Flight Deck restarted" in w for w in again.result["preset"]["warnings"])
    assert await ap.resume_reads(delay=0) == 0                                 # nothing left to go on with


async def test_stop_drops_a_read_and_a_new_one_replaces_the_agents_earlier(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24374)
    other = await _spawn(BOB, "Sales", 24375)
    gate = _gated(monkeypatch, _REPLY)
    staged = (await _stage(BOB, [("a.txt", b"A."), ("b.txt", b"B."), ("c.txt", b"C.")]))["docs"]
    first = ap._JOBS[(await _start(BOB, [{"id": staged[0]["id"]}], agent=slug)).json()["id"]]
    sales = ap._JOBS[(await _start(BOB, [{"id": staged[1]["id"]}], agent=other)).json()["id"]]
    second = ap._JOBS[(await _start(BOB, [{"id": staged[2]["id"]}], agent=slug)).json()["id"]]
    with pytest.raises(asyncio.CancelledError):
        await first.task
    assert first.state == "cancelled" and ap.load_docs(BOB, first.id) == []     # replaced, for the same agent
    assert sales.state == "running"                                             # another agent's goes on
    gate.set()
    await asyncio.gather(sales.task, second.task)
    # Put away unreviewed, it is gone; so is the one Stop stopped.
    async with _client() as c:
        r = await c.delete(f"/fd/agent-preset/prepare/{second.id}", headers=_auth(BOB))
    assert r.json()["state"] == "cancelled" and ap.load_docs(BOB, second.id) == []
    assert await _latest(BOB, slug) is None and (await _latest(BOB, other))["id"] == sales.id


async def test_one_persons_reads_share_their_pace(monkeypatch):
    monkeypatch.setattr(ap, "_NEXT_CALL", {})
    monkeypatch.setattr(ap, "pause_of", lambda _reader, job: job.pause)
    cloud = {"provider": "anthropic", "model": "m"}
    a, b, c = (ap.ReadJob(id="a", owner="o", pause=0.3), ap.ReadJob(id="b", owner="o", pause=0.3),
               ap.ReadJob(id="c", owner="p", pause=0.3))
    await ap._pace(cloud, a)
    start = time.monotonic()
    await ap._pace(cloud, c)                                     # someone else's: at once
    assert time.monotonic() - start < 0.1
    await ap._pace(cloud, b)                                     # the same person's other read waits its turn
    assert time.monotonic() - start >= 0.25


async def test_prepare_needs_something_to_read(deck, monkeypatch):
    _model(monkeypatch, json.dumps(_REPLY))
    assert (await _start(BOB, [], instructions="  ")).status_code == 400
    r = await _start(BOB, [{"id": "0" * 24}], instructions="")
    assert r.status_code == 400 and "gone" in r.json()["detail"]


async def test_prepare_without_a_model_or_allowance(deck, monkeypatch):
    _model(monkeypatch, json.dumps(_REPLY))

    async def no_tier(_uid, prefer=()):
        return None

    monkeypatch.setattr(ap, "_resolve_tier", no_tier)
    assert (await _start(BOB, [])).status_code == 409

    async def spent(_uid, *_a, **_k):
        return True

    monkeypatch.setattr(ap, "_training_spent", spent)
    r = await _start(BOB, [])
    assert r.status_code == 429 and "training allowance" in r.json()["detail"]


async def test_prepare_needs_a_session(deck):
    async with _client() as c:
        r = await c.post("/fd/agent-preset/prepare", json={"instructions": "x"})
    assert r.status_code == 401


async def test_the_agent_being_set_up_frames_the_read_and_must_be_ones_own(deck, monkeypatch):
    calls = _model(monkeypatch, json.dumps(_REPLY))
    slug = await _spawn(BOB, "Helpdesk", 24302)
    job = await _prepare(BOB, [("p.txt", b"Refunds.")], archetype="", agent=slug)
    assert job["state"] == "done" and "Customer Support" in calls[0]["user"]
    assert (await _start(CAROL, [], archetype="", agent=slug)).status_code == 404


async def test_the_reader_says_its_model_and_step(deck):
    async with _client() as c:
        r = await c.get("/fd/agent-preset/reader", headers=_auth(BOB))
    assert r.json() == {"model": "test-model", "step_tokens": ap.step_tokens(_TIER), "pause": 0,
                        "pauses": [0, 1, 3, 5, 10, 20], "via": "tiers", "note": "", "max_files": ap._MAX_FILES}


async def test_a_knowledge_build_reads_up_to_500_documents_100_in_studio(deck, monkeypatch):
    from captain_claw.flight_deck import creators

    studio = {"on": False}

    async def state(db, user):
        return dict(studio)

    monkeypatch.setattr(creators, "studio_state", state)
    docs = [{"id": f"d{i}"} for i in range(ap.STUDIO_MAX_FILES + 1)]
    async with _client() as c:
        assert (await c.get("/fd/agent-preset/reader", headers=_auth(BOB))).json()["max_files"] == 500
        # Past 500 the request itself is refused; 101 are read (here: all gone, so nothing to read).
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB), json={"docs": [{"id": "x"}] * 501})
        assert r.status_code == 422
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB), json={"docs": docs})
        assert r.status_code == 400 and "gone" in r.json()["detail"]
        studio["on"] = True
        assert (await c.get("/fd/agent-preset/reader", headers=_auth(BOB))).json()["max_files"] == 100
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB), json={"docs": docs})
        assert r.status_code == 400 and "at most 100 documents in Studio" in r.json()["detail"]
    # One knowledge entry per document, as many as a build reads: none is dropped past 12.
    many = ap.normalise({"knowledge": [{"doc": f"doc{i}.md", "title": f"Doc {i}"} for i in range(300)]}, ap.CEILINGS)
    assert len(many["knowledge"]) == 300


# ── The agent's own model reads ───────────────────────────────────────

_HAIKU = {"provider": "anthropic", "model": "claude-haiku-4-5"}


def _own_model(monkeypatch, slug: str, *, ctx: int = 200000, available: bool = True, **entry) -> None:
    """Give *slug* its own model in its config.yaml (the real agent_reader
    reads it) and say whether it is running or asleep."""
    cfg = server.DATA_DIR / slug / "data" / "home-config-parent" / ".captain-claw" / "config.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"model": _HAIKU, "context": {"max_tokens": ctx}}), encoding="utf-8")
    if entry:
        reg = server._load_process_registry()
        reg[slug].update(entry)
        server._save_process_registry(reg)
    monkeypatch.setattr(ap, "agent_reader", _REAL_AGENT_READER)
    monkeypatch.setattr(ap.agent_idle, "is_available", lambda s: available)


_REAL_AGENT_READER = ap.agent_reader


def _agent_model(monkeypatch, *replies, up: bool = True) -> list[dict]:
    """The agent answers (its /api/llm/complete) with *replies* in turn —
    an exception is raised instead of answered; the calls it got."""
    calls: list[dict] = []

    async def fake_up(reader, job):
        return up

    async def fake_complete(reader, system, prompt, owner_id, max_tokens):
        calls.append({"agent": reader["agent"], "model": reader["model"], "user": prompt, "max_tokens": max_tokens})
        reply = replies[min(len(calls), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, ModelReply) else ModelReply(reply, 50)

    monkeypatch.setattr(ap, "_agent_up", fake_up)
    monkeypatch.setattr(ap, "_agent_complete", fake_complete)
    return calls


async def test_the_agent_reads_with_its_own_model(deck, monkeypatch):
    tier_calls = _model(monkeypatch, json.dumps(_REPLY))
    slug = await _spawn(BOB, "Helpdesk", 24303)
    _own_model(monkeypatch, slug)
    calls = _agent_model(monkeypatch, json.dumps(_REPLY))
    async with _client() as c:
        r = await c.get("/fd/agent-preset/reader", params={"agent": slug}, headers=_auth(BOB))
    assert r.json() == {"model": "claude-haiku-4-5", "via": "agent", "note": "", "pause": 0, "pauses": [0, 1, 3, 5, 10, 20],
                        "step_tokens": ap.step_tokens({"provider": "anthropic", "input_ctx": 200000}),
                        "max_files": ap._MAX_FILES}

    job = await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")], archetype="", agent=slug)
    assert job["state"] == "done" and job["model"] == "claude-haiku-4-5" and job["via"] == "agent"
    assert job["result"]["model"] == "claude-haiku-4-5" and job["tokens"] == 50
    assert calls and calls[0]["agent"] == slug and "Refunds within 14 days." in calls[0]["user"]
    assert tier_calls == []                     # the owner's model never ran
    async with _client() as c:                  # nor can another person ask about it
        r = await c.get("/fd/agent-preset/reader", params={"agent": slug}, headers=_auth(CAROL))
    assert r.status_code == 404


def test_an_agents_reader_follows_its_config(deck, tmp_path, monkeypatch):
    monkeypatch.setattr(ap, "agent_reader", _REAL_AGENT_READER)
    cfg = server.DATA_DIR / "a" / "data" / "home-config-parent" / ".captain-claw" / "config.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("model:\n  provider: ollama\n  model: qwen3:8b\ncontext:\n  max_tokens: 160000\n")
    local = ap.agent_reader("a", {"name": "A", "key_source": "byok"})
    assert local == {"agent": "a", "name": "A", "provider": "ollama", "model": "qwen3:8b", "base_url": "",
                     "input_ctx": 32768, "output_ctx": 0, "byok": True}   # a local Ollama window is clamped
    cfg.write_text("model:\n  provider: openai\n  model: q\n  max_tokens: 49152\ncontext:\n  max_tokens: 262144\n")
    assert ap.agent_reader("a", {})["output_ctx"] == 49152    # what the agent lets its model write
    cfg.write_text("model:\n  provider: ollama\n  model: glm-5:cloud\n")
    assert ap.agent_reader("a", {})["input_ctx"] == 0      # unknown: step_tokens' default
    cfg.write_text("model:\n  provider: ollama\n  model: gemma4:31b-cloud\ncontext:\n  max_tokens: 160000\n")
    assert ap.agent_reader("a", {})["input_ctx"] == 160000   # a -cloud tag runs on Ollama's servers
    cfg.unlink()
    assert ap.agent_reader("a", {"provider": "anthropic", "model": "m"})["model"] == "m"   # the registry, else
    assert ap.agent_reader("a", {}) is None


async def test_an_agent_thats_off_leaves_the_read_to_the_owners_model(deck, monkeypatch):
    tier_calls = _model(monkeypatch, json.dumps(_REPLY))
    slug = await _spawn(BOB, "Helpdesk", 24304)
    _own_model(monkeypatch, slug, available=False)
    async with _client() as c:
        r = await c.get("/fd/agent-preset/reader", params={"agent": slug}, headers=_auth(BOB))
    assert r.json()["model"] == "test-model" and r.json()["via"] == "tiers"
    assert "Helpdesk is switched off" in r.json()["note"]

    job = await _prepare(BOB, [("p.txt", b"Refunds.")], archetype="", agent=slug)
    assert job["state"] == "done" and job["via"] == "tiers" and len(tier_calls) == 1
    assert any("Helpdesk is switched off" in w for w in job["result"]["preset"]["warnings"])

    async def no_tier(_uid, prefer=()):
        return None

    monkeypatch.setattr(ap, "_resolve_tier", no_tier)
    r = await _start(BOB, [], "Be brief.", archetype="", agent=slug)
    assert r.status_code == 409 and "Switch it on" in r.json()["detail"]


async def test_an_agent_that_doesnt_answer_hands_over_to_the_owners_model(deck, monkeypatch):
    tier_calls = _model(monkeypatch, json.dumps(_REPLY))
    slug = await _spawn(BOB, "Helpdesk", 24305)
    _own_model(monkeypatch, slug)
    _agent_model(monkeypatch, json.dumps(_REPLY), up=False)
    job = await _prepare(BOB, [("p.txt", b"Refunds.")], archetype="", agent=slug)
    assert job["state"] == "done" and job["model"] == "test-model" and job["via"] == "tiers"
    assert len(tier_calls) == 1
    assert job["result"]["preset"]["warnings"][0].startswith("Helpdesk didn't answer, so test-model read")


async def test_an_agent_that_stops_answering_mid_read_hands_over(deck, monkeypatch):
    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    tier_calls = _model(monkeypatch, json.dumps(_REPLY))
    slug = await _spawn(BOB, "Helpdesk", 24306)
    _own_model(monkeypatch, slug, ctx=8000 * 2 + 2 * ap._PROMPT_TOKENS)
    calls = _agent_model(monkeypatch, json.dumps(_REPLY), ap._AgentGoneError("not answering"))
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())], archetype="", agent=slug)
    assert job["state"] == "done" and job["steps"] == 3
    assert len(calls) == 2 and len(tier_calls) >= 2     # part 1 by the agent; the rest by the owner's
    assert any("Helpdesk stopped answering, so test-model read the rest." == w
               for w in job["result"]["preset"]["warnings"])


async def test_an_agents_rest_call_carries_its_model_and_counts_its_tokens(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24307)
    reg = server._load_process_registry()
    reg[slug].update(web_port=24307, web_auth="tok-1", key_source="byok")
    server._save_process_registry(reg)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: True)
    counted: list[tuple] = []

    async def count(owner, tokens, byok):
        counted.append((owner, tokens, byok))

    monkeypatch.setattr(ap, "_count", count)
    seen: list[httpx.Request] = []
    answers = [httpx.Response(200, json={"ok": True, "content": "{}", "usage": {"prompt_tokens": 70,
                                                                                 "completion_tokens": 5}}),
               httpx.Response(500, json={"ok": False, "error": "litellm.RateLimitError: rate_limit_error",
                                         "retry_after": 7}),
               httpx.Response(503, json={"ok": False, "error": "no LLM provider"})]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answers[len(seen) - 1]

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    reader = ap.agent_reader(slug, reg[slug]) or {"agent": slug, "name": "Helpdesk", "model": "m"}
    reader = {**reader, "byok": True}

    assert await ap._agent_complete(reader, "sys", "material", BOB, 8000) == ModelReply("{}", 75, 70)
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/llm/complete" and seen[0].url.params["token"] == "tok-1"
    assert seen[0].url.port == 24307
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "material"}]
    assert body["max_tokens"] == 8000 and body["timeout"] == ap.call_timeout(8000)
    assert body["reasoning_effort"] == "off"     # a step needn't think: its thoughts would eat the answer
    assert counted == [(BOB, 75, True)]

    with pytest.raises(ap._ModelError) as busy:
        await ap._agent_complete(reader, "sys", "material", BOB, 8000)
    assert busy.value.wait == 7 and ap.is_busy(busy.value)
    with pytest.raises(ap._AgentGoneError):
        await ap._agent_complete(reader, "sys", "material", BOB, 8000)


# ── A busy model's server is waited out ───────────────────────────────


def _rate_limited(seconds: str) -> Exception:
    """A 429 carrying its response, as LiteLLM's RateLimitError does (``.response``
    with the server's headers) — without importing litellm, which reconfigures
    logging for every test after it."""
    return httpx.HTTPStatusError("Error", request=httpx.Request("POST", "https://api.example"),
                                 response=httpx.Response(429, headers={"retry-after": seconds}))


def test_busy_and_retry_after_are_read_from_the_error():
    from captain_claw.exceptions import LLMAPIError, is_busy, retry_after

    limited = _rate_limited("12")
    wrapped = LLMAPIError("anthropic API call failed: Error", status_code=429)
    wrapped.__context__ = limited            # what LiteLLMProvider's raise inside `except` leaves
    assert is_busy(wrapped) and retry_after(wrapped) == 12.0
    assert is_busy(LLMAPIError("Overloaded", status_code=529))
    assert is_busy("AnthropicException - {\"type\":\"rate_limit_error\"}")
    assert not is_busy(LLMAPIError("invalid x-api-key", status_code=401))
    assert retry_after(ValueError("no response")) is None


def _busy_then(monkeypatch, *replies) -> list[int]:
    """The owner's model: a busy server for every Exception in *replies*,
    else the reply; waits take no time. The calls."""
    calls: list[int] = []

    async def fake_call(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        calls.append(1)
        reply = replies[min(len(calls), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return ModelReply(reply, 100)

    monkeypatch.setattr(ap, "model_reply", fake_call)
    monkeypatch.setattr(ap, "_WAITS", (0, 0, 0))
    return calls


async def test_a_busy_model_is_waited_out(deck, monkeypatch):
    from captain_claw.exceptions import LLMAPIError
    limited = LLMAPIError("anthropic API call failed: litellm.RateLimitError", status_code=429)
    calls = _busy_then(monkeypatch, limited, limited, json.dumps(_REPLY))
    job = await _prepare(BOB, [("p.txt", b"Refunds.")])
    assert job["state"] == "done" and len(calls) == 3 and job["waiting"] is None
    assert job["result"]["preset"]["rules"]


async def test_a_wait_shows_on_the_job_until_it_ends(deck, monkeypatch):
    from captain_claw.exceptions import LLMAPIError
    calls = _busy_then(monkeypatch, LLMAPIError("rate limit", status_code=429), json.dumps(_REPLY))
    monkeypatch.setattr(ap, "_WAITS", (0.3,))
    staged = (await _stage(BOB, [("p.txt", b"Refunds.")]))["docs"]
    r = await _start(BOB, [{"id": staged[0]["id"]}])
    seen = None
    async with _client() as c:
        for _ in range(100):
            view = (await c.get(f"/fd/agent-preset/prepare/{r.json()['id']}", headers=_auth(BOB))).json()
            if view["waiting"]:
                seen = view["waiting"]
                break
            await asyncio.sleep(0.01)
    assert seen and seen["why"] == "busy" and seen["model"] == "test-model" and seen["until"] > time.time() - 1
    assert (await _wait(BOB, r.json()["id"]))["state"] == "done" and len(calls) == 2


async def test_a_model_still_busy_stops_the_read_and_keeps_what_was_read(deck, monkeypatch):
    from captain_claw.exceptions import LLMAPIError

    async def small_tier(_uid, prefer=()):
        return {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    limited = LLMAPIError("rate_limit_error", status_code=429)
    calls = _busy_then(monkeypatch, json.dumps(_REPLY), limited)
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    assert job["state"] == "done" and job["steps"] == 3
    assert len(calls) == 1 + 1 + len(ap._WAITS)          # part 1, then part 2 tried and waited for
    assert any("test-model was still rate-limited or overloaded after waiting, so parts 2–3 weren't read." in w
               for w in job["result"]["preset"]["warnings"])
    assert job["result"]["preset"]["rules"]               # part 1's findings are kept

    _busy_then(monkeypatch, limited)
    job = await _prepare(BOB, [("p.txt", b"Refunds.")])
    assert job["state"] == "error" and "still rate-limited or overloaded" in job["error"]


async def test_a_refused_call_is_not_waited_for(deck, monkeypatch):
    from captain_claw.exceptions import LLMAPIError
    calls = _busy_then(monkeypatch, LLMAPIError("invalid x-api-key", status_code=401))
    job = await _prepare(BOB, [("p.txt", b"Refunds.")])
    assert job["state"] == "error" and len(calls) == 1 and "invalid x-api-key" in job["error"]


# ── Agent side: /api/llm/complete takes the setup's timeout ───────────


class _TimedProvider:
    request_timeout = None

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.seen: list = []                 # shared by shallow copies

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        from captain_claw.llm import LLMResponse
        self.seen.append(self.request_timeout)
        if self.fail:
            raise self.fail
        return LLMResponse(content="{}", model="m", usage={"total_tokens": 3}, finish_reason="stop")


class _JsonRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


async def test_llm_complete_takes_a_timeout_for_this_call_only():
    import types

    from captain_claw.web_server import WebServer
    shared = _TimedProvider()
    web = WebServer.__new__(WebServer)
    web.agent = types.SimpleNamespace(provider=shared)
    resp = await web._llm_complete(_JsonRequest({"messages": [{"role": "user", "content": "x"}], "timeout": 300}))
    assert resp.status == 200 and shared.seen == [300.0] and shared.request_timeout is None


async def test_llm_complete_says_how_long_a_busy_server_asked_to_wait():
    import types

    from captain_claw.exceptions import LLMAPIError
    from captain_claw.web_server import WebServer
    wrapped = LLMAPIError("anthropic API call failed: litellm.RateLimitError: Error", status_code=429)
    wrapped.__context__ = _rate_limited("9")
    web = WebServer.__new__(WebServer)
    web.agent = types.SimpleNamespace(provider=_TimedProvider(fail=wrapped))
    resp = await web._llm_complete(_JsonRequest({"messages": [{"role": "user", "content": "x"}]}))
    data = json.loads(resp.text)
    assert resp.status == 500 and data["ok"] is False and data["retry_after"] == 9.0
    assert "RateLimitError" in data["error"]


async def test_llm_complete_sets_how_hard_the_model_thinks_for_one_call(monkeypatch):
    """A setup read asks for ``reasoning_effort: off``: a hybrid model's
    thoughts count against the answer's max_tokens. The level reaches that
    request only; a call that doesn't ask leaves the model's own setting."""
    import types

    from captain_claw.llm import OllamaProvider
    from captain_claw.vastai import wake
    from captain_claw.web_server import WebServer

    async def _no_wake(base_url):
        return None

    monkeypatch.setattr(wake, "maybe_wake_instance", _no_wake)
    monkeypatch.delenv("CLAW_OLLAMA_THINK", raising=False)
    sent: list = []   # each request's ``think``

    def _ollama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body.get("think"))
        return httpx.Response(200, json={
            "model": body["model"], "message": {"role": "assistant", "content": "{}"},
            "done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 1,
        })

    shared = OllamaProvider(model="qwen3:8b", base_url="http://ollama.test:11434", think=True)
    shared.client = httpx.AsyncClient(transport=httpx.MockTransport(_ollama))
    web = WebServer.__new__(WebServer)
    web.agent = types.SimpleNamespace(provider=shared)
    req = {"messages": [{"role": "user", "content": "Rules, as JSON."}], "max_tokens": 256}
    for extra in ({"reasoning_effort": "off"}, {}, {"reasoning_effort": "auto"}):
        resp = await web._llm_complete(_JsonRequest({**req, **extra}))
        assert resp.status == 200 and json.loads(resp.text)["content"] == "{}"
    assert sent == [False, True, True] and shared.think is True
    await shared.client.aclose()


# ── A thinking model, a cut-off answer, the model's own count ─────────


def _small_tier(monkeypatch) -> dict:
    """The owner's model with an 8k-token step: _pdf_text(40) reads in 3."""
    tier = {**_TIER, "input_ctx": 8000 * 2 + 2 * ap._PROMPT_TOKENS}

    async def small_tier(_uid, prefer=()):
        return tier

    monkeypatch.setattr(ap, "_resolve_tier", small_tier)
    return tier


async def test_reading_asks_a_thinking_model_not_to_think(deck, monkeypatch):
    """Pulling rules out of material needs no deliberation, and a hybrid
    model's thoughts count against the answer's max_tokens — Qwen 3.8 spent
    whole steps thinking. The owner's model is asked for thinking off too
    (FD_SETUP_REASONING picks another level; auto, the model's own)."""
    from captain_claw.llm import reasoning
    levels: list = []

    async def fake_reply(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        levels.append(reasoning.requested_effort())
        return ModelReply(json.dumps(_REPLY), 100)

    monkeypatch.setattr(ap, "model_reply", fake_reply)
    job = await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")])
    assert job["state"] == "done" and levels == ["off"]
    assert reasoning.requested_effort() is None          # for that call only

    monkeypatch.setenv("FD_SETUP_REASONING", "low")
    assert ap.read_effort() == "low"
    monkeypatch.setenv("FD_SETUP_REASONING", "auto")
    assert ap.read_effort() is None
    await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")])
    assert levels == ["off", None]


async def test_an_answer_cut_off_by_thinking_says_so(deck, monkeypatch):
    """A model that spends all its max_tokens thinking (one that can't stop,
    or an agent from before it could be asked) is asked once more, told not
    to; cut off again, the review says what happened instead of "couldn't be
    read"."""
    tier = _small_tier(monkeypatch)
    thinking = ModelReply("", 8000, 9000, "length", "Let me think about the refund rules first…")
    good = ModelReply(json.dumps({"rules": [{"text": "Kept."}]}), 100)
    replies = [thinking, thinking, good, good, good]
    calls: list[int] = []

    async def fake_reply(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        calls.append(max_tokens)
        return replies[min(len(calls), len(replies)) - 1]

    monkeypatch.setattr(ap, "model_reply", fake_reply)
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    room = ap.out_tokens(tier)
    assert job["state"] == "done" and calls[:2] == [room, room] and room > 8000
    [cut] = [w for w in job["result"]["preset"]["warnings"] if w.startswith("Part 1 of 3")]
    assert f"couldn't be read: test-model used up its {room:,} tokens thinking before it finished answering" in cut
    assert [r["text"] for r in job["result"]["preset"]["rules"]] == ["Kept."]

    replies[:] = [thinking]
    job = await _prepare(BOB, [("p.txt", b"Refunds.")])
    assert job["state"] == "error"
    assert job["error"] == (f"Couldn't read the material with test-model: it used up its {room:,} tokens "
                            "thinking before it finished answering.")


def test_a_step_answer_gets_all_the_room_its_model_allows(monkeypatch):
    """Not a fixed 8k: the window's room after the step, within what the
    model may write in one answer, up to the ceiling."""
    monkeypatch.setattr(ap, "_OUT_LEARNED", {})
    own = {"agent": "a", "provider": "openai", "model": "q", "input_ctx": 262144, "output_ctx": 49152}
    assert ap.out_tokens(own) == 49152                       # the agent's own model.max_tokens
    assert ap.out_tokens({"provider": "anthropic", "model": "m"}) == ap._OUT_UNKNOWN   # 128k window, says nothing
    assert ap.out_tokens({"provider": "ollama", "model": "m"}) == 32768 - ap.step_tokens(
        {"provider": "ollama"}) - ap._PROMPT_TOKENS          # a 32k window: what's left after the step
    assert ap.out_tokens({**own, "output_ctx": 200000}) == ap._OUT_CEILING
    assert ap.out_tokens({**own, "output_ctx": 16384}) == 16384   # the tier's own limit stands …
    assert ap.out_tokens({**own, "output_ctx": 4096}) == ap._OUT_FLOOR   # … but not under the old 8k
    assert ap.out_tokens({"model": "m", "input_ctx": 9000}) == ap._OUT_FLOOR   # a tiny window: as before
    ap._OUT_LEARNED[ap._model_key(own)] = 4096
    assert ap.out_tokens(own) == 4096                        # unless its server said so
    assert ap.call_timeout(0) == ap._CALL_TIMEOUT
    assert ap._CALL_TIMEOUT < ap.call_timeout(8000) < ap.call_timeout(32000) <= ap._CALL_TIMEOUT_MAX
    assert ap.call_timeout(10**6) == ap._CALL_TIMEOUT_MAX


def test_a_servers_refusal_of_a_long_answer_is_read():
    said = {
        "litellm.BadRequestError: AnthropicException - {\"type\":\"error\",\"error\":{\"type\":"
        "\"invalid_request_error\",\"message\":\"max_tokens: 65536 > 64000, which is the maximum allowed "
        "number of output tokens for claude-haiku-4-5\"}}": 64000,
        "max_tokens is too large: 49152. This model supports at most 16384 completion tokens, whereas you "
        "provided 49152.": 16384,
        "Invalid max_tokens value, the valid range of max_tokens is [1, 8192]": 8192,
        "Parameter max_output_tokens must be less than or equal to 32768": 32768,
        "max_tokens is too large for this model": 0,
    }
    for text, limit in said.items():
        assert ap.output_limit(Exception(text)) == limit, text
    for other in ("This model's maximum context length is 32768 tokens. However, you requested 49152 output "
                  "tokens and your prompt contains 20000 input tokens",
                  "litellm.RateLimitError: rate_limit_error", "connection refused", ""):
        assert ap.output_limit(Exception(other)) is None, other


async def test_a_model_that_writes_less_is_asked_for_what_it_allows(deck, monkeypatch):
    """A server that refuses the answer's length gets what it says it
    allows, on that call and every one after — the read goes on."""
    tier = _small_tier(monkeypatch)
    monkeypatch.setattr(ap, "_OUT_LEARNED", {})
    calls: list[int] = []

    async def fake_reply(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        calls.append(max_tokens)
        if max_tokens > 8192:
            raise RuntimeError("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]")
        return ModelReply(json.dumps({"rules": [{"text": "Kept."}]}), 100)

    monkeypatch.setattr(ap, "model_reply", fake_reply)
    job = await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")])
    assert job["state"] == "done" and calls == [ap.out_tokens({**tier, "model": "other"}), 8192]
    assert ap.out_tokens(tier) == 8192
    job = await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")])
    assert job["state"] == "done" and calls[2:] == [8192]     # learned: no second refusal


async def test_a_part_whose_answer_was_cut_off_says_so(deck, monkeypatch):
    """The whole items before the cut are kept, and the review says the part
    may be missing what came after — not silently."""
    _small_tier(monkeypatch)
    cut = ModelReply('{"rules": [{"text": "Kept."}, {"text": "Refunds wit', 11000, 9000, "length")

    async def fake_reply(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        return cut

    monkeypatch.setattr(ap, "model_reply", fake_reply)
    job = await _prepare(BOB, [("p.txt", b"Refunds within 14 days.")])
    assert job["state"] == "done"
    assert [r["text"] for r in job["result"]["preset"]["rules"]] == ["Kept."]
    [said] = [w for w in job["result"]["preset"]["warnings"] if "was cut off" in w]
    assert said.startswith("Part 1 of 1") and "may be missing" in said


def test_a_cut_off_answer_is_told_apart_from_thinking():
    from captain_claw.flight_deck.file_library import cut_off
    started = '{"rules": [{"text": "Refunds wit'                 # most of 8,000 tokens went elsewhere
    assert "thinking" in ap._cut_why(ModelReply("", 1, finish_reason="length"), 8000)
    assert "thinking" in ap._cut_why(ModelReply(started, 1, finish_reason="length"), 8000)
    assert "thinking" in ap._cut_why(ModelReply(started * 600, 1, reasoning="Hmm."), 8000)
    long = '{"rules": [' + '{"text": "Refunds within 14 days."}, ' * 600
    assert ap._cut_why(ModelReply(long, 1, finish_reason="length"), 8000) == (
        "ran past 8,000 tokens in its answer, which was cut off")
    assert cut_off(ModelReply("", 1, finish_reason="max_tokens")) and cut_off(ModelReply("", 1, finish_reason="length"))
    assert not cut_off(ModelReply("{}", 1, finish_reason="stop")) and not cut_off(ModelReply("{}", 1))


def test_tokens_are_estimated_from_what_the_text_is():
    english = "Refunds are paid within fourteen days of the return, to the card the order was paid with. " * 50
    croatian = "Kupac ima pravo raskinuti ugovor u roku od četrnaest dana od primitka robe, bez navođenja razloga. " * 50
    chinese = "买家可以在收到商品后十四天内退货。" * 50
    assert 4.0 <= pdocs.chars_per_token(english) <= 6.0
    assert pdocs.chars_per_token(croatian) < pdocs.chars_per_token(english)
    assert pdocs.chars_per_token(chinese) < 2.5
    assert pdocs.chars_per_token("x" * 5000) == 6.0 and pdocs.chars_per_token("Short.") == pdocs.CHARS_PER_TOKEN
    assert abs(pdocs.chars_per_token(english * 100) - pdocs.chars_per_token(english)) < 0.1   # from a sample
    docs = [_doc("e.md", english), _doc("c.md", croatian * 3), _doc("skip.csv", "x" * 9000, read=False)]
    assert pdocs.chars_per_token(croatian) < ap.material_cpt(docs) < pdocs.chars_per_token(english)


async def test_steps_are_cut_again_to_the_models_own_count(deck, monkeypatch):
    """Steps are cut by an estimate of the material's tokens, and the model's
    server says what the first really was. Well off (a language its
    tokenizer knows less well), the rest are cut again to its count, so no
    later call is bigger than meant; a count far off the estimate (a server
    that leaves out what it cached) is no lesson."""
    _small_tier(monkeypatch)
    seen: list[int] = []        # each call's prompt, in the model's count
    rate = [2.5]                # its characters a token: 60% more tokens than estimated

    async def fake_reply(tier, system, user, owner_id, max_tokens=0, request_timeout=None, images=None):
        tokens = int((len(system) + len(user)) / rate[0])
        seen.append(tokens)
        return ModelReply(json.dumps({"rules": [{"text": f"Rule {len(seen)}."}]}), 100, tokens)

    monkeypatch.setattr(ap, "model_reply", fake_reply)
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    assert job["state"] == "done" and job["steps"] > 3 and len(seen) == job["steps"] + 1   # the merge last
    room = 8000 + ap._PROMPT_TOKENS
    assert seen[0] > room and max(seen[1:-1]) <= room       # the first ran over; the rest fit
    plan = json.loads((ap._folder(ap._JOBS[job["id"]]) / ap._PLAN_FILE).read_text())
    assert abs(plan["cpt"] - 2.5) < 0.01 and len(plan["steps"]) == job["steps"]

    seen.clear()
    rate[0] = 400.0                                         # "50 tokens": what it had cached left out
    job = await _prepare(BOB, [("big.md", _pdf_text(40).encode())])
    assert job["state"] == "done" and job["steps"] == 3


# ── Seeding ───────────────────────────────────────────────────────────


def test_rules_block_stays_under_its_cap_and_points_at_the_rest():
    preset = ap.normalise({
        "rules": [{"text": f"Rule number {n}: " + "x" * 150} for n in range(30)],
        "escalation": [{"text": "Ask before any payment."}],
        "templates": [{"name": "Offer", "body": "..."}],
        "glossary": [{"term": "RMA", "meaning": "a return"}],
    })
    block = ap.rules_block(preset, [{"file": "p.md", "title": "Policy", "summary": ""}], ["refund-request"])
    assert len(block) <= ap._BLOCK_CAP
    assert block.startswith("## Your owner's rules")
    assert "- Ask before any payment." in block          # when-to-ask goes in first
    assert "more rules in knowledge/owner-rules.md" in block
    assert "refund-request" in block and "knowledge/INDEX.md" in block and "Offer" in block


def test_the_block_says_the_short_version_is_checked_in_the_documents():
    preset = ap.normalise({"rules": [{"text": "Use the WACC from the latest filing."}]})
    skills = [f"skill-{n}" for n in range(35)]
    block = ap.rules_block(preset, [{"file": "v.md", "title": "Valuation", "summary": ""}], skills)
    assert "read that section with the knowledge tool and go by the document" in block
    assert "skill-29, and 5 more (in your skills list)" in block and "skill-30" not in block
    assert "knowledge tool" not in ap.rules_block(preset, [], [])        # no documents, nothing to check


def test_a_skill_from_a_document_says_where_its_details_are():
    intent = ap.normalise({"intents": [{"name": "dcf", "when": "Valuing a company.", "steps": ["Forecast."],
                                        "source": {"doc": "valuation.md", "section": "Chapter 8"}},
                                       {"name": "greet", "when": "Hello.", "steps": ["Greet."]}]})["intents"]
    assert "Source: valuation.md — Chapter 8" in ap._skill_md(intent[0])
    assert "read that section with the knowledge tool" in ap._skill_md(intent[0])
    assert "knowledge tool" not in ap._skill_md(intent[1])               # from the owner's own instructions


def test_seed_keeps_what_a_long_read_kept(deck, tmp_path):
    rules = [{"text": f"Rule number {n}.", "source": {"doc": "book.md", "section": "Chapter 1"}} for n in range(100)]
    terms = [{"term": f"Term {n}", "meaning": f"Meaning {n}."} for n in range(200)]
    reviewed = {**ap.normalise({"rules": rules, "glossary": terms}, ap.CEILINGS), "id": ""}
    agent_dir = tmp_path / "agent"
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, reviewed)
    assert done["counts"]["rules"] == 100 and done["counts"]["glossary"] == 200
    kn = agent_dir / "ws" / "knowledge"
    assert "- Rule number 99. (from book.md — Chapter 1)" in (kn / "owner-rules.md").read_text()
    assert "**Term 199**" in (kn / "glossary.md").read_text()
    again = {**ap.normalise({"rules": [{"text": "One more rule."}]}), "id": ""}
    assert ap.seed(agent_dir, agent_dir / "ws", BOB, again)["totals"]["rules"] == 101   # adding keeps the earlier


def test_seed_keeps_every_fact_a_long_read_found_and_adds_more_on_top(deck, tmp_path):
    def facts(start: int, n: int) -> list[dict]:
        return [{"content": f"Parcel {k} to zone {k % 7} costs {k}.40 EUR before VAT.", "importance": 5,
                 "source": {"doc": "book.md", "section": f"Chapter {k // 50}"}} for k in range(start, start + n)]

    agent_dir = tmp_path / "agent"
    first = {**ap.normalise({"facts": facts(0, 1200)}, ap.CEILINGS), "id": ""}
    assert len(first["facts"]) == 1200
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, first)
    assert done["counts"]["facts"] == 1200 and done["totals"]["facts"] == 1200
    # A second read of the book, overlapping the first by 300: the repeats are taught once.
    second = {**ap.normalise({"facts": facts(900, 1000)}, ap.CEILINGS), "id": ""}
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, second)
    got = [x for x in json.loads(agent_lessons.path(agent_dir).read_text())["lessons"] if x["kind"] == "fact"]
    assert len(got) == 1900 and len({x["id"] for x in got}) == 1900
    assert {x["taught_by"] for x in got} == {"setup"} and got[-1]["source"] == {"doc": "book.md", "section": "Chapter 37"}
    assert "- Parcel 1899 to zone 2 costs 1899.40 EUR before VAT." in (
        agent_dir / "ws" / "knowledge" / "owner-rules.md").read_text()


def test_setups_added_past_the_skills_an_agent_loads_say_so(deck, tmp_path):
    def skills(start: int, n: int) -> dict:
        return {**ap.normalise({"intents": [{"name": f"Case {k}", "when": f"Case {k} comes up.", "steps": ["Handle it."]}
                                            for k in range(start, start + n)]}, ap.CEILINGS), "id": ""}

    agent_dir = tmp_path / "agent"
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, skills(0, 200))
    assert done["counts"]["intents"] == 200 and not any("skills" in w for w in done["warnings"])
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, skills(200, 100))
    assert [w for w in done["warnings"] if "loads at most" in w] == [
        f"The agent now has 300 skills from its setups, and an agent loads at most {ap.SKILLS_MAX} from its skills "
        "folder (the first by name). Set it up again with Replace, rather than Add, to keep only this setup's."]
    done = ap.seed(agent_dir, agent_dir / "ws", BOB, skills(200, 100), mode="replace")
    assert not any("loads at most" in w for w in done["warnings"])


def test_an_admins_facts_are_taught_as_the_base_in_one_pass():
    record = {"lessons": [{"id": agent_lessons.lesson_id("fact", "Zone B costs 11.40 EUR."), "kind": "fact",
                           "text": "Zone B costs 11.40 EUR.", "taught_by": "exam"}]}
    got = agent_lessons.taught_facts(record, [{"content": "Zone B costs 11.40 EUR."}, {"content": "Zone C costs 13 EUR.",
                                              "importance": 7}, {"content": "zone c costs 13 eur."}, {"content": ""}],
                                     taught_by="setup", layer="base")
    assert [(x["text"], x["taught_by"], x.get("layer", "")) for x in got["lessons"]] == [
        ("Zone B costs 11.40 EUR.", "exam", ""), ("Zone C costs 13 EUR.", "setup", "base")]
    assert got["lessons"][1]["importance"] == 7 and record["lessons"][0]["taught_by"] == "exam"


def test_an_empty_preset_adds_no_block():
    assert ap.rules_block(ap.normalise({}), [], []) == ""
    assert ap.with_block("Base.", "") == "Base."


def test_with_block_keeps_the_instructions_within_their_cap():
    out = ap.with_block("b" * 64000, "## Your owner's rules\n- x")
    assert len(out) <= 64000 and out.endswith("- x\n" + ap._BLOCK_CLOSE)


def test_a_new_block_replaces_the_one_an_earlier_setup_left():
    once = ap.with_block("You answer customers kindly.", "## Your owner's rules\n\n- Old rule.")
    twice = ap.with_block(once + "\n\nMy own note.", "## Your owner's rules\n\n- New rule.")
    assert twice.count(ap._BLOCK_OPEN) == 1 and "Old rule" not in twice and "New rule" in twice
    assert twice.startswith("You answer customers kindly.\n\nMy own note.")
    assert ap.with_block(once, "") == "You answer customers kindly."
    bare = ("Base.\n\n## Your owner's rules\n\nSet up by your owner. Follow these.\n\n### Rules\n- Old.\n\n"
            "## Later section\nKeep me.")
    assert ap.strip_block(bare) == "Base.\n\n## Later section\nKeep me."


def test_seed_writes_skills_knowledge_and_the_full_rules(deck, tmp_path):
    preset_id = ap.save_docs(BOB, [{"name": "policy.txt", "text": "Refunds within 14 days.", "chars": 23,
                                    "description": "EU refund policy", "usage": "rules"},
                                   {"name": "dropped.txt", "text": "Not kept.", "chars": 9}], "support")
    reviewed = {**ap.normalise(_REPLY), "id": preset_id}
    reviewed["knowledge"] = [{"doc": "policy.txt", "title": "Refund policy", "summary": "How refunds work."}]
    agent_dir = tmp_path / "agent"
    workspace = agent_dir / "data" / "workspace"
    done = ap.seed(agent_dir, workspace, BOB, reviewed)
    block, block_all = done["block"], done["block_all"]
    assert done["skills"] == ["refund-request", "refund-request-2"]
    assert done["counts"] == {"rules": 1, "escalation": 1, "templates": 1, "glossary": 1,
                              "intents": 2, "facts": 2, "knowledge": 1, "tables": 0, "read_again": 0}

    skill = agent_dir / "data" / "home-config-parent" / ".captain-claw" / "skills" / "refund-request" / "SKILL.md"
    meta = _parse_frontmatter(skill.read_text())
    assert meta == {"name": "refund-request", "description": "A customer asks for money back."}
    assert "1. Check the order date." in skill.read_text()

    kn = workspace / "knowledge"
    assert sorted(p.name for p in kn.iterdir()) == ["INDEX.md", "glossary.md", "owner-rules.md", "policy.md"]
    assert "Refunds within 14 days." in (kn / "policy.md").read_text()
    assert "Your owner says: EU refund policy" in (kn / "policy.md").read_text()
    assert "Use it as: rules to follow." in (kn / "policy.md").read_text()
    assert "[Refund policy](policy.md) — How refunds work. (rules to follow)" in (kn / "INDEX.md").read_text()
    assert "## Template: Refund reply" in (kn / "owner-rules.md").read_text()
    # Only what's always in mind is in its instructions; the rest are lessons it's told about.
    assert "Ask before refunding" in block and "Always answer in Croatian." not in block
    assert "Your owner also taught you 1 more rule and 2 facts." in block
    assert "Always answer in Croatian." in block_all and "Ask before refunding" in block_all   # from before lessons
    lessons = json.loads(agent_lessons.path(agent_dir).read_text())["lessons"]
    assert [(x["kind"], x["text"], x["always"], x["taught_by"]) for x in lessons] == [
        ("rule", "Always answer in Croatian.", False, "setup"),
        ("ask_first", "Ask before refunding more than 200 EUR.", True, "setup"),
        ("fact", "Refund window is 14 days.", False, "setup"),
        ("fact", "Support email is help@acme.test", False, "setup")]
    assert lessons[0]["source"] == {"doc": "policy.txt", "section": "Tone"} and lessons[3]["source"]["doc"] == ""
    assert "## Facts\n- Refund window is 14 days. (from policy.txt)\n- Support email is help@acme.test" in (
        kn / "owner-rules.md").read_text()
    assert "facts" not in done
    assert ap.load_docs(BOB, preset_id) == []      # the waiting documents are dropped


def test_another_persons_preset_brings_no_documents(deck, tmp_path):
    preset_id = ap.save_docs(BOB, [{"name": "policy.txt", "text": "Bob's secret.", "chars": 13}], "support")
    reviewed = {**ap.normalise(_REPLY), "id": preset_id,
                "knowledge": [{"doc": "policy.txt", "title": "Policy", "summary": ""}]}
    ap.seed(tmp_path / "agent", tmp_path / "agent" / "ws", CAROL, reviewed)
    assert not (tmp_path / "agent" / "ws" / "knowledge" / "policy.md").exists()
    assert ap.load_docs(BOB, preset_id)            # Bob's is untouched


async def _apply(uid: str, slug: str, preset: dict, mode: str = "add") -> httpx.Response:
    async with _client() as c:
        return await c.post("/fd/agent-preset/apply", headers=_auth(uid),
                            json={"agent": slug, "preset": preset, "mode": mode})


async def test_apply_sets_up_an_existing_agent_and_stores_its_instructions(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24300)
    assert json.loads(await deck.get_setting(BOB, INSTR))[slug] == "You answer customers kindly."
    assert not (server.DATA_DIR / slug / "data" / "workspace" / "knowledge").exists()

    _model(monkeypatch, json.dumps(_REPLY))
    prepared = (await _prepare(BOB, [("policy.txt", b"Refunds within 14 days.")], agent=slug))["result"]
    r = await _apply(BOB, slug, {**prepared["preset"], "id": prepared["id"]})
    assert r.status_code == 200, r.text
    body = r.json()
    stored = body["instructions"]
    assert stored.startswith("You answer customers kindly.") and "## Your owner's rules" in stored
    assert stored.endswith(body["block"])
    assert json.loads(await deck.get_setting(BOB, INSTR))[slug] == stored
    assert body["counts"]["intents"] == 2 and body["knowledge"] == ["Refund policy"]
    agent = server.DATA_DIR / slug
    assert (agent / "data" / "workspace" / "knowledge" / "policy.md").is_file()
    assert (agent / "data" / "home-config-parent" / ".captain-claw" / "skills" / "refund-request" / "SKILL.md").is_file()
    entry = server._load_process_registry()[slug]
    lessons = json.loads(agent_lessons.path(agent).read_text())["lessons"]
    assert sum(x["kind"] == "fact" for x in lessons) == 2           # its facts: lessons, not insights
    assert "Your owner also taught you" in body["block"]
    assert deck_indexed == [(slug, 24300, entry["web_auth"])]   # its new documents, indexed now
    assert ap.load_docs(BOB, prepared["id"]) == []      # the waiting documents are used up
    assert _FakePopen.calls == [slug]                    # no restart


def test_a_long_document_reaches_the_agent_whole_in_parts_it_can_index(deck, tmp_path):
    text = _pdf_text(400)                                   # ~800 KB
    preset_id = ap.save_docs(BOB, [{"name": "manual.pdf", "text": text, "pages": 400,
                                    "description": "The product manual", "usage": "reference", "read": False}],
                             "support")
    reviewed = {**ap.normalise({}), "id": preset_id,
                "knowledge": [{"doc": "manual.pdf", "title": "Product manual", "summary": ""}]}
    done = ap.seed(tmp_path / "agent", tmp_path / "ws", BOB, reviewed)
    kn = tmp_path / "ws" / "knowledge"
    parts = sorted(kn.glob("manual-part-*.md"))
    assert len(parts) >= 4 and done["knowledge"][0]["parts"] == len(parts)
    assert all(p.stat().st_size <= 262_144 for p in kn.iterdir())     # semantic memory's own limit
    body = "".join(p.read_text().split("---\n\n", 1)[1] for p in parts)
    assert all(f"## Page {n}\n" in body for n in (1, 200, 400))       # every page is there
    overview = (kn / "manual.md").read_text()
    assert f"kept in {len(parts)} parts" in overview and "(manual-part-01.md)" in overview
    assert "Your owner says: The product manual" in overview and "Use it as: reference." in overview
    assert f"— {len(parts)} parts" in (kn / "INDEX.md").read_text()
    assert parts[0].read_text().startswith(f"# Product manual — part 1 of {len(parts)} (pages 1–")


async def test_apply_refuses_another_persons_agent(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24301)
    r = await _apply(CAROL, slug, {**ap.normalise(_REPLY), "id": ""})
    assert r.status_code == 404
    assert not (server.DATA_DIR / slug / "data" / "workspace" / "knowledge").exists()
    assert json.loads(await deck.get_setting(BOB, INSTR))[slug] == "You answer customers kindly."


# ── An agent that already has a setup ─────────────────────────────────


def _setup(owner, docs, **groups) -> dict:
    """A reviewed preset with *docs* waiting under its id."""
    preset_id = ap.save_docs(owner, docs, "support")
    return {**ap.normalise(groups), "id": preset_id,
            "knowledge": [{"doc": d["name"], "title": d["name"].split(".")[0].title(), "summary": ""} for d in docs]}


def test_a_second_setup_adds_to_the_first(deck, tmp_path):
    agent, ws = tmp_path / "agent", tmp_path / "agent" / "ws"
    agent.mkdir()
    ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "policy.md", "text": "Old policy."},
                                         {"name": "prices.md", "text": "Prices."}],
                                   rules=[{"text": "Old rule."}], glossary=[{"term": "RMA", "meaning": "a return"}],
                                   intents=[{"name": "refund", "when": "Refunds.", "steps": ["a"]}]))
    done = ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "policy.md", "text": "New policy."},
                                                {"name": "faq.md", "text": "FAQ."}],
                                          rules=[{"text": "New rule."}, {"text": "old rule."}],
                                          intents=[{"name": "quote", "when": "Quotes.", "steps": ["b"]}]))
    kn = ws / "knowledge"
    assert (kn / "policy.md").read_text().endswith("New policy.\n")            # given again: replaced
    assert (kn / "prices.md").is_file() and (kn / "faq.md").is_file()
    index = (kn / "INDEX.md").read_text()
    assert all(f"({n}.md)" in index for n in ("policy", "prices", "faq")) and index.count("(policy.md)") == 1
    assert "RMA" in (kn / "glossary.md").read_text()                           # earlier groups stay
    rules = (kn / "owner-rules.md").read_text()
    assert rules.index("New rule.") < rules.index("old rule.") and "Old rule." not in rules   # the newer wording
    skills = agent / "data" / "home-config-parent" / ".captain-claw" / "skills"
    assert (skills / "refund" / "SKILL.md").is_file() and (skills / "quote" / "SKILL.md").is_file()
    assert done["counts"]["rules"] == 2 and done["totals"]["rules"] == 2 and done["totals"]["intents"] == 2
    assert done["totals"]["knowledge"] == 3 and "refund" in done["block"] and "quote" in done["block"]
    record = ap.read_record(agent)
    assert sorted(e["doc"] for e in record["knowledge"]) == ["faq.md", "policy.md", "prices.md"]


def test_a_setup_can_replace_the_one_before(deck, tmp_path):
    agent, ws = tmp_path / "agent", tmp_path / "agent" / "ws"
    agent.mkdir()
    (ws / "knowledge").mkdir(parents=True)
    (ws / "knowledge" / "my-notes.md").write_text("The agent's own file.")
    ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "manual.md", "text": "## Page 1\n" + "x" * 300_000}],
                                   rules=[{"text": "Old rule."}],
                                   intents=[{"name": "refund", "when": "Refunds.", "steps": ["a"]}]))
    assert len(list((ws / "knowledge").glob("manual-part-*.md"))) == 2
    done = ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "faq.md", "text": "FAQ."}], rules=[{"text": "New rule."}]),
                   mode="replace")
    kn = ws / "knowledge"
    assert sorted(p.name for p in kn.iterdir()) == ["INDEX.md", "faq.md", "my-notes.md", "owner-rules.md"]
    assert not (agent / "data" / "home-config-parent" / ".captain-claw" / "skills" / "refund").exists()
    assert "Old rule." not in (kn / "owner-rules.md").read_text()
    assert done["totals"] == {"rules": 1, "escalation": 0, "templates": 0, "glossary": 0, "intents": 0,
                              "facts": 0, "knowledge": 1, "tables": 0}


def test_a_setup_from_before_records_is_read_back_from_its_files(deck, tmp_path):
    agent, ws = tmp_path / "agent", tmp_path / "agent" / "ws"
    agent.mkdir()
    ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "manual.md", "text": "## Page 1\n" + "x" * 300_000},
                                         {"name": "faq.md", "text": "FAQ."}],
                                   rules=[{"text": "Old rule."}], escalation=[{"text": "Ask first."}],
                                   templates=[{"name": "Offer", "body": "Dear [name],\n\nOffer."}],
                                   glossary=[{"term": "RMA", "meaning": "a return"}],
                                   intents=[{"name": "refund", "when": "Refunds.", "steps": ["a"]}]))
    (agent / ".owner-setup.json").unlink()                     # as #263 left it: no record
    skills = agent / "data" / "home-config-parent" / ".captain-claw" / "skills"
    (skills / "my-own").mkdir()
    (skills / "my-own" / "SKILL.md").write_text("---\nname: my-own\n---\nNot from a setup.")
    back = ap.earlier_setup(agent, ws)
    assert [r["text"] for r in back["rules"]] == ["Old rule."] and back["escalation"] == [
        {"text": "Ask first.", "source": {"doc": "instructions", "section": ""}}]
    assert back["templates"] == [{"name": "Offer", "body": "Dear [name],\n\nOffer."}]
    assert back["glossary"] == [{"term": "RMA", "meaning": "a return",
                                 "source": {"doc": "instructions", "section": ""}}] and back["skills"] == ["refund"]
    manual = next(e for e in back["knowledge"] if e["file"] == "manual.md")
    assert manual["parts"] == 2 and manual["files"] == ["manual.md", "manual-part-01.md", "manual-part-02.md"]

    done = ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "new.md", "text": "New."}], rules=[{"text": "New rule."}]))
    assert done["totals"]["knowledge"] == 3 and done["totals"]["rules"] == 2 and done["totals"]["intents"] == 1
    assert "(manual.md)" in (ws / "knowledge" / "INDEX.md").read_text()
    ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "only.md", "text": "Only."}]), mode="replace")
    assert not (ws / "knowledge" / "manual-part-01.md").exists() and not (skills / "refund").exists()
    assert (skills / "my-own" / "SKILL.md").is_file()           # not the setup's: left alone


async def test_applying_twice_keeps_one_block_and_says_what_it_has(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24303)
    first = _setup(BOB, [{"name": "a.md", "text": "A."}], rules=[{"text": "Rule one.", "always": True}])
    assert (await _apply(BOB, slug, first)).status_code == 200
    second = _setup(BOB, [{"name": "b.md", "text": "B."}], rules=[{"text": "Rule two."}])
    r = await _apply(BOB, slug, second)
    body = r.json()
    stored = json.loads(await deck.get_setting(BOB, INSTR))[slug]
    assert stored == body["instructions"] and stored.count(ap._BLOCK_OPEN) == 1
    assert "Rule one." in stored and "Rule two." not in stored and stored.startswith("You answer customers kindly.")
    assert "1 more rule" in stored                                  # Rule two reaches it as a lesson
    assert [x["text"] for x in json.loads(agent_lessons.path(server.DATA_DIR / slug).read_text())["lessons"]
            ] == ["Rule two.", "Rule one."]
    assert body["totals"]["knowledge"] == 2 and body["counts"]["knowledge"] == 1 and body["stored"] is True
    async with _client() as c:
        cur = (await c.get(f"/fd/agent-preset/current/{slug}", headers=_auth(BOB))).json()
        assert (await c.get(f"/fd/agent-preset/current/{slug}", headers=_auth(CAROL))).status_code == 404
    assert cur["has"] is True and cur["rules"] == 2 and [k["title"] for k in cur["knowledge"]] == ["A", "B"]

    r = await _apply(BOB, slug, {**_setup(BOB, []), "rules": []} | {"id": ""}, mode="replace")
    assert r.json()["instructions"] == "You answer customers kindly."


async def test_an_agent_that_is_off_has_its_lessons_waiting(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24304)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    preset = _setup(BOB, [], facts=[{"content": "Refund window is 14 days.", "category": "fact"}])
    assert (await _apply(BOB, slug, preset)).json()["running"] is False
    lessons = json.loads(agent_lessons.path(server.DATA_DIR / slug).read_text())["lessons"]
    assert [(x["kind"], x["text"]) for x in lessons] == [("fact", "Refund window is 14 days.")]


async def test_an_agent_running_from_before_lessons_keeps_every_rule_in_its_instructions(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24305)

    async def old_agent(s):
        return ["context_packs"]

    monkeypatch.setattr(agent_lessons, "capabilities", old_agent)
    body = (await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "Rule one."}, {"text": "Rule two."}]))).json()
    assert "Rule one." in body["block"] and "Rule two." in body["block"] and "When it matters" not in body["block"]

    async def new_agent(s):
        return ["context_packs", agent_lessons.CAPABILITY]

    monkeypatch.setattr(agent_lessons, "capabilities", new_agent)
    body = (await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "Rule three."}]))).json()
    assert "Rule three." not in body["block"] and "3 more rules" in body["block"]


async def test_facts_an_older_deck_left_are_added_once(tmp_path):
    from captain_claw import insights

    class _Mgr:
        def __init__(self):
            self.added: list = []

        async def add(self, content, category, **kw):
            if content in [a[0] for a in self.added]:
                return None                                    # deduplicated, as the real one does
            self.added.append((content, category, kw.get("tags")))
            return "id"

    pending = tmp_path / "pending-insights.json"
    pending.write_text(json.dumps([{"content": "Refund window is 14 days.", "category": "fact", "importance": 5,
                                    "tags": "owner-setup"}]))
    mgr = _Mgr()
    assert await insights.import_pending(mgr, pending) == 1
    assert mgr.added == [("Refund window is 14 days.", "fact", "owner-setup")] and not pending.exists()
    assert await insights.import_pending(mgr, pending) == 0


# ── Where things came from ────────────────────────────────────────────


def test_rules_and_terms_say_which_document_they_came_from(tmp_path):
    preset = ap.normalise({
        "rules": [{"text": "Refunds within 14 days.", "source": {"doc": "policy.pdf", "section": "Refunds"}},
                  {"text": "Be brief.", "source": {"doc": "instructions"}}],
        "escalation": [{"text": "Ask before discounts over 10%.", "source": {"doc": "prices.xlsx"}}],
        "glossary": [{"term": "RMA", "meaning": "a return", "source": {"doc": "policy.pdf", "section": "p. 3"}}],
    })
    folder, skills = tmp_path / "knowledge", tmp_path / "skills"
    ap.write_knowledge(folder, preset, [])
    rules = (folder / "owner-rules.md").read_text()
    assert "- Refunds within 14 days. (from policy.pdf — Refunds)" in rules
    assert "- Be brief.\n" in rules                               # the owner's own instructions: no "from"
    assert "- Ask before discounts over 10%. (from prices.xlsx)" in rules
    assert "- **RMA** — a return (from policy.pdf — p. 3)" in (folder / "glossary.md").read_text()

    # An agent set up before setups were recorded is read back from these files, sources and all.
    back = ap._record_from_files(skills, folder)
    assert back["rules"] == [{"text": "Refunds within 14 days.", "source": {"doc": "policy.pdf", "section": "Refunds"}},
                             {"text": "Be brief.", "source": {"doc": "instructions", "section": ""}}]
    assert back["escalation"][0]["source"] == {"doc": "prices.xlsx", "section": ""}
    assert back["glossary"] == [{"term": "RMA", "meaning": "a return",
                                 "source": {"doc": "policy.pdf", "section": "p. 3"}}]


def test_a_lesson_keeps_its_document():
    record = {"rules": [{"text": "Refunds within 14 days.", "source": {"doc": "price-list.pdf", "section": "page 4"}}],
              "lessons": [{"kind": "fact", "text": "The owner is Ana.", "source": {"doc": "instructions"}}]}
    rule, fact = agent_lessons.from_record(record)
    assert rule["source"] == {"doc": "price-list.pdf", "section": "page 4"}
    assert fact["source"] == {"doc": "", "section": ""}           # the owner's own instructions: no document


async def test_facts_an_older_deck_left_keep_their_document(tmp_path):
    from captain_claw import insights
    pending = tmp_path / "pending-insights.json"
    pending.write_text(json.dumps([{"content": "Shipping is free over 50 EUR.", "category": "fact", "importance": 7,
                                    "tags": "owner-setup", "source_file": "price-list.pdf",
                                    "source_section": "page 4"}]))
    mgr = insights.InsightsManager(tmp_path / "insights.db")
    try:
        assert await insights.import_pending(mgr, pending) == 1
        got = (await mgr.list_recent(limit=1))[0]
        assert got["source_file"] == "price-list.pdf" and got["source_section"] == "page 4"
        assert got["source_tool"] == "owner_setup"
    finally:
        await mgr.close()


# ── Spreadsheets as tables ────────────────────────────────────────────


_PRICES = {
    "Plans": [["Price list 2026"], [], ["SKU", "Plan", "Price (EUR)", "Since"],
              ["00123", "Basic", 9.5, dt.datetime(2026, 1, 1)], ["00124", "Pro", 19, dt.datetime(2026, 3, 1)]],
    "Add-ons": [["Code", "Name", "Price", "Price"], ["A-1", "Backup", 3, 4], ["A-2", "Support", 10, None]],
    "Notes": [],
}
_PLANS = ["price_list_plans", "price_list_add_ons"]


def _xlsx(path: Path, sheets: dict[str, list[list]] = _PRICES) -> Path:
    import openpyxl
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def _sheet_doc(path: Path, name: str = "Price list.xlsx") -> dict:
    return {"name": name, "text": f"# {name}", "source": str(path)}


def test_a_workbook_gives_a_table_per_sheet_with_its_values_kept(tmp_path):
    path = _xlsx(tmp_path / "Price list.xlsx")
    tables, notes = ptables.read_tables(path)
    assert notes == [] and [t["sheet"] for t in tables] == ["Plans", "Add-ons"]      # the empty sheet isn't one
    plans, addons = tables
    assert plans["columns"] == [{"name": "sku", "type": "text"}, {"name": "plan", "type": "text"},
                                {"name": "price_eur", "type": "real"}, {"name": "since", "type": "date"}]
    assert plans["rows"] == [["00123", "Basic", 9.5, "2026-01-01"], ["00124", "Pro", 19, "2026-03-01"]]
    assert [c["name"] for c in addons["columns"]] == ["code", "name", "price", "price_2"]
    assert addons["rows"][1] == ["A-2", "Support", 10, None] and not plans["cut"]
    assert ptables.count_tables(path) == 2


def test_a_csv_is_one_table_whatever_its_separator_and_encoding(tmp_path):
    path = tmp_path / "Cjenik.csv"
    path.write_bytes("Šifra;Naziv;Cijena\n00123;Čišćenje;12.50\n00124;Pranje;8\n\n".encode("cp1250"))
    (table,), _ = ptables.read_tables(path)
    assert table["sheet"] is None
    assert table["columns"] == [{"name": "sifra", "type": "text"}, {"name": "naziv", "type": "text"},
                                {"name": "cijena", "type": "real"}]
    assert table["rows"] == [["00123", "Čišćenje", 12.5], ["00124", "Pranje", 8]]
    assert ptables.count_tables(path) == 1


def test_a_setups_table_room_counts_the_owners_tables_only(tmp_path):
    # A shared agent's members' tables have their own budget: they never take
    # the room a setup has, but their names stay taken.
    import sqlite3
    from captain_claw.flight_deck.data_library import datastore_file

    agent = tmp_path / "agent"
    db = datastore_file(agent)
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE _ds_tables (name TEXT, created_by TEXT NOT NULL DEFAULT '')")
        c.executemany("INSERT INTO _ds_tables VALUES (?, ?)",
                      [("prices", ""), ("notes", "u-ana"), ("notes_2", "u-ben")])
    assert ptables.existing_tables(agent) == {"prices", "notes", "notes_2"}
    assert ptables.owner_tables(agent) == {"prices"}
    # A store from before creators were recorded: every table is the owner's.
    old = tmp_path / "old"
    db = datastore_file(old)
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE _ds_tables (name TEXT)")
        c.executemany("INSERT INTO _ds_tables VALUES (?)", [("a",), ("b",)])
    assert ptables.owner_tables(old) == {"a", "b"}
    assert ptables.owner_tables(tmp_path / "none") == set()


def test_table_names_come_from_the_document_and_sheet():
    assert ptables.table_name("Cjenik usluga – čišćenje & đon.xlsx", "Paketi") == "cjenik_usluga_ciscenje_djon_paketi"
    assert ptables.table_name("2026 prices.csv", None) == "t_2026_prices"
    assert ptables.table_name("€€€.xlsx", None) == "spreadsheet"
    assert len(ptables.table_name("x" * 200 + ".xlsx", "Sheet")) == 60
    assert ptables.unique("prices", {"prices", "prices_2"}) == "prices_3"


async def test_a_spreadsheet_is_staged_whole_and_says_its_tables(deck, monkeypatch, tmp_path):
    raw = _xlsx(tmp_path / "Price list.xlsx").read_bytes()
    staged = (await _stage(BOB, [("Price list.xlsx", raw), ("notes.txt", b"Plain notes.")]))["docs"]
    assert staged[0]["tables"] == 2 and "tables" not in staged[1]
    loaded = pdocs.load_staged(ap.owner_root(BOB), staged[0]["id"])
    assert Path(loaded["source"]).read_bytes() == raw
    assert pdocs.load_staged(ap.owner_root(BOB), staged[1]["id"])["source"] == ""

    # Kept as knowledge only, it needs no model — and the file travels on to Apply.
    r = await _start(BOB, [{"id": staged[0]["id"], "read": False}], instructions="")
    prepared = (await _wait(BOB, r.json()["id"]))["result"]
    assert prepared["docs"][0]["tables"] == 2
    slug = await _spawn(BOB, "Helpdesk", 24306)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    body = (await _apply(BOB, slug, {**prepared["preset"], "id": prepared["id"]})).json()
    assert body["tables"] == _PLANS and body["counts"]["tables"] == 2 and body["warnings"] == []


async def test_a_spreadsheet_becomes_tables_named_in_its_knowledge(deck, tmp_path):
    agent, ws = tmp_path / "agent", tmp_path / "agent" / "ws"
    # The agent keeps a table of its own by the name the setup would take.
    own = DatastoreManager(datastore_file(agent))
    await own.create_table("price_list_plans", [{"name": "mine", "type": "text"}])
    await own.close()

    done = ap.seed(agent, ws, BOB, _setup(BOB, [_sheet_doc(_xlsx(tmp_path / "src" / "Price list.xlsx"))]))
    assert [t["name"] for t in done["tables"]] == ["price_list_plans_2", "price_list_add_ons"]
    assert done["drop"] == [] and done["counts"]["tables"] == 2 and done["totals"]["tables"] == 2
    assert done["tables"][0]["rows"][0] == ["00123", "Basic", 9.5, "2026-01-01"]
    kn = ws / "knowledge"
    index = (kn / "INDEX.md").read_text()
    assert ("- `price_list_plans_2` — Price list.xlsx, sheet “Plans”: 2 rows; columns sku, plan, price_eur, since"
            in index) and "## Tables" in index and "(price-list.md)" in index
    assert "`price_list_plans_2` (Plans), `price_list_add_ons` (Add-ons)" in (kn / "price-list.md").read_text()
    assert "### Your tables" in done["block"] and "price_list_add_ons" in done["block"]
    record = ap.read_record(agent)["tables"]
    assert [(t["name"], t["sheet"], t["rows"]) for t in record] == [
        ("price_list_plans_2", "Plans", 2), ("price_list_add_ons", "Add-ons", 2)]
    assert record[0]["columns"] == ["sku", "plan", "price_eur", "since"]


def test_a_spreadsheet_given_again_replaces_its_tables(deck, tmp_path):
    agent, ws = tmp_path / "agent", tmp_path / "agent" / "ws"
    stock = tmp_path / "src" / "Stock.csv"
    stock.parent.mkdir(parents=True)
    stock.write_text("sku,qty\nA,1\n")
    first = ap.seed(agent, ws, BOB, _setup(BOB, [_sheet_doc(_xlsx(tmp_path / "src" / "Price list.xlsx")),
                                                 _sheet_doc(stock, "Stock.csv")]))
    assert [t["name"] for t in first["tables"]] == [*_PLANS, "stock"]

    # Given again, now with one sheet: its tables go, and it is named from the document alone.
    v2 = _xlsx(tmp_path / "v2" / "Price list.xlsx", {"Plans": [["SKU", "Price"], ["00123", 11]]})
    again = ap.seed(agent, ws, BOB, _setup(BOB, [_sheet_doc(v2)]))
    assert again["drop"] == _PLANS and [t["name"] for t in again["tables"]] == ["price_list"]
    assert [t["name"] for t in ap.read_record(agent)["tables"]] == ["stock", "price_list"]
    assert again["totals"]["tables"] == 2 and "price_list_plans" not in (ws / "knowledge" / "INDEX.md").read_text()

    gone = ap.seed(agent, ws, BOB, _setup(BOB, [{"name": "faq.md", "text": "FAQ."}]), mode="replace")
    assert sorted(gone["drop"]) == ["price_list", "stock"] and gone["tables"] == []
    assert ap.read_record(agent)["tables"] == [] and "## Tables" not in (ws / "knowledge" / "INDEX.md").read_text()


async def test_an_agent_that_is_off_gets_its_tables_when_it_next_starts(deck, monkeypatch, tmp_path):
    slug = await _spawn(BOB, "Helpdesk", 24307)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    scheduled: list = []
    monkeypatch.setattr(ap, "schedule_tables", lambda *a, **k: scheduled.append(a))
    src = _xlsx(tmp_path / "src" / "Price list.xlsx")
    body = (await _apply(BOB, slug, _setup(BOB, [_sheet_doc(src)]))).json()
    assert body["tables"] == _PLANS and body["running"] is False
    pending = ptables.pending_path(server.DATA_DIR / slug)
    assert scheduled == [] and [t["name"] for t in json.loads(pending.read_text())["tables"]] == _PLANS

    # Given again before it starts: each table waits once, as it is now.
    await _apply(BOB, slug, _setup(BOB, [_sheet_doc(src)]))
    waiting = json.loads(pending.read_text())
    assert waiting["drop"] == _PLANS and [t["name"] for t in waiting["tables"]] == _PLANS

    store = DatastoreManager(tmp_path / "store.db")
    await store.create_table("price_list_plans", [{"name": "old", "type": "text"}])     # an earlier copy
    assert await import_pending_tables(store, pending) == 2 and not pending.exists()
    got = await store.query("price_list_plans", columns=["sku", "plan", "price_eur", "since"])
    assert got["rows"] == [["00123", "Basic", 9.5, "2026-01-01"], ["00124", "Pro", 19.0, "2026-03-01"]]
    info = await store.describe_table("price_list_add_ons")
    assert [(c.name, c.col_type) for c in info.columns] == [
        ("code", "text"), ("name", "text"), ("price", "integer"), ("price_2", "integer")]
    assert await import_pending_tables(store, pending) == 0
    await store.close()


async def test_apply_hands_a_running_agent_its_tables(deck, monkeypatch, tmp_path):
    slug = await _spawn(BOB, "Helpdesk", 24308)
    given: list = []
    monkeypatch.setattr(ap, "schedule_tables",
                        lambda slug, port_of, token, drop, tables, agent_dir: given.append(
                            (slug, port_of(), token, drop, [t["name"] for t in tables], agent_dir)))
    await _apply(BOB, slug, _setup(BOB, [_sheet_doc(_xlsx(tmp_path / "src" / "Price list.xlsx"))]))
    entry = server._load_process_registry()[slug]
    assert given == [(slug, 24308, entry["web_auth"], [], _PLANS, server.DATA_DIR / slug)]
    assert not ptables.pending_path(server.DATA_DIR / slug).exists()


async def test_a_running_agent_gets_its_tables_through_its_rest(monkeypatch, tmp_path):
    store = DatastoreManager(tmp_path / "store.db")

    async def agent_rest(request: httpx.Request) -> httpx.Response:
        assert request.url.params["token"] == "tok" and request.url.port == 24500
        rest = request.url.path.removeprefix("/api/datastore/tables").strip("/").split("/")
        try:
            if request.method == "DELETE":
                await store.drop_table(rest[0])
                return httpx.Response(200, json={"ok": True})
            body = json.loads(request.content)
            if rest == [""]:
                if body["name"] == "broken":
                    return httpx.Response(400, json={"error": "Table limit (50) reached"})
                await store.create_table(body["name"], body["columns"])
                return httpx.Response(201, json={"name": body["name"]})
            return httpx.Response(201, json={"inserted": await store.insert_rows(rest[0], body["rows"])})
        except ValueError as exc:
            return httpx.Response(400, json={"error": str(exc)})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(agent_rest), **kw))

    async def ready(port_of, token, timeout):
        return port_of()

    monkeypatch.setattr(ap, "_wait_ready", ready)
    monkeypatch.setattr(ptables, "_BATCH", 1)                  # the rows go in batches
    read, _ = ptables.read_tables(_xlsx(tmp_path / "Price list.xlsx"))
    tables = [{**t, "name": n, "doc": "Price list.xlsx"} for t, n in zip(read, _PLANS)]
    broken = {**tables[1], "name": "broken"}
    agent = tmp_path / "agent"
    # Left while it was off: a stale copy of a table it gets now, and a drop of another.
    ptables.leave_tables(agent, ["stale"], [{**tables[0], "rows": []}])

    assert await ap.give_tables("a", lambda: 24500, "tok", ["old_one"], [*tables, broken], agent) == 2
    got = await store.query("price_list_plans", columns=["sku", "price_eur"])
    assert got["rows"] == [["00123", 9.5], ["00124", 19.0]]
    waiting = json.loads(ptables.pending_path(agent).read_text())
    assert waiting["drop"] == ["stale"] and [t["name"] for t in waiting["tables"]] == ["broken"]
    await store.close()


async def test_tables_given_twice_to_one_agent_go_one_after_the_other(monkeypatch, tmp_path):
    order: list = []
    gate = asyncio.Event()

    async def give(slug, port_of, token, drop, tables, agent_dir, timeout=0):
        order.append(("start", drop[0]))
        if drop[0] == "first":
            await gate.wait()
        order.append(("end", drop[0]))
        return 0

    monkeypatch.setattr(ap, "give_tables", give)
    ap.schedule_tables("a", lambda: 1, "", ["first"], [], tmp_path)
    ap.schedule_tables("a", lambda: 1, "", ["second"], [], tmp_path)
    await asyncio.sleep(0.01)
    assert order == [("start", "first")]
    gate.set()
    await asyncio.gather(*list(ap._PENDING))
    assert order == [("start", "first"), ("end", "first"), ("start", "second"), ("end", "second")]
    assert "a" not in ap._TABLES_BUSY


# ── What is read, and reading the rest later ──────────────────────────


def _chaptered(chapters: int = 8) -> str:
    """A handbook whose chapters each hold a procedure (instructive) and a story (not)."""
    out = ["# Handbook\n\nAn introduction, long enough to be more than a heading line for the reader.\n"]
    for c in range(1, chapters + 1):
        out.append(f"## Chapter {c} story\n\n" + f"Long ago chapter {c} began in a small office by the sea. " * 12 + "\n")
        out.append(f"## Chapter {c} procedure\n\n" + "".join(
            f"{n}. Always check item {c}.{n} before you refund more than {n * 10} EUR.\n" for n in range(1, 9)) + "\n")
    return "\n".join(out)


def _record(slug: str) -> dict:
    return json.loads((server.DATA_DIR / slug / ap._RECORD).read_text())


async def _current(uid: str, slug: str) -> dict:
    async with _client() as c:
        r = await c.get(f"/fd/agent-preset/current/{slug}", headers=_auth(uid))
    assert r.status_code == 200, r.text
    return r.json()


async def _stage_known(uid: str, slug: str, names: list[str]) -> dict:
    async with _client() as c:
        r = await c.post(f"/fd/agent-preset/knowledge/{slug}", headers=_auth(uid), json={"docs": names})
    assert r.status_code == 200, r.text
    return r.json()


async def test_what_was_read_is_kept_and_the_rest_read_later(deck, monkeypatch):
    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 500})       # 2,000 characters
    slug = await _spawn(BOB, "Helpdesk", 24376)
    calls = _model(monkeypatch, json.dumps({"rules": [{"text": "Check every item first."}],
                                            "knowledge": [{"doc": "handbook.md", "title": "Handbook",
                                                           "summary": "Refunds, chapter by chapter."}]}))
    job = await _prepare(BOB, [("handbook.md", _chaptered().encode()), ("notes.md", b"# Notes\n\nJust notes.\n")],
                         notes=[{}, {"usage": "reference", "read": False}], agent=slug, budget="quick")
    assert job["state"] == "done", job
    first = "\n".join(c["user"] for c in calls)
    assert "check item 1.1 " in first and "check item 8.1 " not in first              # the budget's worth
    cov = {d["name"]: d["coverage"] for d in job["result"]["docs"]}
    assert cov["handbook.md"]["state"] == "partial" and cov["notes.md"]["state"] == "none"
    r = await _apply(BOB, slug, {**job["result"]["preset"], "id": job["id"]})
    assert r.status_code == 200, r.text
    kept = {e["doc"]: e for e in _record(slug)["knowledge"]}
    read_before = set(kept["handbook.md"]["read"]["keys"])
    assert "Handbook › Chapter 1 procedure" in read_before and not kept["handbook.md"]["read"]["all"]
    assert kept["notes.md"]["read"] == {"all": False, "keys": [], "of": 0} or not kept["notes.md"]["read"]["keys"]
    states = {k["doc"]: k["read"] for k in (await _current(BOB, slug))["knowledge"]}
    assert states["handbook.md"]["state"] == "partial" and states["handbook.md"]["sections"] == len(read_before)
    # 8 stories and 8 procedures (its two-line introduction has nothing to read)
    assert states["handbook.md"]["of"] == 16 and states["notes.md"]["state"] == "none"

    # Later: the rest of the handbook, from the agent's own copy — only what wasn't read.
    files = {f: (server.DATA_DIR / slug / "data" / "workspace" / "knowledge" / f).read_text()
             for f in kept["handbook.md"]["files"]}
    staged = await _stage_known(BOB, slug, ["handbook.md", "gone.md"])
    (doc,) = staged["docs"]
    assert doc["origin"] == "knowledge" and doc["usage"] == "auto" and doc["title"] == "Handbook"
    assert doc["read"] == {"state": "partial", "sections": len(read_before), "of": 16}
    assert doc["tokens"] < pdocs.tokens_of(len(_chaptered()))                          # what is left
    assert any("doesn't keep it" in w for w in staged["warnings"])
    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 100_000})    # all the rest fits
    calls.clear()
    r = await _start(BOB, [{"id": doc["id"]}], instructions="", agent=slug, budget="quick")
    again = await _wait(BOB, r.json()["id"])
    assert again["state"] == "done", again
    read_now = "\n".join(c["user"] for c in calls if "Merging an agent setup" not in c["system"])
    assert "check item 8.1 " in read_now and "check item 1.1 " not in read_now         # not twice
    assert any("now all of it is" in w for w in again["result"]["preset"]["warnings"])
    r = await _apply(BOB, slug, {**again["result"]["preset"], "knowledge": [], "id": again["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["counts"]["read_again"] == 1 and r.json()["counts"]["knowledge"] == 0
    entry = {e["doc"]: e for e in _record(slug)["knowledge"]}["handbook.md"]
    assert entry["read"]["all"] and read_before <= set(entry["read"]["keys"])
    assert entry["summary"] == "Refunds, chapter by chapter."                           # kept
    folder = server.DATA_DIR / slug / "data" / "workspace" / "knowledge"
    assert {f: (folder / f).read_text() for f in entry["files"]} == files               # its files untouched
    states = {k["doc"]: k["read"]["state"] for k in (await _current(BOB, slug))["knowledge"]}
    assert states == {"handbook.md": "full", "notes.md": "none"}
    done = await _stage_known(BOB, slug, ["handbook.md"])
    assert done["docs"] == [] and "all of it is read already" in done["warnings"][0]


async def test_reading_the_rest_while_replacing_writes_it_again(deck, monkeypatch):
    slug = await _spawn(BOB, "Sales", 24377)
    _model(monkeypatch, json.dumps({"rules": [{"text": "A rule."}]}))
    job = await _prepare(BOB, [("handbook.md", _chaptered(3).encode())], notes=[{"read": False}], agent=slug)
    assert (await _apply(BOB, slug, {**job["result"]["preset"], "id": job["id"]})).status_code == 200
    (doc,) = (await _stage_known(BOB, slug, ["handbook.md"]))["docs"]
    r = await _start(BOB, [{"id": doc["id"]}], instructions="", agent=slug)
    again = await _wait(BOB, r.json()["id"])
    r = await _apply(BOB, slug, {**again["result"]["preset"], "id": again["id"]}, mode="replace")
    assert r.status_code == 200, r.text
    (entry,) = _record(slug)["knowledge"]
    assert entry["doc"] == "handbook.md" and entry["read"]["all"]
    assert (server.DATA_DIR / slug / "data" / "workspace" / "knowledge" / entry["file"]).is_file()


# ── The knowledge browser (/fd/agent-knowledge) ───────────────────────


async def _kb(uid: str, path: str, **params) -> httpx.Response:
    async with _client() as c:
        return await c.get(f"/fd/agent-knowledge/{path}", headers=_auth(uid), params=params)


async def test_the_knowledge_browser_lists_reads_and_finds(deck, monkeypatch):
    from captain_claw.flight_deck import agent_knowledge as ak

    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 500})
    slug = await _spawn(BOB, "Helpdesk", 24378)
    _model(monkeypatch, json.dumps({"rules": [{"text": "Check every item first."}],
                                    "knowledge": [{"doc": "handbook.md", "title": "Handbook", "summary": "Refunds."}]}))
    job = await _prepare(BOB, [("handbook.md", _chaptered().encode()), ("notes.md", b"# Notes\n\nJust notes.\n")],
                         notes=[{}, {"usage": "reference", "read": False}], agent=slug, budget="quick")
    assert (await _apply(BOB, slug, {**job["result"]["preset"], "id": job["id"]})).status_code == 200

    over = (await _kb(BOB, slug)).json()
    assert over["agent"] == "Helpdesk" and [d["title"] for d in over["documents"]] == ["Handbook", "notes"]
    hb, notes = over["documents"]
    assert hb["id"] == "handbook.md" and hb["summary"] == "Refunds." and hb["read"]["state"] == "partial"
    assert notes["read"]["state"] == "none" and notes["use"] == "Reference"
    assert {"id": "owner-rules.md", "title": "Rules and facts"} in over["extras"]
    assert over["totals"]["documents"] == 2 and over["totals"]["read"] == hb["read"]["sections"]

    doc = (await _kb(BOB, f"{slug}/doc", id="handbook.md")).json()
    by_title = {s["title"]: s for s in doc["sections"]}
    assert by_title["Chapter 1 procedure"]["read"] is True and by_title["Chapter 8 story"]["read"] is False
    assert by_title["Handbook"]["read"] is None and by_title["Chapter 2 procedure"]["path"] == ["Handbook"]
    assert by_title["Chapter 2 procedure"]["level"] == 2

    i = by_title["Chapter 2 procedure"]["i"]
    sec = (await _kb(BOB, f"{slug}/section", id="handbook.md", i=i)).json()
    assert sec["section"] == "Chapter 2 procedure" and "check item 2.1 " in sec["text"] and sec["pages"] == 1
    assert sec["prev"]["title"] == "Chapter 2 story" and sec["next"]["title"] == "Chapter 3 story"
    held = (server.DATA_DIR / slug / "data" / "workspace" / "knowledge" / sec["file"]).read_text().splitlines()
    assert held[sec["line"] - 1] == "## Chapter 2 procedure"                      # where it is, exactly
    top = (await _kb(BOB, f"{slug}/section", id="handbook.md", i=by_title["Handbook"]["i"])).json()
    assert [c["title"] for c in top["children"]][:2] == ["Chapter 1 story", "Chapter 1 procedure"]
    monkeypatch.setattr(ak, "PAGE_CHARS", 200)
    paged = (await _kb(BOB, f"{slug}/section", id="handbook.md", i=i, page=2)).json()
    assert paged["pages"] > 1 and paged["page"] == 2

    rules = (await _kb(BOB, f"{slug}/extra", id="owner-rules.md")).json()
    assert "Check every item first." in rules["text"]
    hits = (await _kb(BOB, f"{slug}/search", q="check item 5.3")).json()["results"]
    assert hits[0]["id"] == "handbook.md" and hits[0]["section"] == "Chapter 5 procedure"
    assert hits[0]["i"] == by_title["Chapter 5 procedure"]["i"] and hits[0]["path"] == ["Handbook"]
    only = (await _kb(BOB, f"{slug}/search", q="notes", id="notes.md")).json()["results"]
    assert only and all(h.get("id") == "notes.md" for h in only)
    assert (await _kb(BOB, f"{slug}/search", q="x")).json() == {"results": []}

    for path, params in ((slug, {}), (f"{slug}/doc", {"id": "handbook.md"}), (f"{slug}/search", {"q": "refund"})):
        assert (await _kb(CAROL, path, **params)).status_code == 404                # not hers
    assert (await _kb(BOB, f"{slug}/doc", id="../../etc/passwd")).status_code == 404
    assert (await _kb(BOB, f"{slug}/extra", id="INDEX.md")).status_code == 404


async def test_an_agent_without_knowledge_has_nothing_to_browse(deck):
    slug = await _spawn(BOB, "Fresh", 24379)
    over = (await _kb(BOB, slug)).json()
    assert over["documents"] == [] and over["extras"] == [] and over["totals"]["documents"] == 0


# ── An agent keeping a file its user gave it (/fd/agent-knowledge/agent/add) ──


async def _agent_add(slug: str, *, file: tuple[str, bytes] | None = None, headers: dict | None = None,
                     **form) -> httpx.Response:
    """POST as the agent itself: from loopback, with its own X-Agent-Auth."""
    token = server._load_process_registry()[slug]["web_auth"] if slug else ""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=("127.0.0.1", 40002)),
                                 base_url="http://fd.test") as c:
        return await c.post("/fd/agent-knowledge/agent/add", data=form,
                            files={"file": file} if file else None,
                            headers={"X-Agent-Auth": token, **(headers or {})})


async def test_an_agent_keeps_a_file_its_user_gave_it(deck, tmp_path):
    slug = await _spawn(BOB, "Helpdesk", 24380)
    r = await _agent_add(slug, file=("refunds.md", _chaptered(3).encode()), title="Refund handbook",
                         note="How we refund, from the shop wiki", use="reference")
    assert r.status_code == 200, r.text
    got = r.json()
    assert (got["doc"], got["title"], got["replaced"]) == ("refunds.md", "Refund handbook", False)
    folder = server.DATA_DIR / slug / "data" / "workspace" / "knowledge"
    assert "[Refund handbook](refunds.md)" in (folder / "INDEX.md").read_text()
    (entry,) = _record(slug)["knowledge"]
    assert entry["read"]["keys"] == [] and not entry["read"]["all"] and entry["use"] == "Reference"
    assert entry["summary"] == "How we refund, from the shop wiki"
    current = await _current(BOB, slug)
    assert current["knowledge"][0]["read"]["state"] == "none"                     # for Way of working to read
    assert "Refund handbook" in json.loads(await deck.get_setting(BOB, INSTR))[slug]  # the agent is told

    # Given again: in place of the earlier copy. A spreadsheet's sheets become tables too.
    r = await _agent_add(slug, file=("refunds.md", b"# Refunds\n\nNow within 30 days.\n"))
    assert r.json()["replaced"] is True and len(_record(slug)["knowledge"]) == 1
    r = await _agent_add(slug, file=("Price list.xlsx", _xlsx(tmp_path / "p.xlsx").read_bytes()))
    assert r.status_code == 200, r.text
    assert r.json()["tables"] and {t["doc"] for t in _record(slug)["tables"]} == {"Price list.xlsx"}

    # A picture's text, read by the agent; a web page.
    r = await _agent_add(slug, text="# Receipt\n\nTotal 42 EUR, paid by card.", name="receipt")
    assert r.status_code == 200 and r.json()["doc"] == "receipt.md"
    page = b"<html><head><title>Shipping</title></head><body><nav>Menu</nav><h2>Rates</h2><p>EU: 5 EUR.</p></body></html>"
    r = await _agent_add(slug, file=("shipping.html", page), name="shipping-notes.md")   # a name the agent chose
    assert r.status_code == 200, r.text
    assert r.json()["doc"] == "shipping-notes.html"                                # its kind is the file's
    kept = (folder / _record_file(slug, "shipping-notes.html")).read_text()
    assert "## Rates" in kept and "EU: 5 EUR." in kept and "Menu" not in kept
    assert {e["doc"] for e in _record(slug)["knowledge"]} == {"refunds.md", "Price list.xlsx", "receipt.md",
                                                              "shipping-notes.html"}


def _record_file(slug: str, doc: str) -> str:
    return next(e["file"] for e in _record(slug)["knowledge"] if e["doc"] == doc)


async def test_what_an_agent_cant_keep_and_who_cant_ask(deck, tmp_path):
    import pypdf

    slug = await _spawn(BOB, "Helpdesk", 24381)
    assert (await _agent_add(slug, file=("photo.png", b"\x89PNG..."))).status_code == 415
    assert (await _agent_add(slug, name="x")).status_code == 400
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    scan = tmp_path / "scan.pdf"
    with scan.open("wb") as fh:
        writer.write(fh)
    r = await _agent_add(slug, file=("scan.pdf", scan.read_bytes()))
    assert r.status_code == 422 and r.json()["detail"]["reason"] == "scan"
    r = await _agent_add(slug, file=("a.md", b"# A\n\nx\n"), headers={"Origin": "http://evil.test"})
    assert r.status_code == 403                                                     # never a browser
    r = await _agent_add(slug, file=("a.md", b"# A\n\nx\n"), headers={"X-Agent-Auth": "not-a-token"})
    assert r.status_code == 403                                                     # nor an unknown agent
    assert not (server.DATA_DIR / slug / ap._RECORD).exists()


def test_a_pdf_is_read_by_pymupdf4llm_when_it_is_installed(monkeypatch, tmp_path):
    import sys
    import types

    import pypdf

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf = tmp_path / "book.pdf"
    with pdf.open("wb") as fh:
        writer.write(fh)
    calls: list = []
    book = "# Chapter 1: Cash flows\n\n" + "The discount rate reflects risk. " * 20
    monkeypatch.setitem(sys.modules, "pymupdf4llm", types.SimpleNamespace(
        to_markdown=lambda path, **kw: calls.append(kw) or book))
    text, err = pdocs.extract(pdf)
    assert (text, err) == (book, "") and calls == [{"show_progress": False, "ignore_images": True}]
    # Hardly any text from it — a scan: the page-by-page reading says so.
    monkeypatch.setitem(sys.modules, "pymupdf4llm", types.SimpleNamespace(to_markdown=lambda path, **kw: "  "))
    assert pdocs.extract(pdf) == ("", pdocs.NO_TEXT_SCAN)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", None)                 # not installed: page by page
    assert pdocs.extract(pdf) == ("", pdocs.NO_TEXT_SCAN)


# ── The onboarding exam (/fd/agent-exam) ──────────────────────────────


async def _ex(uid: str, method: str, path: str, **kw) -> httpx.Response:
    async with _client() as c:
        return await c.request(method, f"/fd/agent-exam/{path}", headers=_auth(uid), **kw)


async def _exam_ends(uid: str, slug: str, exam_id: str) -> dict:
    for _ in range(500):
        e = (await _ex(uid, "GET", f"{slug}/{exam_id}")).json()
        if e["state"] != "running":
            return e
        await asyncio.sleep(0.01)
    raise AssertionError("the exam never ended")


async def _examinable(monkeypatch, port: int) -> str:
    """Bob's agent with a handbook, the setup having read only part of it, on its own model."""
    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 500})
    slug = await _spawn(BOB, "Helpdesk", port)
    _model(monkeypatch, json.dumps({"rules": [{"text": "Check every item first."}],
                                    "knowledge": [{"doc": "handbook.md", "title": "Handbook", "summary": "Refunds."}]}))
    job = await _prepare(BOB, [("handbook.md", _chaptered().encode())], agent=slug, budget="quick")
    assert (await _apply(BOB, slug, {**job["result"]["preset"], "id": job["id"]})).status_code == 200
    _own_model(monkeypatch, slug)
    return slug


def _examiner(monkeypatch) -> dict[str, list]:
    """The agent's own model writes a question per section (about where it is)
    and grades a reply right when it says "right answer"; the calls it got."""
    import re as _re

    from captain_claw.flight_deck import agent_exam as ex

    calls: dict[str, list] = {"write": [], "grade": []}

    async def fake_complete(reader, system, prompt, owner_id, max_tokens):
        if system.startswith("# Writing an onboarding exam"):
            calls["write"].append(prompt)
            found = _re.findall(r"^## Section (\d+) — kind: (\w+)\nDocument: .*\nWhere: (.*)$", prompt, _re.M)
            out = [{"section": int(n), "kind": kind, "question": f"What does {where} say?",
                    "answer": f"What {where} says.", "points": [where]} for n, kind, where in found]
            return ModelReply(json.dumps({"questions": out}), 40)
        calls["grade"].append(prompt)
        replies = _re.findall(r"^## Item (\d+)\n.*?^Reply:\n(.*?)(?=^## Item |\Z)", prompt, _re.M | _re.S)
        out = [{"item": int(n), "verdict": "right" if "right answer" in reply else "wrong",
                "why": "ok" if "right answer" in reply else "It guessed."} for n, reply in replies]
        return ModelReply(json.dumps({"grades": out}), 30)

    monkeypatch.setattr(ap, "_agent_complete", fake_complete)

    async def fake_up(reader, job):
        return True

    monkeypatch.setattr(ap, "_agent_up", fake_up)
    asked: list = []

    async def fake_ask(job, q):
        asked.append(q["question"])
        if len(asked) % 2:   # every other one looks it up and gets it right
            return {"answer": "The right answer.", "tokens": 100, "seconds": 2, "lookups": [
                {"tool": "knowledge", "args": {"action": "search", "query": "x"}, "ok": True,
                 "result": f"[1] {ex.hit_place(q)}\n" + "x" * 5000}]}
        return {"answer": "A wrong guess.", "tokens": 100, "seconds": 1, "lookups": []}

    monkeypatch.setattr(ex, "ask", fake_ask)

    async def knows_exams(job):
        return True

    monkeypatch.setattr(ex, "can_take_exams", knows_exams)
    calls["asked"] = asked
    return calls


async def test_an_onboarding_exam_writes_asks_and_grades(deck, monkeypatch):
    slug = await _examinable(monkeypatch, 24390)
    calls = _examiner(monkeypatch)
    over = (await _ex(BOB, "GET", slug)).json()
    assert over["docs"] == 1 and over["sections"] > 10 and over["exams"] == [] and over["running"] is None
    assert over["model"] == "claude-haiku-4-5" and over["cost"]["quick"] < over["cost"]["standard"]

    r = await _ex(BOB, "POST", slug, json={"size": "quick"})
    assert r.status_code == 200, r.text
    e = await _exam_ends(BOB, slug, r.json()["id"])
    assert e["state"] == "done", e
    qs = e["questions"]
    assert len(qs) == 10 and len(calls["asked"]) == 10 and calls["write"] and calls["grade"]
    assert {q["read"] for q in qs} == {True, False}                     # the read part and the rest
    assert any(q["kind"] == "situation" for q in qs)
    right = [q for q in qs if q["verdict"] == "right"]
    wrong = [q for q in qs if q["verdict"] == "wrong"]
    assert len(right) == 5 and len(wrong) == 5
    assert all(q["looked"] and q["found"] and q["cause"] == "" for q in right)
    assert all(q["cause"] == "didnt_look" for q in wrong)
    assert all(len(c["result"]) <= 1200 for q in qs for c in q["lookups"])   # kept short
    s = e["summary"]
    assert (s["questions"], s["right"], s["pct"]) == (10, 5, 50) and s["causes"]["didnt_look"] == 5
    assert e["tokens"] >= 1000 and e["model"] == "claude-haiku-4-5"
    assert (server.DATA_DIR / slug / "exams" / f"{e['id']}.json").is_file()
    def scored(bell: list[dict]) -> bool:
        return any(n["ref_type"] == "agent_exam" and n["ref_id"] == slug and "50%" in n["title"] for n in bell)

    # The bell is rung as the exam ends, alongside it: given a moment.
    for _ in range(40):
        if scored(await deck.list_notifications(BOB)):
            break
        await asyncio.sleep(0.05)
    assert scored(await deck.list_notifications(BOB))

    over = (await _ex(BOB, "GET", slug)).json()
    assert [x["id"] for x in over["exams"]] == [e["id"]] and "questions" not in over["exams"][0]
    for path in (slug, f"{slug}/{e['id']}"):
        assert (await _ex(CAROL, "GET", path)).status_code == 404       # not hers


async def test_an_exam_asked_again_keeps_its_questions_and_teaches(deck, monkeypatch):
    slug = await _examinable(monkeypatch, 24391)
    calls = _examiner(monkeypatch)
    first = await _exam_ends(BOB, slug, (await _ex(BOB, "POST", slug, json={})).json()["id"])
    writes = len(calls["write"])
    wrong = next(q for q in first["questions"] if q["verdict"] == "wrong")

    r = await _ex(BOB, "POST", f"{slug}/{first['id']}/teach", json={"question": wrong["id"]})
    assert r.json() == {"ok": True, "taught": True}
    agent = server.DATA_DIR / slug
    lesson = json.loads(agent_lessons.path(agent).read_text())["lessons"][-1]
    assert (lesson["kind"], lesson["text"], lesson["taught_by"]) == ("fact", wrong["expected"], "exam")
    assert lesson["source"] == {"doc": "handbook.md", "section": wrong["title"]}
    record = json.loads((agent / ap._RECORD).read_text())
    assert record["lessons"][-1]["id"] == lesson["id"] and record["knowledge"]      # the rest of it kept
    taught = next(q for q in (await _ex(BOB, "GET", f"{slug}/{first['id']}")).json()["questions"]
                  if q["id"] == wrong["id"])
    assert taught["taught"] is True
    again_taught = await _ex(BOB, "POST", f"{slug}/{first['id']}/teach", json={"question": wrong["id"]})
    assert again_taught.json() == {"ok": True, "taught": False}                     # it has it already
    assert (await _ex(BOB, "POST", f"{slug}/{first['id']}/teach", json={"question": "q99"})).status_code == 404

    from captain_claw.flight_deck import agent_exam as ex

    async def all_right(job, q):     # it learned: every answer is right this time
        return {"answer": "The right answer.", "tokens": 100, "seconds": 2, "lookups": []}

    monkeypatch.setattr(ex, "ask", all_right)
    again = await _exam_ends(BOB, slug, (await _ex(BOB, "POST", slug, json={"again": first["id"]})).json()["id"])
    assert again["again"] == first["id"] and len(calls["write"]) == writes          # nothing written anew
    assert [q["question"] for q in again["questions"]] == [q["question"] for q in first["questions"]]
    assert all("taught" not in q for q in again["questions"])
    assert [q["before"] for q in again["questions"]] == [q["verdict"] for q in first["questions"]]
    assert again["summary"]["changed"] == {"better": 5, "worse": 0, "compared": 10}

    assert (await _ex(BOB, "DELETE", f"{slug}/{first['id']}")).json() == {"ok": True, "stopped": False}
    assert [x["id"] for x in (await _ex(BOB, "GET", slug)).json()["exams"]] == [again["id"]]
    assert (await _ex(BOB, "GET", f"{slug}/{first['id']}")).status_code == 404


async def test_an_exam_needs_its_agent_on_and_documents(deck, monkeypatch):
    from captain_claw.flight_deck import agent_exam as ex

    slug = await _examinable(monkeypatch, 24392)
    _examiner(monkeypatch)
    monkeypatch.setitem(ex._RUNNING, slug, object())
    r = await _ex(BOB, "POST", slug, json={})
    assert r.status_code == 409 and "already under way" in r.json()["detail"]          # one at a time
    ex._RUNNING.pop(slug)
    monkeypatch.setattr(ap.agent_idle, "is_available", lambda s: False)
    r = await _ex(BOB, "POST", slug, json={})
    assert r.status_code == 409 and r.json()["detail"] == ("Helpdesk is switched off. Switch it on first: "
                                                          "it answers the exam itself.")
    assert slug not in ex._RUNNING
    monkeypatch.setattr(ap.agent_idle, "is_available", lambda s: True)

    # An agent started before it could take an exam: never asked anything.
    async def an_old_agent(job):
        return False

    monkeypatch.setattr(ex, "can_take_exams", an_old_agent)
    e = await _exam_ends(BOB, slug, (await _ex(BOB, "POST", slug, json={})).json()["id"])
    assert e["state"] == "error" and e["error"].startswith("Restart Helpdesk first") and e["questions"] == []

    fresh = await _spawn(BOB, "Fresh", 24393)
    _own_model(monkeypatch, fresh)
    e = await _exam_ends(BOB, fresh, (await _ex(BOB, "POST", fresh, json={})).json()["id"])
    assert e["state"] == "error" and "no documents" in e["error"]


async def test_an_exam_a_restart_stopped_goes_on_where_it_was(deck, monkeypatch):
    from captain_claw.flight_deck import agent_exam as ex

    slug = await _examinable(monkeypatch, 24394)
    calls = _examiner(monkeypatch)
    done = await _exam_ends(BOB, slug, (await _ex(BOB, "POST", slug, json={})).json()["id"])
    # As Flight Deck left it: running, three questions answered, none graded.
    left = ex._load(slug, done["id"])
    left.id, left.state, left.summary, left.finished = "feedbeef00000001", "running", None, None
    left.questions = [{k: v for k, v in q.items() if k not in ("verdict", "made_up", "missing", "why", "cause")}
                      for q in left.questions]
    for q in left.questions[3:]:
        for k in ("answer", "lookups", "tokens", "seconds", "looked", "found"):
            q.pop(k, None)
    ex.save(left)
    stopped = next(x for x in (await _ex(BOB, "GET", slug)).json()["exams"] if x["id"] == left.id)
    assert stopped["state"] == "stopped"

    calls["asked"].clear()
    r = await _ex(BOB, "POST", f"{slug}/{left.id}/continue")
    assert r.status_code == 200, r.text
    e = await _exam_ends(BOB, slug, left.id)
    assert e["state"] == "done" and len(calls["asked"]) == 7                  # only the ones not asked
    assert all(q.get("verdict") for q in e["questions"])
    assert (await _ex(BOB, "POST", f"{slug}/{left.id}/continue")).status_code == 409   # nothing left


async def test_questions_passed_on_are_asked_from_when_they_start(deck, monkeypatch):
    from captain_claw.flight_deck import agent_exam as ex

    slug = await _examinable(monkeypatch, 24408)
    _examiner(monkeypatch)
    done = await _exam_ends(BOB, slug, (await _ex(BOB, "POST", slug, json={})).json()["id"])
    # As agent_package leaves it: the questions alone, ready, from when it was unpacked, with no model yet.
    keep = ("id", "kind", "question", "expected", "points", "doc", "doc_title", "doc_name", "title", "path", "key", "read")
    ready = ex.ExamJob(id="feedbeef00000002", agent=slug, state="ready", phase="asking", started=time.time() - 3600,
                       steps=len(done["questions"]),
                       questions=[{k: q[k] for k in keep if k in q} for q in done["questions"]])
    ex.save(ready)
    before = time.time()
    r = await _ex(BOB, "POST", f"{slug}/{ready.id}/continue")
    assert r.status_code == 200, r.text
    assert r.json()["started"] >= before and r.json()["model"]
    e = await _exam_ends(BOB, slug, ready.id)
    assert e["state"] == "done" and all(q.get("verdict") for q in e["questions"])


# ── Lessons: what's always in mind, and what reaches it when it matters ──


def test_a_rule_is_always_in_mind_only_when_marked_and_asking_first_always_is():
    p = ap.normalise({"rules": [{"text": "Answer in Croatian.", "always": True}, {"text": "Refunds take 14 days."}],
                      "escalation": [{"text": "Ask before refunds."}, {"text": "Ask about VIPs.", "always": False}]})
    assert [r["always"] for r in p["rules"]] == [True, False]
    assert [r["always"] for r in p["escalation"]] == [True, False]
    # Two steps saw the same rule, one of them as applying to everything: it does.
    folded = ap.fold([{"rules": [{"text": "Answer in Croatian.", "always": False}]},
                      {"rules": [{"text": "Answer in Croatian!", "always": True}]}])
    assert folded["rules"][0]["always"] is True


def test_the_block_keeps_what_is_always_in_mind_and_says_what_comes_when_it_matters():
    preset = ap.normalise({"rules": [{"text": "Answer in Croatian.", "always": True},
                                     {"text": "Refunds take 14 days."}, {"text": "Ship on Mondays."}],
                           "escalation": [{"text": "Ask before refunds."}]})
    block = ap.rules_block(preset, [], [], facts=3)
    assert "Answer in Croatian." in block and "Ask before refunds." in block
    assert "Refunds take 14 days." not in block and "Ship on Mondays." not in block
    assert "Your owner also taught you 2 more rules and 3 facts." in block
    legacy = ap.rules_block(preset, [], [])
    assert all(r in legacy for r in ("Answer in Croatian.", "Refunds take 14 days.", "Ship on Mondays."))
    assert "When it matters" not in legacy
    assert ap.rules_block(ap.normalise({"rules": [{"text": "Only this.", "always": True}]}), [], [], facts=0) \
        .count("When it matters") == 0                               # nothing else to say


# ── Lessons, seen and changed by their owner (/fd/agent-lessons) ──────


async def _ls(uid: str, method: str, path: str, **kw) -> httpx.Response:
    async with _client() as c:
        return await c.request(method, f"/fd/agent-lessons/{path}", headers=_auth(uid), **kw)


async def test_an_owner_adds_rewords_pins_and_takes_away_lessons(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24395)
    preset = _setup(BOB, [{"name": "policy.md", "text": "Policy."}],
                    rules=[{"text": "Answer in Croatian.", "always": True}, {"text": "Refunds take 14 days."}],
                    facts=[{"content": "The warehouse closes at 15:00 on Fridays.", "category": "fact"}])
    assert (await _apply(BOB, slug, preset)).status_code == 200
    agent = server.DATA_DIR / slug
    got = (await _ls(BOB, "GET", slug)).json()
    assert [(x["kind"], x["text"], x["always"]) for x in got["lessons"]] == [
        ("rule", "Answer in Croatian.", True), ("rule", "Refunds take 14 days.", False),
        ("fact", "The warehouse closes at 15:00 on Fridays.", False)]
    assert got["counts"] == {"rule": 2, "ask_first": 0, "fact": 1, "always": 1} and got["not_in_block"] == []

    # Added by hand, always in mind: in its instructions at once, and kept as taught by its owner.
    r = await _ls(BOB, "POST", slug, json={"kind": "ask_first", "text": "Ask me before  promising a delivery date.",
                                           "always": True})
    assert r.status_code == 200, r.text
    body = r.json()
    added = next(x for x in body["lessons"] if x["kind"] == "ask_first")
    assert added["text"] == "Ask me before promising a delivery date." and added["taught_by"] == "you" and added["added"] > 0
    stored = json.loads(await deck.get_setting(BOB, INSTR))[slug]
    assert body["stored"] and stored == body["instructions"] and "Ask me before promising a delivery date." in stored
    assert stored.count(ap._BLOCK_OPEN) == 1 and stored.startswith("You answer customers kindly.")
    on_disk = json.loads(agent_lessons.path(agent).read_text())["lessons"]
    assert any(x["text"] == added["text"] and x["taught_by"] == "you" for x in on_disk)
    assert (await _ls(BOB, "POST", slug, json={"kind": "ask_first", "text": "ask me before promising a delivery date."})
            ).status_code == 409                                            # it has it already
    assert (await _ls(BOB, "POST", slug, json={"kind": "whim", "text": "x"})).status_code == 400
    assert (await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "   "})).status_code == 400

    # Reworded: its record, lessons and owner-rules.md follow.
    fact = next(x for x in body["lessons"] if x["kind"] == "fact")
    r = await _ls(BOB, "PATCH", f"{slug}/{fact['id']}", json={"text": "The warehouse closes at 14:00 on Fridays."})
    assert r.status_code == 200 and any(x["text"] == "The warehouse closes at 14:00 on Fridays." for x in r.json()["lessons"])
    rules_md = (agent / "data" / "workspace" / "knowledge" / "owner-rules.md").read_text()
    assert "14:00 on Fridays" in rules_md and "15:00" not in rules_md
    assert (await _ls(BOB, "PATCH", f"{slug}/{fact['id']}", json={"always": True})).status_code == 404   # its id moved on
    new_fact = next(x for x in r.json()["lessons"] if x["kind"] == "fact")
    assert (await _ls(BOB, "PATCH", f"{slug}/{new_fact['id']}", json={"always": True})).status_code == 400

    # Brought up only when it matters: out of its instructions; then taken away altogether.
    rule = next(x for x in r.json()["lessons"] if x["text"] == "Answer in Croatian.")
    r = await _ls(BOB, "PATCH", f"{slug}/{rule['id']}", json={"always": False})
    assert "Answer in Croatian." not in r.json()["instructions"] and "2 more rules" in r.json()["instructions"]
    r = await _ls(BOB, "DELETE", f"{slug}/{rule['id']}")
    assert all(x["id"] != rule["id"] for x in r.json()["lessons"])
    assert "Answer in Croatian." not in json.dumps(json.loads(agent_lessons.path(agent).read_text()))
    assert (await _ls(BOB, "DELETE", f"{slug}/{rule['id']}")).status_code == 404
    assert (await _ls(CAROL, "GET", slug)).status_code == 404                # not hers
    assert (await _ls(CAROL, "POST", slug, json={"kind": "rule", "text": "x"})).status_code == 404


async def test_rules_taught_by_hand_outlive_a_setup_given_in_place(deck):
    slug = await _spawn(BOB, "Helpdesk", 24396)
    assert (await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "Old setup rule."}]))).status_code == 200
    assert (await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "My own rule.", "always": True})).status_code == 200
    r = await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "New setup rule."}]), mode="replace")
    assert r.status_code == 200
    texts = [x["text"] for x in (await _ls(BOB, "GET", slug)).json()["lessons"]]
    assert "My own rule." in texts and "New setup rule." in texts and "Old setup rule." not in texts
    assert "My own rule." in r.json()["instructions"]                        # still always in mind


async def test_always_in_mind_lessons_without_room_still_reach_it(deck):
    slug = await _spawn(BOB, "Helpdesk", 24397)
    many = [{"text": f"Always rule number {n}: " + "be careful with this case. " * 12, "always": True} for n in range(20)]
    assert (await _apply(BOB, slug, _setup(BOB, [], rules=many))).status_code == 200
    got = (await _ls(BOB, "GET", slug)).json()
    assert got["counts"]["always"] == 20 and 0 < len(got["not_in_block"]) < 20


async def test_lessons_a_serving_deck_approved_are_imported_as_served(deck):
    slug = await _spawn(BOB, "Helpdesk", 24398)
    assert (await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "Refunds take 14 days."}]))).status_code == 200
    export = {"format": "captain-served-lessons", "version": 1, "agent": "helpdesk", "lessons": [
        {"kind": "rule", "text": "Mention the refund form when refunds come up.", "always": True},
        {"kind": "fact", "text": "The shop is closed on Sundays.", "always": True},
        {"kind": "ask_first", "text": "Ask before promising a delivery date."},
        {"kind": "rule", "text": "refunds take 14 days."},                 # it has this one
        {"kind": "whim", "text": "Not a kind of lesson."},
        {"kind": "rule", "text": "   "},
    ]}
    r = await _ls(BOB, "POST", f"{slug}/import", json=export)
    assert r.status_code == 200, r.text
    assert (r.json()["added"], r.json()["known"]) == (3, 1)
    got = {x["text"]: x for x in (await _ls(BOB, "GET", slug)).json()["lessons"]}
    served = {t: (x["kind"], x["always"]) for t, x in got.items() if x["taught_by"] == "served"}
    assert served == {"Mention the refund form when refunds come up.": ("rule", True),
                      "The shop is closed on Sundays.": ("fact", False),          # a fact is never always in mind
                      "Ask before promising a delivery date.": ("ask_first", False)}
    assert "Mention the refund form when refunds come up." in r.json()["instructions"]
    on_disk = json.loads(agent_lessons.path(server.DATA_DIR / slug).read_text())["lessons"]
    assert any(x["text"] == "The shop is closed on Sundays." and x["taught_by"] == "served" for x in on_disk)

    # The same file again teaches nothing new.
    again = await _ls(BOB, "POST", f"{slug}/import", json=export)
    assert again.json() == {"added": 0, "known": 4}
    # Not a file of served lessons, too many, or another person's agent.
    assert (await _ls(BOB, "POST", f"{slug}/import", json={"lessons": []})).status_code == 400
    assert (await _ls(BOB, "POST", f"{slug}/import", json={**export, "format": "something-else"})).status_code == 400
    too_many = {**export, "lessons": [{"kind": "fact", "text": f"Fact {n}."} for n in range(501)]}
    assert (await _ls(BOB, "POST", f"{slug}/import", json=too_many)).status_code == 400
    assert (await _ls(CAROL, "POST", f"{slug}/import", json=export)).status_code == 404


# ── Practice, and lessons from the owner's words (/fd/agent-practice, …/draft) ──


async def _pr(uid: str, method: str, path: str, **kw) -> httpx.Response:
    async with _client() as c:
        return await c.request(method, f"/fd/agent-practice/{path}", headers=_auth(uid), **kw)


async def _settled(uid: str, slug: str, task_id: str) -> dict:
    for _ in range(300):
        t = next(t for t in (await _pr(uid, "GET", slug)).json()["tasks"] if t["id"] == task_id)
        if all(a["state"] != "answering" for a in t["attempts"]):
            return t
        await asyncio.sleep(0.01)
    raise AssertionError("the answer never came")


def _practising(monkeypatch) -> list:
    from captain_claw.flight_deck import agent_exam as ex

    asked: list = []

    async def knows(job):
        return True

    async def answer(job, q):
        asked.append((job.agent, q["question"]))
        return {"answer": f"Answer {len(asked)}.", "tokens": 50, "seconds": 1,
                "lookups": [{"tool": "knowledge", "args": {"action": "search"}, "ok": True, "result": "x" * 3000}]}

    monkeypatch.setattr(ex, "can_take_exams", knows)
    monkeypatch.setattr(ex, "ask", answer)
    return asked


async def test_practice_tries_a_task_marks_it_and_tries_again(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24398)
    _own_model(monkeypatch, slug)
    asked = _practising(monkeypatch)
    r = await _pr(BOB, "POST", slug, json={"task": "A customer wants a refund for a damaged parcel. What do you reply?"})
    assert r.status_code == 200, r.text
    t = await _settled(BOB, slug, r.json()["id"])
    (first,) = t["attempts"]
    assert first["state"] == "done" and first["answer"] == "Answer 1." and first["verdict"] == ""
    assert len(first["lookups"][0]["result"]) <= 1200 and asked == [(slug, t["task"])]

    t = (await _pr(BOB, "POST", f"{slug}/{t['id']}/mark", json={"attempt": first["id"], "verdict": "fix",
                                                                 "note": "Offer the refund at once.", "lesson": "l1"})).json()
    assert (t["attempts"][0]["verdict"], t["attempts"][0]["note"], t["attempts"][0]["lesson"]) == ("fix", "Offer the refund at once.", "l1")
    t = await _settled(BOB, slug, (await _pr(BOB, "POST", f"{slug}/{t['id']}/try")).json()["id"])
    assert [a["answer"] for a in t["attempts"]] == ["Answer 1.", "Answer 2."]
    t = (await _pr(BOB, "POST", f"{slug}/{t['id']}/mark", json={"attempt": t["attempts"][1]["id"], "verdict": "good"})).json()
    assert t["attempts"][1]["verdict"] == "good"
    assert json.loads((server.DATA_DIR / slug / "practice.json").read_text())["tasks"][0]["id"] == t["id"]

    assert (await _pr(BOB, "POST", f"{slug}/{t['id']}/mark", json={"attempt": "nope", "verdict": "good"})).status_code == 404
    assert (await _pr(BOB, "POST", f"{slug}/{t['id']}/mark", json={"attempt": first["id"], "verdict": "great"})).status_code == 400
    assert (await _pr(BOB, "POST", slug, json={"task": "  "})).status_code == 400
    assert (await _pr(CAROL, "GET", slug)).status_code == 404
    assert (await _pr(BOB, "DELETE", f"{slug}/{t['id']}")).json() == {"ok": True}
    assert (await _pr(BOB, "GET", slug)).json()["tasks"] == []
    monkeypatch.setattr(ap.agent_idle, "is_available", lambda s: False)
    r = await _pr(BOB, "POST", slug, json={"task": "Anything?"})
    assert r.status_code == 409 and "Switch it on" in r.json()["detail"]


async def test_practice_suggests_tasks_from_its_documents(deck, monkeypatch):
    slug = await _examinable(monkeypatch, 24399)
    calls = _examiner(monkeypatch)
    got = (await _pr(BOB, "POST", f"{slug}/suggest", json={})).json()["tasks"]
    assert 1 <= len(got) <= 3 and calls["write"]
    assert all(s["task"].startswith("What does ") and s["expected"] and s["source"]["doc"] == "handbook.md" for s in got)
    assert "kind: situation" in calls["write"][0]                     # tasks are situations


async def test_a_lesson_is_drafted_from_the_owners_words(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24400)
    _own_model(monkeypatch, slug)
    calls = _agent_model(monkeypatch, json.dumps({"kind": "ask_first", "always": True,
                                                  "text": "Ask before  promising a delivery date."}))
    async with _client() as c:
        r = await c.post(f"/fd/agent-lessons/{slug}/draft", headers=_auth(BOB), json={
            "said": "No — ask me before you promise dates!", "reply": "It ships Monday.", "task": "When does it ship?"})
    assert r.json() == {"kind": "ask_first", "text": "Ask before promising a delivery date.", "always": True, "drafted": True}
    prompt = calls[0]["user"]
    assert "## What the owner said\nNo — ask me before you promise dates!" in prompt
    assert "It ships Monday." in prompt and "When does it ship?" in prompt

    _agent_model(monkeypatch, "not json at all")
    async with _client() as c:
        r = await c.post(f"/fd/agent-lessons/{slug}/draft", headers=_auth(BOB), json={"said": "Never use  emoji."})
        assert r.json() == {"kind": "rule", "text": "Never use emoji.", "always": False, "drafted": False}
        assert (await c.post(f"/fd/agent-lessons/{slug}/draft", headers=_auth(BOB), json={"said": " "})).status_code == 400
        assert (await c.post(f"/fd/agent-lessons/{slug}/draft", headers=_auth(CAROL), json={"said": "x"})).status_code == 404
    _agent_model(monkeypatch, json.dumps({"kind": "fact", "text": "", "always": True}))
    async with _client() as c:
        r = await c.post(f"/fd/agent-lessons/{slug}/draft", headers=_auth(BOB), json={"said": "Thanks!"})
    assert r.json() == {"kind": "fact", "text": "", "always": False, "drafted": True}      # nothing to teach


async def test_a_lesson_taught_in_a_chat_or_in_practice_says_so(deck):
    slug = await _spawn(BOB, "Helpdesk", 24401)
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Never use emoji.", "taught_by": "chat"})
    r = await _ls(BOB, "POST", slug, json={"kind": "fact", "text": "Zone B is 11.40 EUR.", "taught_by": "practice"})
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Be brief.", "taught_by": "an exam, honest"})
    by = {x["text"]: x["taught_by"] for x in r.json()["lessons"]}
    assert by == {"Never use emoji.": "chat", "Zone B is 11.40 EUR.": "practice", "Be brief.": "you"}


# ── Layers: an admin's onboarding is the base its user adds to ──


ADMIN = "user-admin"


async def _admin(deck) -> None:
    await deck._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', 'Ana', 'admin', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')", (ADMIN, "ana@x.co"))
    await deck._db.commit()


def _for(uid: str) -> dict:
    """An admin acting for *uid* (X-FD-Act-As)."""
    return {**_auth(ADMIN), fd_auth.ACT_AS_HEADER: uid}


async def test_an_admins_onboarding_is_the_base_its_user_adds_to(deck):
    await _admin(deck)
    slug = await _spawn(BOB, "Helpdesk", 24402)
    preset = _setup(BOB, [{"name": "policy.md", "text": "Refunds within 14 days."}],
                    rules=[{"text": "Answer in Croatian.", "always": True}],
                    facts=[{"content": "The warehouse closes at 15:00 on Fridays.", "category": "fact"}])
    async with _client() as c:
        r = await c.post("/fd/agent-preset/apply", headers=_for(BOB), json={"agent": slug, "preset": preset})
    assert r.status_code == 200, r.text
    record = ap.read_record(server.DATA_DIR / slug)
    assert record["rules"][0]["layer"] == "base" and record["knowledge"][0]["layer"] == "base"
    on_disk = json.loads(agent_lessons.path(server.DATA_DIR / slug).read_text())["lessons"]
    assert {x["text"]: x["layer"] for x in on_disk} == {"Answer in Croatian.": "base",
                                                         "The warehouse closes at 15:00 on Fridays.": "base"}

    # Its user sees them locked: they add, but can't reword, pin or take away the base's.
    got = (await _ls(BOB, "GET", slug)).json()
    assert got["base_locked"] is True and all(x["layer"] == "base" for x in got["lessons"])
    rule = next(x for x in got["lessons"] if x["kind"] == "rule")
    for method, body in (("PATCH", {"text": "Answer in English."}), ("PATCH", {"always": False}), ("DELETE", None)):
        r = await _ls(BOB, method, f"{slug}/{rule['id']}", **({"json": body} if body else {}))
        assert r.status_code == 403 and "admin" in r.json()["detail"]
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Sign off with my name.", "always": True})
    own = next(x for x in r.json()["lessons"] if x["text"] == "Sign off with my name.")
    assert own["layer"] == "" and (await _ls(BOB, "DELETE", f"{slug}/{own['id']}")).status_code == 200

    # Their own setup in place of it keeps the base — its rules, facts and document — and can't claim to be it.
    mine = _setup(BOB, [{"name": "policy.md", "text": "Refunds within 30 days."}, {"name": "faq.md", "text": "FAQ."}],
                  rules=[{"text": "Be brief.", "layer": "base"}])
    r = await _apply(BOB, slug, mine, mode="replace")
    assert r.status_code == 200, r.text
    assert any("policy.md" in w for w in r.json()["warnings"])
    record = ap.read_record(server.DATA_DIR / slug)
    assert [(x["text"], x.get("layer", "")) for x in record["rules"]] == [("Answer in Croatian.", "base"), ("Be brief.", "")]
    assert {e["doc"]: e.get("layer", "") for e in record["knowledge"]} == {"policy.md": "base", "faq.md": ""}
    knowledge = server.DATA_DIR / slug / "data" / "workspace" / "knowledge"
    assert "14 days" in (knowledge / "policy.md").read_text()
    texts = [x["text"] for x in (await _ls(BOB, "GET", slug)).json()["lessons"]]
    assert "The warehouse closes at 15:00 on Fridays." in texts and "Answer in Croatian." in r.json()["instructions"]

    # Nor from a chat: a document of the same name, given to it there, leaves the admin's in place.
    got = await ap.add_document(slug, BOB, "policy.md", "Refunds within 60 days.")
    assert any("policy.md" in w for w in got["warnings"]) and "14 days" in (knowledge / "policy.md").read_text()
    assert got["replaced"] is False

    # The admin can change the base.
    async with _client() as c:
        r = await c.delete(f"/fd/agent-lessons/{slug}/{rule['id']}", headers=_for(BOB))
    assert r.status_code == 200 and r.json()["base_locked"] is False
    assert "Answer in Croatian." not in [x["text"] for x in r.json()["lessons"]]


async def test_an_admin_teaching_their_own_agent_locks_nothing(deck):
    await _admin(deck)
    slug = await _spawn(ADMIN, "Desk", 24403)
    r = await _ls(ADMIN, "POST", slug, json={"kind": "rule", "text": "Be brief."})
    assert r.json()["base_locked"] is False and r.json()["lessons"][0]["layer"] == ""
    assert (await _ls(ADMIN, "DELETE", f"{slug}/{r.json()['lessons'][0]['id']}")).status_code == 200


# ── Members' suggestions on a shared agent ──


async def test_a_member_suggests_a_lesson_its_owner_takes(deck, monkeypatch):
    from captain_claw.flight_deck import agent_sharing as sharing
    slug = await _spawn(BOB, "Helpdesk", 24404)
    ref = sharing.process_ref(slug, server._load_process_registry()[slug])
    monkeypatch.setattr(sharing, "sharing_active", lambda: True)

    async def member(db, agent_ref, owner, uid, max_age=0):
        return agent_ref == ref and owner == BOB and uid == CAROL

    monkeypatch.setattr(sharing, "member_check", member)
    said = {"agent_ref": ref, "said": "No — shipping to Zone B is 11.40 EUR, not 9.", "reply": "Zone B is 9 EUR."}
    async with _client() as c:
        r = await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(CAROL), json=said)
        assert r.status_code == 200 and r.json() == {"ok": True, "already": False}
        assert (await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(CAROL), json=said)).json()["already"]
        assert (await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(BOB), json=said)).status_code == 404
        r = await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(CAROL), json={**said, "agent_ref": "process:x:y"})
        assert r.status_code == 404
    bell = [n for n in await deck.list_notifications(BOB) if n["ref_type"] == "agent_lessons"]
    assert len(bell) == 1 and bell[0]["ref_id"] == slug and "suggested a lesson" in bell[0]["title"]

    # Its owner sees it waiting; a member can't take it for them.
    got = (await _ls(BOB, "GET", slug)).json()
    [waiting] = got["suggestions"]
    assert waiting["said"] == said["said"] and waiting["reply"] == said["reply"] and "by" not in waiting
    assert (await _ls(CAROL, "POST", f"{slug}/suggestions/{waiting['id']}", json={"state": "taken"})).status_code == 404
    assert (await _ls(BOB, "POST", f"{slug}/suggestions/{waiting['id']}", json={"state": "maybe"})).status_code == 400

    # Taken as a lesson from a member: the member hears so, and it waits no more.
    r = await _ls(BOB, "POST", slug, json={"kind": "fact", "text": "Shipping to Zone B is 11.40 EUR.", "taught_by": "member"})
    lesson = next(x for x in r.json()["lessons"] if x["kind"] == "fact")
    assert lesson["taught_by"] == "member"
    r = await _ls(BOB, "POST", f"{slug}/suggestions/{waiting['id']}", json={"state": "taken", "lesson": lesson["id"]})
    assert r.status_code == 200 and r.json()["suggestions"] == []
    assert (await _ls(BOB, "POST", f"{slug}/suggestions/{waiting['id']}", json={"state": "declined"})).status_code == 404
    assert any("learned what you suggested" in n["title"] for n in await deck.list_notifications(CAROL))
    kept = json.loads((server.DATA_DIR / slug / "lesson-suggestions.json").read_text())
    assert kept[0]["state"] == "taken" and kept[0]["lesson"] == lesson["id"]


# ── Lessons the agent noticed, for its owner to approve (/fd/lesson-proposals) ──


def _as_agent(monkeypatch, slug: str, owner: str = BOB) -> None:
    """The proposal comes from this deck's agent *slug* (its X-Agent-Auth, resolved)."""
    from captain_claw.flight_deck import lesson_proposals as lp
    from captain_claw.flight_deck.agent_identity import AgentCaller
    monkeypatch.setattr(lp, "require_agent_caller", lambda request, what: AgentCaller(slug=slug, owner=owner))


async def _lp(uid: str, method: str, path: str = "", **kw) -> httpx.Response:
    async with _client() as c:
        return await c.request(method, f"/fd/lesson-proposals{path}", headers=_auth(uid) if uid else {}, **kw)


_NOTICED = {"kind": "rule", "text": "Keep answers to three short paragraphs.", "always": True, "quote": "Too long",
            "said": "Too long — keep it to three short paragraphs from now on.", "reply": "A very long answer.",
            "channel": "web", "session_id": "s1"}


async def test_an_agent_proposes_a_lesson_its_owner_approves_edits_and_undoes(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24411)
    assert (await _apply(BOB, slug, _setup(BOB, [], rules=[{"text": "Answer in Croatian.", "always": True}]))).status_code == 200
    _as_agent(monkeypatch, slug)

    r = await _lp("", "POST", "/agent", json=_NOTICED)
    assert r.status_code == 200 and r.json()["kept"] is True, r.text
    # The same again (reworded a little), or a lesson it has already: not kept.
    again = await _lp("", "POST", "/agent", json={**_NOTICED, "text": "Keep answers to three short paragraphs"})
    assert again.json() == {"ok": True, "kept": False, "why": "waiting"}
    known = await _lp("", "POST", "/agent", json={**_NOTICED, "text": "Answer in Croatian."})
    assert known.json() == {"ok": True, "kept": False, "why": "known"}
    second = await _lp("", "POST", "/agent", json={**_NOTICED, "text": "Sign emails as Bob from the helpdesk.",
                                                   "always": False, "quote": "sign as Bob"})
    assert second.json()["kept"] is True
    # One bell for its owner while it's unread, however many wait.
    bell = [n for n in await deck.list_notifications(BOB) if n["ref_type"] == "agent_lessons"]
    assert len(bell) == 1 and bell[0]["ref_id"] == slug and "noticed a lesson" in bell[0]["title"]

    # Its owner sees every agent's waiting lessons; nobody else does.
    got = (await _lp(BOB, "GET")).json()
    assert got["waiting"] == 2 and [a["slug"] for a in got["agents"]] == [slug] and got["agents"][0]["name"] == "Helpdesk"
    first = next(p for p in got["agents"][0]["waiting"] if p["text"].startswith("Keep"))
    assert (first["origin"], first["kind"], first["always"], first["quote"], first["channel"]) == (
        "auto", "rule", True, "Too long", "web")
    assert first["said"] == _NOTICED["said"] and first["reply"] == _NOTICED["reply"]
    assert (await _lp(CAROL, "GET")).json() == {"agents": [], "waiting": 0}
    assert (await _lp(CAROL, "POST", f"/{slug}/{first['id']}/approve", json={})).status_code == 404
    # The Onboarding Lessons tab lists them too.
    assert {s["id"] for s in (await _ls(BOB, "GET", slug)).json()["suggestions"]} == {
        p["id"] for p in got["agents"][0]["waiting"]}

    # Approved as drafted: taught (noticed in a chat), always in mind — in its instructions at once.
    r = await _lp(BOB, "POST", f"/{slug}/{first['id']}/approve", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    lesson = next(x for x in body["changed"]["lessons"] if x["text"] == _NOTICED["text"])
    assert lesson["taught_by"] == "noticed" and lesson["always"] is True
    assert body["proposal"]["state"] == "taken" and body["proposal"]["lesson"] == lesson["id"]
    assert _NOTICED["text"] in json.loads(await deck.get_setting(BOB, INSTR))[slug]
    assert (await _lp(BOB, "POST", f"/{slug}/{first['id']}/approve", json={})).status_code == 404

    # Edited, then approved.
    other = next(p for p in got["agents"][0]["waiting"] if p["text"].startswith("Sign"))
    r = await _lp(BOB, "POST", f"/{slug}/{other['id']}/approve",
                  json={"kind": "rule", "text": "Sign emails as Bob, Helpdesk.", "always": True})
    assert any(x["text"] == "Sign emails as Bob, Helpdesk." and x["always"] for x in r.json()["changed"]["lessons"])
    # Nothing waits: the bell is answered; both are under Just learned.
    assert all(n["resolved"] for n in await deck.list_notifications_by_ref(BOB, "agent_lessons", [slug]))
    got = (await _lp(BOB, "GET")).json()
    assert got["waiting"] == 0 and [p["text"] for p in got["agents"][0]["learned"]] == [
        "Sign emails as Bob, Helpdesk.", _NOTICED["text"]]

    # Undo: the lesson goes (and out of its instructions), and it waits again.
    r = await _lp(BOB, "POST", f"/{slug}/{first['id']}/undo")
    assert r.status_code == 200 and r.json()["proposal"]["state"] == "waiting"
    assert all(x["text"] != _NOTICED["text"] for x in r.json()["changed"]["lessons"])
    assert _NOTICED["text"] not in json.loads(await deck.get_setting(BOB, INSTR))[slug]
    assert (await _lp(BOB, "GET")).json()["waiting"] == 1
    assert (await _lp(BOB, "POST", f"/{slug}/{first['id']}/undo")).status_code == 404


async def test_a_dismissed_proposal_is_not_proposed_again(deck, monkeypatch):
    slug = await _spawn(BOB, "Helpdesk", 24412)
    _as_agent(monkeypatch, slug)
    noticed = {"kind": "rule", "text": "Never promise delivery dates.", "said": "never promise delivery dates"}
    pid = (await _lp("", "POST", "/agent", json=noticed)).json()["id"]
    r = await _lp(BOB, "POST", f"/{slug}/{pid}/dismiss")
    assert r.status_code == 200 and r.json()["proposal"]["state"] == "declined"
    assert (await _lp("", "POST", "/agent", json=noticed)).json() == {"ok": True, "kept": False, "why": "dismissed"}
    assert (await _lp(BOB, "GET")).json() == {"agents": [], "waiting": 0}
    assert (await _lp(BOB, "POST", f"/{slug}/{pid}/dismiss")).status_code == 404
    assert (await _lp("", "POST", "/agent", json={**noticed, "text": "  "})).status_code == 400


async def test_a_members_suggestion_is_written_then_approved_from_lessons_to_approve(deck, monkeypatch):
    from captain_claw.flight_deck import agent_onboarding as ob
    slug = await _spawn(BOB, "Helpdesk", 24413)
    agent_dir = server.DATA_DIR / slug
    ob._write_suggestions(agent_dir, [{"id": "m1", "said": "Zone B is 11.40 EUR.", "reply": "9 EUR.", "by": CAROL,
                                       "by_name": "Carol", "created": time.time(), "state": "waiting"}])
    [waiting] = (await _lp(BOB, "GET")).json()["agents"][0]["waiting"]
    assert (waiting["origin"], waiting["text"], waiting["by_name"]) == ("member", "", "Carol") and "by" not in waiting
    assert (await _lp(BOB, "POST", f"/{slug}/m1/approve", json={})).status_code == 400        # written first
    r = await _lp(BOB, "POST", f"/{slug}/m1/approve", json={"kind": "fact", "text": "Shipping to Zone B is 11.40 EUR."})
    assert r.status_code == 200 and next(x for x in r.json()["changed"]["lessons"] if x["kind"] == "fact")["taught_by"] == "member"
    assert any("learned what you suggested" in n["title"] for n in await deck.list_notifications(CAROL))


async def test_only_the_decks_own_agents_propose_lessons(deck):
    async with _client() as c:
        r = await c.post("/fd/lesson-proposals/agent", json={"text": "Always CC Marko."})
        assert r.status_code in (401, 403)
        r = await c.post("/fd/lesson-proposals/agent", json={"text": "Always CC Marko."},
                         headers={"Origin": "http://fd.test", "X-Agent-Auth": "x"})
        assert r.status_code == 403



# ── A chat message taught once isn't offered as a lesson again (said_key) ──


def test_a_chat_messages_key_is_its_words_not_their_spacing():
    from captain_claw.flight_deck import agent_onboarding as ob
    # The same vectors as flight-deck saidKey (services/agentLessons.ts): both sides must agree.
    assert ob.said_key("remember that we always need to find an email") == "97fd1d792d"
    assert ob.said_key("  remember that\n we always   need to find an email ") == "97fd1d792d"
    assert ob.said_key("Uvijek šalji ponude u PDF-u.") == "3d36d4d71d"
    assert ob.said_key("Never 🙂 emoji") == "bfe338c710"
    assert ob.said_key(" \n\t") == "" and ob.said_key("") == ""
    assert ob.clean_key("97fd1d792d") == "97fd1d792d" and ob.clean_key("../x") == "" and ob.clean_key("abc") == ""


async def test_a_lesson_saved_from_a_chat_message_is_not_offered_again(deck):
    from captain_claw.flight_deck import agent_onboarding as ob
    slug = await _spawn(BOB, "Helpdesk", 24421)
    said = "Research their contact emails too — and remember that we always need to find an email."
    key = ob.said_key(said)
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {}}

    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Always find a contact email.",
                                           "taught_by": "chat", "said_key": key})
    assert r.status_code == 200 and "already" not in r.json()
    lesson = next(x for x in r.json()["lessons"] if x["text"] == "Always find a contact email.")
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {key: "taught"}}
    # Only its owner reads them.
    assert (await _ls(CAROL, "GET", f"{slug}/from-chat")).status_code == 404

    # Saved again (the same lesson, drafted again): no 409 — the message is marked, and it isn't taught twice.
    other = ob.said_key("we always need an email, remember")
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Always find a contact email.",
                                           "taught_by": "chat", "said_key": other})
    assert r.status_code == 200 and r.json()["already"] is True
    assert sum(1 for x in r.json()["lessons"] if x["text"] == "Always find a contact email.") == 1
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json()["marks"] == {key: "taught", other: "taught"}
    # By hand on the Lessons tab (no message): the same lesson is still a 409; a key that isn't one is ignored.
    assert (await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Always find a contact email."})).status_code == 409
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Be brief.", "said_key": "../../x"})
    assert r.status_code == 200
    assert set((await _ls(BOB, "GET", f"{slug}/from-chat")).json()["marks"]) == {key, other}

    # Reworded, it still came from those messages; taken away, the chat may offer it again.
    r = await _ls(BOB, "PATCH", f"{slug}/{lesson['id']}", json={"text": "Always find a contact email for every lead."})
    assert r.status_code == 200
    assert set((await _ls(BOB, "GET", f"{slug}/from-chat")).json()["marks"]) == {key, other}
    reworded = next(x for x in r.json()["lessons"] if x["text"].startswith("Always find"))
    assert (await _ls(BOB, "DELETE", f"{slug}/{reworded['id']}")).status_code == 200
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {}}

    # A fact keeps its message too.
    fact = "Zone B shipping is 11.40 EUR, never 9."
    r = await _ls(BOB, "POST", slug, json={"kind": "fact", "text": "Shipping to Zone B is 11.40 EUR.",
                                           "said_key": ob.said_key(fact)})
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json()["marks"] == {ob.said_key(fact): "taught"}


async def test_what_the_agent_noticed_in_a_message_counts_for_the_chat_too(deck, monkeypatch):
    from captain_claw.flight_deck import agent_onboarding as ob
    slug = await _spawn(BOB, "Helpdesk", 24422)
    _as_agent(monkeypatch, slug)
    key = ob.said_key(_NOTICED["said"])

    # Noticed: it waits in Lessons to approve, and the chat says so rather than offer it.
    pid = (await _lp("", "POST", "/agent", json=_NOTICED)).json()["id"]
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {key: "waiting"}}
    # Approved: taught, and the lesson keeps the message.
    r = await _lp(BOB, "POST", f"/{slug}/{pid}/approve", json={})
    assert r.status_code == 200
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {key: "taught"}}
    record = ap.read_record(server.DATA_DIR / slug)
    assert any(key in (x.get("said_keys") or []) for x in record["rules"])
    # The agent noticing a lesson in that message again isn't kept, however it words it.
    again = await _lp("", "POST", "/agent", json={**_NOTICED, "text": "Answers: three paragraphs at most, short ones."})
    assert again.json() == {"ok": True, "kept": False, "why": "known"}
    # Undone: it waits again.
    assert (await _lp(BOB, "POST", f"/{slug}/{pid}/undo")).status_code == 200
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {key: "waiting"}}
    # Dismissed: not offered again either.
    assert (await _lp(BOB, "POST", f"/{slug}/{pid}/dismiss")).status_code == 200
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {key: "dismissed"}}


async def test_saving_a_message_from_the_chat_settles_what_waits_from_it(deck, monkeypatch):
    from captain_claw.flight_deck import agent_onboarding as ob
    slug = await _spawn(BOB, "Helpdesk", 24423)
    _as_agent(monkeypatch, slug)
    pid = (await _lp("", "POST", "/agent", json=_NOTICED)).json()["id"]
    sign = (await _lp("", "POST", "/agent", json={"kind": "rule", "text": "Sign emails as Bob from the helpdesk.",
                                                   "said": "sign as Bob from the helpdesk"})).json()["id"]
    assert (await _lp(BOB, "GET")).json()["waiting"] == 2

    # The owner saves the same message from the chat, worded their way: Lessons to approve asks no more.
    r = await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "At most three short paragraphs per answer.",
                                           "taught_by": "chat", "said_key": ob.said_key(_NOTICED["said"])})
    assert r.status_code == 200
    got = (await _lp(BOB, "GET")).json()
    assert got["waiting"] == 1 and [p["id"] for p in got["agents"][0]["waiting"]] == [sign]
    [learned] = got["agents"][0]["learned"]
    assert learned["id"] == pid and learned["text"] == "At most three short paragraphs per answer."
    # A lesson taught by hand that says what one waiting says settles it as well; nothing waits, the bell is answered.
    assert (await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Sign emails as Bob from the helpdesk!"})).status_code == 200
    assert (await _lp(BOB, "GET")).json()["waiting"] == 0
    assert all(n["resolved"] for n in await deck.list_notifications_by_ref(BOB, "agent_lessons", [slug]))
    # Undo on what was settled takes the lesson away, and it waits again.
    r = await _lp(BOB, "POST", f"/{slug}/{pid}/undo")
    assert r.status_code == 200 and all(not x["text"].startswith("At most") for x in r.json()["changed"]["lessons"])


async def test_a_member_is_not_offered_to_suggest_the_same_message_twice(deck, monkeypatch):
    from captain_claw.flight_deck import agent_onboarding as ob
    from captain_claw.flight_deck import agent_sharing as sharing
    slug = await _spawn(BOB, "Helpdesk", 24424)
    ref = sharing.process_ref(slug, server._load_process_registry()[slug])
    monkeypatch.setattr(sharing, "sharing_active", lambda: True)

    async def member(db, agent_ref, owner, uid, max_age=0):
        return agent_ref == ref and owner == BOB and uid == CAROL

    monkeypatch.setattr(sharing, "member_check", member)
    message = "No — shipping to Zone B is 11.40 EUR, not 9."
    key = ob.said_key(message)

    async def marks(uid: str) -> httpx.Response:
        async with _client() as c:
            return await c.get("/fd/agent-lessons/shared/suggested", params={"agent_ref": ref}, headers=_auth(uid))

    assert (await marks(CAROL)).json() == {"marks": {}}
    # Suggested in their own words: the message it came from is the one marked.
    body = {"agent_ref": ref, "said": "Zone B shipping costs 11.40 EUR.", "reply": "9 EUR.", "said_key": key}
    async with _client() as c:
        assert (await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(CAROL), json=body)).json()["already"] is False
        again = {**body, "said": "Zone B: 11.40 EUR"}
        assert (await c.post("/fd/agent-lessons/shared/suggest", headers=_auth(CAROL), json=again)).json()["already"] is True
    assert (await marks(CAROL)).json() == {"marks": {key: "waiting"}}
    assert (await marks(BOB)).status_code == 404            # its owner isn't a member

    [waiting] = (await _ls(BOB, "GET", slug)).json()["suggestions"]
    assert (await _ls(BOB, "POST", f"{slug}/suggestions/{waiting['id']}", json={"state": "declined"})).status_code == 200
    assert (await marks(CAROL)).json() == {"marks": {key: "dismissed"}}
    # The owner's own chat doesn't count a member's messages.
    assert (await _ls(BOB, "GET", f"{slug}/from-chat")).json() == {"marks": {}}


# ── Passing an onboarded agent on, with an archetype ──


def _exam_file(slug: str) -> None:
    folder = server.DATA_DIR / slug / "exams"
    folder.mkdir(parents=True, exist_ok=True)
    q = {"id": "q1", "kind": "ask", "question": "How long do refunds take?", "expected": "14 days.",
         "points": ["14 days"], "doc": "policy.md", "doc_title": "Policy", "title": "Refunds", "path": [],
         "key": "Refunds", "read": True, "answer": "30 days.", "verdict": "wrong", "tokens": 9}
    (folder / "aaaa1111bbbb2222.json").write_text(json.dumps({
        "id": "aaaa1111bbbb2222", "agent": slug, "state": "done", "finished": 5.0, "size": "quick",
        "questions": [q], "summary": {"pct": 0}}))


async def test_an_onboarded_agent_is_passed_on_with_an_archetype(deck, monkeypatch, tmp_path):
    from captain_claw.flight_deck import agent_exam
    from captain_claw.flight_deck import agent_package as pkg

    async def merged(db, uid):
        rows, shared = await arch_mod._owned_and_shared(db, uid) if uid else ([], [])
        return arch_mod.merge_archetypes([dict(_ARCH)], rows, shared)

    monkeypatch.setattr(arch_mod, "merged_archetypes", merged)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    slug = await _spawn(BOB, "Helpdesk", 24405)
    src = _xlsx(tmp_path / "src" / "Price list.xlsx")
    preset = _setup(BOB, [{"name": "policy.md", "text": "# Refunds\nRefunds within 14 days."}, _sheet_doc(src)],
                    rules=[{"text": "Answer in Croatian.", "always": True}],
                    intents=[{"name": "Refund request", "when": "Money back.", "steps": ["Check the date."]}],
                    facts=[{"content": "The warehouse closes at 15:00 on Fridays.", "category": "fact"}])
    assert (await _apply(BOB, slug, preset)).status_code == 200
    store = DatastoreManager(datastore_file(server.DATA_DIR / slug))     # its tables, as it made them at start
    assert await import_pending_tables(store, ptables.pending_path(server.DATA_DIR / slug)) == 2
    await store.close()
    assert (await _ls(BOB, "POST", slug, json={"kind": "rule", "text": "Sign off with the shop's name."})).status_code == 200
    _exam_file(slug)

    async with _client() as c:
        assert (await c.post(f"/fd/agent-package/{slug}", headers=_auth(CAROL), json={"role": "x"})).status_code == 404
        assert (await c.post(f"/fd/agent-package/{slug}", headers=_auth(BOB), json={"role": " "})).status_code == 400
        r = await c.post(f"/fd/agent-package/{slug}", headers=_auth(BOB), json={"role": "Refund desk"})
    assert r.status_code == 200, r.text
    made = r.json()["archetype"]
    assert made["id"] == "refund-desk" and made["fleet_instructions"] == "You answer customers kindly."
    assert made["tools"]                                                 # the agent's own, else its archetype's
    assert r.json()["counts"] == {"docs": 2, "tables": 2, "skills": 1, "lessons": 3, "questions": 1}
    package_id = made["onboarding"]["package"]
    assert (pkg.packages_dir() / package_id / "knowledge" / "policy.md").is_file()

    # Saved again from the Library, it keeps its package (the body can't name one).
    async with _client() as c:
        r = await c.put("/fd/archetypes/refund-desk", headers=_auth(BOB),
                        json={"role": "Refund desk", "tier": "balanced", "fleet_instructions": made["fleet_instructions"],
                              "onboarding": {"package": "0" * 16}})
    assert r.status_code == 200
    row = await deck.get_user_archetype(BOB, "refund-desk")
    assert json.loads(row["data"])["onboarding"]["package"] == package_id

    # An agent of his own made from it starts with all of it, as his own.
    async with _client() as c:
        r = await c.post("/fd/spawn-process", headers=_auth(BOB), json={
            "name": "Second desk", "archetype": "refund-desk", "botport_enabled": False,
            "web_enabled": True, "web_port": 24406})
    assert r.status_code == 200, r.text
    new = server.DATA_DIR / r.json()["slug"]
    record = ap.read_record(new)
    assert {e["doc"] for e in record["knowledge"]} == {"policy.md", "Price list.xlsx"}
    assert not any(e.get("layer") for e in record["knowledge"] + record["rules"] + record["lessons"])
    assert record["skills"] == ["refund-request"] and record["base_skills"] == []
    assert (new / "data" / "home-config-parent" / ".captain-claw" / "skills" / "refund-request" / "SKILL.md").is_file()
    assert "14 days" in (new / "data" / "workspace" / "knowledge" / "policy.md").read_text()
    lessons = {x["text"]: x["layer"] for x in json.loads(agent_lessons.path(new).read_text())["lessons"]}
    assert lessons == {"Answer in Croatian.": "", "Sign off with the shop's name.": "",
                       "The warehouse closes at 15:00 on Fridays.": ""}
    assert (await _ls(BOB, "GET", new.name)).json()["base_locked"] is True       # nothing of it is the base
    assert [t["name"] for t in json.loads(ptables.pending_path(new).read_text())["tables"]] == _PLANS
    [exam] = [json.loads(f.read_text()) for f in (new / "exams").glob("*.json")]
    assert exam["state"] == "ready" and exam["questions"][0]["question"] == "How long do refunds take?"
    assert "answer" not in exam["questions"][0] and "verdict" not in exam["questions"][0]
    assert agent_exam._load(new.name, exam["id"]).state == "ready"
    stored = json.loads(await deck.get_setting(BOB, INSTR))[new.name]
    assert stored.startswith("You answer customers kindly.") and "Answer in Croatian." in stored
    assert stored.count(ap._BLOCK_OPEN) == 1 and r.json()["fleet_instructions"] == stored

    # Shared with Carol: hers starts the same, all of it the base, which she can't change.
    async def shared(db, uid):
        if uid != CAROL:
            return await merged(db, uid)
        return [dict(_ARCH), {**made, "source": "shared", "shared_owner": BOB}]

    monkeypatch.setattr(arch_mod, "merged_archetypes", shared)
    async with _client() as c:
        r = await c.post("/fd/spawn-process", headers=_auth(CAROL), json={
            "name": "Carols desk", "archetype": "refund-desk", "botport_enabled": False,
            "web_enabled": True, "web_port": 24407})
    carols = r.json()["slug"]
    record = ap.read_record(server.DATA_DIR / carols)
    assert all(e["layer"] == "base" for e in record["knowledge"] + record["rules"] + record["lessons"] + record["tables"])
    assert record["base_skills"] == ["refund-request"]
    got = (await _ls(CAROL, "GET", carols)).json()
    assert got["base_locked"] and len(got["lessons"]) == 3 and {x["layer"] for x in got["lessons"]} == {"base"}
    assert (await _ls(CAROL, "DELETE", f"{carols}/{got['lessons'][0]['id']}")).status_code == 403

    # Someone else's package isn't unpacked, nor into an agent that has an onboarding already.
    other = server.DATA_DIR / "someone"
    assert pkg.unpack(package_id, CAROL, other, other / "data" / "workspace", "Someone") is None
    assert pkg.unpack(package_id, BOB, new, new / "data" / "workspace", "Second desk") is None
    assert not other.exists()

    # Taking the archetype away takes its package with it.
    async with _client() as c:
        assert (await c.delete("/fd/archetypes/refund-desk", headers=_auth(BOB))).status_code == 200
    assert not (pkg.packages_dir() / package_id).exists()


async def test_an_onboarded_archetype_made_a_company_one_keeps_its_onboarding(deck, monkeypatch):
    """"Make it a company archetype": the deck keeps a copy of its package, which every agent made
    from it starts with as its base — and the admin's own archetype going takes only the original."""
    from captain_claw.flight_deck import agent_package as pkg

    async def merged(db, uid):
        rows, shared = await arch_mod._owned_and_shared(db, uid) if uid else ([], [])
        return arch_mod.merge_archetypes([dict(_ARCH)], rows, shared, (await arch_mod.team_catalog(db))["archetypes"])

    monkeypatch.setattr(arch_mod, "merged_archetypes", merged)
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    await deck._db.execute("UPDATE users SET role = 'admin' WHERE id = ?", (BOB,))
    await deck._db.commit()
    slug = await _spawn(BOB, "Helpdesk", 24411)
    preset = _setup(BOB, [{"name": "policy.md", "text": "# Refunds\nRefunds within 14 days."}],
                    rules=[{"text": "Answer in Croatian.", "always": True}])
    assert (await _apply(BOB, slug, preset)).status_code == 200
    async with _client() as c:
        r = await c.post(f"/fd/agent-package/{slug}", headers=_auth(BOB), json={"role": "Refund desk"})
        assert r.status_code == 200, r.text
        mine = r.json()["archetype"]
        original = mine["onboarding"]["package"]
        body = {k: mine[k] for k in ("role", "description", "tier", "cognitive_mode", "tools")}
        body["fleet_instructions"] = "You answer customers kindly and check the refund policy first. " * 15
        pack = {"group": {"label": "Front desk"}, "family": {"name": "Support", "icon": "", "color": ""},
                "archetypes": [{**body, "archetype_id": "refund-desk", "family": "Support",
                                "onboarding": {"package": "0" * 16}}]}       # a body can't name a package
        # Generated (not one of the admin's own): nothing comes along, even with the same id.
        r = await c.post("/fd/archetypes/team", headers=_auth(BOB), json=pack)
        assert r.status_code == 201 and r.json()["with_onboarding"] == 0
        assert (await c.delete(f"/fd/archetypes/team/{r.json()['ids'][0]}", headers=_auth(BOB))).status_code == 200
        r = await c.post("/fd/archetypes/team", headers=_auth(BOB), json={**pack, "own": True})
        assert r.status_code == 201, r.text
        assert r.json()["with_onboarding"] == 1 and r.json()["ids"] == ["refund-desk"]
        # As the Archetypes page does next: the admin's own archetype goes, with its own package.
        assert (await c.delete("/fd/archetypes/refund-desk", headers=_auth(BOB))).status_code == 200
    [team] = (await arch_mod.team_catalog(deck))["archetypes"]
    kept = team["onboarding"]["package"]
    assert kept != original and not (pkg.packages_dir() / original).exists()
    assert pkg.load(kept)["owner"] == pkg.TEAM_OWNER
    assert (pkg.packages_dir() / kept / "knowledge" / "policy.md").is_file()

    # Carol, who never saw the agent, starts from it with all of it as her base.
    async with _client() as c:
        r = await c.post("/fd/spawn-process", headers=_auth(CAROL), json={
            "name": "Carols desk", "archetype": "refund-desk", "botport_enabled": False,
            "web_enabled": True, "web_port": 24412})
    assert r.status_code == 200, r.text
    carols = server.DATA_DIR / r.json()["slug"]
    record = ap.read_record(carols)
    assert {e["doc"] for e in record["knowledge"]} == {"policy.md"}
    assert all(e["layer"] == "base" for e in record["knowledge"] + record["rules"])
    assert "14 days" in (carols / "data" / "workspace" / "knowledge" / "policy.md").read_text()

    # An admin's edit keeps it; removing the company archetype forgets the deck's copy only.
    async with _client() as c:
        r = await c.put("/fd/archetypes/team/refund-desk", headers=_auth(BOB),
                        json={**body, "role": "Refund desk (EU)", "family": "Support", "category": team["category"]})
        assert r.status_code == 200, r.text
        assert r.json()["onboarding"]["package"] == kept
        assert (await c.delete("/fd/archetypes/team/refund-desk", headers=_auth(BOB))).status_code == 200
    assert not (pkg.packages_dir() / kept).exists()
    assert (carols / "data" / "workspace" / "knowledge" / "policy.md").is_file()       # hers stays hers
    pkg.forget_team(slug)                                   # never anything but the deck's own (not a package id)
