"""A file an agent's answer names that isn't there: the agent that asked is told
(answer_files). A child once answered that its CSV "was delivered" to its
parent's folder, with a size and checksum, and never wrote it."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from captain_claw.flight_deck import answer_files as af
from captain_claw.flight_deck import server

from .test_agent_family_ask import _send
from .test_spawn_owner_integrity import (  # noqa: F401 — fixtures
    BOB, LOOPBACK, deck, fd_db, users,
)


class TestNamedPaths:
    def test_absolute_and_own_relative_paths(self):
        text = ("**File:** `/srv/fd-data/top/data/workspace/out/out_003.csv`\n"
                "Also saved/showcase/s1/report.md, and the notes in workspace/notes.txt.")
        assert af.named_paths(text) == ["/srv/fd-data/top/data/workspace/out/out_003.csv",
                                        "saved/showcase/s1/report.md", "workspace/notes.txt"]

    def test_not_urls_bare_names_or_folders(self):
        text = ("See https://example.com/a/page.html and chunk_003.txt, the folder /srv/out/, "
                "a ratio 3/4.5 and 50/50.")
        assert af.named_paths(text) == []

    def test_each_once_and_at_most_twenty(self):
        text = " ".join(f"/d/f{i}.csv /d/f{i}.csv" for i in range(30))
        got = af.named_paths(text)
        assert len(got) == af.MAX_CHECKED and got[:2] == ["/d/f0.csv", "/d/f1.csv"]


@pytest.fixture
def folders(tmp_path):
    data = tmp_path / "fd-data"
    ws = data / "kid" / "data" / "workspace"
    (ws / "saved").mkdir(parents=True)
    (ws / "saved" / "made.csv").write_text("a,b\n")
    (data / "top" / "data" / "workspace" / "chunks").mkdir(parents=True)
    (data / "top" / "data" / "workspace" / "chunks" / "chunk_003.txt").write_text("x")
    return data, ws


class TestMissing:
    def test_whats_not_there_inside_the_agent_folders(self, folders):
        data, ws = folders
        text = (f"Read {data}/top/data/workspace/chunks/chunk_003.txt, wrote "
                f"{data}/top/data/workspace/out/out_003.csv and saved/made.csv and saved/lost.csv.")
        assert af.missing(text, data_dir=data, workspace=ws) == [
            f"{data}/top/data/workspace/out/out_003.csv", "saved/lost.csv"]

    def test_outside_the_agent_folders_is_left_alone(self, folders, tmp_path):
        data, ws = folders
        text = f"Wrote /etc/nope/never.csv and {tmp_path}/elsewhere.csv and saved/../../../../x.csv."
        assert af.missing(text, data_dir=data, workspace=ws) == []

    def test_relative_paths_need_the_agents_workspace(self, folders):
        data, _ = folders
        assert af.missing("wrote saved/lost.csv", data_dir=data) == []

    def test_the_note(self, folders):
        data, ws = folders
        assert af.note("Done, saved/made.csv.", who="Kid", data_dir=data, workspace=ws) == "Done, saved/made.csv."
        got = af.note("Done, delivered to saved/lost.csv.", who="Kid", data_dir=data, workspace=ws)
        assert got.startswith("Done, delivered to saved/lost.csv.\n\n[Flight Deck checked the files")
        assert "Not there: `saved/lost.csv`" in got and "ask Kid to write them" in got


# ── through the deck ─────────────────────────────────────────────────


@pytest.fixture
def kids(deck, users, monkeypatch):
    """bob-agent with two children; one answers with a file it never wrote."""
    reg = server._load_process_registry()
    for slug, port in (("bob-kid", 24170), ("bob-kid2", 24171)):
        reg[slug] = {"slug": slug, "name": slug.replace("-", " ").title(), "owner": BOB, "web_port": port,
                     "web_auth": f"{slug}-token", "parent": "bob-agent"}
    server._save_process_registry(reg)
    for k in ("_fanout_times", "_fanout_active", "_being_asked"):
        getattr(server, k).clear()
    out = deck / "bob-agent" / "data" / "workspace" / "out"
    out.mkdir(parents=True)
    (out / "out_002.csv").write_text("a\n")
    told: list[str] = []

    async def _consult(host, port, auth, message, **kw):
        await asyncio.sleep(0)
        target = "out_003.csv" if port == 24170 else "out_002.csv"
        yield {"ok": True, "done": True,
               "response": f"Done. Delivered to `{out / target}` — 18,240 bytes, sha 0a1b2c3d."}

    async def _notify(port, auth, content):
        told.append(content)
        return True

    monkeypatch.setattr(server, "_consult_peer_events", _consult)
    monkeypatch.setattr(server, "_notify_agent_turn", _notify)
    return {"out": out, "told": told}


class TestTaskAnswers:
    async def test_the_asker_learns_which_file_isnt_there(self, kids):
        r = await _send("bob-agent-token", to="children", message="Judge your chunk.", mode="task")
        assert r.status_code == 200, r.text
        for _ in range(40):
            await asyncio.sleep(0)
            if kids["told"]:
                break
        [summary] = kids["told"]
        kid, kid2 = summary.split("### Bob Kid2")
        assert f"Not there: `{kids['out'] / 'out_003.csv'}`" in kid
        assert "Flight Deck checked" not in kid2  # out_002.csv is there

    async def test_an_ask_too(self, kids):
        r = await _send("bob-agent-token", to="Bob Kid", message="Where is it?", mode="ask")
        assert r.status_code == 200, r.text
        [res] = r.json()["results"]
        assert "Not there: `" in res["answer"] and res["answer"].startswith("Done. Delivered to")
