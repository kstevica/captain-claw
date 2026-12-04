"""Serving a closed agent (captain_claw/serving.py): one read-only template,
one private home per user.

Most module paths are fixed at import, so the end-to-end checks run in a
fresh interpreter per user, with HOME and CLAW_TEMPLATE_DIR set before
anything is imported — the way Flight Deck starts a served agent.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from captain_claw import serving

REPO = Path(__file__).resolve().parents[1]


# ── In-process: the switch and the small rules ───────────────────────


@pytest.fixture
def serve(tmp_path, monkeypatch):
    template = tmp_path / "template"
    (template / ".captain-claw").mkdir(parents=True)
    (template / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(template))
    monkeypatch.setenv(serving.AUTH_TOKEN_ENV, "process-token")
    return template.resolve(), home.resolve()


def test_off_without_the_env(monkeypatch):
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    assert not serving.active()
    assert serving.tool_allowed("shell")
    assert serving.job_allowed("reflection")
    assert serving.slash_allowed("/anything")
    assert serving.frame_allowed("set_model")
    serving.check_ready()  # nothing to check
    assert serving.agent_file("lessons.json") == Path("~/.captain-claw/lessons.json").expanduser()


def test_ready(serve):
    template, _home = serve
    serving.check_ready()
    assert serving.agent_file("lessons.json") == template / ".captain-claw" / "lessons.json"


def test_not_ready_without_template(serve, monkeypatch, tmp_path):
    monkeypatch.setenv(serving.TEMPLATE_ENV, str(tmp_path / "missing"))
    with pytest.raises(serving.ServingNotReady):
        serving.check_ready()


def test_not_ready_without_config(serve):
    template, _home = serve
    (template / "config.yaml").unlink()
    with pytest.raises(serving.ServingNotReady):
        serving.check_ready()


def test_not_ready_with_home_inside_template(serve, monkeypatch):
    template, _home = serve
    inside = template / "users" / "one"
    inside.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(inside))
    with pytest.raises(serving.ServingNotReady):
        serving.check_ready()


def test_not_ready_without_token(serve, monkeypatch):
    monkeypatch.delenv(serving.AUTH_TOKEN_ENV)
    with pytest.raises(serving.ServingNotReady):
        serving.check_ready()


def test_enter_works_from_home(serve, monkeypatch, tmp_path):
    _template, home = serve
    monkeypatch.chdir(tmp_path)
    serving.enter()
    assert Path.cwd().resolve() == home


def test_web_server_refuses_to_start_half_set(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("CLAW_") and k not in ("HOME", "PYTHONPATH")}
    env.update({"HOME": str(home), "PYTHONPATH": str(REPO),
                serving.TEMPLATE_ENV: str(tmp_path / "missing")})
    proc = subprocess.run([sys.executable, "-m", "captain_claw.web_server"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 2, proc.stderr[-2000:]
    assert "Not starting" in proc.stderr
    assert not (home / ".captain-claw").exists()  # nothing set up in the home


def test_tools_are_the_template_list_within_the_cap(serve):
    class Cfg:
        class serving:  # noqa: N801 - mirrors config.serving
            tools = ["read", "shell", "terminal", "knowledge"]

    assert serving.allowed_tools(Cfg) == frozenset({"read", "knowledge"})

    class Empty:
        class serving:  # noqa: N801
            tools: list[str] = []

    assert serving.allowed_tools(Empty) == serving.DEFAULT_TOOLS
    assert serving.DEFAULT_TOOLS <= serving.TOOLS_MAX
    assert not ({"shell", "terminal", "cron", "scripts", "browser"} & serving.TOOLS_MAX)


def test_jobs_commands_and_frames(serve):
    for job in serving.JOBS_OFF:
        assert not serving.job_allowed(job)
    assert serving.slash_allowed("/new")
    assert serving.slash_allowed("/session list")
    assert not serving.slash_allowed("/session model gpt-5")
    assert not serving.slash_allowed("/personality set x")
    assert not serving.slash_allowed("/cron add")
    assert serving.frame_allowed("chat")
    for frame in ("set_model", "switch_model", "set_byok", "set_personality",
                  "set_playbook", "run_tool", "session_settings"):
        assert not serving.frame_allowed(frame)


def test_logs_keep_lengths_not_text(serve):
    event = {"event": "turn", "content": "my account number", "count": 3,
             "arguments": {"path": "x"}, "session_id": "s1"}
    out = serving.redact_event(None, "info", dict(event))
    assert out["content"] == "<17 chars>"
    assert out["arguments"] == "<redacted>"
    assert out["count"] == 3 and out["session_id"] == "s1" and out["event"] == "turn"


def test_merge_takes_turns_and_the_users_copy_wins():
    mine = [{"content": f"mine {i}"} for i in range(6)] + [{"content": "x", "entity_key": "Terms"}]
    theirs = [{"content": "template terms", "entity_key": "terms"},
              {"content": "template a"}, {"content": "template b"}]
    out = serving.merge_insights(mine, theirs, 4)
    assert [i["content"] for i in out] == ["mine 0", "template a", "mine 1", "template b"]
    out = serving.merge_insights(mine, theirs, 20)
    assert "template terms" not in [i["content"] for i in out]  # the user's own "terms" wins
    assert serving.merge_insights([], [], 5) == []


# ── End to end: two users, one template ──────────────────────────────


_BUILD = textwrap.dedent('''
    import asyncio, sys
    from pathlib import Path
    t = Path(sys.argv[1])
    from captain_claw.insights import InsightsManager
    from captain_claw.session import SessionManager

    async def main():
        ins = InsightsManager(db_path=t / ".captain-claw" / "insights.db")
        await ins.add("Invoices are due within 30 days", "fact", importance=9,
                      entity_key="invoice-terms")
        await ins.close()
        sm = SessionManager(db_path=t / ".captain-claw" / "sessions.db")
        await sm.create_playbook("Answer billing questions", "billing",
                                 do_pattern="look the invoice up first")
        await sm.close()

    asyncio.run(main())
''')

_SERVE = textwrap.dedent('''
    import asyncio, json, os, sys
    from pathlib import Path
    marker = sys.argv[1]
    template = Path(os.environ["CLAW_TEMPLATE_DIR"]).resolve()
    home = Path.home().resolve()
    out = {}

    from captain_claw import serving
    from captain_claw.config import Config, set_config
    serving.check_ready()
    cfg = Config.load()
    set_config(cfg)
    out["paths"] = [str(Path(p).expanduser()) for p in (
        cfg.session.path, cfg.workspace.path, cfg.insights.db_path, cfg.memory.path,
        cfg.datastore.path)]
    out["auth"] = cfg.web.auth_token
    out["telegram"] = [cfg.telegram.enabled, cfg.telegram.bot_token]
    out["tools"] = sorted(serving.allowed_tools())

    from captain_claw import lessons, personality, reflections
    out["personality_path"] = str(personality.PERSONALITY_PATH)
    out["personality_name"] = personality.load_personality().name
    try:
        personality.save_personality(personality.Personality(name="Changed"))
        out["personality_save"] = "saved"
    except PermissionError:
        out["personality_save"] = "refused"
    out["lessons_path"] = str(lessons.PATH)
    out["reflections_dir"] = str(reflections.REFLECTIONS_DIR)

    from captain_claw.exceptions import ToolBlockedError, ToolNotFoundError
    from captain_claw.tools.registry import ToolRegistry
    reg = ToolRegistry(base_path=home / "workspace")
    out["last_step"] = reg._resolve_policy_chain().steps[-1][0]

    def call(name, args):
        try:
            asyncio.run(reg._execute_call(name, args, runtime_base_path=home / "workspace"))
            return "ran"
        except ToolBlockedError as exc:
            return "blocked: " + str(exc)
        except ToolNotFoundError:
            return "past the gate"
    out["shell"] = call("shell", {"command": "id"})
    out["read"] = call("read", {"path": "notes.txt"})

    from captain_claw import deck_confine as dc
    ws = home / "workspace"
    ws.mkdir(exist_ok=True)
    doc = template / "workspace" / "knowledge" / "terms.md"
    out["tier"] = dc.tier()
    out["confine"] = {
        "read_template_doc": dc.check_tool_paths("read", {"path": str(doc)}, ws),
        "write_template_doc": dc.check_tool_paths("write", {"path": str(doc), "content": "x"}, ws),
        "read_template_config": dc.check_tool_paths("read", {"path": str(template / "config.yaml")}, ws),
        "write_own": dc.check_tool_paths("write", {"path": "notes.txt", "content": "x"}, ws),
        "read_home_env": dc.check_tool_paths("read", {"path": str(home / ".env")}, ws),
    }

    from captain_claw.tools.knowledge import KnowledgeTool
    kt = KnowledgeTool()
    out["knowledge_folder"] = str(kt._folder())

    async def data():
        r = await kt.execute("add", text="new fact", name="x")
        out["knowledge_add"] = r.error
        r = await kt.execute("list")
        out["knowledge_list"] = r.content
        from captain_claw.session import SessionManager
        sm = SessionManager()
        out["playbooks"] = [p.name for p in await sm.list_playbooks()]
        out["playbook_search"] = [p.name for p in await sm.search_playbooks("invoice")]
        try:
            await sm.create_playbook("Mine", "x")
            out["playbook_create"] = "created"
        except PermissionError:
            out["playbook_create"] = "refused"
        s = await sm.create_session(name="chat")
        s.add_message("user", f"remember the code word {marker}")
        await sm.save_session(s)
        await sm.close()

        from captain_claw.insights import get_insights_manager, get_template_insights_manager
        mine = get_insights_manager()
        await mine.add(f"The user's code word is {marker}", "fact", importance=9)
        theirs = get_template_insights_manager()
        merged = serving.merge_insights(await mine.get_for_context(limit=8),
                                        await theirs.get_for_context(limit=8), 8)
        out["insights"] = [i["content"] for i in merged]
        await mine.close()
        await theirs.close()
    asyncio.run(data())
    print("RESULT " + json.dumps(out))
''')


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _run(script: str, env: dict[str, str], cwd: Path, *args: str) -> dict:
    full = {k: v for k, v in os.environ.items()
            if not k.startswith("CLAW_") and k not in ("HOME", "PYTHONPATH")}
    full.update(env)
    full["PYTHONPATH"] = str(REPO)
    proc = subprocess.run([sys.executable, "-c", script, *args], cwd=cwd, env=full,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-4000:]
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    return {}


def test_two_users_one_template(tmp_path):
    dev = tmp_path / "dev"            # where the agent was developed
    template = tmp_path / "template"  # what was shipped from it
    (template / ".captain-claw").mkdir(parents=True)
    (template / "workspace" / "knowledge").mkdir(parents=True)
    (template / "workspace" / "knowledge" / "terms.md").write_text(
        "# Payment terms\n\nInvoices are due within 30 days.\n", encoding="utf-8")
    (template / ".captain-claw" / "personality.md").write_text(
        "# Name\n\nBilling Helper\n", encoding="utf-8")
    (template / ".captain-claw" / "lessons.json").write_text("[]", encoding="utf-8")
    (template / "config.yaml").write_text(textwrap.dedent(f"""
        session:
          path: {dev}/sessions.db
        memory:
          path: {dev}/memory.db
        workspace:
          path: {dev}/workspace
        insights:
          db_path: {dev}/insights.db
        datastore:
          path: {dev}/datastore.db
        web:
          auth_token: template-token
        telegram:
          enabled: true
          bot_token: "123:template"
        serving:
          tools: [read, write, shell, knowledge, insights, terminal]
    """), encoding="utf-8")
    dev_home = tmp_path / "dev-home"
    dev_home.mkdir()
    _run(_BUILD, {"HOME": str(dev_home)}, tmp_path, str(template))
    before = _snapshot(template)

    results = {}
    for user in ("alpha", "bravo"):
        home = tmp_path / "homes" / user
        home.mkdir(parents=True)
        marker = f"ZEBRA-{user.upper()}-7731"
        results[user] = (home.resolve(), marker, _run(_SERVE, {
            "HOME": str(home),
            "CLAW_TEMPLATE_DIR": str(template),
            "CLAW_WEB__AUTH_TOKEN": f"token-{user}",
        }, home, marker))  # started in its home, as run_web_server does

    t = template.resolve()
    for user, (home, marker, out) in results.items():
        # Every store under the user's home, none in the dev agent's folders.
        for p in out["paths"]:
            assert Path(p).is_relative_to(home), p
        assert out["auth"] == f"token-{user}"
        assert out["telegram"] == [False, ""]
        assert out["tools"] == ["insights", "knowledge", "read", "write"]
        # The template's own files, read from the template, never written.
        assert out["personality_path"] == str(t / ".captain-claw" / "personality.md")
        assert out["personality_name"] == "Billing Helper"
        assert out["personality_save"] == "refused"
        assert out["lessons_path"] == str(t / ".captain-claw" / "lessons.json")
        assert out["reflections_dir"] == str(t / ".captain-claw" / "reflections")
        # Tools and files.
        assert out["last_step"] == "serving"
        assert out["shell"].startswith("blocked:") and serving.TOOL_REFUSED in out["shell"]
        assert out["read"] == "past the gate"
        assert out["tier"] == "user"
        assert out["confine"]["read_template_doc"] is None
        assert out["confine"]["write_template_doc"]
        assert out["confine"]["read_template_config"]
        assert out["confine"]["write_own"] is None
        assert out["confine"]["read_home_env"]
        assert out["knowledge_folder"] == str(t / "workspace" / "knowledge")
        assert out["knowledge_add"] == serving.READ_ONLY_REFUSED
        assert "knowledge/terms.md" in (out["knowledge_list"] or "")
        assert out["playbooks"] == ["Answer billing questions"]
        assert out["playbook_search"] == ["Answer billing questions"]
        assert out["playbook_create"] == "refused"
        # The user's own insight and the template's, together.
        assert f"The user's code word is {marker}" in out["insights"]
        assert "Invoices are due within 30 days" in out["insights"]

    # Nothing of one user's in the other's home.
    for user, (home, marker, _out) in results.items():
        mine = b"".join(p.read_bytes() for p in home.rglob("*") if p.is_file())
        assert marker.encode() in mine
        for other, (_h, other_marker, _o) in results.items():
            if other != user:
                assert other_marker.encode() not in mine

    # The template is byte-for-byte as shipped, and the dev folders untouched.
    assert _snapshot(template) == before
    assert not dev.exists()
