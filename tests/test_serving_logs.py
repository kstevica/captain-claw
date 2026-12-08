"""Logs while serving (log_redact.py, serving.py, serving_deck.py).

A served user's agent and a serving deck write logs the deck's admins read.
A line says what happened and to which thing — never what a user wrote or
read. Each test sends canaries (text, an email address, a phone number)
through the real pipeline and looks for them in what was written.
"""

from __future__ import annotations

import io
import logging
import re
import types

import pytest
import structlog

from captain_claw import log_redact, serving, tool_audit

CANARY = "CANARY-7f3a"
EMAIL = "jane.doe@example.com"
PHONE = "+1 555 010 0142"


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
    return home


@pytest.fixture
def clean_logging(monkeypatch):
    """Whatever a test configures, put back: structlog, the root logger,
    httpx's and LiteLLM's loggers, LiteLLM's switches, and the filters on
    every handler (a serving deck masks all of them, pytest's own too: later
    tests' captured lines came out masked)."""
    root = logging.getLogger()
    saved = (list(root.handlers), root.level)
    named = {n: (list(logging.getLogger(n).handlers), logging.getLogger(n).level, logging.getLogger(n).propagate)
             for n in ("httpx", "httpcore", "uvicorn", "uvicorn.access", *serving.LITELLM_LOGGERS)}
    loggers = [root, *(lg for lg in logging.root.manager.loggerDict.values() if isinstance(lg, logging.Logger))]
    filters = {h: list(h.filters) for lg in loggers for h in lg.handlers}
    monkeypatch.setattr(serving, "_litellm_quiet", False)
    monkeypatch.delenv("LITELLM_LOG", raising=False)
    yield
    structlog.reset_defaults()
    for handler, kept in filters.items():
        handler.filters[:] = kept
    root.handlers[:] = saved[0]
    root.setLevel(saved[1])
    for name, (handlers, level, propagate) in named.items():
        lg = logging.getLogger(name)
        lg.handlers[:] = handlers
        lg.setLevel(level)
        lg.propagate = propagate


def _plain(text: str) -> str:
    """A console line without its colours."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _leaks(text: str) -> list[str]:
    return [c for c in (CANARY, EMAIL, "555 010 0142", "example.com/private") if c in text]


# ── the redaction ────────────────────────────────────────────────────


def test_a_line_keeps_what_happened_and_never_what_was_said(serve):
    event = {
        "event": f"mail to {EMAIL} sent", "level": "info", "timestamp": "2026-12-04T10:00:00",
        "tool": "google_mail", "action": "send", "model": "gpt-x", "session_id": "s-1",
        "message_id": f"m-{EMAIL}", "count": 3, "ok": True, "took_ms": 12.5,
        "content": f"{CANARY} my words", "task_name": CANARY, "url": "https://example.com/private",
        "arguments": {"to": EMAIL}, "rows": [CANARY, CANARY], "blob": CANARY.encode(),
        "error": f"couldn't reach {EMAIL} at {PHONE}: {'x' * 400}",
    }
    out = serving.redact_event(None, "info", dict(event))
    assert _leaks(repr(out)) == [], out
    assert out["tool"] == "google_mail" and out["action"] == "send" and out["model"] == "gpt-x"
    assert out["session_id"] == "s-1" and out["message_id"] == "…"    # an email in an id, masked
    assert out["count"] == 3 and out["ok"] is True and out["took_ms"] == 12.5
    assert out["content"] == f"<{len(event['content'])} chars>"
    assert out["arguments"] == "<1 items>" and out["rows"] == "<2 items>"
    assert out["blob"] == f"<{len(CANARY)} bytes>"
    assert out["event"] == "mail to … sent"
    assert len(out["error"]) <= log_redact.TEXT_MAX and out["error"].startswith("couldn't reach …")


def test_a_traceback_keeps_its_frames_and_masks_its_messages(serve):
    try:
        try:
            raise ValueError(f"no account for {EMAIL}")
        except ValueError as inner:
            raise RuntimeError(f"call {PHONE} failed") from inner
    except RuntimeError:
        import traceback

        text = traceback.format_exc()
    out = serving.redact_event(None, "error", {"event": "boom", "exception": text})["exception"]
    assert _leaks(out) == []
    assert 'File "' in out and "test_a_traceback_keeps_its_frames" in out
    assert "ValueError: no account for …" in out and "RuntimeError: call … failed" in out


def test_elsewhere_a_line_is_untouched(monkeypatch):
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    event = {"event": "x", "content": CANARY}
    assert serving.redact_event(None, "info", dict(event)) == event


# ── a served agent's logs, end to end ────────────────────────────────


def _agent_logging(monkeypatch, level="DEBUG"):
    from captain_claw import logging as cc_logging
    from captain_claw.config import Config

    cfg = Config()
    cfg.logging.level = level
    cfg.logging.format = "console"
    monkeypatch.setattr(cc_logging, "get_config", lambda: cfg)
    monkeypatch.setattr(cc_logging, "_system_log_sink", None)
    cc_logging.configure_logging()


def test_a_served_agents_lines_carry_no_canary(serve, clean_logging, monkeypatch, capsys):
    _agent_logging(monkeypatch)
    log = structlog.get_logger("canary")
    log.debug("debug %s", CANARY)                                  # below INFO: never written
    log.info("read %s for %s", CANARY, EMAIL, content=CANARY, tool="read")
    log.warning("send failed", error=f"no route to {EMAIL}", reply=CANARY)
    try:
        raise ValueError(f"bad number {PHONE}")
    except ValueError:
        log.exception("tool crashed", tool="web_fetch")
    text = _plain("".join(capsys.readouterr()))
    assert _leaks(text) == [], text
    assert "read %s for %s" in text and "positional_args=2" in text and "tool=read" in text
    assert "debug %s" not in text
    assert "ValueError: bad number …" in text


def test_the_stdlibs_lines_go_through_the_same_redaction(serve, clean_logging, monkeypatch, capsys):
    _agent_logging(monkeypatch, level="INFO")
    logging.getLogger("some.library").warning("token %s for %s", CANARY, EMAIL)
    logging.getLogger("some.library").info("quiet %s", CANARY)            # below WARNING
    logging.getLogger("httpx").warning("HTTP Request: GET %s", "https://example.com/private?q=" + CANARY)
    try:
        raise OSError(f"{EMAIL} refused")
    except OSError:
        logging.getLogger("asyncio").error("Task exception was never retrieved", exc_info=True)
    text = _plain("".join(capsys.readouterr()))
    assert _leaks(text) == [], text
    assert "token %s for %s" in text and "quiet %s" not in text
    assert "OSError: … refused" in text
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING


def test_litellm_is_quiet_while_serving(serve, clean_logging, monkeypatch):
    import litellm

    for flag in ("turn_off_message_logging", "redact_messages_in_exceptions", "suppress_debug_info"):
        monkeypatch.setattr(litellm, flag, False)
    logging.getLogger("LiteLLM").addHandler(logging.StreamHandler(io.StringIO()))
    serving.quiet_litellm()
    assert litellm.turn_off_message_logging and litellm.redact_messages_in_exceptions
    assert litellm.suppress_debug_info
    for name in serving.LITELLM_LOGGERS:
        lg = logging.getLogger(name)
        assert lg.handlers == [] and lg.propagate and lg.level == logging.ERROR
    import os

    assert os.environ["LITELLM_LOG"] == "CRITICAL"


def test_a_debug_level_is_pinned_to_info(serve):
    from captain_claw.config import Config

    cfg = Config()
    cfg.logging.level = "DEBUG"
    serving.apply_config(cfg)
    assert cfg.logging.level == "INFO"
    cfg.logging.level = "WARNING"
    serving.apply_config(cfg)
    assert cfg.logging.level == "WARNING"


def test_a_model_provider_never_quotes_a_served_users_answer(serve, monkeypatch):
    from captain_claw.llm import LLMProvider

    provider = types.SimpleNamespace(log_content=True)
    provider._may_quote = types.MethodType(LLMProvider._may_quote, provider)
    assert LLMProvider._content_preview(provider, CANARY, 50) == ""
    monkeypatch.delenv(serving.TEMPLATE_ENV)
    assert LLMProvider._content_preview(provider, CANARY, 50) == CANARY


def test_no_llm_session_file_while_serving(serve):
    from captain_claw.agent import Agent

    calls = []

    class _Recorder:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append(name)

    agent = types.SimpleNamespace(llm_session_logging=True, _llm_logger=_Recorder(),
                                  instructions=_Recorder(), provider=None,
                                  _current_session_slug=lambda: "s")
    Agent._log_llm_call(agent, "turn", [], None, instruction_files=["x"])
    assert calls == []
    serving_env = serving.TEMPLATE_ENV
    import os

    saved = os.environ.pop(serving_env)
    try:
        Agent._log_llm_call(agent, "turn", [], None, instruction_files=["x"])
    finally:
        os.environ[serving_env] = saved
    assert "set_session" in calls and "log_call" in calls     # elsewhere it writes


# ── the tool-call register ───────────────────────────────────────────


class _Spool:
    def __init__(self):
        self.added: list[dict] = []
        self.ended: list[str] = []

    def add(self, boot, seq, now, body):
        self.added.append(body)

    def end(self, boot, seq, outcome, reason, duration_ms, ended_at, refs):
        self.ended.append(reason)


@pytest.fixture
def spool(monkeypatch):
    s = _Spool()
    monkeypatch.setattr(tool_audit, "enabled", lambda: True)
    monkeypatch.setattr(tool_audit, "_spool", lambda: s)
    monkeypatch.setattr(tool_audit, "_ensure_shipper", lambda: None)
    return s


def test_a_served_users_calls_are_registered_by_shape(serve, spool):
    args = {"action": "Send", "to": EMAIL, "body": f"{CANARY} hello", "attachments": ["a", "b"],
            "count": 2, "_agent": object()}
    handle = tool_audit.start("google_mail", args, session_id="s-1")
    tool_audit.finish(handle, "error", f"couldn't send to {EMAIL} ({PHONE})")
    params = spool.added[0]["params"]
    assert params == {"action": "send", "to": f"<{len(EMAIL)} chars>",
                      "body": f"<{len(args['body'])} chars>", "attachments": "<2 items>", "count": 2}
    assert _leaks(repr(spool.added) + repr(spool.ended)) == []
    assert spool.ended == ["couldn't send to … (…)"]


def test_elsewhere_calls_keep_their_masked_params(monkeypatch, spool):
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    handle = tool_audit.start("google_mail", {"action": "send", "to": EMAIL}, session_id="s-1")
    tool_audit.finish(handle, "error", f"couldn't send to {EMAIL}")
    assert spool.added[0]["params"]["to"] == EMAIL
    assert EMAIL in spool.ended[0]


# ── a serving deck's logs ────────────────────────────────────────────


@pytest.fixture
def deck_logs(monkeypatch, clean_logging):
    from captain_claw.flight_deck import serving_deck

    monkeypatch.setenv(serving_deck.SERVING_ENV, "1")
    monkeypatch.delenv(serving.TEMPLATE_ENV, raising=False)
    sink = io.StringIO()
    handler = logging.StreamHandler(sink)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    # As the deck's server module sets them: an earlier test that ran uvicorn
    # with its default logging config gave both their own handler and
    # turned propagate off, so access lines never reached the root.
    for name in ("uvicorn", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    serving_deck.harden_logs()
    return sink


def test_a_serving_decks_lines_carry_no_canary(deck_logs, capsys):
    log = structlog.get_logger("deck")
    log.info("user %s connected %s", EMAIL, CANARY, slug="helper", port=24101, path=CANARY)
    try:
        raise KeyError(EMAIL)
    except KeyError:
        log.exception("route failed", user_id="u-1")
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "203.0.113.9:5000", "GET",
                                             f"/fd/x?email={EMAIL}", "1.1", 200)
    logging.getLogger("flight_deck").warning("mail for %s", EMAIL)
    text = "".join(capsys.readouterr()) + deck_logs.getvalue()
    assert _leaks(text) == [], text
    assert "user %s connected %s" in text and "slug=helper" in text and "port=24101" in text
    assert "route failed" in text and "KeyError" in text
    assert "GET /fd/x?email=…" in deck_logs.getvalue()
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING


def test_a_serving_deck_logs_no_local_variables(deck_logs, capsys):
    secret = CANARY  # noqa: F841 — a local the traceback must not print
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        structlog.get_logger("deck").exception("failed")
    text = "".join(capsys.readouterr())
    assert "RuntimeError: boom" in text and CANARY not in text


def test_a_persons_own_deck_keeps_its_lines(monkeypatch, clean_logging):
    from captain_claw.flight_deck import serving_deck

    monkeypatch.delenv(serving_deck.SERVING_ENV, raising=False)
    before = structlog.get_config()["processors"]
    serving_deck.harden_logs()
    assert structlog.get_config()["processors"] == before
    event = {"event": "x", "content": CANARY}
    assert serving_deck.redact_event(None, "info", dict(event)) == event


def test_link_paths_never_reach_the_access_log():
    from captain_claw.flight_deck.server import _RedactQueryTokenFilter as F

    line = ('203.0.113.9 - "GET /link/connect/tok_abcdef123?x=1 HTTP/1.1" 200 '
            '"POST /link/users/jane.doe@example.com/connect" "GET /link/files/f_0011aa"')
    out = F.redact(line)
    assert "tok_abcdef123" not in out and EMAIL not in out and "f_0011aa" not in out
    assert "/link/connect/…?x=1" in out and "/link/users/…/connect" in out and "/link/files/…" in out


async def test_a_link_never_logs_a_files_name(caplog):
    from captain_claw.flight_deck.agent_link import _LinkConn

    sent = []

    async def _boom(path, agent):
        raise FileNotFoundError(path)

    async def _send(frame):
        sent.append(frame)

    conn = types.SimpleNamespace(link={"id": "L1"}, _fetch_file=_boom, send_json=_send)
    with caplog.at_level(logging.WARNING):
        await _LinkConn._send_files(conn, [{"name": "Jane Doe tax return.pdf",
                                            "path": "/homes/x/Jane Doe tax return.pdf"}], "r1")
    assert "Doe" not in caplog.text and "a file not sent" in caplog.text
    assert sent and sent[0]["name"] == "Jane Doe tax return.pdf"    # the user still sees it
