"""Serving mode: one closed agent per user, started from a read-only template.

A serving deck (``docs/serving-closed-agents-plan.md``) runs one agent process
per user of an external system. Two folders make that process:

* the **template** (``CLAW_TEMPLATE_DIR``): everything the agent's manager
  decided — config, instructions, personality, skills, playbooks, lessons,
  insights and documents shipped from the dev deck. It is laid out like an
  agent's HOME and is only ever read::

      <template>/config.yaml                  the agent's config
      <template>/.captain-claw/config.yaml    optional overlay (as a HOME has)
      <template>/.captain-claw/…              settings files, lessons.json,
                                              reflections/, skills/,
                                              insights.db, sessions.db (playbooks)
      <template>/workspace/knowledge/         the setup's documents

* the **home** (``HOME``): everything that is this user's — conversations,
  memory, insights, datastore, topics, files. Also laid out like an agent's
  HOME, so the stores themselves don't change.

``CLAW_TEMPLATE_DIR`` set *is* serving mode, and it fails closed:

* config comes from the template only — the home's and the working folder's
  ``config.yaml`` are never read — and every data path is pinned under HOME
  whatever the template says (:func:`apply_config`);
* the template's settings files are read from the template, never from the
  home (:func:`agent_file`), so nothing the agent writes can change them;
* the tools are the template's ``serving.tools`` within :data:`TOOLS_MAX`
  (:func:`allowed_tools`): a tool added to Captain later stays off here until
  someone adds it to that set;
* file tools are held to the home, with the template readable
  (``deck_confine``);
* jobs that report to someone else, or teach the agent for every user, are
  off (:func:`job_allowed`);
* log events lose their text fields (:func:`redact_event`).

Credentials are not this module's: a serving deck records the user as the
process's owner, so the deck's credential routes answer for that user alone.
Its account tools stay listed before the user connected the account; one
called then asks the deck to send the user a connect link
(:func:`connect_needed`).
"""

from __future__ import annotations

import os
from itertools import zip_longest
from pathlib import Path
from typing import Any

TEMPLATE_ENV = "CLAW_TEMPLATE_DIR"
AUTH_TOKEN_ENV = "CLAW_WEB__AUTH_TOKEN"

# The most a served agent can have. Each one acts only on the user's own
# things (their home, their memory, their accounts through the deck) or on
# the public web. Not here, so never in serving: tools that run code or drive
# a computer, reach other agents or people, schedule work, spend money,
# publish, or change the agent itself.
TOOLS_MAX = frozenset({
    # the public web
    "web_search", "web_fetch", "web_fetch_batch", "web_get",
    # the user's own memory (their home, or the deck keyed by them)
    "insights", "topics", "todo", "contacts", "intentions", "datastore",
    "typesense", "external_memory", "history", "sessions",
    # the template's documents (read only while serving)
    "knowledge",
    # files, held to the home by deck_confine
    "read", "write", "edit", "glob", "grep",
    "pdf_extract", "docx_extract", "xlsx_extract", "pptx_extract",
    "docx", "xlsx", "pptx", "ocr_pdf", "ocr_image", "image_ocr",
    "summarize_files", "visualize", "image_vision", "video_vision",
    "image_gen", "image_manipulation", "audio", "pocket_tts",
    # the user's own accounts, through the deck's credential routes
    "google_mail", "google_calendar", "google_drive",
    "microsoft_mail", "microsoft_calendar", "microsoft_onedrive",
    "imap_mail",
    # asking the user
    "ask_user",
})

# When the template names no serving tools: talk, the web, the user's own
# memory and reading their files.
DEFAULT_TOOLS = frozenset({
    "web_search", "web_fetch", "web_get",
    "insights", "topics", "todo", "contacts", "history", "sessions",
    "knowledge", "read", "glob", "grep",
    "pdf_extract", "docx_extract", "xlsx_extract", "pptx_extract",
    "ask_user",
})

TOOL_REFUSED = "Not available on this agent."
READ_ONLY_REFUSED = "That belongs to the agent's setup, which can't be changed here."

# Jobs that tell someone else about a user's conversations, or change the
# agent for every user. Lesson proposals come back once they go to the
# manager and skip turns that touched the user's mail or files (plan §6.7).
JOBS_OFF = frozenset({
    "reflection",          # reflections are the template's
    "playbook_distill",    # playbooks are the template's
    "lesson_proposal",     # would land in this user's own inbox (plan §6.7)
    "tool_proposal",       # custom-tool drafts for an owner
    "intention_proposal",  # proposals to an owner's channels
    "cron",                # no schedules while serving
})

# Slash commands a user's chat may run: their own conversations only.
SLASH_ALLOWED = frozenset({
    "/help", "/h", "/clear", "/new", "/compact", "/history",
    "/stop", "/cancel", "/session", "/sessions",
})
# ``/session`` subcommands that change the agent rather than the conversation.
SESSION_SUB_REFUSED = frozenset({"model"})

# Chat-socket frames a user's process takes: talking to the agent and
# answering it. Never a change to its model, keys, personality, playbooks or
# session instructions, nor the owner's automation rail (run_tool).
WS_FRAMES = frozenset({
    "chat", "command", "cancel", "approval_response", "btw", "message_feedback",
})

# Structured log fields that can carry what a user wrote or read.
REDACT_KEYS = frozenset({
    "content", "text", "query", "preview", "body", "subject", "snippet",
    "prompt", "reply", "response", "question", "answer", "user_message",
    "message_text", "selector", "args", "arguments",
})


class ServingNotReady(RuntimeError):
    """The process can't serve: the template or the home is missing or wrong."""


# ── The switch ───────────────────────────────────────────────────────


def active() -> bool:
    """Serving mode: ``CLAW_TEMPLATE_DIR`` is set (even to a missing folder —
    that is a deck error, refused by :func:`check_ready`, never normal mode)."""
    return bool((os.environ.get(TEMPLATE_ENV) or "").strip())


def template_dir() -> Path | None:
    raw = (os.environ.get(TEMPLATE_ENV) or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def home_dir() -> Path:
    return Path.home().resolve()


def workspace_dir() -> Path:
    """The user's workspace (saved files live under it)."""
    return home_dir() / "workspace"


def check_ready() -> None:
    """Raise :class:`ServingNotReady` unless the template and the home make a
    serving process: both exist, neither holds the other, and the deck gave
    this process its own web auth token."""
    if not active():
        return
    template = template_dir()
    home = home_dir()
    if template is None or not template.is_dir():
        raise ServingNotReady(f"{TEMPLATE_ENV} is not a folder: {template}")
    if not (template / "config.yaml").is_file() and not (template / ".captain-claw" / "config.yaml").is_file():
        raise ServingNotReady(f"The template has no config.yaml: {template}")
    if not home.is_dir():
        raise ServingNotReady(f"HOME is not a folder: {home}")
    if _within(home, template) or _within(template, home):
        raise ServingNotReady("HOME and the template must be separate folders")
    if not (os.environ.get(AUTH_TOKEN_ENV) or "").strip():
        raise ServingNotReady(f"{AUTH_TOKEN_ENV} is not set: a served agent needs its own web auth token")


def enter() -> None:
    """Start a serving process, before its config is loaded: refuse a
    half-set one (:func:`check_ready`), then work from the user's home —
    tools resolve some paths against the working folder, and the config
    reads ``.env`` there. A no-op outside serving."""
    if not active():
        return
    check_ready()
    os.chdir(home_dir())


def _within(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


# ── Files the template owns ──────────────────────────────────────────


def agent_file(rel: str) -> Path:
    """Where a settings file the template owns is read: the template's
    ``.captain-claw/<rel>`` while serving, else ``~/.captain-claw/<rel>``."""
    template = template_dir()
    if template is not None:
        return template / ".captain-claw" / rel
    return Path("~/.captain-claw").expanduser() / rel


def read_only_uri(path: Path) -> str:
    """SQLite URI that opens a template database read-only. ``immutable``:
    a template never changes under a running process (a new one replaces
    it), and a read-only folder has no room for WAL side files. A template's
    databases must therefore be checkpointed when it is built."""
    return Path(path).resolve().as_uri() + "?mode=ro&immutable=1"


def template_workspace() -> Path | None:
    template = template_dir()
    return template / "workspace" if template is not None else None


def config_paths() -> tuple[Path, Path] | None:
    """(base, overlay) config files while serving, else None — the template's
    ``config.yaml`` and its ``.captain-claw/config.yaml``, the same merge an
    agent's working folder and HOME get."""
    template = template_dir()
    if template is None:
        return None
    return template / "config.yaml", template / ".captain-claw" / "config.yaml"


# ── Config ───────────────────────────────────────────────────────────


def apply_config(cfg: Any) -> None:
    """Pin a loaded config for serving: data under HOME, the template's own
    folders read from the template, nothing that reaches anyone else. A no-op
    outside serving."""
    if not active():
        return
    home = home_dir()
    template = template_dir()

    # Every store this user writes: under their HOME, whatever the template's
    # config said (a dev agent's config names its own absolute paths).
    cfg.memory.path = "~/.captain-claw/memory.db"
    cfg.session.path = str(home / ".captain-claw" / "sessions.db")
    cfg.workspace.path = str(workspace_dir())
    cfg.datastore.path = "~/.captain-claw/datastore.db"
    cfg.insights.db_path = "~/.captain-claw/insights.db"
    cfg.nervous_system.db_path = "~/.captain-claw/intuitions.db"
    cfg.conversation_topics.db_path = "~/.captain-claw/conversation_topics.db"
    cfg.sister_session.db_path = "~/.captain-claw/sister_sessions.db"
    cfg.autonomous_work.db_path = "~/.captain-claw/autonomy.db"
    cfg.cognitive_metrics.db_path = "~/.captain-claw/cognitive_metrics.db"
    cfg.mcp_serve.log_path = "~/.captain-claw/mcp_server.log"

    # The template's skills; no other folders, and no code loaded from them.
    cfg.skills.managed_dir = str(template / ".captain-claw" / "skills") if template else ""
    cfg.skills.load.extra_dirs = []
    cfg.skills.load.plugin_dirs = []
    cfg.tools.plugin_dirs = []
    cfg.tools.read.extra_dirs = []
    cfg.tools.read.gdrive_folders = []

    # Nothing that talks to anyone but this user, through the deck.
    cfg.telegram.enabled = False
    cfg.telegram.bot_token = ""
    cfg.telegram.shared_bot = False
    cfg.telegram.groups = False
    cfg.slack.enabled = False
    cfg.slack.bot_token = ""
    cfg.slack.app_token = ""
    cfg.discord.enabled = False
    cfg.discord.bot_token = ""
    cfg.twitter.enabled = False
    cfg.botport.enabled = False
    cfg.old_man.enabled = False
    cfg.google_oauth.enabled = False   # the deck holds the user's Google
    cfg.web.public_run = ""
    cfg.web.enabled = True             # the deck talks to it; never the terminal UI
    cfg.sister_session.enabled = False
    cfg.autonomous_work.enabled = False
    cfg.mcp_serve.enabled = False
    cfg.lesson_proposals.enabled = False
    cfg.tool_proposals.enabled = False
    cfg.scripts_memory.enabled = False
    cfg.apis_memory.enabled = False
    cfg.logging.llm_session_logging = False

    # This process's own token, from the deck — never one a template carries.
    cfg.web.auth_token = (os.environ.get(AUTH_TOKEN_ENV) or "").strip()


# ── Tools, jobs, commands ────────────────────────────────────────────


def allowed_tools(cfg: Any = None) -> frozenset[str]:
    """The tools a served agent may use: the template's ``serving.tools``
    (or :data:`DEFAULT_TOOLS` when it names none), within :data:`TOOLS_MAX`."""
    if cfg is None:
        try:
            from captain_claw.config import get_config

            cfg = get_config()
        except Exception:
            cfg = None
    named = []
    try:
        named = [str(t).strip() for t in (cfg.serving.tools or []) if str(t).strip()]
    except Exception:
        named = []
    chosen = frozenset(named) if named else DEFAULT_TOOLS
    return chosen & TOOLS_MAX


def tool_allowed(name: str) -> bool:
    return (not active()) or name in allowed_tools()


def job_allowed(job: str) -> bool:
    return (not active()) or job not in JOBS_OFF


def frame_allowed(msg_type: str) -> bool:
    return not active() or str(msg_type or "") in WS_FRAMES


def slash_allowed(text: str) -> bool:
    if not active():
        return True
    words = str(text or "").strip().lower().split()
    head = words[0] if words else ""
    if head == "/session" and len(words) > 1 and words[1] in SESSION_SUB_REFUSED:
        return False
    return head in SLASH_ALLOWED


# ── Accounts not connected yet ───────────────────────────────────────

ACCOUNT_LABELS = {"google": "Google", "microsoft": "Microsoft", "imap": "email (IMAP)"}


def connect_unreachable(account: str) -> str:
    label = ACCOUNT_LABELS.get(account, account)
    return (f"The user hasn't connected their {label} account, and it can't be connected from here "
            "right now. Tell them so; don't retry, and don't reach the account any other way.")


async def connect_needed(account: str) -> str:
    """A tool needs *account*, which the user hasn't connected: the deck sends
    their app a link to connect it (POST /fd/serving/connect-needed). What
    the agent tells the user."""
    import httpx

    from captain_claw import fd_client

    base = fd_client.flight_deck_base()
    if not base:
        return connect_unreachable(account)
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(f"{base}/fd/serving/connect-needed", json={"account": account},
                                     headers=fd_client.flight_deck_headers())
        if resp.status_code == 200:
            text = str((resp.json() or {}).get("text") or "").strip()
            if text:
                return text
    except Exception:
        pass
    return connect_unreachable(account)


# ── Logs ─────────────────────────────────────────────────────────────


def redact_event(_logger: Any, _method: str, event: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: while serving, a text field becomes its length."""
    if not active():
        return event
    for key in list(event):
        if key in REDACT_KEYS:
            value = event[key]
            if isinstance(value, str):
                event[key] = f"<{len(value)} chars>"
            elif value is not None and not isinstance(value, (int, float, bool)):
                event[key] = "<redacted>"
    return event


# ── Merging the template's insights with the user's ──────────────────


def merge_insights(mine: list[dict], template: list[dict], limit: int) -> list[dict]:
    """The user's own insights and the template's, taking turns (the user's
    first), each once by entity key, else by text — the user's copy wins —
    at most *limit*. Turns, so neither side crowds the other out."""

    def key(item: dict) -> str:
        return str(item.get("entity_key") or "").strip().lower() or \
            " ".join(str(item.get("content") or "").lower().split())

    mine = [i for i in (mine or []) if isinstance(i, dict) and key(i)]
    theirs = [i for i in (template or []) if isinstance(i, dict) and key(i)]
    own = {key(i) for i in mine}
    theirs = [i for i in theirs if key(i) not in own]
    out: list[dict] = []
    seen: set[str] = set()
    for pair in zip_longest(mine, theirs):
        for item in pair:
            if item is None or key(item) in seen:
                continue
            if len(out) >= max(0, int(limit)):
                return out
            seen.add(key(item))
            out.append(item)
    return out
