"""Where a user message came from — the *source* recorded on it.

Every user message an agent stores carries its source: the web chat, the
Captain Claw app, smart glasses, WhatsApp, Telegram, a handheld device (and
which kind), a scheduled task, a flow, another agent … with a label a person
would read ("M5Stack StickS3 (stick)"). It sits beside the message's
``channel``, which stays the chat *surface* whose rules the turn renders
(glasses / whatsapp / messenger / device): the Android app talks over the
glasses surface, but its source is ``app``.

A source is ``<channel>`` or ``<channel>:<kind>`` (``device:sticks3``,
``glasses:meta-display``). The agent's per-channel reasoning effort is keyed
the same way and looked up most specific first (see
``llm.reasoning.configured_effort``).
"""

from __future__ import annotations

import re
from typing import Any

# The channels, as the settings list them.
SOURCE_LABELS: dict[str, str] = {
    "web": "Web chat",
    "app": "Captain app",
    "glasses": "Smart glasses",
    "browser": "Browser extension",
    "whatsapp": "WhatsApp",
    "telegram": "Telegram",
    "messenger": "Messenger",
    "discord": "Discord",
    "device": "Device",
    "scheduled": "Scheduled tasks",
    "flow": "Flows",
    "agent": "Other agents",
    "autonomy": "Autonomous work",
    "taskboard": "Tasks",
    "line": "Your Line",
    "api": "API and MCP",
    "link": "Agent links",
    "exam": "Onboarding exams",
    "public": "Public link",
    "member": "Shared-agent members",
}

# Kinds with a name of their own.
KIND_LABELS: dict[str, str] = {
    "device:sticks3": "M5Stack StickS3",
    "device:stopwatch": "M5Stack StopWatch",
    "device:papercolor": "M5Stack PaperColor",
    "device:epaper154": "Waveshare ePaper 1.54",
    "device:epaper154_touch": "Waveshare Touch ePaper 1.54",
    "glasses:meta-display": "Meta Ray-Ban Display",
    "glasses:rokid-lumen": "Rokid glasses",
    "app:android": "Captain app (Android)",
    "app:browser": "Captain app (browser)",
    "browser:mac": "Captain for Mac",
    "browser:windows": "Captain for Windows",
    "public:agent": "A visitor's AI agent",
}

# The groups the agent settings show, in order: (title, sources). Web chat is
# not among them — its effort is the chat box's picker.
SETTINGS_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Messaging", ("whatsapp", "telegram", "messenger", "discord")),
    ("Apps and devices", ("app", "browser", "browser:mac", "browser:windows", "glasses", "device:sticks3", "device:stopwatch", "device:papercolor",
                          "device:epaper154", "device:epaper154_touch")),
    ("Automated", ("scheduled", "flow", "agent", "autonomy", "taskboard", "line", "api", "link")),
    ("Other people", ("member", "public")),
)

# The level a source's turns run at while the agent's settings say nothing that covers them (no level for the
# source, none for its channel, no default). Work in the windows of a person's Mac is many short steps, each one
# waited for by someone watching: a model left to its own level thought for minutes of a four-minute turn there.
BUILT_IN_EFFORT: dict[str, str] = {"browser:mac": "low", "browser:windows": "low"}
# The most one call of such a turn thinks, in characters, while it runs at that level: past it the call is
# stopped and asked again with thinking off (thinking_watch). A step in a window is small. A model that wrote
# 9,000 to 16,000 characters over one, eight times in a turn, spent four of its seven minutes on them, and the
# three it was stopped on answered well without.
BUILT_IN_THINKING: dict[str, int] = {"browser:mac": 6_000, "browser:windows": 6_000}

# A turn's automation kind (mail_authority.AUTOMATION_KINDS) → its source.
_AUTOMATION_SOURCES = {
    "fd_scheduler": "scheduled", "cron": "scheduled",
    "flow": "flow", "flow_tool": "flow",
    "peer": "agent", "peer_relay": "agent", "sister": "agent", "botport": "agent",
    "fd_worker": "agent", "being": "agent",
    "autonomy": "autonomy", "autonomy_tool": "autonomy", "plan": "autonomy", "bat": "autonomy",
    "mcp_task": "api", "a2a_task": "api",
    "link": "link",
    "exam": "exam",
    "taskboard": "taskboard",
    "line": "line",
    # Handed over by another of the owner's agents, or an email that came to
    # the agent: both are Taskboard work.
    "colleague": "taskboard",
    "inbox": "taskboard",
}
# A turn's channel (the surface or the entry point) → its source.
_CHANNEL_SOURCES = {
    "web": "web", "whatsapp": "whatsapp", "telegram": "telegram", "messenger": "messenger",
    "glasses": "glasses", "device": "device", "discord": "discord", "public": "public",
    "member": "member", "api": "api", "mcp": "api",
}
# A turn's origin (msg_origin) → its source, when nothing else says.
_ORIGIN_SOURCES = {
    "cron": "scheduled", "worker_task": "agent", "delegated_result": "agent", "fleet_notice": "agent",
}

_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_LABEL_MAX = 80


def normalize(source: Any) -> str:
    """A well-formed source (known channel, optional ``:kind``), else ""."""
    text = str(source or "").strip().lower()
    channel, _, kind = text.partition(":")
    if channel not in SOURCE_LABELS:
        return ""
    if not kind:
        return channel
    return f"{channel}:{kind}" if _KIND_RE.match(kind) else channel


def channel_of(source: str) -> str:
    return str(source or "").partition(":")[0]


def label_for(source: str, given: Any = "") -> str:
    """How a person names *source*: the label a bridge sent, else the kind's
    or the channel's own name."""
    text = " ".join(str(given or "").split())[:_LABEL_MAX]
    if text:
        return text
    if source in KIND_LABELS:
        return KIND_LABELS[source]
    return SOURCE_LABELS.get(channel_of(source), "")


def from_automation(kind: Any) -> str:
    return _AUTOMATION_SOURCES.get(str(kind or "").strip().lower(), "")


def for_frame(
    *,
    frame_source: Any = "",
    automation_kind: Any = "",
    surface: str | None = None,
    whatsapp: bool = False,
    public: bool = False,
) -> str:
    """The source of a chat frame's turn: an automated turn's kind first (a
    scheduled job delivering to WhatsApp is the job), then what the frame
    says of itself (the device bridge, the app), then its surface; a frame
    from WhatsApp without one, a public visitor, else the web chat."""
    if automation_kind:
        found = from_automation(automation_kind)
        if found:
            return found
    found = normalize(frame_source)
    if found:
        return found
    if surface:
        found = _CHANNEL_SOURCES.get(str(surface).strip().lower(), "")
        if found:
            return found
    if whatsapp:
        return "whatsapp"
    if public:
        return "public"
    return "web"


def resolve(*, hinted: Any = "", channel: Any = "", origin: Any = "", origin_detail: Any = "") -> str:
    """A turn's source as the agent records it: the caller's hint, else the
    automation kind behind it, its channel, or its origin; "" when nothing
    says (a CLI turn, an internal call)."""
    found = normalize(hinted)
    if found:
        return found
    found = from_automation(origin_detail)
    if found:
        return found
    found = _CHANNEL_SOURCES.get(str(channel or "").strip().lower(), "")
    if found:
        return found
    return _ORIGIN_SOURCES.get(str(origin or "").strip().lower(), "")


def settings_key(source: str) -> str:
    """The row of the agent's settings a person changes for *source*: the
    source itself when the settings list it, else its channel when they list
    that, else the source; "web" for the web chat (the chat box's picker)
    and "default" when nothing says where the turn came from."""
    found = normalize(source)
    if not found:
        return "default"
    channel = channel_of(found)
    if channel == "web":
        return "web"
    listed = {key for _title, keys in SETTINGS_GROUPS for key in keys}
    if found in listed:
        return found
    return channel if channel in listed else found


def built_in_effort(source: Any) -> str | None:
    """The level turns from *source* run at when no setting covers them, or None (the model's own)."""
    return BUILT_IN_EFFORT.get(normalize(source))


def built_in_thinking(source: Any, effort: Any) -> int | None:
    """The ceiling on one call's thinking for a turn from *source* running at *effort*, or None (the level's
    own). Only at the source's built-in level: a higher level someone set says they want the thinking."""
    key = normalize(source)
    return BUILT_IN_THINKING.get(key) if effort and effort == BUILT_IN_EFFORT.get(key) else None


def settings_catalog() -> list[dict[str, Any]]:
    """The sources the agent settings offer, grouped, with their names."""
    return [
        {"title": title, "sources": [
            {"key": key, "label": label_for(key), **({"built_in": BUILT_IN_EFFORT[key]} if key in BUILT_IN_EFFORT else {})}
            for key in keys]}
        for title, keys in SETTINGS_GROUPS
    ]
