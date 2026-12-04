"""Log lines that say what happened, never what was said.

Serving (a served user's agent, :mod:`captain_claw.serving`, and a serving
deck, ``flight_deck/serving_deck.py``) many strangers share one set of logs
that the deck's admins read. There a line keeps its event, level and time,
ids, the names of things (tool, action, model …) and numbers. An error keeps
a short sentence with emails, long numbers and web addresses masked. Any
other text becomes its length. A field nobody listed is redacted, so a new
log call can't leak by default.
"""

from __future__ import annotations

import logging
from typing import Any

# Kept as they are (capped): what happened and to which thing, never content.
KEEP = frozenset({
    "level", "timestamp", "logger", "logger_name",
    "tool", "tool_name", "action", "model", "provider", "engine", "platform",
    "kind", "status", "status_code", "mode", "state", "phase", "stage", "step",
    "attempt", "job", "source", "outcome", "category", "scope", "method",
    "error_type", "exc_type", "slug", "agent", "role", "port", "positional_args",
})
# A short sentence, masked: why something failed.
MASKED = frozenset({"event", "error", "reason", "detail", "warning", "exception"})

TEXT_MAX = 200
ID_MAX = 128
TRACE_MAX = 4000


def masked(text: Any, most: int = TEXT_MAX) -> str:
    """*text* with emails, long numbers and web addresses masked, cut to *most*."""
    from captain_claw.serving import mask_personal

    out = mask_personal(str(text))
    return out if len(out) <= most else out[: most - 1] + "…"


def _short(text: str) -> str:
    """A kept name or id: emails masked, cut to :data:`ID_MAX`."""
    from captain_claw.serving import _EMAIL

    out = _EMAIL.sub("…", text)
    return out if len(out) <= ID_MAX else out[: ID_MAX - 1] + "…"


def traceback_text(text: str) -> str:
    """A traceback with its frames (where the code was) kept and every other
    line — the exception's messages — masked and cut."""
    lines = []
    for line in str(text).splitlines():
        stripped = line.lstrip()
        if stripped.startswith('File "') or line.startswith("    ") or not stripped:
            lines.append(line[:TEXT_MAX])
        else:
            lines.append(masked(line))
    out = "\n".join(lines)
    return out if len(out) <= TRACE_MAX else "…\n" + out[-TRACE_MAX:]


def redact(event: dict[str, Any]) -> dict[str, Any]:
    """*event* (a structlog event dict) as a shared log may keep it."""
    for key in list(event):
        value = event[key]
        if value is None or isinstance(value, (bool, int, float)):
            continue   # counts, sizes, durations, flags
        if key == "exception":
            event[key] = traceback_text(value)
        elif key in MASKED:
            event[key] = masked(value)
        elif key in KEEP or key.endswith("_id"):
            event[key] = _short(value) if isinstance(value, str) else "<redacted>"
        elif isinstance(value, str):
            event[key] = f"<{len(value)} chars>"
        elif isinstance(value, (bytes, bytearray)):
            event[key] = f"<{len(value)} bytes>"
        elif isinstance(value, (list, tuple, set, frozenset, dict)):
            event[key] = f"<{len(value)} items>"
        else:
            event[key] = "<redacted>"
    return event


def without_positional(cls: type) -> type:
    """A structlog bound-logger class whose calls never put their positional
    arguments into the line: ``log.info("read %s", name)`` logs the format
    string and how many arguments it had."""

    def wrap(base):
        def meth(self, event, *args, **kw):
            if args:
                kw.setdefault("positional_args", len(args))
            return base(self, event, **kw)

        meth.__name__ = base.__name__
        return meth

    def wrap_log(base):
        def log(self, level, event, *args, **kw):
            if args:
                kw.setdefault("positional_args", len(args))
            return base(self, level, event, **kw)

        log.__name__ = base.__name__
        return log

    names = ("debug", "info", "warning", "warn", "error", "err", "critical", "fatal",
             "exception", "msg")
    attrs: dict[str, Any] = {}
    for name in names:
        for full in (name, "a" + name):
            base = getattr(cls, full, None)
            if callable(base):
                attrs[full] = wrap(base)
    for full in ("log", "alog"):
        base = getattr(cls, full, None)
        if callable(base):
            attrs[full] = wrap_log(base)
    return type(f"Redacted{cls.__name__}", (cls,), attrs)


class StdlibToStructlog(logging.Handler):
    """Sends stdlib records through structlog (and so its redaction) as the
    format string alone: a record's arguments never reach the line."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            import structlog

            kw: dict[str, Any] = {"logger": record.name}
            if record.args:
                kw["positional_args"] = len(record.args) if isinstance(record.args, (tuple, dict)) else 1
            exc = record.exc_info
            if exc and exc[1] is not None:
                import traceback

                kw["exception"] = "".join(traceback.format_exception(*exc))
            structlog.get_logger().log(record.levelno, str(record.msg), **kw)
        except Exception:  # noqa: BLE001 — never logging.handleError: it prints the arguments
            pass


class MaskFilter(logging.Filter):
    """For a handler that formats stdlib records itself: the finished line,
    masked and cut, with no arguments left to format."""

    most = 300

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001
            text = str(record.msg)
        record.msg = masked(text, self.most)
        record.args = ()
        if record.exc_info and record.exc_info[1] is not None:
            import traceback

            record.exc_text = traceback_text("".join(traceback.format_exception(*record.exc_info)))
            record.exc_info = None
        return True
