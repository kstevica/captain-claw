"""Logging configuration for Captain Claw."""

import logging
import sys
from typing import Callable
from typing import Any

import structlog

from captain_claw.config import get_config

_system_log_sink: Callable[[str], None] | None = None


class _SinkWriter:
    """File-like sink for structlog that forwards lines to a callback."""

    def __init__(self, sink: Callable[[str], None]):
        self._sink = sink
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line:
                self._sink(line)
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._sink(self._buffer)
            self._buffer = ""


class _DynamicLogFile:
    """File-like object that routes to the TUI system panel when available.

    The ``_system_log_sink`` global can be set *after* structlog has been
    configured.  This wrapper checks the current value on every write so
    that log output is routed correctly even with
    ``cache_logger_on_first_use=True``.
    """

    def __init__(self) -> None:
        self._sink_writer: _SinkWriter | None = None
        self._active_sink: Callable[[str], None] | None = None

    def write(self, text: str) -> int:
        sink = _system_log_sink
        if sink is not None:
            # Re-create _SinkWriter only when the sink function changes.
            if self._active_sink is not sink:
                self._active_sink = sink
                self._sink_writer = _SinkWriter(sink)
            return self._sink_writer.write(text)  # type: ignore[union-attr]
        # No TUI sink — fall back to stderr.
        return sys.stderr.write(text)

    def flush(self) -> None:
        sink = _system_log_sink
        if sink is not None and self._sink_writer is not None:
            self._sink_writer.flush()
        else:
            sys.stderr.flush()


def set_system_log_sink(sink: Callable[[str], None] | None) -> None:
    """Set optional sink for system logs (used by fixed UI system panel)."""
    global _system_log_sink
    _system_log_sink = sink


def configure_logging() -> None:
    """Configure structured logging for Captain Claw."""
    config = get_config()
    
    # Get log level from config
    log_level = getattr(logging, config.logging.level.upper(), logging.INFO)
    
    # Configure structlog
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    # Serving a closed agent: what a user wrote or read never reaches the
    # shared logs (serving.redact_event). A no-op otherwise.
    from captain_claw import serving

    processors.append(serving.redact_event)

    # Add renderer based on config
    if config.logging.format == "console":
        processors.append(structlog.dev.ConsoleRenderer())
    else:
        processors.append(structlog.processors.JSONRenderer())
    
    wrapper = structlog.make_filtering_bound_logger(log_level)
    if serving.active():
        # And no call's positional arguments in a line ("read %s", name), and
        # the stdlib's and LiteLLM's lines through the same redaction.
        from captain_claw import log_redact

        wrapper = log_redact.without_positional(
            structlog.make_filtering_bound_logger(max(log_level, logging.INFO)))
        serving.quiet_logs()

    structlog.configure(
        processors=processors,
        wrapper_class=wrapper,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(
            file=_DynamicLogFile()
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a logger instance.
    
    Args:
        name: Optional logger name (usually __name__)
    
    Returns:
        Configured structlog logger
    """
    if name:
        return structlog.get_logger(name)
    return structlog.get_logger()


# Create module-level logger
log = get_logger(__name__)
