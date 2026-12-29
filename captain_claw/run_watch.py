"""A long step on the machine can be followed, and asked about, while it runs.

An agent tested a program by running it: five minutes on four full cores, no
output. The chat said "running a quick task… no output yet", and a question
("what's happening?") waited for the command to end, because a message in the
middle of a turn is read at the agent's next step — and there is no next step
until the command is done. Yet the model sits idle all that time.

So while a tool call runs long:

- it **reports by itself** after 2, 5, 10 … minutes: what runs, whether it is
  working or waiting (its processes' processor use, ``proc_stats``), what it
  last printed, when it will be stopped. Written by code from what is measured,
  so it costs no model call and cannot claim progress nobody saw. It goes out
  as a narration line: the web chat, WhatsApp and Telegram all show those.
- the person can **ask** (:func:`ask`). The run's own model answers on the
  side: its last request, the measured facts and the question. The run is not
  touched. The request opens with the very messages the run sent last, so a
  server that caches prompts reads only the end, and the run's next call finds
  its cache as it left it (see ``side_calls``). A message that asks for work,
  not about the work, is left for the turn as before.

Only a turn a person is waiting on is watched (``agent._watch_turn``, set by
the chat and Telegram): a scheduled job, another agent's request, a visitor or
a member of a shared agent gets neither.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from captain_claw import proc_stats
from captain_claw.logging import get_logger

log = get_logger(__name__)

# The chat tells a heartbeat from a line of output by this opening.
HEARTBEAT_MARK = "[still running"

# A call running this long is announced to the chat, which then offers to ask
# about it; said again at this interval, for a page opened meanwhile.
ANNOUNCE_AFTER_S = 15.0
ANNOUNCE_EVERY_S = 30.0
# When a running call reports by itself, in seconds; after the last one, at
# that distance again and again.
REPORT_AT_S: tuple[float, ...] = (120, 300, 600, 900, 1200, 1800, 2700, 3600)
REPORT_THEN_EVERY_S = 1800.0
# A typed message is only taken for a question about the running call once the
# call has run this long: a shorter one is over before the answer would come.
ASK_AFTER_S = 10.0
ASK_TIMEOUT_S = 60.0
ASK_MAX_TOKENS = 1200

_KEPT_LINES = 30
_LINE_CHARS = 300
_MODEL_CALL_CHARS = 1500
_GIST_CHARS = 90
# Below this many cores a command is not computing: it waits for something.
_IDLE_CORES = 0.05
# A limit this long past did not stop the command.
_OVERDUE_S = 10.0

# These wait for the person, who knows what they are waiting for.
_WAITS_FOR_PERSON = frozenset({"ask_user", "request_secret"})

WHATS_HAPPENING = "What is happening right now? How far is it, and does anything look wrong?"

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def spoken_seconds(seconds: float) -> str:
    """A duration as a person says it: "45 s", "6 min", "1 h 5 min"."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total} s"
    minutes = total // 60
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"


# ── The running call ─────────────────────────────────────────────────


@dataclass
class Call:
    """One tool call while it runs."""

    name: str
    arguments: dict[str, Any]           # as the model wrote them
    started: float = field(default_factory=time.monotonic)
    # The privacy gate anonymizes this call's result before the model reads
    # it: what it prints meanwhile is not for the model either.
    gated: bool = False
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=_KEPT_LINES))
    printed: int = 0
    last_output: float | None = None
    pid: int | None = None
    silence_limit: float | None = None  # stopped after this long without output
    wall_limit: float | None = None     # stopped after this long whatever it does
    deadline: Any = None                # the registry's own limit (``.at``, loop time)
    announced: bool = False

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def saw(self, chunk: str) -> None:
        """Take in a streamed piece of output (not the shell's heartbeat)."""
        for raw in _ANSI.sub("", str(chunk or "")).split("\n"):
            # Of a line redrawn in place (a progress bar) the last drawing.
            drawn = [p.strip() for p in raw.split("\r") if p.strip()]
            if not drawn or drawn[-1].startswith(HEARTBEAT_MARK):
                continue
            self.lines.append(drawn[-1][:_LINE_CHARS])
            self.printed += 1
            self.last_output = time.monotonic()

    def stops_in(self) -> tuple[float, bool] | None:
        """``(seconds, only if it stays silent)`` until something stops it.
        Below zero: that moment has passed and it runs on all the same."""
        now = time.monotonic()
        limits: list[tuple[float, bool]] = []
        if self.silence_limit:
            limits.append(((self.last_output or self.started) + self.silence_limit - now, True))
        if self.wall_limit:
            limits.append((self.started + self.wall_limit - now, False))
        at = getattr(self.deadline, "at", None)
        if isinstance(at, (int, float)):
            with contextlib.suppress(RuntimeError):
                limits.append((at - asyncio.get_running_loop().time(), False))
        if not limits:
            return None
        # At the same moment the harder limit is the one to name.
        seconds, silent = min(limits, key=lambda x: (round(x[0]), x[1]))
        return seconds, silent


_CURRENT: contextvars.ContextVar[Call | None] = contextvars.ContextVar("run_watch_call", default=None)


def note_process(pid: int, *, silence_limit: float | None = None, wall_limit: float | None = None) -> None:
    """From inside a tool: the process this call waits on, and what stops it."""
    call = _CURRENT.get()
    if call is None:
        return
    from captain_claw.tools.registry import current_deadline

    call.pid, call.silence_limit, call.wall_limit = pid, silence_limit, wall_limit
    call.deadline = current_deadline()


def current(agent: Any) -> Call | None:
    """The call *agent* is in the middle of, in a turn a person waits on."""
    calls = getattr(agent, "_running_calls", None)
    return calls[0] if isinstance(calls, list) and calls else None


@contextlib.asynccontextmanager
async def watching(
    agent: Any, name: str, arguments: dict[str, Any] | None,
    stream: Callable[[str], None] | None, *, gated: bool = False,
) -> AsyncIterator[Callable[[str], None] | None]:
    """Follow one tool call; yields the stream callback to run it with.

    A call made from inside another (a tool running a tool) belongs to the
    outer one: the person sees one step, and that is what is reported."""
    outer = _CURRENT.get()
    if (getattr(agent, "_watch_turn", False) is not True or outer is not None
            or str(name).strip().lower() in _WAITS_FOR_PERSON):
        yield stream
        return
    call = Call(
        name=str(name), gated=gated,
        arguments={k: v for k, v in (arguments or {}).items() if not str(k).startswith("_")},
    )
    calls = getattr(agent, "_running_calls", None)
    if not isinstance(calls, list):
        calls = agent._running_calls = []
    calls.append(call)
    token = _CURRENT.set(call)
    company = asyncio.create_task(_keep_company(agent, call))

    def seen(chunk: str) -> None:
        call.saw(chunk)
        if stream is not None:
            stream(chunk)

    try:
        yield seen if stream is not None else None
    finally:
        _CURRENT.reset(token)
        company.cancel()
        if call in calls:
            calls.remove(call)
        if call.announced:
            _tell_chat(agent, {"type": "tool_running", "tool": "", "seconds": 0})


# ── What is measured ─────────────────────────────────────────────────


@dataclass(frozen=True)
class Facts:
    """A running call at one moment: only what was measured."""

    call: Call
    elapsed: float
    use: proc_stats.TreeUse | None
    quiet: float | None                       # seconds since it last printed; None: never did
    stops: tuple[float, bool] | None

    # For the person ----------------------------------------------------

    def machine(self) -> str:
        """Working or waiting, in a sentence; "" when nobody can say."""
        use = self.use
        if use is None:
            return ""
        if use.cores < _IDLE_CORES:
            return ("It uses almost no processor, so it is waiting for something "
                    "(the network, another program) or stuck.")
        who = f" ({use.busiest})" if use.busiest else ""
        return f"It is working: {_cores(use)}, {_memory(use.memory_mb)} of memory{who}."

    def output(self) -> str:
        if self.quiet is None:
            # Only a command prints; another tool's silence means nothing.
            return "Nothing printed yet." if self.call.pid else ""
        last = _clean(self.call.lines[-1], 120)
        return f"Last line, {spoken_seconds(self.quiet)} ago: `{last}`"

    def stop(self) -> str:
        if self.stops is None:
            return ""
        seconds, silent = self.stops
        if seconds < -_OVERDUE_S:
            return f"Its time limit passed {spoken_seconds(-seconds)} ago, but it has not stopped."
        when = spoken_seconds(seconds)
        return (f"It is stopped if it prints nothing for another {when}." if silent
                else f"It is stopped in {when} if it isn't done by then.")

    def report(self) -> str:
        parts = [f"Still running after {spoken_seconds(self.elapsed)}: {gist(self.call)}.",
                 self.machine(), self.output(), self.stop()]
        return " ".join(p for p in parts if p)

    def short(self) -> str:
        """The figures alone, for under an answer the model wrote."""
        use = self.use
        parts = [f"Running {spoken_seconds(self.elapsed)}"]
        if use is not None:
            parts.append("almost no processor use" if use.cores < _IDLE_CORES else _cores(use))
        if self.quiet is not None:
            parts.append(f"last output {spoken_seconds(self.quiet)} ago")
        elif self.call.pid:
            parts.append("nothing printed yet")
        return " · ".join(parts)

    # For the model -----------------------------------------------------

    def for_model(self) -> str:
        call, use = self.call, self.use
        rows = [f"- running for {int(self.elapsed)} seconds ({spoken_seconds(self.elapsed)}), not finished"]
        if use is not None:
            state = "waiting or stuck, not computing" if use.cores < _IDLE_CORES else "computing"
            rows.append(f"- processor: {use.cores:.2f} of {use.of_cores} cores in use ({state})")
            rows.append(f"- memory: {_memory(use.memory_mb)}; processes: {use.count}"
                        + (f"; busiest: {use.busiest}" if use.busiest else ""))
        if self.quiet is None:
            if call.pid:
                rows.append("- output: nothing printed yet")
        elif call.gated:
            rows.append(f"- output: {call.printed} lines, the last {int(self.quiet)} seconds ago (their text is withheld)")
        else:
            rows.append(f"- output: {call.printed} lines, the last {int(self.quiet)} seconds ago. The latest:")
            rows += [f"    {line}" for line in list(call.lines)[-12:]]
        if self.stops is not None:
            seconds, silent = self.stops
            if seconds < -_OVERDUE_S:
                rows.append(f"- its time limit passed {int(-seconds)} seconds ago, but it has not stopped")
            else:
                rows.append(f"- it will be stopped {'if it prints nothing for' if silent else 'in'} "
                            f"{'another ' if silent else ''}{max(0, int(seconds))} seconds"
                            + ("" if silent else " if it is not done by then"))
        return "\n".join(rows)


def _cores(use: proc_stats.TreeUse) -> str:
    if use.cores < 0.95:
        return f"{max(1, round(use.cores * 100))}% of one processor core"
    n = min(round(use.cores), use.of_cores)
    return f"{n} of {use.of_cores} processor cores"


def _memory(mb: float) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{max(1, round(mb))} MB"


def _clean(text: str, limit: int) -> str:
    """One line, short, no secret, nothing that breaks out of backticks."""
    from captain_claw.safety_guard import mask_secrets

    line = mask_secrets(" ".join(str(text or "").split()))[0].replace("`", "'")
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


def gist(call: Call) -> str:
    """The call as the person would recognise it."""
    command = str(call.arguments.get("command") or "").strip()
    if command and call.name.strip().lower() in ("shell", "termux", "terminal"):
        # The change of folder in front says nothing about the work.
        command = re.sub(r"^(?:cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*(?:&&|;)\s*)+", "", command)
        return f"`{_clean(command, _GIST_CHARS)}`"
    from captain_claw.agent_tool_loop_mixin import AgentToolLoopMixin

    try:
        said = AgentToolLoopMixin._tool_thinking_summary(call.name, call.arguments)
    except Exception:  # noqa: BLE001 — a tool with odd arguments
        said = ""
    return _clean(said or call.name.replace("_", " "), _GIST_CHARS)


async def facts(call: Call) -> Facts:
    use = await proc_stats.measure(call.pid)
    now = time.monotonic()
    return Facts(
        call=call, elapsed=call.elapsed, use=use,
        quiet=None if call.last_output is None else now - call.last_output,
        stops=call.stops_in(),
    )


# ── Reports ──────────────────────────────────────────────────────────


def _tell_chat(agent: Any, frame: dict[str, Any]) -> None:
    send = getattr(agent, "ws_broadcast", None)
    if callable(send):
        with contextlib.suppress(Exception):
            send(frame)


def _say(agent: Any, text: str) -> None:
    """A report on the turn's narration line. Marked ``source="watch"`` where
    the callback takes one: these are not the agent's own words. Telegram's
    has a door of its own (``report``), so a report is not taken for a part of
    the answer."""
    cb = getattr(agent, "narration_callback", None)
    if cb is None:
        return
    with contextlib.suppress(Exception):
        own = getattr(cb, "report", None)
        if callable(own):
            own(text)
        elif "source" in inspect.signature(cb).parameters:
            cb(text, 0, source="watch")
        else:
            cb(text, 0)


def _next_report(done: int) -> float:
    """When report number *done* (from 0) is due, in seconds of running."""
    if done < len(REPORT_AT_S):
        return REPORT_AT_S[done]
    return REPORT_AT_S[-1] + (done - len(REPORT_AT_S) + 1) * REPORT_THEN_EVERY_S


async def _keep_company(agent: Any, call: Call) -> None:
    """Announce the call to the chat and report on it until it ends."""
    done = 0
    await asyncio.sleep(ANNOUNCE_AFTER_S)
    next_announce = 0.0
    while True:
        try:
            if call.elapsed >= next_announce:
                call.announced = True
                next_announce = call.elapsed + ANNOUNCE_EVERY_S
                _tell_chat(agent, {"type": "tool_running", "tool": call.name, "seconds": int(call.elapsed)})
            if call.elapsed >= _next_report(done):
                text = (await facts(call)).report()
                done += 1
                _say(agent, text)
        except Exception as exc:  # noqa: BLE001 — following a call never harms it
            log.debug("Run report failed", error=str(exc))
            done += 1
        await asyncio.sleep(max(0.05, min(next_announce, _next_report(done)) - call.elapsed))


# ── Questions ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Answer:
    text: str
    measured: str = ""   # the figures it rests on, from code


_ASK_HEAD = """\
[A message from the person, on the side, while your last call is still running. \
Answer in words, right now. This does not change your task, and no tool can be called from here.]

The call that is running:
- tool: {tool}
- call: {call}

Measured just now, by code:
{facts}
"""

_ASK_RULES = """\
Say what is going on in 1 to 4 short sentences, in the language the person writes in. Say what the \
running step is for, whether it is working or waiting, and how far it is if anything above shows it. \
Rest on what was measured and on this conversation only. The call has not finished: it has no result \
yet, so don't tell of one. If nothing shows how far it is or how long it will take, say so plainly \
instead of guessing a time. If it looks stuck, or is likely to be stopped before it is done, say that."""

_ASK_SORT = """\
The person's message:
\"\"\"
{question}
\"\"\"

First decide what the message is, and write that one word alone on the first line:
ANSWER — it only asks about the work under way: what is happening, how far it is, how long, whether it \
is stuck, why it does something.
LATER — anything else: it asks for work, changes or adds to the task, gives information, answers \
something, tells you to stop, or asks about another subject. Also when it does both, or you are not sure. \
You will read it at your next step; write nothing more.

After ANSWER, on the next line: {rules}"""

_ASK_PLAIN = """\
The person asks: {question}

{rules}"""


def _parse(text: str) -> str | None:
    """The answer after an ANSWER line; None for LATER or anything unclear."""
    head, _, rest = str(text or "").strip().partition("\n")
    m = re.match(r"^\W*ANSWER\b[\W_]*(.*)$", head.strip(), re.I)
    if not m:
        return None
    return f"{m.group(1).strip()}\n{rest.strip()}".strip() or None


async def _model_says(agent: Any, prompt: str) -> str:
    """The run's own model on the run's last request plus *prompt*. Raises
    when there is nothing to build on or the call fails."""
    from captain_claw import anonymize_gate_client as gate_out
    from captain_claw.llm import Message, reasoning

    label = "side_ask"
    before = list(getattr(agent, "_turn_request_messages", None) or [])
    if not before:
        raise LookupError("the run has not asked its model yet")
    messages = await agent._gate_outgoing([*before, Message(role="user", content=prompt)], label)
    allowed, why = await agent._enforce_guard(
        guard_type="input", interaction_label=label, content=prompt, turn_usage=None)
    if not allowed:
        raise PermissionError(why)
    provider = agent.provider
    # The same tools as the run: they open the prompt, and without them the
    # server would read all of it again. A call the model makes is not run.
    tools = getattr(agent, "_turn_request_tools", None) if getattr(provider, "supports_tools", True) else None
    started = time.monotonic()
    with reasoning.quiet_call():
        response = await asyncio.wait_for(
            provider.complete(messages=messages, tools=tools, max_tokens=ASK_MAX_TOKENS), ASK_TIMEOUT_S)
    gate_out.bracket_response(response, gate_out.tokens_in(messages))
    agent._record_usage_to_db(
        interaction_label=label, messages=messages, response=response, tools_enabled=bool(tools),
        max_tokens=ASK_MAX_TOKENS, latency_ms=int((time.monotonic() - started) * 1000), error=False)
    text = str(response.content or "").strip()
    allowed, why = await agent._enforce_guard(
        guard_type="output", interaction_label=label, content=text, turn_usage=None)
    if not allowed:
        raise PermissionError(why)
    return text


async def ask(agent: Any, question: str = "") -> Answer | None:
    """Answer *question* about the call that is running, on the side.

    None: it is not one to answer here — nothing has been running long enough,
    or the message is not about the work under way — and it waits for the turn
    as any message does. With no question (the chat's "What's happening?"),
    there is always an answer: the measured facts when the model has none."""
    question = str(question or "").strip()
    call = current(agent)
    if call is None:
        return None if question else Answer("That step has just finished. The agent is on its next one.")
    if question and call.elapsed < ASK_AFTER_S:
        return None
    lock = getattr(agent, "_ask_lock", None)
    if lock is None:
        lock = agent._ask_lock = asyncio.Lock()
    async with lock:
        now = await facts(call)
        written = str(call.arguments.get("command") or "") or ", ".join(
            f"{k}={v!r}"[:300] for k, v in call.arguments.items())
        head = _ASK_HEAD.format(tool=call.name, call=written[:_MODEL_CALL_CHARS] or "(no arguments)",
                                facts=now.for_model())
        tail = (_ASK_SORT.format(question=question[:4000], rules=_ASK_RULES) if question
                else _ASK_PLAIN.format(question=WHATS_HAPPENING, rules=_ASK_RULES))
        try:
            said = await _model_says(agent, f"{head}\n{tail}")
        except Exception as exc:  # noqa: BLE001 — the message waits, or the facts answer
            log.info("Side question not answered by the model", error=str(exc) or type(exc).__name__)
            said = ""
        text = _parse(said) if question else said
        if not text:
            return None if question else Answer(now.report())
    asked = getattr(agent, "_asked_aside", None)
    if not isinstance(asked, list):
        asked = agent._asked_aside = []
    asked.append((question or WHATS_HAPPENING, text))
    return Answer(text, now.short())


def asked_note(agent: Any) -> str:
    """What was asked and answered on the side since the last step, for that
    step's result — so the agent knows what the person was told. Said once."""
    asked = getattr(agent, "_asked_aside", None)
    if not asked:
        return ""
    agent._asked_aside = []
    rows = "\n".join(f'- They asked: "{q[:500]}" You answered: "{a[:1500]}"' for q, a in asked)
    return f"\n\n[While this ran, the person asked about it and was answered on the side:\n{rows}]"


def begin_turn(agent: Any, *, watched: bool) -> None:
    agent._watch_turn = watched
    agent._asked_aside = []


def end_turn(agent: Any) -> None:
    agent._watch_turn = False
    agent._asked_aside = []
