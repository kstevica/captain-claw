"""An agent raises its own step limit when the work needs it.

A turn's step ceiling is set when it starts (drive.py: Ambitious is 6x the
planned 40 steps = 240). A long job — judging thousands of rows a hundred at a
time — needs more than that, and the turn ended at the ceiling with the work
half done, unattended runs included. Now:

1. Past 70% of the ceiling the agent sees a live note: the steps it has used
   and how to ask for more.
2. It asks with ``drive_level`` ``more_steps``: how many, and what is left.
3. The deck grants them while the turn is making progress, up to the most a
   turn may take (``drive.max_turn_steps``, default 1,000) — never at Relaxed
   (the user asked for quick), in a locked run (a harness fixed the budget) or
   on a turn that isn't the owner's (the owner pays).
4. The chat shows the raise with the agent's reason.

The stuck detector still ends a turn that stops making progress, raised or not.
The tool loop publishes the turn's state on the agent (``_turn_steps``) and
applies a grant (``_turn_steps_grant``) at the top of its next step.
"""

from __future__ import annotations

from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

NOTE_AT = 0.70            # the live note shows from 70% of the ceiling
DEFAULT_MAX = 1000
_REASON_MAX = 200
_NOT_OWNER_CHANNELS = frozenset({"public", "member", "link"})


def max_turn_steps() -> int:
    """The most steps a turn may grow to (``drive.max_turn_steps``); 0 = off."""
    try:
        from captain_claw.config import get_config

        value = int(getattr(get_config().drive, "max_turn_steps", DEFAULT_MAX))
    except Exception:  # noqa: BLE001 — a setting must never break a turn
        value = DEFAULT_MAX
    return max(0, value)


def state_of(agent: Any) -> dict[str, Any] | None:
    """The running turn's step state, or None outside a tool loop."""
    state = getattr(agent, "_turn_steps", None)
    if not isinstance(state, dict):
        return None
    try:
        int(state.get("used", 0))
        int(state.get("hard", 0))
    except (TypeError, ValueError):
        return None
    return state


def ceiling(state: dict[str, Any]) -> int:
    """How far this turn's limit may grow: the setting, never below where it is."""
    return max(int(state.get("hard", 0) or 0), max_turn_steps())


def blocked(agent: Any) -> str:
    """Why this agent's turn may not take more steps ("" when it may)."""
    from captain_claw import drive, turn_source

    if drive.locked():
        return ("Drive is locked for this run (set from outside, e.g. by a benchmark harness): "
                "the step limit stays as it is.")
    src = getattr(agent, "_turn_source", None)
    here = str(src[0] or "") if isinstance(src, tuple) and src else ""
    try:
        from captain_claw.speaker import is_speaker_agent

        speaker = is_speaker_agent(agent)
    except Exception:  # noqa: BLE001
        speaker = False
    if speaker or turn_source.channel_of(here) in _NOT_OWNER_CHANNELS:
        return "Only your owner's turns can take more steps."
    if drive.current_name(agent) == "relaxed":
        return ("Drive is Relaxed: the user asked for quick. Finish with what you have and say "
                "what more would take; they can pick a higher Drive.")
    return ""


def note(agent: Any) -> str:
    """The live note once a turn has used 70% of its steps and could take more."""
    state = state_of(agent)
    if state is None:
        return ""
    used, hard = int(state.get("used", 0)), int(state.get("hard", 0))
    if hard <= 0 or used < NOTE_AT * hard:
        return ""
    far = ceiling(state)
    if far <= hard or blocked(agent):
        return ""
    return (f"[Step budget] This turn has used {used} of its {hard} steps ({hard - used} left). "
            "If the work left needs more, ask now: drive_level action=more_steps "
            "steps=<how many more> left=\"<what is still to do, with numbers>\" "
            f"(a turn may take up to {far}). Otherwise carry on. Either way, keep saving "
            "results as you go.")


def ask(agent: Any, steps: Any, left: Any) -> tuple[bool, str]:
    """The agent asks for *steps* more because of *left*: (granted, answer)."""
    state = state_of(agent)
    if state is None:
        return False, "No step loop is running in this turn, so there is no step limit to raise."
    why = blocked(agent)
    if why:
        return False, why
    reason = " ".join(str(left or "").split())[:_REASON_MAX]
    if len(reason) < 8:
        return False, ("Say what is left (left: what is still to do, with numbers): the user "
                       "sees it with the raise.")
    try:
        wanted = int(steps)
    except (TypeError, ValueError):
        return False, "steps: how many more steps, as a whole number."
    if wanted < 1:
        return False, "steps: how many more steps, at least 1."
    used, hard = int(state.get("used", 0)), int(state.get("hard", 0))
    far = ceiling(state)
    if hard >= far:
        return False, (f"This turn already has the most steps a turn may take ({hard}). Save what "
                       "you have and say what's left: the next message carries on from there.")
    if not state.get("progress"):
        return False, ("Not raised: your last few steps made no progress. Get unstuck first (or "
                       "finish and say what's blocking), then ask again.")
    new = min(far, hard + wanted)
    state["hard"] = new
    previous = getattr(agent, "_turn_steps_grant", None)
    agent._turn_steps_grant = max(new, previous if isinstance(previous, int) else 0)
    log.info("Step limit raised", previous=hard, new=new, used=used, asked=wanted, reason=reason)
    say = getattr(agent, "_emit_jev_narration", None)
    if callable(say):
        say(f"Step limit for this turn raised {hard} → {new}: {reason}", source="steps")
    capped = " That is the most a turn may take." if new < hard + wanted else ""
    return True, (f"Raised: this turn may now take {new} steps ({new - used} left; it had {hard})."
                  f"{capped} The user sees the raise with your reason. Keep saving results as "
                  "you go.")


def status_line(agent: Any) -> str:
    """One line for ``drive_level get``: where the running turn stands."""
    state = state_of(agent)
    if state is None:
        return ""
    used, hard = int(state.get("used", 0)), int(state.get("hard", 0))
    line = f"This turn: {used} of {hard} steps used."
    why = blocked(agent)
    far = ceiling(state)
    if why:
        return f"{line} {why}"
    if far > hard:
        return f"{line} If the work needs more, ask with more_steps (a turn may take up to {far})."
    return f"{line} That is the most a turn may take."
