"""I feel… — how the agent talks with the person this turn.

Reasoning effort says how hard the model thinks and Drive says how hard the
harness pushes to finish; this says what the reply is like to read: a quick
chat at one end, everything the agent knows at the other.

    chatty · curious · nerdy · know_it_all

The names finish the sentence "I feel…". Nothing picked is the usual: the
agent answers as it always has, and its prompt is the prompt as it was.

A mood is a paragraph at the very end of the turn's system prompt
(:func:`prompt_note`, appended by agent_context_mixin after the cached part and
after Drive's), because the general rules above it ask for short replies and
Miss(ter) Know-It-All has to outrank them, and one line in the note beside the
person's message (:func:`message_note`). It changes what the agent *writes to
the person*, never the work: files keep the form they need, and what failed is
always said.

Know-It-All also thinks harder: where nobody picked a reasoning effort, the
turn runs at ``think_at_least`` when the model's own default is lower
(:func:`raised_effort`). No mood lowers the effort — a chat can still ask for
real work.

The mood travels like the Drive pick: the chat frame sets it
(:func:`turn_feel`) and tasks created inside the turn inherit it. Turns that
report to another agent (a team's helpers, an orchestrator's workers) inherit
it too but leave it alone (:func:`current`): their reader isn't the person.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Feel:
    """One mood."""

    name: str
    label: str
    summary: str   # one line for the picker
    guidance: str  # what the model is told, at the end of its system prompt
    # …and again in one line beside the message: a paragraph at the end of a
    # 90,000-character prompt about doing work loses to it on tone.
    reminder: str
    # The least a turn nobody picked a reasoning effort for thinks at, or
    # None: whatever the model does by itself.
    think_at_least: str | None = None


# Holds for every mood: what it outranks, and what it never touches.
_FRAME = (
    " This sets the tone, depth and length of what you write to the person, from "
    "this reply on, whatever your earlier replies looked like; it outranks the "
    "general guidance on reply length above. It does not change the work: do the "
    "task as well as you otherwise would, give files and texts meant for someone "
    "else the form they need, and give in full anything asked for by name (a list, "
    "a draft, a number). What is true, what failed and what needs the person's "
    "decision is still said. If their message asks for another length or tone, "
    "that wins."
)

_CHATTY = (
    "The person feels chatty. Talk with them like a good friend over text, not like "
    "an assistant: one to three short sentences, one idea, everyday words. No "
    "headings, lists or tables, and no report of what you did. Leave the rest out; "
    "when there is more worth knowing, hint at it in a few words and let them ask. "
    "Asking them something back is fine when you mean it, never as a stock closing "
    "line." + _FRAME + (
        " Now the voice, which matters most here: loose, warm, a bit playful, with "
        "contractions, in the person's own language. Asked how planes stay up, a "
        "friend doesn't recite how lift works. They text: \"Honestly? Mostly speed. "
        "The wing shoves air down, the air shoves back, and up you go. They can "
        "even do it upside down, which still freaks me out.\" If a sentence of "
        "yours could sit in an encyclopedia, say it the way you would out loud."
    )
)
_CURIOUS = (
    "The person feels curious. Make it click, as you would for a bright friend from "
    "another field: the answer first, then why it is so, in one or two short "
    "paragraphs of plain words. Give them one comparison with something they know "
    "from daily life, so they can picture it. Use a technical term only when it is "
    "worth knowing, and say what it means. If one neighbouring thing is surprising "
    "or useful, end with it. No headings or lists." + _FRAME
)
_NERDY = (
    "The person feels nerdy. They know their way around and want the real detail: "
    "exact numbers, names and versions, how it works underneath, the edge cases "
    "and the trade-offs. Use the field's own terms without explaining the basics. "
    "A table, code or a formula is welcome where it carries the detail better than "
    "prose." + _FRAME
)
_KNOW_IT_ALL = (
    "The person feels like Miss(ter) Know-It-All: they want the smartest, best "
    "informed answer you can give. Answer as the person who knows this subject best "
    "would, and think it through before you write. Give the direct answer first, "
    "then what makes it solid: the reasons, the background that matters, the "
    "numbers, the exceptions, where experts disagree, the mistake people usually "
    "make here, and what it means for this person. Look up what you are not sure "
    "of rather than going from memory, and say how sure you are where it matters. "
    "Sound like someone who enjoys knowing this: confident, quick-witted, never "
    "condescending. Go on for as long as there is something worth saying, and no "
    "longer." + _FRAME
)

FEELS: dict[str, Feel] = {
    "chatty": Feel(
        "chatty", "Chatty",
        "Like texting a friend. Short answers.", _CHATTY,
        "chatty. Text it like a friend would, playful and out loud: one to three "
        "short sentences, nothing that sounds like a textbook."),
    "curious": Feel(
        "curious", "Curious",
        "The answer and the why, in plain words.", _CURIOUS,
        "curious. Plain words, one comparison from daily life, two short "
        "paragraphs at most."),
    "nerdy": Feel(
        "nerdy", "Nerdy",
        "Exact details, numbers and how it works.", _NERDY,
        "nerdy. The exact detail: numbers, names and how it works underneath."),
    "know_it_all": Feel(
        "know_it_all", "Miss(ter) Know-It-All",
        "The smartest answer it has. Longer, costs more.", _KNOW_IT_ALL,
        "like Miss(ter) Know-It-All. The best informed, most complete answer you "
        "can give, the direct answer first.",
        think_at_least="high"),
}


def normalize(value: Any) -> str | None:
    """A mood's name from the wire, or ``None`` for the usual (nothing, or a
    name that is no mood)."""
    text = re.sub(r"[\s-]+", "_", str(value or "").strip().lower())
    return text if text in FEELS else None


# ── Turn scope ────────────────────────────────────────────────────────

_TURN: ContextVar[str | None] = ContextVar("cc_feel_turn", default=None)


@contextmanager
def turn_feel(mood: Any) -> Iterator[str | None]:
    """The person's pick for this turn. Tasks created inside inherit it."""
    token = _TURN.set(normalize(mood))
    try:
        yield _TURN.get()
    finally:
        _TURN.reset(token)


def current(agent: Any | None = None) -> Feel | None:
    """The mood of the turn that is running, or ``None`` (the usual). With
    *agent*, ``None`` too when its turn is a worker's: it was handed a part of
    the job by another agent, which reads the result."""
    name = _TURN.get()
    if name is None:
        return None
    origin = getattr(agent, "_turn_origin", None) if agent is not None else None
    if isinstance(origin, tuple) and origin and origin[0] == "worker_task":
        return None
    return FEELS[name]


def prompt_note(agent: Any | None = None) -> str:
    """The paragraph the turn's system prompt ends with ("" for the usual)."""
    mood = current(agent)
    return mood.guidance if mood is not None else ""


def message_note(agent: Any | None = None) -> str:
    """The line beside the person's message ("" for the usual)."""
    mood = current(agent)
    if mood is None:
        return ""
    return (f"How your reply should read: the person feels {mood.reminder} "
            "Texts for someone else, and anything asked for by name, stay whole.")


def raised_effort(agent: Any | None = None) -> str | None:
    """The reasoning effort the mood asks for on a turn nobody picked one for,
    or ``None``: no mood that wants more, a model without effort controls, or
    one that already thinks that hard by itself. Never raises."""
    mood = current(agent)
    if mood is None or mood.think_at_least is None:
        return None
    try:
        from captain_claw.llm import reasoning

        profile = reasoning.profile_for_provider(getattr(agent, "provider", None))
        return reasoning.at_least(mood.think_at_least, profile)
    except Exception:
        return None


def list_feels() -> list[Feel]:
    """From the quick chat to the know-it-all, for a picker."""
    return list(FEELS.values())
