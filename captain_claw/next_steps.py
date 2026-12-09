"""Extract suggested next steps from LLM responses for interactive selection.

When the agent's final response suggests next steps, this module runs a
quick follow-up LLM call to extract structured options that can be
presented as interactive buttons (Web UI, Telegram) or numbered choices (TUI).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from captain_claw.llm import LLMProvider, LLMResponse, Message, reasoning
from captain_claw.logging import get_logger

log = get_logger(__name__)


@dataclass
class NextStep:
    """A single extracted next-step option."""

    label: str        # Short caption (max 30 chars, for Telegram buttons)
    action: str       # Sent as the person's own message when they pick it
    description: str  # One-sentence description (for web/TUI)


# ---------------------------------------------------------------------------
# Heuristic pre-filter
# ---------------------------------------------------------------------------

# Matches bullet points (-, *, •) or numbered items (1., 2)) near end of text.
_BULLET_RE = re.compile(
    r"^[\s]*(?:[-*•]|\d{1,2}[.)]) .+",
    re.MULTILINE,
)


def _looks_like_suggestions(text: str) -> bool:
    """Quick check: does the response likely contain suggested next steps?"""
    if not text or len(text) < 80:
        return False
    # Look for bullet/numbered lists in the last 60% of the text.
    cutoff = max(0, len(text) * 4 // 10)
    tail = text[cutoff:]
    matches = _BULLET_RE.findall(tail)
    return len(matches) >= 2


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

_EXTRACTION_SYSTEM = (
    "You are a JSON extraction assistant. You extract suggested next steps "
    "from an AI assistant's response. Return ONLY a JSON array, no markdown "
    "fences, no explanation."
)

_EXTRACTION_USER = """Extract the suggested next steps/options from the assistant's response below.
Return a JSON array of objects. Each object has:
- "label": short button caption (max 30 characters, suitable for a small mobile button)
- "action": the message the person sends when they pick this option, in their own words: first person, speaking to the assistant ("Draft the visit notes template for my club"), specific, with the context from the response. It appears in the chat as their message.
- "description": one-sentence description of what this option does

Rules:
- Only extract EXPLICIT suggestions/options the assistant offered to the user. Do not invent new ones.
- Never write "the user" or "the assistant" in "action" or "description": the person reads both. Say "I"/"my" for the person and "you"/"your" for the assistant.
- If there are no suggested next steps or options, return an empty array: []
- Maximum 6 options.
- Labels must be concise — they appear as buttons on a small screen.

Assistant's response:
{response_text}"""


async def extract_next_steps(
    provider: LLMProvider,
    response_text: str,
    *,
    max_tokens: int = 600,
) -> list[NextStep]:
    """Extract suggested next steps from an LLM response.

    Returns a list of NextStep objects, or empty list if none found.
    """
    if not response_text or not response_text.strip():
        return []

    # Quick heuristic gate — avoid LLM call for responses without lists.
    if not _looks_like_suggestions(response_text):
        return []

    try:
        messages = [
            Message(role="system", content=_EXTRACTION_SYSTEM),
            Message(
                role="user",
                content=_EXTRACTION_USER.format(
                    response_text=response_text[-3000:]  # Trim to last 3K chars
                ),
            ),
        ]

        # Thinking off where the model can: a thinking model spent all 600
        # tokens thinking and never wrote the JSON.
        with reasoning.quiet_call():
            llm_response: LLMResponse = await provider.complete(
                messages=messages,
                tools=None,
                temperature=0,
                max_tokens=max_tokens,
            )

        raw = (llm_response.content or "").strip()
        if not raw:
            return []

        # Strip markdown code fences if present.
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []

        user_is_the_person = not _USERS_TALK_RE.search(response_text[-3000:])
        steps: list[NextStep] = []
        for item in parsed[:6]:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).strip()[:30]
            action = str(item.get("action", "")).strip()
            description = str(item.get("description", "")).strip()
            if not label or not action:
                continue
            steps.append(NextStep(
                label=label,
                action=in_persons_words(action, label, user_is_the_person=user_is_the_person),
                description=in_persons_words(description, "", user_is_the_person=user_is_the_person)))

        return steps

    except Exception as e:
        log.debug("Next steps extraction failed", error=str(e))
        return []


# A pick is sent as the person's own message: an action written about them
# ("Help the user sketch…", "…in the assistant's app") reads as someone else
# talking. The safe rewrites below fix the common shapes; anything still in the
# third person falls back to the button's own caption. "The user" is left alone
# when the reply itself talks about users (an app's users, not the person).
_ASSISTANT_FIXES = (
    (re.compile(r"\bthe assistant's\b", re.I), "your"),
    (re.compile(r"\b(for|to|with|about) the assistant\b", re.I), r"\1 you"),
)
_USER_FIXES = (
    (re.compile(r"\bthe user's\b", re.I), "my"),
    (re.compile(r"\b(help|tell|show|give|ask|send|remind|walk|let|teach|guide|email|message)"
                r" the user\b", re.I), r"\1 me"),
    (re.compile(r"\b(for|to|with|about) the user\b", re.I), r"\1 me"),
)
_ASSISTANT_RE = re.compile(r"\bthe assistant\b", re.I)
_USER_RE = re.compile(r"\bthe user\b", re.I)
_USERS_TALK_RE = re.compile(r"\busers?\b", re.I)


def in_persons_words(text: str, fallback: str, *, user_is_the_person: bool = True) -> str:
    """``text`` as the person would say it: the common third-person shapes
    rewritten, else ``fallback`` when some remain."""
    fixes = _ASSISTANT_FIXES + (_USER_FIXES if user_is_the_person else ())
    out = text
    for pattern, repl in fixes:
        out = pattern.sub(repl, out)
    if out != text and text[:1].isupper():
        out = out[:1].upper() + out[1:]
    if _ASSISTANT_RE.search(out) or (user_is_the_person and _USER_RE.search(out)):
        return fallback
    return out


def next_steps_to_dicts(steps: list[NextStep]) -> list[dict[str, str]]:
    """Convert NextStep list to plain dicts for JSON serialization."""
    return [
        {"label": s.label, "action": s.action, "description": s.description}
        for s in steps
    ]
