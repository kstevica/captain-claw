"""A suggested next step is sent as the person's own message when they pick
it, so it is written in their words: never "Help the user…" or "…in the
assistant's app"."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from captain_claw import next_steps
from captain_claw.next_steps import in_persons_words

REPLY = ("Here is a first outline of your plan.\n\n"
         "Next, I can:\n- sketch three five-year scenarios\n- draft the visit notes template\n"
         "- map the app world you described\n")


@pytest.mark.parametrize("text, want", [
    ("Help the user sketch three five-year scenarios", "Help me sketch three five-year scenarios"),
    ("The user's notes, turned into a checklist", "My notes, turned into a checklist"),
    ("Map the places in the assistant's app world", "Map the places in your app world"),
    ("Write a short summary for the user", "Write a short summary for me"),
    ("Draft the visit notes template for my club", "Draft the visit notes template for my club"),
])
def test_common_third_person_shapes_are_rewritten(text, want):
    assert in_persons_words(text, "Fallback") == want


def test_what_cannot_be_rewritten_falls_back_to_the_caption():
    assert in_persons_words("Draft the template for the club the user names", "Visit notes") \
        == "Visit notes"
    assert in_persons_words("Let the assistant pick a name", "Pick a name") == "Pick a name"
    assert in_persons_words("Have the assistant pick", "Pick a name") == "Pick a name"


def test_an_apps_users_are_left_alone_when_the_reply_is_about_users():
    text = "Add a screen where the user picks a date"
    assert in_persons_words(text, "Date screen", user_is_the_person=False) == text
    # "the assistant" is still the assistant.
    assert in_persons_words("Show the assistant's draft", "x", user_is_the_person=False) \
        == "Show your draft"


def test_the_prompt_asks_for_the_persons_own_words():
    prompt = next_steps._EXTRACTION_USER
    assert "first person" in prompt and 'Never write "the user"' in prompt
    assert "imperative instruction that an AI agent can execute" not in prompt


class _Provider:
    def __init__(self, items):
        self.items = items

    async def complete(self, **kw):
        return SimpleNamespace(content=json.dumps(self.items))


@pytest.mark.asyncio
async def test_extracted_steps_come_back_in_the_persons_words():
    provider = _Provider([
        {"label": "Five-year scenarios", "action": "Help the user sketch three five-year scenarios",
         "description": "Sketches scenarios for the user's next five years"},
        {"label": "Visit notes", "action": "Draft the visit notes template for the club the user names",
         "description": "A template"},
    ])
    steps = await next_steps.extract_next_steps(provider, REPLY)
    assert [s.action for s in steps] == ["Help me sketch three five-year scenarios", "Visit notes"]
    assert steps[0].description == "Sketches scenarios for my next five years"


@pytest.mark.asyncio
async def test_a_reply_about_an_apps_users_keeps_them():
    reply = REPLY + "\nUsers sign in first, then the user picks a date.\n"
    provider = _Provider([{"label": "Date screen", "action": "Build the screen where the user picks a date",
                           "description": ""}])
    steps = await next_steps.extract_next_steps(provider, reply)
    assert steps[0].action == "Build the screen where the user picks a date"
