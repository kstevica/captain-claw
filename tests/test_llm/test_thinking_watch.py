"""Thinking that goes in circles is stopped while it streams.

A thinking model had decided what to do and then wrote "OK, making the call
now" some five hundred times before the server's own ceiling ended the call:
two minutes and tens of thousands of tokens for one step. The watch reads the
thinking as it arrives, stops such a call, and the provider asks once more
with thinking off.
"""

from __future__ import annotations

import captain_claw.llm as llm_mod
from captain_claw.llm import LiteLLMProvider, Message, ThinkingStopped, reasoning
from captain_claw.llm import thinking_watch as tw
from captain_claw.llm.thinking_watch import LIMIT, LOOP, ThinkingWatch

# A round of the kind the model fell into: the same few sentences, shuffled.
ROUND = (
    "Let me save the document.\n\nOK, making the tool call.\n\n"
    "I'm going to make the tool call now. Let me save the document.\n\n"
    "Actually, let me reconsider — I'll save it. Here's the call.\n\n"
    "OK, executing.\n\nLet me make the call.\n\nI'm making the call now.\n\n"
)


def _moving(chars: int) -> str:
    """Thinking that says something new in every sentence."""
    out, n = [], 0
    while sum(map(len, out)) < chars:
        n += 1
        out.append(
            f"Step {n}: the value in row {n} is {n * 37}, which differs from row {n - 1} "
            f"by {n * 3 + 1}, so check {n} holds and the next one to look at is {n + 1}.\n"
        )
    return "".join(out)[:chars]


def _feed(watch: ThinkingWatch, text: str, piece: int = 24) -> tuple[str | None, int]:
    for i in range(0, len(text), piece):
        why = watch.feed(text[i:i + piece])
        if why:
            return why, watch.chars
    return None, watch.chars


# ── The watch ──────────────────────────────────────────────────────────


def test_the_same_few_sentences_over_and_over_are_a_loop_and_caught_early():
    text = _moving(9_000) + ROUND * 400  # some 100,000 characters of it
    why, at = _feed(ThinkingWatch(), text)
    assert why == LOOP
    # Within a few rounds of where it began, not at the server's ceiling.
    assert at < 9_000 + 2 * tw.TAIL


def test_long_thinking_that_keeps_moving_is_left_alone():
    assert _feed(ThinkingWatch(), _moving(200_000)) == (None, 200_000)


def test_a_draft_written_out_a_few_times_is_not_a_loop():
    draft = (
        "City\tPopulation\tCounty\nAlpha\t1200\tNorth\nBeta\t800\tSouth\n"
        "Gamma\t600\tEast\nDelta\t400\tWest\n"
    )
    text = ""
    for n in range(4):  # the table, set down again after each second thought
        text += _moving(1_800) + f"\nAttempt {n}, the rows once more:\n" + draft
    assert _feed(ThinkingWatch(), text)[0] is None


def test_a_long_round_shows_over_the_longer_stretch():
    # Fifty different sentences, round after round: half fresh in the short
    # stretch, stale over the long one.
    round_ = "".join(f"Then part {n} of the plan needs its own look, as said.\n" for n in range(50))
    why, at = _feed(ThinkingWatch(), _moving(8_000) + round_ * 60)
    assert why == LOOP
    assert at < 8_000 + 2 * tw.LONG_TAIL


def test_one_passage_with_no_sentences_come_back_whole_is_a_loop():
    passage = " ".join(f"tok{n}" for n in range(40)) + " "
    assert _feed(ThinkingWatch(), _moving(7_000) + passage * 200)[0] == LOOP


def test_short_thinking_is_never_read_as_a_loop():
    assert _feed(ThinkingWatch(), ROUND * 10)[0] is None  # under MIN_CHARS


def test_an_effort_level_is_a_ceiling_and_no_level_has_only_the_far_one():
    assert tw.ceiling_for("low") == tw.CEILINGS["low"]
    assert tw.ceiling_for("low") < tw.ceiling_for("medium") < tw.ceiling_for("high")
    for nobody_picked in (None, "quiet", "off", "max", "xhigh"):
        assert tw.ceiling_for(nobody_picked) == tw.FAR_CEILING
    why, at = _feed(ThinkingWatch("low"), _moving(60_000))
    assert why == LIMIT
    assert tw.CEILINGS["low"] < at <= tw.CEILINGS["low"] + 24
    assert _feed(ThinkingWatch("high"), _moving(60_000))[0] is None


def test_the_ceilings_leave_room_above_what_each_level_asks_a_model_for():
    # About 3.5 characters a token: a model that keeps to its budget never
    # meets the ceiling of its level.
    for budgets in (reasoning._CLAUDE_BUDGETS, reasoning._QWEN_BUDGETS, reasoning._GEMINI_BUDGETS):
        for level, tokens in budgets.items():
            if level in tw.CEILINGS and tw.CEILINGS[level]:
                assert tokens * 3.5 < tw.CEILINGS[level], level


def test_once_the_answer_has_begun_the_watch_says_nothing():
    watch = ThinkingWatch()
    watch.disarm()
    assert _feed(watch, ROUND * 400)[0] is None


# ── The streamed call ──────────────────────────────────────────────────


def _thinks(text):
    return {"choices": [{"delta": {"reasoning_content": text}, "finish_reason": None}]}


def _says(text, finish=None):
    return {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}


def _calls(name, arguments):
    return {"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "function": {"name": name, "arguments": arguments}},
    ]}, "finish_reason": "tool_calls"}]}


class _Stream:
    """A model stream that knows how far it was read and whether it was closed."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.read = 0
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closed or self.read >= len(self.chunks):
            raise StopAsyncIteration
        self.read += 1
        return self.chunks[self.read - 1]

    async def aclose(self):
        self.closed = True


def _pieces(text, size=200):
    return [_thinks(text[i:i + size]) for i in range(0, len(text), size)]


def _provider():
    return LiteLLMProvider(provider="openai", model="m", api_key="x")


async def test_a_looping_stream_is_closed_and_the_stop_is_raised():
    stream = _Stream(_pieces(_moving(7_000) + ROUND * 400) + [_calls("save", "{}")])
    try:
        await _provider()._collect_streaming_response(stream, watch=ThinkingWatch())
    except ThinkingStopped as stop:
        assert stop.why == LOOP
        assert stop.chars < 20_000
    else:
        raise AssertionError("the loop ran to its end")
    assert stream.closed  # the server is told to stop writing
    assert stream.read < len(stream.chunks) / 4


async def test_without_a_watch_the_collector_reads_to_the_end():
    stream = _Stream(_pieces(ROUND * 400) + [_calls("save", "{}")])
    collected = await _provider()._collect_streaming_response(stream)
    assert collected["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "save"
    assert stream.read == len(stream.chunks)


async def test_thinking_after_the_answer_began_never_stops_the_call():
    chunks = [_says("Here is ")] + _pieces(ROUND * 400) + [_says("the answer.", finish="stop")]
    stream = _Stream(chunks)
    collected = await _provider()._collect_streaming_response(stream, watch=ThinkingWatch())
    assert collected["choices"][0]["message"]["content"] == "Here is the answer."
    assert not stream.closed


async def test_the_call_is_asked_again_with_thinking_off_and_its_cost_is_counted(monkeypatch):
    usage = {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 12, "total_tokens": 912}}
    loop = _Stream(_pieces(_moving(7_000) + ROUND * 400) + [_calls("save", "{}")])
    answer = _Stream([_calls("save", '{"name": "a"}'), usage])
    streams = [loop, answer]
    efforts: list[str | None] = []

    async def fake_tolerant(kwargs, provider=None):
        efforts.append(reasoning.requested_effort())
        return streams[len(efforts) - 1]

    monkeypatch.setattr(llm_mod, "_acompletion_tolerant", fake_tolerant)
    seen: list[str] = []
    with reasoning.call_effort("medium"):
        response = await _provider().complete_with_callback(
            messages=[Message(role="user", content="save it")], on_chunk=seen.append)

    assert efforts == ["medium", "off"]  # once as asked, once with thinking off
    assert reasoning.requested_effort() is None  # and the level is put back
    assert loop.closed
    assert [c.name for c in response.tool_calls] == ["save"]
    assert response.tool_calls[0].arguments == {"name": "a"}
    assert response.reasoning_content == ""
    # What the stopped thinking cost is in the count, by estimate, as output.
    assert response.usage["prompt_tokens"] == 900
    assert response.usage["completion_tokens"] > 12 + 1_500
    assert response.usage["total_tokens"] == 900 + response.usage["completion_tokens"]


async def test_the_second_ask_is_not_watched(monkeypatch):
    # A model whose thinking can't be switched off loops again: it runs to its
    # end, as it did before there was a watch, and its call is kept.
    again = _Stream(_pieces(_moving(7_000) + ROUND * 400) + [_calls("save", "{}")])
    streams = [_Stream(_pieces(_moving(7_000) + ROUND * 400)), again]
    asked = 0

    async def fake_tolerant(kwargs, provider=None):
        nonlocal asked
        asked += 1
        return streams[asked - 1]

    monkeypatch.setattr(llm_mod, "_acompletion_tolerant", fake_tolerant)
    response = await _provider().complete_with_callback(
        messages=[Message(role="user", content="save it")], on_chunk=lambda _c: None)
    assert asked == 2
    assert again.read == len(again.chunks) and not again.closed
    assert [c.name for c in response.tool_calls] == ["save"]


async def test_thinking_that_moves_is_one_call_as_before(monkeypatch):
    stream = _Stream(_pieces(_moving(30_000)) + [_says("Done.", finish="stop")])
    asked = 0

    async def fake_tolerant(kwargs, provider=None):
        nonlocal asked
        asked += 1
        return stream

    monkeypatch.setattr(llm_mod, "_acompletion_tolerant", fake_tolerant)
    response = await _provider().complete_with_callback(
        messages=[Message(role="user", content="think")], on_chunk=lambda _c: None)
    assert asked == 1
    assert response.content == "Done."
    assert len(response.reasoning_content) > 29_000


async def test_a_call_may_carry_a_lower_ceiling_than_its_level(monkeypatch):
    """A step in a window is small: a model that thought 9,000 to 16,000 characters over one, eight times in a
    turn at Low, is stopped sooner there and asked again without."""
    assert ThinkingWatch("low", at_most=6_000).limit == 6_000
    assert ThinkingWatch("minimal", at_most=60_000).limit == tw.CEILINGS["minimal"]      # never above the level's own
    assert ThinkingWatch("low").limit == tw.CEILINGS["low"]

    streams = [_Stream(_pieces(_moving(9_000)) + [_calls("press", "{}")]), _Stream([_calls("press", '{"ref": "e2"}')])]
    asked: list[tuple[str | None, int | None]] = []

    async def fake_tolerant(kwargs, provider=None):
        asked.append((reasoning.requested_effort(), reasoning.requested_ceiling()))
        return streams[len(asked) - 1]

    monkeypatch.setattr(llm_mod, "_acompletion_tolerant", fake_tolerant)
    with reasoning.call_effort("low", 6_000):
        response = await _provider().complete_with_callback(
            messages=[Message(role="user", content="press it")], on_chunk=lambda _c: None)
    assert asked == [("low", 6_000), ("off", None)] and streams[0].closed
    assert response.tool_calls[0].arguments == {"ref": "e2"}
    assert reasoning.requested_ceiling() is None

    # The same thinking under the level's own ceiling is one call, as before.
    streams = [_Stream(_pieces(_moving(9_000)) + [_calls("press", '{"ref": "e3"}')])]
    asked.clear()
    with reasoning.call_effort("low"):
        response = await _provider().complete_with_callback(
            messages=[Message(role="user", content="press it")], on_chunk=lambda _c: None)
    assert asked == [("low", None)] and response.tool_calls[0].arguments == {"ref": "e3"}
