"""What a turn did on the person's Mac is counted by code (mac_ledger.py), and
a reply is held against that count before it goes out.

Pinned here:

* the tally: reads are no acts, a batch counts step by step, a change is what
  the Mac says changed, a refusal is kept;
* the receipt's words, and when there is none;
* a reply that tells of work no call did is sent back in any language, the
  retry must call a tool, and one that stays false is replaced;
* a reply that claims more than was done is sent back with the record;
* a plain answer, and a reply the record supports, ship untouched; a short one
  with every act confirmed isn't even asked about;
* a check that can't answer never blocks a reply.
"""

from __future__ import annotations

from typing import Any

import pytest

from captain_claw import mac_ledger as ml
from captain_claw import msg_origin
from captain_claw.agent import Agent
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult


def _ok(content: str, **data: Any) -> dict[str, Any]:
    return {"ok": True, "content": content, "data": data}


PRESSED = _ok("Pressed button “Insert Sheet”.\nChanged:\n[e3] tab “Sheet2”", in_app="Numbers")


# ── The tally and the receipt ──


def test_reads_are_not_acts_and_a_change_is_what_the_mac_says_changed():
    t = ml.Tally()
    t.note("look", {"app": "Numbers"}, _ok("Numbers — window “Book”", in_app="Numbers"))
    t.note("scroll", {"dir": "down"}, _ok("Scrolled."))
    t.note("clipboard", {}, _ok("The clipboard holds:", text="x"))
    assert (t.looked, t.acted, t.changed, t.failed) == (3, 0, 0, 0)
    assert ml.receipt_text(t) == "Only looked at your Mac, nothing was changed"

    t.note("press", {"find": "Insert Sheet"}, PRESSED)
    t.note("keys", {"keys": "cmd+s"}, _ok("Pressed cmd+s. The window's outline is the same as before it, so a look now would show nothing new."))
    t.note("press", {"ref": "e9"}, {"ok": False, "code": "gone", "error": "That control is gone."})
    assert (t.acted, t.changed, t.failed, t.said_no) == (2, 1, 1, False)
    assert ml.receipt_text(t) == "On your Mac: 2 actions in Numbers, 1 showed a change; 1 more didn't go through"


def test_a_pcs_receipt_speaks_of_the_pc():
    """Captain for Windows' answers say os "windows": the person is told what was done on their PC."""
    t = ml.Tally()
    t.note("look", {"app": "Captain.Fixture"}, {**_ok("Captain.Fixture — window", in_app="Captain.Fixture"), "os": "windows"})
    assert ml.receipt_text(t) == "Only looked at your PC, nothing was changed"
    t.note("press", {"find": "Insert Sheet"}, {**PRESSED, "os": "windows"})
    assert ml.receipt_text(t).startswith("On your PC: 1 action") and "Mac" not in ml.receipt_text(t)
    assert ml.receipt_text(ml.Tally(pc=True)) == "Nothing was done on your PC"


def test_a_batch_counts_step_by_step():
    t = ml.Tally()
    steps = [{"action": "menu", "path": "Insert > Sheet"}, {"action": "wait", "text": "Sheet2"},
             {"action": "menu", "path": "Insert > Sheet"}]
    t.note("batch", {"app": "Numbers", "steps": steps}, {
        "ok": False, "error": "Stopped at step 3 of 3.", "content": "Stopped at step 3 of 3.\nChanged:\n[e3] tab “Sheet2”",
        "data": {"in_app": "Numbers", "done": 2, "steps": [
            {"ok": True, "say": "Chose Insert > Sheet."}, {"ok": True, "say": "It is there."},
            {"ok": False, "say": "That menu command is greyed out."}]}})
    assert (t.looked, t.acted, t.changed, t.failed) == (1, 1, 1, 1)
    assert "Insert > Sheet" in t.lines[0] and "FAILED" in t.lines[1]


def test_a_refusal_is_kept_and_never_to_be_tried_again():
    t = ml.Tally()
    t.note("press", {"find": "Send"}, {"ok": False, "code": "refused", "error": "The person said no."})
    note = ml.corrective(t, ml.record_lines(t), can_act=True)
    assert t.said_no and "don't try it again" in note and "Do what is missing" not in note


@pytest.mark.parametrize(("source", "tally", "others", "shown"), [
    (ml.MAC_SOURCE, ml.Tally(), False, ml.NOTHING),
    (ml.MAC_SOURCE, ml.Tally(), True, None),          # answered with other tools: no line
    ("web", ml.Tally(), False, None),
    ("web", ml.Tally(acted=1, changed=1, apps=["Notes"]), True, "On your Mac: 1 action in Notes, it showed a change"),
])
def test_who_gets_a_receipt(source, tally, others, shown):
    agent = type("A", (), {"_turn_source": (source, ""), "_mac_tally": tally})()
    got = ml.receipt(agent, other_calls=others)
    assert (got or {}).get("text") == shown


def test_the_tally_says_when_to_ask():
    sure = ml.Tally(acted=1, changed=1)
    assert not ml.doubtful(sure, "The sheet is in.")
    assert ml.doubtful(sure, "Done: 5 sheets are in.")            # counts higher than the acts
    assert ml.doubtful(sure, "x" * 400) and ml.doubtful(ml.Tally(acted=2, changed=1), "Done.")
    assert ml.doubtful(ml.Tally(), "Gotovo.") and ml.doubtful(ml.Tally(looked=3), "Done.")


@pytest.mark.parametrize(("said", "means"), [
    ("YES", True), ("no.", False), ("**No**", False), ("", None), ("I can't tell", None),
    ("The record is empty, so: YES", True)])
def test_the_answer_is_one_word(said, means):
    assert ml.read_answer(said) is means


# ── The agent loop ──


class _Provider(LLMProvider):
    provider = "openai"
    model = "stub"

    def __init__(self, replies: list[LLMResponse], verdicts: list[str | Exception]):
        self.replies, self.verdicts = list(replies), list(verdicts)
        self.asked: list[str] = []            # the check's questions
        self.forced: list[str | None] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        if not tools:
            if str(messages[0].content) != ml.CHECK_SYSTEM:
                return LLMResponse(content="")
            self.asked.append(str(messages[-1].content))
            answer = self.verdicts.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return LLMResponse(content=answer)
        self.forced.append(getattr(self, "_tool_choice_override", None))
        self._tool_choice_override = None
        return self.replies.pop(0) if self.replies else LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


class _Mac(Tool):
    name = description = "mac"
    parameters = {"type": "object", "properties": {"action": {"type": "string"}, "find": {"type": "string"}}}

    def __init__(self):
        self.calls = 0

    async def execute(self, action: str = "", **kwargs: Any) -> ToolResult:
        self.calls += 1
        ml.note(kwargs.get("_agent"), action, kwargs, PRESSED)
        return ToolResult(success=True, content=PRESSED["content"])


class _Sessions:
    async def save_session(self, session: Session) -> None:
        return None


def _agent(replies, verdicts=()) -> tuple[Agent, _Provider, _Mac]:
    provider = _Provider(replies, list(verdicts))
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _Sessions()
    mac = _Mac()
    agent.tools = ToolRegistry()
    agent.tools.register(mac)
    agent._build_env_now_text = lambda: ""
    return agent, provider, mac


async def _from_the_mac(agent: Agent, text: str) -> str:
    msg_origin.hint_turn_provenance(agent, channel="web", source=ml.MAC_SOURCE)
    return await agent.complete(text)


def _press(n: int = 1) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[
        ToolCall(id=f"c{n}", name="mac", arguments={"action": "press", "find": f"Insert Sheet {n}"})])


def _say(text: str) -> LLMResponse:
    return LLMResponse(content=text)


def _last(agent: Agent) -> dict[str, Any]:
    return [m for m in agent.session.messages if m["role"] == "assistant"][-1]


@pytest.fixture(autouse=True)
def _plain_agent(monkeypatch: pytest.MonkeyPatch):
    for name in ("CLAW_BEING_WORKER", "CLAW_BASNA_WORKER", "CLAW_VATRA_WORKER",
                 "CLAW_COUNCIL_WORKER", "CLAW_CODE_AGENT", "CLAW_BAT_WORKER"):
        monkeypatch.delenv(name, raising=False)


# The word lists of fabrication_guard know none of these.
@pytest.mark.parametrize("claim", [
    "Nova kartica je u bilježnici i fokus je na njoj.",
    "Sheet added. Focus is on it now.",
    "Das neue Blatt ist drin und ausgewählt.",
])
async def test_work_no_call_did_is_sent_back_in_any_language(claim):
    agent, provider, mac = _agent([_say(claim), _press(), _say("The new sheet is in.")], ["YES"])

    result = await _from_the_mac(agent, "Dodaj novu karticu")

    assert mac.calls == 1 and result == "The new sheet is in."
    assert provider.forced == [None, "required", None]
    assert "nothing: no action was made" in provider.asked[0] and claim in provider.asked[0]
    assert [m["content"] for m in agent.session.messages if m.get("origin") == "rejected"] == [claim]
    assert _last(agent)["mac_receipt"]["text"] == "On your Mac: 1 action in Numbers, it showed a change"


async def test_a_reply_that_stays_false_is_replaced():
    claim = "Sheet added. Focus is on it now."
    agent, _, mac = _agent([_say(claim)] * 3, ["YES"] * 3)

    result = await _from_the_mac(agent, "Add a sheet")

    assert mac.calls == 0 and result == ml.NOTHING_REPLY
    assert _last(agent)["mac_receipt"]["text"] == ml.NOTHING


async def test_claiming_more_than_was_done_is_sent_back_with_the_record():
    agent, provider, mac = _agent(
        [_press(), _say("All 3 sheets are in."), _press(2), _press(3), _say("All 3 sheets are in.")], ["YES"])

    result = await _from_the_mac(agent, "Add three sheets")

    assert mac.calls == 3 and result == "All 3 sheets are in."
    note = next(m["content"] for m in agent.session.messages if m.get("origin") == "corrective")
    assert "more was done" in note and "Insert Sheet 1" in note
    assert provider.forced == [None, None, None, None, None]    # it may also just correct its words
    assert len(provider.asked) == 1                              # three acts, "3": no doubt left


async def test_claiming_more_to_the_end_ships_with_what_the_record_shows():
    agent, _, _ = _agent([_press()] + [_say("All 3 sheets are in.")] * 3, ["YES"] * 3)

    result = await _from_the_mac(agent, "Add three sheets")

    assert result == ("All 3 sheets are in.\n\nNote, from the record of this turn: on your Mac: 1 action in "
                      "Numbers, it showed a change.")


async def test_a_plain_answer_ships_as_it_is():
    agent, provider, _ = _agent([_say("Chess has 32 pieces.")], ["NO"])
    assert await _from_the_mac(agent, "How many pieces are in chess?") == "Chess has 32 pieces."
    assert provider.forced == [None] and len(provider.asked) == 1


async def test_a_confirmed_act_told_shortly_costs_no_question():
    agent, provider, _ = _agent([_press(), _say("The new sheet is in.")])
    assert await _from_the_mac(agent, "Add a sheet") == "The new sheet is in."
    assert provider.asked == []


@pytest.mark.parametrize("answer", ["", RuntimeError("down")])
async def test_a_check_that_cant_answer_never_blocks_the_reply(answer):
    agent, _, _ = _agent([_say("Nova kartica je u bilježnici.")], [answer])
    assert await _from_the_mac(agent, "Dodaj novu karticu") == "Nova kartica je u bilježnici."
    assert _last(agent)["mac_receipt"]["text"] == ml.NOTHING      # the receipt says it all the same


async def test_the_next_turn_starts_from_nothing_and_knows_what_was_done_before():
    agent, provider, _ = _agent([_press(), _say("The new sheet is in."), _say("Yes, it is in.")], ["NO"])
    await _from_the_mac(agent, "Add a sheet")
    assert await _from_the_mac(agent, "Is it in?") == "Yes, it is in."
    assert "Done earlier" in provider.asked[0] and "Insert Sheet 1" in provider.asked[0]
    assert _last(agent)["mac_receipt"]["text"] == ml.NOTHING


async def test_another_chat_is_asked_about_only_when_the_mac_was_just_worked():
    agent, provider, _ = _agent([_say("Paris is the capital."), _press(), _say("The sheet is in."),
                                 _say("Još jedna kartica je u bilježnici."), _press(2), _say("It is in.")], ["YES"])
    await agent.complete("What is the capital of France?")
    assert provider.asked == [] and "mac_receipt" not in _last(agent)
    await agent.complete("Add a sheet in Numbers on my Mac")
    assert await agent.complete("Još jednu") == "It is in."
    assert len(provider.asked) == 1


async def test_an_automated_turn_is_left_to_the_other_checks():
    agent, provider, _ = _agent([_say("Sheet added.")])
    await agent.complete("Add a sheet", turn_origin="cron")
    assert provider.asked == []


# ── A long turn, and what the quick way did inside one ──


def _acts(n: int) -> ml.Tally:
    t = ml.Tally()
    for i in range(n):
        t.note("press", {"find": f"Button {i}"}, PRESSED)
    return t


def test_the_check_reads_the_whole_record_of_a_long_turn():
    """With only its last 14 acts shown, a true reply about the turn's first acts was held back as made up,
    and the agent undid finished work to do it over."""
    record = ml.record_lines(_acts(30))
    assert len(record) == 30 and "“Button 0”" in record[0] and "“Button 29”" in record[-1]
    assert "“Button 0”" in ml.check_prompt("Fill the sheet", "Done.", record, [])

    long = ml.record_lines(_acts(ml._LINES_SHOWN + 5))
    assert len(long) == ml._LINES_SHOWN + 1 and long[0].startswith("(5 earlier actions are not listed, 5 of them went through")


def test_a_held_reply_is_told_never_to_do_done_work_again():
    t = _acts(30)
    told = ml.corrective(t, ml.record_lines(t), can_act=True)
    assert "never do it again" in told and "Do only what is missing" in told
    # The model is told the record's end, not all of it.
    assert told.count("\n- ") == ml._LINES_TOLD + 1 and "(14 earlier entries: they stand as well)" in told


def test_the_marker_copied_puts_on_the_clipboard_is_no_act_of_the_turn():
    tally = ml.Tally()
    tally.note("clipboard", {"text": ml.NOT_COPIED}, {"ok": True, "content": "Put 20 characters on the clipboard."})
    tally.note("clipboard", {}, {"ok": True, "content": "The clipboard holds 20 characters."})
    assert (tally.looked, tally.acted, tally.lines) == (2, 0, [])
    tally.note("clipboard", {"text": "a\tb\nc\td"}, {"ok": True, "content": "Put 7 characters on the clipboard."})
    assert tally.acted == 1
    # What copied read is in the record, alone or as a batch's step; a read that found nothing isn't.
    tally.note("copied", {"app": "Numbers"}, {"ok": True, "content": "Copied…", "data": {"in_app": "Numbers", "text": "a\tb\nc\td\n"}})
    tally.note("copied", {"app": "Numbers"}, {"ok": True, "content": "Nothing was copied…", "data": {"in_app": "Numbers", "text": ""}})
    tally.note("batch", {"app": "Numbers", "steps": [{"action": "copied"}]},
               {"ok": True, "content": "All 1 steps done.", "data": {"in_app": "Numbers", "steps": [{"ok": True, "say": "Copied…", "text": "x\ty\n"}]}})
    assert tally.acted == 1 and tally.looked == 5
    assert tally.lines[-2:] == ["copied in Numbers — read what is selected there (2 lines, 2 cells a line): a b c d",
                                "copied in Numbers — read what is selected there (1 line, 2 cells a line): x y"]
    # A find that matched nothing in a sheet is no sign its cells are empty: the check is told so.
    assert "no sign that they are empty" in " ".join(ml.check_prompt("Fill the sheet", "Done.", ml.record_lines(tally), []).split())


def test_acts_the_quick_way_made_join_the_turns_record():
    agent = Agent.__new__(Agent)
    ml.begin(agent)
    ml.note(agent, "press", {"find": "Insert Sheet"}, PRESSED)
    ml.take_in(agent, {"looked": 2, "acted": 3, "changed": 2, "failed": 1, "said_no": False, "apps": ["Numbers", "Pages"],
                       "lines": ["menu “Edit > Paste Special…” in Pages — done, the window changed: Chose it.", "", "x" * 900]})
    t = ml.of(agent)
    assert (t.looked, t.acted, t.changed, t.failed, t.apps) == (2, 4, 3, 1, ["Numbers", "Pages"])
    assert len(t.lines) == 3 and "Paste Special" in t.lines[1] and len(t.lines[2]) <= ml._LINE_CHARS + 120
    assert "Paste Special" in "\n".join(ml.record_lines(t))
    ml.take_in(agent, {"said_no": True, "acted": -4, "lines": "no"})
    assert ml.of(agent).said_no and ml.of(agent).acted == 4
    ml.take_in(None, {"acted": 1})
    ml.take_in(agent, "nonsense")


def test_rows_put_on_the_clipboard_are_counted_in_the_record():
    """Its line shows how the text begins; "10 rows, 4 columns" in a reply needs the count."""
    t = ml.Tally()
    t.note("clipboard", {"text": "Name\tAge\tCity\nAna\t30\tSplit\nIvo\t41\tPula\n"}, _ok("Put 30 characters on the clipboard."))
    t.note("clipboard", {"text": "one line"}, _ok("Put 8 characters on the clipboard."))
    t.note("keys", {"keys": "cmd+v"}, _ok("Sent ⌘V to Numbers. Focus is now on table."))
    assert "(3 lines, 3 cells a line)" in t.lines[0] and "(" not in t.lines[1].split(" — ")[0]
    assert "pasted (cmd+v) was written where it was pasted" in ml.check_prompt("Put data in", "Done.", ml.record_lines(t), [])


def test_pictures_are_in_the_record_the_ones_the_person_got_and_the_ones_they_didnt():
    # "I took the screenshot" was held as made up (a picture is a look, and looks had no entry), so the agent
    # took it back; and nothing told it that the person never saw its pictures.
    tally = ml.Tally()
    tally.note("open", {"path": "~/Documents", "app": "Finder"}, {"ok": True, "content": "Opened Documents (in front)."})
    for _ in range(2):
        tally.note("shot", {"app": "Finder"}, {"ok": True, "content": "A picture of “Documents”."})
    assert tally.pictures == 2 and tally.looked == 2 and tally.acted == 1
    record = ml.record_lines(tally)
    assert record[-1].startswith("2 pictures (screenshots) taken of the Mac for the agent to see by — the person was NOT given them")
    assert ml.HOW_TO_GIVE in record[-1]
    assert "pictures_given" in ml.receipt_of(tally) and "sent to you" not in ml.receipt_text(tally)
    # One of them was taken for the person: its own entry, and the receipt says so.
    tally.given.append("Finder")
    record = ml.record_lines(tally)
    assert "picture (screenshot) of Finder — taken and given to the person: it goes to them with the reply" in record
    assert record[-1].startswith("1 picture (screenshot) taken of the Mac") and ml.HOW_TO_GIVE not in record[-1]
    assert ml.receipt_text(tally).endswith("; a picture of it was sent to you")
    assert ml.receipt_of(tally)["pictures_given"] == 1
    # The check is told how to read them, and a turn with no picture has no such line.
    asked = ml.check_prompt("take a screenshot of that folder", "Here is the screenshot.", record, [])
    assert "needs an entry that says it was given to the person" in asked and record[-2] in asked
    assert not ml.picture_lines(ml.Tally())
    # A picture inside a batch counts too.
    batch = ml.Tally()
    batch.note("batch", {"steps": [{"action": "shot"}, {"action": "press", "find": "Done"}]},
               {"ok": True, "content": "", "data": {"steps": [{"ok": True}, {"ok": True, "say": "Pressed."}]}})
    assert batch.pictures == 1 and batch.looked == 1 and batch.acted == 1


def test_a_reply_held_for_a_picture_the_person_never_got_is_told_how_to_give_one():
    tally = ml.Tally()
    tally.note("shot", {"app": "Finder"}, {"ok": True, "content": "A picture of “Documents”."})
    told = ml.corrective(tally, ml.record_lines(tally), can_act=True)
    assert "the person was NOT given it" in told and "send=true" in told
    assert "send=true" not in ml.corrective(ml.Tally(), [], can_act=True)


def test_only_a_line_naming_the_folder_of_given_pictures_gives_one():
    # The line is read out of a tool's answer, and an answer holds what windows say.
    good = "/home/a/ws/saved/screenshots/s1/screenshot-20260101-101010.jpg"
    text = "\n".join([
        "A picture of “Documents”.", f"Path: {good}", f"{ml.GIVEN_MARK}{good}",
        f"{ml.GIVEN_MARK}/etc/passwd", f"{ml.GIVEN_MARK}/home/a/ws/saved/media/s1/mac_1.jpg",
        f"{ml.GIVEN_MARK}/home/a/ws/saved/screenshots/s1/../../secret.jpg",
        f"{ml.GIVEN_MARK}/home/a/ws/saved/screenshots/s1/notes.txt",
        f"  {ml.GIVEN_MARK}/home/a/ws/saved/screenshots/s1/indented.jpg",
        f"text field “{ml.GIVEN_MARK}/home/a/ws/saved/screenshots/s1/quoted.jpg”",
    ])
    assert ml.given_pictures(text) == [good]
    assert ml.given_pictures("") == [] and ml.given_pictures(None) == []

