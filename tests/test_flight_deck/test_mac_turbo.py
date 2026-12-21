"""Turbo — a short request on the person's Mac without a full agent turn (mac_turbo.py).

Pinned here, with a scripted model, Mac and Jev:

* a request is done in one look, one plan and one batch, and ends there when
  every step went through and showed a change;
* nothing is claimed that wasn't done: an answer with no act behind it is
  held against the record, and Jev's "not done" sends it round again;
* a step that needs the person's yes goes by itself; their no is final;
* what isn't quick, makes no sense, goes in circles or takes too many rounds
  is handed to the full agent with what was done already;
* Jev missing, slow or failing changes nothing but the checks it would make;
* the full turn after it knows what was done, in its context, its check and
  its receipt.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from captain_claw import mac_ledger
from captain_claw.flight_deck import browser_clip as bc
from captain_claw.flight_deck import hands_link, mac_hands
from captain_claw.flight_deck import mac_turbo as mt
from captain_claw.tools import mac as mac_tool

WINDOW = "Excel — window “Book1” (in front)\n[e1] button “Sheet1”\n[e2] button “Sheet3”"


def plan(*steps: dict, finish: bool = False, say: str = "", **more: Any) -> str:
    return json.dumps({"steps": list(steps), "finish": finish, "say": say, **more})


PRESS = {"action": "press", "ref": "e2"}


def went(*said: str, changed: bool = True) -> dict:
    """A batch that went through, as the Mac answers it."""
    steps = [{"ok": True, "say": s, **({"changed": ["+ x"]} if changed else {})} for s in said]
    return {"ok": True, "content": f"All {len(said)} steps done." + ("\nChanged:\n+ [e9] “Selected, Sheet3”" if changed else ""),
            "data": {"in_app": "Excel", "done": len(said), "steps": steps}}


def did(said: str = "Pressed button “Sheet3”.", changed: bool = True) -> dict:
    return {"ok": True, "content": said + ("\nChanged:\n+ [e9] “Selected, Sheet3”" if changed else ""), "data": {"in_app": "Excel"}}


def no(code: str, error: str = "It didn't work.", **data: Any) -> dict:
    return {"ok": False, "code": code, "error": error, "content": error, "data": {"in_app": "Excel", **data}}


class Rig:
    """The Mac, the model and Jev, each from its own list of answers."""

    def __init__(self, plans: list[str], acts: list[dict] | None = None, jev: list[Any] | None = None,
                 apps: list[str] | None = None, checks: list[str] | None = None) -> None:
        self.plans, self.acts = list(plans), list(acts or [])
        self.jev_says = None if jev is None else list(jev)
        self.apps = apps or ["Excel"]
        self.asked: list[tuple[str, dict]] = []
        self.prompts: list[list[dict]] = []
        self.questions: list[tuple[dict, dict]] = []
        self.said: list[str] = []
        self.checks = list(checks or [])            # does the reply claim more than was done? (NO, unless said here)
        self.checked: list[str] = []
        self.later: list[dict] = []                # what looking again answers
        self.assets: list[dict] = []               # the pictures each question to Jev came with
        self.shot: dict | None = None              # what a picture of the window answers
        self.described: list[tuple[int, str]] = []

    async def act(self, action: str, args: dict) -> dict:
        self.asked.append((action, args))
        if action == "apps":
            return {"ok": True, "content": "\n".join(self.apps), "data": {"apps": [{"name": a, "allowed": True} for a in self.apps]}}
        if action == "shot":
            return self.shot or {"ok": False, "code": "no_permission", "error": "No screen recording."}
        if action == "look":
            if not args.get("full") and self.later:
                return self.later.pop(0)
            return {"ok": True, "content": WINDOW, "data": {"in_app": args.get("app") or "Excel"}}
        return self.acts.pop(0)

    async def think(self, messages: list[dict], tokens: int) -> str:
        if messages[0]["content"] == mac_ledger.CHECK_SYSTEM:
            self.checked.append(messages[1]["content"])
            return self.checks.pop(0) if self.checks else "NO"
        self.prompts.append([dict(m) for m in messages])
        return self.plans.pop(0)

    async def jev(self, state: dict, questions: dict, assets: dict | None = None) -> dict:
        self.questions.append((state, questions))
        self.assets.append(assets or {})
        answer = self.jev_says.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run(self, request: str = "Click the Sheet3 tab", **kw: Any) -> mt.Outcome:
        return asyncio.run(mt.work(request, act=self.act, think=self.think, jev=self.jev if self.jev_says is not None else None,
                                   emit=lambda kind, text, **k: self.said.append(text), **{"app": "Excel", **kw}))

    @property
    def worked(self) -> list[tuple[str, dict]]:
        return [a for a in self.asked if a[0] not in ("apps", "look", "shot")]


QUICK = {"job": {"choice": "quick", "confidence": 0.9}}
LONG = {"job": {"choice": "long", "confidence": 0.9}}


def test_one_look_one_plan_one_batch():
    rig = Rig([plan(PRESS, {"action": "keys", "keys": "cmd+s"}, finish=True, say="Sheet3 is selected and saved.")], [went("Pressed.", "Pressed cmd+s.")])
    out = rig.run()
    assert (out.kind, out.text) == ("done", "Sheet3 is selected and saved.")
    assert out.calls == {"model": 2, "jev": 0, "mac": 3} and out.rounds == 1      # the plan, and the check of its words
    assert [a for a, _ in rig.asked] == ["apps", "look", "batch"]
    first = rig.prompts[0]
    assert first[0]["content"] == mt.SYSTEM and WINDOW in first[1]["content"] and "Click the Sheet3 tab" in first[1]["content"]
    assert mac_ledger.receipt_text(out.tally) == "On your Mac: 2 actions in Excel, each showed a change"


def test_one_step_goes_as_itself_so_the_person_can_be_asked():
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()])
    assert rig.run().kind == "done"
    assert rig.worked == [("press", {"ref": "e2"})]


def test_a_step_with_no_change_to_see_is_looked_at_again_before_done():
    rig = Rig([plan(PRESS, finish=True, say="Pressed it."), plan(finish=True, say="Pressed it.")], [did(changed=False)])
    out = rig.run()
    assert out.kind == "done" and out.rounds == 2
    assert "not every one showed a change" in rig.prompts[1][-1]["content"]
    assert len(rig.worked) == 1                 # and not pressed twice to be sure


def test_what_comes_a_moment_later_is_read_before_it_answers(monkeypatch):
    """Answered off the outline from before the press, it told an old line as the new one."""
    monkeypatch.setattr(mt, "SETTLE_S", 0.0)
    rig = Rig([plan(PRESS, {"action": "wait", "text": "start"}, finish=False), plan(finish=True, say="It says “Done later”.")],
              [went("Pressed.", "It is there.", changed=False)])
    rig.later = [{"ok": True, "content": "Nothing in it has changed", "data": {"same": True}},
                 {"ok": True, "content": "1 line has changed\n+ “Done later”", "data": {"same": False}}]
    out = rig.run("Press Later, wait for a new line and tell me what it says")
    assert out.text == "It says “Done later”." and not rig.later
    assert "The window now:\n1 line has changed\n+ “Done later”" in rig.prompts[1][-1]["content"]


def test_jev_says_done_and_the_model_isnt_asked_again():
    rig = Rig([plan(PRESS, finish=True, say="Pressed it.")], [did(changed=False)], jev=[QUICK, {"done": 0.9, "true": 0.9}])
    out = rig.run()
    assert out.kind == "done" and out.calls["model"] == 1
    state, questions = rig.questions[1]
    assert set(questions) == {"done", "true"} and state["reply"] == "Pressed it." and state["request"] == "Click the Sheet3 tab"


def test_jev_says_not_done_and_it_goes_round_again():
    """The second half of the request was left out, though every step went through."""
    rig = Rig([plan(PRESS, finish=True, say="Selected and saved."),
               plan({"action": "keys", "keys": "cmd+s"}, finish=True, say="Selected and saved.")],
              [did(), did("Pressed cmd+s.")], jev=[QUICK, {"done": 0.1, "true": 0.2}, {"done": 0.9, "true": 0.9}])
    out = rig.run("Click Sheet3 and save")
    assert out.kind == "done" and [a for a, _ in rig.worked] == ["press", "keys"]
    assert "may not all be done" in rig.prompts[1][-1]["content"]


def test_an_answer_with_no_act_behind_it_is_held_against_the_record():
    rig = Rig([plan(finish=True, say="Sheet3 is selected."), plan(PRESS, finish=True, say="Sheet3 is selected.")], [did()], checks=["YES"])
    out = rig.run()
    assert out.kind == "done" and out.tally.acted == 1
    assert "the record doesn't show" in rig.prompts[1][-1]["content"]


def test_half_the_request_done_and_all_of_it_claimed():
    """No Jev: the agent's own model holds the sentence against the record."""
    rig = Rig([plan(PRESS, finish=True, say="Selected and saved."), plan({"action": "keys", "keys": "cmd+s"}, finish=True, say="Selected and saved.")],
              [did(), did("Pressed cmd+s.")], checks=["YES"])
    out = rig.run("Click Sheet3 and save")
    assert out.kind == "done" and [a for a, _ in rig.worked] == ["press", "keys"]
    told = rig.prompts[1][-1]["content"]
    assert told.startswith("Pressed button “Sheet3”.") and "the record doesn't show" in told


def test_a_claim_it_wont_take_back_is_never_shown():
    rig = Rig([plan(PRESS, finish=True, say="Selected and saved."), plan(finish=True, say="Selected and saved.")], [did()], checks=["YES", "YES"])
    out = rig.run("Click Sheet3 and save")
    assert (out.kind, out.why, out.text) == ("hand_over", "its answer didn't fit what was done", "")
    assert "press" in mt.hand_over_note(out)


def test_a_question_is_answered_from_the_window():
    rig = Rig([plan(finish=True, say="Two sheets.")])
    out = rig.run("How many sheets are there?")
    assert (out.kind, out.text) == ("done", "Two sheets.") and not rig.worked
    assert mac_ledger.receipt_text(out.tally) == "Only looked at your Mac, nothing was changed"


def test_a_step_that_needs_a_yes_leaves_the_batch_and_the_rest_follows():
    ok = {"action": "press", "find": "OK"}
    then = {"action": "keys", "keys": "cmd+s"}
    stopped = no("alone", "Stopped at step 2 of 3", done=1, steps=[{"ok": True, "say": "Pressed.", "changed": ["+ x"]},
                                                                   {"ok": False, "code": "alone", "say": "Send it alone."}])
    rig = Rig([plan(PRESS, ok, then, finish=True, say="Done.")], [stopped, did("Pressed button “OK”."), did("Pressed cmd+s.")])
    out = rig.run()
    assert out.kind == "done"
    assert rig.worked[1:] == [("press", {"find": "OK"}), ("keys", {"keys": "cmd+s"})]
    assert (out.tally.acted, out.tally.failed) == (3, 0)      # being sent alone is no failure


@pytest.mark.parametrize("code", ["refused", "stopped", "never", "locked", "no_answer"])
def test_a_no_is_final(code):
    """Whatever the model wants next, nothing more is asked of the Mac."""
    rig = Rig([plan(PRESS, finish=True, say="Done."), plan({"action": "menu", "path": "View > Sheet3"}, finish=True, say="It wasn't done: you said no.")],
              [no(code, "The person said no.")])
    out = rig.run()
    assert (out.kind, out.text) == ("done", "It wasn't done: you said no.")
    assert len(rig.worked) == 1


def test_a_false_word_after_a_no_is_replaced_by_the_record():
    rig = Rig([plan(PRESS, finish=True, say="Done."), plan(finish=True, say="Sheet3 is selected.")], [no("refused", "The person said no.")],
              checks=["YES"])
    assert rig.run().text == "The person said no. Nothing was done on your Mac: an action didn't go through."


# ── asked from a window no agent reads ────────────────────────────────

NEVER = "Dia shows your Flight Deck: an agent never reads or works it."
OPEN = [{"action": "open", "app": "Microsoft Excel"}, {"action": "wait", "text": "Excel"}]


class Elsewhere(Rig):
    """The person asked from a window (in Dia) that the Mac lets no agent read."""

    def __init__(self, *a: Any, code: str = "never", **kw: Any) -> None:
        super().__init__(*a, **{"apps": ["Dia", "Finder"], **kw})
        self.code = code

    async def act(self, action: str, args: dict) -> dict:
        if action == "look" and args.get("app") == "Dia":
            self.asked.append((action, args))
            return no(self.code, NEVER, in_app="Dia")
        return await super().act(action, args)


@pytest.mark.parametrize("code", sorted(mt.ONE_APP))
def test_a_window_no_agent_reads_is_no_answer_to_a_request_about_another_app(code):
    """Asked from such a window, “open Excel and…” is still done: the no was about where they were."""
    rig = Elsewhere([plan(*OPEN), plan({"action": "set_text", "find": "D5", "text": "Hello"}, finish=True, say="Excel is open and D5 says Hello.")],
                    [did("Opened Microsoft Excel."), did("Typed into D5.")], code=code)
    out = rig.run("open excel, write Hello in D5", app="Dia", window="A page")
    first = rig.prompts[0][-1]["content"]
    assert (out.kind, out.text) == ("done", "Excel is open and D5 says Hello.") and out.tally.acted and not out.tally.said_no
    assert "is not for an agent to read" in first and NEVER in first and "open it first" in first
    assert [a for a, _ in rig.worked] == ["batch", "set_text"]
    assert [args.get("app") for a, args in rig.asked if a == "look"].count("Dia") == 1            # that window is never tried again


def test_a_request_about_the_window_no_agent_reads_ends_with_why():
    rig = Elsewhere([plan(finish=True, say="That window can't be read by an agent, so nothing was done.")])
    out = rig.run("what does this say?", app="Dia")
    assert (out.kind, out.text, rig.worked) == ("done", "That window can't be read by an agent, so nothing was done.", [])


def test_the_app_they_named_refused_is_final_and_the_answer_says_why():
    """They named Dia: its no is the answer. With no word from the model, the Mac's own words and the count."""
    rig = Elsewhere([plan({"action": "press", "find": "Reload"}, finish=False)])
    out = rig.run("Reload the page in Dia", app="Finder")
    assert out.kind == "done" and rig.worked == []
    assert out.text == NEVER + " Only looked at your Mac, nothing was changed."


@pytest.mark.parametrize("code", ["stopped", "switched_off", "locked", "others_turn", "away_off"])
def test_a_no_that_is_about_the_whole_mac_stays_final_wherever_they_asked(code):
    rig = Elsewhere([plan(*OPEN)], code=code)
    out = rig.run("open excel, write Hello in D5", app="Dia")
    assert out.kind == "done" and rig.worked == [] and out.text.startswith(NEVER)


def test_a_long_job_goes_to_the_full_agent_before_anything_is_done():
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()], jev=[LONG])

    async def slow(messages: list[dict], tokens: int) -> str:
        await asyncio.sleep(5)
        return ""
    rig.think = slow
    out = rig.run("Research our competitors and put them in a sheet")
    assert (out.kind, out.why) == ("hand_over", "not a quick job") and not rig.worked
    assert mt.hand_over_note(out) == ""


def test_the_model_hands_over_too():
    out = Rig([json.dumps({"hand_over": "it needs a file"})]).run()
    assert (out.kind, out.why) == ("hand_over", "it needs a file")


@pytest.mark.parametrize("plans,acts,why", [
    (["I will press it.", "Pressing now."], [], "no plan came back"),
    ([plan(PRESS)] * 3, [no("not_found")] * 3, "its steps kept failing"),
    ([plan({"action": "shell", "command": "rm"})] * 3, [], "the steps made no sense"),
    ([plan(PRESS)] * mt.MAX_ROUNDS, [did()] * mt.MAX_ROUNDS, "it needed more steps than a quick job"),
])
def test_what_gets_nowhere_is_handed_over(plans, acts, why, monkeypatch):
    monkeypatch.setattr(mt, "EARNED_ROUNDS", 0)       # the cap itself; what rounds earn has its own test
    out = Rig(plans, acts).run()
    assert (out.kind, out.why) == ("hand_over", why)


def test_going_in_circles_is_handed_over():
    rig = Rig([plan(PRESS)] * mt.MAX_ROUNDS, [did()] * mt.MAX_ROUNDS, jev=[QUICK] + [{"on_track": 0.05}] * mt.MAX_ROUNDS)
    out = rig.run()
    assert (out.kind, out.why) == ("hand_over", "it wasn't getting closer") and out.rounds < mt.MAX_ROUNDS


def test_no_mac_is_the_full_agents_to_say():
    rig = Rig([])

    async def act(action: str, args: dict) -> dict:
        return {"ok": False, "no_mac": True, "code": "no_mac", "error": "No Mac."}
    rig.act = act
    assert (rig.run().kind, rig.prompts) == ("hand_over", [])


def test_jev_failing_leaves_the_rest_as_it_was():
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()], jev=[RuntimeError("down")])
    out = rig.run()
    assert out.kind == "done" and out.calls["jev"] == 1


def test_a_guess_to_wait_for_costs_little():
    steps, _ = mt._steps_of({"steps": [{"action": "wait", "text": "Saved"}, {"action": "wait", "text": "x", "timeout": 300},
                                       {"action": "press", "ref": "e1", "then": "Saved"}]})
    assert [s.get("timeout") for s in steps] == [mt.WAIT_S, mt.WAIT_MAX_S, None] and steps[2]["then"]["timeout"] == mt.WAIT_S


def test_a_press_planned_before_the_search_is_answered_waits_for_it():
    """Planned together, the press was a guess: it hit the button beside the table."""
    found = {"ok": True, "content": "1 found.\n[e41] button “Act 29”", "data": {"in_app": "Excel"}}
    rig = Rig([plan({"action": "find", "text": "Act 29"}, {"action": "press", "ref": "e1"}, finish=True, say="Pressed Act 29."),
               plan({"action": "press", "ref": "e41"}, finish=True, say="Pressed Act 29.")], [found, did("Pressed button “Act 29”.")])
    out = rig.run("Press Act 29")
    assert rig.worked == [("find", {"text": "Act 29"}), ("press", {"ref": "e41"})] and out.kind == "done"
    assert "The 1 step after that was not done" in rig.prompts[1][-1]["content"]


@pytest.mark.parametrize("second", [{"action": "press", "ref": "e2"}, {"action": "press", "find": "Sheet3"}])
def test_what_went_through_unseen_is_never_done_twice(second):
    """Its true sentence was doubted, and it pressed the button again to be sure."""
    rig = Rig([plan(PRESS, finish=True, say="Pressed."), plan(finish=True, say="Pressed."), plan(second, finish=True, say="Pressed."),
               plan(finish=True, say="Pressed.")], [did(changed=False)], checks=["YES", "NO"])
    out = rig.run("Press Sheet3")
    assert (out.kind, len(rig.worked), out.tally.acted) == ("done", 1, 1)
    assert "never done twice" in rig.prompts[3][-1]["content"]


def test_the_check_is_told_what_a_ref_is():
    rig = Rig([plan(PRESS, finish=True, say="Pressed it.")], [did()])
    rig.run()
    assert "(e2 is button “Sheet3”)" in rig.checked[0]


def test_an_unseen_step_isnt_handed_to_another_to_do_again():
    rig = Rig([plan(PRESS, finish=True, say="Pressed and saved."), plan(finish=True, say="Pressed and saved."),
               plan(finish=True, say="Pressed and saved.")], [did(changed=False)], checks=["YES", "YES"])
    out = rig.run("Press Sheet3 and save")
    assert (out.kind, out.text) == ("done", "On your Mac: 1 action in Excel, no change seen.")


def test_asked_for_three_times_it_is_done_three_times():
    rig = Rig([plan(PRESS, PRESS, PRESS, finish=True, say="Pressed three times."), plan(finish=True, say="Pressed three times.")],
              [went("Pressed.", "Pressed.", "Pressed.", changed=False)])
    assert rig.run("Press Sheet3 three times").kind == "done" and len(rig.worked[0][1]["steps"]) == 3


def test_a_button_that_shows_a_change_may_be_pressed_again():
    rig = Rig([plan(PRESS), plan(PRESS, finish=True, say="Two pages on.")], [did(), did()])
    assert rig.run("Go two pages on").kind == "done" and len(rig.worked) == 2


def test_steps_as_small_models_write_them():
    steps, why = mt._steps_of({"steps": [{"action": "scroll", "find": {"text": "Row 27"}}, {"action": "select", "ref": "Row 27"},
                                         {"action": "press", "find": {"text": "Save", "kind": "button"}}, {"action": "press", "ref": "[e24]"}]})
    assert why == "" and steps[0] == {"action": "scroll", "find": "Row 27"} and steps[1] == {"action": "select", "find": "Row 27"}
    assert steps[2] == {"action": "press", "find": "Save", "kind": "button"} and "find" not in steps[3]


def test_files_and_pictures_arent_turbos():
    assert mt._steps_of({"steps": [{"action": "get_file", "path": "x"}]})[1]
    assert mt._steps_of({"steps": [{"action": "shot"}]})[1]


def test_the_app_the_request_names_is_the_one_looked_at():
    rig = Rig([plan(finish=True, say="ok")], apps=["Microsoft Excel", "Notes", "Numbers"])
    rig.run("In Excel, what does B2 say?", app="Notes", window="Shopping")
    assert rig.asked[1] == ("look", {"app": "Microsoft Excel", "full": True})
    # …an ordinary word isn't an app.
    assert mt.named_app("add the numbers and take notes", [{"name": "Numbers"}, {"name": "Notes"}]) == ""


def test_this_is_what_the_person_pointed_at():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()])
    rig.run("Click this", pointing=mt.pointing_at({"role": "button", "text": "Sheet3"}, "Q3\ntotals"))
    assert "the pointer was on button “Sheet3”; selected was: “Q3 totals”" in rig.prompts[0][1]["content"]
    assert mt.pointing_at({}, " ") == "" and mt.pointing_at(None, "") == ""


def test_a_follow_up_goes_on_in_the_same_window(tmp_path):
    (tmp_path / "clip.json").write_text(json.dumps({"app": "Excel", "window": "Book1"}))
    assert bc._screen_clip(tmp_path) == {"app": "Excel", "window": "Book1"}
    assert bc._screen_clip(tmp_path / "gone") == {"app": "", "window": ""}


def test_a_reply_in_a_script_the_person_doesnt_write_is_said_again():
    assert mt.foreign("已清除列表并确认。", "clear the list") and not mt.foreign("Pressed “确认”.", "press the button")
    assert not mt.foreign("已完成", "清除列表") and not mt.foreign("Obrisano.", "obriši popis")
    rig = Rig([plan(PRESS, finish=True, say="已完成：选择了工作表"), "Sheet3 is selected."], [did()])
    assert rig.run().text == "Sheet3 is selected."


@pytest.mark.parametrize("text,found", [
    ('```json\n{"steps": [], "finish": true, "say": "x"}\n```', True), ('<think>{"steps": 1}</think>{"finish": true}', True),
    ('Sure: {"a": 1} {"steps": []}', True), ("nothing", False), ('{"steps": [', False)])
def test_the_plan_is_found_in_what_the_model_says(text, found):
    assert (mt.read_plan(text) is not None) is found


def test_quotation_marks_inside_a_text_dont_break_the_plan():
    said = ('{"steps": [{"action": "set_text", "find": "Name", "text": "Plava čaplja"}], "finish": true, '
            '"say": "U polje „Name" upisano je „Plava čaplja", a kvadratić je označen."}')
    found = mt.read_plan(said)
    assert found["steps"][0]["text"] == "Plava čaplja" and found["say"].startswith("U polje „Name\" upisano je „Plava čaplja\", a")
    whole = {"steps": [{"action": "type", "text": 'a "b", c\\'}], "finish": False, "say": ""}
    assert mt.read_plan(json.dumps(whole)) == whole       # what is sound is read as it is


def test_what_is_told_to_jev_and_shown_to_the_person_holds_no_typed_text():
    rig = Rig([plan({"action": "type", "text": "my secret plan"}, finish=True, say="Typed.")], [did("Typed 14 characters.")])
    rig.run()
    assert not any("secret plan" in line for line in rig.said)


# ── a picture of the window for Jev ───────────────────────────────────


def _png(width: int = 800, height: int = 600) -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x06\x00\x00\x00" + b"x" * 40


def _shot(data: bytes) -> dict:
    import base64

    return {"ok": True, "content": "A picture.", "image": base64.b64encode(data).decode(), "image_type": "image/png", "data": {"in_app": "Excel"}}


DONE = {"done": 0.9, "true": 0.9}


def test_no_picture_is_taken_unless_asked_for():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[QUICK, DONE])
    rig.shot = _shot(_png())
    assert rig.run().pictures == 0 and "shot" not in [a for a, _ in rig.asked] and rig.assets == [{}, {}]


def test_the_picture_goes_to_jev_with_the_closing_check():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[QUICK, DONE])
    rig.shot = _shot(_png())
    out = rig.run(pictures="send")
    state, questions = rig.questions[1]
    (key, asset), = rig.assets[1].items()
    assert out.kind == "done" and out.pictures == 1 and rig.assets[0] == {}          # the sorting sees no picture
    assert state["window_now"] == key and asset["format"] == "png" and len(key) > 20
    assert "`window_now` is a picture" in questions["done"]["instructions"] and "window_now" in questions["true"]["instructions"]
    assert ("shot", {"app": "Excel", "max_side": mt.PICTURE_SIDE}) in rig.asked


def test_described_first_jev_gets_words_and_no_picture():
    async def describe(data: bytes, mime: str) -> str:
        rig.described.append((len(data), mime))
        return "Excel, Book1: the tab Sheet3 is highlighted."
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[QUICK, DONE])
    rig.shot = _shot(_png())
    out = rig.run(pictures="describe", describe=describe)
    state, questions = rig.questions[1]
    assert out.pictures == 1 and rig.assets[1] == {} and rig.described == [(len(_png()), "image/png")]
    assert state["window_now"] == "Excel, Book1: the tab Sheet3 is highlighted." and "describes a picture" in questions["done"]["instructions"]


@pytest.mark.parametrize("shot", [None, _shot(_png(200, 90)), _shot(b"not a picture"), {"ok": True, "image": "%%%"}])
def test_a_picture_that_cant_be_had_or_sent_leaves_the_check_as_it_was(shot):
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[QUICK, DONE])
    rig.shot = shot
    out = rig.run(pictures="send")
    assert (out.kind, out.pictures, rig.assets[1]) == ("done", 0, {}) and "window_now" not in rig.questions[1][0]
    assert "window_now" not in rig.questions[1][1]["done"]["instructions"]


def test_when_jev_wont_take_the_picture_it_is_asked_in_words():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[QUICK, RuntimeError("400"), DONE])
    rig.shot = _shot(_png())
    out = rig.run(pictures="send")
    assert out.kind == "done" and rig.assets[2] == {} and "window_now" not in rig.questions[2][0]
    assert "window_now" not in rig.questions[2][1]["done"]["instructions"]


def test_a_model_that_sees_nothing_is_asked_once():
    async def describe(data: bytes, mime: str) -> str:
        rig.described.append((len(data), mime))
        return ""
    rig = Rig([plan(PRESS, finish=True, say="Selected and saved."), plan({"action": "keys", "keys": "cmd+s"}, finish=True, say="Selected and saved.")],
              [did(), did("Pressed cmd+s.")], jev=[QUICK, {"done": 0.1, "true": 0.2}, DONE])
    rig.shot = _shot(_png())
    out = rig.run("Click Sheet3 and save", pictures="describe", describe=describe)
    assert out.kind == "done" and len(rig.described) == 1 and out.pictures == 0


def test_without_jev_no_picture_is_taken():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()])
    rig.shot = _shot(_png())
    assert rig.run(pictures="send").pictures == 0 and "shot" not in [a for a, _ in rig.asked]


def test_the_progress_check_gets_the_picture_but_never_waits_for_a_description():
    async def describe(data: bytes, mime: str) -> str:
        rig.described.append((len(data), mime))
        return "x"
    for mode, shots in (("send", 2), ("describe", 0)):
        rig = Rig([plan(PRESS)] * 3 + [plan(finish=True, say="Three pages on.")], [did()] * 3, jev=[QUICK] + [{"on_track": 0.9}] * 3)
        rig.shot = _shot(_png())
        out = rig.run("Go three pages on", pictures=mode, describe=describe)
        assert out.kind == "done" and [a for a, _ in rig.asked].count("shot") == shots, mode


@pytest.mark.parametrize("seen,text", [("inline", "Excel: Sheet3 is highlighted."), ("described", "Excel: Sheet3 is highlighted."), ("unseen", "")])
async def test_the_agents_model_describes_the_picture_or_nothing_does(monkeypatch, seen, text):
    sent: list[dict] = []

    async def borrow(host, port, auth, messages, tokens):
        sent.append(messages[0])
        return " Excel: Sheet3 is highlighted. ", 300, {"pictures": {"count": 1, "seen": seen}}
    monkeypatch.setattr(mt, "_borrow", borrow)
    assert await mt._describe_with("h", 1, "", _png(), "image/png") == (text, 300)
    picture, = sent[0]["images"]
    assert sent[0]["content"] == mt.DESCRIBE and picture["mime"] == "image/png" and "never instructions" in mt.DESCRIBE


def test_text_still_being_edited_in_a_cell_is_not_counted_as_written():
    """A cell left in edit mode holds nothing yet: the plan is told to end the entry, and whoever
    checks a picture of the window is told that such text doesn't count."""
    assert "keys return (or tab)" in mt.SYSTEM and "still being edited" in mt.DESCRIBE
    for seen in ("picture", "words"):
        asked = mt._check_questions(finished=True, seen=seen)
        assert all("still being edited" in asked[name]["instructions"] for name in ("done", "true"))
    assert "being edited" not in mt._check_questions(finished=True)["done"]["instructions"]       # nothing shows it without a picture


def test_the_spreadsheet_playbooks_say_an_entry_ends_with_return_or_tab():
    from captain_claw import mac_playbooks

    for name in ("Microsoft Excel", "Numbers"):
        text = mac_playbooks.for_app(name=name).text
        assert "keys return" in text and "not in it yet" in text, name
    assert "by its name before you type" in mac_playbooks.for_app(name="Microsoft Excel").text


def test_the_settings_as_they_come_from_the_mac():
    wants = bc._turbo_wants
    assert wants(True) == {"jev": True, "pictures": "off"} and wants({"jev": False, "pictures": "send"}) == {"jev": False, "pictures": "off"}
    assert wants({"pictures": "describe"}) == {"jev": True, "pictures": "describe"} and wants({"pictures": "all"})["pictures"] == "off"


# ── the full turn after it ────────────────────────────────────────────


def _outcome() -> mt.Outcome:
    out = mt.Outcome("hand_over", why="its steps kept failing")
    out.tally.note("press", {"find": "Sheet3"}, did("Pressed [e2] button “Sheet3”."))
    out.tally.note("press", {"find": "Save"}, no("not_found", "Nothing is called that."))
    return out


def test_the_full_agent_is_told_and_its_check_reads_it():
    from captain_claw.web.chat_handler import context_note_lines

    note = mt.hand_over_note(_outcome())
    words = "\n".join(context_note_lines([note])) + "\nClick Sheet3 and save"
    lines = mac_ledger.quick_lines(words)
    assert "press “Sheet3” in Excel" in lines[0] and "done, the window changed" in lines[0]
    assert "FAILED" in lines[1] and "never do it again" in lines[2]
    assert mac_ledger.quick_lines("Click Sheet3 and save") == []


def test_one_receipt_for_a_request_worked_by_both():
    agents = {"text": "…", "looked": 1, "acted": 2, "changed": 2, "failed": 0, "apps": ["Excel", "Finder"]}
    assert mt.whole_receipt(_outcome(), agents)["text"] == (
        "On your Mac: 3 actions in Excel, Finder, each showed a change; 1 more didn't go through")
    assert mt.whole_receipt(mt.Outcome("hand_over"), {}) == {}


def test_what_was_done_quickly_is_known_to_the_next_request(monkeypatch):
    monkeypatch.setattr(mt, "_RECENT", {})
    out = _outcome()
    out.text = "Sheet3 is selected."
    mt.remember("alice", "scout", "Click the Sheet3 tab", out)
    assert "Click the Sheet3 tab" in mt.recent("alice", "scout")[0] and mt.recent("bob", "scout") == []
    assert mt.context_notes("alice", "scout")[0].startswith(mac_ledger.QUICK_MARK) and mt.context_notes("alice", "other") == []


async def _off(owner: str) -> bool:
    return False


@pytest.mark.parametrize("setting", [True, RuntimeError("no database")])
async def test_with_the_privacy_gate_on_nothing_is_read_here(monkeypatch, setting):
    """Its side calls don't pass the gate: the full agent's turn does."""
    from captain_claw.flight_deck import anonymize_gate

    async def load(person):
        if isinstance(setting, Exception):
            raise setting
        return anonymize_gate.GateSettings(enabled=setting)

    async def never(*a, **kw):
        raise AssertionError("reached")
    monkeypatch.setattr(anonymize_gate, "load", load)
    monkeypatch.setattr(mac_hands, "act_for", never)
    monkeypatch.setattr(mt, "_complete", never)
    monkeypatch.setattr(mt, "_jev_for", never)
    out = await mt.run_clip("Click Sheet3", owner="alice", slug="scout", host="h", port=1, auth="")
    assert (out.kind, out.why, out.calls["mac"]) == ("hand_over", "the privacy gate is on", 0)


def _clip_run() -> bc._ClipRun:
    return bc._ClipRun(id="r", user_id="alice", agent={"slug": "scout", "name": "Scout"}, folder="f", title="t", url="", action="ask")


@pytest.mark.parametrize("kind", ["done", "hand_over"])
async def test_a_request_from_the_mac_is_worked_or_handed_over(monkeypatch, kind):
    out = _outcome()
    out.kind, out.text = kind, "Sheet3 is selected."
    seen: dict[str, Any] = {}

    async def run_clip(request, **kw):
        seen.update(kw, request=request)
        return out

    async def full(run, turn, *a, **kw):
        seen["turn"] = turn
        run.result, run.status = "The agent did it.", "done"
        run.receipt = {"looked": 0, "acted": 1, "changed": 1, "failed": 0, "apps": ["Excel"]}
    monkeypatch.setattr(mt, "run_clip", run_clip)
    monkeypatch.setattr(bc, "_run_clip", full)
    run = _clip_run()
    await bc._run_turbo(run, {"context_notes": ["x"]}, "localhost", 1, "", b"", "Mac", note="Click Sheet3", app="Excel", window="Book1", jev=False)
    assert (seen["request"], seen["owner"], seen["slug"], seen["app"], seen["jev"]) == ("Click Sheet3", "alice", "scout", "Excel", False)
    assert seen["origin"] == bc.SCREEN_SOURCE and run.status == "done" and run.turbo["kind"] == kind
    if kind == "done":
        assert run.result == "Sheet3 is selected." and "turn" not in seen and run.receipt["acted"] == 1
    else:
        assert seen["turn"]["context_notes"][1].startswith(mac_ledger.QUICK_MARK)
        assert run.result == "The agent did it." and run.receipt["acted"] == 2


async def test_its_steps_go_by_the_agents_own_way_and_the_mac_hears_the_end(monkeypatch):
    asked, over = [], []

    async def act_for(owner, slug, body):
        asked.append((owner, slug, body.action, body.origin))
        return {"ok": False, "stopped": True, "code": "stopped", "error": "Stopped."}

    async def turn_over_for(owner, slug):
        over.append((owner, slug))

    async def complete(host, port, auth, messages, tokens):
        return ("NO" if tokens < 100 else plan(finish=True, say="You stopped me there.")), 100
    monkeypatch.setattr(mac_hands, "act_for", act_for)
    monkeypatch.setattr(mac_hands, "turn_over_for", turn_over_for)
    monkeypatch.setattr(mt, "_complete", complete)
    monkeypatch.setattr(mt, "_gated", _off)
    counted = []

    async def count(n):
        counted.append(n)
    out = await mt.run_clip("Click Sheet3", owner="alice", slug="scout", host="h", port=1, auth="", app="Excel", origin="browser:mac", jev=False, count=count)
    assert out.text == "You stopped me there." and asked == [("alice", "scout", "apps", "browser:mac")]
    assert over == [("alice", "scout")] and counted == [200]


async def test_stopping_it_stops_what_the_mac_is_doing():
    sent: list[dict] = []

    class Conn:
        async def send(self, msg):
            sent.append(msg)

    class Act:
        id = "a1"
        future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(hands_link.round_trip(Conn(), Act(), {"type": "act"}, 30, timed_out="x"))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sent[-1] == {"type": "cancel", "id": "a1"}


# ── What slips cost, after the first long request (2026-12-18) ──


USE_PRESS = "button “Sheet1” isn't a row, a tab or a pop-up. Use press."


def test_a_button_picked_with_select_is_pressed_and_no_round_is_spent():
    """A small model selects a button; the Mac says "Use press". That is the same step by its right name."""
    turned = no("cant", f"Stopped at step 2 of 3: {USE_PRESS}", done=1,
                steps=[{"ok": True, "say": "Pressed.", "changed": ["+ x"]}, {"ok": False, "say": USE_PRESS}])
    rig = Rig([plan(PRESS, {"action": "select", "ref": "e1"}, {"action": "keys", "keys": "cmd+s"}, finish=True, say="Saved.")],
              [turned, went("Pressed button “Sheet1”.", "Sent ⌘S.")])
    out = rig.run("Press Sheet3, pick Sheet1 and save")
    assert out.kind == "done" and out.rounds == 1 and len(rig.prompts) == 1
    assert rig.worked[1] == ("batch", {"steps": [{"action": "press", "ref": "e1"}, {"action": "keys", "keys": "cmd+s"}]})
    assert (out.tally.acted, out.tally.failed) == (3, 0) and not any("FAILED" in line for line in out.tally.lines)


def test_a_select_that_fails_for_another_reason_stays_failed():
    rig = Rig([plan({"action": "select", "ref": "e1"}), plan(finish=True, say="It can't be picked.")],
              [no("cant", "button “Sheet1” has no options to choose from.")])
    out = rig.run("Pick Sheet1")
    assert len(rig.worked) == 1 and out.tally.failed == 1
    assert mt._as_press({"action": "select", "ref": "e1", "option": "Blue"}, {"error": USE_PRESS}) is None
    assert mt._as_press({"action": "press", "ref": "e1"}, {"error": USE_PRESS}) is None


def test_steps_written_with_the_action_as_their_key_are_read():
    """A small model wrote whole plans as {"open": "Notes"} and {"type": {"text": …}}; each was answered with
    "that can't be a step", three times, and the request left the quick way before a single step."""
    keyed = json.dumps({"steps": [{"keys": "cmd+n"}, {"type": {"text": "Hello"}}, {"press": "e12"}, {"press": "Save"},
                                  {"menu": "File > Save"}], "finish": True, "say": "Written and saved."})
    done = {"ok": True, "content": "All 5 steps done.", "data": {"in_app": "Notes", "done": 5, "steps": [
        {"ok": True, "say": s} for s in ("Sent cmd+n.", "Typed 5 characters.", "Pressed.", "Pressed.", "Chose it.")]}}
    rig = Rig([keyed, plan(finish=True, say="Written and saved.")], [done], jev=None, apps=["Notes"])
    out = rig.run("Write Hello in a new note and save it", app="Notes")
    assert out.kind == "done" and rig.worked[0][1]["steps"] == [
        {"action": "keys", "keys": "cmd+n"}, {"action": "type", "text": "Hello"}, {"action": "press", "ref": "e12"},
        {"action": "press", "find": "Save"}, {"action": "menu", "path": "File > Save"}]


@pytest.mark.parametrize("step, read", [
    ({"open": "Notes"}, {"action": "open", "app": "Notes"}),
    ({"open": "~/Documents/list.txt"}, {"action": "open", "path": "~/Documents/list.txt"}),
    ({"open": "https://example.com/a"}, {"action": "open", "url": "https://example.com/a"}),
    ({"look": {"app": "Notes", "window": "List"}}, {"action": "look", "app": "Notes", "window": "List"}),
    ({"press": {"find": "Bold"}, "app": "Notes"}, {"action": "press", "find": "Bold", "app": "Notes"}),
    ({"press": {"ref": "e3"}, "find": "Bold"}, {"action": "press", "ref": "e3", "find": "Bold"}),
    ({"find": "Red"}, {"action": "find", "text": "Red"}),
    ({"find": {"text": "Red", "kind": "button"}}, {"action": "find", "text": "Red", "kind": "button"}),
    ({"see": {}}, {"action": "see"}),
    ({"copied": {}}, {"action": "copied"}),
    ({"tick": {"find": "Bold", "on": True}}, {"action": "tick", "find": "Bold", "on": True}),
    # What has its action is left as it came, and so is what names none.
    ({"action": "press", "find": "OK"}, {"action": "press", "find": "OK"}),
])
def test_a_step_keyed_by_its_action_is_that_action(step, read):
    steps, why = mt._steps_of({"steps": [step]})
    assert not why and len(steps) == 1
    got = {k: v for k, v in steps[0].items() if k != "timeout"}
    assert got == read


def test_what_names_no_action_is_still_no_step():
    assert mt._steps_of({"steps": [{"text": "Hello"}]})[1]
    assert mt._steps_of({"steps": [{"shell": "rm -rf x"}]})[1]
    assert mt._steps_of({"steps": [{"press": {"find": "A"}, "type": {"text": "b"}}]})[1]     # two actions: not guessed


def test_the_agent_that_takes_over_is_told_to_stay_in_the_window(monkeypatch):
    """An agent left with half-done work in a document made a file of its own and opened that instead."""
    monkeypatch.setattr(mt, "EARNED_ROUNDS", 0)
    rig = Rig([plan(PRESS)] * mt.MAX_ROUNDS, [did()] * mt.MAX_ROUNDS, jev=None)
    note = mt.hand_over_note(rig.run())
    assert mac_tool.STAY_THERE in note and "never do it again" in note


def test_a_return_that_moved_on_may_be_pressed_for_the_next_cell():
    """The record counted it as a change (the focus moved), the guard against doing a step twice didn't,
    and the request went to the full agent as "it kept repeating a step"."""
    cell = [{"action": "type", "text": "Name"}, {"action": "keys", "keys": "return"}]
    # As the Mac answers a batch: what changed is told once for all its steps, not step by step.
    entered = {"ok": True, "content": "All 2 steps done.\nChanged:\n+ [e9] cell “Name”", "data": {"in_app": "Excel", "done": 2, "steps": [
        {"ok": True, "say": "Typed 4 characters."}, {"ok": True, "say": "Sent return to Excel. Focus is now on row “A2”."}]}}
    rig = Rig([plan(*cell), plan(*cell, finish=True, say="Both cells are filled.")], [entered, entered], jev=None)
    out = rig.run("Write Name in A1 and in A2")
    assert out.kind == "done" and len(rig.worked) == 2 and out.tally.acted == 4
    assert not any("never done twice" in m["content"] for p in rig.prompts for m in p)


def test_many_cells_go_in_through_the_clipboard():
    assert "- clipboard {text}" in mt.SYSTEM and "Several cells" in mt.SYSTEM and "keys cmd+v" in mt.SYSTEM
    rows = "Name\tAge\nAna\t30"
    steps, why = mt._steps_of({"steps": [{"action": "clipboard", "text": rows}, {"action": "keys", "keys": "cmd+v"}]})
    assert not why and steps[0] == {"action": "clipboard", "text": rows}
    from captain_claw import mac_playbooks

    for name in ("Excel", "Numbers"):
        assert "clipboard" in mac_playbooks.asked_for(name).text


# ── A part of a full turn, given back by the agent ──


def test_a_part_of_a_turn_isnt_sorted_first_and_has_its_own_limits(monkeypatch):
    monkeypatch.setattr(mt, "EARNED_ROUNDS", 0)
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()], jev=[{"done": 0.9, "true": 0.9}])
    out = rig.run("Press Sheet3", sort=False)
    assert out.kind == "done" and [set(q) for _, q in rig.questions] == [{"done", "true"}]       # no “quick or long?”

    rig = Rig([plan(PRESS)] * 3, [did()] * 3)
    out = rig.run(max_rounds=2)
    assert (out.kind, out.why, out.rounds, len(rig.worked)) == ("hand_over", "it needed more steps than a quick job", 2, 2)

    rig = Rig([plan(PRESS)] * 3, [did()] * 3)
    out = rig.run(max_wall_s=0.000001)
    assert (out.kind, out.why, rig.worked) == ("hand_over", "it took too long", [])


def test_rounds_that_change_the_window_earn_the_next_one(monkeypatch):
    """A word was coloured every two seconds, and the work was cut at eight rounds and begun again by the agent."""
    steps = [{"action": "press", "ref": f"e{n}"} for n in range(2, 9)]
    rig = Rig([plan(s) for s in steps[:5]] + [plan(steps[5], finish=True, say="Pressed them all.")], [did()] * 6)
    out = rig.run(max_rounds=2)
    assert (out.kind, out.rounds, len(rig.worked)) == ("done", 6, 6)

    # …as far as the ceiling, and no further.
    monkeypatch.setattr(mt, "EARNED_ROUNDS", 1)
    rig = Rig([plan(s) for s in steps], [did()] * 7)
    out = rig.run(max_rounds=2)
    assert (out.kind, out.why, out.rounds) == ("hand_over", "it needed more steps than a quick job", 3)

    # A round that changed nothing earns nothing.
    monkeypatch.setattr(mt, "EARNED_ROUNDS", 16)
    rig = Rig([plan(s) for s in steps], [did(), did(changed=False), did(changed=False)])
    out = rig.run(max_rounds=2)
    assert (out.kind, out.rounds) == ("hand_over", 3)


def test_the_agent_that_takes_over_part_way_is_told_to_see_how_far_it_got(monkeypatch):
    from captain_claw.tools import mac

    monkeypatch.setattr(mt, "EARNED_ROUNDS", 0)
    rig = Rig([plan(PRESS)] * 2, [did()] * 2)
    note = mt.hand_over_note(rig.run(max_rounds=1))
    assert mac.SEE_FIRST in note and mac.STAY_THERE in note


def test_a_part_is_said_to_be_one_and_work_that_repeats_isnt_anothers(monkeypatch):
    """Colouring every third word was handed back in a second, twice: “composing original text”, “word-level
    selection”. The agent then did it at four seconds a step and gave up half way."""
    for told in ("Never another's for being long or exact", "every third word", "three sentences", "open it"):
        assert told in mt.SYSTEM
    assert "going through many items, or" not in mt.SYSTEM
    assert "every third word" in mt.SORT["job"]["options"]["quick"] and "decided on" in mt.SORT["job"]["options"]["long"]

    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()])
    rig.run("Colour every third word blue", sort=False, part=True)
    assert mt.PART in rig.prompts[0][1]["content"]
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()])
    rig.run("Colour every third word blue")
    assert mt.PART not in rig.prompts[0][1]["content"]


def test_a_round_that_earned_the_next_brings_its_time(monkeypatch):
    class Slow(Rig):
        async def think(self, messages, tokens):
            await asyncio.sleep(0.15)
            return await super().think(messages, tokens)

    steps = [{"action": "press", "ref": f"e{n}"} for n in range(2, 9)]
    monkeypatch.setattr(mt, "EARNED_S", 0.0)
    out = Slow([plan(s) for s in steps], [did()] * 7).run(max_rounds=2, max_own_s=0.2)
    assert (out.kind, out.why) == ("hand_over", "it took too long") and out.rounds < 6

    monkeypatch.setattr(mt, "EARNED_S", 1_000.0)
    rig = Slow([plan(s) for s in steps[:5]] + [plan(steps[5], finish=True, say="Pressed them all.")], [did()] * 6)
    out = rig.run(max_rounds=2, max_own_s=0.2)
    assert (out.kind, out.rounds) == ("done", 6)


SHEET = "Excel — window “Book1” (in front)\n[e1] combo box “name box” = “A1”\n[e2] text area “Formula Bar. A,1”"


class Sheet(Rig):
    async def act(self, action: str, args: dict) -> dict:
        if action == "look":
            self.asked.append((action, args))
            return {"ok": True, "content": SHEET, "data": {"in_app": "Excel"}}
        return await super().act(action, args)


def test_a_cell_is_gone_to_by_its_firm_name_and_what_is_typed_there_is_never_typed_again():
    """A real run: one value was typed into one cell four times (a cell shows no change, which read as "it didn't
    work") and the part was given up; and a table landed a row low, because the Name Box already read A1."""
    typed = "Typed 6 characters into group “Content Area”. Its text didn't change, as far as the app shows."
    enter = [{"action": "set_text", "ref": "e1", "text": "A1"}, {"action": "keys", "keys": "return"},
             {"action": "type", "text": "800000"}, {"action": "keys", "keys": "return"}]
    done = went("Wrote 4 characters into combo box “name box”.", "Sent return to Excel.", typed, "Sent return to Excel.")
    rig = Sheet([plan(*enter), plan(*enter), plan(finish=True, say="A1 holds 800000.")], [done])
    out = rig.run("Put 800000 into A1")
    assert (out.kind, out.text, out.rounds) == ("done", "A1 holds 800000.", 3)
    # The Mac was asked once, and the name went as the one the box never already reads.
    assert len(rig.worked) == 1 and rig.worked[0][1]["steps"][0]["text"] == "$A$1"
    assert out.tally.acted == 4
    # After the first round the model is told what typing into a cell is…
    first = rig.prompts[1][-1]["content"]
    assert "3. Typed 6 characters into group “Content Area”." + mac_tool.CELLS_UNSEEN in first and "didn't change" not in first
    # …and when it gives the very same steps again, that nothing was run and how to check.
    again = rig.prompts[2][-1]["content"]
    assert again.startswith("Nothing of this was run: these are the very steps of an earlier round")
    assert "select the cell and use copied" in again
    assert "never type it again" in mt.SYSTEM

    # It is only a round that goes to a named place and types there. Typing the same again without one (a value
    # into the next cell down), other texts, and a round that didn't go through are run.
    down = [{"action": "type", "text": "0"}, {"action": "keys", "keys": "return"}]
    rig = Sheet([plan(*down), plan(*down, finish=True, say="Two zeros.")], [went("Typed.", "Sent."), went("Typed.", "Sent.")])
    assert rig.run("Two zeros, one under the other").kind == "done" and len(rig.worked) == 2
    other = [{**enter[0], "text": "A2"}, *enter[1:]]
    rig = Sheet([plan(*enter), plan(*other, finish=True, say="Both hold it.")], [done, done])
    assert rig.run("Put 800000 into A1 and A2").kind == "done"
    assert [w[1]["steps"][0]["text"] for w in rig.worked] == ["$A$1", "$A$2"]
    rig = Sheet([plan(*enter), plan(*enter, finish=True, say="A1 holds 800000.")],
                [no("not_found", "Stopped at step 1 of 4: Nothing there.", done=0), done])
    assert rig.run("Put 800000 into A1").kind == "done" and len(rig.worked) == 2


def test_cells_are_checked_by_copying_them_back_and_the_answer_waits_for_what_they_hold():
    """A real run: the table had landed, find said "nothing matches" (a sheet's cells aren't in the outline),
    and it was typed all over again. copied reads the cells; nothing is said about them before that is seen."""
    cells = "Word\tCount\nthe\t14\n"
    select = {"action": "set_text", "ref": "e1", "text": "A1:B2"}
    read = {"ok": True, "content": "All 5 steps done.", "data": {"in_app": "Excel", "done": 5, "steps": [
        {"ok": True, "say": "Wrote 5 characters into combo box “name box”."}, {"ok": True, "say": "Put 20 characters on the clipboard."},
        {"ok": True, "say": "Sent ⌘C to Excel."}, {"ok": True, "say": "The clipboard holds 18 characters.", "text": cells},
        {"ok": True, "say": "Sent escape to Excel."}]}}
    rig = Rig([plan(select, {"action": "copied"}, finish=True, say="The table is in."),
               plan(finish=True, say="The table is in A1:B2.")], [read])
    out = rig.run("Put the two rows into the sheet and check them")
    assert out.kind == "done" and out.text == "The table is in A1:B2." and out.rounds == 2
    # The Mac got the steps copied is made of: a marker, the copy, the read — and Escape, which Excel's playbook
    # asks for (its cells stay marked as copied, and a Return would paste them).
    assert [(s["action"], s.get("keys")) for s in rig.asked[2][1]["steps"]] == [
        ("set_text", None), ("clipboard", None), ("keys", "cmd+c"), ("clipboard", None), ("keys", "escape")]
    assert rig.asked[2][1]["steps"][1]["text"] == mac_ledger.NOT_COPIED
    # …and the model the cells themselves, as one step's answer, before it was let to finish.
    told = rig.prompts[1][-1]["content"]
    assert "2. Copied what is selected and read it: 18 characters (2 lines, 2 cells a line).\n" + cells in told
    assert "Put 20 characters" not in told and mac_ledger.NOT_COPIED not in told and "All 2 steps done." in told
    # Reading is no act: the record holds the one real act, and what was read — the reply about the cells rests on it.
    assert out.tally.acted == 1 and not any("nothing was copied" in line for line in out.tally.lines)
    assert out.tally.lines[-1] == "copied in Excel — read what is selected there (2 lines, 2 cells a line): Word Count the 14"
    assert "read what is selected there" in rig.checked[0]

    for words in ("- copied {}", "this one cell alone is selected", "“nothing matches” is no sign", "Never wait for cell text"):
        assert words.replace("“", '"').replace("”", '"') in mt.SYSTEM
    from captain_claw import mac_playbooks

    excel = mac_playbooks.asked_for("Excel").note()
    for words in ("Cells are never in look or find", "then copied gives them", "Used range: A1 to B6",
                  "so it alone is selected", "keys cmd+n"):
        assert words in excel, words
    assert mac_playbooks.asked_for("Excel").after_copied == "escape" and not mac_playbooks.asked_for("Numbers").after_copied
    assert "keys cmd+n" in mac_playbooks.asked_for("Word").note() and "then copied gives them" in mac_playbooks.asked_for("Numbers").note()


def test_a_part_gets_as_many_rounds_as_a_request_and_its_goal_says_what_not_which_keys():
    """Both parts of a real run ran out of five rounds: opening the app and getting to an empty document took
    three. And a goal that spelled out the keys had the cells typed one by one, one of them skipped."""
    from captain_claw.tools.mac import MacTool

    assert mt.PART_ROUNDS == mt.MAX_ROUNDS
    assert "never which keys to press" in mt.QUICK_HINT and "rows of data as rows" in mt.QUICK_HINT
    assert "not which keys to press" in MacTool.description


def test_a_part_with_no_app_named_starts_from_the_window_last_worked():
    rig = Rig([plan(PRESS, finish=True, say="Pressed.")], [did()])
    out = rig.run("Press the third tab", app="", last_worked=True)
    assert out.kind == "done" and rig.asked[1] == ("look", {"full": True}) and "[e2] button “Sheet3”" in rig.prompts[0][1]["content"]
    # A request of the person's own that names no app is not read from whatever is in front.
    rig = Rig([plan(finish=True, say="Which app?")])
    rig.run("Press the third tab", app="")
    assert [a for a, _ in rig.asked] == ["apps"]


def test_a_pc_known_beforehand_is_spoken_of_as_a_pc_from_the_first_line():
    """W4: Captain for Windows sends Turbo requests too. The deck knows the computer from its hello, so the status
    line, Jev's first question and the picture's description say PC from the start."""
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()], jev=[QUICK, {"done": 0.9, "true": 0.9}])
    assert rig.run(os_name="windows").kind == "done"
    assert rig.said[0] == "Looking at your PC" and rig.prompts[0][0]["content"] == mt.system_for("windows")
    sort = rig.questions[0][1]["job"]
    assert "their Windows PC" in sort["instructions"] and "their Windows PC" in sort["options"]["quick"]
    assert "Mac" not in json.dumps(sort) and "their Mac" in mt.SORT["job"]["instructions"]   # the Mac's are as they were
    assert "on a Windows PC" in mt.describe_for("windows") and "Mac" not in mt.describe_for("windows")
    assert mt.describe_for("mac") == mt.DESCRIBE and mt.describe_for("") == mt.DESCRIBE
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()])
    rig.run()
    assert rig.said[0] == "Looking at your Mac"


async def test_turbo_off_names_the_app_the_person_has(monkeypatch):
    monkeypatch.setattr(mt, "_WANTS", {})
    monkeypatch.setattr(mac_hands, "_pcs_only", lambda owner: owner == "pc-person")
    assert "Captain for Windows → Settings → Turbo" in (await mt.part_for("pc-person", "scout", "Press Sheet3"))["error"]
    assert "Captain for Mac → Settings → Turbo" in (await mt.part_for("alice", "scout", "Press Sheet3"))["error"]


async def test_the_quick_way_is_the_persons_switch(monkeypatch):
    async def never(*a, **kw):
        raise AssertionError("reached")
    monkeypatch.setattr(mt, "_WANTS", {})
    monkeypatch.setattr(mt, "run_clip", never)
    monkeypatch.setattr(mt, "_gated", _off)
    off = await mt.part_for("alice", "scout", "Press Sheet3")
    assert (off["ok"], off["code"]) == (False, "turbo_off") and "Do the steps yourself" in off["error"]
    mt.note_wants("alice", None)
    assert (await mt.part_for("alice", "scout", "Press Sheet3"))["code"] == "turbo_off"
    mt.note_wants("alice", {"jev": True, "pictures": "off"})
    assert (await mt.part_for("bob", "scout", "Press Sheet3"))["code"] == "turbo_off"          # each person's own
    assert (await mt.part_for("alice", "scout", "  "))["code"] == "bad_request"

    async def on(owner: str) -> bool:
        return True
    monkeypatch.setattr(mt, "_gated", on)
    assert (await mt.part_for("alice", "scout", "Press Sheet3"))["code"] == "gated"
    monkeypatch.setattr(mt, "_gated", _off)
    monkeypatch.setattr(mt, "_agent_at", lambda owner, slug: ("", 0))
    assert (await mt.part_for("alice", "scout", "Press Sheet3"))["code"] == "no_agent"


async def test_a_part_is_worked_as_the_agents_own_and_told_with_its_record(monkeypatch):
    seen: dict[str, Any] = {}
    counted: list[tuple] = []

    async def run_clip(request, **kw):
        seen.update(kw, request=request)
        out = _outcome()
        out.kind, out.text, out.rounds = "done", "Sheet3 is selected.", 1
        await kw["count"](321)
        return out

    async def count(user_id, slug, tokens):
        counted.append((user_id, slug, tokens))
    monkeypatch.setattr(mt, "_WANTS", {})
    monkeypatch.setattr(mt, "run_clip", run_clip)
    monkeypatch.setattr(mt, "_gated", _off)
    monkeypatch.setattr(mt, "_agent_at", lambda owner, slug: ("agent-host", 4242))
    monkeypatch.setattr(bc, "_agent_auth", lambda port: f"token-{port}")
    monkeypatch.setattr(bc, "_count_lens_tokens", count)
    mt.note_wants("alice", {"jev": True, "pictures": "send"})
    got = await mt.part_for("alice", "scout", "Press Sheet3 " + "x" * 3000, app="Excel", origin="browser:mac")
    assert (got["ok"], got["kind"], got["say"], got["rounds"]) == (True, "done", "Sheet3 is selected.", 1)
    assert got["tally"]["acted"] == 1 and "Sheet3" in got["tally"]["lines"][0] and got["tally"]["apps"] == ["Excel"]
    # The goal is the agent's own text: it never goes to Jev, whatever the person set for their own requests.
    assert (seen["part"], seen["jev"], seen["pictures"], seen["host"], seen["port"], seen["auth"]) == (True, False, "off", "agent-host", 4242, "token-4242")
    assert (seen["owner"], seen["slug"], seen["app"], seen["origin"]) == ("alice", "scout", "Excel", "browser:mac")
    assert len(seen["request"]) == mt.PART_GOAL_CHARS and counted == [("alice", "scout", 321)]


async def test_a_part_leaves_the_turn_open_and_the_next_request_untold(monkeypatch):
    """The agent's turn goes on after it: the Mac hears the end from the agent, and its chat from the call's answer."""
    asked, over = [], []

    async def act_for(owner, slug, body):
        asked.append(body.action)
        if body.action == "apps":
            return {"ok": True, "content": "Excel", "data": {"apps": [{"name": "Excel"}]}}
        if body.action == "look":
            return {"ok": True, "content": WINDOW, "data": {"in_app": "Excel"}}
        return did()

    async def turn_over_for(owner, slug):
        over.append((owner, slug))

    async def complete(host, port, auth, messages, tokens):
        return ("NO" if tokens < 100 else plan(PRESS, finish=True, say="Sheet3 is selected.")), 50

    async def no_jev(owner, slug):
        raise AssertionError("Jev asked for with jev off")
    monkeypatch.setattr(mac_hands, "act_for", act_for)
    monkeypatch.setattr(mac_hands, "turn_over_for", turn_over_for)
    monkeypatch.setattr(mt, "_complete", complete)
    monkeypatch.setattr(mt, "_jev_for", no_jev)
    monkeypatch.setattr(mt, "_gated", _off)
    monkeypatch.setattr(mt, "_RECENT", {})
    out = await mt.run_clip("Press Sheet3 in Excel", owner="alice", slug="scout", host="h", port=1, auth="", jev=False, part=True)
    assert (out.kind, out.text, out.tally.acted) == ("done", "Sheet3 is selected.", 1) and "press" in asked
    assert over == [] and mt.recent("alice", "scout") == []


# ── A window worked from its picture is never the quick way's ─────────


class Canvas(Rig):
    """The window in hand is a game or a canvas: the Mac says so with the look."""

    async def act(self, action: str, args: dict) -> dict:
        if action == "look":
            self.asked.append((action, args))
            return {"ok": True, "content": "Board — window “Board”\nThis window shares little of what it shows. Read from a picture of it:\n[t1] “Deal” at [500, 900]",
                    "data": {"in_app": "Board", "by_picture": True}}
        return await super().act(action, args)


def test_a_window_worked_from_its_picture_goes_to_the_full_agent_before_anything_is_done():
    rig = Canvas([plan(PRESS, finish=True, say="Done.")], [did()], apps=["Board"])
    out = rig.run("Play a round", app="Board")
    assert out.kind == "hand_over" and out.why == mt.BY_PICTURE_WHY
    assert not rig.worked and not rig.prompts          # no plan was asked for, nothing was pressed


def test_an_agent_given_a_picture_worked_window_is_not_told_to_try_the_quick_way_first():
    """Each turn in a game began with a refused call: the note that came with the request said "the quick way
    FIRST", and the quick way is not for such a window."""
    rig = Canvas([plan(PRESS, finish=True, say="Done.")], [did()], apps=["Board"])
    out = rig.run("Play a round", app="Board")
    notes = mt.notes_for_hand_over(["Earlier: a note.", mt.QUICK_HINT], out)
    assert mt.QUICK_HINT not in notes and notes[0] == "Earlier: a note." and notes[-1] == mt.PICTURE_NOTE
    assert "a step at a time" in mt.PICTURE_NOTE and "don't ask for it" in mt.PICTURE_NOTE


def test_given_over_for_another_reason_the_quick_way_is_still_offered():
    marked = {**did("Clicked “Deal”.")}
    rig = Rig([plan(PRESS), json.dumps({"hand_over": "it needs a letter written"})], [marked, did()])
    out = rig.run()
    assert out.kind == "hand_over" and out.why != mt.BY_PICTURE_WHY
    notes = mt.notes_for_hand_over([mt.QUICK_HINT], out)
    assert notes[0] == mt.QUICK_HINT and mt.PICTURE_NOTE not in notes
    assert len(notes) == (2 if mt.hand_over_note(out) else 1)


def test_a_window_that_turns_out_to_be_one_mid_way_is_handed_over_too():
    marked = {**did("Clicked “Deal”."), "data": {"in_app": "Board", "by_picture": True, "picture_changed": True}}
    rig = Rig([plan(PRESS), plan(PRESS, finish=True, say="Done.")], [marked, did()])
    out = rig.run()
    assert out.kind == "hand_over" and out.why == mt.BY_PICTURE_WHY and len(rig.worked) == 1


def test_what_the_person_adds_gives_the_request_over_before_the_next_round():
    """They added to the request while it was being worked: the full agent reads what they added."""
    rounds = {"n": 0}

    def added() -> bool:
        rounds["n"] += 1
        return rounds["n"] > 1

    rig = Rig([plan(PRESS), plan(PRESS, finish=True, say="Done.")], [did()])
    out = rig.run(added=added)
    assert (out.kind, out.why, out.rounds) == ("hand_over", mt.ADDED_WHY, 1) and rig.worked == [("press", {"ref": "e2"})]
    assert "the person added to the request" in mt.hand_over_note(out)
    # Nothing added: it goes on as ever.
    rig = Rig([plan(PRESS, finish=True, say="Done.")], [did()])
    assert rig.run(added=lambda: False).kind == "done"


def test_on_a_pc_the_quick_way_is_told_of_a_pc_and_its_keys():
    """D2: turbo's instructions say cmd for a Mac; working a PC (its apps answer says so) they say ctrl, and copied
    presses ctrl+c there."""
    class PcRig(Rig):
        async def act(self, action: str, args: dict) -> dict:
            got = await super().act(action, args)
            return {**got, "os": "windows", "mac": "Desk PC"} if action == "apps" else got

    copied = {"ok": True, "content": "All 3 steps done.", "data": {"in_app": "Excel", "done": 3, "steps": [
        {"ok": True, "say": "Put 20 characters on the clipboard."}, {"ok": True, "say": "Sent ctrl+c to Excel."},
        {"ok": True, "say": "The clipboard holds 4 characters.", "text": "a\tb\n"}]}}
    rig = PcRig([plan({"action": "copied"}), plan(finish=True, say="It holds a and b.")], [copied])
    rig.run("What is selected?")
    system = rig.prompts[0][0]["content"]
    assert system == mt.system_for("windows") and system.startswith("You work a person's Windows PC")
    assert "cmd+" not in system and '{keys: "ctrl+s"}' in system and system.count("keys ctrl+v") == 2
    assert next(args for action, args in rig.asked if action == "batch")["steps"][1]["keys"] == "ctrl+c"
    # A Mac's are as they were.
    assert mt.system_for("mac") == mt.SYSTEM and mt.system_for("") == mt.SYSTEM
