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

    async def act(self, action: str, args: dict) -> dict:
        self.asked.append((action, args))
        if action == "apps":
            return {"ok": True, "content": "\n".join(self.apps), "data": {"apps": [{"name": a, "allowed": True} for a in self.apps]}}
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

    async def jev(self, state: dict, questions: dict) -> dict:
        self.questions.append((state, questions))
        answer = self.jev_says.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run(self, request: str = "Click the Sheet3 tab", **kw: Any) -> mt.Outcome:
        return asyncio.run(mt.work(request, act=self.act, think=self.think, jev=self.jev if self.jev_says is not None else None,
                                   emit=lambda kind, text, **k: self.said.append(text), **{"app": "Excel", **kw}))

    @property
    def worked(self) -> list[tuple[str, dict]]:
        return [a for a in self.asked if a[0] not in ("apps", "look")]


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
    rig = Rig([plan(PRESS, finish=True, say="Done."), plan(finish=True, say="Sheet3 is selected.")], [no("refused")],
              checks=["YES"])
    assert rig.run().text == "Nothing was done on your Mac: an action didn't go through."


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
    ([plan(PRESS)] * 6, [did()] * 6, "it needed more steps than a quick job"),
])
def test_what_gets_nowhere_is_handed_over(plans, acts, why):
    out = Rig(plans, acts).run()
    assert (out.kind, out.why) == ("hand_over", why)


def test_going_in_circles_is_handed_over():
    rig = Rig([plan(PRESS)] * 6, [did()] * 6, jev=[QUICK] + [{"on_track": 0.05}] * 5)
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
