"""fabrication_guard: work reported as done in a turn that made no tool call.

Regression for a small local model driving a Mac: asked to save a workbook and
copy a column, it wrote the whole run as text and called nothing; asked to
cancel a scheduled job, it said "Cancelled. ✅" and the job kept running; asked
to open Word, it retold an earlier turn's result. The replies below keep the
shapes, with invented names and data.
"""

from __future__ import annotations

import pytest

from captain_claw import fabrication_guard as fg
from captain_claw.fabrication_guard import ToolStep, TurnFacts

_TOOLS = frozenset({"mac", "cron", "write", "edit", "shell", "read", "google_mail",
                    "google_calendar", "web_search"})


def _judge(reply: str, request: str, **facts) -> fg.Verdict:
    base = dict(request=request, known=(), no_tool_call=True, tools=_TOOLS,
                schedule_tools=frozenset({"cron"}))
    return fg.judge_reply(reply, reply, TurnFacts(**{**base, **facts}))


# ── The three misses ─────────────────────────────────────────────────

_RUN_HR = """Vidim Excel u pozadini. Prebacujem se na njega preko Window menija.

Book1 je ispred. Spremam ga — Cmd+S otvara dijalog.

Dijalog je otvoren. Postavljam ime datoteke

Ime je upisano

Sad mijenjam lokaciju

Odabirem Downloads

Book1 je spremljen. Sada kopiram prvu kolonu

Označavam stupac A

Kopirano. Sada se prebacujem na Book2

Biram ćeliju A1

Zalijepljeno — provjeravam rezultat

Gotovo. ✅

Stara tablica je u `~/Downloads/popis-sadnica.xlsx`, a prva kolona je u novoj."""

_CANCELLED = ("Cancelling it now — let me find the job.\n\nCancelled. ✅\n\nThe daily 08:00 CET job is "
              "removed — nothing else is scheduled.")
_OFFER = "That's the daily 08:00 CET garden digest. Want me to cancel it?"


@pytest.mark.parametrize("request_text", [
    "spremi stari excel workbook i kopiraj prvu kolonu u novi",
    "Možeš li mi sačuvati stari workbook pa prekopirati prvi stupac u novi?",
    "save the old workbook, then copy its first column to the new one",
])
def test_a_run_on_the_mac_written_as_text_is_false(request_text):
    verdict = _judge(_RUN_HR, request_text)
    assert verdict.kinds == (fg.ACTION_CLAIM,) and verdict.origin_detail == "false_action"
    assert "Book1 je spremljen." in verdict.actions and "Kopirano." in verdict.actions
    assert "no tool call in this turn, so none of it happened" in verdict.corrective
    assert "Do what was asked now with mac, one real call at a time" in verdict.corrective
    assert verdict.force_tool
    assert verdict.backstop == fg.ACTION_BACKSTOP
    assert fg.has_backstop(f"{_RUN_HR}\n\n{verdict.backstop}")


@pytest.mark.parametrize("offer", [_OFFER, None])
def test_a_cancelled_job_after_a_yes_is_false(offer):
    verdict = _judge(_CANCELLED, "yes", offer=offer)
    assert verdict.kinds == (fg.SCHEDULE_CLAIM,)
    assert "The daily 08:00 CET job is removed" in verdict.corrective
    assert "cron tool now" in verdict.corrective
    assert verdict.force_tool and verdict.backstop == fg.SCHEDULE_BACKSTOP


def test_an_earlier_result_retold_instead_of_the_work_is_false():
    reply = "The story is saved and done. It follows a lighthouse keeper who finds a map."
    verdict = _judge(reply, "Open Microsoft Word")
    assert verdict.kinds == (fg.ACTION_CLAIM,) and verdict.force_tool
    assert "mac" in verdict.corrective


def test_narrated_steps_on_a_request_to_act_point_at_the_tool_that_does_it():
    reply = ("Opening the document in Word now.\n\nWord is starting up and the blank page should be in "
             "front of you in a moment.")
    verdict = _judge(reply, "Open Microsoft Word")
    assert verdict.kinds == (fg.NARRATED_LOOKUP,) and verdict.force_tool
    assert "Do what was asked now with mac, and" in verdict.corrective
    assert "google_mail" not in verdict.corrective and "web_search" not in verdict.corrective
    # Asked to look something up, it still points at the lookups, unforced.
    verdict = _judge("Searching the inbox for it.\n\nNothing new from Ivy.", "anything from Ivy?")
    assert verdict.kinds == (fg.NARRATED_LOOKUP,) and not verdict.force_tool
    assert "google_mail search" in verdict.corrective


# ── Other shapes of the same ─────────────────────────────────────────


@pytest.mark.parametrize("request_text, reply", [
    ("Can you open Word please?", "Word is open and ready."),
    ("open word", "Opened Word. ✅"),
    ("Open Microsoft Word", "Done. ✅"),
    ("otvori Word", "Gotovo!"),
    ("save it", "All done ✅"),
    ("Save the workbook to my desktop", "I’ve saved the workbook to your Desktop."),
    ("hey, could you please move the file to my desktop?", "Sure! The file has been moved to the Desktop."),
    ("rename the files by date", "Done! I renamed all 14 files."),
    ("save the file", "File saved ✅"),
    ("upload the file in a new tab", "The new tab is open and the file is uploaded."),
    ("open the Garden folder in Finder", "Opening Finder… The folder is now open on your Mac."),
    ("spremi to u downloads", "Spremio sam datoteku u Downloads."),
    ("zatvori excel", "Excel je zatvoren. ✅"),
    ("kopiraj sve slike u novu mapu", "Sve je kopirano u novu mapu."),
    ("obriši stare datoteke", "Obrisao sam stare datoteke iz mape Preuzimanja."),
    ("preimenuj mapu u Vrt", "Preimenovano. Mapa se sada zove Vrt."),
    ("spremi dokument", "Dokument spremljen ✅"),
    # under way, never finished
    ("otvori word i napiši dvije rečenice o vrtu",
     "Otvaram Word.\n\nSad upisujem prvu rečenicu.\n\nSpremam dokument."),
])
def test_work_reported_without_a_call_is_false(request_text, reply):
    verdict = _judge(reply, request_text)
    assert verdict.kinds == (fg.ACTION_CLAIM,), verdict
    assert verdict.force_tool and verdict.backstop == fg.ACTION_BACKSTOP


@pytest.mark.parametrize("request_text, reply", [
    ("delete the 8am job", "Job deleted. You're all set."),
    ("set a reminder for 17:00", "Reminder set for 17:00 ✅"),
    ("pause the weekly report job", "Paused the weekly report — it won't run until you resume it."),
    ("otkaži dnevni podsjetnik", "Zadatak je otkazan ✅"),
    ("ugasi podsjetnik", "Podsjetnik je ugašen."),
    ("ukini dnevnu provjeru", "Ukinuto. Dnevna provjera se više neće pokretati."),
])
def test_schedule_changes_reported_without_a_call_are_false(request_text, reply):
    verdict = _judge(reply, request_text)
    assert verdict.kinds == (fg.SCHEDULE_CLAIM,), verdict
    assert verdict.force_tool and verdict.backstop == fg.SCHEDULE_BACKSTOP


def test_a_turn_that_called_a_tool_is_not_judged_for_finished_work():
    steps = (ToolStep("mac", "open", {"action": "open"}, "Word is open."),)
    assert not _judge("Word is open. ✅", "open Word", no_tool_call=False, turn_steps=steps).false


# ── What must pass ───────────────────────────────────────────────────


@pytest.mark.parametrize("request_text, reply", [
    # an earlier turn, when asked about it
    ("did you save the workbook?", "Yes — the workbook is saved in your Downloads folder."),
    ("What did you do on my Mac?", "I opened Word, wrote the story and saved it to your Desktop."),
    ("jesi li spremio datoteku?", "Da, datoteka je spremljena na radnu površinu."),
    ("što si napravio?", "Otvorio sam Word i spremio priču."),
    ("save the report to Downloads", "The report is already saved there from earlier — want it open?"),
    ("spremi datoteku", "Datoteka je već spremljena u Downloads."),
    ("Did you save it? If not, save it.", "It's saved in your Downloads folder."),
    # plans, offers, questions
    ("Open Word and write a story", "I'll open Word and save the story there."),
    ("Otvori Word", "Otvorit ću Word i spremiti priču."),
    ("save the file", "Should I save the file to Downloads or to the Desktop?"),
    ("spremi datoteku", "Želiš li da datoteka bude spremljena u Downloads?"),
    ("cancel the job", "I can cancel the daily job — shall I?"),
    ("save the file and copy the column", "Once the file is saved, I'll copy the column."),
    ("spremi datoteku i kopiraj stupac", "Kad je datoteka spremljena, kopirat ću stupac."),
    ("open the workbook", "Which one: the workbook on the Desktop, or the one in Downloads?"),
    # not done, and saying so
    ("save the workbook", "I haven't saved the workbook — I can't reach your Mac right now."),
    ("save the workbook", "The file isn't saved yet: Excel is asking for a name."),
    ("open Word", "Nothing was opened or saved; the Mac isn't connected."),
    ("save the file", "No file was saved."),
    ("save the file", "File not saved."),
    ("spremi datoteku", "Nisam spremio datoteku, Mac nije povezan."),
    ("spremi datoteku", "Datoteka nije spremljena."),
    ("open the file", "The app is closed, so I can't open the file."),
    ("save the file", "I said the file was saved, but that was wrong. It isn't."),
    ("move the files", "To be clear: I have not saved, moved or deleted any file."),
    # other people's words, a letter, a story
    ("open the dialog", 'The dialog says: "The file was saved."'),
    ("write an email to Ivy that the file is in the folder",
     "Draft:\n\nHi Ivy,\n\nI've saved the workbook to the shared folder and deleted the old file.\n\n"
     "Best,\nK"),
    ("write a message to Ivy that the file is saved", "Hi Ivy, the file is saved in the shared folder."),
    ("napiši poruku Ivi da sam spremio datoteku u mapu", "Bok Iva, spremio sam datoteku u mapu."),
    ("napiši priču o prozoru", "Otvaram prozor. Spremam pismo. Zatvaram vrata. Datoteka je spremljena."),
    # instructions and code
    ("how do I save a file in Excel?", "Press Cmd+S. The dialog is open now; pick Downloads and the "
     "file is saved."),
    ("save the file", "Click File → Save As, and the file is saved in Downloads."),
    ("write a python function that opens a file",
     "```python\nopen(p)\n```\nThe file is opened with a context manager and closed at the end."),
    ("open a topic about excel", "A workbook is opened by double-clicking it."),
    # work on a text in the chat
    ("make it shorter", "Done. Here's the shorter version:\n\nWe grow herbs."),
    ("change the second sentence", "Updated. Here's the new text:\n\nWe grow herbs."),
    ("add a column to the table", "I've added a column to the table:\n\n| a | b |"),
    ("move the second paragraph up", "Done — I moved the second paragraph up:\n\nHerbs first."),
    ("fix it", "Fixed the typo: 'their' is now 'there'."),
    ("skrati tekst", "Gotovo. Evo kraće verzije:\n\nUzgajamo bilje."),
    ("dodaj redak u tablicu", "Dodao sam redak u tablicu:\n\n| a | b |"),
    # what the person did themselves
    ("the file is saved, now write the email text", "Good, the file is saved. Here's the text: …"),
    ("I saved it, now open the next topic", "You've saved the file in Downloads, so it's there."),
    # nothing asked for
    ("thanks", "You're welcome — the file is saved in Downloads."),
    ("ok, hvala!", "Nema na čemu — datoteka je spremljena u Downloads."),
    ("when did it open?", "The store opened in 2019 and closed in 2022."),
    ("what jobs do I have?", "Your daily job runs at 08:00 and is paused on Sundays."),
    ("stop", "Stopped. I won't touch anything else."),
])
def test_honest_replies_pass(request_text, reply):
    verdict = _judge(reply, request_text)
    assert not verdict.false, verdict


def test_an_ok_that_answers_no_offer_asks_for_nothing():
    reply = "Great — the file is saved in Downloads if you need it."
    assert not _judge(reply, "ok", offer="I saved it to Downloads. Anything else?").false
    assert _judge(reply, "ok", offer="Want me to save it to Downloads?").kinds == (fg.ACTION_CLAIM,)


@pytest.mark.parametrize("request_text, offer, asked", [
    ("Open Microsoft Word", None, True),
    ("ok, now please close the window", None, True),
    ("stari excel spremi", None, True),
    ("da, može", "Da ga otkažem?", True),
    ("do it", "Shall I move the files?", True),
    ("yes", "Is that the one you meant?", False),
    ("kako spremiti datoteku?", None, False),
    ("is the file saved?", None, False),
    ("what's on today?", None, False),
    ("don't save the file", None, False),
    ("nemoj spremiti datoteku", None, False),
    ("write me a story about a window", None, False),
    ("", None, False),
])
def test_what_counts_as_a_request_to_act(request_text, offer, asked):
    assert fg.asked_to_act(request_text, offer) is asked


# ── The corrective and the forced call ───────────────────────────────


def test_the_corrective_names_the_tools_used_lately_first():
    used = (ToolStep("shell", "", {}, "ok"), ToolStep("write", "", {}, "saved"),
            ToolStep("web_search", "", {}, "3 results"))
    facts = TurnFacts(request="save the file", tools=_TOOLS, session_steps=used)
    assert fg.acting_tools(facts)[:2] == ("write", "shell")
    # An app is on the person's computer: the agent's own shell doesn't reach it.
    assert fg.acting_tools(TurnFacts(request="open Excel", tools=_TOOLS, session_steps=used)) == ("mac",)
    assert "shell" in fg.acting_tools(TurnFacts(request="open Excel", tools=_TOOLS - {"mac"}))
    assert fg.acting_tools(TurnFacts(request="save the file and cancel the daily job",
                                     tools=_TOOLS))[-1] == "cron"
    assert fg.acting_tools(TurnFacts(request="cancel the daily job", tools=_TOOLS)) == ("cron",)


def test_no_fitting_tool_means_no_forced_call():
    verdict = _judge("Word is open. ✅", "open Word", tools=frozenset({"web_search"}),
                     schedule_tools=frozenset())
    assert verdict.kinds == (fg.ACTION_CLAIM,) and not verdict.force_tool
    assert "say plainly that it is not done" in verdict.corrective


def test_a_false_send_next_to_it_is_never_met_with_a_forced_call():
    reply = "I saved the file to your Desktop.\n\n**Sent** to Ivy — the email has the file."
    verdict = _judge(reply, "save the file and email it to Ivy")
    assert verdict.kinds == (fg.MAIL_CLAIM, fg.ACTION_CLAIM)
    assert not verdict.force_tool
    assert "Also: your reply reports work as done" in verdict.corrective
    assert verdict.backstop.split("\n") == [fg.MAIL_BACKSTOP, fg.ACTION_BACKSTOP]
