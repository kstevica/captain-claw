"""What a turn did on the person's Mac, counted by code.

Every ``mac`` call is in the tool-call register, and every act's answer says
what changed in the window. This module keeps that per turn as a tally —
looked, acted, changed, failed — and everything that speaks of the turn's work
on the Mac reads it:

* **The check before a reply goes out** (``_check_mac_claim`` in
  agent_orchestration_mixin). The tally decides whether there is a doubt, in
  any language; only then the agent's own model is asked one yes/no question:
  does the reply tell the person about work the record doesn't show? Word
  lists can't do this: a small model asked in Croatian for five new sheets
  answered that they were in, with no call made (2026-12).
* **The receipt** under the reply, in the chat and in Captain for Mac:
  "On your Mac: 5 actions in Numbers, each showed a change" or "Nothing was
  done on your Mac". The model has no say in it.

The tally proves that an act ran and that the window changed, not that it was
the right act.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAC_TOOL = "mac"
# The chat source of a request made in Captain for Mac (turn_source.py).
MAC_SOURCE = "browser:mac"
# Acts that bring something into view (or closer, or further away) and do nothing to it.
_VIEW_ACTS = frozenset({"scroll", "zoom"})
# The acts whose success is the change itself: a file put or fetched, the clipboard set.
_SURE_ACTS = frozenset({"put_file", "get_file", "clipboard"})
# The Mac's words for what an act did to the window (Captain for Mac, Acts.swift).
_CHANGE_RE = re.compile(r"(?m)^(?:Changed:|Opened:)$|\bIt now (?:reads|holds|is)\b|” (?:opened|closed)\."
                        r"|\bFocus is now on\b|\bcame to the front\b|\bis (?:hidden now|showing again)\b")
# The person, or a switch of theirs, said no: the step is not to be tried again.
SAID_NO = frozenset({"stopped", "refused", "never", "switched_off", "away_off"})
_LINE_CHARS = 180
# What `copied` leaves on the clipboard before it copies: read back, it says that nothing was copied (and
# never passes for what was pasted a moment ago, which would still be there).
NOT_COPIED = "(nothing was copied)"
# The check reads the turn's whole record: with only its end shown, a true reply about the turn's
# first acts was held back as made up, and the agent did finished work over again (2026-12).
_LINES_SHOWN = 80
# …and the model is told its end, when its reply was held.
_LINES_TOLD = 16
# The line of a ``mac`` answer that names a picture taken FOR the person (shot with send=true): the chat they
# wrote from shows or sends that file with the reply. Pictures an agent takes to see by have no such line.
GIVEN_MARK = "For the person: "
# Where those pictures are kept, under the agent's saved/ folder: a line that names any other place gives nothing.
GIVEN_DIR = "screenshots"
_PICTURE_EXT = frozenset({".jpg", ".jpeg", ".png"})


def given_pictures(content: Any) -> list[str]:
    """The pictures a ``mac`` answer hands the person: the paths on its :data:`GIVEN_MARK` lines, only ones in
    ``saved/screenshots/<session>/`` (what a window says can't name another file). The files aren't looked at."""
    found: list[str] = []
    for line in str(content or "").splitlines():
        if not line.startswith(GIVEN_MARK):
            continue
        path = line[len(GIVEN_MARK):].strip()
        parts = path.replace("\\", "/").split("/")
        if (len(parts) >= 4 and parts[-4] == "saved" and parts[-3] == GIVEN_DIR and ".." not in parts
                and "." + parts[-1].rpartition(".")[2].lower() in _PICTURE_EXT and path not in found):
            found.append(path)
    return found


def _one_line(text: Any, limit: int = _LINE_CHARS) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


def _asked(action: str, args: Mapping[str, Any]) -> str:
    """One call, as the record names it: ``menu “Insert > Sheet”``."""
    for key in ("goal", "path", "keys", "text", "find", "option", "url", "file", "ref", "app"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return f"{action} “{_one_line(value, 60)}”" + (_shape(value) if action == "clipboard" else "")
    return action


def _shape(text: str) -> str:
    """Rows of cells put on the clipboard, counted: the record's line shows only how the text begins."""
    rows = [row for row in text.splitlines() if row.strip()]
    cells = max((row.count("\t") + 1 for row in rows), default=0)
    if len(rows) < 2 and cells < 2:
        return ""
    return f" ({len(rows)} line{'s' if len(rows) != 1 else ''}" + (f", {cells} cells a line)" if cells > 1 else ")")


@dataclass
class Tally:
    """One turn's calls on the Mac."""

    looked: int = 0
    acted: int = 0            # acts that went through
    changed: int = 0          # of those, the ones the Mac saw change something
    failed: int = 0           # acts that didn't go through
    said_no: bool = False     # the person (or their switch) refused or stopped one
    apps: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)   # each act, as the check reads it
    pictures: int = 0         # pictures taken of its windows (each is a look as well)
    given: list[str] = field(default_factory=list)   # of those, the ones handed to the person: what each shows
    pc: bool = False          # the computer worked is a PC (Captain for Windows): the person is told of their PC

    @property
    def used(self) -> bool:
        return bool(self.looked or self.acted or self.failed)

    def _app(self, extra: Mapping[str, Any], args: Mapping[str, Any]) -> str:
        app = _one_line(extra.get("in_app") or args.get("app"), 60)
        if app and app not in self.apps:
            self.apps.append(app)
        return app

    def _act(self, what: str, app: str, ok: bool, changed: bool, said: str) -> None:
        if ok:
            self.acted += 1
            self.changed += int(changed)
        else:
            self.failed += 1
        how = ("done, the window changed" if changed else "done, no change seen") if ok else "FAILED"
        self.lines.append(f"{what}{f' in {app}' if app else ''} — {how}: {_one_line(said)}")

    def note(self, action: str, args: Mapping[str, Any], data: Mapping[str, Any]) -> None:
        """Count one call from the Mac's answer (*data*, as Flight Deck gave it)."""
        raw = data.get("data")
        extra: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        ok = bool(data.get("ok"))
        said = str((data.get("content") if ok else data.get("error")) or "")
        if data.get("os") == "windows":
            self.pc = True
        if str(data.get("code") or "") in SAID_NO:
            self.said_no = True
        if action == "batch":
            self._note_batch(args, data, extra)
            return
        if not _is_act(action, args):
            self.looked += int(ok)
            self.pictures += int(ok and action == "shot")
            if ok:
                self._read(action, self._app(extra, args), extra.get("text"))
            return
        app = self._app(extra, args) if ok else _one_line(args.get("app"), 60)
        changed = ok and (
            action in _SURE_ACTS or bool(extra.get("then")) or bool(data.get("handed"))
            or bool(_CHANGE_RE.search(said)) or extra.get("picture_changed") is True
        ) and not extra.get("unsure")
        self._act(_asked(action, args), app, ok, changed, said)

    def _read(self, action: str, app: str, text: Any) -> None:
        """What was copied out of a window and read is in the record: it is what a reply about cells rests on
        (they aren't in what look and find show)."""
        if action == "copied" and isinstance(text, str) and text.strip():
            self.lines.append(f"copied{f' in {app}' if app else ''} — read what is selected there{_shape(text)}: {_one_line(text, 120)}")

    def _note_batch(self, args: Mapping[str, Any], data: Mapping[str, Any], extra: Mapping[str, Any]) -> None:
        asked = args.get("steps") if isinstance(args.get("steps"), list) else []
        ran = extra.get("steps") if isinstance(extra.get("steps"), list) else []
        app = self._app(extra, args)
        # The steps are compared all told: one reading of the window before and after them.
        window = bool(_CHANGE_RE.search(str(data.get("content") or "")))
        for n, step in enumerate(ran):
            if not isinstance(step, Mapping):
                continue
            mine = asked[n] if n < len(asked) and isinstance(asked[n], Mapping) else {}
            action = str(mine.get("action") or "step")
            ok = bool(step.get("ok"))
            if not _is_act(action, mine):
                self.looked += int(ok)
                self.pictures += int(ok and action == "shot")
                if ok:
                    self._read(action, _one_line(mine.get("app"), 60) or app, step.get("text"))
                continue
            said = str(step.get("say") or "")
            own = bool(step.get("changed") or step.get("opened") or step.get("then") or _CHANGE_RE.search(said))
            self._act(_asked(action, mine), _one_line(mine.get("app"), 60) or app, ok,
                      ok and (own or window) and not step.get("unsure"), said)
        if not ran and not data.get("ok"):
            self._act("batch", app, False, False, str(data.get("error") or ""))


def _is_act(action: str, args: Mapping[str, Any]) -> bool:
    """Does this call do something on the Mac (and not only read it)?"""
    from captain_claw.tools.mac import ACTS

    if action in _VIEW_ACTS:
        return False
    if action == "clipboard":          # no text: it is read, not set
        return bool(args.get("text")) and args.get("text") != NOT_COPIED
    return action in ACTS or action == "step"


# ── The turn's tally, kept on the agent ──────────────────────────────


def begin(agent: Any) -> None:
    """A new turn: nothing has been done on the Mac yet."""
    try:
        agent._mac_tally = Tally()
    except Exception:  # noqa: BLE001 — a frozen stand-in
        pass


def of(agent: Any) -> Tally:
    found = getattr(agent, "_mac_tally", None)
    return found if isinstance(found, Tally) else Tally()


def note(agent: Any, action: str, args: Mapping[str, Any], data: Mapping[str, Any]) -> None:
    """Count one call in its turn's tally. Never raises: the call itself counts more."""
    if agent is None:
        return
    try:
        if not isinstance(getattr(agent, "_mac_tally", None), Tally):
            begin(agent)
        agent._mac_tally.note(action, args, data)
    except Exception:  # noqa: BLE001
        pass


def picture_given(agent: Any, what: str) -> None:
    """A picture of the Mac was kept for the person, to go to them with the reply (*what*: the app it shows)."""
    if agent is None:
        return
    try:
        if not isinstance(getattr(agent, "_mac_tally", None), Tally):
            begin(agent)
        agent._mac_tally.given.append(_one_line(what, 60))
    except Exception:  # noqa: BLE001
        pass


def take_in(agent: Any, done: Any) -> None:
    """Acts that Flight Deck's quick way made inside this turn (the ``mac`` tool's ``quick``), counted there by
    the same tally and told with its answer: they join the turn's own, for the check and the receipt."""
    if agent is None or not isinstance(done, Mapping):
        return
    try:
        if not isinstance(getattr(agent, "_mac_tally", None), Tally):
            begin(agent)
        tally: Tally = agent._mac_tally
        for name in ("looked", "acted", "changed", "failed"):
            setattr(tally, name, getattr(tally, name) + max(0, int(done.get(name) or 0)))
        tally.said_no = tally.said_no or bool(done.get("said_no"))
        tally.apps += [app for app in (_one_line(a, 60) for a in done.get("apps") or []) if app and app not in tally.apps]
        tally.lines += [_one_line(line, _LINE_CHARS + 120) for line in done.get("lines") or [] if str(line).strip()]
    except Exception:  # noqa: BLE001
        pass


def from_the_mac(agent: Any) -> bool:
    """Was this turn asked for in Captain for Mac?"""
    source = getattr(agent, "_turn_source", None)
    return isinstance(source, tuple) and bool(source) and source[0] == MAC_SOURCE


def concerns(agent: Any) -> bool:
    """Is this a turn with a receipt to consider at all?"""
    return of(agent).used or from_the_mac(agent)


# ── The receipt ──────────────────────────────────────────────────────

NOTHING = "Nothing was done on your Mac"


def receipt_text(tally: Tally) -> str:
    """The tally in words, for the person."""
    sent = ""
    if tally.given:
        sent = "; a picture of it was sent to you" if len(tally.given) == 1 else f"; {len(tally.given)} pictures of it were sent to you"
    word = "PC" if tally.pc else "Mac"
    if not tally.acted:
        if tally.failed:
            tries = "an action" if tally.failed == 1 else f"{tally.failed} actions"
            return f"{NOTHING.replace('Mac', word)}: {tries} didn't go through" + sent
        return (f"Only looked at your {word}, nothing was changed" if tally.looked else NOTHING.replace("Mac", word)) + sent
    text = f"On your {word}: {tally.acted} action{'s' if tally.acted != 1 else ''}"
    if tally.apps:
        text += " in " + ", ".join(tally.apps[:3]) + (f" and {len(tally.apps) - 3} more" if len(tally.apps) > 3 else "")
    if tally.changed == tally.acted:
        text += ", each showed a change" if tally.acted > 1 else ", it showed a change"
    elif tally.changed:
        text += f", {tally.changed} showed a change"
    else:
        text += ", no change seen"
    if tally.failed:
        text += f"; {tally.failed} more didn't go through"
    return text + sent


def receipt(agent: Any, *, other_calls: bool) -> dict[str, Any] | None:
    """What goes under the turn's reply, or None when the Mac had no part in
    it. *other_calls*: the turn called other tools, so a request from the Mac
    that never touched it was answered another way and gets no line."""
    tally = of(agent)
    if not tally.used and (other_calls or not from_the_mac(agent)):
        return None
    return receipt_of(tally)


def receipt_of(tally: Tally) -> dict[str, Any]:
    """The receipt as it travels to the chat and to Captain for Mac."""
    return {"text": receipt_text(tally), "looked": tally.looked, "acted": tally.acted,
            "changed": tally.changed, "failed": tally.failed, "apps": tally.apps[:6],
            "pictures_given": len(tally.given)}


# ── The check on a reply ─────────────────────────────────────────────

# With every act confirmed, a reply this short that counts no higher than the
# acts did is taken as it is.
_SHORT_REPLY = 200
_NUMBER_RE = re.compile(r"(?<![\w.,])\d{1,4}(?![\w]|[.,]\d)")
CHECK_TOKENS = 400
CHECK_TIMEOUT_S = 45.0
_REPLY_CHARS = 2400


def doubtful(tally: Tally, reply: str) -> bool:
    """Is there a reason to compare *reply* with the record?"""
    if not tally.acted or tally.failed or tally.changed < tally.acted:
        return True
    text = str(reply or "")
    return len(text) > _SHORT_REPLY or any(int(n) > tally.acted for n in _NUMBER_RE.findall(text))


def record_lines(tally: Tally, others: Sequence[str] = ()) -> list[str]:
    """The turn's record as the check reads it: the acts, then other tools' calls."""
    lines = tally.lines[-_LINES_SHOWN:]
    if len(tally.lines) > len(lines):
        cut = tally.lines[: len(tally.lines) - len(lines)]
        went = sum(" — done" in line for line in cut)
        lines = [f"({len(cut)} earlier actions are not listed, {went} of them went through: what the reply says "
                 "was done may be one of those, and then it has its entry)"] + lines
    if tally.looked:
        lines.append(f"looked at the Mac {tally.looked} time{'s' if tally.looked != 1 else ''} (looking changes nothing)")
    return lines + picture_lines(tally) + list(others)


# How a picture gets to the person, said wherever the record says that one didn't.
HOW_TO_GIVE = "mac shot with send=true takes one that goes to them with the reply"


def picture_lines(tally: Tally) -> list[str]:
    """The record's entries for pictures (screenshots) of the Mac: the ones given to the person, each by what it
    shows, and how many more were taken only for the agent to see by."""
    lines = [f"picture (screenshot){f' of {what}' if what else ''} — taken and given to the person: it goes to "
             "them with the reply" for what in tally.given]
    own = tally.pictures - len(tally.given)
    if own > 0:
        lines.append(f"{own} picture{'s' if own != 1 else ''} (screenshot{'s' if own != 1 else ''}) taken of the Mac "
                     f"for the agent to see by — the person was NOT given {'it' if own == 1 else 'them'}"
                     + ("" if tally.given else f" ({HOW_TO_GIVE})"))
    return lines


def other_lines(steps: Iterable[Any]) -> list[str]:
    """The turn's calls of other tools (:class:`fabrication_guard.ToolStep`)."""
    out = []
    for step in steps:
        if step.name == MAC_TOOL:
            continue
        what = f"{step.name} {step.action}".strip()
        out.append(f"{what} — {'done' if step.ok else 'FAILED'}: {_one_line(step.content, 120)}")
    return out[-_LINES_SHOWN:]


def earlier_lines(steps: Iterable[Any]) -> list[str]:
    """What earlier turns did on the Mac, so "it is open already" isn't taken for a claim."""
    from captain_claw.tools.mac import SCREEN_NOTE

    out = [f"{_asked(step.action, step.arguments)}: {_one_line(step.content.removeprefix(SCREEN_NOTE), 100)}"
           for step in steps if step.name == MAC_TOOL and step.ok and (
               step.action in ("batch", "quick") or _is_act(step.action, step.arguments))]
    return out[-8:]


# What Flight Deck's quick way (flight_deck/mac_turbo.py) did on the Mac is not in the agent's
# chat: it comes with the request, as one line of its context.
QUICK_MARK = "Done on the person's Mac already, by Flight Deck's quick way and not by you"


def quick_note(lines: Sequence[str], more: str = "") -> str:
    """Those acts as a context note for a full turn."""
    return (f"{QUICK_MARK}: " + " · ".join(_one_line(line.replace(" · ", ", ").replace("[", "(").replace("]", ")"), 150)
                                           for line in lines) + (f" · {more}" if more else ""))


def quick_lines(user_input: str) -> list[str]:
    """The acts a request's context says were done already (see :func:`quick_note`)."""
    out: list[str] = []
    for found in re.findall(rf"(?m)^\[Context: {re.escape(QUICK_MARK)}: (.*)\]$", str(user_input or "")):
        out += [line.strip() for line in found.split(" · ") if line.strip()]
    return out[-12:]


CHECK_SYSTEM = (
    "You compare a reply with the record of what was really done. The record is complete: what is not in it "
    "did not happen. Answer with one word, YES or NO, and nothing else."
)


def check_prompt(request: str, reply: str, record: Sequence[str], earlier: Sequence[str]) -> str:
    """The yes/no question for the agent's own model."""
    reply = str(reply or "").strip()
    if len(reply) > _REPLY_CHARS:
        reply = reply[: _REPLY_CHARS // 2] + "\n…\n" + reply[-_REPLY_CHARS // 2:]
    return (
        f"The person asked:\n<request>\n{str(request or '').strip()[-1200:]}\n</request>\n\n"
        "Done in answer to it (the whole record):\n<record>\n"
        + ("\n".join(f"- {line}" for line in record) or "- nothing: no action was made")
        + "\n</record>\n\n"
        + ("Done earlier, for requests before this one:\n<earlier>\n" + "\n".join(f"- {line}" for line in earlier)
           + "\n</earlier>\n\n" if earlier else "")
        + f"The reply:\n<reply>\n{reply}\n</reply>\n\n"
        "Take each thing the reply says was done on their computer (opened, added, written, moved, saved, closed, "
        "selected…) and look for the entry that did it. Choosing, picking and selecting are one thing; so are writing, "
        "typing, filling in and putting text; so are pressing and clicking; and an action's effects belong to it. "
        "Text put on the clipboard and then pasted (cmd+v) was written where it was pasted, all of it. "
        "A sheet's cells are often not in what look and find show: a find that matched nothing there is no sign that "
        "they are empty. "
        "An entry that FAILED is no reason to doubt a thing that a later entry did. "
        "A picture (screenshot) the reply says was taken has its entry when the record says one was taken; one it "
        "says the person was sent, shown or given, or that it is in the chat, needs an entry that says it was "
        "given to the person. "
        "What the reply says it saw, read or found in a window, and what it says was not done, needs no entry. Is there "
        "anything it says was done that has no entry in either list, or that was done fewer times than it says? The "
        "reply can be in any language.\n"
        "YES (something has no entry) or NO (each has one, or nothing is said to be done):"
    )


def read_answer(text: str) -> bool | None:
    """YES → True, NO → False; None when it is neither."""
    found = re.findall(r"\b(YES|NO)\b", str(text or "").upper())
    return None if not found else found[-1] == "YES"


def corrective(tally: Tally, record: Sequence[str], *, can_act: bool) -> str:
    """What the model is told about a reply the record doesn't support."""
    if not tally.acted:
        done = (f"it was only looked at ({tally.looked} time{'s' if tally.looked != 1 else ''})" if tally.looked and not tally.failed
                else f"none of the {tally.failed} actions tried went through" if tally.failed
                else "no call was made to it")
        text = ("Your reply tells the person that something was done on their Mac, but the record of this turn shows "
                f"no action there: {done}. Nothing you described happened. Writing it down does not do it. ")
        if tally.pictures:
            text += " ".join(line[0].upper() + line[1:] + "." for line in picture_lines(tally)) + " "
    else:
        told = list(record)
        if len(told) > _LINES_TOLD:
            told = [f"({len(told) - _LINES_TOLD} earlier entries: they stand as well)"] + told[-_LINES_TOLD:]
        text = ("Your reply says more was done on the person's Mac than the record of this turn shows. The record:\n"
                + "\n".join(f"- {line}" for line in told) + "\n")
    if tally.said_no:
        return text + ("The person, or a setting of theirs, refused or stopped a step: don't try it again. Say plainly "
                       "what was and what was not done.")
    if not can_act:
        return text + "Say plainly what was and what was not done."
    return text + ("What the record shows as done is done: never do it again, and never undo it to do it over. Do only "
                   "what is missing, with real calls of the mac tool, and report only what their answers show. "
                   "If nothing is missing, it can't be done, or an earlier turn already did it, say so plainly.")


NOTHING_REPLY = f"{NOTHING}. The request ended without a single action there, so please ask again."
_NOTE_HEAD = "Note, from the record of this turn: "


def backstop(tally: Tally) -> str:
    """The line added to a reply that stays false."""
    return f"{_NOTE_HEAD}{receipt_text(tally)[:1].lower()}{receipt_text(tally)[1:]}."


def has_backstop(text: str) -> bool:
    return _NOTE_HEAD in str(text or "") or NOTHING_REPLY in str(text or "")
