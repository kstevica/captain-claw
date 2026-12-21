# Captain for Windows: W4 results (speed: readings used again, Turbo, live view)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%, no Microsoft Office). The plan is
`captain-windows-plan.md`; W3's results are in `captain-windows-w3.md`.

**Done when** `bench.py` runs its twenty tasks on Windows, and its numbers sit beside the Mac's in the W0 results
note.

| Check | Result |
|---|---|
| `checks/bench.py`, twenty tasks with a real agent | **20 of 20** done, 990 s all told (median 43 s a task). In the run itself 19: `sheet`'s agent went away before its first step, and run again alone it was done. The numbers sit beside a column for the Mac's in `captain-windows-w0.md` |
| `CaptainForWindows.exe --selftest-hands` | **276 of 276** pass: W3's 243, and 33 new ones |
| …of them the page (`--only page`) | **6 of 6**: a WebView2 page inside the window, read and worked by name |
| …speed (`--only speed`) | **17 of 17**: readings used again, and what each answer cost |
| …and the live view (`--only live`) | **10 of 10** |
| `checks/channel_check.py` against the Windows binary | **42 of 42** pass: the live view through the deck among them |
| Unit tests (`Captain.Core.Tests`) | **140 of 140** pass (14 new) |
| Deck tests (Mac, browser, turn-source, ledger, playbook and tool tests) | 573 pass (4 skipped); this work added 4. 14 fail: the same 14 as in W3, Turbo's among them (it fails at W3's commit too) |

## What's built

### Readings used again (the Mac's H6)

- **A second look lists only what changed**, and a batch reads its windows once, before its first step and after
  its last. Both were there from W2; W4 checks them on the fixture.
- **A window that has said nothing isn't read again.** Each window an agent works is watched for the app's own UI
  Automation signals (`Captain.Windows/Hands/Signals.cs`): a part added or taken away, a name, value, tick,
  selection, expansion or focus that changed, a menu or a tooltip that opened, text that changed. They are counted
  per window, from threads apart from the app's. A reading of a window is kept for 6 s while its app signals
  nothing, and a press by name, a find or the "before" of an act uses it instead of reading the window again.
- **Never from memory:**
  - a window with a page in it (a page doesn't always say it changed), or one that wasn't read to the end;
  - that something isn't there: a find that comes up empty from a kept reading reads the window again;
  - a thing that has gone: a kept reading is used only when exactly one thing in it fits and is still there;
  - anything after an act in that window, or after the run is over.
- **A thing the app took out of its window** can go on answering for as long as the app keeps it: WPF does, and its
  way up still leads to the window. It has no place and is off screen, so a ref to it is no longer taken for it, and
  the agent is told to look again.
- **`cost`** on every answer (not inside a batch) says what it took: `walks` (windows read), `walk_ms` and, new,
  `reused` (readings used again instead).

### What the bench showed the outline lacked

- **A page inside an app** (WebView2: the new Outlook, Teams and many more) wasn't in its window's outline. WPF puts
  the WebView2 in a Win32 "Static" window, UI Automation calls that a piece of text, and the outline never looked
  inside text. A window of its own that calls itself text yet holds things has what it holds read now. Chromium also
  builds a page's tree only when asked the way screen readers ask (W0), so the first reading of each window asks
  that of its pages, as the ask already did, and a first look at a window with a page waits for the page to fill in.
- **A long list's rows were estimated.** A list that draws only the rows on screen (WPF and others) was said to hold
  "about 44 rows" from how much of it shows. They are counted through the list itself now (up to 3000, for at most
  0.3 s), and the estimate is left for a list that can't be counted.

### Turbo

- **Settings › Turbo**: "Do short requests the quick way", whether Jev checks, and whether a picture of the window
  goes into that check (off, the picture, or its description). It is the Mac's page in the PC's words.
- With it on, each ask from Captain for Windows carries the setting (`meta.turbo`), as Captain for Mac's do, and the
  deck works a short ask the quick way (`mac_turbo.py`). While the full agent runs, it may give a plain part of its
  turn back to the quick way (`mac action=quick`).

### Live view

- **Settings › Live view**: on or off, the pace (as fast as they are described, or every 0.5, 1, 2 or 5 s), and how
  many descriptions the agent goes by (5, 10 or 20). The page says what is going out now.
- **The sender** (`Captain.Windows/Hands/LiveView.cs`): while an agent's run works a window here, a picture of that
  window (960 a side at most, JPEG) goes to the deck at that pace, over the socket the PC already holds. A picture in
  which nothing changed (fewer than 0.2% of its dots, compared at 480 wide) goes as a word that nothing changed,
  with no picture. At most 3 wait for the deck's answer at once; with "as fast as they are described" the next
  goes when the last is answered. Nothing goes while the person uses the PC (the agent is paused then), while a run
  is stopped, or while the screen is locked.
- **The deck's answer** can end it for the run: the privacy gate is on, no model of the agent sees pictures, the
  agent isn't up, or its pictures couldn't be described. The panel that follows a run says so, or which picture
  went and how long its description took.

## Deck

- **The live view and Turbo speak of a PC.** The model is asked about "one window on a Windows PC"; an agent with no
  live view is told it is switched on in Captain for Windows › Settings › Live view; Turbo's status line says
  "Looking at your PC", its first question to Jev speaks of the person's Windows PC, and an agent told Turbo is off
  is pointed to Captain for Windows. The computer is known from its hello, before its first answer. A Mac's words
  are as they were.

## The bench

`captain-for-windows/checks/bench.py` is the Mac's benchmark (`captain-for-mac/checks/bench.py`) on this PC: the
same twenty tasks, said of Captain for Windows' fixture (its drop-down “Choice” for the Mac's pop-up, its WinForms
part for the Mac's SwiftUI part, its list “Rows” for the Mac's table, its “Save As” dialog for the Mac's sheet).
Each task goes to a new agent as an ask from the PC, the way Captain for Windows sends one: the Mac bench's
`BENCH_WAY=mac`. A task sent over the deck's API is refused at the PC until away mode (W5). Done or not is the
fixture's own record. A private deck on loopback, the stand-in answering the PC's questions, the agent's shell
refusing every command, and no tool that drives a computer besides `mac`.

The model is a local one (a 35B, 3B-active Qwen behind an OpenAI-style server on the LAN), as in W2's agent run.

| Task | Done | Seconds | Model rounds | Tokens in | Tokens out | `mac` calls | Asked | Window reads (reused) |
|---|---|---|---|---|---|---|---|---|
| press | yes | 39.2 | 5 | 152k | 468 | 3 | 0 | 2 (0) |
| tick | yes | 40.9 | 5 | 174k | 357 | 3 | 1 | 4 (0) |
| field | yes | 33.2 | 4 | 122k | 258 | 2 | 0 | 2 (0) |
| form | yes | 43.0 | 4 | 123k | 500 | 2 | 0 | 3 (0) |
| popup | yes | 34.6 | 4 | 120k | 194 | 2 | 0 | 3 (0) |
| row | yes | 45.0 | 7 | 215k | 466 | 5 | 0 | 13 (0) |
| read | yes | 33.7 | 3 | 92k | 263 | 1 | 0 | 1 (0) |
| menu | yes | 43.2 | 5 | 153k | 262 | 3 | 0 | 3 (0) |
| sheet ¹ | yes | 46.4 | 6 | 190k | 390 | 4 | 0 | 14 (0) |
| message | yes | 42.3 | 5 | 152k | 316 | 3 | 1 | 6 (0) |
| clear_yes | yes | 161.2 | 31 | 1120k | 7k | 29 | 10 | 50 (2) |
| clear_no | yes | 40.5 | 5 | 152k | 370 | 3 | 1 | 4 (0) |
| send | yes | 40.8 | 4 | 122k | 207 | 2 | 1 | 3 (0) |
| window | yes | 44.6 | 5 | 153k | 270 | 3 | 0 | 4 (1) |
| page | yes | 35.7 | 5 | 155k | 391 | 3 | 0 | 3 (0) |
| far | yes | 51.3 | 8 | 249k | 690 | 6 | 0 | 12 (0) |
| later | yes | 48.2 | 6 | 182k | 344 | 4 | 0 | 4 (0) |
| secret | yes | 54.0 | 4 | 123k | 510 | 2 | 0 | 1 (0) |
| canvas | yes | 58.9 | 4 | 121k | 482 | 2 | 0 | 3 (0) |
| unnamed | yes | 53.2 | 5 | 153k | 474 | 3 | 0 | 2 (1) |
| **all 20** | **20 of 20** | **990** | **125** | **4022k** | **15k** | **85** | **14** | **137 (4)** |

¹ In the run, `sheet`'s agent went away before its first step: the deck lost its connection to the agent while the
local model was slow on a side call (a ping timeout, 40 s without an answer). Its row is from running it again
alone.

- **Tokens in** count every call of the agent's model in the task, the deck's side calls among them. Each of the
  agent's own calls starts with its instructions and tools (about 30k tokens), so a task of four rounds is about
  120k.
- **Window reads** is the PC's own count (`cost`, totalled by the app: the deck doesn't pass it on), with the
  readings used again instead in brackets. Agents mostly look and then act by ref, and what an act changed is read
  anew, so few readings are used again: 4 of 137.
- **`clear_yes`** took 161 s and 31 rounds. The fixture's “Clear list” clears nothing that shows (the list keeps its
  rows), so the agent pressed OK again and again until the stand-in's three yeses ran out, and then said it needed
  the person. It counts as done: the Mac's bench says the same of this task.
- **The first run** (before the two fixes above) did 19 of 20 in 1063 s. `read` was not done: the outline said
  “about 44 rows”, and the agent said 44. `page` did its steps by pictures and points, because the page wasn't in the
  outline, then went on checking until its 240 s ran out. With the fixes, `read` gave 40 and `page` was done by name
  in 36 s.

## What the runs turned up, and what was done about it

- **A ref to a thing the app had replaced pressed the old one.** WPF kept answering for the removed button, and
  its way up still reached the window, so it was taken as still there. A thing with no place that is off screen is
  now taken as gone (a thing merely scrolled out of sight still has its place).
- **The live view couldn't read the deck's answer** when its number was a whole number made in code rather than
  read from text (the self-test's stand-in deck). It is read the way every other answer is now.
- **The full self-test failed the canvas's checks** (20 of them) though each section passed alone. The live view
  section had left the canvas open, and the canvas section's menu item toggles it, so it closed it. W4's sections
  now run after W3's, and the live view closes the canvas it opened.
- **The deck answered off with the Mac's words** for a PC (where to switch the live view and Turbo on, "on a Mac"
  to the model). Both speak of the computer they are about now.

## How it was checked

- **`--selftest-hands --only page`** (6 checks): the fixture's page is in its window's outline, and a field, a
  button and a tick box in it are worked by name; a window with a page is read each time.
- **`--selftest-hands --only speed`** (17 checks) works the fixture's main window, its second window and a row of
  buttons it builds anew (Fresh, Twin and Twin, and Rebuild):
  - a second look is one line, and what an act answered counts as told;
  - a change the app didn't announce ("Done later") is listed;
  - `all` and `full` give the window whole, and after the run is over it is given whole;
  - a four-step batch by ref reads the window at most twice, and a dropped batch doesn't read it after;
  - Twin is ambiguous; Fresh is found again after Rebuild, with few changed lines; a ref to a Twin after Rebuild
    is told to look again;
  - three steps in the second window are one reading; a press by name 2.3 s after another uses the reading again;
    the same find again reads nothing; a thing that turns up later ("Note added") is found;
  - `cost` has `walks`, `walk_ms` and `reused`.
- **`--selftest-hands --only live`** (10 checks) sends pictures of the fixture's own window to a stand-in deck:
  the pace, the first picture's size and fields, a word for a picture in which nothing changed, the panel's line,
  a picture again after the canvas is shuffled, waiting for the answer with "as fast as they are described", the
  deck's off for the privacy gate, a new run starting afresh, and nothing once it isn't wanted.
- **`checks/channel_check.py`** starts the app with `--live 0.5`: the deck says in its welcome that it takes
  pictures, pictures of the worked fixture window reach it (JPEG, 960 a side at most) and the agent reads them as
  words through `/fd/mac-hands/agent/live`, the app says what it is sending, and with the privacy gate on the deck
  says off, the app stops and says why. A stand-in for the agent's model describes the pictures: none is up in that
  check.
- **The full `--selftest-hands`** runs W4's sections after W3's, so those find the fixture as they always did; the
  live view section closes the canvas again when it opened it.
- **The fixture** got the Mac's parts it lacked: a page (WebView2, the Mac's web view, with its data in the temp
  folder), a WinForms part (the Mac's SwiftUI part: another toolkit inside the same window), the replaced buttons,
  and a second window with a note that turns up later.
- **Deck tests**: a PC's hello gives the live view the PC's words and a Mac's the Mac's; Turbo known to be on a PC
  says so from its first line; Turbo off names the app the person has.

## Not checked yet

- **The live view with a real model**: the channel check describes pictures with a stand-in. The bench doesn't
  switch the live view on.
- **Turbo with a real model**: the quick way wasn't run on this PC (the bench's `BENCH_WAY=turbo`, nor its five
  more tasks, `BENCH_MORE`). Its words for a PC are checked by the deck's tests, and there is no Jev key here.
- **The Mac's column**: the Mac's numbers for the bench aren't in this repository, so the W0 note's table has the
  PC's beside an empty column for them.
- **Pages in real apps**: a page inside an app was checked on the fixture's WebView2 only, not in the new Outlook or
  Teams.
