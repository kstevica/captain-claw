# Captain for Windows: W1 results (the ask)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%). The plan is
`captain-windows-plan.md`; W0's measurements are in `captain-windows-w0.md`.

**Done when** an ask from Notepad, Word and Edge reaches an agent with the right text and selection, and the panel
follows the run to its answer.

| App | Result |
|---|---|
| Notepad (Windows 11's, with tabs) | Yes: text and selection through UI Automation, the run followed to its answer, a follow-up |
| Edge | Yes: the page with its headings and address, a text area's selection, "Improve", the answer pasted back over the selection |
| Chrome | Yes: the page through UI Automation once woken, with its headings, address and selection |
| An app that doesn't share its text | Yes: read off the screen (OCR), the selection copied with Ctrl+C, the clipboard put back |
| Word | **Not checked: Word isn't installed on this PC.** Word's document has a text pattern, so it should read as Notepad does. Check it first on a PC with Office. |

## What's built

- **The tray app.** One copy at a time. A left click asks about the front window. The menu has Ask about the
  screen, Open Flight Deck, Settings… and Quit Captain. Not connected, it opens Settings at the Flight Deck page.
- **The hold key.** Right Ctrl alone for 3 s by default; Right Shift, or off. A ring by the pointer fills while
  the key is held, and any other key cancels it. The ring is left out of screenshots.
- **The capture**, with the Mac's limits:
  - the front window's text, what's on screen first (40,000 characters), then the rest (60,000 more);
  - the selection;
  - what's under the pointer, and the text near it;
  - a screenshot of the window or the screen (off by default);
  - OCR when an app shares too little text.
- **The panel**, as on the Mac:
  - the context as chips you can switch off, an eye to see what's sent, the task box and the deck's one-click
    actions;
  - the run followed step by step, then its answer;
  - a follow-up, Stop, Copy, Paste into <app>, Copy log, New topic and the agent menu.
- **Settings**: Flight Deck (address, pairing, the agent), Trigger, What it reads, General (text size, open at
  sign-in). Settings live in `%APPDATA%\Captain for Windows\settings.json`. The token is in Credential Manager,
  under `Captain for Windows/<deck address>`.
- **Pairing**, as the Mac's: the code shows in Settings, the person approves it in Flight Deck, and the app gets a
  token of its own.
- **Deck D1.**
  - Pairing, `/me` and the hands `hello` carry `os`; the hello also carries `machine`. The deck keeps the OS beside
    the version, in `browser-versions.json`.
  - Flight Deck lists the PC as Captain for Windows.
  - Its asks are `browser:windows` turns ("Captain for Windows" in `KIND_LABELS`), with the same effort as the
    Mac's.

## How it was checked

- **Unit tests:** 37, for `Captain.Core`. They cover the hold key's timing, the ask's meta and parts, the run log,
  the markdown, the settings and the screen text's layout.
- **`captain-for-windows/checks/w1_ask_check.py`:** 37 checks, all passing.
  - It starts the deck's clip routes with a database, a data folder and a home of their own, plus a stand-in agent
    that answers from the screen.md and selection.md it was sent.
  - The app pairs (the check approves the code as a person would), then asks from:
    - Notepad, with a follow-up;
    - Edge, with "Improve" and paste-back;
    - Chrome;
    - the fixture's "closed" window, whose text is drawn so UI Automation sees none.
  - Only the check's own windows are read and worked. It opens its own Notepad tab, an Edge and a Chrome with
    throwaway profiles, and the fixture. All of them are closed after; Notepad is closed only if it wasn't open
    before.
  - The person's clipboard is the same afterwards, and neither the copy nor the pasted answer is left in the
    clipboard's history (Win+V).
- **Deck tests:** 113 pass in the files D1 changed (`test_browser_clip.py`, `test_mac_hands.py`,
  `test_turn_source.py`). In the neighbouring Mac and browser tests, 295 pass and 2 fail. Both also fail on the
  commit this work starts from, so they predate it:
  - `test_mac_turbo.py::test_a_part_of_a_turn_isnt_sorted_first_and_has_its_own_limits`
  - `test_mac_voice.py::test_a_mac_that_hangs_up_is_not_listened_to_any_longer`

## How long the capture takes

From the last run of the check. Each ask there was a new app process, so every browser was woken first.

| Window | Text from | Total | Of which |
|---|---|---|---|
| Notepad | UI Automation | 77 ms | text 62 ms |
| Edge, first ask | UI Automation | 518 ms | waking its accessibility 463 ms |
| Chrome, first ask | UI Automation | 804 ms | waking 467 ms, then one more look for the page |
| The closed fixture | OCR | 249 ms | the Ctrl+C copy 146 ms, OCR 18 ms |

The tray app wakes a browser once per process, so later asks in the same browser skip the wake.

## Decisions

- **How it reads, as on the Mac.** Text, fields and headings are read; the titles of buttons, check boxes and
  tabs are not. The names of other tabs (other documents) are never read, and password fields never.
- **Web pages are read part by part**, so headings stay headings (`## `). The page's text pattern is used for the
  selection.
- **Chrome.** W0 found that Chrome's pages didn't appear through UI Automation. Once a browser is asked the way a
  screen reader asks (once per process), they do, as Edge's do. Chrome's take longer the first time, so the
  capture looks again for up to about 1.1 s before falling back to OCR. Captain for Chrome still reads pages better
  (the whole page and its parts), but the ask doesn't need it. This answers the plan's open question.
- **The copy fallback** (Ctrl+C) runs only when nothing in the window can report a selection and the window is in
  front.
  - The clipboard is put back with every format it had, marked so the clipboard's history doesn't keep the
    put-back.
  - If the history kept the copy itself, the app takes it out again: the newest item, with that text, from that
    moment.
  - In practice, putting the clipboard back right away leaves the history nothing to keep.
- **Paste back** leaves the answer on the clipboard, as the Mac does.
- **The hold key.** The Copilot key (Win+Shift+F23) isn't in W1. The key hook ignores injected keys, so the app's
  own Ctrl+C never counts as the person's key.
- **Looks.** Captain's own controls keep the Mac's purple. Windows' standard controls (tabs, lists, check boxes,
  menus) use WPF's Windows 11 theme, in light or dark as Windows is. They take the person's accent colour, as
  Windows' own settings do. Title bars follow the dark mode too.
- **Not in W1:** the floating button and voice, as the plan has them later.

## Found and fixed while checking

- The panel failed to open: a template was changed after it was in use.
- Edge's address bar has a text pattern, so it was read as a document. The address is now looked for first.
- Chrome's page comes through its accessibility bridge without the "Chrome" framework name that Edge's has. Its
  text was read, then thrown away for OCR. In a browser, a document is now its page.
- A Chrome woken for the first time needed more than 450 ms, hence the second look.
- Toolbar buttons and the names of other tabs were read; the Mac reads neither.
- Edge puts a zero-width space in its window title; titles are cleaned.
- Windows 11 has two Notepads. Started from a script, `notepad.exe` can start the classic one (no tabs). The
  check starts Windows 11's through its app alias, and handles both.
- In the check tool: a find across a whole Chromium page lands a few characters off inside a text area. The tool
  now selects in fields first.

## Needs a person at the PC

- **Holding the real key, and the ring.** A check can't hold it: the hook ignores injected keys, on purpose. The
  hold key's timing has unit tests, and the same trigger was driven from inside the app (`--selftest`).
- The tray icon's click and its menu.
- Word.
- Two displays at different scales (where the panel opens).
- Windows 10.
