# Captain for Windows: W5 results (voice, recordings, away mode)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%, no Microsoft Office). The plan is
`captain-windows-plan.md`; W4's results are in `captain-windows-w4.md`.

**Done when** `--selftest-voice`, `--selftest-record` and `--selftest-away` pass, and `voice_check.py`,
`record_check.py` and `away_check.py` pass against the deck.

| Check | Result |
|---|---|
| `CaptainForWindows.exe --selftest-voice` | **88 of 88** pass (no sound: everything at volume 0, no microphone) |
| `CaptainForWindows.exe --selftest-record` | **58 of 58** pass (61 of 61 with `--out` and `--pictures`, which add the recording written out and its pictures) |
| `CaptainForWindows.exe --selftest-away` | **61 of 61** pass |
| `checks/voice_check.py` against the deck | **9 of 9** pass: three runs of the voice self-test (no key: Windows' voice; a key: the deck's streamed voice; a deck from before the streamed voice), 92 checks in the run with a key |
| `checks/record_check.py` against the deck, with a real agent | **Done again**: the seven recorded steps in a fresh test window, in 59 s, 8 model rounds, 6 `mac` calls; the PC still asked before the recorded “Send” |
| `checks/away_check.py` against the deck | **24 of 24** pass |
| `CaptainForWindows.exe --selftest-hands` | **276 of 276** pass, as in W4: recording and away mode left the hands as they were |
| `checks/channel_check.py` | **42 of 42** pass, as in W4; the check now ends by itself (see below) |
| Unit tests (`Captain.Core.Tests`) | **174 of 174** pass (34 new: 13 for the voice, 21 for recordings) |
| Deck tests (`test_mac_hands`, `test_mac_away`, `test_mac_voice`, `test_mac_recordings`, `test_browser_recordings`, `test_browser_clip`) | **147 of 147** pass; this work added 3, and fixed `test_mac_voice`'s stand-in (see below) |

## What's built

### Voice (the Mac's H7d)

- **Saying a task.** The panel has a microphone button, and the held key can start listening. The microphone is
  Windows' wave input (one channel at 16 kHz, a tenth of a second at a time), open only while the person is heard.
  The sound goes to the person's Flight Deck, which turns it into text with its Soniox connection
  (`mac_voice.py`): the PC holds no key. The words go into the task box as they come; a pause ends it.
- **Captain has no speech recognition of its own.** Windows' own recognizer can't take sound that was already
  recorded (it opens the microphone itself), so where the deck can't listen (not connected, no key, an older deck)
  the person is told so, and pointed to Windows' voice typing (Win+H), which types into the task box like any
  keyboard. This settles the plan's open question.
- **Hearing how it went.** While the agent works on a task asked by voice, Captain says what it is doing (the
  agent's own words between its steps); at the end, or when it waits for an answer on the PC, one short sentence,
  two at most. The voice is the deck's (Soniox, played while it is still being made); where the deck has none, or
  doesn't answer in time, it is Windows' own (`Windows.Media.SpeechSynthesis`). One line at a time: a new one takes
  the place of the one being said.
- **Esc and speaking stop it.** Esc is watched by a keyboard hook that is on only while a line is being said, and
  only Esc going down is looked at (requirement 3: no other key is kept or passed on). In headphones Captain listens
  while it talks, and stops when the person speaks; what comes back through the microphone is told apart from the
  person's own words (`BargeIn.cs`). Through speakers it doesn't listen over itself: the microphone would hear
  Captain. Nothing is said on a locked PC.
- **Settings › Voice**: when Captain listens for the task (off, when the key is held or the mic clicked, or
  whenever Captain opens), whether it sends when the person stops talking, the language; when it speaks (never,
  when asked by voice, always), whether it also says what the agent is doing, whose voice (Flight Deck's when it
  has one, or this PC's), whether it stops talking when the person speaks (with headphones only), and Try it.

### Recordings (the Mac's H7a)

- **Show it once.** "Record what I do" (the tray's menu, or Settings › Recordings) notes what the person does in
  their apps as steps an agent can follow with its `mac` tool: an app brought up, a press, a tick, what a field read
  when they left it, a choice in a drop-down, a menu command, a shortcut. Each step names what it was done to the
  way the window's outline names it (its kind, its name, what it sits in), so an agent finds it again by name, not
  by place (`Captain.Windows/Hands/Recorder.cs`).
- **The hooks** (`RecordHooks.cs`): low-level mouse and keyboard hooks and the foreground's changes, on a thread of
  their own, on only between Record and Stop. A hook only queues what happened; a worker on an MTA thread reads the
  windows. Captain's own input carries its mark and is never taken for the person's, and nothing done in Captain's
  own windows is noted.
- **Requirement 3, checked.** A keyboard hook sees every key, a password's too. A key that types a character is
  passed on only as "something was typed", never as that character (`RecKey.Reduce`). While the keyboard is in a
  secret field — Windows says so (IsPassword, or a classic edit box with ES_PASSWORD), it was secret at any moment of
  this recording, or its name says so (password, PIN, code, API key, lozinka…) — the hook passes on nothing of the
  key but that one was pressed, Enter and Ctrl+V included. Such a field becomes a step that says only that a secret
  was typed; when the recording runs, the agent stops there and asks the person to type it. What a secret field
  holds is never read.
- **Never noted**: keystrokes; anything in a password manager, in Settings or Windows' own prompts, or in Captain
  (left out, and counted, so the review says "2 things you did in KeePassXC"); what an app that runs commands shows
  (typing there becomes a step for the person to write); anything before Record or after Stop.
- **While recording** a strip at the top of the screen says how many steps there are and the last one in words,
  with Stop. It never takes the keyboard.
- **After Stop** the person looks the steps over before anything leaves the PC: remove one, move it, add an
  instruction to one, write a step in their own words (a click where nothing has a name is one, with what the
  recorder saw as a hint that is never sent), and say whether a value is the same every time, asked before the run,
  asked at that step, or the agent's to decide. Then a name, and Save: the steps go to the deck
  (`/fd/clip/recordings`, `where: "mac"`, `os: "windows"`).
- **Settings › Recordings** lists the PC's recordings on the deck. **Run…** asks which agent, the values the
  recording asks for before it starts, and what is different this time; the panel then follows the run like an
  ask's. **Delete** removes it and its runs' history.

### Away mode (the Mac's H7b)

- **Settings › Away mode** and the tray's menu: off until the person turns it on, for 1, 4, 8 or 24 hours or until
  they turn it off; it turns itself off after that, and goes off with "Agents can use this PC".
- With it on, a task sent from the phone or run on a schedule can use the PC, and each question the PC asks also
  goes to the person's Flight Deck (and their phone). The first answer counts, here or there. From away an app is
  "Only now" or "Not now", and a step that can't be taken back "Allow this once" or "Don't"; "Always" and "Never"
  are said at the PC. An answer that comes late is kept for ten minutes and used once, by the same step on the same
  window (`Captain.Core/Hands/Away.cs`).
- Apps that run commands, and files that run when opened, are never used for a task that didn't start at the PC,
  and their questions never leave it. Flight Deck can turn away mode off, never on.
- **Keeping the display on** (when the person asks for it): a power request with a reason (`AwayPower.cs`), so the
  PC doesn't lock when its display would go off. A screen saver that asks for sign-in still locks it.

## Deck

- **A PC's recordings are a PC's.** A recording saved by Captain for Windows is marked `os: "windows"`; the PC's
  list (`?where=mac&os=windows`) holds only its own, and a Mac's list only a Mac's. A recording can't change
  computers when it is saved again. Its run comes from the PC (`browser:windows`), and the agent's turn speaks of
  the PC: "▶️ Do this on my PC", and, where agents can't use it, where the switch is in Captain for Windows. The
  follow-up after a recording's run says "on my PC" too.
- **Away mode speaks of the computer it is on**: "Your PC (…) asks while you're away", "“Always” and “Never” are said
  at the PC". A turn from the phone with away mode off on a PC is told where the person turns it on; a PC whose app
  is older than away mode is told it has to be updated.
- **The voice's refusals** don't say "Mac" to a PC: "This computer isn't connected to Flight Deck."
- `captain-for-mac/checks/voice_check.py` builds its "deck from before the streamed voice" the way FastAPI 0.168
  needs (see below); it wasn't run here (no Mac).

## What the runs turned up, and what was done about it

- **The old deck in the voice check still streamed.** FastAPI 0.168 includes routers lazily, so taking routes out of
  the app after including them took nothing out. The old deck is built from a copy of the routes now, in both the
  PC's check and the Mac's.
- **A deck voice test failed under websockets 17** (it fails at W4's commit too): a client cancelled inside its
  connection closes with 1011 now, and the test's stand-in took that as an error. The stand-in takes a closed
  connection as the other side gone.
- **Opening the test window's menu through UI Automation brought that window to the front**, with the keyboard in
  its menu. The recorder then took the next keys as steering the menu, which is right for a person's keys. The
  self-test puts the person's window back in front after each menu it opens.
- **A closed WPF drop-down shows no items**, so a recorded choice had no options. They are read through the
  drop-down's ItemContainer pattern without opening it, and while the person has the list open.
- **A tick turned by the hands took longer than the half second** after which the recorder reads the box again. The
  self-test turns the box the way a click does (at once).
- **An "open" step got its id after the step it comes before.** The ids run in the order of the steps now.
- **`channel_check.py` printed its result and then never exited** (from before W5: the check is unchanged). It runs
  the agent's `mac` tool in its own process, and the tool opens the agent's insights to read what was learned about
  the app; that connection's thread kept Python from ending. The check closes the insights it opened (in its own
  temporary home) when it is done.
- **The recorder never reads Captain's own windows.** A click there or a key while one of them is in front is left
  out before anything is asked of UI Automation, which would wait on Captain's own UI thread (busy stopping the
  recorder, say). A hook that fires as the recorder stops drops its input instead of throwing.

## How it was checked

- **`--selftest-record`** (the Mac's `RecordCLI.swift`; 58 checks, 61 with `--out` and `--pictures`) opens the
  fixture behind the person's window, changes it the way a hand would (through UI Automation, and the hands for a
  choice), and tells the recorder what the mouse and keyboard did:
  - nothing is noted before Record or after Stop; the first step in an app is "open"; a press names the button, its
    app and its window; clicked again at once it is a double-click; this app's own input is never noted;
  - a tick says which way the box went; a field is read once, when it is left, and a field left as it was is no
    step; Enter in a field is the field's text, then Enter there; a paste, deleting a word, selecting and redo are
    what the field ends up reading;
  - a secret field gives only that something was typed (the PasswordBox got the keys; the recording holds none of
    them), and one only clicked into is nothing;
  - a drop-down's choice is noted with what it offers, from a click on the list's own item too; a menu command by
    its path ("Fixture › Bump"), opening a menu is nothing, and Alt and a letter that opened the menu go into the
    command;
  - another app coming to the front, or a key in it, ends the field, which stays the first app's;
  - password managers, Windows' prompts and Settings, and terminals (while the person keeps them from agents) are
    left out and counted;
  - **the hooks' own path**: with the fixture floating over the person's window for a moment, a click this app made
    is not the person's, and a click at a place is the button there; then, with the fixture in front and its
    password box focused, three real keys (no mark of Captain's) are typed: they reach the box, the hook passes on
    nothing of them but that keys were pressed in a secret field, and the step says only that a secret was typed.
    The person's window goes back in front at once;
  - the payload says it is the PC's, holds no secret's value and no unwritten step, and every thing a step names is
    found again by the hands by that name and kind.
  `--out` writes a clean recording of the fixture (open, press, tick, field, drop-down, menu, and a press the PC asks
  about); `--pictures` keeps pictures of the strip and the review window, drawn off the screen from what they show.
- **`checks/record_check.py`** (the Mac's) saves that recording to a private deck on loopback with the PC's token,
  checks it is listed among the PC's recordings and not a Mac's or the browser's, and runs it with a new agent on a
  local model (a 35B, 3B-active Qwen behind an OpenAI-style server on the LAN, as in W4's bench) through the app's
  test mode: the real channel and the real gate, a fresh fixture, a stand-in answering. Done or not is the fixture's
  own record: the button pressed, the box ticked, "Blue heron" in the field, "Two" chosen, the menu command chosen,
  “Send” pressed once — and the PC asked before “Send”, and the run is in the recording's history.
- **`--selftest-voice`** and **`checks/voice_check.py`**: what is said, whose words are whose, the deck's sound whole
  and streamed, Windows' voice when the deck has none or is late, Esc, one line at a time, and listening — with
  made-up sound for the person's voice and a stand-in for the speech service. Everything at volume 0.
- **`--selftest-away`** and **`checks/away_check.py`**: the switch and its time, what can be answered from away,
  the first answer counting, a late answer kept and used once, questions about apps that run commands staying at the
  PC, a turn from the phone refused with away mode off, and Flight Deck turning it off.
- **Unit tests** for the keyboard hook's reduction (characters, secret fields, modifiers, AltGr, shortcuts), editing
  shortcuts, secret-sounding names, how a step reads and what the deck is given.

## Not checked yet

- **A real voice over real speakers, and a real microphone**: every voice check runs at volume 0 with made-up sound.
  Speaking over Captain was checked with made-up sound only.
- **Away mode with a real phone**: the checks answer in Flight Deck's question dialog, as a phone would.
- **Recording real apps by hand**: the hooks' path was checked on the fixture (one click, three keys). The classic
  password box's length check (an edit box that says how much it holds) wasn't tried: the fixture's is WPF's.
- **The Mac's voice check** with its new old-deck: no Mac here.
- **Settings › Recordings by hand**: the page's list, Run… and Delete were built, not clicked through; no self-test
  opens the settings window. The recordings are asked of the deck when the page is shown.
- Requirement 7 (other scales and displays) for the strip and the review window: only at 150% on one display.
