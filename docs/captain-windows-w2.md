# Captain for Windows: W2 results (hands and the rules)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%). The plan is
`captain-windows-plan.md`; W0's measurements are in `captain-windows-w0.md`, W1's in `captain-windows-w1.md`.

**Done when** `--selftest-hands` passes on the fixture, and `channel_check.py` and `agent_run.py` pass against the
Windows binary with the gate's refusals checked.

| Check | Result |
|---|---|
| `CaptainForWindows.exe --selftest-hands` | **116 of 116** pass, on the fixture |
| `checks/channel_check.py` against the Windows binary | **34 of 34** pass, the gate's refusals among them |
| `checks/agent_run.py` against the Windows binary | **Passes.** A real agent, on a local model (a 35B, 3B-active Qwen behind an OpenAI-style server on the LAN), asked from the PC, filled the fixture's field and pressed its button in 46 s. Asked over the deck's API instead, it was refused, as it should be. |
| Unit tests (`Captain.Core.Tests`) | 66 of 66 pass |

## What's built

- **The socket** (`Captain.Windows/Hands/HandsLink.cs`). It speaks the Mac's protocol to `/fd/clip/desk/ws`: the
  hello (with `os: "windows"` and `machine`), acts and their answers, `stop`, `turn_over` and the app's state. It
  reconnects by itself, and it is closed while "Agents can use this PC" is off.
- **The acts**, through UI Automation: `apps`, `look`, `find`, `press`, `tick`, `set_text`, `type`, `keys`,
  `select`, `scroll`, `show`, `open`, `clipboard`, `wait`, `menu` and `batch`. Every act answers with what changed.
  A later look lists only what is different; `full=true` gives the whole outline.
  - A thing named with no window is looked for in the front window, then in the app's other windows.
  - WPF lists that draw only the rows on screen are reached through ItemContainer and VirtualizedItem. `find` lists
    a row that isn't drawn yet and says how to bring it in.
  - When a row and its own control share a name, they are one thing: `select` and `scroll` take the row, other acts
    take the control.
  - `menu` walks a Win32 menu bar, or a WPF menu as UI Automation shows it, leaving out the title bar's System
    menu. A WPF submenu's items exist only while it is open, so they are read while it is open. Shortcuts are read
    from the menu (a WPF menu's gesture text is a raw-view text, not AcceleratorKey).
  - Picture acts (`see`, `shot`), `drag`, `drop`, `zoom` and files are W3. They are refused in words.
- **The rules** (`Captain.Core/Hands`):
  - **The main switch**: "Agents can use this PC", off by default, in the tray menu and Settings › Hands.
  - **Never / Only now / Always**, per app and agent. The person answers on a card that never takes the keyboard,
    and only a real click answers it. A button pressed through UI Automation doesn't count, and no answer means
    no. "Only now" is forgotten when the run is over.
  - **The never list**, by program file and window, never by a title alone (requirements 4 and 5).
  - **A yes before what can't be taken back**: send, delete, erase, discard, pay, install, an "Allow …" box, a
    menu command or its shortcut that does any of these, and Enter in a dialog whose default button does. It is
    never given inside a batch, where such a step is refused. "Don't ask" exists, behind two confirmations.
  - **The person's input pauses the agent**: a real click or key in the window being worked. The label then says
    so, with Go on and Stop.
  - **Esc twice** stops the agents at work. **Stop** is in the label, the tray menu, Settings and Flight Deck. A stopped
    agent stays stopped until the person lets it work again.
- **The frame and label** on the worked window (purple while working, orange while paused), and **the agent's
  pointer**, which travels to where it acts. Both are click-through and never take focus.
- **The record**: what each agent did and what was refused, in plain words. What was typed is never in it.
  Settings › Hands shows the last 40, with what is going on now, who is stopped, and the answers given (with
  Forget).

## The requirements

1. **Keys only reach the window in front.** Measured again from the tray app, with "Bring the window an agent
   works in to the front" off:
   - Reads never moved a window.
   - **A press, a tick and setting a field's text through UI Automation each brought the window behind to the
     front.** This is the same as W0. The self-test records it as a note each run.
   - So with that setting off, a step that needs the keyboard (`type`, `keys`, Enter) is answered `needs_front` in
     words. It is never sent into whatever window has focus.
2. **Admin windows**: an app running as administrator is refused in words ("runs as administrator"), not tried.
   Captain itself never asks to run as administrator.
3. **Password fields**: nothing is typed or set into a field marked `IsPassword`, or into a focused password field
   (`secret`). The input watch keeps no keys: it notes only that the person used the window. (The recorder, which
   must also drop such keys, is W5.)
4. **Apps that run commands**: terminals, consoles and the Run dialog have their own setting and their own
   question, and are never used for a task that didn't start at the PC. Opening a file that runs something (the
   plan's list and more: `.exe .msi .bat .ps1 .lnk .reg` …) needs the person's yes at the PC. It is never inside a
   batch, and never for a task from elsewhere. **Not covered yet: a command typed into Explorer's address bar.**
5. **Never theirs**: password managers, Settings, Windows Security, Control Panel's security pages (Credential
   Manager among them, known by the window's address), sign-in and UAC prompts, the lock screen, regedit,
   installers, Captain's own windows, and Flight Deck's pages in any browser.
7. **Mixed-scale monitors**: the app is per-monitor DPI aware (PerMonitorV2), and every point is in physical
   pixels. **Checked only at 150% on one display**: the PC has no second monitor.

## Deck: D2 and D3

- **D2, the agent knows its machine.**
  - A PC's answers carry `os: "windows"`. A Mac's answers are as before.
  - The tool's first answer in a run from a PC says it is a Windows PC and how its keys are named (ctrl for cmd).
    A Mac's first answer says so only when the run has already worked another computer. The tool's description
    names both, and stays within its size limit.
  - `copied` presses `ctrl+c` once the run knows it is on a PC. Before that it presses `cmd+c`, which Captain for
    Windows takes as `ctrl+c` and names in its answer. Turbo's instructions say ctrl when its first answer comes
    from a PC.
  - What the deck refuses about a PC is said of a PC and Captain for Windows: files, away, stopped, someone else's
    turn, not connected. A person with both kinds of computer set up hears about neither alone.
- **D3, choosing the machine.**
  - The deck's act takes `on: "<machine name>"`: the whole name, or a part that fits one computer only. A name
    that fits none (or several) is refused with the names there are. The run then stays on the named computer.
  - In the agent's tool the parameter is called `machine`, because `tick` already takes `on`.
  - `apps` lists the computers when more than one is connected.
  - With no name, the order is:
    1. the computer the run is on;
    2. one whose screen isn't locked;
    3. the one the person last asked an agent from (a screen ask names its computer by its own token);
    4. the one connected longest.
- `bench/deck_run.py` now runs on Windows: the private deck's home is `USERPROFILE` as well as `HOME`, and it is
  stopped, with its agents, by its own pid.

## The agent run

`checks/agent_run.py` starts a private deck (its own data, `HOME` and `USERPROFILE`), pairs and connects the app
in `--hands-link` mode, spawns one agent with only `mac`, `read` and `write` (its shell refuses every command), and
gives it a task. The task: in Captain.Fixture, put “checked by an agent” into the field called Name, press
“Press me” once, and say what was done.

- **Asked from the PC** (a screen ask from Captain for Windows, a turn at the computer): the agent looked at the
  window once, then set the field and pressed the button in one batch. Its answer: it typed the text and pressed
  the button, “the counter now shows ‘Pressed 1 times’”, which is what the window showed. The PC's record: “Looked
  at Captain.Fixture”, “Did 2 steps.” 46 s in all, most of it the model's first turn.
- **Sent over the deck's API** (`E2E_VIA=api`, as the Mac's check sends it): the agent was refused at its first
  look, because the turn didn't start at the PC. It told the person so and did nothing. The Mac's check gets past
  this rule only because its test mode can switch away mode on; Captain for Windows has no away mode until W5.

What the runs turned up, and what was done about it:
- The private deck starts each agent as `captain-claw-web.exe`, beside its Python or on PATH. This checkout's venv
  has none, and the one on PATH belonged to another Python without the venv's packages, so the first agent never
  started. The check now makes a launcher for the venv's Python in its own run folder, with pip's launcher maker
  from a Python that has pip, and puts it first on PATH for its deck only. Nothing is installed.
- The line under the answer said “On your Mac: 2 actions…” for a PC. A PC's answers and the deck's refusals about
  a PC carry `os: "windows"`, and the line now says “On your PC”. So does the tool's advice after a refusal
  (“Don't try the PC again”).

## How it was checked

- **`--selftest-hands`** (116 checks) starts its own fixture window, with a store that keeps nothing and a
  stand-in that answers the questions. It checks, in order:
  - looking and acting;
  - effects, waits and batches;
  - refs;
  - the switch;
  - answers per app and agent;
  - the never list;
  - yes first (menus, shortcuts and drop-downs among them);
  - keys;
  - the person's input;
  - Stop and Esc twice;
  - minimized windows;
  - the pointer;
  - the question card (found among the app's own windows, not answered by a UI Automation press, and timing out
    to no);
  - the record.

  The person's front window is kept in front of the fixture. Keys go to the fixture only in the checks that bring
  it to the front.
- **`checks/channel_check.py`** (34 checks) starts the deck's hands routes with a database, a data folder and a
  home of their own. It runs the app's `--hands-link` test mode against them, with the stand-in answering none, no,
  yes. It checks:
  - the connection, and that the deck knows a Windows PC;
  - look, press, find, set_text and batch through the deck;
  - D2's note through the agent's own tool, and D3's naming;
  - the never list, an unanswered app, Send with no, inside a batch, and yes;
  - that nothing the deck sends can allow an app;
  - the Activity's words, with no typed text in them;
  - files and away refused in a PC's words;
  - someone else's turn;
  - Stop from the deck, and letting the agent work again;
  - turn-over;
  - a dropped connection coming back;
  - the switch off and on;
  - the PC removed on the deck.
- **Deck tests:** 840 pass (3 skipped) in the deck's Mac, browser, turn-source, ledger and tool tests; this work
  added 8. 3 fail, none from this work:
  - `test_mac_turbo.py::test_a_part_of_a_turn_isnt_sorted_first_and_has_its_own_limits` and
    `test_mac_voice.py::test_a_mac_that_hangs_up_is_not_listened_to_any_longer` also failed before W1;
  - `test_retired_tools.py::test_botport_decomposer_never_advertises_gws` needs `botport.swarm`, which isn't
    installed in this checkout's environment.

## Still to do for W2

- Check requirement 7 at 100% and 150% on two monitors.
- Count a command typed into Explorer's address bar as an app that runs commands (requirement 4).
