# Captain for Windows

The Windows counterpart of Captain for Mac (`../captain-for-mac/`): ask about what's on screen, and lend the PC to
your own agents. The plan is `../docs/captain-windows-plan.md`. Every rule in `../captain-for-mac/README.md` holds
here unless the plan says otherwise.

**Where it stands: W6, going live and shipping.** The tray app asks about what's on screen: hold Right Ctrl (or click
the tray icon), and Captain's window opens with the front window's text, your selection and what's under the
pointer, as chips. Type a task or pick an action. The run is followed to its answer, which you can copy or paste
back. With "Agents can use this PC" on (tray menu, or Settings › Hands), your own agents work the PC's windows
through UI Automation, under the Mac's rules: you are asked per app, and before anything that can't be taken back.
Your own click or key pauses them, and Esc twice or Stop stops them. A frame and a label mark the window they
work. A window that shares little (a canvas, a game) is read from a picture of it and worked by point. Agents
drag and drop, zoom, and pass files through one folder (`Downloads\Captain`), never a key, AppData or the user
folder as a whole. A window that has said nothing since it was read isn't read again for a few seconds, and every
answer says what it cost. With Turbo on (Settings › Turbo), a short ask is worked the quick way; with Live view on
(Settings › Live view), the window an agent works is sent as pictures that its model describes as they come. A task
can be said (Flight Deck turns it into text; Captain has no recognizer of its own), and how it went is said back in
the deck's voice or Windows' own; Esc or speaking stops it. "Record what I do" notes a process once, by the names of
what was done (never a keystroke, never a password), and an agent does it again from Settings › Recordings. With
away mode on (Settings › Away mode), a task from the phone or a schedule can use the PC, and its questions go to the
phone too; so do they, away mode or not, while you use the PC through a remote connection, whose clicks don't answer
them there. Go live (tray menu) streams the window an agent works, with Captain's panel in a corner and the app's
own sound, to Twitch, YouTube, Facebook or an address of your own. Settings › General says which version this is,
who signed it, and whether your Flight Deck has a newer one; nothing installs itself. The results are in
`../docs/captain-windows-w6.md`, `../docs/captain-windows-w5.md`, `../docs/captain-windows-w4.md`,
`../docs/captain-windows-w3.md`, `../docs/captain-windows-w2.md` and `../docs/captain-windows-w1.md`, and W0's
measurements, with the bench beside the Mac's, in `../docs/captain-windows-w0.md`.

## Building

Needs the .NET 10 SDK on Windows 10 22H2 or Windows 11.

```
dotnet build CaptainForWindows.sln -c Debug
```

| Project | What it is |
|---|---|
| `src/Captain.Core` | What doesn't touch Windows, unit-tested: Flight Deck's client, the ask's meta and parts, screen.md, the hold key's timing, the run log, markdown, settings; and in `Hands/`, the rules: the gate, the never list, what can't be taken back, key names, the person's answers |
| `src/Captain.Windows` | The Windows layer: UI Automation (its COM interface, through the `Interop.UIAutomationClient` type library), the screen reader, the hold key's hook, the front window, input, OCR, Credential Manager; and in `Hands/`, the socket to the deck, the outline and the acts |
| `src/Captain.Fixture` | Test windows that write down what happened to them: `--kind forms` (classic Win32 controls and a real Win32 menu bar), `--kind wpf`, `--kind closed` (an app that doesn't share its text) and `--kind hands` (the hands self-test's two windows) |
| `src/CaptainForWindows` | The app: tray, panel, settings (WPF), and the tools below |
| `tests/Captain.Core.Tests` | xUnit tests for `Captain.Core` (`dotnet test tests/Captain.Core.Tests`) |

A release, the one file people get, comes from `build.ps1` (see [Going live and shipping](#going-live-and-shipping-w6)).

Both executables declare per-monitor DPI awareness (v2) in their manifests, so UI Automation's rectangles, window
rectangles and pointer positions are all in the same physical pixels (requirement 7).

## The app

Run `CaptainForWindows.exe` without flags. Its windows are drawn in software, not by the graphics card: with the
card's memory full (a local model loaded on it), WPF's Direct3D drawing leaves windows empty or white. Settings are in
`%APPDATA%\Captain for Windows\settings.json`, and the token is in Credential Manager (`Captain for Windows/<deck
address>`). For runs that mustn't touch either:

| Variable | What it does |
|---|---|
| `CAPTAIN_FOR_WINDOWS_HOME` | Another settings folder |
| `CAPTAIN_FOR_WINDOWS_DECK` | The Flight Deck address for this run only |
| `CAPTAIN_FOR_WINDOWS_TOKEN` | A token to use as it is (Credential Manager isn't read) |
| `CAPTAIN_FOR_WINDOWS_NO_BROWSER` | Pairing opens no browser, and its token isn't written to Credential Manager |
| `CAPTAIN_FOR_WINDOWS_VERSION_AS` | A development build says it is this version (`checks/ship_check.py`); a release ignores it |
| `CAPTAIN_FOR_WINDOWS_REMOTE` | `0` or `1`: whether the PC is used through a remote connection, instead of looking (the checks) |

## The ask's tools and check

```
CaptainForWindows --read [<target>] [--title <words>] [--doc] [--shot window|screen] [--png <file>]
CaptainForWindows --selftest "<task>" [--pair] [--front <target>] [--title <words>] [--point-center]
                  [--action <id>] [--followup "<question>"] [--paste [--keep-clipboard]] [--out <dir>]
CaptainForWindows --select-text <target> --text <words> [--title <words>]
CaptainForWindows --close-tab <target> --tab <name> [--title <words>]
CaptainForWindows --history-has <text>
```

- `--read` prints what an ask would take from the front window (or `<target>`'s): text, selection, pointer,
  timings. `--doc` adds the screen.md an agent gets. The Ctrl+C fallback is off here.
- `--selftest` makes one whole ask from inside the app: pairing if asked, the window in front, the trigger, the
  task, the send, the run to its answer, a follow-up, paste-back. It prints JSON and keeps pictures of the panel.
- `--select-text`, `--close-tab` and `--history-has` set up and check the end-to-end check's windows.
  `--history-has` says only yes or no, never what the clipboard's history holds.

`checks/w1_ask_check.py` is the ask end to end, against a deck of its own (database, data and home in a temporary
folder) and a stand-in agent. It covers pairing, Notepad, Edge with paste-back, Chrome, and an app that doesn't
share its text. Only the check's own windows are read and worked, and the person's clipboard is the same after.

```
dotnet build CaptainForWindows.sln
set PYTHONUTF8=1
..\.venv\Scripts\python.exe checks\w1_ask_check.py
```

While it runs, windows open, come to the front and close: don't type into the PC meanwhile.

## The hands' tools and checks

```
CaptainForWindows --selftest-hands [--only page,speed,live,canvas,pad,files,link] [--out <dir>]
CaptainForWindows --hands-link -deckURL <address> [--answers yes,no,none…] [--ask-app] [--files <folder>] [--canvas] [--live <s>]
```

- `--selftest-hands` works its own fixture through every act and rule, with a store that keeps nothing and a
  stand-in answering the questions. It prints a line per check, then JSON. `--out` keeps pictures of the label,
  the question card and the canvas. Your front window is kept in front, except in the checks that need keys or the
  pointer. `--only` runs sections alone: W4's page (a WebView2 page inside the window), speed (readings used
  again, `cost`) and live view, and W3's canvas (pictures), drag pad, files and link. Pictures are taken of the
  fixture's own windows only, and files go through a folder of the checks' own.
- `--hands-link` is the app's test mode for the deck's checks: the real socket and the real gate, its own fixture,
  the stand-in's answers in order, and a files folder of its own (`--files`, else a new one in the temp folder).
  `--canvas` opens the canvas with the fixture, and `--live` switches the live view on at that pace (seconds; 0: as
  fast as they are described). It needs `CAPTAIN_FOR_WINDOWS_TOKEN`, prints its state as JSON lines (with what the
  answers cost, all told), and reads `on`, `off`, `let` and `quit` on its input.

`checks/channel_check.py` is the socket end to end: the deck's hands routes with a database, data and home of
their own, the app in `--hands-link` mode, and the gate's refusals. `checks/agent_run.py` is one real agent working
the fixture through a private deck. It needs a model (see its header). The task goes as a screen ask from the PC,
a turn at the computer; `E2E_VIA=api` sends it over the deck's API instead, which is refused until away mode
(W5). `E2E_CONNECT_ONLY=1` checks the deck and the connection alone. `checks/bench.py` is the Mac's benchmark on
this PC: its twenty tasks, each asked from the PC to a new agent, done or not by the fixture's own record (see its
header).

```
set PYTHONUTF8=1
..\.venv\Scripts\python.exe checks\channel_check.py
```

## Voice, recordings and away mode (W5)

```
CaptainForWindows --selftest-voice [--deck <address> --token <t> --expect deck|pc [--made-in <s>] [--hears]] [--verbose]
CaptainForWindows --say "<line>" [--pc] [--deck <address> --token <t>] [--volume <0..1>]
CaptainForWindows --selftest-record [--out <recording.json>] [--pictures <dir>] [--verbose]
CaptainForWindows --selftest-away [--verbose]
CaptainForWindows --hands-link -deckURL <address> … [--nobody] [--away]
```

- `--selftest-voice` checks what is said, whose words are whose, the deck's voice (whole and streamed), Windows'
  own voice when the deck has none, Esc, and listening. It makes no sound (volume 0) and opens no microphone: the
  person's voice is made-up sound. `--deck` and `--token` use a deck's voice and ear for real. `--say` says a line
  aloud, for a person's ears.
- `--selftest-record` opens the fixture behind your window and checks the recorder on it: the steps it notes,
  what it never notes, and the hooks' own path (a click with the fixture floating over your window for a moment,
  and three keys typed into the fixture's password box while it is in front; your window goes back in front at
  once). `--out` writes a clean recording of the fixture; `--pictures` keeps pictures of the strip and the review
  window, drawn off the screen.
- `--selftest-away` checks away mode's rules with a stand-in for the person and the deck; nothing is clicked and
  the display is never held on.
- `--hands-link --nobody` has nobody at the PC to answer (its questions run out unless `click:<answer>` comes on
  its input), and `--away` starts with away mode on; it also reads `away` and `back`.

A question at the PC counts only a click of the real mouse. Windows passes the clicks of a remote connection (Chrome
Remote Desktop, Remote Desktop, TeamViewer, …) on as a program's, so those don't answer it: the question says so,
and goes to Flight Deck as well, where you answer it as from away ("Only now" or "Not now" for an app, or for
the next 30 minutes or always; "Never" is still said at the PC). It goes there at once while Windows' Remote Desktop or Chrome Remote Desktop is
connected, and for ten minutes after a click that didn't count, whatever tool brought it; a question about an app
that runs commands included, since you are looking at the PC.

`checks/voice_check.py` runs the voice self-test against the deck's voice route with a stand-in for the speech
service, three ways (no key, a key, a deck from before the streamed voice). `checks/away_check.py` is away mode end
to end: questions from the PC answered in Flight Deck's question dialog, as from a phone, and the same with away mode
off for a PC used through a remote connection. `checks/record_check.py`
saves the self-test's recording to a private deck and hands it to a real agent, which does it again in a fresh
fixture; it needs a model (see its header).

```
set PYTHONUTF8=1
..\.venv\Scripts\python.exe checks\voice_check.py
..\.venv\Scripts\python.exe checks\away_check.py
```

## Going live and shipping (W6)

```
powershell -ExecutionPolicy Bypass -File build.ps1 [-Version 0.2.0] [-CertThumbprint <sha1> | -Pfx <file.pfx>] [-TimestampUrl <url>]
powershell -ExecutionPolicy Bypass -File checks\release_check.ps1 [-Release] [-Exe <path to Captain for Windows.exe>]
CaptainForWindows --about
CaptainForWindows --selftest-ship [--signed <a signed copy of the exe>] [--verbose]
CaptainForWindows --stream-test <rtmp address on this PC> [--key k] [--seconds n] [--size WxH] [--window] [--app] [--trust-local]
```

- `build.ps1` makes `out\Captain for Windows.exe` (one self-contained file), `out\Captain-for-Windows.zip` (what
  a deck hands out), `out\Captain-for-Windows.json` (version, build, who signed it, the zip's sha256) and a
  versioned zip with its `.sha256` for a GitHub release (`win-v<version>`, a prerelease). Unsigned, a build is for
  the PC it was made on: SmartScreen warns anywhere else. Sign with a code-signing certificate from your store or
  token (`-CertThumbprint`) or a `.pfx` (`-Pfx`, its password in `CAPTAIN_SIGN_PASSWORD`). The self-contained
  build downloads .NET's runtime packs from NuGet the first time.
- `release_check.ps1` reads a build and says whether it is what it says it is and fit to hand out; `-Release` also
  wants a certificate Windows trusts and a timestamp. SmartScreen can't be asked from here: open the zip on a PC
  that has never seen it (Windows Sandbox will do).
- A release build has none of the development flags (they exit 2); `--about` works in any build.
- `--stream-test` streams a made-up picture and tone, a window of its own (`--window`), or runs a stream the way the
  app does (`--app`), to a server on this PC only, and prints a report that never holds the key.

`checks/stream_check.py` starts ffmpeg (from `CAPTAIN_FFMPEG_DIR` or PATH) as a streaming server on this PC and
checks what arrives. `checks/ship_check.py` is the update note end to end: a deck with a stand-in build, and the app
calling itself older, the same and newer.

```
set PYTHONUTF8=1
..\.venv\Scripts\python.exe checks\stream_check.py
..\.venv\Scripts\python.exe checks\ship_check.py
```

## The probe (W0), as the Mac app's hands plan H0

```
CaptainForWindows --outline <target> [--title <words>]
CaptainForWindows --survey checks/survey-apps.json [--launch] [--only <name,…>]
CaptainForWindows --hands-trial [--kinds forms,wpf,web] [--no-front]
CaptainForWindows --ocr-trial
CaptainForWindows --about
```

- `--outline` prints a window as an agent would read it (refs, kinds, labels, values, states), then its counts.
  `<target>` is a program's name (`notepad`), `pid:<n>` or `hwnd:<n>`.
- `--survey` reads each listed app's front window and prints counts only, never text: controls, how many have a
  label, which take a press without the pointer, fields that can be set, UI frameworks, read times by level and
  in one call. With `--launch` an app that isn't running is started, read, and its window closed again (closed
  politely; nothing is killed).
- `--hands-trial` opens its own fixture windows and tries each way of acting on them: behind other windows,
  minimized, and in front. It notes whether an act pulled the window to the front. `web` is the same controls on a
  page in a throwaway Edge (a profile of its own in a temp folder, never the person's). Real input (SendInput, the
  pointer) is only sent while the fixture is in front, checked right before, and the pointer is put back.
- `--ocr-trial` draws text and keys itself and reads them with Windows' OCR. No screen is captured.

`checks/w0_trial_table.py <trial.json>` prints a trial report as one line per condition.

While a trial or a survey runs, windows open, close and come to the front: don't type into the PC meanwhile.
