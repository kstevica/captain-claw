# Captain for Windows: plan

2026-12-21. W0 is measured: the results are in `captain-windows-w0.md`. W1, the ask, is built and checked:
`captain-windows-w1.md` (Notepad, Edge and Chrome; Word wasn't on the PC). W2, hands and the rules, is built:
`captain-windows-w2.md` (the self-test, the channel check and a real agent's run pass).

**Goal:** a Windows PC does what Captain for Mac does on a Mac, with the same rules:

1. The person asks about what's on screen: the front window's text, their selection, what's under the pointer, a
   screenshot, said or typed. The ask goes to one of their agents.
2. The person lends the PC to their own agents ("hands"). Agents look at windows, find controls and work them. The
   PC decides what's allowed, and the person watches and can stop it.

Captain for Mac (`captain-for-mac/`, about 33,000 lines of Swift on main) is the spec. Almost none of its code
runs on Windows: AppKit, Accessibility, ScreenCaptureKit, Vision and CGEvent are macOS-only. Swift on Windows
would bring none of them. So the Windows app is a port: a new program that behaves like the Mac app and talks to
Flight Deck the same way.

---

## Start here (a session on the Windows PC)

The session that wrote this plan ran on the Mac. Its notes stay on the Mac, so this file is the whole handover.
Read, in order:

1. This plan.
2. `captain-for-mac/README.md`, the behaviour spec. Every rule in it holds on Windows unless this plan says
   otherwise.
3. The Mac source for the part you're porting ([mapping table](#the-app-captain-for-windows)). Port the behaviour
   and the wording, not the Swift line by line. The comments at the top of each Swift file explain why a rule
   exists. Keep those reasons.
4. Flight Deck's side:
   - `captain_claw/flight_deck/mac_hands.py`: the socket and its messages
   - `captain_claw/tools/mac.py`: the agents' tool
   - `captain_claw/flight_deck/mac_turbo.py`: the quick way
   - `captain_claw/flight_deck/mac_stream.py`: live view
   - `captain_claw/flight_deck/mac_away.py`: away mode
   - `captain_claw/flight_deck/mac_voice.py`, `captain_claw/flight_deck/mac_recordings.py`
   - `captain_claw/flight_deck/browser_clip.py`: pairing, asks, download, version
   - `captain_claw/mac_playbooks.py`
   - tests in `tests/test_flight_deck/test_mac_hands.py` and `tests/test_flight_deck/test_mac_tool.py`

### Working rules from the Mac work

- **The app decides; the deck carries.** The rules about what's allowed live in the app. Nothing the deck sends may
  switch the app on, answer for an app, say yes to a step, or let a stopped agent work again. The only thing the
  deck can ask for is Stop. This holds on Windows exactly as on the Mac.
- **The engine stays general.** No app names, game rules, fixed layouts or word lists in code, prompts or checks.
  Every action works as see, act, then check what the act changed. It has to work for apps nobody planned for. What
  an agent learns about one app goes to insights (`mac` action `learned`), tagged with that app.
- **Public repo.** No real names, clients, numbers or personal data in code, tests, commits or PRs. Docs state
  requirements, never an unfixed weakness of something already shipped.
- **Tests.** Run the test files that touch the change and say what ran. Run the full Python suite (about 30
  minutes) only when asked.
- **Git.** Work on a branch, one PR per phase. Commit and push only when the person says so.
- **Flight Deck UI.** After a change in `flight-deck/src`, run `npm run build` in `flight-deck/`. Commit the
  rebuilt bundle in `captain_claw/flight_deck/static/` and prune assets nothing reaches anymore.
- **A test deck is plain Flight Deck** (`python -m captain_claw.flight_deck.server`) with a data folder of its own
  (`FD_DATA_DIR`). Tests never touch real data. The checks under `captain-for-mac/checks/` already start private
  decks this way.
- **Words.** UI text and text agents read use the Mac app's voice: plain and short, saying what happens.

### Setting up the PC

- Git for Windows. Clone the repo and check out the branch this plan came on.
- .NET 10 SDK. It's the current long-term-support release; .NET 8 left support in November 2026.
- `uv`, then `uv sync` in the repo. That makes `.venv` with Python 3.11 or later, for Flight Deck and the checks.
- Claude Code: the desktop app or the CLI.
- Accessibility Insights for Windows (free, from Microsoft). It shows a window's UI Automation tree, as
  Accessibility Inspector does on the Mac. You'll need it from W0 on.

---

## What carries over unchanged

- **The socket**, `/fd/clip/desk/ws`:
  - The app sends `hello` (token, machine name under `mac`, version, protocol, stopped, working, locked, away,
    files), then `state`, `stopped`, `result`, `frame`, `ask`/`ask_over` and `ping`.
  - The deck sends `welcome`, `denied`, `act`, `cancel`, `stop`, `turn_over`, `frame_ok`, `ask_out`, `moved_on`,
    `ask_closed`, `away_off`, `answer` and `pong`.
- **The asks**: pairing (`/fd/clip/pair`, kind `desktop`, which gives a `Desktop · …` token), `/fd/clip/send`,
  following a run, voice, recordings. All of these are in `captain-for-mac/Sources/CaptainForMac/DeckClient.swift`.
- **The actions agents use**: `apps`, `look`, `find`, `see`, `shot`, `wait`, `press`, `tick`, `set_text`, `type`,
  `keys`, `menu`, `select`, `scroll`, `zoom`, `show`, `open`, `clipboard`, `drag`, `drop`, `get_file`, `put_file`,
  `batch`, plus the deck's own `quick`, `live`, `copied`, `playbook` and `learned`.
- **Shared features**: voice through the deck's Soniox, live view, turbo, recordings kept on the deck, away mode's
  routes, and handing a web page to Captain for Chrome (which runs on Windows).
- **The end-to-end checks** in `captain-for-mac/checks/` (`channel_check`, `agent_run`, `bench`, `away_check`,
  `web_check`, `voice_check`, `record_check`, `stream_check`). They start a private deck and drive an app binary.
  Once they take the binary and its OS as inputs ([Testing](#testing)), they check the Windows app too. They're
  how we prove the Windows app follows the same rules.

---

## Decisions to take before W1

| # | Question | Suggested |
|---|---|---|
| 1 | Stack | **C# on .NET 10 + WPF**. It reaches every Windows API the app needs (UI Automation, SendInput, Windows.Graphics.Capture, Windows.Media.Ocr, Credential Manager) without glue. Rust with `windows-rs` is the alternative: smaller binary, more UI work. |
| 2 | Lowest Windows version | Windows 11, plus Windows 10 22H2 where it costs little. x64 first, ARM64 after. |
| 3 | The agents' tool name | Keep `mac`: insights, prompts and playbooks already use it. Describe it as "the person's computer (a Mac or a Windows PC)". The other option is renaming it (e.g. `desk`) and keeping `mac` as an alias. |
| 4 | The ask key | Windows can't see **fn**. Default to holding Right Ctrl alone for 3 s. Offer the Copilot key, which sends Win+Shift+F23, on keyboards that have one. W1 has Right Ctrl, Right Shift or off; the Copilot key comes later. |
| 5 | A person with a Mac and a PC | The agent can name the machine. Without a name, the one heard from last is used, and a run stays on the machine it started on ([D3](#deck-changes)). |
| 6 | Signing | A code-signing certificate, or Microsoft's Trusted Signing service, before anyone but the owner gets a build ([W6](#w6-going-live-and-shipping)). |

---

## Deck changes

All small. Each lands with its tests, in the phase named.

- **D1, which OS (W1, done).** `hello` gains `os: "windows"` and `machine: <name>`. The deck reads
  `machine or mac`, so older Mac apps still work. Pairing and `/me` carry `os` too. `_Conn` keeps the OS, and the
  deck keeps it per token beside the version in `browser-versions.json` (the token table has no column for it);
  `/fd/browsers` lists it. The turn source becomes `browser:windows`, with "Captain for Windows" in `KIND_LABELS`.
  Asks still go to `screen-clips`.
- **D2, the agent knows its machine (W2, done).** The tool's description and the first answer from a machine say which
  OS it runs and its key names. `copied` (`tools/mac.py`) and turbo's instructions (`mac_turbo.py`) hardcode
  `cmd+c` and `cmd+v`; they take the machine's own keys instead. The Windows app also accepts `cmd` as `ctrl`, and
  its answer names the key it actually pressed. That way an agent with Mac habits isn't refused for nothing.
- **D3, choosing the machine (W2, done).** An agent may name a machine (`on: "<machine name>"`). `apps` says which
  machines there are. Without a name, the one heard from last is used, and a run stays on its first machine (as
  "a run stays on one Mac" already does). Done as: `on` on the deck's act; `machine` in the agent's tool (`tick`
  already takes `on`); "heard from last" is the computer the person last asked from.
- **D4, Windows playbooks (W3, done).** A folder of their own, `captain_claw/instructions/windows_playbooks/`, keyed by
  program file (`exe: WINWORD.EXE`) or app id. `mac_playbooks.for_app` takes the Windows id. Start with about 20
  much-used apps: Explorer, Office, Outlook (new and classic), Teams, Edge/Chrome, Notepad, VS Code, Slack,
  Photos, Paint. Mac playbooks aren't reused as they are: menus, shortcuts and layouts differ. Done as: 21
  playbooks; `for_app` takes `exe` and the computer's OS, and a PC's answer gets a PC's playbook only.
- **D5, insights (W3, done).** `learned` notes carry the OS beside the app. Done as: "Word (on Windows): …", tagged
  `pc-app-<app>` beside the Mac's `mac-app-<app>`; each computer's notes come back on that computer.
- **D6, download and updates (W6).**
  - Routes and settings mirror the Mac app's: `/fd/clip/win-app.zip`, `win_app_info()`, `FD_WIN_APP_URL`,
    `WIN_APP_RELEASE_URL`, `win-v*` release tags.
  - Connections → Browser gets a Windows card with each PC's version.
  - The pairing dialog says "Connect Captain for Windows?".
  - Rebuild the Flight Deck bundle.

---

## The app: `captain-for-windows/`

```
captain-for-windows/
  CaptainForWindows.sln
  src/Captain.Core/          no UI and no Windows calls: the rules, the words that can't be taken back, the channel's
                             messages, reading pictures (keys, middles, what changed), RTMP. Unit-tested.
  src/Captain.Windows/       the Windows layer: UI Automation, input, capture, OCR, hooks, sound
  src/CaptainForWindows/     the WPF app: tray icon, Captain's window, Settings, recordings; the test-mode flags
  src/Captain.Fixture/       test windows: a window of ordinary controls and a "canvas" that only draws its
                             buttons, like the Mac app's fixtures
  tests/Captain.Core.Tests/  xUnit
  build.ps1                  out\Captain-for-Windows.zip + .json (version, signer, sha256), like build.sh
  README.md                  what captain-for-mac/README.md says, for Windows
```

| Mac (Swift files) | Windows |
|---|---|
| `App`, `PanelView`, `SettingsView`, `AskPanel`, `RecordingsView`, `AgentList`, `ActivityLog`, `Markdown`, `About` | WPF windows. The tray icon replaces the menu-bar item. |
| `HoldKey` (hold fn 3 s) | Low-level keyboard hook (`WH_KEYBOARD_LL`) and the key from decision 4. Any other key cancels it, as on the Mac. |
| `ScreenReader` (front window text, selection, under the pointer) | UI Automation through its COM interface (`IUIAutomation`): `TextPattern` for the selection and `ElementFromPoint` for under the pointer. Read what's on screen first, then the rest. |
| `Elements`, `Acts`, `ActKinds` (outline with refs, actions) | UI Automation patterns: Invoke, Toggle, Value, SelectionItem, ExpandCollapse, Scroll, LegacyIAccessible as a fallback. Keep the same refs (`e12`), roles and answers. |
| `Consent`, `Risk`, `ActRisk` (what's allowed) | `Captain.Core`, ported with care. Windows lists: [Requirements](#where-windows-differs-requirements). |
| `Front` (bringing the window to the front) | `SetForegroundWindow` under Windows' focus rules, never while the person types or holds a button. See requirement 1. |
| `AgentPointer`, `Overlay` (pointer travel, frame, the person's input wins) | Topmost click-through windows. `SendInput` for the travel. Low-level mouse and keyboard hooks watch the person's input: Windows marks injected events, so the person's own are told apart for sure. |
| `Drag`, `TwoPlaces` | `SendInput` with the button held. Dropping a file uses OLE drag (`DoDragDrop` with a file list) from Captain's own window while the pointer travels. |
| `Wheel` (scroll, zoom) | `SendInput` wheel and horizontal wheel. For zoom: Ctrl+wheel, or injected touch (`InjectSyntheticPointerInput`) for a real pinch. |
| `ScreenImage`, `Seen`, `CloseRead`, `ClickWay`, `Keys`, `Middle`, `PictureChange`, `Geometry` | Pictures from Windows.Graphics.Capture, for one window even when it's covered, with `PrintWindow` as a fallback. Text from Windows.Media.Ocr. The logic moves to `Captain.Core`, and its thresholds are retuned against Windows' OCR (decision in W3). |
| `Files` | `Downloads\Captain`. Received files get the Mark of the Web, as the Mac's quarantine does. Windows lists of what never leaves: [Requirements](#where-windows-differs-requirements). |
| `Installed` (apps by name) | Start menu shortcuts plus `shell:AppsFolder`, which also lists Store apps. |
| `Prefs` (Keychain) | Settings as JSON in `%APPDATA%\Captain for Windows`. The token and stream keys go in Credential Manager. |
| `Voice`, `Ear`, `Speech`, `Synth`, `LineSound`, `SoundOutput` | The microphone through WASAPI. Speech to text and text to speech through the deck's Soniox first. When the deck has no voice, speaking falls back to `Windows.Media.SpeechSynthesis`; dictation has no fallback of its own: the person is pointed to Windows' voice typing (Win+H), settled in W5. |
| `Away` (away mode, keeping the display awake) | Same rules. `SetThreadExecutionState` keeps the display awake. |
| `Recorder` | UI Automation events (focus, invoke, toggle, selection, value) plus the low-level hooks. See requirement 3. |
| `LiveView` | Window pictures from the same capture, JPEG-compressed, over the socket. |
| `GoLive`, `GoLiveView`, `Stage`, `StageSound`, `Rtmp` | Capture, Media Foundation H.264 and AAC encoders, and per-app audio loopback (Windows 11; W6 checks which Windows 10 builds have it). `Rtmp` ports as is: it's only networking. |
| Lock detection (`ScreenLock`) | Session notifications (`WTSRegisterSessionNotification`). A secure desktop (UAC, Ctrl+Alt+Del) counts as locked. |
| `About`, `ShipCLI` (version, who signed it) | Authenticode (`WinVerifyTrust`). `--about` prints the version and the signer. |
| `HandsCLI`, `HandsProbe`, `SelfTest`, `AwayCLI`, `VoiceCLI`, `RecordCLI`, `PanelCheck`, `SettingsCheck` | The same flags, in debug builds only. A release build refuses them, as the Mac app does: any program could pass a flag. |

---

## Where Windows differs (requirements)

1. **Keys only reach the window in front.** There's no reliable way to send keys to one program, as the Mac can.
   UI Automation actions (press, tick, set a field's text, select) work behind other windows, but in W0 each one
   that changed something also brought the window to the front. Reads never did. Classic Win32 controls also take
   their own messages (`BM_CLICK`, `WM_COMMAND`, `EM_REPLACESEL`, `WM_CHAR` to the control), and those never moved
   the window. W2 measures again from the tray app before these rules are written. Typing, shortcuts and real
   clicks need the window in front. With "Bring the window an agent works in to the front" off, such a
   step waits for the person or is answered in words. It's never sent into whatever window has focus. Windows
   also limits which program may take focus. Use the known ways around that, and never take focus while the
   person types or holds a button.
2. **Admin windows refuse input from a normal program**: Task Manager, installers, regedit, anything run as admin.
   Captain never runs as admin. Such a window is answered in words ("runs as administrator: an agent can't work
   it"), not tried.
3. **A keyboard hook sees password keystrokes.** macOS hides keys typed in a secure field from other apps;
   Windows doesn't. The recorder must drop every key itself while focus is in a field marked as a password
   (`IsPassword`), or a field whose name says it holds a secret. It notes only that something was typed, as on the
   Mac. The same holds for anything else that listens to keys.
4. **Commands hide in ordinary places**: Win+R, the Run dialog, Explorer's address bar, Start search, Win+X. The
   rules count these as "apps that run commands", with their own question, and never for a task that didn't start
   at the PC. Also counted: terminals (cmd, PowerShell, Windows Terminal, WSL, Git Bash), Task Scheduler, and
   other places that take a command line. The list of files that run when opened is longer than on the Mac:
   `.exe .msi .msix .appx .bat .cmd .ps1 .vbs .vbe .js .jse .wsf .hta .lnk .url .scr .com .pif .cpl .jar .reg
   .application`.
5. **Never theirs, on Windows**: password managers, Settings, Control Panel's security pages, Windows Security,
   Credential Manager, Windows Hello and other sign-in prompts, UAC, the lock screen, Captain's own windows, and
   Flight Deck's pages in any browser. Identify each by its program file and window, not by its title alone.
6. **Files that never leave**: `.ssh`, `AppData` as a whole (the Mac's Library), the Windows and Program Files
   folders, browser profiles, credential and key files, and the user folder as a whole. Same rules as `Files.swift`.
7. **Mixed-scale monitors.** The app is DPI-aware per monitor from day one. Every point is turned into the target
   window's pixels the same way, or clicks land beside what was meant. The checks run at 100% and 150% scale on
   two monitors.
8. **No global menu bar.** Menus live inside windows (Win32 menus show as a menu bar to UI Automation), Office has
   a ribbon, and many apps have a hamburger button or none. `menu` with a path walks whichever of these the window
   has and says plainly when it has none. Playbooks carry the rest (D4).
9. **Antivirus and SmartScreen.** An unsigned program that hooks the keyboard and sends input looks like malware
   to Defender. Hooks are set only while a feature needs them, never more than the feature asks. Builds handed to
   anyone else are signed (W6).
10. **What UI Automation shows varies.** Ordinary Windows apps, WPF and Office share a lot. Chromium and Electron
    usually share theirs once asked. Qt is patchy, and games share nothing. The picture path (requirement table:
    `Seen`, `Keys`, `Middle`) carries more weight on Windows. W0 measures how much.

---

## Phases

Each phase is one PR (app and deck), with its checks. Nothing acts on the PC before W2's rules are in.

### W0: measure (no product yet)
A command-line probe (`--outline`, `--survey`, `--hands-trial` as on the Mac):
- Read the front window of about 20 common apps. Count controls, labelled controls, things that take a press, and
  read times.
- Try each kind of act on a fixture window: behind others, minimized, in front.

**Done when** there's a short results note in `docs/` with the numbers and the answer to: which acts work behind
other windows, how good Windows' OCR is on small text, and whether to wrap UI Automation's COM interface ourselves
or use FlaUI.

### W1: the ask (Mac's first release)
- Tray icon and the hold key.
- Capture the front window's text, selection, under the pointer and an optional screenshot, as chips.
- Typed tasks and the one-click actions. Send to the deck and follow the run in Captain's window. Copy, and paste
  back.
- Pairing.
- Deck: D1.

**Done when** an ask from Notepad, Word and Edge reaches an agent with the right text and selection, and the panel
follows the run to its answer.

**Status:** built. Notepad, Edge and Chrome pass `checks/w1_ask_check.py`. Word isn't checked: it wasn't installed
on the PC. Results: `captain-windows-w1.md`.

### W2: hands and the rules (Mac H1–H3)
- The socket.
- `look`, `find`, `press`, `tick`, `set_text`, `type`, `keys`, `select`, `scroll`, `show`, `open`, `clipboard`,
  `wait`, `menu`, `batch`.
- The rules: the main switch, Never / Only now / Always per app and agent, the never list, a yes before anything
  that can't be taken back (never inside a batch), the person's input pausing the agent, Esc twice and Stop, the
  frame and label on the window, the agent's pointer, the record.
- Requirements 1–5 and 7.
- Deck: D2 and D3.

**Done when** `--selftest-hands` passes on the fixture, and `channel_check.py` and `agent_run.py` pass against the
Windows binary with the gate's refusals checked.

**Status:** built. `--selftest-hands` passes 116 of 116, and `channel_check.py` 34 of 34. In `agent_run.py` a real
agent, asked from the PC, did its task on the fixture; asked over the deck's API it was refused (no away mode before
W5). Requirement 7 was checked only at 150% on one display.
Results: `captain-windows-w2.md`.

### W3: pictures, drag and drop, files (Mac H5 and later)
- `see` and `shot` (with marks), points in pictures, pressing drawn keys.
- What a picture says changed.
- `drag`, `drop`, `zoom`, `get_file`, `put_file`.
- Requirement 6.
- Deck: D4 and D5.

**Done when** the canvas fixture is worked by ref, by name and by point, with the same refusals as on the Mac, and
the drag-and-drop pad checks pass.

**Status:** built. `--selftest-hands` passes 243 of 243: W2's 116, the canvas 74, the drag pad 26, and files and the
link 27. `channel_check.py` passes 37 of 37, files through the deck among them. Drag and drop weren't tried in real apps yet, and the
Office playbooks weren't checked against Office.
Results: `captain-windows-w3.md`.

### W4: speed (Mac H6, turbo, live view)
- A second look lists only what changed, and every answer carries `cost`.
- Batches read once.
- `quick` (the turbo path) and the live view.

**Done when** `bench.py` runs its twenty tasks on Windows, and its numbers sit beside the Mac's in the W0 results
note.

**Status:** built. `checks/bench.py` ran the twenty tasks with a real agent on a local model, and all 20 were done
(one in a second try: its agent went away before its first step). The numbers are in the W0 note, beside a column
for the Mac's, which aren't in this repository yet. The bench found two gaps in what a look reads, and both were
fixed: a page inside an app (WebView2) wasn't read, and a long list's rows were estimated. `--selftest-hands` passes
276 of 276, and `channel_check.py` 42 of 42, the live view through the deck among them. Turbo wasn't tried with
Jev (no key on this PC), and the live view only with a stand-in for the model.
Results: `captain-windows-w4.md`.

### W5: voice, recordings, away mode (Mac H7a–H7d)
- Voice through the deck's Soniox, with Windows' own voice as the fallback. Esc and speaking stop it.
- Recordings, with requirement 3 checked.
- Away mode with keeping the display awake.

**Done when** `--selftest-voice`, `--selftest-record` and `--selftest-away` pass, and `voice_check.py`,
`record_check.py` and `away_check.py` pass against the deck.

**Status:** built. `--selftest-voice` passes 88 of 88, `--selftest-record` 58 of 58 and `--selftest-away` 61 of 61.
`voice_check.py` passes 9 of 9 and `away_check.py` 24 of 24 against the deck, and in `record_check.py` a real agent
on a local model did a recording of the fixture again in a fresh window (59 s, 6 `mac` calls), with the PC still
asking before the recorded “Send”. Requirement 3 was checked through the recorder's real hooks: keys typed into the
fixture's password box reach the hook as nothing but keys. Captain has no speech recognition of its own: where the
deck can't listen, the person is pointed to Windows' voice typing. Not checked: a real voice and microphone, a real
phone, and recording real apps by hand. Results: `captain-windows-w5.md`.

### W6: going live and shipping (Mac go live, H8)
- Go live to Twitch, YouTube, Facebook or a custom address.
- Signing, and the zip with its `.json` and `.sha256`.
- Start at sign-in (`HKCU\…\Run`).
- Update notes through the deck.
- Deck: D6.

**Done when** `stream_check.py` passes, a signed build installs on a clean PC without SmartScreen stopping it, and
the deck offers its own build.

**Status:** built, two of the three shown, and the release built for real. `stream_check.py` passes 15 of 15 against a streaming server on the PC
(made-up picture and tone, a window, the app's own run with its panel in the corner, RTMPS, and the key never said).
The deck offers its own build: `ship_check.py` passes 12 of 12 (the version in Connections, the offer, Later, a newer
copy than the deck's, a development build offered nothing, the download being the deck's zip). `--selftest-ship`
passes 17 of 17, 19 with a test-signed copy. `build.ps1` makes one self-contained 83 MB exe that passes
`release_check.ps1`, runs unzipped into an empty folder, and opens as the tray app; a test-signed copy is read as
untrusted and turned away by `-Release`. The deck's front end type-checks and its bundle was rebuilt. Not shown:
SmartScreen on a clean PC (it needs the owner's certificate), and the deck's new card on a running deck. Results:
`captain-windows-w6.md`.

---

## Testing

- **Unit tests** (xUnit) for everything in `Captain.Core`: the rules, the risk words, picture logic, message
  packing, RTMP framing.
- **Self-tests** with the Mac's flags and meanings: `--selftest-hands`, `--hands-link`, `--act`, `--fixture`,
  `--canvas`, `--selftest-record`, `--selftest-voice`, `--selftest-away`, `--selftest-ship`, `--about`. A stand-in
  answers the questions. The person's own answers, clipboard and settings are never read or changed.
- **The Python checks** in `captain-for-mac/checks/` assume `swift build` and a Mac binary. Give each a
  `--binary <path>` and read the OS from the app's `hello`. Move the shared ones to `checks/desk/` once two apps use
  them.
- **Needs a person at the PC**: a real voice over real speakers, a real phone in away mode, games, a real stream,
  SmartScreen on a clean PC. Each phase's PR says what it couldn't check.

## Shipping

- A zip holding one self-contained `Captain for Windows.exe`, like the Mac zip. If people want Start menu entries
  and an uninstaller, add an installer later.
- Release tags `win-v*`: prereleases, never "latest" (the desktop app reads "latest" for its own updates).
  `build-binaries.yml` runs only on `v*` tags.
- Updates work as on the Mac: the deck says which build it hands out, the app compares versions, and nothing
  installs itself.

## Open questions

- FlaUI or our own thin wrapper over UI Automation's COM interface: settled in W0, our own wrapper.
- Windows' OCR is good enough for text of 11px and up, with small text scaled 2× first (W0). It doesn't read lone
  characters, so drawn keys need something else: a small local model, or picture logic without OCR. W3 decides.
- How the ask reads a page in Chrome, whose pages didn't appear through UI Automation in W0: settled in W1. Once
  Chrome is asked the way a screen reader asks (once per process), its pages come through UI Automation as Edge's
  do. OCR is the fallback when a page doesn't come in time.
- Speech to text when the deck has no voice: settled in W5, none of Captain's own. Windows' recognizer can't take
  sound that was already recorded, so the person is told the deck can't listen and pointed to Windows' voice typing
  (Win+H), which types into the task box.
- An installer or a zip?
- ARM64 builds: from the start, or after x64 works?
