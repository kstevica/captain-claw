# Captain for Windows: W0 results

2026-12-21. The measuring phase of `captain-windows-plan.md`, as the Mac's hands plan H0. All numbers come from the
probe in `captain-for-windows/` (`--survey`, `--hands-trial`, `--ocr-trial`). Its README says how to run them again.

**The PC:** Windows 11 Pro (build 26300), x64, one 2560×1440 display at 150% (144 dpi). The probe and the fixtures
are DPI-aware per monitor (v2). OCR languages installed: en-US, en-GB, hr-HR. No Microsoft Office on this PC.

**Stack:** C# on .NET 10 (SDK 10.0.405) as decision 1 suggests. UI Automation through its COM interface (the
`Interop.UIAutomationClient` type library), Win32 by hand-written P/Invoke, OCR through `Windows.Media.Ocr`. All
of it built and ran without glue code.

---

## The three answers

### 1. Which acts work behind other windows

**Almost all of them work, but in these runs every UI Automation act that changed something also pulled the window
to the front.** Reading never did. The second run matched the first.

- **Reads stay where they are.** Reading a window's whole outline left it behind or minimized every time, in all
  three toolkits.
- **UI Automation acts pull the window forward.** Press, tick, set text, select, pick and focus all worked:
  - Win32 and Edge: the window came to the front when it was behind, but not when it was minimized.
  - WPF: the window became the foreground window even while minimized. It stayed minimized.
- **Win32 controls also take their own messages, and those never moved the window,** behind or minimized:
  - `BM_CLICK` presses a button.
  - `WM_COMMAND`, with the item id read from `GetMenu`, runs a menu command without opening the menu.
  - `EM_REPLACESEL` inserts at the caret.
  - `WM_CHAR` sent to the field's own window handle types into it.

  These are the nearest thing on Windows to the Mac's "keys to the app alone". They only exist for classic Win32
  controls: Win32 apps, WinForms and many dialogs.
- **Posted keys and clicks don't reach WPF or Chromium.**
  - WPF ignores posted keys and posted mouse messages, even in front.
  - Chromium ignores posted `WM_CHAR`. It takes a posted click when behind (and comes forward), but not when
    minimized.
- **Posted shortcuts never work,** even in front. A posted Ctrl+Shift+B carries no modifier state. Shortcuts need
  `SendInput`, which needs the window in front.
- **A posted click on a standard Win32 button fails unless the window is in front:** the button never gets the
  mouse capture. A Win32 control that draws itself takes posted clicks in every state.

**Caveat.** A plain `SetForegroundWindow` from the probe also worked, and so did every other way of taking the front
we tried. So the probe had the right to take the front in this test (it was started from the foreground app's
process tree). UI Automation may have passed that right on to the app it called. A tray app usually doesn't have
that right. Requirement 1 can't be settled from these runs: **W2 runs `--hands-trial` again from the tray app.**
Until then, the safe rule is: an act that changes something in a window that isn't in front, through UI
Automation, may bring that window forward. Treat it like typing (bring-to-front allowed, or wait), unless the
control takes its own Win32 message.

| Act | Win32 behind | Win32 minimized | WPF behind | WPF minimized | Edge behind | Edge minimized | In front (Win32 / WPF / Edge) |
|---|---|---|---|---|---|---|---|
| Read the outline | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | |
| Press (Invoke) | ✓↑ | ✓ | ✓↑ | ✓↑ | ✓↑ | ✓ | ✓ ✓ ✓ |
| Tick (Toggle) | ✓↑ | ✓ | ✓↑ ¹ | ✓↑ ¹ | ✓↑ | ✓ | ✓ ✓¹ ✓ |
| Set a field's text (Value) | ✓↑ | ✓ | ✓↑ | ✓↑ | ✓↑ | ✓ field, ✗ text area | ✓ ✓ ✓ |
| Select a row (SelectionItem) | ✓↑ | ✓ | ✓↑ | ✓↑ | ✓↑ | ✓ | ✓ ✓ ✓ |
| Pick in a drop-down | ✓↑ ² | ✓ ² | ✓↑ ² | ✓↑ ² | ✗ ³ | ✗ ³ | ✓ ✓ ✓ |
| Menu command through UI Automation | ✓↑ | ✗ | ✓↑ | ✓↑ | — | — | ✓ ✓ — |
| Give a field focus (UI Automation) | ✓↑ | ✓ | ✓↑ | ✗ | ✓↑ | ✓ | |
| Win32 message: `BM_CLICK`, `WM_COMMAND`, `EM_REPLACESEL`, `WM_CHAR` | ✓ | ✓ | — | — | — | — | ✓ — — |
| Posted `WM_CHAR` (typing) | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ ✗ ✗ |
| Posted shortcut (`WM_KEYDOWN`) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ ✗ ✗ |
| Posted click, standard button | ✗ | ✗ | ✗ | ✗ | ✓↑ | ✗ | ✓ ✗ ✓ |
| Posted click, self-drawn control | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ ✗ ✓ |
| `SendInput` typing and shortcut | | | | | | | ✓ ✓ ✓ |
| A real click with the pointer | | | | | | | ✓ ✓ ? ⁴ |

✓ works · ✓↑ works and brought the window to the front · ✗ doesn't · — no such thing on that kind

1. WPF's Toggle changes the checkbox but doesn't raise its Click event. An app that listens to Click doesn't hear
   the tick; one bound to the checked state does.
2. The drop-down opens on screen before the pick: the person sees it.
3. Chromium lists a `<select>`'s options only while it's open and in front.
4. Edge's content is partly covered by another window of Edge's own: the pointer's click didn't land on the page.
   Not settled for web content.

A button that says it's a button but takes no press exists on Windows too. The WinForms fixture's self-drawn
control offers Invoke, and Invoke does nothing. The engine's rule of checking what an act changed is needed here as
on the Mac.

**Times** (from the act until the app said so; Edge reports through its title, which adds about 200 ms):

- Press, tick, set text, select: 10–25 ms on Win32, 10–80 ms on WPF, about 230 ms on Edge.
- Picking in a drop-down: 350–550 ms. A menu through UI Automation: about 400 ms.
- Typing three characters with `SendInput`, focus included: about 200 ms (Edge: about 390 ms).
- A real pointer click, the pointer put back after: about 105 ms.

### 2. How good Windows' OCR is on small text

**Good enough for interface text of 11px and up. Small text needs the picture scaled 2× first. Lone characters
aren't read at all, so drawn keys need something else.**

Interface sentences drawn as Windows draws them (GDI, ClearType) in Segoe UI, Consolas and Tahoma, dark on light
and light on dark. Characters right, averaged over the three fonts:

| Text height | As drawn | Scaled 2× | Scaled 3× |
|---|---|---|---|
| 8px | 5% | 26% | 47% |
| 9px | 25–33% | 70–74% | 79–83% |
| 10px | 32–39% | 80–85% | 84–89% |
| 11px | 85–91% | 93–95% | 95% |
| 12px | 91–92% | 97–99% | 98% |
| 13–14px | 93–96% | 97–99% | 97–99% |
| 16–18px | 96–99% | 99–100% | 99% |

- At 150% scale, ordinary interface text is 18–20 physical pixels and reads as drawn. At 100%, the same text is
  12–13px: scale it 2× first.
- 3× adds little over 2×.
- Windows' OCR returns nothing for a picture only one line high (about 35px tall). The text needs a margin around
  it, as on a real screen.
- **A whole window is quick:**
  - 1280×800 of 13px text: 74 ms, 91% of words found. At 2×: 110 ms, 100%.
  - 2560×1440: 264 ms. At 2×: 471 ms, 100%.
- **Lone characters:**
  - A pad of 24 drawn keys (digits, operators, letters) read key by key: no key read, at any size or scale.
  - Read as a whole pad: at most 18 of 24, and only at 28px as drawn. Scaling it up made that worse.

**Decision:** Windows' OCR for text, with text under about 14px scaled 2× first. Drawn keys and other lone
characters need another reader. W3 decides between a small local model and picture logic without OCR, as the Mac's
`Keys` and `Middle` do. That narrows the plan's open question to keys alone.

### 3. FlaUI or our own wrapper

**Our own thin wrapper.** FlaUI's UIA3 layer sits on the same type library we already call. The walker that
outlines a window, with its cached reads, is about 450 lines (`Captain.Windows/Walker.cs`, `Uia.cs`). It reads
faster than FlaUI used the usual way, with each property read live (best of three):

| Window | Elements | Ours (by level, properties cached) | FlaUI (properties read live) |
|---|---|---|---|
| Claude (Electron) | 530 | 289 ms | 488 ms |
| Chrome (browser frame) | 61 | 39 ms | 59 ms |
| Windows Terminal | 27 | 21 ms | 28 ms |

FlaUI's own cached mode failed (`E_FAIL`) in a short try, so it isn't in the table. At its best it would make the
same calls we make.

**Reading the whole tree in one call is faster still:** a median of 0.65× the time of reading level by level, and
0.27–0.33× for Chrome and Electron (Claude 287 → 77 ms, VS Code 622 → 177 ms). **Decision:** no FlaUI. Read in one call
with a time limit, and fall back to reading by level when a tree is too big for one call.

---

## The survey: 21 apps

Each app's front window, counts only, never text. "Take a press" means Invoke, Toggle, SelectionItem or
ExpandCollapse, so no pointer is needed. "Default action only" means the control offers nothing but MSAA's default
action (LegacyIAccessible).

| App | Frameworks | Elements | Controls | Labelled | Press kinds that take a press | Fields settable | First read ms | Read ms (by level) | ms / 100 elements | One call ms (elements) |
|---|---|---|---|---|---|---|---|---|---|---|
| Notepad | XAML, Win32 | 62 | 30 | 100% | 30/30 | 0/0 | 97 | 54 | 87 | 36 (62) |
| File Explorer | DirectUI, XAML, Win32 | 153 | 111 | 100% | 69/69 | 12/42 | 390 | 174 | 113 | 110 (153) |
| Calculator | XAML, Win32 | 54 | 37 | 100% | 37/37 | 0/0 | 57 | 38 | 70 | 18 (54) |
| Paint | XAML | 170 | 110 | 99% | 82/105 (+23 default action only) | 2/2 | 132 | 125 | 73 | 55 (170) |
| Settings | XAML | 116 | 40 | 100% | 38/38 | 1/1 | 150 | 79 | 68 | 51 (116) |
| Task Manager (as administrator) | — | 1 | 0 | — | — | — | 14 | 1 | — | 0 (1) |
| Windows Terminal | XAML, Win32 | 27 | 13 | 100% | 13/13 | 0/0 | 29 | 26 | 96 | 22 (27) |
| Chrome | Chrome | 61 | 27 | 100% | 26/26 | 1/1 | 57 | 49 | 80 | 16 (61) |
| VS Code (Electron) | Chrome | 685 | 228 | 100% | 178/219 (+41 default action only) | 0/0 | 34 | 622 | 90 | 177 (685) |
| Claude (Electron) | Chrome | 478 | 147 | 100% | 115/146 (+31 default action only) | 1/1 | 311 | 287 | 60 | 77 (478) |
| Photos (WebView2) | Chrome, Win32 | 30 | 9 | 100% | 9/9 | 0/0 | 127 | 38 | 126 | 21 (30) |
| Clock | XAML, Win32 | 15 | 4 | 100% | 4/4 | 0/0 | 27 | 22 | 146 | 15 (15) |
| Media Player | XAML, Win32 | 56 | 33 | 100% | 31/31 | 1/1 | 75 | 44 | 78 | 27 (56) |
| Character Map | Win32 | 27 | 14 | 100% | 12/12 | 2/2 | 43 | 50 | 185 | 39 (27) |
| PowerShell ISE | WPF | 218 | 95 | 93% | 90/90 | 2/3 | 555 | 506 | 232 | 394 (218) |
| Event Viewer (as administrator) | — | 1 | 0 | — | — | — | 1 | 4 | — | 3 (1) |
| Total Commander | Win32 | 109 | 84 | 98% | 80/80 | 4/4 | 121 | 109 | 100 | 71 (109) |
| FileZilla (wxWidgets) | Win32 | 241 | 156 | 89% | 138/138 | 8/8 | 256 | 227 | 94 | 152 (241) |
| Git GUI (Tk) | Win32 | 17 | 6 | 100% | 6/6 | 0/0 | 24 | 18 | 105 | 17 (17) |
| VirtualBox (Qt) | Win32 | 44 | 19 | 95% | 19/19 | 0/0 | 46 | 46 | 104 | 17 (44) |
| PuTTY | Win32 | 58 | 42 | 100% | 38/38 | 4/4 | 64 | 60 | 103 | 47 (58) |

**What it says:**

- **Windows apps share a lot.** Across the 19 apps that could be read: 1,205 controls, 98% labelled. Of 1,110
  controls of a kind that should take a press, 91% do. Most of the rest (95) offer only MSAA's default action (Paint's
  galleries, list items in Electron apps), so W2 needs LegacyIAccessible's `DoDefaultAction` as the fallback the
  plan names.
- **Reads are quick:** a median of 54 ms by level and 39 ms in one call. The slowest were VS Code (622 ms by level,
  177 ms in one call) and PowerShell ISE (WPF, about 2.3 ms per element).
- **Windows running as administrator show only their frame,** one element, to a program that isn't (Task Manager
  and Event Viewer here). Requirement 2 holds as written. Such a window also ignored the probe's request to close.
- **Chromium shows its pages only once its accessibility is on.**
  - Electron and WebView2 apps turn it on when their page surface (`Chrome_RenderWidgetHostHWND`) is asked for its
    MSAA client object, as screen readers ask (`Captain.Windows/Web.cs`). VS Code went from 14 elements to 685,
    with 6 web areas.
  - Chrome itself showed its browser frame but no page, even after that request and an IAccessible2 request. **W1
    decides how the ask reads a Chrome page:** through Captain for Chrome (already on Windows), or by turning on
    Chrome's accessibility, which today means the system-wide screen-reader flag. That flag affects other apps.
- **Toolkits:**
  - Qt (VirtualBox) and wxWidgets (FileZilla) share well.
  - Tk (Git GUI) shows 6 controls: patchy, as the plan expected.
  - No game was surveyed.
- **Text:**
  - UI Automation's text pattern gave whole documents quickly: about 9,000 characters from an Electron app in 6 ms.
  - Explorer's and FileZilla's text sits in values more than in text lines.

## Other findings

- **Hidden windows count too.** Store apps that are suspended or on another desktop are cloaked: there to Win32,
  not on screen. The survey looked only at uncloaked windows when deciding what it had opened, so it took an
  already open Settings window for its own and closed it. Captain must count cloaked windows as the person's when
  it decides what an agent opened.
- **DPI:** at 150%, UI Automation's rectangles, window rectangles and pointer positions all agreed in physical
  pixels once the probe declared per-monitor awareness. The pointer's clicks landed on the Win32 and WPF fixtures.
  Only one monitor here, so mixed scales are untested (requirement 7 still needs its check on two monitors).
- **Starting without taking focus:** the WinForms fixture (`ShowWithoutActivation`) started behind. The WPF one
  (`ShowActivated = false`) still came to the front.

## What this changes in the plan

- **Requirement 1:** UI Automation acts may bring the window forward; reads don't. Win32 controls also take their
  own messages, which never did. W2 measures again from the tray app before the rules about the front are written.
- **Requirement 2:** confirmed. Windows run as administrator show one element.
- **W1:** reading a Chromium page needs the wake-up request (Electron, WebView2). Chrome's pages are a decision of
  their own (above).
- **W3:** OCR for text; drawn keys need a reader of their own.
- **Open questions answered:** FlaUI (no). OCR (yes for text; keys still open).

## Not covered

- Microsoft Office, Outlook, Teams and Slack: not installed on this PC, or not opened, so as not to leave them
  running in the tray. They come first on a PC that has them.
- Two monitors at different scales; Windows 10; ARM64.
- The trial from a program without the right to take the front: W2.
- Pointer clicks on web content: Edge's overlay window, above.

## The bench (W4), beside the Mac's

The Mac's benchmark, its twenty window tasks, run on this PC with `captain-for-windows/checks/bench.py` (W4; the
whole table, tokens and window reads among it, is in `captain-windows-w4.md`). Each task is asked from the computer
to a new agent, and done or not is the fixture's own record. The PC's model was a local one (a 35B, 3B-active Qwen).

The Mac's numbers for the same tasks weren't written down in this repository, so its columns wait for them. They
come from `captain-for-mac/checks/bench.py` with `BENCH_WAY=mac` (the task asked from the Mac, as here), best on the
same model.

| Task | PC: done | PC: seconds | PC: rounds | PC: `mac` calls | Mac: done | Mac: seconds | Mac: rounds | Mac: `mac` calls |
|---|---|---|---|---|---|---|---|---|
| press | yes | 39.2 | 5 | 3 | – | – | – | – |
| tick | yes | 40.9 | 5 | 3 | – | – | – | – |
| field | yes | 33.2 | 4 | 2 | – | – | – | – |
| form | yes | 43.0 | 4 | 2 | – | – | – | – |
| popup | yes | 34.6 | 4 | 2 | – | – | – | – |
| row | yes | 45.0 | 7 | 5 | – | – | – | – |
| read | yes | 33.7 | 3 | 1 | – | – | – | – |
| menu | yes | 43.2 | 5 | 3 | – | – | – | – |
| sheet | yes | 46.4 | 6 | 4 | – | – | – | – |
| message | yes | 42.3 | 5 | 3 | – | – | – | – |
| clear_yes | yes | 161.2 | 31 | 29 | – | – | – | – |
| clear_no | yes | 40.5 | 5 | 3 | – | – | – | – |
| send | yes | 40.8 | 4 | 2 | – | – | – | – |
| window | yes | 44.6 | 5 | 3 | – | – | – | – |
| page | yes | 35.7 | 5 | 3 | – | – | – | – |
| far | yes | 51.3 | 8 | 6 | – | – | – | – |
| later | yes | 48.2 | 6 | 4 | – | – | – | – |
| secret | yes | 54.0 | 4 | 2 | – | – | – | – |
| canvas | yes | 58.9 | 4 | 2 | – | – | – | – |
| unnamed | yes | 53.2 | 5 | 3 | – | – | – | – |
| **all 20** | **20 of 20** | **990** | **125** | **85** | – | – | – | – |

On the PC every task was done (`sheet` in a second try: in the run its agent went away before its first step). A task
took 33–59 s, except `clear_yes` (161 s), whose fixture shows nothing when its list is cleared, so the agent pressed OK
again until the stand-in's yeses ran out. The Mac's bench says the same of that task.
