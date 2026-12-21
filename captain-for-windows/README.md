# Captain for Windows

The Windows counterpart of Captain for Mac (`../captain-for-mac/`): ask about what's on screen, and lend the PC to
your own agents. The plan is `../docs/captain-windows-plan.md`. Every rule in `../captain-for-mac/README.md` holds
here unless the plan says otherwise.

**Where it stands: W0 (measuring).** There is no app yet: `CaptainForWindows.exe` is only the probe. The results
are in `../docs/captain-windows-w0.md`.

## Building

Needs the .NET 10 SDK on Windows 10 22H2 or Windows 11.

```
dotnet build CaptainForWindows.sln -c Debug
```

| Project | What it is |
|---|---|
| `src/Captain.Windows` | The Windows layer: UI Automation (its COM interface, through the `Interop.UIAutomationClient` type library), the outline walker, input, window handling, OCR |
| `src/Captain.Fixture` | Test windows of known controls that write down what happened to them: `--kind forms` (classic Win32 controls and a real Win32 menu bar) and `--kind wpf` |
| `src/CaptainForWindows` | The app. In W0 only the probe flags below |

Both executables declare per-monitor DPI awareness (v2) in their manifests, so UI Automation's rectangles, window
rectangles and pointer positions are all in the same physical pixels (requirement 7).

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
