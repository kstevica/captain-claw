# Captain for Windows: W3 results (pictures, drag and drop, files)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%, no Microsoft Office). The plan is
`captain-windows-plan.md`; W2's results are in `captain-windows-w2.md`.

**Done when** the canvas fixture is worked by ref, by name and by point, with the same refusals as on the Mac, and
the drag-and-drop pad checks pass.

| Check | Result |
|---|---|
| `CaptainForWindows.exe --selftest-hands` | **243 of 243** pass: W2's 116, and 127 new ones |
| …of them the canvas (`--only canvas`) | **74 of 74**: worked by ref, by name and by point, with the Mac's refusals |
| …and the drag pad (`--only pad`) | **26 of 26** |
| …files and the link (`--only files,link`) | **27 of 27** |
| `checks/channel_check.py` against the Windows binary | **37 of 37** pass: files through the deck, and a picture in the answer |
| Unit tests (`Captain.Core.Tests`) | **126 of 126** pass (60 new) |
| Deck tests (Mac, browser, turn-source, ledger, playbook and tool tests) | 569 pass (4 skipped); this work added 9. 14 fail, all of them also at W2's commit |

## What's built

### Pictures

- **The picture of a window** (`Captain.Windows/Pictures/WindowPicture.cs`). It comes from Windows.Graphics.Capture
  when borderless capture is allowed, and from PrintWindow otherwise. It is taken of the window alone, never of the
  screen, so what lies over the window isn't in it. Its frame is the window's visible frame (DWM's extended frame
  bounds). Points are 1/96 inch from the window's top-left corner, as on the Mac. At 150% a picture has 1.5 pixels
  a point. On this PC a canvas picture (604×467 pixels) was taken and read in 100–600 ms.
- **`see`** reads the picture with Windows' own OCR, in the languages the person has. The text comes in reading
  order, and a line whose words stand far apart (a row of buttons) is cut into pieces. Each piece gets a `t` ref
  that it keeps from one reading to the next, and the place on a grid of 1000 is given. The window's title bar is
  left out.
- **`look` in a window that shares little** (a canvas, a game, a remote screen) adds what a picture of it reads,
  after what its outline has. A window with an outline of its own isn't read from a picture. `find` looks in the
  picture when the outline has no such thing.
- **`shot`**: the whole window, one thing by its ref, or a region (in the last picture's pixels, or on a grid with
  `of`). With `marks` the refs are drawn on it, and with `grow` a thin strip comes with more of the window around
  it. A part is never pictured with less detail than the whole picture had.
- **Points in pictures**: `at` is a point in the last picture, or in another size of it (`of`). It is clicked with
  the real pointer, and then the person's pointer and the window in front are put back. A point that can mean two
  places with different things at them clicks neither, and names both.
- **Drawn keys** (`Captain.Core/Pictures/Drawn.cs`):
  - A click meant for a drawn button goes to its middle, found from the patch of colour its words sit on.
  - A point on the edge between two keys is refused (`between`).
  - A line read across several keys ("Keep Toss Hold") is cut into one piece per key.
  - A key drawn sunk into the page, beside others like it that stand out, is marked greyed out, and a press on it
    is refused (`off`) unless the very point is asked for (`exact`).
  - Words that say "delete" or the like need the person's yes, as an element's name does.
- **What changed**: each act in a window worked from its picture is followed by another picture. The two are
  compared in blocks of 8 dots, and only the parts that changed are read again. The answer says what changed, or
  that nothing in the picture did, and an act comes with a picture of the part it changed. A window still changing
  after the act (an animation) is said to be.

### Drag, drop, zoom and the wheel

- **`drag`** carries a thing from a ref, a piece of text or a point to another one, by a distance, or into
  another window. The real pointer moves in small eased steps with the button held. The person's mouse always wins:
  before each step Captain checks that the pointer is still where it put it and that no real move came. When the
  mouse is moved by hand, the thing is put back and nothing is dropped. A drop on a place that says "Delete" needs a
  yes, and such a drag is never inside a batch. A window that lies over the end is named, and nothing is dragged.
- **`drop`** puts files from this PC onto a place in a window, from a drag source of Captain's own. A file that
  never leaves (below) is never dropped. A page in a browser may upload what is dropped on it, so that needs the
  person's yes. A place that takes no files is said to, and nothing is dropped.
- **`zoom`** is Ctrl with the wheel at a point by default, and the key is let go after it. `cmd`, as an agent
  used to a Mac writes it, is Ctrl here. `pinch` is two fingers on a touch device of Captain's own (synthetic
  pointer input). When a zoom changes nothing that can be seen, the other ways are named.
- **`scroll` with `at`** turns the wheel at a point, a notch at a time, sideways too.

### Files (requirement 6)

- **`put_file`** saves an agent's file in one folder, `Downloads\Captain` unless the person chooses another in
  Settings › Hands. It is saved under a name that can't leave that folder or hide, and never over a file that is
  there. It carries the Mark of the Web, so Windows checks it before it is first opened.
- **`get_file`** gives a copy of a file in that folder without a question. With no path it lists the folder. A file
  anywhere else is asked for each time, also when the other questions are switched off.
- **At most 8 MB** each way. Files are never passed inside a batch.
- **"Agents can pass files to and from this PC"** in Settings › Hands, with the folder beside it.
- **What never leaves, whatever is answered**: `.ssh` and the like, key and credential files (`.pem`, `.pfx`,
  `.kdbx`, `id_*`, `.env`, a small `.key` …), AppData as a whole (browser profiles among it), the Windows and Program
  Files folders, and the user folder as a whole. The folder for files can't be any of these, nor anything above the
  user folder. A link is followed first: a link into AppData is AppData.
- **The record** says which file left and which arrived. A drop's record doesn't name the file.

## Deck: D4 and D5

- **D4, Windows playbooks.** There are 21, in `captain_claw/instructions/windows_playbooks/`. Each is keyed by
  program file (`exe: winword.exe`) or a Store app's id (`app_id:`). The apps are File Explorer, Word, Excel,
  PowerPoint, Outlook (new) and Outlook (classic), OneNote, Teams, Edge, Chrome, Firefox, Notepad, VS Code, Slack,
  Discord, WhatsApp, Zoom, Photos, Paint, Calculator and Acrobat.
  - `mac_playbooks.for_app` takes the program file and the computer's OS. A PC's answer carries the playbook of the
    program it came from, never a Mac's, and turbo does the same.
  - Before any answer, `playbook` gives both a Mac's and a PC's, each saying which it is.
  - The tests pin that:
    - every shortcut is one Captain for Windows takes, and none switches windows or uses the Windows key;
    - no playbook is written for an app on the never list;
    - every chat app says Enter sends.
- **D5, notes about apps.** `learned` keeps a note as `"Word (on Windows): …"`, tagged `pc-app-<app>`. A Mac's note
  stays `mac-app-<app>`, as it was. What was worked out on a PC comes back on a PC, and a Mac's on a Mac. Before any
  answer of a run, reading the notes gives both, each saying where it was kept.
- **Files from a PC.** Captain for Windows says `files: true` in its hello, so the deck sends it `get_file` and
  `put_file`. The person's pages say "Saved a file on the PC" and "Took a copy of a file from the PC". An older
  Captain for Windows is refused in the PC's words, and the first answer from a PC says its paths are Windows paths.

## What the runs turned up, and what was done about it

- **Numbers followed the PC's locale.** On this PC a file's size read "1,5 MB" in what agents are told, and so
  would the seconds an animation ran on. They are written the same everywhere now.
- **Changed places a block apart weren't joined**, though both the Mac's code and this one say they are. The test
  for it was the strict overlap, and blocks a block apart only touch. Now they are joined.
- **The first wheel notch was lost**: the app hadn't seen the pointer arrive. The pointer is moved there first, and
  the wheel turns 60 ms later.
- **A pinch came out at a third of its size** when the fixture measured it through WPF's manipulation events. The
  fixture now reads the touch frames itself, and a pinch in and out again comes back to within 0.5%.
- **A hand on the mouse during a drag** was noticed only after Captain's own next move. It is checked before each
  step now.
- **The title bar** counted as the canvas's named controls (the system menu, the caption buttons), and OCR read its
  title and the × glyph. Both are left out now.
- **The fixture's state file** was being replaced while the checks read it. The write now retries.
- **The full run** failed 2 checks that pass alone. An earlier section left "agents' windows in front" on, and the
  main window had been read already, so its look answered with what changed. The canvas checks now set what they
  need.

## How it was checked

- **`--selftest-hands`** runs W2's sections, then four new ones. They work the fixture's own windows only, and
  their pictures are of those windows only.
  - **The canvas.** A window that draws its text (a canvas with no outline of its own), worked:
    - by ref (`see`), by name (`press find=`) and by point (`at`, `of`, `exact`);
    - with drawn keys side by side, one greyed out;
    - with a yes before "delete", none inside a batch;
    - with the pointer switched off refused;
    - with the wheel, Ctrl+wheel and a pinch at a point.
  - **The drag pad.** A slider, a card and three zones: Inbox takes no files, Done does, and "Delete forever" needs
    a yes. It checks:
    - a drag by a distance, onto a thing, from a point to a point, and into another window;
    - a drop of files, and what is never dropped;
    - a hand on the mouse during a drag, and Stop during one.
  - **Files.** A folder of the checks' own:
    - put, get and list;
    - the Mark of the Web, and no file written over;
    - a file outside the folder asked for, a yes and a no;
    - what never leaves, the size limit, and batches;
    - the switch, the user folder refused as the folder, and the record.
  - **The link**: a picture travels in the answer, and an agent's path for it is dropped.
- **`checks/channel_check.py`** passes files through the deck and the real socket. The app gets a files folder of
  the check's own (`--hands-link --files`), never the person's Downloads. It checks:
  - a file put there arrives under a safe name, marked as from the internet;
  - a copy of it comes back without a question;
  - a key file is refused;
  - the person's pages speak of the PC.

  W2's check that a picture is refused now checks that a picture of the window comes back in the answer.
- **Deck tests** (each run with a home and data of its own):
  - D4: every Windows playbook reads well, keyed by program file, with no two claiming one app. Every shortcut is one
    Captain for Windows takes. None is written for an app on the never list, and every chat app says Enter sends.
    A PC's answer gets the PC's playbook only, and before any answer both are given.
  - D5: a note kept on a PC is tagged and worded as the PC's, and comes back on a PC only.
  - Files from a PC: sent to a PC that says it passes them, in the PC's words on the person's pages.
  - 14 tests fail. All 14 fail at W2's commit too (run from a checkout of it), so none comes from this work:
    - three failed in W2 as well: turbo's limits for a part of a turn, a Mac that hangs up during voice, and
      `botport.swarm` not installed;
    - the browser extension's own files (4 tests in `test_browser_clip`, `test_browser_hands`) and recordings (3);
    - the turn register (3) and a Mac recording's chat (1).
- **Unit tests**: the geometry of pictures and regions, drawn keys found on pictures painted dot by dot (a key's
  face, two keys side by side, a greyed-out key, a line across two keys), what changed between two pictures, and
  the file rules (requirement 6's cases, safe names, no file written over).

## Not checked yet

- **Real apps.** Drag and drop were checked on the fixture's pad only, not into Explorer, Outlook or a browser's
  page. The Office playbooks weren't checked against Office, which isn't on this PC.
- **A real agent** (`checks/agent_run.py`) wasn't run again for W3. Pictures and files were checked through the
  self-test and the channel only.
- **Keys drawn on the page itself.** Words on keys with no face of their own (a row of words on the backdrop) are
  left as one line, not cut per key. The canvas doesn't need it, and the Mac cuts them by its own reader's word
  boxes.
- **Pinch** reaches only apps that take touch input. The others are told to zoom with Ctrl and the wheel.
- **Requirement 7** (mixed-scale monitors) is still checked only at 150% on one display.
