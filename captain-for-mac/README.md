# Captain for Mac

What's on your screen, to one of your agents — from any app, not just the
browser. The Mac sibling of Captain for Chrome (`browser-extension/chrome/`);
it uses the same deck API (`/fd/clip/*`, `captain_claw/flight_deck/browser_clip.py`).

## Get it

Download it from GitHub — [Captain for Mac releases](https://github.com/kstevica/captain-claw/releases?q=mac-v&expanded=true)
(tags `mac-v*`, e.g. [`mac-v0.1.1`](https://github.com/kstevica/captain-claw/releases/tag/mac-v0.1.1)), or from your
deck: Connections → Browser → Download Captain for Mac (the deck's own build when it has one, else that release).
It needs a Flight Deck 0.8.8 or newer.

## Use

- **Ask**: hold **fn** alone for 3 s (key and time in Settings → Trigger), click
  the menu-bar icon, or the optional floating button. A ring by the pointer
  fills while the key counts; any other key cancels it, so fn shortcuts keep
  working.
- Captain reads the front app: its window's text through Accessibility (on
  screen first, the rest of the window after), **your selection — what you
  mean**, what's under the pointer (and the line around it), a screenshot when
  Settings → What it reads asks for one, and the screen image's text (OCR) when
  an app doesn't share its text. Each shows as a chip; switch any off before
  sending, or look at what was read (the eye).
- Type the task, or say it (mic button, or "Listen when Captain opens"; with
  "Send when I stop talking" a pause — or letting go of the held key — sends
  it). Empty = *Handle it*. One-click actions: Explain, Summarize, Draft a
  reply, Improve, Translate, What's wrong?, Make tasks, Remember, Save it.
- The agent's steps and answer show in the panel; **Copy** or **Paste into
  <app>** puts it back where you were; ask follow-ups about the same capture.
- Captures go to the **screen-clips** shared folder
  (`vfs:screen-clips/<day>-<app>-<title>/`: screen.md, selection.md,
  screenshot.png, clip.json) and into the agent's own chat, as your words.

## Build

```bash
./build.sh            # → out/Captain for Mac.app + out/Captain-for-Mac.zip (universal, ad-hoc signed)
SIGN_ID="Developer ID Application: …" ./build.sh
```

Needs Xcode's Swift (macOS 14+). A deck running from a checkout that has
`out/Captain-for-Mac.zip` hands that out in Connections → Browser
(`/fd/clip/mac-app.zip`); any other deck sends people to the GitHub release
(`MAC_APP_RELEASE_URL` in `browser_clip.py`; `FD_MAC_APP_URL` overrides it, empty
turns the download off).

## Releasing a new version

A release of its own, never "latest" (the desktop app reads latest for its updates):
bump `VERSION` in `build.sh` (and `CFBundleShortVersionString` follows), build, then

```bash
gh release create mac-v<version> --target <commit> --title "Captain for Mac <version>" --prerelease --latest=false \
  Captain-for-Mac-<version>.zip Captain-for-Mac-<version>.zip.sha256 Captain-for-Mac.zip
```

and point `MAC_APP_RELEASE_URL` at the new tag. A `mac-v*` tag doesn't start
build-binaries.yml (that one runs on `v*`).

## Permissions

Accessibility (read the screen, the selection, the held key) — required.
Screen Recording (screenshot, OCR), Microphone and Speech Recognition — only
for those features. Settings → Permissions shows each. macOS ties them to the
app's signature, so an ad-hoc build asks again after every rebuild.

## Checking it

Reading the screen or acting from the command line exists in a debug build only (`swift build`, then
`.build/debug/CaptainForMac <flag>`). The app `build.sh` makes refuses every flag below except
`--selftest-hold`: a flag is something any program on the Mac can pass, and the app's permissions would
answer it.

- `--probe 2 [--app <bundle id>] [--shot window|screen --ocr accurate|fast] [--doc]`
  reads the screen once and prints what it got (timings, tree stats).
- `--selftest-hold` — the hold-key logic on synthetic events.
- Hands plan H1 + H2 (looking and acting, and the person staying in charge of it; no agent can reach it yet):
  `--selftest-hands [--no-front] [--verbose]` opens the fixture window as its own process and works it.
  Every act is checked against the fixture's own account of what happened to it, and every rule of the gate
  against what it must refuse: off until switched on; app by app (Never / Only now / Always, per agent);
  the never list (password managers, the system's prompts and settings, this app, the Flight Deck's pages);
  a yes before anything that can't be taken back, never inside a batch; the person's own click pausing the
  agent; Esc twice stopping it until the person lets it again; the frame on the window; the record, which
  never holds what was typed. The test answers the questions through a stand-in and keeps nothing: the
  person's own answers and clipboard are neither read nor changed. It ends with real clicks on the fixture
  and on the question window (`--no-front` skips those). Exit code 0 when every check passes.
  `--act '<json>'` runs one request (`{"action": "look", "app": "Calculator"}`; a batch counts as one) and
  `--act -` takes a request per line on stdin and answers each on a line; `--plain` prints the words only.
  The gate is the real one: without `--on` the person's switch in Settings decides; `--on` acts as switched
  on and keeps nothing; `--allow <bundle id,…>` counts those apps as answered "Only now"; `--agent <name>`.
  Actions: `apps`, `look`, `find`, `press`, `tick`, `set_text`, `type`, `keys`, `menu`, `select`, `scroll`,
  `show`, `open`, `wait`, `shot`, `clipboard`, `batch` (up to 10 steps; a step can carry `then`: what must
  be true after it). An element is named by `ref` (from look or find) or by `find` (what it's called).
- Hands plan H0 (measuring, before agents can act on the Mac):
  `--outline <bundle id>` prints a window as an outline of things to point at (refs, roles, labels);
  `--survey <bundle id,…> [--launch]` reads each app's front window and prints counts only (no text):
  read time before and after the on-screen-first change, controls, how many have a label, which take a press;
  `--hands-trial [--chrome] [--no-front]` opens a fixture window of its own (`--fixture`) and tries each way
  of acting on it — in the back, minimized, hidden, in front; `--chrome` also in a throwaway Chrome.
- `CAPTAIN_FOR_MAC_NO_BROWSER=1 CaptainForMac -deckURL <deck> --selftest "<task>" --followup "<q>" --pair --out <dir>`
  — pair, capture, send, follow the run, follow up; panel snapshots in `<dir>`.
  `-deckURL` is read for that run only; with `CAPTAIN_FOR_MAC_NO_BROWSER` the
  token isn't written to the Keychain. `CAPTAIN_FOR_MAC_TOKEN` sets one directly.
