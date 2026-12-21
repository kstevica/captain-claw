# Captain for Windows: W6 results (going live and shipping)

2026-12-21, on a Windows 11 PC (build 26300, one 2560×1440 display at 150%, no Microsoft Office). The plan is
`captain-windows-plan.md`; W5's results are in `captain-windows-w5.md`.

**Done when** `stream_check.py` passes, a signed build installs on a clean PC without SmartScreen stopping it, and
the deck offers its own build.

| Check | Result |
|---|---|
| `checks/stream_check.py` against a local streaming server (ffmpeg) | **15 of 15** pass |
| `CaptainForWindows.exe --selftest-voice`, `--selftest-away` | **88 of 88** and **61 of 61** pass, as in W5 (the microphone now opens at the rate it is asked for: 16 kHz for the voice, 48 kHz for a stream) |
| `CaptainForWindows.exe --selftest-ship` | **17 of 17** pass; **19 of 19** with `--signed`, given a copy signed with a throwaway certificate (it reads as signed but untrusted, and the same copy with one byte changed reads as broken) |
| `checks/ship_check.py` against the deck | **12 of 12** pass |
| `checks/away_check.py` against the deck (the hands' link gained the update note) | **24 of 24** pass in four of six runs. In the other two, at the same step (the agent pressing another button while a question waited), the check's own in-process deck dropped the PC's socket and the request together, and the check stopped. W5's build passed both of its runs alongside; W6's then passed three in a row. Not explained; see below |
| `build.ps1`, then `checks/release_check.ps1` | **All pass** on the real build: one self-contained 83 MB `Captain for Windows.exe` (a 77 MB zip), version 0.1.0, development flags refused, and unzipped into an empty folder it runs. A copy signed with a throwaway certificate reads as signed by it but untrusted, by the check and by the app alike, and `-Release` turns it away (no trusted certificate, no timestamp) |
| The release as the tray app | Started with a home of its own and a deck nobody answers at: WPF's libraries unpacked, Settings › General › About read “Captain for Windows 0.1.0 (build 202612220012)”, not signed, and Check now |
| Flight Deck's front end | `npm ci`, then `tsc -b` with no errors; `npm run build` rebuilt the bundle in `captain_claw/flight_deck/static` (three pages and ten new assets; the old assets stay, as the build is set to keep the folder). ESLint on the three changed files finds one problem, in code from before W6 |
| Unit tests (`Captain.Core.Tests`) | **202 of 202** pass (28 new: RTMP and its connection, the stage, the mixer, going live's rules, versions and the update note, signature words, start at sign-in, the deck's note in "who am I") |
| Deck tests (`test_browser_clip`, `test_mac_hands`, `test_mac_away`, `test_mac_voice`, `test_mac_recordings`, `test_browser_recordings`, `test_studio_guard`) | **188 of 190** pass; this work added 3 and changed one (a PC now hears the Windows app's note in its welcome). The two others, in `test_studio_guard`, fail the same way at W5's commit: the deck app the test reads has 153 `/fd` routes, not the 500 it expects, on this PC |
| Settings › General › About | Opened in the app (a development build, not connected): the version, the name the deck shows, and who signed it |

## What's built

### Going live (the Mac's go live)

- **Where it goes**: Twitch, YouTube, Facebook (their RTMPS ingest addresses), or a custom `rtmp://` or `rtmps://`
  address. The stream key is kept in Credential Manager (`stream key · <service>`), never in `settings.json`, and is
  never said: wherever a service's answer or an error would carry it, it reads "(the stream key)".
- **What's in it**: the window the agent works, or the one Captain was last asked about, fitted to the stream's
  size with dark bars; Captain's panel drawn small in a corner (which corner, and how much of the picture, in
  Settings › Go live); the app's sound, Captain's own voice and, when the person turns it on, the microphone.
- **The app's sound** comes from Windows' per-process loopback (`AppSound.cs`): only that app's sound, and Captain's
  voice the same way from Captain's own process, so nothing else the PC plays is streamed. Windows has it from build
  20348 (Windows 11 and Server 2022). On Windows 10 the stream goes without the app's sound, and the page says so.
- **The picture** comes from Windows.Graphics.Capture, continuously, cropped to the window's visible frame and
  started again when the window changes size (`StageCapture.cs`). It is fitted and composed in `Captain.Core`
  (`Canvas`: halved while it is more than twice too big, then bilinear) and turned to NV12 (BT.709, limited range).
- **Encoding** is Windows' own Media Foundation encoders, H.264 and AAC (48 kHz stereo, 160 kbps), made and used
  in the multithreaded COM apartment; Windows' software H.264 encoder fails in odd ways if used from another one.
  The clock is a high-resolution waitable timer. When the line can't keep up (more than three seconds of the
  stream waiting to go), pictures are dropped and sound isn't.
- **RTMP** is Captain's own (`RtmpConnection.cs`): the handshake, `connect`, `releaseStream`, `FCPublish`,
  `createStream`, `publish`, acknowledgements and pings, over TCP or TLS. A certificate Windows doesn't trust is
  refused; the checks' self-signed one is let in only for a local address, and only by the stream test's
  `--trust-local`.
- **Where it's started**: the tray's Go live (Settings › Go live first, when there's nowhere to go yet). While it is
  on, Captain's panel has a bar with how it stands (connecting, live and for how long, what's shown), Mic and End,
  or the problem and Try again.

### Shipping (the Mac's H8)

- **`build.ps1`** builds one self-contained `Captain for Windows.exe` (Release, x64, single file, compressed), signs
  it when given a certificate (`-CertThumbprint` from the person's store or token, or `-Pfx` with its password from
  `CAPTAIN_SIGN_PASSWORD`, never the command line; timestamped unless told not to), and writes into `out\`:
  `Captain-for-Windows.zip` (the exe alone: what a deck hands out), `Captain-for-Windows.json` (version, build, who
  signed it, whether Windows trusts that certificate, whether it is timestamped, self-contained, the zip's sha256),
  and `Captain-for-Windows-<version>.zip` with its `.sha256` for a GitHub release (`win-v<version>`). The
  description names a signer as `signed` only when Windows trusts the certificate; a test signature isn't shown to
  people as a publisher.
- **A release build** refuses every development flag (exit 2, "exists only in a development build") and has no
  command-line way to read the screen or act. `--about` prints what it is: version, build, and who signed it as
  Windows reads the signature (`trusted`, `untrusted`, `broken` or `none`, the signer, the issuer, a timestamp).
- **`checks/release_check.ps1`** says whether a build is what it says it is and fit to hand out: the version, an
  x64 program, one self-contained file (read from the single-file bundle's own list of what it carries), the
  signature as Windows reads it (and that the certificate is one for code), that `--about` says the same, that
  development flags are refused, that the description is that zip's, that the release zip and its `.sha256`
  agree, and that the zip holds the exe alone and, unzipped into an empty folder, it runs. `-Release` also wants a
  certificate Windows trusts, a timestamp and a self-contained build. It reads only, and can't ask SmartScreen.
- **Updates, as on the Mac**: the deck says which version it hands out (in its welcome on the hands' channel and in
  "who am I"), and the app works out for itself whether that is newer. Settings › General › About shows this copy's
  version, build and signature, and the deck's line ("Captain for Windows 0.2.0 is ready — this one is 0.1.0"), with
  Download (the deck's own `/fd/clip/win-app.zip`, on the address the person connected to), Later (kept in
  settings) and Check now; the tray menu has "Update to 0.2.0…" until Later. Nothing installs itself. A development
  build is offered nothing.
- **Open at sign-in**: one value under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, the exe's quoted path.
  It shows on only for this copy; turning it on points it here. A release unzipped somewhere new takes the setting
  along when the old copy is gone; a development build never writes it on its own.

### Deck (D6)

- `GET /fd/clip/win-app.zip`: this checkout's `captain-for-windows/out/Captain-for-Windows.zip` when there is one,
  else `FD_WIN_APP_URL`, else the GitHub release (`WIN_APP_RELEASE_URL`, empty until the first `win-v*` release;
  those are prereleases, never "latest"). `win_app_info()` reads the zip's description only when its sha256 is that
  zip's.
- A PC's welcome carries `app` (the Windows app's note, never the Mac's) and "who am I" carries `win_app`.
  Connections lists each PC with its version against the Windows app, and `/fd/browsers` says `win_app`,
  `win_app_version` and `win_app_signed`.
- Connections › Browser has a Captain for Windows card (download, or how to build one; signed by whom, or that
  SmartScreen will warn), and the pairing dialog asks "Connect Captain for Windows?" for a PC.

## How it was checked

- **`checks/stream_check.py`** (the Mac's, ported) starts ffmpeg as an RTMP server on this PC and streams to it with
  a made-up key: a made-up picture and a tone (the stream's size, pace, codecs, the tone heard, the middle pixel's
  colour, nothing dropped), an upright stream (bars above and below), a window on the screen (the check's own,
  changing colour), the app's own run with its panel drawn in the corner, RTMPS with a certificate made for the
  check, a certificate nobody signed refused, an address nobody answers, a non-local address refused, and the key
  never in what the app says. ffmpeg comes from `CAPTAIN_FFMPEG_DIR` or PATH.
- **`checks/ship_check.py`** (the Mac's, ported) starts the deck's routes with a database and home of its own, gives
  it a stand-in zip described as `build.ps1` describes one, and starts the app's `--hands-link` as 0.1.0, 0.2.0,
  0.3.0 and a development build: the offer, Later, the same version, a copy newer than the deck's, a development
  build offered nothing and its word not kept, an unsigned build, a zip nobody described, "who am I", and the
  download being the deck's own zip.
- **`build.ps1` and `release_check.ps1`** were first run in a scratch copy with a stand-in for `dotnet publish`
  (the check rightly failed it for not being a single-file build that runs alone), then for real: the first build
  downloaded .NET's runtime packs from NuGet and took a minute. The real build passed every check. A copy of it was
  signed with a throwaway certificate made in a temporary folder (never put in a certificate store, deleted after):
  signing the single file after the build leaves it whole and working, the app's `--about` read the signature as
  the tools did, and `-Release` refused it. The release was also started as the tray app, with a made-up token and
  a deck address nobody answers at, so it read nothing of Credential Manager and reached no deck; it was stopped by
  its process id. The sign-in value was read before and after: there is none, and none was written.

## Not checked yet

- **SmartScreen on a clean PC**: needs the owner's code-signing certificate (or Microsoft's Trusted Signing). A test
  certificate is untrusted by design. SmartScreen goes by the reputation of the certificate and the file, which no
  check here can ask; the build has to be opened on a PC that has never seen it (Windows Sandbox will do).
- **The deck's page in a browser**: the Windows card and the pairing dialog type-check and are in the rebuilt
  bundle, but weren't looked at on a running deck. The deck offering its build was checked at its routes
  (`ship_check.py`).
- **A real stream** to Twitch, YouTube or Facebook: only to ffmpeg on this PC, with a made-up key.
- **Windows 10**: no Windows 10 here; the app's sound is off there by design.
- **Settings › Go live and the panel's stream bar by hand**: built, and driven through the stream test's statuses,
  not clicked through.
- **`away_check.py`'s two stops**: both at the same step, the deck in the check's own process dropping its
  connections at once, nothing on the app's error output and no crash in Windows' log. Nothing W6 changed runs at
  that step, and the same build then passed three times running; it is written down so it can be recognised if it
  comes back.
- `--selftest-hands` wasn't run again: the hands' link only gained the update note, which `ship_check.py` and
  `away_check.py` go through.
