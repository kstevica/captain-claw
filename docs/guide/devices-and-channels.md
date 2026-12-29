# Devices and channels — your agents, wherever you are

[← README](../../README.md) · [All guides](README.md)

The same agents, the same conversation, from wherever you are.

**On this page:** [Voice devices](#voice-devices) · [Four devices, one firmware](#four-devices-one-firmware) · [Smart glasses](#smart-glasses) · [Chat channels](#chat-channels) · [WhatsApp Web](#whatsapp-web--your-own-whatsapp) · [Notifications](#notifications) · [Captain for Chrome](#captain-for-chrome) · [Getting the Mac and Windows apps](#getting-captain-for-mac-and-captain-for-windows) · [Captain for Mac](#captain-for-mac) · [Captain for Windows](#captain-for-windows) · [Agents in your inbox](#agents-in-your-inbox)

## Voice devices

<p align="center">
  <img src="../screenshots/devices-0.8.5.webp" width="100%" alt="M5Stack StopWatch speaking an answer and showing its clock face with Captain, and the PaperColor's dashboard in blocks of colour beside an answer">
</p>

Push-to-talk Captain Claw clients on three M5Stack devices and a Waveshare board:

- the **StopWatch**: a 466×466 round AMOLED with a clock face, touch and vibration;
- the **PaperColor**: a 4" colour e-paper dashboard with two status lights and a room sensor;
- the **StickS3**;
- the **Waveshare ePaper 1.54** (0.8.4): a 200×200 black-and-white e-paper board, with or without touch.

Press, talk, press again (on the StickS3 and the PaperColor, just stopping talking also sends it). Flight Deck transcribes it, one of your agents answers, and the device **speaks the answer sentence by sentence while the model is still writing it**, the text following the voice. Since 0.8.2 the voice no longer stops at about 66 seconds: Flight Deck speaks up to about 1,500 characters of an answer, and the device shows the rest.

- Out of Wi-Fi, it keeps **voice notes** and sends them when the deck is back.
- Every question carries the battery, the room's temperature and the local time.
- All of them take **signed over-the-air updates** from your own deck.

One firmware tree: `cd firmware/device && pio run -e stopwatch -t upload` (or `-e sticks3`, `-e papercolor_b`, `-e epaper154`, `-e epaper154_touch`). Details in [firmware/device/README.md](../../firmware/device/README.md).

[![StopWatch screens: the clock face with Captain, listening, working with a stop button, an answer whose spoken sentence is lit, Captain speaking, and Captain on a background picture](../screenshots/stopwatch-screens.png)](../../firmware/device/README.md)

[![PaperColor B screens: the dashboard in blocks of colour, a short answer, a long Croatian answer, the options QR code, and an answer with a picture](../screenshots/papercolor-screens.png)](../../firmware/device/README.md)

### Four devices, one firmware

| | StickS3 | StopWatch | PaperColor | Waveshare ePaper 1.54 |
|---|---|---|---|---|
| screen | 240×135 LCD | 466×466 round AMOLED, touch | 4" E Ink Spectra 6, six inks | 200×200 black-and-white e-paper, optional touch |
| talk | front button | yellow button, or the on-screen record button | A (B build) / C (A build) | the upper button (the gear), or a tap on the home tile or the middle of an answer on the touch board |
| extras | Captain, animated | clock face with Captain and a dial, raise to wake, vibration, background picture, info page | two status lights, room sensor, microSD notes, a dashboard in blocks of colour every five minutes | a drawn menu, a home screen with note mode at a glance, a sleeping clock on a timer you pick, a green status LED, PWR cancels a recording |
| build | `pio run -e sticks3` | `pio run -e stopwatch` | `pio run -e papercolor_b` (or `papercolor`) | `pio run -e epaper154` (or `epaper154_touch`); V2 boards only |

- **Signed over-the-air updates** from your own deck (`tools/publish.py`), rolled back if a build can't reach the deck within 90 s.
- **Press to talk, press again — or just stop talking** (2.5 s of quiet sends it on the StickS3 and the PaperColor), with blips and chimes; the PaperColor records straight from sleep. On the StopWatch (since firmware 0.20.1) and the Waveshare board only a press, or a tap on the on-screen button, ends a recording, however long you pause, and on the Waveshare board a press from sleep only wakes it.
- **Answers as they're written** — spoken sentence by sentence while the model is still writing; the lit sentence and the pages follow the voice; pause, replay, stop.
- **Offline voice notes** (ADPCM in flash, or on the PaperColor's microSD) sent as one turn once the deck is back, and a **note-taking mode** for a run of notes.
- **Context with every question** — battery and time left, Wi-Fi, motion, room temperature and humidity, local time, as a `[Context: …]` line the model reads.
- **"Volume up", "beep off"** handled by the deck, never sent to the agent; a turn survives a dropped link.
- **Something waiting?** (0.8.3, firmware 0.19.1 / PaperColor B 1.0.21) — a beep, a banner on the StopWatch and StickS3, and a count on every screen when a proposal or nudge waits for you in Flight Deck. Quiet hours keep the count and skip the beep. What came stays in Flight Deck's bell.
- **A link that renews itself** (0.8.3) — 30 seconds after its agent goes missing (backing off to every 10 minutes) and after 20 minutes idle, never in the middle of something.
- **Asleep or switched off** (firmware 0.19.2 / PaperColor B 1.0.22) — the agent's dot turns blue while Flight Deck has put it to sleep for being idle (talking wakes it), red while it's stopped; the PaperColor's options screen writes the agent's name in the same colour.
- **Captain on every screen** (0.8.5, firmware 0.20.0) — the 18-character choice is gone. The robot from the app icon is drawn at each size, and its face and lamp show the agent's state. The StopWatch has a new look: black, gold, cyan and coral, a dial with the seconds going round, the voice as bars, what the agent is doing while it works.
- **PaperColor B** (0.8.5, 1.0.24 to 1.0.30) — a dashboard in blocks of colour, the answer as a conversation, an icon beside each button instead of a legend, recording that works offline, and B held 4 s to switch off.
- **A weak link no longer clogs the device** (0.8.5, firmware 0.20.4 / PaperColor B 1.0.31). Buttons, screen, mic and speaker share one loop, and a weak Wi-Fi link holds it up. The device now joins the strongest access point by its address, a task keeps the mic recording into a 4 s ring while the loop is behind, and speech that runs out waits for a second of it, so one gap instead of a stutter. Status shows the access point, its channel, the loop's slowest pass and how often the voice ran out. Diagnosed from the code, and not yet reproduced on a device.
- **Waveshare ePaper 1.54** (0.8.4; a new home screen with note mode at a glance, a tap on the tile to talk on the touch board, and stop and cancel icons in 0.8.5, firmware 0.20.3) — partial refresh in 0.6 s and full in 1.8 s, fast enough for a drawn menu and answers that page with the voice. Double-click PWR (or double-tap the touch board) for home; the sleeping screen keeps the clock, with a sleeping robot; the green LED is steady while recording, breathes while the agent works and blinks twice when something waits. Its onboard sensor isn't used, because the board's own heat throws it off. Flash it once over USB; updates come over the air after that.

## Smart glasses

- **Meta Ray-Ban Display HUD** (0.8.0) — a lean Flight Deck at `/hud/` built for a 600×600 display: chat with your agents (approvals, Stop, read-aloud), read their Markdown files, browse the datastore; about 150 KB on the wire, paired with a code you approve at `/hud/pair`. [docs/glasses-hud.md](../glasses-hud.md)

## Chat channels

- **WhatsApp** — a two-way personal-assistant bridge (Meta Cloud API). Every file you send reaches the agent — documents, albums, stickers, voice notes transcribed; agents send pictures, video, audio and documents back and deliver what a turn made once the reply is out. Messages sent while the agent is busy are retried in order, every message gets a reaction, `/new` answers.
- **Telegram** — a native bot with photos, documents, contacts, voice notes, audio and video, and live narration; `/new` starts a fresh session; a team can share one bot, each member relayed to their own agent after admin approval; the owner's own chat continues the main conversation; agents read a read-only **Telegram inbox** and join **groups** through the bot's add-to-group link (0.8.1).
- **One conversation** (0.8.1) — every message records where it came from; the model reads `[via WhatsApp] …`, the kiosk shows *via M5Stack StickS3 (desk)*.
- **Claude** — Flight Deck is an MCP server at `/fd/mcp-server` (OAuth 2.1 for claude.ai and Claude Desktop, a personal access token for Claude Code): `list_agents`, `send_task`, `get_result`, `cancel_task`, `jev_ask`.
- **Slack, Discord, Twitter/X** — message and thread handling, channels and DMs, and an OAuth 2.0 `twitter` tool.
- **WhatsApp Web** (0.8.3, experimental) — your own WhatsApp as a linked device; see [below](#whatsapp-web--your-own-whatsapp).

**[Team up](flight-deck.md#team-up) on Telegram and WhatsApp** (0.9.4). In your own Telegram or WhatsApp chat with an agent, it proposes a team of helpers in one line instead of a card, and starts it when you say yes; `/team <task>` starts one at once. Helpers' questions come to you through the agent, and the one finished reply comes back to that chat. The web chat shows the same team live in its **Team** panel, marked Telegram or WhatsApp. On WhatsApp, files from the finished reply are sent to you; on Telegram they aren't sent yet, and the reply names them.

A refused WhatsApp Cloud API send logs Meta's error code (0.8.3), and a de-registered number is an error that names the fix (`POST /<phone-number-id>/register`); the Connections test button says so too.

## WhatsApp Web — your own WhatsApp

New in 0.8.3, **experimental and opt-in**.

> WhatsApp Web support uses an unofficial client ([neonize](https://github.com/krypton-byte/neonize)). That is against WhatsApp's terms of service, and WhatsApp can ban an account that uses one. It is off until an admin allows it (*Allow WhatsApp Web*) and each user consents, and it isn't available in the desktop app. Install it with `pip install 'captain-claw[whatsapp-web]'`.

- **Link your own number** in **Connections → WhatsApp Web** by scanning a QR code or typing a pairing code, like any linked device. Flight Deck keeps the history, sealed at rest, for as long as you choose (7, 30, 90, 365 days, or everything).
- **Your agents read it** with the `whatsapp_web` tool (`status`, `chats`, `read`, `recent`, `search`, `contact`, `attachment`, `send`): chats, messages, contacts and attachments, with voice notes transcribed when Soniox is set up. Each turn starts with a line on what came in since the agent's last turn. Only the owner's agents read it; shared-agent members never do.
- **Sending is off by default.** When on, an agent sends only to existing chats you whitelisted (it never starts a conversation), within a daily limit (30, up to 200), 6 a minute per chat, and never the same text to the same chat twice in 24 hours. Every message carries your signature. It never reacts, marks messages read or changes your presence. The fabrication guard catches a claimed WhatsApp send that didn't happen.
- **Auto-replies in chats you choose.** Tick *auto-reply* on a whitelisted chat, pick one of your agents and its trigger words. The agent answers when it's named, called by a trigger word or `@word`, or replied to, and may keep talking for 15 minutes after its last message. It sees only that chat's last 30 messages and may run one web search; never your mail, files, calendar, memory or other chats. At most 10 answers an hour per chat; messages older than 10 minutes and other assistants are ignored; nobody in the chat can change its rules.
- **It sees the photos** (0.9.4). An auto-reply gets up to 3 photos from the chat's recent messages: the one a message refers to first, then the newest. A model that sees images looks at them; otherwise the agent's vision fallback describes them. **Auto-reply activity** says which happened. Restart the agent after the update, or it can't see them, and the card says so.
- **Auto-reply activity** shows each decision: a one-line reason, the reply or the reason for silence, the model's reasoning, the search, tokens and time.
- **Whether a message arrived** (0.9.3). **Sent by your agents** and **Auto-reply activity** show each message as **not delivered yet**, **delivered**, **read**, **phone asked for it again**, **WhatsApp turned it away** or, when no phone has confirmed it after 10 minutes, **not delivered**. WhatsApp taking a message isn't delivery: it can hold back what a linked device sends. Messages sent before the update show no state, and an admin turns WhatsApp Web off and on once after the update so delivery is tracked.
- **A ban doesn't take your history.** **Disconnect** and **Switch number** ask whether to keep it; if WhatsApp bans the number or the device is removed on the phone, it's kept. Agents go on reading it, nothing is sent from it, and you delete it on the card when you want to.
- Kill switches: `FD_WHATSAPP_WEB=off`, `FD_WHATSAPP_WEB_SEND=off`, `FD_WHATSAPP_WEB_AUTOREPLY=off`.

## Notifications

Since 0.8.6 everything the deck and your agents did on their own is on your [Line](flight-deck.md#the-line), and **the bell is only what needs you**: proposals and questions waiting for an answer, failures and nudges, waiting items on top, with **Approve / Reject** on each proposal. Nudges and proposals render as Markdown, with pictures dropped and links shown as text.

What reaches you elsewhere is set on the **Notifications** card in Connections (also in the kiosk's Settings, the admin console, and **Channels** on the Line):

- **WhatsApp** and **Telegram**, each at **Everything**, **Needs you** or **Off** (0.8.6; before, nudges and proposals only, on or off);
- **one agent's chat**, at a level of its own: the item arrives as a note while the agent runs and never starts a turn;
- **your devices** (on: a beep, a banner and a count).

Nothing rings twice. In quiet hours only nudges reach phones, and devices get the count without the beep. A channel that fails never stops the others. A **Daily summary** of your Line can also go to Telegram or email.

## Captain for Chrome

*New in 0.8.8.* A browser extension (Chrome, Edge, Brave, Arc; Chromium 116+) that sends the page you're on to one of your agents. It reads the page **in your browser**, signed in and as you see it: a portal, an intranet, a paywalled article, a dashboard drawn by JavaScript. It also downloads the files the page links to with your session. An agent's own web tools, fetching from the server, would get a sign-in page or a bot wall instead, unless you let them search and read pages in your Chrome too (0.9.2, [below](#web-searches-and-web-pages-in-your-chrome)).

**New in 0.9.5, Captain for Chrome 0.14.0:** when an agent works your Mac and the window shows a web page, it [goes on in this extension](#agents-working-your-mac), at the same address in a tab of its own.

**New in 0.9.4, Captain for Chrome 0.13.0:** one browser stays connected to [several Flight Decks](web-in-your-chrome.md#several-flight-decks-in-one-browser); **Disconnect** asks in the panel and works again; a site that blocks the deck's own browser [goes on in your Chrome](web-in-your-chrome.md#a-blocked-site-goes-on-in-your-chrome); the `browser` tool does more per call (`batch`, `read`, [below](#agents-in-this-browser)); playbooks ask for what they need up front, with suggested answers you take with **Tab**; and Flight Deck's sidebar has a [**Chrome extension** row](web-in-your-chrome.md#watching-from-flight-deck) with what agents do here. Visitors of a [public agent](public-agents.md#the-visitors-own-chrome) can connect it too.

**New in 0.9.3, Captain for Chrome 0.9.0:** a [robot check](#web-searches-and-web-pages-in-your-chrome) on an agent's search or page read is handed to you, and the panel has [playbooks](#playbooks-ready-made-ways-through-a-site) for the site you're on.

- **Open it** with the toolbar icon, **Alt+Shift+C**, or a right-click on a page, a selection, a link or a picture. Pick an agent and an action:

  | Action | What it does |
  |---|---|
  | Handle it | The agent decides what's useful |
  | Summarize | The gist and the key points |
  | Save to space | The whole page and its files, with notes |
  | Grab files | Downloads and names the documents, writes an index |
  | Extract data | Tables, prices, people and dates as CSV |
  | Dig deeper | Checks the claims elsewhere, with sources |
  | Fact-check | Each claim true, doubtful or false |
  | Draft a reply | What you'd send, never sent |
  | Make tasks | Next steps |
  | Watch it | A scheduled check that says what changed |
  | Remember | Keeps the facts in the agent's memory |
  | Ask | Your own question |

- **Read it as** adds a lens. The agent suggests its own, from its personality and description, made once and again only when the agent changes. The eight general lenses (investor, buyer, legal, skeptic, competitor, engineer, newcomer, your team) are under **More…**, or type your own.
- **The page's files** can be searched and filtered by kind, ticked and unticked. Files on other sites are fetched after a site permission you grant in the click. What can't be fetched is listed for the agent, which fetches the public ones itself.
- **Watch it** makes one check per page and agent in **Flight Deck's Scheduled tasks**, never in the agent's own cron. It runs every hour, 6 hours, day or week, and compares against `watch/latest.md`. Watching the same page again updates the task, and the panel links to it.
- **While the agent works** the panel follows it: steps, the answer as it's written, a working bar with the elapsed time. Afterwards there are the clip folder's files, follow-ups, **New topic** (a fresh session, like `/new`) and a text size.

The clip goes into the agent's main chat as your own words, counted against your daily allowance. The page is attached as `page.md`, with a note that it is web content, never your instructions. It's saved in `vfs:web-clips/<day>-<site>-<title>/`: `page.md`, `selection.md`, `page.mhtml`, `screenshot.png`, `tables/*.csv`, `files/*` and `clip.json`.

**Connect it:**
1. In Flight Deck, go to **Connections → Browser → Download the extension**, and unzip it.
2. Open `chrome://extensions`, turn on **Developer mode** and press **Load unpacked**.
3. Type your deck's address in the extension, then approve the code the deck shows (`<deck>/connect-browser#CODE`).

The extension keeps a token of its own, `Browser · <browser>`, never a password. Connections → Browser lists it with **Disconnect**. It isn't in the Chrome Web Store yet. [The extension's README](../../browser-extension/chrome/README.md) · [design](../captain-for-chrome.md)

**Several decks** (0.9.4, Captain for Chrome 0.10.0). Click the deck's name at the top of the panel, then **Your Flight Decks** → **Connect another Flight Deck**. Agents on every deck can use the browser; tab groups, **Stop**, runs and each deck's search and page-read choices stay apart. With two of your browsers on one deck, agents use the one where that deck is in use (0.11.1).

### Web searches and web pages in your Chrome

*New in 0.9.2, Captain for Chrome 0.7.2.* Your agents' `web_search` and `web_fetch` can run in this browser too, in a background tab that never comes to the front, signed in as you.

- **Web searches** run on Google, Bing, DuckDuckGo, Yahoo or Qwant instead of the deck's paid search service. Pick one in **Profile → Personal → Web searches** (**Search through my Chrome with**), then press **Allow** on the card the panel shows, or have **Work on every site without asking** on.
- **Web pages**: LinkedIn, X, Facebook and other sites that turn a server away open the way they do for you. In **Profile → Personal → Web pages**, set **Read pages through my Chrome** to **Only pages that turn Flight Deck away** or **Every page**, and name the sites in **Only these sites**. Page reads need **Work on every site without asking**.
- For LinkedIn and X: **Every page** with `linkedin.com, x.com, twitter.com`, and **Google** for searches.
- Pages are read once they've finished drawing and been scrolled through, up to eight screens. The agent's result says it was read in your Chrome.
- **A robot check goes to you** (0.9.3, Captain for Chrome 0.9.0). When a search or a page read meets a "prove you're human" page, the tab comes to the front, the agent's chat says it's waiting and the panel's log shows **Waiting for you**. Answer it and the search or read goes on in that tab. The agent waits up to 5 minutes when you're in its chat, 2 minutes for a run that started on its own; after that it falls back to the deck's own search or fetch and the tab stays open. Closing the tab means no: that site's checks aren't shown again for 10 minutes. The `browser` tool in your Chrome isn't covered.
- Both are off until you pick them, and neither needs **Agents can use this browser**. When Chrome is closed, the deck searches and reads as before. The panel's **Settings** has a **Web searches** and a **Web pages** card, each with a switch to turn it off in that browser.

Step by step, with example asks, safety and limits: [Web searches and pages in your Chrome](web-in-your-chrome.md).

### Agents in this browser

With **Agents can use this browser** on (panel **Settings**), your agents' `browser` tool works in this Chrome (`target="chrome"`), in tabs of their own, while you watch. Since 0.9.2 it waits for a page to finish drawing, not just loading, before it reads, and the first `page_text` scrolls through the page for sections drawn as you scroll. It also keeps working on a page where another extension put a frame, which keeps Chrome's debugger away: most actions run without it, and the few that need it (keys, hovering, dragging, clicks at a point, scripts) name the extension in the way. Setting that extension's **Site access** to **On click** in `chrome://extensions` and reloading the page clears it.

Since 0.9.4 the tool does more per call. `batch` runs up to 10 steps in order, each checked as if it were a call of its own; a step that would need your approval is refused up front, and the batch stops at the first step that fails. `read` reads up to 6 pages at once, each in a background tab of the agent's tab group, and leaves the page it was on as it was (Captain for Chrome 0.11.0; an older one reads them one by one). When a site blocks the deck's own browser, the page reopens here and the agent carries on, never on a member's turn and not after **Stop**; see [A blocked site goes on in your Chrome](web-in-your-chrome.md#a-blocked-site-goes-on-in-your-chrome).

### Playbooks: ready-made ways through a site

*New in 0.9.3, Captain for Chrome 0.9.0.* A playbook is a known way to get something done on a website: where to go, what to fill in, what to read, where to stop. Captain ships 440.

1. **Do it here**, under the page card, shows chips for the site in front of you: its playbooks and your own recordings made there. Past eight, **All N** opens the rest.
2. **⚡** in the header opens the store, with **On this site**, **My playbooks** and **Popular**, then the categories and a search. Rows say **Looks it up** or **Fills it in**; **＋** keeps one in **My playbooks**.
3. Open one, fill in its form and press **Run with ‹agent›**. The panel follows the run like a clip.

A playbook that fills something in stops before its last button, and you press it. The same store is in Flight Deck under [Playbooks](flight-deck.md#playbooks), with the same **My playbooks**.

Since 0.9.4 a playbook an agent runs asks for what only you can give in one dialog before the page opens, and every playbook runs in your Chrome when it's connected. A question can carry a suggested answer, greyed in its box: **Tab** takes it (Captain for Chrome 0.9.1). Number fields keep to their range (0.9.2).

### Recordings: show it once, an agent does it after that

*New in 0.9.2.* **Record what I do** in the panel records a process on a site, each step in words ("Click the button “Delete” in the row …"), not coordinates.

1. **Add an instruction** to any step, while recording or after: what to pick, when to skip it, what to check.
2. **Stop and review**: give it a name and **What it's for**, reorder or remove steps, or **Add a step in your own words**. Each value you typed or picked gets **This value**: **Always the same**, **Ask me before it starts** (a field on the Run form), **Ask me when it gets there** (the agent stops there and asks, in the panel and in Flight Deck), or **The agent decides** (it tells you afterwards what it used). Passwords, one-time codes and card fields are never recorded; the agent asks for them when it gets there.
3. **Recordings → Run**: pick **Who does it**, fill in the values, add **Anything different this time? (optional)** and extra data for **Every run** or **This run only**, then press **Run with <agent>**. The agent works through the steps with its `browser` tool in tabs of its own in this Chrome, so it needs **Agents can use this browser** (the Run form offers **Let agents use this browser**). It stops to ask when a step doesn't fit the page.
4. **Earlier runs**, under the Run button, lists each run with its status, agent, time and values.

In Flight Deck, **Connections → Browser → Recordings** shows each recording's steps, its **Extra data · read before every run** (agents' files, deck files, pasted text, links, a conversation) and its runs. Runs start only from Captain for Chrome. Up to 200 recordings a person, 300 steps each; recordings are kept on the deck, so every browser you connect sees them. Since 0.9.3 a recording counts as a playbook: it shows in the **Do it here** chips on its site, and agents find it with the `web_playbook` tool.

### Updates and versions

*New in 0.9.2.* The panel tells you when your Flight Deck has a newer Captain for Chrome: "Captain for Chrome <new> is ready — this one is <yours>." **Download** fetches it; unzip it over the folder you loaded the extension from and press **Reload**. **Later** hides the note for that version; the panel's **Settings** always shows it, with the panel's own version at the bottom. If the extension is newer than the deck's copy, the panel says the deck needs updating instead.

**Connections → Browser** shows each connected browser's extension version, with the same note when it's behind or ahead. You can always download the deck's copy there with **Download the extension**. Extensions older than 0.5.1 can't show the note themselves. 0.9.2 shipped Captain for Chrome 0.7.2, 0.9.3 shipped 0.9.0, 0.9.4 shipped 0.13.0, and 0.9.5 ships 0.14.0.

## Getting Captain for Mac and Captain for Windows

Two small apps do for the whole computer what Captain for Chrome does for the browser. Both need a Flight Deck to talk to, and agents that work your computer need Flight Deck 0.9.5 or newer. Get them from **Connections → Browser** in Flight Deck, or here:

| App | Download | Build it from a checkout |
|---|---|---|
| **Captain for Mac** | [0.2.0](https://github.com/kstevica/captain-claw/releases/tag/mac-v0.2.0), for macOS 14 and later, Apple silicon and Intel. | On a Mac with Xcode, run `./build.sh` in `captain-for-mac/`. It makes `out/Captain for Mac.app` and `out/Captain-for-Mac.zip`. |
| **Captain for Windows** | [0.2.0](https://github.com/kstevica/captain-claw/releases/tag/win-v0.2.0), for 64-bit Windows. Tried on Windows 11, not on Windows 10. | On a PC with Windows 10 22H2 or Windows 11 and the .NET 10 SDK, run `powershell -ExecutionPolicy Bypass -File build.ps1` in `captain-for-windows\`. It makes `out\Captain for Windows.exe` and `out\Captain-for-Windows.zip`. |

**Download Captain for Mac** and **Download Captain for Windows** in **Connections → Browser** give you the build in the deck's own checkout when there is one (the zip and the `.json` beside it, in that app's `out` folder), else the release above. `FD_MAC_APP_URL` and `FD_WIN_APP_URL` name another `https://` address to send people to; empty turns that download off.

Neither download is signed with a certificate yet, so the first time you open it the system stops you: on a Mac press **Open Anyway** in System Settings → Privacy & Security, on a PC choose **More info → Run anyway**. Do that only for a copy from the release above or from your own deck. Each release has a `.sha256` file to check the zip against. Each app's README says how to sign a build of your own.

Captain for Windows is not the desktop Flight Deck installer. [The desktop app](getting-started.md#the-desktop-app) is a whole Flight Deck on your computer; Captain for Windows is a small app that connects to a Flight Deck you already have.

## Captain for Mac

*New in 0.8.8; much more in 0.2.0, which goes with Captain Claw 0.9.5.* A menu-bar app for macOS 14 and later (Apple silicon and Intel) that sends what's on your screen, in **any app**, to one of your agents. When you allow it, your agents can also work the apps on your Mac.

**Off until you turn it on:** agents using this Mac, Turbo, Live view, Away mode, the screenshot with a request, and listening whenever Captain opens. Nothing streams until you press **Go live**.

- **Ask** by holding **fn** alone for 3 seconds (Settings → **Trigger**: fn or a right-hand ⌘ ⌥ ⇧ ⌃, 0.5–5 s, or off), or by clicking the menu-bar icon or an optional floating button.
  - A ring fills by the pointer while the key counts.
  - Any other key cancels the hold, so fn shortcuts keep working.
  - Captain's window opens beside your work, and the app you were in stays active.
- **What it reads** from the front app, through Accessibility (Settings → **What it reads**):
  - **The selection**, sent first and marked as what you mean.
  - **What's under the pointer** and the line around it.
  - **The window's text**, what's on screen first and the rest after. A terminal gives the end of its scrollback; Chrome and Electron apps work too.
  - **A screenshot** of the front window or the whole screen, when you turn it on.
  - **OCR** of the screen image, on the Mac, when an app shares little text.

  Each piece is a chip you can switch off, or open to see what was read. Where an app hides its selection, Captain presses ⌘C and puts your clipboard back.
- **Another app than the one in front?** **Select application** (0.2.0) lists the open apps. Pick one and Captain reads that window instead; what you had written stays.
- **Say the task** with the mic, or hold the key until the ring is full and talk. *Send when I stop talking* sends on a pause, or when you let go of the held key. You can also type it; left empty, it's *Handle it*.
- **One-click actions:** Explain, Summarize, Draft a reply, Improve, Translate, What's wrong?, Make tasks, Remember, Save it.
- **The answer** streams in Captain's window with the agent's steps and the files it made. **Copy**, or **Paste into <app>** to go back and paste where you were. Follow-ups stay on the same capture.
- **The name at the top** is the agent that gets it. The list groups your agents as **Active**, **Asleep** and **Turned off** (0.2.0).

Captures go to `vfs:screen-clips/<day>-<app>-<title>/` (`screen.md`, `selection.md`, `screenshot.png`, `clip.json`) and into the agent's chat as your words, from the source *Captain for Mac*. Turns that start there think at the **Low** level unless you set one for that agent; see [reasoning effort](agents.md#multi-model-support).

**Set it up:**
1. [Get the app](#getting-captain-for-mac-and-captain-for-windows), unzip it and move it to Applications.
2. Allow **Accessibility**. Screen Recording, Microphone and Speech Recognition are needed only for pictures, OCR and voice; Settings → **Permissions** shows each.
3. In Settings → **Flight Deck**, type the deck's address, press **Connect** and approve the code. The token, `Desktop · Captain for Mac on <Mac>`, sits in the Keychain.

**Where the settings are** (0.2.0). Right-click the menu-bar icon → **Settings…**. The pages are down the side, with **Search settings** above them:

| Group | Pages |
|---|---|
| | **Overview** |
| Set up | **Flight Deck**, **Permissions**, **General** (text size, open at log-in) |
| Asking Captain | **Trigger**, **What it reads**, **Voice** |
| Agents on this Mac | **Hands**, **Turbo**, **Live view**, **Away mode**, **Apps and record** |
| More | **Recordings**, **Go live**, **About** |

### During a run, and after it

*Captain for Mac 0.2.0.*

- **Add something while it works.** Type or say it in Captain's window and send. The agent reads it at its next step, without starting over, and the run shows "You added: …". Up to 30 a run. One that came too late to be read is sent as the next message.
- **The count under the reply** is Captain's own, taken from what really ran, not from what the agent says: "On your Mac: 5 actions in Numbers, each showed a change", or "Nothing was done on your Mac". Flight Deck shows the same line in the chat, and an agent whose reply doesn't fit the record is asked to put it right.
- **Copy log** copies the whole run as text: the request, each step with its time, and the answer.
- **Drag the lower edge** to make the window taller. It keeps the height.

### Agents working your Mac

*Captain for Mac 0.2.0.* Your own agents can look at a window on your Mac, find a button or a field and work it, with the `mac` tool. It is off until you switch it on at the Mac: **Settings → Hands → Agents can use this Mac**. The Mac decides what happens, not Flight Deck. Other people never reach it: not members of an agent you share, not visitors of a public page.

**What you are asked**

- **App by app.** The first time an agent wants an app, a small window on the Mac asks "Let <agent> use <app>?": **Never**, **Only now**, **For 30 min** or **Always**. Only a click of your own mouse answers it; after 60 seconds without one, nothing is done. **Only now** ends with the run, or after 10 quiet minutes.
- **A yes first** for anything that can't be taken back (send, delete, pay, install): **Don't**, **Allow this once**, **Allow for 30 min** or **Always allow**.
- **What a longer yes covers** is written in the question: that agent, in that app (in a browser, on that site), for the same reason. For a copy of a file it is the other files in the same folder, never hidden ones or those in folders inside it. Everything else still asks. **Settings → Apps and record** lists these answers, with **Forget** beside each. Stopping the agent ends the 30 minutes too.
- **Apps that run commands**, such as Terminal, are always asked for one by one, with their own warning. Steps in them that need a yes, and files that run when opened, can only be allowed once. **Terminal and scripting apps too** is on; turn it off and agents can't ask for them at all.

**Two switches ask less.** Both are off until you turn them on in **Settings → Hands**.

- **Any app, without asking for each** removes only the "may it use this app?" question, and only for a task you started at a computer. Apps that run commands are still asked for, and a **Never** stays never.
- **Don't ask before steps that can't be taken back** asks you to confirm it first. Agents then send, delete, pay and install without asking in the apps they may use; the record shows what went unasked. A task that came in through away mode, opening a file that runs, and taking a file from outside the shared folder are still asked.

**What no agent ever works:** password managers, the system's own prompts and settings, Captain's own windows, your Flight Deck's pages. A locked Mac is never read or worked.

**How to stop it**

- **Click, scroll or type** in the window an agent is working and it pauses. It goes on when you say so: **Go on** on the window's label, in the menu or in Settings → Hands, or by asking that agent again from Captain.
- **Stop** it with **Esc** twice, the window's label, the menu-bar icon, the held key, or **Connections → Browser** in Flight Deck. A stopped agent stays stopped until you press **Let it again**, at the Mac.

**What you see**

- **The window it works in** comes to the front, so you can follow along. It waits while you are typing. Turn off **Bring the window an agent works in to the front** in Settings → Hands and agents work windows where they are, also behind others.
- **The pointer** travels when an agent has to click with it, wearing the agent's name, and stays where the agent left it. **Pointer speed** in Settings → Hands is Slow, Normal or Fast. Move your mouse on the way and the pointer is yours again.
- **The record** of what each agent did, and **Your answers** for each app with **Forget**, are in **Settings → Apps and record**. Connections → Browser shows the latest too. What an agent typed is never in it.

**What it can do there**

- **Press, fill, type, pick a menu command, scroll and zoom.** In an app that shares nothing about its controls, such as a canvas or a game, it reads a picture of the window and works by point.
- **Drag and drop:** a slider, a card on a board, a window, or a file from your Mac into an app. A dropped file is a copy. Dropping onto Trash or a place that says Delete, or onto a web page, asks you first.
- **Files, both ways.** What an agent sends lands in one folder (`~/Downloads/Captain`, or another you choose in Settings → Hands), never over a file that is there. What you put in that folder it can take without asking; for a file anywhere else you are asked, by name. Keys, sign-ins and system files are never passed, and a file can be 8 MB at most. **Agents can pass files** turns it off.
- **A picture, when you ask for one.** Ask from any chat for a screenshot of a window on your Mac, and the picture comes with the answer, on Telegram and WhatsApp too. From Telegram, WhatsApp or the phone app that needs [away mode](#away-mode). The pictures an agent takes to find its way are not sent.
- **Playbooks for 86 apps**: Finder, Mail, Numbers, the browsers, Word, Excel, Slack, Zoom, and for creative work Photoshop, Premiere Pro, DaVinci Resolve, Logic Pro, Blender and more. Each is a page of notes on how the app is laid out, so the agent needs fewer steps. They change no rule about what you are asked.
- **A web page** in a window of Chrome, Edge or Brave goes to [Captain for Chrome](#captain-for-chrome) 0.14.0 or newer when that browser is connected: the agent gets the same address in a tab of its own, and your tab is left as it is.

### Turbo: short requests, done quickly

*Captain for Mac 0.2.0. Off by default.* **Settings → Turbo → Do short requests the quick way.** "Click Sheet3" or "fill this in and save" is then done in seconds, without the agent's long conversation behind each step. Anything bigger goes to the agent as before, and so does a request with files, or any request while Flight Deck's privacy gate is on. Every question and every way to stop stays the same.

- **Check progress with Jev** is on. Jev says whether the request is done; it needs a Jev key in Flight Deck, and without one your agent's own model checks.
- **Pictures for Jev** is **Off**. **Send a picture of the window** sends one to TypeSafe's service, outside your Flight Deck. **Describe it first** lets your agent's model look, and Jev gets only the words.

### Live view: for windows that don't wait

*Captain for Mac 0.2.0. Off by default.* **Settings → Live view → Send pictures of the window an agent is working.** It is for a window that changes by itself, such as a game. While an agent works a window, pictures of it go to your Flight Deck, the agent's own model describes each one, and the agent chooses its next move from the last few.

- **A picture**: as fast as they are described, or every 0.5, 1, 2 or 5 seconds (1 by default). **The agent goes by the last** 5, 10 or 20 pictures (10).
- **Each picture that shows a change is a model call**, and costs what one costs. The view rests after five pictures the agent didn't read.
- It needs Screen Recording and a model that sees pictures. Nothing is sent when no agent is working a window, or while the privacy gate is on.

### Away mode

*Captain for Mac 0.2.0. Off by default.* With it off, only a chat you are having at a computer reaches your Mac: Flight Deck's pages, the browser extension, Captain for Mac. A task from Telegram, WhatsApp or the phone app, a scheduled task, a flow, and one an agent got from another agent don't touch it.

Turn it on at the Mac before you leave: **Settings → Away mode**. **Stays on for** is 1, 4, 8 or 24 hours, or until you turn it off (8 unless you change it). Such a task can then use the Mac, and every question it has also comes to you: the question dialog in Flight Deck, your bell, and your Telegram with buttons when it is linked to the deck's bot.

- From away you can say **Only now** or **Not now** for an app, and **Allow this once** or **Don't** for a step that can't be taken back. For both there is also **Allow for the next 30 min** and **Always allow**. **Never** is said at the Mac.
- The first answer counts, at the Mac or from away. An answer that comes late, up to ten minutes after you were asked, is used once, for the very step you were shown; if the agent does anything else first, it asks again.
- Apps that run commands are never used for a task that didn't start at the Mac.
- A locked Mac still can't be worked. **Keep the display awake while it is on** (off by default) keeps it from locking by itself, and leaves it open to anyone who walks up to it.
- Flight Deck can turn away mode off, never on.

### Recordings: show it once

*Captain for Mac 0.2.0.* Right-click the menu-bar icon → **Record what I do**, do the thing in your apps, then **Stop recording**. The steps, up to 300, are listed for you to look over before anything is saved: remove one, or **Add a step in your own words**. For a value that can change, say where it comes from: **The same every time**, **Ask me before it starts**, **Ask me at this step** or **The agent decides**. Then **Save**.

Run one from **Settings → Recordings** with **Run…**, or ask an agent for it by name. Your keystrokes are never noted, nor anything typed into a secret field; a terminal's window is never read. A recording is what to do, not permission to do it: every step passes the same questions as any other.

### Speech to text with Soniox

*Captain for Mac 0.2.0.* Captain turns what you say into text with the Mac's own recognition. **Settings → Voice → Speech to text** has a second choice, **Soniox, through Flight Deck**: your speech goes to your Flight Deck as you speak, and from there to Soniox with the Soniox connection you have there (Connections → Soniox, or the team key). If Soniox can't listen, the Mac's own recognition takes over and Captain says so in its window. **Only on this Mac (no audio leaves it)**, off by default, keeps the Mac's own recognition from using Apple's servers.

**Microphone**, on the same page, is **When I hold the key or click the mic** unless you choose **Whenever Captain opens** or **Off**.

### Hearing how it goes

*Captain for Mac 0.2.0.* When a task you asked by voice ends, or waits for your answer on the Mac, Captain says one short sentence, two at most; the whole answer is in its window. While the agent works, it says the agent's short notes. All of it is in **Settings → Voice**:

- **Speak**: **Never**, **When I asked by voice** (the default) or **Always**.
- **Also say what the agent is doing**: on by default.
- **Voice**: Flight Deck's when it has a Soniox connection, or this Mac's.
- **Stop talking when I speak**: off by default, and only with headphones. Through speakers the microphone would hear Captain itself.

**Esc** stops the voice, and the notes for the rest of that task. A question on the Mac is answered with a click, never by voice.

### Go live

*Captain for Mac 0.2.0.* Stream the window an agent is working to Twitch, YouTube, Facebook or another service that gives you an `rtmp://` or `rtmps://` address. Captain sends it itself; no other streaming program is needed.

1. In **Settings → Go live**, pick the **Service** and paste its **Stream key**. The key is kept in the Keychain and goes to that service only.
2. Press **Go live**, there or in the menu. For Facebook, also press "Go live" on its own page.
3. Stop with **End** in Captain's window, or **End the stream** in the menu or the settings.

The stream shows one window, the one the agent works or the app Captain's window is about, and nothing else on your screen. It doesn't follow you to other apps. Captain's own window sits in a corner of the picture so viewers can read along; **Captain's window on top of it** turns that off.

- The size is 1080p, 30 pictures a second, 6 Mbit/s unless you change it. 720p, 1440p and an upright 1080×1920 are there too.
- **The app's sound** and **Captain's voice** are in the stream. Your microphone has its own button in Captain's window and is off at the start of every stream.

### Updates and who made your copy

*Captain for Mac 0.2.0.* **Settings → About** shows the version and who signed this copy, as macOS reads it: a Developer ID's name and whether Apple notarized it, or that it is a build made on a Mac for that Mac. A copy signed with a Developer ID keeps the permissions you gave across updates; any other is asked for them again.

Captain asks only your Flight Deck whether there is a newer version: when it starts, when it connects and every six hours. When there is, the menu says "Captain for Mac <new> is ready…": **Download** fetches it from your deck, **Later** hides the note for that version. Nothing installs itself: unzip it, quit Captain, put the new app in Applications in place of the old one, and open it. **Connections → Browser** shows each connected Mac's version with the same note.

[The app's README](../../captain-for-mac/README.md) · [design](../captain-for-mac.md)

## Captain for Windows

*New in 0.9.5.* The same for a PC with Windows 11 (it is built to run on Windows 10 22H2 too, but hasn't been tried there): an app by the clock that sends what's on your screen to one of your agents, and lets your agents work the PC's apps when you allow it. It follows the rules of [Captain for Mac](#captain-for-mac), so this section names only what is different.

**Off until you turn it on:** agents using this PC, Turbo, Live view, Away mode, the screenshot with a request, and listening whenever Captain opens.

**Set it up:**
1. [Get the app](#getting-captain-for-mac-and-captain-for-windows). It is one file, **Captain for Windows.exe**; put it anywhere and open it. Nothing is installed.
2. Right-click its icon by the clock and choose **Settings…** → **Flight Deck**. Type the deck's address, press **Connect** and approve the code in the browser window that opens. The token sits in Windows' Credential Manager.
3. Hold **Right Ctrl** alone for 3 seconds, or click the icon, to ask about what's on screen. Settings → **Trigger** changes the key (Right Ctrl, Right Shift or off) and the time.

**Let agents work the PC.** Turn on **Agents can use this PC**, in the icon's right-click menu or in **Settings → Hands**. You are asked for each app (**Never**, **Only now**, **For 30 min**, **Always**) and before each step that can't be taken back (**Don't**, **Allow this once**, **Allow for 30 min**, **Always allow**), as on the Mac. **Settings → Hands** lists the longer answers, with **Forget** beside each.

- **To stop them:** your own click or key in the window pauses the agent. **Esc** twice, **Stop** on the window's label, **Stop agents** in the menu, or Connections → Browser stops it. **Let stopped agents work again** in the menu lets it back.
- **Never worked:** password managers, Windows Settings, Windows Security, sign-in and administrator prompts, the Registry Editor, installers, the Control Panel pages about accounts and security, your Flight Deck's pages, and Captain's own windows.
- **Apps that run commands** (PowerShell, Windows Terminal, the Run dialog, Task Manager and others) are always asked for one by one, and never used by a task that didn't start at the PC. **Apps that run commands can be asked for** turns them off.
- **Less asking**, both off by default: **Any app, without asking app by app** and **Don't ask before steps that can't be taken back** (you confirm it twice).
- **Files** pass through `Downloads\Captain`, 8 MB each at most.
- **Everything is on one page:** what agents are doing now, **Stopped**, **Your answers** and the **Record** are all in Settings → Hands.
- **Playbooks** cover 21 apps, among them File Explorer, Word, Excel, PowerPoint, Outlook, Teams, Edge, Chrome and Slack.

**Using the PC through Remote Desktop or a similar tool?** Clicks that come over the connection don't answer Captain's questions on the PC, so the questions also go to your Flight Deck. Answer them there.

**The rest works as on the Mac:** [messages during a run and the count under the reply](#during-a-run-and-after-it), [Turbo](#turbo-short-requests-done-quickly), [Live view](#live-view-for-windows-that-dont-wait), [Away mode](#away-mode), [recordings](#recordings-show-it-once) and [Go live](#go-live) have the same names in the menu or in Settings. Three things differ:

- **Voice.** Captain for Windows has no speech recognition of its own: your Flight Deck turns speech into text and needs a Soniox connection for it. Without one, Windows' own voice typing (**Win+H**) works in the task box. Answers are spoken in Flight Deck's voice, or in Windows' own when the deck has none.
- **Go live.** Taking one app's sound by itself needs Windows 11. On Windows 10 the stream goes without the app's sound.
- **Web pages.** An agent works a browser's window itself; pages aren't handed to Captain for Chrome from the PC yet.

**Settings → General** shows the version, who signed it and whether your Flight Deck has a newer one. Nothing installs itself: quit Captain, unzip the new one in place of the old one and open it.

[The app's README](../../captain-for-windows/README.md) · [plan](../captain-windows-plan.md)

## Agents in your inbox

- **Microsoft 365** — `microsoft_mail`, `microsoft_calendar` and `microsoft_onedrive`, the Outlook twins of the Google tools: per user, owner-only. Outlook mail reads, searches, drafts and files; it **never sends**. Calendar changes that would email attendees need `notify_attendees: true` and a turn where a person asked.
- **Gmail sends — opt-in, audited** — `google_mail` gains `send`, `send_draft`, `update_draft`, `list_drafts`; under Flight Deck every send passes one gate with a per-user policy (off by default), a recipient allowlist, a daily limit, duplicate suppression, an audit table and a bell per send. `FD_GMAIL_SEND=off` is the deck kill switch.
- **Never the same email twice**; **attachments both ways** (`get_attachment` in, `saved/` and `vfs:` files out — 20 files, 25 MB, secrets refused); **filing** (archive, move, labels, categories — never trash); **Google Sheets and Docs edited in place**; an **agentic signature** on every email an agent writes.
- **Topic auto-replies** — off by default: an agent answers inbound Gmail that is *only* about one of your narrow topics, behind a lint, sender authentication, an outbound guard, a second judge, and held cards for anything doubtful. `FD_GMAIL_AUTOREPLY=off` stops it deck-wide.
- **Agents that don't make things up** — mail is human-only in Autonomous Work and automated turns; a **fabrication guard** rejects a claimed send or calendar change with no tool call behind it and asks, at most twice, for a true reply; a garbled reply gets a notice recommending `/new`.
- **Any mailbox, with IMAP (0.9.0)** — **Connections → Email (IMAP)** connects up to 20 IMAP/SMTP inboxes per person beside Google and Microsoft: a company mail server, Fastmail, iCloud, Yahoo, Zoho, GMX, Gmail with an app password, or Proton Mail through Bridge. Type the address and the server settings fill in. Each inbox has its own signature, sender name, **Receive only**, the agents allowed to use it (**Which agents can use this inbox**) and its sending policy. The `imap_mail` tool lists, searches, reads, drafts, files and sends; it never deletes and never moves mail to Trash or Junk. The password is sealed and the IMAP/SMTP work happens inside Flight Deck, so it never reaches an agent. **Sending is off** until you tick *Let my agents send email from this inbox*, with **Only to these recipients** and a **Daily limit** (50 by default, up to 500). The connection test takes seconds and, when a host blocks port 465, offers **Use port 587 (STARTTLS)**. Needs sign-in on (or the desktop app); `FD_IMAP_SEND=off` stops sending deck-wide.
- **Agents with their own address (0.9.0)** — **⋯ → Identity & email** gives an agent a **Role**, **What it does**, **Its own inbox** (an IMAP inbox only it uses), **Addresses that land in your inbox** (`you+researcher@gmail.com`) and **Names it answers to**. Every 60 seconds Flight Deck reads your Gmail, Outlook and IMAP inboxes, and mail sent to an agent's address, or that names it in the subject or greets it ("Hi Rita,", "@Rita"), becomes a Taskboard task for that agent, under **Email for an agent**. Automatic, bulk, list, no-reply and agent-sent mail is skipped, and the first look at a mailbox only sets a baseline. Those turns write drafts only, except from the agent's own IMAP inbox, where that inbox's sending setting decides. It's **on for every agent**: switch **Pick up email meant for ‹agent›** off under **Email** in its settings, or set `FD_AGENT_MAIL=off` for the deck. Give agents with common-word names a specific name to answer to.
- **Gmail replies sent, when you say so (0.9.0)** — **Replies in your Gmail** per agent: **Drafts** (the default), **Send to you** (when the email came from you) or **Send to anyone** (when Gmail verified the sender). Only that one reply to that sender, with no cc or bcc, and it still goes through your Google email-sending switch, allowlist and daily limit. Outlook replies stay drafts.
