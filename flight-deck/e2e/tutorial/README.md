# Tutorial recording rig

Records the chapters of the Captain user tutorial video
([docs/tutorial/user-video-plan.md](../../../docs/tutorial/user-video-plan.md)).
Each chapter's script is in `docs/tutorial/user/NN-slug/script.md`. Its scene
here, `scenes/NN-slug.cjs`, plays the script's beats on a demo deck and records them.

## What it runs

- **A throwaway Flight Deck** (`run.sh`), with sign-in on, set up as Northwind Advisory's admin would set it up:
  - kiosk mode for selected users;
  - **Maya Novak**, a kiosk user on the premium plan;
  - placeholder Google and Microsoft OAuth clients;
  - a team Telegram bot.
- **Real Captain agents** for Maya:
  - Research Assistant, Inbox Assistant and Proposal Writer;
  - spawned through `/fd/spawn-process` with `provider: openai` and `base_url` pointing at `fake_model.py`.
- **`fake_model.py`**, a scripted OpenAI-compatible model:
  - The person's newest message picks a rule in `replies/*.json`.
  - The rule's steps answer one model call at a time, with a tool call or with text streamed at reading speed.
  - Because the agents are real, everything on screen is the real thing: the Activity panel, the files and tables they make, the tool-call register.
  - Only the model's words are scripted, so every take is the same.
  - Each request is logged to `.run/model-requests.jsonl`.
- **`fake_apis.py`**, a stand-in for the outside APIs the deck's bot and team keys reach. `run.sh` points the deck at it, on port 26991, so nothing leaves this machine:
  - **Telegram** (`FD_TELEGRAM_API_BASE`): the team bot's token is a placeholder. The bot reads as @NorthwindTeamBot, listening, and nobody ever writes to it.
  - **Jev** (`FD_JEV_BASE_URL`) and **Soniox** (`SONIOX_API_BASE`): they accept the demo team keys Chapter 14 types.
- **`demo_mcp.py`**, two small MCP servers made up for Northwind (Chapter 14):
  - the tender portal over HTTP, which `run.sh` serves at `http://tenders.northwind.localhost:26993/mcp`;
  - the company handbook over stdio, the command `northwind-handbook-mcp` (`bin/`, which `run.sh` puts on the deck's PATH).
- **`seed.cjs`** sends the conversations the agents "already had" through the kiosk, unrecorded.
- **`record.cjs NN`** runs a scene and records it:
  - a CDP screencast (JPEG frames at quality 92) made into H.264 at 30 fps by ffmpeg;
  - a cursor drawn into the page, with a ripple on each click;
  - callout rings;
  - `beats.json`, which says where each script beat starts, for timing the narration.

## Run

```bash
cd flight-deck && npm run build && cd ..          # the deck serves the built static/
export UV_NO_SYNC=1 UV_PROJECT_ENVIRONMENT="$PWD/.venv"
export PLAYWRIGHT_MODULE=/path/to/node_modules/playwright   # e.g. npm i playwright@1.59.0 in a scratch dir
SCENES=03 flight-deck/e2e/tutorial/run.sh         # boot, seed, record chapter 3, stop
flight-deck/e2e/tutorial/run.sh                   # boot and seed, then stay up (Ctrl-C)
NO_SEED=1 flight-deck/e2e/tutorial/run.sh         # stay up without the seed conversations
```

Options for `run.sh`:

- **`TUTORIAL_KEY_FILE=/path/outside/the/repo`:** a file holding an Anthropic key. It's published as the team's tier set (Sonnet / Haiku). What Captain writes itself then runs on a real model: Forge plans, new agents from the picker, skill cards, library summaries. Maya's three demo agents keep the scripted model. The key goes in on stdin and never into a file here.
- **`NO_MAYA=1`:** no Maya and no agents. Chapter 2 has her join through an invitation.
- **`FD_REGISTRATION_OPEN=true`:** open sign-up (Chapter 2's Create account shot).
- **`FD_AGENT_SHARING=true`:** agent sharing on, for Chapter 12's shared agent (`team.cjs` makes Jonas Berg and his agent).
- **`KEEP_RUN=1`:** the last run's deck again, as it was left: no wipe, no setup, no seed. Its agents start again with it. Use it to explore state that takes long to build, such as a read or an exam. Takes still want a fresh deck.
- **`TUTORIAL_GOOGLE_FILE=/path/outside/the/repo`:** a real Google OAuth client's JSON, in place of the placeholder client (Chapter 17). With `TUTORIAL_KEY_FILE` too, the Inbox Assistant runs on the team's real model, and the seed leaves it alone.

### Chapter 17: real accounts

Chapter 17 connects a real Google account and an IMAP inbox, so it needs three things the other chapters don't:

1. **A demo Google account** and an OAuth client for it, in a Google Cloud project with the Gmail, Calendar and Drive APIs on. The consent screen is External and in **Testing**, named **Captain**, with the demo account as a test user. The client is a **Web application** with the redirect URI `http://127.0.0.1:25291/fd/google/callback`. Its JSON goes outside the repo, as `TUTORIAL_GOOGLE_FILE`.
2. **The local test mail server** for the IMAP inbox, a GreenMail container. `mail.northwind.localhost` resolves to this machine, and the deck allows a local server's own certificate. The password is this server's fixture only:

   ```bash
   docker run -d --name cc-tutorial-mail -p 127.0.0.1:993:3993 -p 127.0.0.1:465:3465 \
     -e GREENMAIL_OPTS='-Dgreenmail.setup.test.all -Dgreenmail.hostname=0.0.0.0 -Dgreenmail.users=tenders:northwind-mail-2026@northwind.example.com -Dgreenmail.users.login=email' \
     greenmail/standalone:2.1.3
   ```

3. **Two takes, with the connect between them:**
   - `TUTORIAL_KEY_FILE=… TUTORIAL_GOOGLE_FILE=… SCENES=17 run.sh` is part A, up to **Connect Google**. It keeps a still of Google's page in `shots/`.
   - Then `KEEP_RUN=1 TUTORIAL_KEY_FILE=… TUTORIAL_GOOGLE_FILE=… run.sh` brings the deck up again. In a private browser window at `http://127.0.0.1:25291` (that exact host: it's the redirect URI), sign in as Maya and go to **Settings → Connections → Google → Connect Google**. Sign in with the demo account and allow everything. Screen-record this part if the edit should show Google's consent screen.
   - Then stop the deck. `KEEP_RUN=1 … SCENES=17b run.sh` is part B. Its setup puts today's events and three emails in the demo account (`google_demo.py`, by Gmail's import, so nothing is sent). It also undoes an earlier take of part B.

`NO_GOOGLE=1 SCENES=17b` rehearses part B's Microsoft, IMAP and Notifications beats on any deck.

### Admin video

The admin video ([docs/tutorial/admin-video-plan.md](../../../docs/tutorial/admin-video-plan.md)) is filmed as **Lena Park**, the deck's admin (`as: 'admin'` in a scene, `PEOPLE.admin`). Its scenes are `scenes/aNN-slug.cjs`, and `record.cjs a09` records one. `app: true` signs in the way the desktop and Android apps do (`?app=desktop`), so an admin lands in the Admin console.

- **`ADMIN_SEED=1 run.sh`:** `seed_admin.py` adds Northwind's other members on mixed plans, two invitations (one expired), two waitlist applications, a Telegram request, and a month of usage, spend, sign-ins and contact notes, written straight into the throwaway deck's database.
- **`shift_history.py .run/fd-data/flight-deck.db`:** the seeded month ends on the day it was seeded. On a later day, this moves it forward so it ends today; otherwise Usage says nobody used the deck today. Safe with the deck up.
- **`google_demo.py .run/fd-data/flight-deck.db <client.json> lena@northwind.example.com --activity`:** Chapter 10's mail. The demo Google account is Lena's mailbox too (A7). This puts in her emails with the members (Gmail's import: nothing is sent), so Activity's Gmail bar has something to count. It also archives the bounce notices the deck's own emails to made-up addresses left. Activity is a browser page, so `a10` is filmed without `app: true`.
- **`seed_custom_tool.py <deck url> .run/fd-data`:** Chapter 15's custom tool, run by the scene's setup. It does off camera what Crew would. Jonas makes "Working days left", its code is committed, and the deck publishes it. Jonas then offers it to everybody, so it waits on Custom tools → Approvals. Custom tools are left off for the take to turn on.
- **`form: 'android'`:** a scene filmed as the Captain Android app (the phone, with the token its WebView adds to the user agent). B2's Captain Swarm needs it, because the desktop app leaves Swarm out.
- **`/Users/Shared/Northwind`** (Templates, Tender archive): B2 links it as a folder from the server. It's a neutral path, so no home folder shows. Make it before the take, and remove it after filming.
- **`partner.sh`** (bonus B1), run beside `run.sh`, starts two things. Ctrl-C stops both:
  - this repository's own BotPort hub at `ws://botport.northwind.localhost:23181/ws`, with `northwind` and `lindqvist` added the way its dashboard adds them;
  - Lindqvist Logistics' deck on :25292, with its Route Planner on the scripted model, connected and shared.

  Northwind's join code goes to `.run/botport/northwind.join`.
- **`web_terminal.py <port> <home> [<bin>]`** (Chapter 2): a real bash in a browser page, so the terminal take is recorded like any scene (`a02`, on :26994). It runs in a throwaway home, with the prompt `lena@northwind:~/captain$`. Put a Python 3.11+ `python3` in `<bin>`, and pass `PIP_CACHE_DIR` so the install is quick. `TERM_REDACT="from=>to;…"` swaps text on its way to the screen: the deck's start-up lines print the machine's name. `a02b` then needs a brand-new deck of this checkout on `localhost:25080`.
- **`TUTORIAL_FILMING_KEY_FILE=/path/outside/the/repo`:** a filming-only Anthropic key that Chapter 4 types into Quick start's masked field (decision A5). Revoke it after the shoot.
- **The staged update (Chapter 17):** the deck runs from a throwaway clone on a `main` branch, two commits behind a local upstream that `git daemon --base-path=<dir> --export-all --listen=127.0.0.1` serves as `git://localhost/northwind/captain.git`, so the page shows a neutral address. Stop `run.sh` first, then start the deck from the clone on the rig's data folder, with `PYTHONPATH` and `FD_UPDATE_REPO` set to the clone and `FD_UPDATE_COUNTDOWN_S=30`. The finished update emails the admins through the deck's mail.

`sleep_agent.py RUN_DIR SLUG` puts one agent to sleep the way the idle controller does (Chapter 6). A rule in `replies/*.json` can fail its first calls with `"fail": 400, "fail_times": 1`, for an error card and Try again. The agent retries 5xx by itself, so use a 4xx.

With the deck up, `node flight-deck/e2e/tutorial/record.cjs 03` records a scene again without rebooting. For a clean take, reboot: each take adds messages to the agents' chats.

**Output** (git-ignored): `.out/NN-slug/clip.mp4`, `beats.json`, and `shots/`.

**Needs:**
- `uv`: the repo's Python env.
- Node 22+.
- Playwright with a cached Chromium.
- `ffmpeg` on the PATH, or set `FFMPEG`.

**Ports:**
- `FD_PORT` (25291)
- `MODEL_PORT` (26990)
- `APIS_PORT` (26991)
- `MCP_PORT` (26993)
- The agents take the deck's next free agent ports.

## Voice-over

`SONIOX_KEY_FILE=/path/outside/the/repo python voice_over.py [clip …]` speaks each script's **Narration** column with Soniox (`VOICE`, default Adrian) and lays it onto the clips.
- **Timing:** each line comes in a moment after its beat in `beats.json`. A line that would run into the next one is sped up a little (at most 1.2×). If it still runs long, the picture holds just before the next beat until the voice catches up, so the voice never drifts from the picture.
- **Long narration:** when the voice outlasts the picture, the last frame is held.
- **Output:** voiced copies in `.out/voiced/<clip>.mp4`, with `report.txt` (lines, speed-ups, holds) and `<clip>.lines.json` (when each line is heard, for the captions). The originals are never touched.
- **`--lines`** works out `<clip>.lines.json` again for clips already voiced, from the cache, without Soniox. It writes nothing for a clip whose voiced file doesn't match its script; voice that one again.
- **Caching:** spoken lines are kept in `.out/voiced/.tts/`, so a second run only speaks what changed.
- **Soniox limits:** the account allows one speech request at a time, and the tool retries while Soniox is busy.

## The series

- **`make_montage.sh`** cuts the user video's Chapter 1 montage. **`make_montage.sh admin`** cuts the admin video's.
- **`python make_streams.py [user|admin]`** joins the voiced clips in chapter order into `.out/streams/user.mp4` and `.out/streams/admin.mp4`.
  - Every clip is brought to one format first: 1920×1080 at 30 fps, phone takes centred.
  - It writes what YouTube needs into `.out/streams/<video>.txt` and `docs/tutorial/youtube-<video>.txt`: title options, the description (chapters timed from the files themselves, links, hashtags) and the tags, checked against YouTube's limits. `YT_USER_URL` and `YT_ADMIN_URL` fill in each video's link to the other.
  - It writes English captions, `<video>.srt` (same two places), from each clip's `.lines.json`: at most two lines of 42 characters, long lines cut at a sentence or clause. Upload them in YouTube Studio → Subtitles → Add language → Upload file → With timing.
  - A chapter filmed in several takes is one chapter.
  - The videos are joined again only when a clip changed, so redoing the text and captions takes seconds.
- **`python youtube_graphics.py`** draws the channel's graphics in HTML (the Captain icon, Sora and Inter, the website's colours; gold for the admin video) and renders them at YouTube's sizes into `.out/graphics/`:
  - the channel banner (2560×1440, everything that matters in the 1546×423 middle);
  - the profile picture (800×800) and the video watermark (150×150);
  - a thumbnail per video (1280×720), with a screenshot cut from the joined video.
  - `check-*.png` show the banner as desktop, phone and TV crop it, and the profile picture in its circle.
  - Screenshots come only from demo-data regions: never a deck's "This machine" card, which shows the recording computer.
- **`python x_posts.py`** writes `docs/tutorial/x-posts.md`: a post for X per clip of `.out/streams/<video>/`, and how to post them for reach.
  - Each post is checked against X's 280 characters as X counts them (a link is 23; an emoji or a symbol like € is 2), with one or two hashtags.
  - Clips too short to stand alone go as a reply under the one before.
  - Each post's first reply links to that clip's minute of the full video, timed from `parts.txt`. `YT_USER_URL` and `YT_ADMIN_URL` fill in the links. Run it again after `make_streams.py` whenever a chapter changes.
  - Captions per clip go to `.out/x/<clip>.srt`, for the video's Edit → captions on x.com.

## Writing a scene

- `scenes/NN-slug.cjs` exports `{ title, settings?, form?, theme?, setup?, before?, run }`.
- `before` runs off camera, after sign-in.
- `run` gets `{ page, rec, lib }`:
  - Call `rec.beat(n, note)` at the start of each script row.
  - Use `lib.click`, `lib.moveTo`, `lib.type` and `lib.callout` for anything on camera, so the cursor moves like a person's.
- Select buttons by `title` when the kiosk gives them one. A button with text inside has that text as its accessible name, not its title, so `getByRole('button', { name })` misses it.
- Put the agents' words for the scene in `replies/NN-*.json`.
