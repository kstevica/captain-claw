# Flight Deck — Team Deployment & Security Checklist

When Flight Deck is reachable by more than one person (a team launch, anything
behind a public URL or shared network), the defaults that are fine for a
single-user machine are not enough. Set the environment variables below on the
Flight Deck backend **before** the first teammate logs in.

For a walk through the admin side on video, watch
**[the Captain admin tutorial](https://www.youtube.com/watch?v=IXkO3AbID38)**.

## Required environment variables

| Variable | Set to | Why it matters with a second user |
| --- | --- | --- |
| `FD_AUTH_ENABLED` | `true` | Enforces JWT login on every route. Without it FD runs as a synthetic local admin and anyone reaching the port is that admin. |
| `FD_JWT_SECRET` | a long random string (e.g. `openssl rand -hex 32`) | If unset, a new secret is generated on every boot, so **every session's tokens die on restart**. A fixed secret keeps people logged in and makes tokens forgeable only with the secret. |
| `FD_LOCKDOWN` | `1` | Disables the host-filesystem surfaces that make no sense off-machine (`/fd/vfs/browse-fs`, `POST /fd/vfs/links`, the auth-less `/fd/projects/*` router) and makes the agent shared-secret mandatory even from loopback (so a same-host TLS proxy can't launder remote callers into "loopback"). Also flips the refresh cookie to `Secure` by default. |
| `FD_PUBLIC_URL` / `FD_ALLOWED_HOSTS` | your deck's public URL (e.g. `https://claw.example.com`) / its domain(s), comma-separated | Since 0.8.0 Flight Deck refuses any request whose `Host` it doesn't recognise (DNS-rebinding guard). Loopback, IP literals and this machine's hostnames are always allowed; **a deck reached through a domain must list it here**, or the SPA, webhooks, OAuth callbacks and inbound MCP are all refused (the refusal log names the setting). `FD_ALLOWED_HOSTS` takes `.example.com` / `*.example.com` for subdomains. |
| `FD_CORS_ORIGINS` | only extra origins, if any (e.g. a separate frontend domain) | Since 0.8.0 the default is the deck's own origins (no longer `*`), and every request with a foreign `Origin` is refused. Add an origin only for a frontend served from elsewhere; `*` is the explicit legacy opt-out. |
| `FD_AGENT_SHARED_SECRET` | a long random string | Agents authenticate to FD's internal `/fd/basna/agent/*`, `/fd/vatra/agent/*`, `/fd/deliver`, and scheduler routes with this. Without it those routes fall back to loopback-only, which a reverse proxy can spoof. |
| `FD_GLASSES_BRIDGE_TOKEN` | a long random string | Shared secret for the glasses/scheduler bridge. Internal automation (`intentions.py` → scheduler) sends it. Setting it closes the old hole where an unset value let the scheduler accept **every** request. |
| `FD_COOKIE_SECURE` | `1` (optional) | Forces the refresh cookie to `Secure` regardless of `FD_LOCKDOWN`. With `FD_LOCKDOWN=1` this is already the default; set it explicitly if you terminate TLS elsewhere. Use `0` only for local http development. |
| `FD_REGISTRATION_OPEN` | leave **unset** for a closed team; `1` to allow public self-signup | Self-registration is **closed by default** once the first (bootstrap admin) account exists. Teammates get accounts created by an admin on the Admin page. Since 0.9.5 an admin can also open it, with limits, under **Console → Settings → Sign-up**; what they choose there wins over this variable. `FD_REGISTRATION_DISABLED=1` forces it closed whatever else is set. |

Generate secrets with e.g.:

```bash
openssl rand -hex 32
```

## What the launch hardening changed (0.8.x)

These are code changes already in this build; the env vars above turn them on.

- **Agent proxies are owner-scoped.** Every port-addressed agent proxy
  (`/fd/agent-*/{host}/{port}`, `/fd/orchestrator/{host}/{port}`, and the
  `agent-ws` WebSocket) now refuses a caller who is not the agent's owner
  (admins may reach any). Previously any logged-in teammate could iterate ports
  and read another user's agent data (memory, files, tool credentials).
- **Flows and the scheduler require authentication.** Flow CRUD/lifecycle routes
  require a logged-in user; scheduler routes require a logged-in user, the agent
  shared secret, the glasses token, or a loopback caller — never "anyone",
  which is what an unset `FD_GLASSES_BRIDGE_TOKEN` used to allow.
- **Org provider keys never reach the browser.** `GET /fd/settings/provider-keys`
  returns only which providers are configured plus a last-4 hint. The Spawner
  offers "use the system key" by sending a `@system` sentinel that FD resolves
  server-side at spawn time.
- **Registration is closed by default**, `POST /fd/google/config` is admin-only,
  the refresh cookie is `Secure` behind TLS, and `POST /fd/deliver` requires a
  trusted internal caller (loopback / agent secret) or a logged-in user.
- **Agents stay in their own files** (0.8.4). On a deck with sign-in, every
  process agent's file tools are checked by real path against its folder, its
  workspace, its owner's VFS and the call's shared folders. `.env` is out of
  reach, control files can't be written, and `glob` and `grep` results are
  filtered. `FD_AGENT_CONFINE=off` turns this off for a deck whose users all
  trust each other. A role change applies at the agent's next start.
- **Non-admins' agents don't run code or drive the host** (0.8.4). `shell`,
  `terminal`, `scripts`, `app_runner`, `code`, `termux`, `bat`, `desktop_action`,
  `screen_capture` and `pinchtab` are refused and hidden; skills install no
  dependencies; `browser`, `direct_api`, `apis` and `web_fetch` take public
  addresses only. Admins keep those. This is containment, not an OS sandbox: an
  admin's agent still has a shell that reaches the whole host
  ([sandbox plan](agent-os-sandbox-plan.md)).
- **Hosted apps and host folders are admin-only** (0.8.4). Publishing or starting
  a hosted app runs a command on the server; static sites stay open to everyone.
  `POST /fd/vfs/links` and `/fd/vfs/browse-fs` are admin-only with sign-in on.
- **Team keys stay where the team sends them** (0.8.4). `GET /fd/agent-config`
  shows non-admins a team key or any secret-named value as `····` and its last
  four; saving a masked value keeps the key. A provider's team key, and a key in
  Flight Deck's own environment, goes only to the provider's own endpoint or one
  the published team sets route it through. Spawning or changing an agent so that
  it would send one elsewhere is re-keyed or refused.
- **Pinned variables** (0.8.4). The variables that would have a non-admin's agent
  load code from a path or route its calls elsewhere (`PATH`, `PYTHON*`, `LD_*`,
  `HTTP_PROXY`, CA bundles and more) keep Flight Deck's values. Adding or changing
  one in the agent editor answers 400, naming it, and writes nothing.
- **Callers prove who they are** (0.8.4). Agent routes bind an owner only from a
  verified bearer or the agent's own token; a `source_port` or `owner_id` in a
  request counts as identity only with sign-in off.
- **Crew is off until an admin ticks it** (0.8.5). **Approving someone trusts them
  with the server:** a Crew worker runs commands as Flight Deck's system user, so it
  can reach what that user can, including other people's files and the deck's
  database. That is the reach the two points above took from non-admins' agents,
  handed back on purpose to someone you name. No OS sandbox holds a worker yet,
  apart from Codex's own ([sandbox plan](agent-os-sandbox-plan.md)). The browser
  terminal needs its own tick. `FD_CREW=off` turns Crew off for the deck, and
  `FD_CREW_TERMINAL=off` takes the terminal from everyone.
- **Hosted apps need a tick of their own** on a Crew approval. A non-admin's app
  runs with their worker's reach (the same system user, their own Crew home, none
  of the deck's keys), but it keeps running and anyone with its address can reach
  it, so a flaw in it is a way into the server. Limits: `FD_CREW_APPS_PER_USER`
  (2), `FD_CREW_APPS_MAX_RUNNING` (6), `FD_CREW_APP_MEMORY_MB` (1024),
  `FD_CREW_APP_HOURS` (0, none). `FD_CREW_APPS=off` takes them from every non-admin.

## First-run checklist

1. Set the environment variables above and start the backend.
2. Register the **first** account — it becomes the admin automatically and opens
   in the **Admin console** (`<deck>/console`), whose Overview carries a setup
   checklist.
3. Add people (**Console → Users**, or the Users page): **Invite by email** —
   sent from your own connected Gmail or Outlook; they choose their password
   from a one-time link — or **Add user** with a temporary password they must
   change at their first sign-in. With sign-up closed, *No account?* leads to a
   waitlist; approving an application can email the applicant their sign-in
   link.
4. Set the org **provider API keys** (Admin page, or Console → Models → team
   API keys). These stay server-side.
5. Publish a **team tier set** (Library → tier sets → *Publish to team*, or
   Console → Models) so teammates run models without pasting keys.
6. Check the **daily plan limits** (Console → Usage & limits, or Admin → Plans):
   since 0.8.1 every non-admin is counted per UTC day — by default **free** 30
   messages and 300,000 tokens, **premium** 300 and 3,000,000, **enterprise**
   unlimited. Put each user on the right plan; grant free resets if someone
   runs out.
7. Decide who gets the **kiosk** (Admin → Settings → Kiosk mode: Off,
   Everyone, Selected users) and set the deck's **branding** (instance name,
   logo, description).
8. Ask each teammate to connect their **own** Google or Microsoft account
   (Connections). For the M5Stack devices and voice notes, share a **Soniox**
   team key (Admin → Integrations) or let each person add their own.
9. Decide how the deck gets **updates** (Console → Updates): Off, Tell me, or
   Install by itself. With Install by itself, whatever is merged to the branch
   goes live once it passes the test start, after a two-minute warning to
   everyone.

## Collaboration features (0.8.x)

- **Shareable tier sets.** Library → configure a tier set → *Publish to team*
  (admin). Teammates who never set up models automatically run on it. Keys
  never reach the browser — each tier stores a `@system` sentinel resolved
  server-side — but **publishing does share them as team keys**: a key on a
  provider's own endpoint becomes (or replaces) that provider's org key, and a
  custom-endpoint (gateway) key goes into a per-endpoint org store. The publish
  answer lists what was added, updated, left unshared or missing. Process agents
  with no model key get the team key in their `.env` and are restarted
  automatically; a spawn nothing can supply a key for is refused (409). Decks
  that published before 0.8.0 should publish again. Others can *Duplicate to
  customize*.
- **Per-user Google Drive.** Each teammate connects their own Google account
  (Connections → Google) and browses/mounts their own Drive — no shared token.
  For a shared reference corpus, mount a Shared-Drive folder with `clonemd=true`
  and share that VFS folder with the team.
- **Share results, then build on them.** Share a run / folder / archetype from
  its page. A shared folder shows *Copy to my workspace* — that clones it into
  the recipient's own VFS root so their agents can build on it.
- **Export to Drive.** Any VFS file has an *Export to Drive* action that uploads
  it to the exporter's own Google Drive (optionally into a folder id).
- **Duplicate-as-mine archetypes.** Shared/base archetype cards have a copy
  button that forks an editable copy into your own library.
- **Notifications.** A share you receive or a run that finishes while your tab is
  closed lands in the bell (persisted server-side, polled every ~30s).
- **Team cost rollup.** Admin → Usage → *Team spend*: dollars by user and by run
  kind across the whole team.
- **Passwords.** Admin → Users → a user → *Set password* (with "sign them out
  everywhere"); an admin-set password must be changed at the next sign-in.
  Everyone can change their own under Profile → Password.
- **MCP servers are private to whoever added them** (0.8.1). Only the owner's
  agents use a server, and only the owner sees or manages it — so one person's
  OAuth sign-in never reaches everyone. An admin can share a server with the
  whole deck (*deck-wide*) from Connections → MCP Servers or Admin →
  Integrations.
- **Your own AI keys** (0.8.4). A user can run their agents on their own
  Anthropic, OpenAI, Gemini, OpenRouter or xAI keys (Settings → Your own AI keys),
  with no daily limits. On by default; turning it off for the deck moves everyone
  back to the team's keys.
- **Onboarding** (0.8.4). What an admin teaches a user's agent, acting for them, is
  its base: the user adds to it but can't reword or remove it. On a shared agent,
  members suggest lessons and the owner decides. **Pass it on** turns an onboarded
  agent into an archetype others can start from.
- **The Taskboard** (0.8.4). Every user has their own board: a member's tasks go to
  that member, and owners and admins never see them. Personal inboxes are opt-in.
  Next steps and Jev's readings use the board user's own or the team's Jev key.
- **Forge agents** (0.8.5). Anyone can say what they need under **New agent → Forge
  agents** and approve a standing team, within their agent limit. Apps it recommends
  go through Crew, so they need Crew's approval, and a non-admin can't host a runnable
  app: Connect then needs an admin or another host.
- **Crew** (0.8.5). On **Users**, open someone's row and tick Crew: which CLIs and how
  many at once. Each person saves their own logins in **Crew → Logins**, and a
  non-admin's worker never falls back to the deck owner's. A worker can run on a team
  tier without seeing its key, and those tokens count toward that person's daily limit.
- **Users page** (0.8.5). Last login, tokens used this month and all time, and **Ask
  for feedback**, an email from your own connected Gmail or Outlook.
- **The Line** (0.8.6). Every user has their own, and it only ever shows the
  signed-in person's items: an admin doesn't see anyone else's. Each person sets
  their own channels, and a shared agent's members never get the `line` tool or the
  count of what's new.
- **Company archetypes** (0.8.6). **Console → Archetypes → Generate a group** drafts
  archetypes for your organisation on your own Reason tier; nobody sees them until
  **Publish to everyone**, and they come first in everyone's New agent. Read what
  Captain wrote before publishing: it has no web search, and no practitioner has
  reviewed the built-in legal and health archetypes either.
- **Captain Swarm** (0.8.6) is for admins only while it's tested: its pages answer 403
  to anyone else, and a non-admin's agent never gets the `captain_swarm` tool.
  `FD_CAPTAIN_SWARM_DISABLED=1` turns it off for the deck.
- **Bat's ceiling** (0.8.6). A Bat run that names no cap stops at $50
  (`FD_BAT_DEFAULT_LLM_USD`; `0` for none), counting the runs it starts. Its own
  check commands and the project's tests run only for admins' runs.

## Connect Claude to your agents (inbound MCP)

Flight Deck hosts an MCP server so an external MCP client (Claude Code / Claude
Desktop / claude.ai) can list your active agents, send them tasks, and read back
results — all scoped to your own agents. Tools exposed: `list_agents`,
`send_task` (async — returns a `task_id`), `get_result` (poll for live progress
+ the final answer), `cancel_task`. Both entry points are in Flight Deck →
**Connections → Agent access for Claude (MCP)**.

**Claude Desktop / claude.ai (custom connector — OAuth):** add a custom
connector and paste `https://YOUR-FD-HOST/fd/mcp-server`. The connector runs a
standard OAuth 2.1 sign-in (dynamic client registration + PKCE) — the user logs
in with their Flight Deck account; no token to copy. Connected apps are listed
in the same panel and can be disconnected there.

**Claude Code (CLI — static token):** generate a personal access token in the
panel (shown once) and run:

```bash
claude mcp add --transport http captain-fleet https://YOUR-FD-HOST/fd/mcp-server --header "Authorization: Bearer cc_pat_…"
```

Requirements: serve FD over **HTTPS** and set **`FD_PUBLIC_URL=https://YOUR-FD-HOST`**
so the OAuth discovery documents advertise the right URLs (it also honors an
`X-Forwarded-Proto`/`-Host` reverse proxy, but the explicit env is safest).
`FD_JWT_SECRET` must be set (a stable secret) — the OAuth access tokens are
signed with it. Backend-only; the `personal_access_tokens` and `oauth_*` tables
auto-create on restart.

## Gmail sending (opt-in, per user)

Agents can send Gmail on a user's behalf only after that user turns it on in
**Connections → Google → Email sending** — off by default, so deploying this
build changes nothing until someone opts in. Each user sets their own policy:
on/off, an optional allowed-recipients list (addresses or `@domain`), and a
daily limit (default 50 per 24 hours). No admin step and no new Google scope:
the `gmail.compose` scope decks already grant for drafts lets Google accept a
send, so the gate is Flight Deck's policy, not the scope.

Flight Deck is the single enforcement and audit point: agents ask
`POST /fd/google/gmail/send` (same agent gate as `/fd/google/access_token`),
and FD re-checks the owner's policy, sends with the owner's token, records the
send in the `gmail_sends` table (auto-created on restart; its `status` column
is added on restart too) and notifies the owner's bell. A send Gmail never
confirmed (5xx / no answer) is recorded as `status = 'unknown'` — counted, shown
and duplicate-checked like a send. Users see their recent sends in the same
panel. The `gws` Workspace CLI tool is retired (never registered, stripped from
every tools list, refused by the shell tool), so agents' tools can't send around
this gate.

| Variable | Set to | Effect |
| --- | --- | --- |
| `FD_GMAIL_SEND` | `off` (or `0` / `false` / `no`) | Deck-wide kill switch: every agent send is refused regardless of user policies. Unset = users decide. |

The gate stops model mistakes and prompt injection ("send this to …" inside an
email or page). It is not a boundary against an agent with a shell tool, which
can fetch its owner's Google token and call Gmail directly — as with every
shell-capable agent. Deploy = backend restart (plus the frontend bundle for the
Connections panel).

## What 0.8.8 changes for a team deck

- **One Chromium for all agents.** Flight Deck pins one deck-wide `PLAYWRIGHT_BROWSERS_PATH` for the
  agents it starts. Before, each agent's own HOME got its own ~700 MB download. If the host lacks
  Chromium's system libraries, agents get one plain answer naming them and pointing at the fix, and
  admins get a Line notice. Fix it once, as root, with the deck's Python:
  `sudo <venv>/bin/python -m playwright install-deps chromium`.
- **Public file links expire**: 7 days by default, 30 at most (`FD_PUBLIC_FILE_LINK_DAYS`,
  `FD_PUBLIC_FILE_LINK_MAX_DAYS`, where `0` means never). Older links get an end date at start-up, and
  their owners are told on the Line.
- **Daily allowances**: the meter is floored by the spend ledger, synced every 5 minutes. A person
  whose agents worked in the last 30 minutes gets **one message past a spent allowance**
  (`FD_USAGE_FINISH_MINUTES`, `0` = off).
- **Fleet and other decks**: `/fd/fleet` lists only the caller's own agents. Agents on the operator's
  other decks (BotPort) are for admins and their agents unless Console → Network → **Every user's agents
  too** is on.
- **Captain for Chrome and Captain for Mac** pair with a code each person approves signed in. Each holds
  a personal access token of its own (`Browser · …` / `Desktop · …`), listed and revocable in
  Connections → Browser; it can drive that person's agents, the same reach as an MCP token. Clips go to
  each person's `web-clips` / `screen-clips` shared folders and count against their allowance. Captain for
  Windows (0.9.5) pairs the same way. Which copies of the two apps a deck hands out:
  [Getting Captain for Mac and Captain for Windows](guide/devices-and-channels.md#getting-captain-for-mac-and-captain-for-windows).

## What 0.9.0 changes for a team deck

- **Custom tools** are off until an admin turns them on (**Admin console → Settings → Custom tools**).
  Only people approved for Crew can make them, and approving someone for Crew still trusts them with the
  server. Each run is held in a Landlock sandbox on Linux 5.13+; on macOS, Windows and the stock
  Raspberry Pi 5 kernel there is none, so tools run as Flight Deck's own user. **Run tools only in the
  sandbox** refuses every run on such a host; `python3 tests/test_flight_deck/test_xtool_sandbox.py`
  checks a kernel. A tool offered to **Everybody** waits for an admin under **Approvals** unless that
  approval is turned off. The host needs `git`; tools live in `<FD data dir>/external_tools/`.
- **Agents pick up email that names them** from their owner's Gmail, Outlook and IMAP inboxes, on by
  default (`FD_AGENT_MAIL=off` stops it deck-wide), and those turns write drafts only. Sending a Gmail
  reply is a per-agent choice that still passes each person's Google email-sending gate.
- **Email (IMAP)** needs sign-in on: up to 20 inboxes per person, passwords sealed with the deck's data
  key, sending off by default (`FD_IMAP_SEND=off` for the whole deck), every send audited and rung.
  Hosts that resolve to private, link-local or cloud-metadata addresses are refused, except loopback for
  Proton Bridge.
- **External memory**: each person connects up to 5 of their own, and an admin can connect one Hindsight,
  Qdrant or ArcadeDB server for everyone (**Console → Connections → External memory → Shared memory server**),
  which is one more memory in each person's list, with a bank or space per person (they can switch it off).
  Non-admins can't point theirs (or its embeddings address) at loopback, private or `.local` addresses.
- **Agent files**: every person can export and import their own agents in the kiosk; keys never travel
  unless sealed with a passphrase in a Full backup. Admins keep **Decks this one trusts** and can accept
  only signed files under **Console → Settings → Agent files**. Back up `agent-bundles/`, `course.db`
  and `<FD home>/bundle_signing_key` (losing the key changes the deck's fingerprint).
- **Deleting a user** now stops and removes their agents, folders and chats. **Console → Activity** shows
  who is using the deck and whether you've written to them.
- **Course**: deck goals are set by admins and read by everyone, including members of shared agents.
  Their horizons, caps and suggestion limits are on **Console → Settings → Course**.

## What 0.9.2 changes for a team deck

- **First Mate** is off until an admin turns it on (**Console → Settings → First Mate → On for this deck**),
  and then for admins only until **Admins only** is switched off. **Limits** caps factories per person (8)
  and runs per factory a day (24). Each person's factories are theirs alone: admins don't see them and
  act-as is ignored. Factory runs spend each person's own tier set within their **Weekly budget** (25M
  tokens by default, or no limit), and nothing runs on a schedule until the person turns on **On their
  own**. Mail goes out only after the person carries out a rehearsal, until a factory earns more trust.
  Improvement runs stay with admins. `FD_FIRST_MATE_DISABLED=true` stops the supervisor altogether.
  Step by step: [docs/guide/first-mate.md](guide/first-mate.md).
- **Bat runs cost differently.** Steps run longer (they stop on a long silence, not a clock), plans have up
  to 12 steps, and each step gets a short review that counts toward the run's spend. Runs with no cap stop
  at 20M tokens (`CLAW_BAT_TOKEN_CEILING`). **Console → Settings → Bat** sets **Steps at the same time**
  (1–2 for one local model server), **Workers use** (a cheaper tier for the bulk) and the time limits.
- **Web searches and pages in a person's Chrome** are opt-in per person (**Profile → Personal**) and need
  Captain for Chrome 0.7.2. They run only on the owner's own turns, never a member's turn on a shared agent,
  and refuse private and intranet addresses. An agent is kept out with `tools.web_search.via_chrome: false`
  or `tools.web_fetch.via_chrome: false`. Searches through Chrome don't use the deck's search API key.
  Step by step: [docs/guide/web-in-your-chrome.md](guide/web-in-your-chrome.md).
- **A browser tab opens the kiosk** for people and the **Admin console** for admins; the classic layout is
  at `?app=classic`. Tell your team before they log in.
- **Shared folders leave the File library unless someone added them**, at its next scan; agents' own files
  are listed as before.
- **Scheduled tasks pause for people away 7 days or more** (no sign-in, no message to their agents), with a
  Line note, 10 minutes after the deck starts. Set the days or turn it off under **Console → Settings →
  Agents**. Admins see only their own and the system's scheduled tasks.
- **Approvals** (**Admin console → Settings → Approvals**) can hold an agent's paying, sending, posting,
  sharing, deleting or storing a password for a person's OK. Every kind is **Don't ask** until you change it.
- **Team models stay put**: a non-admin's agent on the team's key or published tiers can't switch models;
  people on their own keys can.
- **Run workers** no longer show in people's agent lists, and agents made by agents sit under their parent.
- Flight Deck writes a rotating log at `<FD_DATA_DIR>/logs/flight_deck.log` (`FD_LOG_FILE` moves it or turns
  it off). Back up `first_mate.db` and `browser-recordings/` with the rest of the data folder.

## What 0.9.5 changes for a team deck

**Before you update**

- **Two decks under one OS account?** Each needs a data folder of its own. Without `FD_DATA_DIR` two decks
  shared `~/.captain-claw` and ran each other's scheduled tasks, so a second one now refuses to start and says
  why. Set `FD_DATA_DIR=<its folder>` in its `.env`. If that deck already has access codes or connected
  accounts, first copy `~/.captain-claw-fd/data_key` into that folder. A single deck needs nothing.
- **A Captain Claw container or `captain-claw-web` of your own, outside Flight Deck?** If other machines can
  reach it and it has no `web.auth_token`, it now makes an access token at its first start and prints the link
  to open. One that listens on `127.0.0.1` behind a proxy, with no token, now refuses names it doesn't know: set
  `web.auth_token`, or add the name to `web.allowed_hosts`. See [Docker](guide/getting-started.md#docker). Agents that Flight Deck starts aren't affected. A
  deck that you connected to such an agent by hand needs the token too.
- **Live speech through Soniox has a date.** From 15 January 2027 Soniox refuses connections made the old way,
  and a deck on 0.9.4 or older loses live speech then. On 0.9.5, the hotkey and the browser microphone need the
  `soniox` package 2.10 or newer. **Console → Updates** doesn't touch optional packages, so run
  `pip install -U "soniox>=2.10.0"` once.

**Update in this order:** the code, then **restart Flight Deck, then every agent**, then hard-refresh every
browser tab. There are no migrations to run. An agent's first start adds two indexes to its memory database,
which can take a while when it holds many long documents.

**Reverse proxy.** If yours passes only a list of paths, add the ones you use:

| Path | For |
| --- | --- |
| `/u/…` | Creators' own pages |
| `/studio` | Studio, where creators work |
| `/verify` | The link in a sign-up confirmation email |
| `/robots.txt`, `/sitemap.xml`, `/llms.txt` | Public pages that may be found by search engines |
| `/fd/a2a/…` | Your agents over A2A, called with an access token |

`/a/…` already covers a public page's chat bubble for websites and its Agent Card.

**What changes by itself**

- **Memory guard: on.** An agent whose memory, with the browser and programs it started, climbs past a limit is
  restarted, so it can't take the deck and the other agents down. Its owner gets a note in the bell and in the
  agent's chat; what it was doing at that moment stops. The limit is a quarter of the server's memory, 1 GB at
  least. After three restarts in an hour the agent stays off until its owner starts it. Change it or turn it
  off under **Console → Settings → Agents → Restart agents that use too much memory**. Docker agents have
  their container's own limit.
- **Training has a daily allowance of its own**, for everyone who isn't an admin: reading documents, exams,
  practice and drafting lessons. 2 million tokens on the free plan, 10 million on premium, no limit on
  enterprise. It is **Training AI tokens a day** under **Console → Usage & limits**. It doesn't hold people whose
  agents run on their own AI keys.
- **A deck that is open to sign-up** now takes 100 new accounts a day and refuses throwaway addresses.
- **The global hotkey** listens only in an agent whose own config sets
  `tools.screen_capture.hotkey_enabled: true`, for agents a deck starts.
- **On Linux** the deck downloads Chromium soon after it starts when it's missing (a few hundred MB), for charts and
  pages turned into pictures. Admins get a note if it can't run there.

**What you can turn on**

- **Sign-up** (**Console → Settings → Sign-up**). **Anyone can sign up** is off; switching it on takes effect at
  once. The limits beside it: **New accounts a day** (100; `0` for none), **Refuse throwaway addresses** (on),
  **Also refuse these domains**, and **Confirm the email first** (Off, **From my Gmail** or **From my
  Outlook**; the link is good for 24 hours). One internet address may try 5 times an hour and 20 a day, and the
  wider network around it 20 an hour and 60 a day.
- **Creators** (**Console → Settings → Creators**): people who aren't admins may give their agents a public
  page. **Admins only** by default, or **Everyone**, or **Selected users**. It needs the settings
  [public agents](#what-094-changes-for-a-team-deck) need. Creators work in Studio. Set the plan limits and the
  deck-wide caps before you open it to everyone; [Creators and Studio](guide/creators-and-studio.md) goes
  through them, with terms, reports and taking a page down.
- **Model relay** (**Console → Settings → Agents → Model relay**): the deck's agents send their model calls
  through one shared LiteLLM instead of each loading its own, about 150 MB less memory per agent. Off by
  default. Agents follow the switch when they restart. Not for Docker agents, and not in the desktop app.
- **A2A**: agents that other people run, for your agents to ask (**Connections → A2A agents**), and your own
  agents for others to ask (**Connections → Agent access for Claude (MCP) → Your agents over A2A**). See
  [A2A](guide/botport-and-mcp.md#a2a--agents-on-other-systems).
- **Agents that work a person's computer**: each person switches it on at their own Mac or PC, never the deck.
  A task from a phone or a schedule can't use the computer unless they also turn on away mode there. See
  [Captain for Mac](guide/devices-and-channels.md#agents-working-your-mac) and
  [Captain for Windows](guide/devices-and-channels.md#captain-for-windows).

**Backups.** Add `<FD_DATA_DIR>/knowledge-bases/` (see [Knowledge bases](guide/knowledge-bases.md#where-it-is-kept)).
Keep the deck's data key with the backups: Telegram bot tokens of public pages, A2A keys and agents' own model
keys are sealed with it.

**Captain for Chrome is 0.14.0** (from 0.13.0). Each person downloads it from **Connections → Browser**, unzips it
over the folder Chrome loaded and presses **Reload** in `chrome://extensions`.

**New environment variables**, all optional:

| Variable | Default | What it does |
| --- | --- | --- |
| `FD_AGENT_MEMORY_LIMIT_MB` | the console's setting | The memory guard's limit for the deck, in MB. `0` is automatic, `-1` is off. |
| `FD_AGENT_MEMORY_TICK_S` | `5` | Seconds between two looks at the agents' memory. |
| `FD_LLM_RELAY` | the console's setting | `1` or `0` decides the model relay for the deck. |
| `FD_A2A_BLOCK_SECONDS` | `100` | How long an A2A caller that waits for the answer is kept waiting before it gets the task to check later (5 to 600). |
| `FD_SETUP_PAUSE_S` | `5` | Seconds between the parts of a read and an exam's calls when nobody picks. `0` for none. It replaces `FD_SETUP_TOKENS_PER_MIN`. |
| `FD_WIN_APP_URL` | the GitHub release | An `https://` address to send people to for Captain for Windows when the deck has no build of its own. |
| `SONIOX_TTS_WS_URL`, `SONIOX_STT_WS_URL`, `SONIOX_STT_RT_MODEL` | Soniox's own | The addresses for live speech and the live speech-to-text model. |

**91 built-in tools** per agent (90 in the desktop app): `mac` and `a2a` are new.

## What 0.9.4 changes for a team deck

- **Back up the deck's data key before you update.** It's `<FD home>/data_key` (mode 0600, made on first
  use), or the file `FD_DATA_KEY_FILE` names. On its first start 0.9.4 seals every Google and Microsoft
  sign-in with it, on every deck. A deck that later starts without that key shows
  those accounts as not connected, and people have to connect again. Keep the key with the deck's backups.
- **Update in this order**: the code (`git pull` + `pip install -e .`, or **Console → Updates**), then
  **restart Flight Deck, then every agent**, then hard-refresh every browser tab. New tables and columns are
  added on start; there are no migrations to run. The only dependency change is `cryptography` and
  `bcrypt`, which stay on older versions on Intel Macs.
- **Public agents are off until you turn them on.** An admin can give one of their own agents a page,
  `https://deck.example.com/a/front-desk`, for people without an account. To allow it:
  - set `FD_PUBLIC_AGENTS=1` together with `FD_AGENT_SHARING=1`, with sign-in on (`FD_AUTH_ENABLED`, on by
    default);
  - serve the deck over **HTTPS**: sign-in cookies, notifications, the home-screen app and the phone's share
    sheet need it;
  - let the reverse proxy pass `/a/…` and `/fd/public/…`; for visitors' Captain for Chrome also `/fd/clip/…`
    with its WebSocket; for other AI agents over MCP also `/.well-known/oauth-*`, `/authorize`,
    `/authorize/public`, `/token` and `/register`. Set `FD_PUBLIC_URL` if the proxy doesn't pass the host;
  - back up `<FD_DATA_DIR>/web-push-key.pem`. The deck makes this notification signing key on first use, and
    needs to reach the browsers' push services over HTTPS. Visitors' own accounts are sealed with the data
    key above;
  - optional: Playwright with Chromium for the browser half of the app check, Code set up for **Build it**,
    and on Linux a colour emoji font (`fonts-noto-color-emoji`) for emoji home-screen icons.

  **Everything in a process agent's `knowledge/` folder is readable to its visitors and members**
  (read-only), so look through it before you make an agent public or share it. The owner's guide is
  [Public agents](guide/public-agents.md).
- **Shared agents** (`FD_AGENT_SHARING=1`) grew up:
  - owners share from the kiosk too: **⋯ → Share…** and **⋯ → Shared context…** on their own agents;
  - **Everyone on this deck**, one switch in **Share**, gives the agent to every account, and to every
    account made later. Turning it off removes only the people the switch added;
  - **everything a member does stays private**: the files they saved or uploaded, their data tables, context
    packs, insights, playbooks and topics are theirs and the owner's. Members read the owner's tables and
    learnings, read-only. The owner's own tools leave members' learnings out unless asked
    (`include_members`);
  - members' tables are counted apart from the owner's: `datastore.max_member_tables`, 1,000 for all members
    together, at most 10 per member;
  - account creation is one transaction and password hashing runs off the event loop, so a burst of sign-ups
    or sign-ins no longer stalls the deck.
- **Agents will offer teams.** **Team up** starts at **Ask me** on every agent, in the web chat, Telegram
  and WhatsApp. Helpers are copies of the agent working at the same time, so a team spends more tokens at
  once than the agent alone. There is no budget cap on a team in this release; the panel shows **Tokens so
  far**. To keep an agent as it was, set **Team up** to **Off** (kiosk **⋯ → Settings → Agent settings →
  Model & thinking**, or the classic config editor). It's never offered to a shared agent's members, to
  visitors, on automatic runs or on a model served from the same machine.
- **Safety guards are on for every agent**, with no model call. Each one switches off under
  `guards.safety` in the agent's config (`mask_secrets`, `publish_check`, `credential_files`,
  `untrusted_instructions`, `group_putdowns`, `trust_workspace_repos`, `keep_foreign_files`). The one people
  notice: **`write` won't replace a file the agent didn't write** unless it passes `overwrite=true`, and
  then it keeps the old one as `<name>.previous<ext>`.
- **Imported agents' own scheduled jobs arrive paused**, and so do they after a restore or an undo, so a
  copy doesn't fire its source's jobs. People resume the ones they want under **Scheduled tasks**.
- **An admin acting for someone can't take their data out**: an export gives only a Template, and that
  person's backups and the review of what their agent learned are refused.
- **Deep memory and mail connections, from the serving work.** On a deck with sign-in, only admins set up
  or test the deck's deep memory (Typesense) connection, or claim documents nobody owns. On every deck,
  IMAP and SMTP connect only to the address that was checked, with TLS verified against the host name, and never to link-local or cloud-metadata
  addresses; local mail bridges and servers on your network still work.
- **Memory on Linux.** The deck and agents share one TLS context per thread instead of one per request, and
  hand freed memory back to the system. `CAPTAIN_MALLOC_TUNE=off` turns the second part off;
  `MALLOC_ARENA_MAX` and `MALLOC_MMAP_THRESHOLD_`, if you set them, win.
- **Captain for Chrome is 0.13.0** (from 0.9.0). Each person downloads it from **Connections → Browser**,
  unzips it over the folder Chrome loaded and presses **Reload** in `chrome://extensions`. Their connection
  carries over as the first deck. Restart Flight Deck and the agents first.
- **A Bat run or a First Mate factory with no cap picks its own safety stop**: the deck's
  (`CLAW_BAT_TOKEN_CEILING`, 20 million tokens by default), 10M to 1B tokens, or **Never**.
- **Agents on a subscription plan carry on after a usage limit.** One that hits the plan's limit sets one
  job that carries on in the same chat after the reset (under **Scheduled tasks → Set up by agents**), and
  Crew tasks on a person's own Claude Code or Codex login wait for the reset (**Waiting for a slot**).
- **Company archetypes** that lost an onboarded agent's documents and lessons: promote the agent again with
  **Make it a company archetype**.
- **Serving decks are a separate deployment.** For serving one closed agent to many outside users through
  another system, run a deck of its own with `FD_SERVING=1` and sign-in on, not your team deck. It has only
  the Admin console (**Releases**, **Lessons**, **Users**, **Usage & limits**), with schedules, Bat, First
  Mate, Crew and the other background features off. On Linux 6.7 or later each user's process runs in a
  sandbox (Landlock and seccomp) and fails closed. Set it up with
  [serving-closed-agents-plan.md](serving-closed-agents-plan.md); its §8 is the checklist before real users.

  | Variable | Default | What it does |
  | --- | --- | --- |
  | `FD_SERVING` | off | `1` makes this a serving deck. Needs sign-in. |
  | `FD_SERVING_SANDBOX` | on | `off` runs users' processes without the sandbox, for a development deck (on a Mac, for one). |
  | `FD_SERVING_SANDBOX_PORTS` | none | More ports users' processes may reach, besides the web (80, 443), DNS over TCP (53) and the deck. |
  | `FD_SERVING_ENV` | none | More of the deck's environment variables users' processes inherit. |
  | `FD_SERVING_FORK` | on | `off` starts every user's process on its own instead of forking it from one loaded parent. |
  | `FD_SERVING_NEW_VERSION_QUIET_S` | `120` | Seconds a user's process on an older release may sit quiet before it goes down, to come back on the current one. Never mid-turn. |
- **Other new environment variables**, all optional:

  | Variable | Default | What it does |
  | --- | --- | --- |
  | `CAPTAIN_MALLOC_TUNE` | on (Linux) | `off` stops the deck and agents handing freed memory back to the system. |
  | `CLAW_LIMIT_MARGIN_SECONDS` | `90` | Seconds after a plan's usage limit resets before an agent carries on. |
  | `FD_CREW_LIMIT_MARGIN_SECONDS` | `90` | The same for Crew tasks on a person's own CLI login. |
  | `FD_COURSE_MAX_CHECKS_PER_RUN` | `150` | Jev course checks one Basna or Vatra run may make. |
  | `FD_MCP_TASK_MAX_SECONDS` | `1800` | The longest one task sent through the deck's MCP server may run. |
  | `CLAW_LOCK_REASONING_EFFORT`, `CLAW_LOCK_DRIVE` | unset | Lock an agent's reasoning effort or Drive, for benchmark runs. |
- **New in the agent config**: `guards.safety.*`, `context.task_anchor` (always on), `tools.jev.course_check`
  (on; the agent's **Keep on course** switch overrides it), `datastore.max_member_tables`.
- **89 built-in tools** per agent (88 in the desktop app): `team`, `apps`, `visitor_memory` and
  `visitor_schedule` are new. No migrations to run.

## What 0.9.3 changes for a team deck

- **Update now: a path-traversal hole is closed.** Up to 0.9.2, Flight Deck's page handler served any path
  it was asked for, so a request with `..` in it returned any file the deck's process could read, with no
  sign-in, through a reverse proxy too. That includes the deck's `.env`. Do this:
  1. Update the code and **restart every deck**, then every agent.
  2. If the deck was reachable from outside your network, **change every secret in the deck's `.env`** and
     in other files its process can read: model provider keys, `FD_JWT_SECRET`, mail and bot tokens. Treat
     them as read.

  After the update the page handler serves only files inside its own folder, and any request path with a
  `..` part gets a 400 (plain, percent-encoded, encoded twice or with backslashes).
- **Drive changes what turns cost.** Drive is how far an agent pushes (Relaxed, Diligent, Persistent,
  Ambitious); Diligent is what agents did before.
  - **Agents in the Ionian or Phrygian cognitive mode with no Drive default now run at Persistent**: longer
    turns, and one more model call after every turn that used tools. To keep an agent as it was, set **How
    far it pushes** to **Diligent** in its settings.
  - **At Ambitious, extra work is on by default**: once the answer is done the agent may add one obvious
    next step (up to 0.9.5 reading and writing files only; since then with every tool the agent has, behind
    the same approvals). Switch **At Ambitious, add the obvious next step** off per agent, or set
    `drive.initiative: false` in the agent's config.
  - `drive.default` in the config sets the level for turns nobody picked one for (empty means Diligent).
    The agent's own setting, when it has one, comes first.
  - People pick a level per chat in the chat box. Members of a shared agent don't get the picker, and the
    `drive_level` tool refuses on turns that aren't the owner's.
- **Captain for Chrome is 0.9.0.** Each person downloads it from **Connections → Browser**, unzips it over
  the folder Chrome loaded and presses **Reload**. Restart Flight Deck and the agents first.
- **Google Drive file picker** (optional, admin, once). It lets people pick single Drive files for their
  agents (**Connections → Google → Files from your Google Drive → Pick files from Google Drive**). In your
  Google Cloud project, enable the Google Picker API and create a browser API key; add the deck's address to
  the OAuth client's **Authorized JavaScript origins**; paste the key into **Picker API key** in the Google
  credentials. The section is hidden where full Drive access is already connected.
- **WhatsApp Web: turn it off and on for the deck once after the restart** (Flight Deck keeps using a
  running WhatsApp Web service whatever its code version), so delivery is tracked (**delivered**,
  **read**, **not delivered** …). Messages sent before that show no state.
- **Idle pause waits longer for slow tasks.** A scheduled task is paused after the longer of the admin's
  days or twice the task's own period, so a weekly task waits two weeks even with the setting at 3 days.
- **Usage on a person's own API keys is counted as theirs**, not as the deck's spend.
- **The deck raises its own open-file limit at start**, and a deck on a host without Docker no longer runs
  out of open files.
- **New factories run on the list funnel** (First Mate). Existing factories and the built-in templates keep
  their runner.
- No new Python dependencies, no new environment variables and no migrations to run.

## What 0.9.1 changes for a team deck

- **Anonymization** works for everyone with code alone. For bare names, an admin sets a **trusted model**
  in **Admin console → Settings → Anonymization**: a local Ollama or LiteRT model, or a server on your
  network, is trusted as it is; a cloud provider only when the admin ticks that they trust it with raw
  documents (zero retention, a DPA). Its calls count against the allowance of the person whose text it
  read. The optional **Name recognition** pack needs `transformers` and `torch` where Flight Deck runs.
  Vaults live in `anonymize.db` in the FD data dir, each with its own key sealed by the deck's data key;
  back it up with the deck. Each person's **privacy gate** is off until they turn it on. Step by step:
  [docs/guide/anonymization.md](guide/anonymization.md).
- **Data rooms** need the same trusted model for good recall, and the **Captain Data Rooms** connector
  (`https://YOUR-FD-HOST/fd/mcp-rooms`) needs what inbound MCP needs above: HTTPS, `FD_PUBLIC_URL` and a
  stable `FD_JWT_SECRET`. It is a separate sign-in with its own consent screen (which rooms), and the sign-in
  takes an email and password, so a person who signs in with Google only needs a password set to connect
  Claude. **Cloudflare's AI-bot blocking refuses Claude's calls** (user agent `Claude-User`) after sign-in;
  turn it off for the deck's host or skip it for those paths. Restored results are readable only by the
  room's owner, on the deck. ZIPs are capped at 25 MB (`FD_ROOMS_MAX_ZIP_MB`); only admins can read a
  folder **On the deck's machine**. Step by step: [docs/guide/data-rooms.md](guide/data-rooms.md).
- **Vatra, Basna and Council** are in the kiosk for everyone signed in (**More → Agents as a team**). They
  spawn agents on each person's model tiers, or the team's published ones, so they cost more than one chat.
- **The kiosk changed shape**: Today is the home, the nav is new (Inbox = the Line, Tasks = the Taskboard,
  Automations = Scheduled tasks), the right column is gone, and **New agent** opens the Agent store. Tell
  your team before they log in.
- **Agents in a person's own Chrome** are opt-in in Captain for Chrome (**Agents can use this browser**),
  owner's turns only, never a member's. Chrome extensions in an agent's headless browser need the person's
  approval by default (`tools.browser.extension_policy: ask`) and are refused for user-tier agents on
  multi-user decks.
- **Model switching** for custom endpoints: list the models agents may switch to under **Console → Models
  → Models agents can switch to**. Members of shared agents and people on their own keys can't switch.
- **Updates**: **Console → Updates → Update now** asks when to restart (now, in 2, 5 or 10 minutes), from
  the next update after 0.9.1.

## Known follow-ups (not blockers)

- Flows and scheduler jobs are authenticated but **not yet per-user isolated**
  (all teammates see the same lists). Owner columns on `flows.db` /
  `scheduler_jobs` are the next step.
- A grantee's agents still can't read a shared folder in place — they use *Copy
  to my workspace* first. Owner-qualified VFS addressing is the deeper fix.
- Continuing someone else's Basna/Vatra run is still owner-only.
