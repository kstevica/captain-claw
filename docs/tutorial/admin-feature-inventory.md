# What a Captain admin can do (feature inventory)

This is the source list for the **admin** tutorial video ([the plan](admin-video-plan.md)).
It was taken from the code on 2026-11-08, at version 0.8.11 (main @ 0b481eb7).
The user video's list is [user-feature-inventory.md](user-feature-inventory.md).

**What counts as the admin's surface: admin kiosk mode.** These are the two views
the desktop and Android apps give an admin, and the ones a web admin needs:

- **The Admin console** (`/console/<page>`). It's only for signed-in admins, or for
  anyone on a deck without sign-in.
- **The user view** (the kiosk, `SimpleLayout`), where the admin's own agents live.
  It has a few admin-only parts.

You switch between them with **Switch to admin view** / **Switch to user view**
in the apps. On the web, the shield icon is titled "Admin console — models,
archetypes, connections, users, settings".

The full Flight Deck's admin pages are **out of scope** (§16): the old **Admin
Panel**, **Users**, **System Processes**, **Agent Folders**, and **Hosting** and
**Library** as pages. The desktop and Android apps can't reach them at all.

## Marks

| Mark | Meaning |
|---|---|
| **Ch N** | Shown in chapter N of [the plan](admin-video-plan.md) |
| ⚙ | Depends on an environment variable or another setup step; the narration says so |
| ⚠ Fn | Wrong, confusing or broken today. Fix it or film around it (the plan's "Fix before filming") |
| — | Real, but too small or niche for the video. Left out on purpose |

---

## 1. Getting a deck running

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Self-hosted start | `pip install captain-claw`, then `flight-deck`. Binds 0.0.0.0:25080 and reads `.env` from the working folder | A deck with sign-in on (the default) | Ch 2 |
| First account becomes the admin | Sign-in page → **Create account**: **Display name**, **Email**, **Password** ("At least 6 characters") | Makes the deck's first admin, who lands in the console on **Models** | Ch 2 ⚠ F6 |
| Sign-in page modes for everyone else | **Create account** (open sign-up), **Join waitlist** (the default), or **Sign-up is closed**: "Accounts on {name} are created by an administrator…" | What a newcomer can do | Ch 6 |
| Desktop app first launch | "Setting up Captain": the installer, Python, Captain itself and its packages, then "Starting Captain", with a screenshot tour. Later launches show only "Starting…" | A one-person deck with no sign-in: the person using it is the admin | Ch 2 |
| Desktop app deck | Its own deck on 127.0.0.1:25090–25099. `FD_DATA_DIR=~/.captain-claw/fd-data`, sign-in off | Opens the console while you have no agents, otherwise the user view | Ch 2, Ch 3 ⚠ F1 |
| Desktop updates | Menu → **Check for Updates…** | Updates the app | Ch 17 |
| Docker | `Dockerfile.flight-deck`, `docker-compose.flight-deck.yml` | Sets `FD_JWT_SECRET` and `FD_PUBLIC_URL` for you | — (docs) |

## 2. Environment variables an admin needs

The ones marked Ch 2 go on an on-screen card. The rest are left to the docs.

| Variable | Default | What it does | Mark |
|---|---|---|---|
| `FD_PUBLIC_URL` | unset | The deck's public address: allowed host, Google redirect, invite and file links. Without it, invite links point at localhost | Ch 2 |
| `FD_JWT_SECRET` | random at each start | Signs sessions. Unset, everyone is signed out at every restart | Ch 2 |
| `FD_DATA_DIR` | `./fd-data`, relative to where you start the deck | All the deck's data. Start from another folder and you get a new, empty deck | Ch 2 (N3) |
| `FD_AUTH_ENABLED` | true | `false` makes anyone who reaches the port an admin | Ch 2 (one line) |
| `FD_REGISTRATION_OPEN` / `_DISABLED` | off / off | Open sign-up after the first account, or force it closed. Needs a restart | Ch 6 |
| `FD_GMAIL_SEND`, `FD_IMAP_SEND`, `FD_WHATSAPP_WEB(_SEND)`, `FD_GMAIL_AUTOREPLY`, `FD_AGENT_MAIL` | users decide / on | Deck-wide kill switches for agents' email and WhatsApp | Ch 12 (card) |
| `FD_CREW`, `FD_CREW_TERMINAL`, `FD_CREW_MAX_RUNNING` | on / on / 8 | Turn Crew or its terminal off, and cap running workers | Ch 15 |
| `FD_AGENT_SHARING` | off | Shared agents (user video, Ch 12) | — |
| `FD_AGENT_CONFINE` | on with sign-in | Keeps members' agents inside their own folders | Ch 8 (one line) |
| `FD_SIMPLE_CHAT` (`--simple-chat`) | off | Kiosk mode "Everyone" until an admin picks a mode | Ch 8 |
| `FD_AGENT_IDLE_STOP_S` | unset | Overrides the idle-sleep setting, with no sign of it in the UI | Ch 8 ⚠ |
| `FD_LOCKDOWN`, `FD_COOKIE_SECURE`, `FD_ALLOWED_HOSTS`, `FD_CORS_ORIGINS` | off / follows lockdown / unset / own origins | Hardening for exposed decks | — (docs) |
| `FD_UPDATE_*`, `FD_BOTPORT_*` | — | Self-update timing; BotPort fields pinned from the environment | Ch 17 / B1 |
| `FD_PAYMENTS`, `FD_PUBLIC_FILE_LINKS*`, `FD_*_DISABLED`, `FD_CAPTAIN_SWARM_DISABLED` | various | Features and subsystems turned on or off | — |

## 3. The console

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Landing | After sign-in: **Models** while there's no tier set, else **Overview**. Apps: the console only while you have no agents | Starts the admin where setup is | Ch 3 |
| Sidebar | **Overview, Models, Archetypes, Connections, BotPort, Users, Activity, Usage & limits, Audit, Updates, Settings**. An amber **Start** on Models; a waitlist count on Users; **Light/Dark theme**, user chip, Sign out | | Ch 3 |
| Pages by deck | Users, Activity and Usage only with sign-in; Activity not in the apps; on a solo deck Settings reads "Branding, agents, profile" | | Ch 3 |
| Leaving | **Open Flight Deck** (web); **Switch to user view** (apps) | | Ch 3 |
| Own address per page | `/console/<page>`: Back and Forward work | | — |

## 4. Overview

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| No-models banner | **Start by creating your models** → **Create a tier set** | Opens Models with the dialog open | Ch 3 |
| Needs-you rows | "…waiting for approval on the waitlist", "…asked to use the team's Telegram bot" → **Review** | Jumps to the right page | Ch 3 |
| Tiles | **People**, **Agents running**, **Messages today**, **Spend, 30 days** | Click through to Users or Usage | Ch 3 |
| **Set up the deck** checklist | **Create your models**, **Give the team its models**, **Add the team's API keys**, **Let people connect Google**, **Name the deck**, **Bring in your team** | A progress bar; each row opens its page | Ch 3 (N5) |
| **This machine** | Load, Memory, Disk | Server health | Ch 3 |
| **Quick actions** | **Invite someone**, **New archetype**, **Change the team's models** | Shortcuts | Ch 3 |

## 5. Models

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| New tier set | **New tier set** → **Quick start / One model / Built-in defaults / Copy current** | Four ways to make a set | Ch 4 |
| Quick start | **Your AI provider** (Anthropic, OpenAI, Gemini, Grok, DeepSeek), **… API key** ("Get a key at …"), **What each kind of work runs on**, **Create "…"** | Checks the key with the provider, then makes a set named after it. A pasted key picks its own provider | Ch 4 |
| Set cards | Pills **Team**, **Team · changed**, **In use by you**, **Only you** | Selecting a set also makes it yours | Ch 4 |
| Publish | **Publish to team** / **Publish changes** → "Published — the team now runs on this set." | The set's keys become team keys in teammates' agents, live | Ch 4 ⚠ F8 |
| Set tools | **One model for all**, **Duplicate**, delete; **Copy to my sets** (another admin's published set) | | Ch 4 (Duplicate, Copy —) |
| Tier editor | **Provider**, **Model**, **Reasoning effort**; **Reads up to**, **Writes up to**; **Sees images**, **Fast / small model**; **API key**, **Endpoint (base URL)**; **Use for every tier**, **Done**. "Edits save as you type." | | Ch 4 |
| **Designs teams in Agent Forge** | Under the tiers | The tier that plans teams and drafts archetypes | Ch 4 (N8) |
| **Extra keys for agents** | Name/Value rows, **Add a key** | Environment keys (e.g. `BRAVE_API_KEY`) for every agent the set starts; published to the team | Ch 4 ⚠ F8 |
| **Team API keys** | Anthropic, OpenAI, Gemini, OpenRouter, xAI, LiteRT: **Add key / Replace / Remove**; **Set · ····abcd**, **Needed by the team's models**, **Not set** | Team-wide provider keys, live | Ch 4 (N5) |

## 6. Archetypes

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| **Generate a group** | **Who is this group for?**, **Attach** (documents up to 25 MB), **How many**, **Draft the group** → review → **Write N sets of instructions** → **Publish to everyone** | Company archetypes in every user's New agent picker. Warns to check legal, medical and financial text | Ch 11 (N8) |
| **Forge from documents** | Header | Drafts several archetypes from documents | Ch 11 (briefly) |
| **New archetype** | Editor: **Draft it from a description**; **Basics**, **How it works** (tier, thinking style, Runtime Classic/Micro, **Team lead**), **Tools**, **Instructions**; **Create archetype** | Creates a **private** archetype, for the admin only | Ch 11 ⚠ F2 |
| Filters and cards | **All / Yours / Built-in / Shared with you**; **All / Company / Generalists / Specialists**; family chips. Pills **company / yours / shared / built-in**; Share, Edit, Delete, **Make a copy** | Editing a company archetype: "Changes reach everyone on this deck." | Ch 11 |
| **Remove this group for everyone** | Under a Company group | Deletes the group; existing agents keep working | Ch 11 |

## 7. Connections (console)

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Service list | **For everyone**: Google, Microsoft 365, Email (IMAP), Telegram, WhatsApp Web, MCP servers, Systems, Browser, Jev, Soniox, External memory. **This deck**: ChatGPT, Antigravity, Notifications, WhatsApp, Deep memory | A status line per service. Panels split into **For everyone on this deck** / **Your own** | Ch 12 (N7) |
| Google OAuth client | **Client ID**, client secret, **Requested scopes** (with sensitivity badges), the redirect URI; **Save credentials** / **Remove credentials** | One client for the deck; people then just press **Connect Google**. Changing the client or scopes disconnects everyone | Ch 12 |
| Microsoft 365 | **Application (client) ID**, **Client secret (Value)**, **Tenant**; **Save app registration** | Same, for Outlook, Calendar and OneDrive | Ch 12 |
| **Team Telegram bot** | **Bot token**, **On**, **Approve requests automatically**, **Telegram inbox**; **Waiting for approval / Approved / Not approved** with **Approve / Reject** | One shared bot; approve who may use it | Ch 13 ⚠ F5 |
| WhatsApp Web | Kiosk Connections → WhatsApp Web: **Allow WhatsApp Web** / **Turn off** | Lets people link WhatsApp (experimental) | Ch 13 ⚙ |
| MCP sharing | **Share with everyone** / **Stop sharing**; stdio servers; **Deck-wide** / **Private** badges | Makes a server deck-wide; host commands as servers | Ch 14 |
| **Jev team key**, **Soniox team key** | **Share / Replace**, **Stop sharing**; Soniox **Move server key here** | A team key; a user's own key still wins | Ch 14 |
| Antigravity, ChatGPT | **This deck** | The host's own subscriptions | — (N1, N7) |

## 8. BotPort (connecting decks)

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| **Status** | Connected/Retrying/Error, **Hub**, **Test hub**, **Reconnect** | Link health | B1 |
| **Join code** | Paste "bpj1.…" | Fills in the hub's details | B1 |
| **Connection** | **Connect to BotPort**, **Let this deck's agents consult other decks**, **Every user's agents too**, **Hub address**, **Deck name**, **Key**, **Secret** | Live, no restart. Fields can be pinned by `FD_BOTPORT_*` | B1 ⚙ |
| **Exposed agents** | **Expose every agent**, **Let users share their own agents**, **Accept requests from**, **Remote tasks at once**, **Longest remote task**, **Tools remote requests may not use** | What other decks may drive here | B1 |
| **Network**, **Activity** | Other decks; **Done for others**, **Asked of others** | Read-only | B1 |

## 9. Settings (console)

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| **Branding** | **Logo** (up to 512 KB), **Instance name**, **Short description**, **"Powered by Captain" on the sign-in page** | The deck's name and logo in the panels and on the sign-in page | Ch 5 ⚠ F1 |
| **Sign-up** | **Take waitlist applications**, **Waitlist name** | Opens or closes the waitlist | Ch 6 ⚠ F7 |
| **Kiosk mode** | **Off / Everyone / Selected users**; **New users start in kiosk mode** | Puts members in the user view. Reaches signed-in users within about 15 min | Ch 8 (N2) |
| **Agents** | **Docker containers**; **Put idle agents to sleep** after 15 min to 24 h | Where agents run; idle sleep | Ch 8 ⚠ F1 |
| **Custom tools** | **Custom tools**, **Approve tools shared with everybody**, **Run tools only in the sandbox** | The deck switch for custom tools. The sandbox is Linux-only | Ch 15 ⚠ F7 |
| **Agent files** | **Signed files**: fingerprint, **Decks this one trusts**, **Only take files signed by this deck or a trusted one** | Which imported agent files are trusted | Ch 8 ⚠ F7 |
| **Deck-wide profile defaults** | **Company**, **Instructions for everyone** | What every agent knows; "no restart" | Ch 5 |

No switch here needs a restart: `PUT /fd/admin/config` is read live.

## 10. Users, Invitations, Waitlist

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Lists | **Users / Invitations / Waitlist** with counts | | Ch 6 ⚠ F10 |
| Filters | **Search by name or email**; Role; Plan; Status (**Kiosk mode, Approved for Crew, Temporary password, Active today, Daily limit reached, Has free resets**…); Sort | All in the browser; the newest 1000 accounts | Ch 7 |
| **Add user** | **Email**, **Password**, **Role**, **Display name**, **They choose their own password at first sign-in**, **Kiosk mode — simple chat only** | Creates the account at once. **Sends no email** | Ch 6 (N2) |
| Row badges | **(you)**, **Last login…**, tokens this month / all time, **temporary password**, **kiosk**, **crew**, today's use, plan | | Ch 7 |
| Plan and role | Row → **Plan**, **Role** → **Save Changes** | Applies at once; you can't change your own role | Ch 7 |
| Kiosk lock | **Kiosk mode — simple chat only** | Counts only with kiosk mode **Selected users** | Ch 8 ⚠ F5 |
| Crew approval | **Crew — coding agents run for them**: Claude Code, Codex, OpenCode, Crush, Pi; **At once**; **Terminal**; first time **I trust {name} with this server** | Lets them run coding CLIs as the server's user | Ch 15 ⚠ F10 |
| Limits readout | **Max agents, Storage, Requests/min, Spawns/hour, Messages/day, Tokens/day** | Read-only | Ch 9 (N9) |
| **Reset today**, free resets | **Reset today**; **Give 1 / Take 1**; bulk **Give free resets…** with **Most a user can hold** | Today's allowance back; a balance users spend themselves | Ch 9 ⚠ F11 |
| **Agents** | **Agents of {name}**: **New agent, Start, Stop, Restart, Onboarding, Config, Remove** | Acting for the member (logged as `admin_act_as`); not a login-as | Ch 7 |
| **Ask for feedback** | **Send from** (your Gmail or Outlook), subject, message | Emails the member; stamps the row | Ch 10 ⚙ |
| **Set password** | **New password**, **Sign them out everywhere**, **They choose their own at next sign-in** | The only way to sign someone out | Ch 7 |
| **Delete** | "…This cannot be undone." | Removes the account and its data | Ch 7 ⚠ F4 |
| Invite | **Invite by email** → **Email, Name, Role, Kiosk mode, Personal note**; send **from Gmail / from Outlook / Don't email — I'll copy the link** | A one-time link valid for 7 days. Email goes from the admin's own mailbox | Ch 6 ⚙ ⚠ F9 |
| Invite rows | **Resend via Gmail/Outlook**, **New link**, trash; filters **Pending / Expired / Accepted** | A new link kills the old one | Ch 6 |
| Waitlist | **When I approve someone, email them**: from Gmail / from Outlook / don't email; **Approve & email**, **Approve**, **Reject** | Approving makes a member account with the kiosk default | Ch 6 ⚠ F9 |

**Not in the UI** (N9): editing a member's name or email, per-user limit
overrides, suspending without deleting, and signing out without a new password.

## 11. Activity

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Window and tiles | **14 / 30 / 90 days**; **Active this week, Quiet, Never started, Not written to** | Who uses Captain and who doesn't | Ch 10 |
| Gmail bar | "Your Gmail (…) is counted too" | Your newest email each way with each person | Ch 10 ⚙ ⚠ F10 |
| Rows | Day strip, "Typed …", **Details** → **What they did / You and them** | | Ch 10 |
| **Write** | **Message / Ask for feedback**, **Send from**, **Subject**, **Message** | Email from your own mailbox | Ch 10 ⚙ |
| **Mark as written** | WhatsApp, Phone call, In person, Email, Telegram, Other; **About** | Records contact made outside the deck; every admin sees it | Ch 10 |

## 12. Usage & limits

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Tiles | **Messages today, AI tokens today, People active today, Spend, last 30 days** | | Ch 9 |
| **Today, by person** | Person, Plan, Messages, Tokens, "/ limit" | Who's near the limit (top 25) | Ch 9 |
| **Model spend** | **7 days / 30 days / All time**, **By person**, **By kind of run** | Dollars spent on models | Ch 9 (N6) |
| **Plan limits** | **Messages a day, AI tokens a day, Agents, Storage (MB), Requests a minute, New agents an hour** × free / premium / enterprise; **Save limits** | Live. Off on the desktop deck | Ch 9 ⚠ F3 |
| **Let users bring their own API keys** | Switch | Users on their own keys skip the daily limits | Ch 9 |
| **Recent activity** | Last 30 events | Sign-ins, resets, acting for someone | Ch 9 |

## 13. Audit

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| **Integrity** | **Check now** | Checks the register's hash chain and missing records | Ch 16 |
| Retention | **Keep tool calls for** 30 days … 2 years; **Save** | 7–3650 days | Ch 16 ⚠ F10 |
| **Tool calls** | Search, time range, Person, agent, tool, kind, outcome; **CSV / JSON lines** export | Every tool call every agent made | Ch 16 |
| **Register history** | Checks, exports, retention changes, prunes | | Ch 16 |

## 14. Updates

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| Check | **Check now**; **This deck**: commit, branch, upstream | | Ch 17 |
| Can't update | **This deck can't update itself** + why | Not a git checkout, no upstream, or the desktop app | Ch 17 (one line) |
| **Update now** | **N new commits** → **Update this deck to {sha}?**: **Stop them after the countdown** / **Wait for them too** | Tries the new version on a spare port, gives everyone a countdown, stops agents, fast-forwards, restarts in place, and rolls back if it doesn't answer in 5 min; emails every admin | Ch 17 ⚠ F10 |
| **Automatically** | **Off / Tell me / Install by itself** | Checks every 15 min | Ch 17 |

## 15. Admin-only parts of the user view

| Feature | Where | What it does for the admin | Mark |
|---|---|---|---|
| **Switch to admin view** | Kiosk Settings ("Models, archetypes, connections and settings"); the shield icon | Into the console (apps). On the web the icon opens the console | Ch 3 |
| Admin's own agents | — | No confinement; shell, code and host tools | Ch 3 (one line) |
| **Captain Swarm** | Kiosk Settings: "Many tries at a task, document or research; Captain checks each" | Admin-only while it's tested; never on the desktop app | B2 |
| **Link a folder** | Settings → Shared folders → "From the computer this runs on" → **Use this folder** | Mounts a server folder into the shared folders | B2 (N7) |
| Custom tools → **Approvals** | **Approve / Decline**; bell "…asks to offer the custom tool … to everybody" | Approves tools offered to everybody | Ch 15 ⚠ F5 |
| Agent backups → **Decks this one trusts** | Kiosk Settings → Agent backups | Same as Console → Settings → Agent files | Ch 8 |
| Profile → **Deck-wide** | Read-only for members | Same as Console → Settings → Deck-wide profile defaults | Ch 5 ⚠ F5 |
| Crew as an admin | Every CLI, 4 at a time, terminal, **A folder here**, the host's own logins; Sites → **An app that runs** | Full Crew | Ch 15, B2 |
| Network sharing | Agent ⋯ → **Stop sharing on network**, "On network (admin)" | Takes any agent off BotPort | B1 |
| Update proposal from chat | An admin's agent can propose updating the deck | | — |

## 16. Out of scope: the full Flight Deck's admin pages

These pages duplicate the console, or live where admin kiosk mode can't go:

- **Admin Panel** (Usage / Plans / Settings / Integrations);
- **Users**;
- **System Processes**: everyone's processes, with stop and stop tree;
- **Agent Folders**: orphaned agent folders, with clean-up;
- **Hosting** "Built app";
- **Library** → Publish to team, which is also Console → Models.

**Gaps in admin kiosk mode:**
- An admin there can't see everyone's processes or clean up orphaned agent folders. Overview's **This machine** shows load, memory and disk only.
- Two in-app hints still point at the old pages (F5).

## 17. Found while taking stock

The **F** items are visible in a chapter and are listed in the plan's "Fix before
filming". The **N** items aren't on camera.

- **N1** The host's ChatGPT account (email, plan, account id) is shown to every signed-in user under Connections → ChatGPT, with no admin gate (`codex_oauth_routes.py:59,93`).
- **N2** Kiosk mode and the forced password change are front-end gates only (`admin_routes.py:560-564`; `App.tsx:694-798`). The narration mustn't call them a security boundary.
- **N3** The default `FD_DATA_DIR` is relative to where the deck starts (`server.py:277`).
- **N4** The docs contradict the code:
  - `docs/guide/getting-started.md:38` says to turn sign-in on, though it's on by default;
  - `docs/team-deployment.md:95` names a "*No account?*" label that doesn't exist.
- **N5** Team keys for an endpoint (e.g. DeepSeek through a base URL) have no UI, and Overview's API-keys step doesn't count them (`admin_routes.py:965`; `ModelsPage.tsx:859`).
- **N6** **Model spend** (the cost ledger) and the Users page's token totals come from different ledgers.
- **N7** Things shown that don't work:
  - members get an empty Antigravity tab;
  - Hosting offers members a "Built app" the server refuses;
  - **Link a folder** shows under `FD_LOCKDOWN` and in the desktop user view, then fails;
  - Connections lists **Systems** and **Browser** under **For everyone**, though they're personal.
- **N8** **Generate a group** uses the Reasoning tier, while Draft and Forge use the **Designs teams in Agent Forge** tier.
- **N9** Rows mark per-user limits "(custom)", but nothing in the UI sets them. There's also no suspend, no plain sign-out, and no way to edit a member's name or email.
- **N10** The old Admin Panel's plan **Save Changes** swallows errors (`AdminPage.tsx:181`).
