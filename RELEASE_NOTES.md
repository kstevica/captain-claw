# Captain Claw v0.9.4 Release Notes

**Release title:** Gangway
**Release date:** 2026-12-08

Your agents can have visitors now. Make an agent public and it gets a page of its own on your deck, for
people with no Flight Deck account: customers, clients, a class. Hand out access codes or let anyone in
with the link, set what each visitor may spend, and see what they ask in the Public console. Visitors
get their own chats, files, memory, reminders, phone notifications and apps you make for them, and their
own AI assistants can talk to the page too.

112 pull requests, #784 to #898. Also in this release: **Team up**, where an agent splits a task among
helpers that are copies of itself; members of a shared agent who keep everything private; serving decks
that run one closed agent for each outside user; and Captain for Chrome 0.13 in several Flight Decks at
once. **Before you update, make sure the deck's data key is in your backups**: Google and Microsoft
sign-ins are sealed with it on first start (see [Upgrading](#upgrading)). Then restart Flight Deck and
every agent, hard-refresh the browsers, and reload Captain for Chrome.

## Public agents: your agents get visitors

A public agent answers people who will never have an account on your deck. One code is one visitor: their
own conversations, files, memory and allowance, and nothing of yours they weren't meant to see. You
decide who gets in and how much each one may spend, and you can read every conversation (the page tells
visitors so) (#861–#898).

Public agents are off until an operator turns them on (`FD_PUBLIC_AGENTS=1`, see
[What it takes to run](#what-it-takes-to-run)). The full walk-through is in the
[Public agents guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/public-agents.md).

### Make an agent public

1. Open your agent's **⋯ → Share…** and switch the dialog from **Team** to **Public**. Deck admins can make
   their own process and Docker agents public.
2. Under **Give *Agent* a page of its own**, choose **Its address** (`front-desk`) and press **Make it
   public**. An agent is shared with your team or public, never both; if people have it, the button says
   so (**Stop sharing with … and make it public**).
3. The page is at `https://deck.example.com/a/front-desk`. **Share…** now opens the
   [Public console](#the-public-console), with **Copy**, a **QR code** and **Open to visitors** (switch it
   off and visitors see that the agent is taking a break).
4. In **Page**, give it a name, a tagline, a **Welcome message** and up to four **Starter prompts**, with
   a live phone preview. The agent's picture is its face everywhere: sign-in cards, the chat, the browser
   tab and the icon on a visitor's home screen.

### Who gets in

- **People with a code** (the default). **Visitors → New codes**: how many (up to 500 at a time, 2,000 per
  agent), a label for you, **Messages a day** and **Tokens a day** for each (50 and 500,000 unless you change them),
  and when they expire (never, or up to a year). Copy a code, **Copy link with the code**, show a QR code or
  export them as CSV. **Revoke** signs a visitor out and keeps their data; **Delete…** removes their
  chats, files and tables.
- **Anyone with the link** (**Settings → Who can come in**). A new visitor presses **Start chatting** and
  gets a code of their own, shown once to keep for their other devices. These codes have their own limits:
  20 messages and 200,000 tokens a day, and at most 100 new visitors a day, unless you change them.
- **Your deck's sign-in page lists public agents first**: a card with the agent's greeting, *Try asking*
  starters and **Start a conversation** or **Enter your access code**. Switch **Show on the sign-in page**
  off to keep a page unlisted.
- **Visitors sign in once per device**: **Remember me on this device** keeps them in for 30 days. A visitor
  can add your other listed agents that let anyone in from **More agents**, and stays one visitor there: one name, one
  allowance, one memory.

### What a visitor gets

- **Three conversations** with the agent's replies streaming in, its step notes as it works (*"Let me check
  the fee table first."*, folded to **3 steps** afterwards), questions and approval cards.
- **Their own files**: up to six per message, 25 MB each. Files the agent makes show as links under the
  reply; Markdown, CSV tables, HTML pages and code open in a viewer by type.
- **Memory**: up to 30 short notes that every one of your agents reads for this visitor. Agents note what's
  worth keeping as they talk (*"Front Desk remembered · Undo"*); the visitor edits or forgets any of it in
  **Menu → Memory**.
- **Scheduled tasks**: *"Every weekday at 8, give me the day's opening hours"*. Up to five, at most hourly,
  in the visitor's time zone, listed under **Menu → Scheduled**. They're kept to the visitor alone: they
  never show in the deck's scheduler, task board or exports, for anyone.
- **Notifications on their devices**: **Menu → Notifications → Notify me on this device**, and a reply or
  a task's result that lands while the page is hidden or closed reaches them. On iPhone this works from
  the Home Screen, which an **Add to Home Screen** card offers after the first reply.
- **On a phone**: **Share** on each reply and file, sends the file itself, never a link.
- **A dropped connection loses nothing**: a message sent during a refresh, an agent's nap or a deck
  restart waits on the device and goes out when the chat is back. A reply cut off gets **Ask again**, and a
  deck update counts down on the page instead of breaking it.
- **The agent's knowledge, read-only**: the agent answers from the documents in its `knowledge/` folder.
- **Pictures looked at**, when the agent can see images.

### What visitors can't reach

Visitors see only their own conversations, files, tables, memory and tasks; other visitors never see
theirs. On a visitor's turn the agent has no Google or Microsoft accounts, deep memory, `vfs:` folders,
custom tools, commands, other agents or your workspace files, and its tool descriptions say so before it
tries. Your insights, playbooks, tables and knowledge are read-only to them. Visitors have no Flight Deck
account: their sign-in works only on their page's own routes. Every visitor and member turn runs on your
instructions, job description and lessons, also right after the agent restarts (#870).

### Limits and the visitor line

What a visitor spends counts against their code's day, the page's day (**Daily limits for the whole page**,
none unless you set them) and your own allowance. All visitors of all public agents on the deck share one
line, so a busy page can't starve the others:

- by default at most 6 replies at once on the deck, and one running reply per visitor;
- a waiting visitor sees *"You're 3rd in line"* and can **Leave the line**;
- a message that waited but never reached the agent goes back to the visitor's day;
- an admin sets **Replies at once**, **Most for one agent** and **Line length** in **Console → Public
  agents → Visitor line**, and each agent can have its own **Replies at once → At most**.

### The Public console

Once an agent is public, its **Share…** opens the **Public console** full window (#883–#885, #887, #888).
Seven sections:

| Section | What it's for |
|---|---|
| **Overview** | **Today · Last 7 days · Last 30 days · Last 90 days**: questions, visitors who asked (new, came back), conversations, files made, scheduled runs; charts by day, hour and weekday; **What they ask about**, **How the agent helps them**, **Latest questions**, **Who comes most**, **Files it made**. Every item opens its conversation. |
| **Conversations** | Every visitor's chats as their page showed them: their messages, the agent's replies and files, its steps folded to one line. Chips **All · Started today · Active today · This week**, a visitor picker and **Words they asked**. |
| **Owner chat** | **Ask about your visitors**: *"Who seems stuck or unhappy, and why?"* The agent's own model reads the span's conversations, with no tools and no memory, and answers you alone. **Write to a visitor**: up to 4,000 characters into their latest chat, shown as *"Your name · owner of this agent"*; a visitor away from the page gets a notification if they turned them on. The agent reads your note with their next message and doesn't answer it by itself. |
| **Visitors** | The access codes: **New codes** (for **People** or **AI agents**), and **Their conversations** on each row. |
| **Apps** | Small web apps for visitors; see [Apps](#apps-for-visitors-and-members). |
| **Page** | Name and tagline, **Welcome message** with a formatting bar, **Starter prompts**, colour and theme, with a live phone preview. |
| **Settings** | One form, one **Save changes**: **Who can come in**, **Other AI agents**, **Connected systems**, **Daily limits for the whole page**, **Replies at once**, **Address**, **Make private**. An empty number box means no limit. Letting anyone in, letting AI agents in, ticking new connected tools or changing the address asks once. |

The console reads the agent's conversation store as it is, so it calls no model (except **Ask about your
visitors**) and works while the agent sleeps. Each section loads fresh when you open it, and **Refresh**
says when it was *"Updated at 14:32"*. Admins see every public agent under **Console → Public agents**,
where they can pause one or make it private; its owner is told.

### Other AI agents can talk to your page

A visitor's own assistant (Claude, ChatGPT, Cursor) or your own software can use a public page over MCP,
as a visitor with that code's chats, files, memory and limits (#889).

1. Console → **Settings → Other AI agents** → **AI agents can connect** (off until you turn it on), then
   **Save changes**.
2. Hand over the **MCP address**, `https://deck.example.com/a/front-desk/mcp`. Visitors find it on their
   page under **Menu → Your AI assistant**.
3. The assistant signs in with an access code on your deck's own **Connect to …** page (or **Make me a
   code**, when the page makes codes for new visitors). A script can send the code as a bearer key.

It gets six tools: `about`, `ask`, `check`, `read`, `files` and `inbox`. On top of the code's daily limits:
**Agent messages an hour** (30 per code by default), one turn at a time, and for codes made **For: AI
agents**, 20 messages and 200,000 tokens a day. The visitor's page marks those messages *"Sent by your
agent · Claude"*, the console *"Sent by their AI agent"*, and **Conversations** gets an **Agents** filter.

### Visitors can use your systems, on your account or their own

A public agent can answer visitors with tools from your MCP servers and from plain HTTP APIs (#890,
#891).

1. **Connections → MCP servers → Add MCP server**, type **API**: a base address, a **Sign-in** (None, Bearer token, Key in a
   header, Key in the query, User + password, Client credentials) and **Operations**, typed in or read from
   **Paste OpenAPI**. Each operation becomes a tool. Your agents can use it too.
2. In the same form, **Public pages' visitors** says whose account a visitor's call uses: **Your
   connection** (the default), **Their own key**, or **Their own sign-in** (OAuth in a popup; copy the
   **Redirect address** shown into the system).
3. Console → **Settings → Connected systems**: tick the tools this page may use, up to 32. Saving asks
   before new tools go live, because anyone with a code can ask for them.

When the agent needs a visitor's account, a card above their message box asks them to **Sign in** or
**Add key**, then **Ask again**; **Menu → Connected accounts** manages them later. A visitor's call carries
only their own credential, never yours, and you see only a count (*"Visitors sign in · 3 connected"*).
Flight Deck checks every call: the page is public and not paused, and the tool is ticked.

### Your agent in the visitor's Chrome

With Captain for Chrome 0.13, a visitor connects the extension to the page (**Menu → Captain for Chrome**,
paste the page's link, **Connect**) and can send it pages from their browser (#864). Then, if they turn on
**Let *Agent* use this browser** (off by default, per page), the agent can open a site that blocks it in
the visitor's own Chrome, in its own tabs, while they watch, with **Stop** and **Turn off** in the panel
(#892). It acts only during that visitor's turns, never runs scripts, downloads, uploads or types secrets,
and never uses the deck's own browser with your sign-ins on a visitor's behalf.

### Apps for visitors and members

Give the people who use an agent small web apps: a sign-up form, a tracker, a log (#893, #895–#898).

1. Console → **Apps → New app** for a public agent, or **Share… → Team → Apps** for one shared with your
   team.
2. Make it one of three ways:
   - **Describe it → Build it**: Code's pipeline plans it, builds it, reviews it, checks it in a browser at
     phone size and fixes it, on your Code models. It often takes 10–30 minutes; follow the steps and the
     log, and **Stop** it any time. **Quick draft** is one answer from the agent's own model.
   - **HTML**: paste it, **Upload .html**, or **Open in editor** for a full-screen code editor.
   - **Agent's files**: an HTML file the agent made.
3. Every app gets an **App check**, an **Icon** from 32, its record fields, and **Live** / **Can write in
   the chat**. **Skill for coding agents** downloads `captain-app-skill.zip`, so Claude Code or another
   coding agent can build apps for this agent on your own machine.

Visitors open apps from the **Apps** button in the page's header, cards in an empty chat and **Menu →
Apps**; members from **⋯ → Apps** on the shared agent; you from **⋯ → Apps** on your own agent. Each app
saves to one table in the agent's datastore. Everyone sees and changes only their own records, and you see
them all under **Entries**, with search, sort, a filter on every column and **CSV**. People can also just
tell the agent (*"I ran 5 km today"*): the new `apps` tool saves it to their records. Apps run in a
sandboxed frame that can't call the network; their only way out is Captain's own bridge.

### What it takes to run

- `FD_PUBLIC_AGENTS=1`, with `FD_AGENT_SHARING=1` and sign-in on (`FD_AUTH_ENABLED`, on by default).
- HTTPS: sign-in cookies, notifications, the home-screen app and the phone's share sheet need it. A reverse
  proxy must pass `/a/…` and `/fd/public/…`; for visitors' Captain for Chrome also `/fd/clip/…` with its
  WebSocket; for other AI agents also `/.well-known/oauth-*`, `/authorize`, `/authorize/public`, `/token`
  and `/register`. Set `FD_PUBLIC_URL` if the proxy doesn't pass the host.
- **Notifications need no setup.** The deck makes its own signing key at `<FD_DATA_DIR>/web-push-key.pem`
  on first use; keep it with your backups, and let the deck reach the browsers' push services over HTTPS.
- Visitors' own accounts are sealed with the deck's data key (`cryptography` and `<FD home>/data_key`, or
  `FD_DATA_KEY_FILE`).
- Optional: Playwright with Chromium for the browser half of the app check, Code set up for **Build it**,
  and on Linux a colour emoji font (`fonts-noto-color-emoji`) for emoji home-screen icons.

## Team up: the agent splits a task among helpers

When a task has two to four separate parts (several subjects to research or compare, a long list, report
sections that each need research), the agent offers a team of **helpers**: copies of itself, with its
memory, tools, connections and model. They work on the parts at the same time, in the background, while
you keep chatting, and the agent writes one reply when they're done (#818–#824, #826).

1. Ask for something with separate parts. The agent shows a card with the parts and **Team up** /
   **Do it alone**. Or type `/team <task>` to start one at once (unless Team up is **Off**).
2. The **Team** panel opens beside the chat (its own view on phones): a live card per helper with its
   **Transcript**, a timeline, a **Board** where helpers post findings and ask each other or the lead, and
   **Stop all**.
3. When the helpers finish, the agent answers once. **Stop all**, or a stopped helper, hands over the work
   done so far. While the panel shows a finished team, **To team** (⌥Enter) sends a follow-up round to the
   same helpers.

- **Where to set it**: **Team up** in the agent's settings (the classic config editor, or the kiosk
  **Agent settings** for process and Docker agents): **Off**, **Ask me** (the default) or **On** (starts
  by itself), and **Helpers at most** from 2 to 4 (default 3).
- **On Telegram and WhatsApp** the agent proposes the team in one line and starts on "yes"; the finished
  reply comes back to that chat. `/team` works there too.
- **Later**: *"What did the second helper find?"* works after a restart. The agent learns once over the
  team's work, and **Teams** in the conversation bar lists the last 30 runs.
- **What helpers can't do**: send, pay, change mailboxes, calendars, contacts or drives, write memory or
  settings, or start other runs. Team up isn't offered to members of a shared agent, to visitors, to
  automatic runs, or on a model served from the same machine.
- The panel shows **Tokens so far**. A team has no budget cap in this release.

## Shared agents: everything a member does stays private

- **Share… in the kiosk** (#849, #850): your own agent's **⋯ → Share…** and **Shared context…**, in the
  **Who it is** group. Before, sharing lived only in the classic layout. Needs `FD_AGENT_SHARING=1`.
- **Everyone on this deck** (#851): one switch in the Share dialog gives the agent to every account, and to
  every account made later. Turning it off removes only the people the switch added.
- **Private by design** (#854, #855): a member opens only the files saved in their own chats or uploaded by
  them; their data tables, context packs, insights, playbooks and topics are theirs and the owner's. They
  still read the owner's tables and learnings, read-only. Another member's item reads as "not found", and
  two members can each keep a table called "contacts". The owner opens everything; the owner's own tools
  leave members' learnings out unless asked (`include_members`).
- **A thousand people at once**: account creation is one transaction (#852) and password hashing runs off
  the event loop (#853), so a burst of sign-ups or sign-ins no longer stalls the deck. On a test deck, 1,000
  accounts made at the same time, each getting an agent shared with everyone, gave no errors.

## Serving decks: one closed agent for each outside user

For an operator who builds one agent on an ordinary deck and serves it through another system (a portal,
a chat app, a CRM) to many outside users (#832–#837, #839, #840, #843, #845, #846):

- **Each user gets a closed copy of the agent** in its own process, from a read-only template plus a
  private home: their own conversations, memory, files and accounts, nothing shared between users.
- **On Linux 6.7+ each process runs in a sandbox** (Landlock and seccomp) that writes only its own home and
  reaches only the deck, the web and the model; it fails closed. Processes fork from one loaded parent: on
  test data about 130 MB per active user instead of about 500 MB, and under a second from wake to reply.
- **Users connect their own Google, Microsoft or IMAP mail** through one-time links the outside system
  hands them; the operator never sees their credentials.
- **Corrections become lessons for everyone only after the agent's manager approves them**, in the
  console's **Lessons**.
- **New versions arrive as signed `.captain` releases**: **Console → Releases → Install a release**, then
  **Make current** or **Roll back to this**. Running users move once idle, never mid-turn.

A serving deck is a deployment of its own (`FD_SERVING=1`, sign-in required): no kiosk, no full Flight
Deck, only the Admin console, and its background features (schedules, Bat, First Mate, Crew …) are off.
The outside system drives it through agent links (`/link/users`, and every message names its `"user"`).
Set one up with [docs/serving-closed-agents-plan.md](https://github.com/kstevica/captain-claw/blob/main/docs/serving-closed-agents-plan.md),
whose §8 is the checklist before real users.

## Keep on course

Weak models lose the request in long tool chains. Three things keep it in front of them (#812–#816,
#825):

- **A task anchor** in every session: the person's request, its newest additions, their latest message and
  the requirements, first in the live notes from a turn's second model call on. Always on.
- **Jev checks the course** (with a Jev key): at the start of a turn, every 6 tool steps, after a
  compaction and after 3 failed tool results in a row, Jev rates the stage and whether the agent is on
  track, and only when it's sure adds one line to refocus, finish or ask you. The status line shows
  *"Stage 3 of 5 · producing"*, and each decision shows in the chat's steps as a **Jev** line with how sure
  it was. Switch it in the agent's settings, **Model & thinking → Keep on course → Check progress with
  Jev** (on by default).
- **Basna and Vatra workers** each get the run's goal and their own part as their anchor, and a **Stage
  n/5** pill on their cards; two off-track checks in a row bring an **Off track** warning.

### Better answers at Persistent and Ambitious

At Drive **Persistent** and **Ambitious** (Diligent is unchanged), a turn goes back once when:

- the reply hedges between two readings of the request, so it settles on one;
- the answer rests only on search snippets, so it opens the sources;
- a data file the turn wrote doesn't parse (`.ics`, JSON, JSON Lines, XML, YAML, TOML), with the file, line
  and reason (#817).

The check before delivery also reads a short request like *"compare them"* against the exchange before it
(#825). **Tasks** shows what the agent's own checks caught on each turn, under **What happened**: *"Said
an email went out that wasn't sent ×2 · fixed before it answered"* (#803). When thinking uses up a call's
whole output, the rest of the turn runs one effort level lower (#809).

## Captain for Chrome 0.13 and the browser

- **Several Flight Decks in one browser** (#793): click the deck's name at the top of the panel → **Your
  Flight Decks** → **Connect another Flight Deck**. Agents on every deck use it; tab groups, Stop, the
  search engine and runs stay separate per deck. Your existing connection carries over.
- **The sidebar shows Captain for Chrome** (#791, #856): a **Browser** group with a **Chrome extension**
  row, amber until it's connected, green when it is, and pulsing while an agent works (*"Researcher ·
  Opening example.com"*). Click it for setup steps, what each browser is lent for, and each step agents
  took there, said in full (*Clicked button "Post"*, *Typed 48 characters into textbox "Comment"*). Typed
  text is never shown.
- **`browser` does more per call** (#795): `batch` runs up to 10 steps in one call, each checked like a
  single call (anything that needs your approval is refused up front); `read` reads up to 6 pages at once
  in background tabs. The headless browser waits for a page to finish drawing instead of a fixed pause.
- **A blocked site goes on in your Chrome** (#790): when a site blocks the deck's headless browser, the
  page reopens in your connected Chrome and the agent carries on there. Never on a shared-agent member's
  turn, and not after **Stop**.
- **Disconnect works** (#804): the panel asks in its own box (Chrome's side panel silently ignored the old
  prompt), and with two of your browsers on one deck, agents use the one where that deck is in use.
- **Visitors of public pages** can connect it too, and let the page's agent use their browser (#864,
  #892).

## Web playbooks and the ask dialog

- **A playbook asks once, up front** (#785, #786): what only you can give comes in one ask dialog before
  the page opens; declined or unanswered, the page doesn't open. Booking playbooks take name, email and
  phone, filled from what the agent already knows, so the dialog asks only for what's missing. Every
  playbook runs in your Chrome when Captain for Chrome is connected. 440 playbooks now.
- **Suggested answers you take with Tab** (#787): a question can carry a suggestion, greyed in the box with
  *"Suggested — your profile"* under it. **Tab** takes it and moves on, so a form the agent could fill is
  Tab, Tab, Enter. A suggestion you don't take is never sent, and secret fields never get one.
- **Number fields keep to a range** (#789), and scrolling over one no longer changes it.

## Chat and Flight Deck

- **How it runs** (#827): the model, reasoning effort and Drive pickers are one button in the chat box,
  named after the model plus any pick that isn't Auto (*"Sonnet · High · Ambitious"*).
- **Messages written while the agent is busy go as one** (#796): one bubble, one turn, *"These 3 send as
  one message when Researcher is free"*. **Send all at next step** hands them to the running turn.
- **⋯ → Rename** for every agent (#794), in the simple layout and the kiosk too; **It goes by this name
  too** changes how the agent introduces itself.
- **CSV and TSV files open as tables** wherever a file opens (#784), with search, sort and column filters.
- **The Library keeps agentic screenshots apart** (#788): **Show → Files / Agentic screenshots**, and scans
  no longer spend a vision call on them.
- **Flight Deck tells you when your background model stops working** (#797): one item under **Needs you**
  names the model, says why in plain words and what's waiting, and points to **Console → Models**. It
  clears itself when a call works again.
- **WhatsApp Web auto-replies see the photos** posted in the chat (#800), up to 3 from the recent messages.
- **Agents that see images check the pictures they make** (#844): charts, diagrams, pages and slides, a few
  rounds at most; `visualize` hands them its rendered PNG.
- **Public links for shared-folder files and whole folders** (#859): **Public link**, **Public link to the
  folder**, **Public link to this folder**. A folder becomes one snapshot with **Download .zip**.
- **Make it a company archetype** keeps an onboarded agent's documents, lessons, skills and exam (#802).

## First Mate, Bat and usage limits

- **Tell a running run something** (#860): a box at the bottom of a First Mate run's card (*Tell this run
  something…*) takes a message and files from your computer, pasted text, links or agents' files. The step working now gets it mid-turn, and
  later steps, the planner and the reviewers read it too. It widens no grants.
- **A run sets its own safety ceiling** (#858): a Bat run's **Limits…** and a factory's **Safety stop**
  (when **Cap per run** is **No cap**): the deck's, 10M to 1B tokens, or never.
- **Bat coding steps start a real Code session** (#857).
- **An agent on a subscription plan** (ChatGPT through the Codex login, or a Claude plan) that hits the
  plan's usage limit ends the turn with *"I'll carry on by myself at 14:05"* and sets one job that carries
  on in the same chat after the reset (#801). It's under **Scheduled tasks → Set up by agents**, where you
  can remove it.
- **Crew tasks** on your own Claude Code or Codex login wait for the reset and carry on (#798); the board
  shows **Waiting for a slot**.

## Safer

**Safety guards**, on for every agent, with no model call, each switchable under `guards.safety` (#808):

- credentials in tool output are masked before the model sees them;
- a commit, push or pull request is refused while outgoing files hold credentials;
- reads of credential stores (`~/.ssh`, `.git-credentials`, `.netrc` …) are refused;
- content whose instructions would capture the camera or screen, send data out or run a downloaded script
  gets a warning beside it;
- **`write` won't replace a file the agent didn't write** unless it passes `overwrite=true`, and then keeps
  the old one as `<name>.previous<ext>`.

Also:

- **Google and Microsoft sign-ins are encrypted at rest** with the deck's data key, on every deck (#835).
  Rows from before are sealed on first start.
- **An admin acting for someone can't take their data out** (#802): exports give only a Template, and the
  person's backups and learned-data review are refused.
- **Mail connections** (IMAP and SMTP) connect only to the address that was checked, with TLS verified
  against the host name, and never to link-local or cloud-metadata addresses (#840).
- **Only admins set up the deck's deep memory** connection or claim documents nobody owns (#840).
- **Imported agents' own scheduled jobs arrive paused** (#799), so a copy doesn't fire its source's jobs;
  restoring a backup or undoing an import leaves them paused too.
- **A background call can't end a turn early** (#842); before, an agent link could get a turn with no
  answer.

## Fixes

- **Flight Deck's memory no longer grows until it's killed** (#830, #886): agents and the deck share one
  TLS context per thread instead of one per request, and on Linux freed memory goes back to the system
  (`CAPTAIN_MALLOC_TUNE=off` turns that off).
- **Streamed calls record their tokens again on LiteLLM 1.109 and later** (#806), which a fresh install
  picks up; usage, spend limits and costs were reading 0.
- **A picture's type comes from its bytes** (#810): a JPEG saved as `.png` no longer ends the turn.
- **A picture turn isn't saved twice** after a reconnect (#792). Rows duplicated before stay.
- **"~" words in a shell command** (`~1.5`, `~March`) no longer end the turn (#817).
- **Picking File library documents while setting up an agent** works again (#838).
- **Intel Macs install the desktop app again** (#831): they get the `cryptography` and `bcrypt` versions
  that still ship Intel wheels, and the release script checks every platform installs from wheels.

## For benchmarks

`captain-claw-once` runs one task headlessly through a private Flight Deck and writes `result.json`, with
a Harbor adapter in `evals/harbor/` that runs at maximum effort and Ambitious Drive, locked for the run
(#805, #807, #809, #810). The first report, a local Qwen model and Haiku 5.5 on WildClawBench, is in
`evals/results/wildclawbench/report.md` (#811).

## Upgrading

1. **Back up the deck's data key** (`<FD home>/data_key`, or the file `FD_DATA_KEY_FILE` names) before
   you update, and keep it with the deck. On first start, Google and Microsoft sign-ins are sealed with it;
   a deck that later starts without it shows them as not connected, and people have to connect again.
2. **Update the code** (`git pull` + `pip install -e .`, or **Console → Updates**; installed desktop apps
   update themselves), **restart Flight Deck, then every agent**, and **hard-refresh** every browser tab.
   Database tables and columns are added on start; there are no migrations to run. The only dependency
   change is `cryptography` and `bcrypt`, which stay on older versions on Intel Macs.
3. **Reload Captain for Chrome** (0.9.0 → 0.13.0): **Connections → Browser** → download it, unzip it over
   the folder Chrome loaded, then **Reload** in `chrome://extensions`. Your connection carries over as the
   first deck.
4. **Public agents are off** until you set `FD_PUBLIC_AGENTS=1` with `FD_AGENT_SHARING=1` and sign-in on;
   see [What it takes to run](#what-it-takes-to-run). **Everything in a public agent's `knowledge/` folder
   is readable to its visitors and members** (read-only), so check it before you make an agent public or
   share it. Back up `web-push-key.pem` with the data folder.
5. **Agents will offer teams.** Team up starts at **Ask me**; set **Team up** to **Off** on an agent to
   keep it as it was.
6. **`write` won't replace a file the agent didn't write** without `overwrite=true`, and the other safety
   guards are on. Switch one off under `guards.safety` in the agent's config.
7. **Imported agents' own scheduled jobs arrive paused**, and so do they after a restore or an undo.
   Resume the ones you want under **Scheduled tasks**.
8. **Company archetypes** that lost an onboarded agent's documents and lessons: promote the agent again
   with **Make it a company archetype**.
9. **On Linux**, the deck and agents hand freed memory back to the system. `CAPTAIN_MALLOC_TUNE=off` turns
   that off; `MALLOC_ARENA_MAX` and `MALLOC_MMAP_THRESHOLD_`, if you set them, win.
10. **New in the config**: `guards.safety.*`, `context.task_anchor`, `tools.jev.course_check`,
    `datastore.max_member_tables`. **New environment variables** (all optional): `CAPTAIN_MALLOC_TUNE`,
    `FD_CREW_LIMIT_MARGIN_SECONDS`, `CLAW_LIMIT_MARGIN_SECONDS`, `FD_COURSE_MAX_CHECKS_PER_RUN`,
    `FD_MCP_TASK_MAX_SECONDS`, `CLAW_LOCK_REASONING_EFFORT`, `CLAW_LOCK_DRIVE`, and for serving decks
    `FD_SERVING`, `FD_SERVING_SANDBOX`, `FD_SERVING_SANDBOX_PORTS`, `FD_SERVING_ENV`, `FD_SERVING_FORK`,
    `FD_SERVING_NEW_VERSION_QUIET_S`.
11. **89 built-in tools** (88 in the desktop app): new are `apps`, `team`, `visitor_memory` and
    `visitor_schedule`.

## Pull requests

- **Public agents**: #861–#893, #895–#898 (#874 and #886 are fixes along the way)
- **Team up**: #818–#824, #826
- **Shared agents**: #849–#855
- **Serving decks**: #832–#837, #839–#841, #843, #845–#847
- **Keep on course and answer checks**: #803, #812–#817, #825
- **Captain for Chrome and the browser**: #790, #791, #793, #795, #804, #856
- **Web playbooks and the ask dialog**: #785–#787, #789
- **Chat and Flight Deck**: #784, #788, #792, #794, #796, #797, #800, #802, #827, #844, #859
- **First Mate, Bat and usage limits**: #798, #801, #857, #858, #860
- **Safety**: #799, #808
- **Fixes**: #806, #810, #830, #831, #838, #842, #848
- **Benchmarks**: #805, #807, #809, #811

Full list: [github.com/kstevica/captain-claw/pulls?q=is:merged](https://github.com/kstevica/captain-claw/pulls?q=is%3Apr+is%3Amerged+merged%3A2026-11-24..2026-12-08)
