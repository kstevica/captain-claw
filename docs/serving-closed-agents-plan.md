# Serving one agent to many people — plan

An agent is built on a Captain deck, then served through external systems to as many as ~10k
people. Each person gets a **closed agent**: their own conversations, memory, files and
accounts, shared with nobody else. All of them run on shared machines.

Written 2026-12-03. The owner made the decisions in §2 in conversation that day. P0 to P9
are built and merged, and shipped in Captain Claw 0.9.4; each phase in §7 says what was built and
on which branch. P0
measured on Linux on 2026-12-04 (§4). The deck's screens for P6 and P7 came after, on
2026-12-04 (§7, "Screens").

Related plans:
- [agent-export-plan.md](agent-export-plan.md): `.captain` bundles, which become the release
  format here.
- [agent-os-sandbox-plan.md](agent-os-sandbox-plan.md): a Landlock + seccomp launcher for
  process agents, which becomes the wall between people here (§6.9).
- [cabins-plan.md](cabins-plan.md): containers per agent, and keys kept on the deck (P3).
- [compliance-readiness-plan.md](compliance-readiness-plan.md): GDPR and the AI Act.

---

## 1. Goal

- External systems connect to Captain. Up to ~10k of their users each use the **same
  agent**.
- The agent is developed on one Captain deck, then pushed to staging, then to production.
- It must be easy to build, maintain and run, and must not break Captain's own decks.

## 2. Decisions (owner, 2026-12-03)

1. **Closed agent per user.** Conversations, memory and files are private to one user.
   Nothing is shared between users.
2. **One process per user.** A design with many users inside one process was rejected:
   it needs a dozen stores to switch per user, and one miss leaks data between users.
3. **Memory per user is kept** across conversations.
4. **Users' own credentials.** Gmail, IMAP and every other account come from the user,
   never from the agent's manager.
5. **Captain's Google app** is the one users see on Google's consent screen.
6. **Lessons go through a review queue.** Lessons drafted from users' chats go to the
   agent's manager, who approves them. Approved lessons reach every user.
7. **Parked:** peak concurrency, and routing across machines. An orchestrator or proxy
   comes later.

## 3. Words used here

- **Manager:** the person who builds and manages the agent on the dev deck.
- **User:** someone in an external system who uses the agent.
- **Template:** everything the manager decides about the agent. One per release, read-only
  while serving.
- **Home:** one folder per user holding everything that's theirs.
- **Serving deck:** a Flight Deck that runs users' agents. It is a separate deployment from
  the dev deck.
- **User's process:** an agent process for one user, started from the template with that
  user's home.

## 4. Measured

**Mac (2026-12-03, fake provider key, temp HOME).**

| | Memory |
|---|---|
| Agent process after imports | ~176 MB |
| litellm, loaded at the first model call | +146 MB |
| **One agent process** | **~320 MB** |
| litellm alone, fresh interpreter | ~187 MB |
| Extra agent instance inside one process (100 tested) | ~0.02–0.1 MB idle |

Forking user processes from a preloaded parent could not be measured on macOS: every
child segfaulted (signal 11). macOS doesn't allow forking after its system libraries load.

**Linux (P0, 2026-12-04).** Docker Desktop's Linux VM on a Mac: kernel 6.12 (arm64, Landlock
ABI 6), 18 CPUs, 7.8 GB, Python 3.12, LiteLLM 1.112.

- A fake OpenAI-compatible model answers every call after 0.2 s with the same 150-word
  reply.
- Each user has a new home, with the memory embedding model already in its cache. Each
  sends 10 messages over the agent's WebSocket, one after another. Five users run at once.
- **Plain:** one process per user, started through the launcher, as the deck does today.
- **Forked:**
  - One parent imports Captain (4,476 modules, 2.8 s). It holds no keys and no user data.
  - It calls `gc.freeze()` and forks a child per user.
  - The child sets its user's environment, applies the same sandbox to itself and runs
    the web server.

| Per user | Plain | Forked |
|---|---|---|
| Own memory (USS), idle | 188 MB | 86 MB |
| … after 1 turn | 482 MB | 125 MB |
| … after 10 turns | 484 MB | 128 MB |
| Machine memory used after 10 turns (drop in MemAvailable), 5 users | 507 MB | 134 MB |
| The same, 20 users | (not run) | 128 MB |
| The parent, once | — | 430 MB |
| Start to answering, new home (creating the home included) | 1.9 s | 0.5 s |
| Wake (the home exists): start to answering | 1.6 s | 0.24 s |
| Wake: start to the first reply | 4.1 s | 0.8 s |
| CPU, first turn | 3.8 s | 0.2 s |
| CPU, each later turn | 0.10 s | 0.08 s |

- **First turn:** a plain process's first turn loads LiteLLM and the rest of the model path,
  about 295 MB and 3.8 s of CPU. A forked child has them from the parent.
- **Later turns:** memory hardly grows after the first turn, 2–5 MB over 9 more (short
  replies).
- **20 forked users at once:** the first turn took 0.5 s of CPU each (contention). Later
  turns stayed at 0.10 s.
- **Plain with 20 users** wasn't run. It needs about 10 GB, more than the VM has.
- **At 300 active users:** about 150 GB plain, about 40 GB forked.
- **A forked child can apply the launcher's sandbox to itself.**
  - Landlock and the UNIX-socket filter take about 1 ms in the child.
  - The same 11 probes answer as in a launched process. Its own home is writable. The
    deck's data, another home, `/tmp`, the parent's HOME and `/proc/1` are refused.
  - Only the model's port connects, and no other port binds. There's no UNIX socket and no
    signal to the parent.
- **Preloading the embedding model** in the parent as well saves about 9 MB per user and
  costs the parent 42 MB.
- **Where this ran:** a VM on a laptop, with a fake model. Check the numbers again on the
  serving host before sizing it.

**What the forked start needs** (found by P0):

1. **Paths fixed at import.** In a child, these are still the parent's:
   - 22 module paths in Captain that come from HOME or the template when the module loads.
     They include:
     - the config and session database defaults;
     - the template's personality, lessons, instructions, reflections, cognitive mode,
       model switch, reasoning effort and visualization style;
     - team-up and drive.
   - Hugging Face's cache paths and `tempfile`'s folder, which are set the same way.
   - What happened:
     - Left as they were, the template's personality reached the model in 0 of 20
       calls, and nothing showed in the logs.
     - P0 set them again in each child. Then the personality reached the model as
       often as in a plain process: every reply, 51 of 109 calls.
   - They must be computed when used.
2. **The parent imports the program, not a list of modules.** Importing `_asyncio` before
   `asyncio` leaves asyncio half pure-Python. Then every HTTP call in a child fails
   ("unknown async library").
3. **No threads at fork.** numpy's OpenBLAS starts 34 threads in the parent at import.
   `OPENBLAS_NUM_THREADS=1` in the parent leaves one.
4. **No native LiteLLM call in the parent.** The runtime threads of LiteLLM's Rust extension
   don't survive fork. LiteLLM's `reserve_process_for_forking` makes such a call fail in the
   parent rather than in a child.
5. **LiteLLM's price list from its package** (`LITELLM_LOCAL_MODEL_COST_MAP=True`).
   - Without it, the unsandboxed parent fetches the list from the web at import.
   - Users' processes try the same at their first model call. The sandbox refuses it, and
     they log a warning. Plain processes do this too.

**Found in both modes** (to fix in the code P2–P8 built):

- **A restart on the same port fails for up to a minute.**
  - A stopped process's port stays in TIME_WAIT.
  - The agent's port check binds without `SO_REUSEADDR`, so it takes the port as busy and
    moves to the next one. The sandbox refuses that port, and the process exits.
  - A served user's process keeps one port. So a restart within a minute of a stop (a new
    release, a crash) fails.
  - On a serving deck, the agent must bind the port it was given, with `SO_REUSEADDR`, and
    never another.
  - Fixed: while serving, `web_server._bind_port` binds the given port with
    `SO_REUSEADDR`, waits up to 10 s for a process still holding it, and never takes another
    (`tests/test_serving_port.py`; on Linux, `tests/test_serving_fork.py` restarts a forked
    user on its port at once). Other agents still take the next free port.
- **A background call can end a turn early.**
  - The topic classifier runs alongside a user's turn. When it finishes, it sets the
    agent's status to "ready".
  - Clients take that as the end of the turn, links included: `bus_client.py` ends a
    link's turn on any "ready".
  - It happened once in every user's 10 turns.
  - A background call must not send "ready" while a turn runs.
  - Fixed by PR #842, a change of its own outside this stack. Its tests pass on top of P9.

**Decision:** P0 justifies the forked start. It needs about a quarter of the memory per
active user, and a user wakes in under a second instead of four. P2 is built without it, so
it comes as P9 (§7), after the items above.

## 5. What exists today

- **Process agents with their own HOME** (`<agent>/data/home-config-parent`, set at spawn
  in `server.py`). Stores resolve their files through `HOME`, so a different HOME gives a
  different set of databases.
- **Idle sleep and wake** (`agent_idle.py`): idle agents are stopped. A chat, a task or an
  event wakes them.
- **Credential routes are chosen by the agent's owner.** An agent calls the deck with its
  key. `_find_agent_by_auth` returns the owner recorded at spawn. That owner's account
  answers:
  - Google: the deck refreshes the user's login and returns a short-lived access token
    (`/fd/google/access_token`).
  - IMAP: the password is sealed in the deck, and the deck does IMAP and SMTP itself. The
    password never reaches the agent.
  - Microsoft, deep memory, external memory and others follow the same pattern.

  This lookup is used in 18 deck files, with about 60 `_agent_owner` call sites.
- **Daily allowances per user** (`usage_quota.py`): messages and tokens per day. Tokens are
  billed to the agent's owner, which is the user here (§6.3).
- **Bundles** (`flight_deck/agent_bundle/`):
  - presets `template`, `trained` and `full`;
  - Ed25519 signing and trusted decks;
  - an `update` mode that keeps the receiving side's edits.
- **Agent links:**
  - inbound: `/link/ws`, `POST /link/messages`, `GET /link/events`, files;
  - outbound: signed webhooks.

  Today one link is one conversation (`agent_session_id` per link).
- **Lessons:**
  - lesson proposals (`lesson_proposals.py`), drafted only from owner turns;
  - the "Lessons to approve" inbox;
  - the deck writes approved lessons to the agent's `~/.captain-claw/lessons.json`, and the
    agent re-reads that file when it changes.
- **Tool allowlist enforcement** in `ToolRegistry.execute`, built for shared-agent members.
- **The process sandbox plan:** a Landlock + seccomp launcher. It needs no root, no install
  and no reboot, was trialled on a Linux deck, and is parked.

Not used here: the shared-agent "speaker" model (one process, many members, shared
`saved/` folder, datastore and learnings). Its per-message passes (`speaker_grants`) cover
Google, Gmail send, deep memory and a few other routes. They don't cover IMAP or Microsoft.
When there's no pass, the Google route falls back to the owner. That model is right for a
trusted team and wrong for closed agents.

## 6. Shape

```
external system ──(link key + user id)──▶ serving deck ──▶ user's process
                                              │              ├─ template (read-only)
                                              │              └─ home (that user's)
                                              └─ credential routes ◀── user's process
                                                 (answer for that user only)
```

### 6.1 Template

What the template holds, stored once per release on the serving deck at
`templates/<agent>/<version>/`, read-only:

- config: model, tier, tool list, serving profile (§6.8);
- instructions and personality;
- skills;
- playbooks;
- insights shipped from dev, as a read-only database;
- the latest reflection;
- knowledge files.

Approved lessons live one level up, at `templates/<agent>/lessons/lessons.json`, so they
carry across releases (§6.7).

The agent needs one new switch: with `CLAW_TEMPLATE_DIR` set, it reads these pieces from
the template instead of from HOME, and never writes there.

| Store | Where | Note |
|---|---|---|
| config, instructions, personality | template | |
| skills | template | users can't make skills |
| playbooks | template | they live in `sessions.db` today, beside conversations, and must be read from a template copy; automatic playbook distilling is off |
| lessons | template (lessons layer) | only through the review queue |
| insights from dev | template | merged into reads with the user's own insights |
| reflections | template | per-user reflection writing is off |
| conversations, to-dos, contacts, file registry, usage (`sessions.db`) | home | |
| semantic memory (`memory.db`) | home | |
| the user's own insights | home | |
| datastore | home | |
| topics, intentions, intuitions | home | |
| `saved/` files | home | |
| deep memory, external memory | deck, per user | already keyed by owner, which is the user |
| cron jobs, autonomy, sister sessions, saved scripts and APIs, browser logins and workflows | off | |

### 6.2 Home

A home is laid out exactly like today's agent HOME, so the agent's code doesn't change. Path:
`homes/<agent>/<hash of user id>/`.

- **Delete a user:** delete the folder plus their deck rows.
- **Export a user's data:** zip the folder.
- **Releases never touch homes.** Home databases migrate when they're opened, as the stores
  already do.
- **Backups:** snapshots of the homes volume.

### 6.3 Identity and credentials

- **Each user is a deck user.** The external system creates them through an API. They have
  no password and never sign in to the deck's UI.
- **A user's process is recorded with `owner = <user>`.** That's the field
  `_find_agent_by_auth` returns. Two new fields sit beside it: `manager = <manager>` and
  `template = <agent>@<version>`.
- **Result:** every credential route answers for the user, with no route changes and no
  per-message passes. That covers Google, Gmail send, IMAP, Microsoft, deep memory and
  external memory. Nothing in a user's process can reach the manager's accounts.
- **Places that use "owner" to mean "manages this agent" must read `manager` instead.**
  These include:
  - lessons and onboarding (`agent_lessons`, `agent_onboarding`, `lesson_proposals`);
  - editing the agent's settings;
  - exporting it;
  - usage totals for the manager.

  The P2 notes (§7) list what each later phase must change.
- **Features off on a serving deck,** so their owner-based routes never matter: payments,
  purchases, hosting, WhatsApp, the Telegram inbox, Swarm, Crew, deck schedules and Jev.
- **The manager is not an admin of the serving deck.** Acting as a user (`X-FD-Act-As`) is
  off for user accounts. Otherwise a manager or admin could read users' mail.

### 6.4 Connecting accounts

- **Connect links:** the external system asks the deck for a single-use, short-lived link
  for one user and one account type: `google`, `imap`, `microsoft` or `disconnect`.
  - The user opens it in their own browser and lands on a Captain page.
  - Google: Captain's app shows its consent screen, and the callback stores the tokens under
    that user.
  - IMAP: a form on Captain's page. The password never passes through the external system.
- **Today's connect ticket can't be reused as is.** It needs a browser signed in to the deck
  plus a ticket cookie. The connect link replaces the signed-in session. Its first open sets
  a cookie, which ties the rest of the flow to that browser.
- **A `connect_needed` event:** when a tool needs an account the user hasn't connected, the
  deck sends this event to the external system with a fresh connect link, over the link
  socket or a webhook. The external system can then show a button.
- **Seal Google and Microsoft tokens at rest,** as IMAP passwords are. This must be done
  before real users.

### 6.5 Google: Captain's app

- **Gmail scopes are restricted.**
  - An unverified app is capped at 100 new users.
  - Verification can take several weeks.
  - Because Gmail data passes through Captain's servers, Google also requires a yearly
    security assessment by an assessor it approves (CASA).
- **Ask only for the scopes the agent needs.** If it only sends mail, ask for send only.
  Google's verification checks this.
- **Captain's app runs only on serving decks Captain operates,** on domains in Captain's
  Google project (for example `*.captain-claw.com`). Google's login redirects must land
  there, and every server that handles Gmail data falls inside the assessment.
- **Limited Use applies to Gmail data and anything derived from it:**
  - no use to improve AI or ML models beyond the user's own;
  - limits on people reading it;
  - the privacy policy has to say so.

  Consequences:
  - lessons are never drafted from turns that touched it (§6.7);
  - logs carry no mail content at the default level (§6.8);
  - there is no act-as (§6.3).
- **Start verification during P1.** It's the longest lead time in this plan.

### 6.6 Entry: agent links with a user id

- **Each message names its user.** A `user` field (the external system's own user id) goes
  on every `/link/ws` frame and `POST /link/messages` call.
- **The deck maps link + user to a deck user,** then to that user's process (starting or
  waking it), then to the conversation in their home.
- **Replies, events, files and webhooks** are kept and delivered per link + user.
- **Trust:** the link key proves which external system is calling. That system is trusted to
  say which of its users is speaking.
- **An unknown user** is created on the spot if the link allows it; otherwise the deck
  refuses the message.
- **One link serves one agent.**

### 6.7 Lessons and the review queue

- **User turns can propose lessons,** but the proposals go to the **manager's** inbox for
  the template, never to the user. On paper the user owns their process, so this routing
  must use `manager`.
- **No lesson is ever drafted from a turn that touched the user's mail, Google data or
  files.** Limited Use requires it, and so does the closed-agent promise. This reverses
  shared-agent decision #6 from 2026-10-06 for serving decks.
- **The draft must leave out personal details.** The manager sees the exact text every user
  would get, plus the quote it came from. The proposal carries a hash of the user id, never
  a name.
- **Approved lessons** are written to `templates/<agent>/lessons/lessons.json`. Every user's
  process re-reads it when it changes (`LessonBook` already does that).
- **Back to dev:** the serving deck exports approved lessons, and the dev deck imports them.
  The next release includes them. Bundle `update` mode keeps live lessons from being wiped.

### 6.8 Serving profile

The template carries a serving profile. A serving deck refuses to start a user's process
without it.

- **Tools:** an allowlist the manager sets. Always off:
  - shell, terminal and code execution;
  - saved scripts and APIs, browser logins and workflows;
  - autonomy, sister sessions, other agents and BotPort;
  - the manager's MCP servers;
  - cron jobs and deck schedules;
  - payments, hosting, Swarm, Crew;
  - desktop tools.
- **Files:** file tools are confined to the home, plus the read-only template.
- **Learning:** the user's own insights, topics and semantic memory stay in their home.
  Reflection writing and playbook distilling are off. Lesson proposals go to the manager
  (§6.7).
- **Nothing reaches the manager about users' chats:** no owner briefing, no Line entries,
  no nudges.
- **Logs:** process logs carry no message or mail content at the default level. P1 checks
  what agents log today.

### 6.9 Isolation between users' processes

Today every agent process runs as the deck's OS user, so the agent's own file confinement
is the only wall between users' processes. With real mailboxes that isn't enough.

- **Wrap each user's process in the sandbox plan's launcher** (Landlock + seccomp). It sees
  only:
  - its home, read-write;
  - the template, the code and the venv, read-only.

  No `fd-data`, no other homes, no registry, no `/proc` of other processes. Landlock needs
  no root, and a forked child can apply it to itself. That matters for §6.10.
- **The signal gap** the sandbox plan describes (Landlock ABI 4) is closed by the host
  setup on serving decks (§6 of that plan).
- **Should, not a gate:** model calls go through the deck (`/fd/llm`, cabins P3), so
  provider keys aren't in 10k processes.

### 6.10 Memory: forked start and sleep

- **Plain process per user:** ~320 MB after imports on a Mac; ~500 MB after its first turn
  on Linux (§4).
- **Forked start on Linux:**
  1. A parent imports everything, litellm included, while holding no keys and no user data.
  2. It calls `gc.freeze()` and forks one child per user.
  3. The child sets HOME and applies the sandbox, then runs.

  Children share the parent's pages until they write to them. What's left, measured by P0
  (§4): about 130 MB per user after 10 turns, plus about 430 MB for the parent once. Built
  in P9. Where there's no fork (macOS, Windows) or the parent isn't ready, a user gets a
  plain process.
- **Sleep:** idle users sleep (`agent_idle.py`), so only active users have a process.
- **Scale for now:** the deck's process list and one port per agent were built for dozens of
  agents. They hold up for a pilot of a few hundred users. The future orchestrator replaces
  them.

### 6.11 Releases: dev → staging → prod

1. **Dev deck:** the manager builds the agent there. It never serves users.
2. **Release:** a signed bundle with the `template` preset, plus a pinned Captain version.
   It holds no conversations, accounts or keys.
3. **Staging:** a serving deck on the same image as prod.
   - Import the release.
   - Run a fixed set of conversations with test users and test mailboxes (GreenMail is
     already used in the IMAP tests).
   - Run a load test against a fake LLM.
4. **Prod:** the same bundle hash. Point the agent's template at the new version.
   - Sleeping users get it when they wake.
   - Running processes restart at their next idle.
   - Rollback means pointing back.
5. **Captain code updates** travel separately, on the same staging-then-prod path.

Homes never leave their deck.

### 6.12 Keeping Captain's own decks safe

- **Serving decks are separate deployments:** their own host, `FD_DATA_DIR`, keys, Google
  client config and database. They never share an OS user with a dev or team deck. That
  rule comes from July's shared-`beings.db` incident, which happened when several decks ran
  under one OS user.
- **A serving-mode switch on the deck** refuses kiosk, team and other unrelated routes, so a
  serving deck can't drift into use as a normal deck.
- **The only traffic between dev and serving** is signed bundles going one way and approved
  lessons coming back.

## 7. Phases

One PR per phase. The owner deploys; never restart their decks.

**P0: measure on Linux (nothing merged).** On a Linux host the owner picks:

- memory of forked children: idle, after 1 turn and after 10 turns against a fake LLM;
- whether a forked child can apply the Landlock launcher to itself;
- CPU per turn;
- cold start and wake time.

Write the numbers into §4. They decide whether P2 includes the forked start.

*Done 2026-12-04 in Docker Desktop's Linux VM, not on a host the owner picked; repeat it on
the serving host before sizing it. The numbers, what the forked start needs and two bugs
found on the way are in §4. The forked start comes as P9.*

**P1: template/home split and serving profile (agent side).**

- `CLAW_TEMPLATE_DIR` reads, template playbooks and template insights merged into reads;
- the serving profile's tool allowlist and always-off list;
- file confinement to home + template;
- the log check.

Tests:
- a process with a read-only template and an empty home answers;
- no write lands in the template;
- leak test: two homes from one template never see each other's conversations, memory,
  datastore or files.

Start Google verification now.

*Built (branch `feat/serving-p1-template-home`, not merged):* `captain_claw/serving.py`,
with the switch, the checks and the rules, and `tests/test_serving.py`. Found while building:

- **Template databases open immutable.** They are read-only and have no WAL side files, so
  whatever builds a template (P7) must checkpoint `insights.db` and `sessions.db` into the
  main file first. Otherwise recent rows are missing. P7's installer does: a bundle's
  databases are snapshots in rollback-journal mode, and stay so in the template.
- **Startup changes into HOME.** `serving.enter()` runs before the config loads. Tools
  resolve some paths against the working folder (read's fallback), and the config reads
  `.env` there. So the deck can start the process anywhere.
- **The template's `.env` is never read**, and the agent can't read it either. The agent's
  own keys (web search, model) come from the deck's environment (P2).
- **The chat socket takes conversation frames only:** chat, commands, cancel, approvals,
  side notes and feedback. It refuses model, key, personality and playbook changes, session
  instructions and `run_tool`. Slash commands are an allowlist, and `/session model` is
  refused.
- **REST routes are not gated in P1.** Only the holder of `CLAW_WEB__AUTH_TOKEN` (the deck)
  reaches them, and writes to template files refuse at the module. In P2 the deck forwards
  a user's chat socket only, never `/api/*`.
- **Knowledge search reads the template's files directly.** The user's index doesn't hold
  them. Searching the template's own index is a later improvement.
- **Confinement:** a user reads their home (not its `.env`) and the template's
  `workspace/`, and writes only their workspace. They never reach the rest of the template,
  whose config may hold keys.

**P2: users and their processes (deck side).**

- serving mode;
- the API that creates users;
- user processes with `owner = user`, `manager` and `template`;
- the `manager` audit for every place that treats owner as manager;
- act-as off for user accounts;
- the forked start, if P0 justifies it. (It did; it comes as P9, since P2 was built first.)

Test: a user's process with nothing connected asks for Gmail and gets a refusal, never the
manager's mailbox.

*Built (branch `feat/serving-p2-deck-users`, on P1, not merged):*
`captain_claw/flight_deck/serving_deck.py` (the switch, the route wall, templates, users,
the process entry), `serving_routes.py` (the user API) and `tests/test_serving_deck.py`.

- **`FD_SERVING=1` makes a serving deck.**
  - It refuses to start without sign-in.
  - It forces the deck's own feature switches off: schedules, the autonomous loops, Gmail
    auto-reply, payments, Crew and public file links.
  - It skips a normal deck's start-up work.
  - It starts only users' processes, never a normal agent.
- **One wall in front of every route.** A serving deck answers only these:
  - sign-in and the admin console;
  - the manager's links;
  - the external system's link routes;
  - the deck routes a user's process calls: accounts, memory, quota and its port
    announcement.

  Everything else answers 404. The only socket it accepts is the link socket. Its UI is the
  sign-in page and the admin console.
- **Templates.** Each version sits in `<FD_DATA_DIR>/templates/<agent>/<version>/`.
  `templates/<agent>/current` names the version new users start from. Until P7 they were
  placed by hand and a user's process kept the version it was made with; since P7 an admin
  installs them from releases and every user moves to the current one.
- **The user API.** The external system calls it with its link key; the link names the agent,
  and the link's owner is the manager.
  - `POST /link/users {"user", "name"?, "start"?}` makes the user once: deck user, home and
    process. Calling it again changes nothing.
  - `GET /link/users/<id>`, `POST /link/users/<id>/start`.
  - `DELETE /link/users/<id>` removes the process, the home and every deck row of the user's.
  - A user is keyed by manager, agent and the system's id, so two managers' users never meet,
    even with the same id.
- **Each user is a deck user.**
  - Their password is random and nobody is told it; their address is `@serving.invalid`.
  - The deck never signs them in: login, refresh, pairing, and any token or key made out to
    them are refused.
  - Admins can't act for them (`X-FD-Act-As` answers 403).
- **A user's process.**
  - It runs with `HOME` = the user's home and `CLAW_TEMPLATE_DIR` = the template version.
  - It has its own port and web token, and none of the deck's own `CLAW_*` settings.
  - The deck's keys are held to the template's model, as for any non-admin's agent.
  - Its log is the deck's (`serving-logs/`), never in the home.
  - The idle controller can put it to sleep like any process.
- **Owner-as-manager audit.** Users' processes are on no agent page: settings, start and
  stop, export, skills, lessons and the own-keys switch all refuse them. Most other places
  that read "owner" as "manager" sit behind routes the wall refuses, or belong to features
  that are off. Later phases must:
  - **P3 (done):** find a link's process by the user the message names, not among the link
    owner's agents; send a user's process none of the manager's fleet instructions or peers;
    count link messages against the user's daily allowance, not the manager's.
  - **P6 (done):** users' proposals go to the `manager`'s own review queue and bell
    (`/fd/serving/lessons`, through the wall), and approved ones to the template's lessons.
    The deck's other lesson routes stay behind the wall.
  - **Usage:** each user's calls are already counted as theirs; a per-manager total comes
    with the manager's view of their users.
  - **Families, colleagues, sharing, Course, the Line and schedules stay off.** They group
    agents by owner.
- **Deleting a user from the admin console** also removes their process and home.
- **The deck's primary owner,** who inherits Google tokens kept deck-wide before per-user
  storage, is never one of these users.
- **No forked start:** it comes as P9 (§4).

**P3: links with user ids (§6.6).** Includes per-user events, files and webhooks.

Test: two users of one link send messages with the same id at the same moment; each runs on
their own process, is charged to their own allowance, and gets only their own answer back.

*Built (branch `feat/serving-p3-link-users`, on P2, not merged):* `agent_link.py` (a channel
per user, the system's socket), `agent_link_http.py`, `serving_routes.py` and
`tests/test_serving_links.py`.

- **Every message names its user.** On a serving deck, a `/link/ws` message, `ack` or `stop`
  frame and a `POST /link/messages` call all carry `"user": "<the system's id>"`. Without one
  the deck refuses the message.
- **A user the deck doesn't know** is refused (404 over HTTP, an error frame on the socket).
  The exception is a link with `create_users` on: the manager sets it in the link's settings,
  and the deck then makes the user on the spot, as `POST /link/users` would.
- **Each user has a channel of their own** on the link, `link:<their deck user>:<link>`.
  - Their messages queue and run one at a time on their own process. Another user's run on
    theirs, without waiting.
  - Their first message starts or wakes the process; that turn then waits up to 45 s for it.
  - A message id belongs to its user: the same id from two users is two messages, and a
    resend gets that user's own answer.
- **What comes back names the user.** Every frame on the system's socket carries `user`, and
  so do HTTP events and webhook bodies. Files a user's turn made are fetched from that user's
  process, and only on their manager's link.
- **One socket per link.** It speaks for all of the link's users, and a new one takes over.
  When the system reconnects, a kept answer comes again and waiting messages go on.
- **A user's turn is the user speaking.** It carries no automation marker, so the agent treats
  it as the person typing, mail rules included. The manager's link instructions become a note
  on how to answer in that system.
- **Nothing of the manager's reaches a user's process.** It is found among that user's
  processes, never the manager's agents. It gets no fleet instructions or peers, and each turn
  counts against that user's daily allowance.
- **Removing a user** (through the API or the admin console) clears their channels: waiting
  messages, kept answers and the bus channel. Removing the link, or giving it a new key,
  clears every user's channel.
- **A serving deck's links** must name an agent with a template on the deck. They are always
  connections in: an outbound link is refused.
- **Not in P3:**
  - An agent can't start a conversation with a user: no pushes from a user's process.
    `linked_system` isn't in the serving tool set.
  - Files from a process that went to sleep after its turn are fetched only once it's awake.
  - Each live user holds a channel in the deck's memory, and the process list is read on
    every lookup. Both need measuring before thousands of users are active at once.

**P4: isolation (§6.9).**

- the sandbox launcher around user processes;
- the deck's own files out of agents' reach;
- Google and Microsoft tokens sealed;
- `/fd/llm`, if it's ready.

*Built (branch `feat/serving-p4-isolation`, on P3, not merged):* `xtool_launch.py` (the
launcher, now also for users' processes), `serving_deck.py` (the sandbox and the
environment), `server.py` (the process start), `fd_crypto.py` and the Google and Microsoft
token stores, and `tests/test_serving_sandbox.py`.

- **Every user's process starts through the launcher.** The custom-tool launcher
  (`xtool_launch.py`, standard library only) gained port rules, a UNIX-socket filter and
  `--strict`. The deck runs it as `python -E -s xtool_launch.py --strict --no-unix … --
  captain-claw-web --port N`. It restricts itself, then becomes the agent, so the agent and
  anything it starts inherit the sandbox.
- **What a user's process reaches** (`serving_deck.sandbox_command`):
  - **reads:** the system's folders, the Python it runs on, Captain's own packages
    (`captain_claw`, `botport`), its template, and `/proc/self` plus a few machine facts in
    `/proc` and `/sys`;
  - **writes:** its home only. `TMPDIR` is a `.tmp` folder in it;
  - **never:** `fd-data`, other homes, the process registry, the deck's data key and agent
    secret, its `.env`, or the checkout around an editable install. A read path that would
    hold any of these is dropped, whatever put it on the list;
  - **TCP:** it connects only to the deck's port, 80, 443, 53, the ports of its template's
    model endpoints, and `FD_SERVING_SANDBOX_PORTS` (the operator's extras). It binds only
    its own web port;
  - **UNIX sockets:** none. A seccomp filter refuses `socket(AF_UNIX)` and io_uring, and
    kills a call made through another architecture's syscall table. `socketpair()` stays,
    because asyncio needs it.
- **Fail closed.** `--strict` means every rule must hold: Landlock files, Landlock ports
  (ABI 4, Linux 6.7+) and the filter (x86_64 or aarch64). If any can't be set up, the
  process doesn't start. The deck checks the host first, and refuses to start a user's
  process where it can't sandbox it, with the reason in its log.
- **`FD_SERVING_SANDBOX=off`** runs users' processes without the sandbox. It's for a deck on
  a Mac during development, and each start logs a warning.
- **A user's environment is an allowlist** (`serving_deck.process_env`). It gets the basics
  a process needs (path, locale, proxies, CA settings), its template's model keys and
  endpoints, web search's keys, and `FD_SERVING_ENV` (more names the operator adds; never a
  `CLAW_` setting). Nothing else of the deck's environment reaches it: not its Google app,
  mail, bots or sign-in secrets. The agent secret comes in the environment, because its
  file is out of the sandbox's reach.
- **Google and Microsoft tokens are sealed at rest.** They're encrypted with the deck's data
  key (`fd_crypto.seal_text`, stored with an `fdk1:` prefix). Rows stored before sealing
  still open, and the deck seals them at startup. A token sealed with a key the deck no
  longer has reads as "not connected", so the user connects again.
- **Tests run on their own key:** a shared fixture gives every test its own data key file.
- **`/fd/llm` isn't the model proxy this needs.** It runs one completion on an owner's tier.
  Users' processes still call their model directly with the deck's key for it (§6.9 "should").
- **Checked:**
  - In tests: the seccomp program, run on a BPF interpreter for both architectures; the
    sandbox's grants and ports; the deck refusing to start without a sandbox; the
    environment allowlist; sealing. Each of 21 deliberate breakages makes a test fail.
  - On a Linux host with Landlock ABI 4+, a test runs a probe under the real sandbox. It
    skips elsewhere.
  - In a Linux container (Docker Desktop, kernel 6.12, aarch64, Landlock ABI 6), the probe:
    a process reads its home and template, writes only its home, and can't read the deck's
    data, another user's home, `/proc/1` or the folder above. It opens no UNIX socket
    (`socketpair` works), connects only to an allowed port and binds only its own.
  - In the same container, with Captain installed editable as on a checkout deck, a real
    `captain-claw-web` started in serving mode inside the sandbox. It answered on its port
    within 2 s, kept running, and logged no permission error. The x86_64 filter has only run
    on the BPF interpreter so far.
- **Not in P4:**
  - Model and search keys still sit in users' processes, until model calls go through the
    deck.
  - The deck-wide agent secret should become a credential per process.
  - Stopping signals to other processes needs Landlock ABI 6 (Linux 6.12+) or the host
    setup in the sandbox plan's §6.
  - A port rule doesn't name a host.
  - Each home downloads the memory embedding model (`potion-base-8M`) into its own
    `.cache` on first start. A read-only model cache shared by every user would save it.

**No real mailboxes before P4.**

**P5: connecting accounts (§6.4).** Connect links, the `connect_needed` event, Captain's
Google app configuration, minimum scopes.

*Built (branch `feat/serving-p5-connect-accounts`, on P4, not merged):* `serving_connect.py`
(connect links, their pages, both events), `serving_deck.py` (the scopes a template needs),
the Google and Microsoft routes (a login started for a given user and scopes; serving decks'
scope changes), `agent_link_http.py` (account events on the system's socket), the agent side
(`serving.py`, `tools/registry.py`) and `tests/test_serving_connect.py`.

- **A connect link** comes from `POST /link/users/<id>/connect {"account"}`, with the link's
  key. `account` is `google`, `microsoft`, `imap` or `disconnect`. The answer is
  `{"user", "account", "url", "expires_at"}`.
  - A link lives 10 minutes unopened. A new one for the same user and account replaces it.
  - It points at `FD_PUBLIC_URL` (else the address the system called). It must be https;
    plain http only to `localhost`, for a deck in development.
  - It is refused (409) for an account the template has no tools for, an app an admin hasn't
    set up, or scopes the app doesn't allow. Disconnecting is always there.
- **The user opens it in their own browser** and sees a Captain page: what is connected, the
  system's name, the user's name (when the system gave one) and what will be asked for, with
  one button. "Only continue if you asked for this" guards against someone else's link.
  - Opening the page spends nothing, so a chat app's link preview can't use it up. The button
    spends it.
  - Google and Microsoft: the button goes straight on to the consent screen. The state cookie
    there ties the callback to this browser, as for the deck's own connect flow, and the
    tokens land under the served user.
  - Email (IMAP): the button sets a page cookie (HttpOnly, 15 minutes, `/link/connect` only)
    and shows a form. The password goes from the browser to the deck, which logs in first
    and seals it; it never passes through the external system. Server settings left empty
    are looked up. The mail server must be a public address.
  - Disconnect: the same cookie shows the connected accounts, each with a Disconnect button.
    Google's grant is revoked, as on the deck's Connections page.
  - The pages carry no script, can't be framed, aren't cached and send no referrer. Every
    form carries a token from its page.
- **The result page** says "Your assistant can now use …" and stays put; it never names the
  deck or its accounts.
- **Two events** go to the system the way its other link events do: on its socket (as a frame
  of that type), else its webhook, else `/link/events`. A socket that connects gets the ones
  it missed, except connect links that have run out.
  - `connect_needed`: `user`, `account`, `url`, `expires_at`, `text`.
  - `account`: `user`, `account`, `connected` (true or false), `text`. No email address.
- **`connect_needed` comes from the agent.** While serving, account tools stay in the agent's
  tool list before the account is connected. One called then asks the deck
  (`POST /fd/serving/connect-needed`, only from that user's own process). The deck sends the
  system a fresh link, at most once per user and account every 10 minutes, and the agent gets
  words to pass on: a link has been sent in <system>; open it, connect, ask again.
- **Minimum scopes** (`serving_deck.google_scopes` / `microsoft_scopes`):
  - Gmail asks read + draft (`gmail.readonly`, `gmail.compose`), Calendar `calendar`, Drive
    `drive.file`. Outlook mail asks `Mail.ReadWrite`, its calendar `Calendars.ReadWrite`,
    OneDrive `Files.ReadWrite`.
  - A template can name its own: `serving.google_scopes` (short names such as `gmail.send`
    work) and `serving.microsoft_scopes`. That answers open question 2 per agent.
  - Never `cloud-platform`. Only what the template's tools use, and nothing for an account it
    doesn't use.
- **Captain's Google app on a serving deck:**
  - An admin enters it in the console's Connections, as on any deck. Its scopes there are the
    most any user is asked for, so they must match what Google verified (§6.5).
  - Each user is asked only for their template's scopes. A Microsoft refresh asks what the
    user granted, never the deck's whole set.
  - A new client still disconnects everyone. A scope change disconnects only users holding a
    scope the new set lacks; widening it disconnects nobody.
- **Checked:** 35 tests. They cover the scope rules; links refused for each reason; the page,
  its headers and single use; Google and Microsoft through their callbacks with stand-in
  providers; the inbox form, its page token, its size limit and the public-address check;
  disconnecting; `connect_needed` and its limit; events on the socket and its backlog; serving
  decks' scope changes; the agent keeping its account tools and asking. Each of 32 deliberate
  breakages makes a test fail.
- **Not in P5:**
  - Connect links and their pages live in the deck's memory. A restart forgets them, and the
    system asks again. Several deck processes behind one address would need them shared.
  - A user with no link left (their manager removed it) gets no events.
  - Microsoft has no endpoint that revokes one app's grant. Disconnecting forgets the tokens,
    and the user removes the grant in their Microsoft account.

**P6: lessons from users' chats (§6.7).** Routing to the manager, the Google/mail/files skip,
the template lessons layer, export back to dev.

*Built (branch `feat/serving-p6-lessons`, on P5, not merged):*
- Deck side:
  - `serving_lessons.py`: proposals, the manager's review, export.
  - `serving_deck.py`: the lessons folder, the template's switch, the user tag, the sandbox
    grant.
  - `server.py`: the folder is made before a process starts and passed to its sandbox.
  - `agent_onboarding.py`: the import on the dev deck.
- Agent side:
  - `serving.py`: which exchanges may teach; personal details found and masked.
  - `lesson_proposals.py`: a served user's turns propose to the manager.
  - `lessons.py`: the approved layer.
  - `chat_handler.py`: link turns count as the user's.
  - A prompt of its own: `instructions/serving_lesson_proposal_prompt.md`.
- Tests: `tests/test_serving_lessons.py`.

- **Off unless the template turns it on:** `serving.lesson_proposals: true` in its config.
  The template's own `lesson_proposals.enabled` counts for nothing while serving. This
  answers the default in open question 1 (off, per agent).
- **Which turns:** only a served user's own turns, the ones that come through the link. Cron
  and other automation never propose.
  - The exchange the lesson would read runs from the user's message the earlier answer
    replied to, to the end.
  - It may have used web search and fetch, the template's documents (`knowledge`) and
    questions to the user, nothing else. A tool with no name, or one added later, counts
    against it.
  - No files from the user.
  - This is checked before the model is called, so nothing of the user's reaches the
    drafting call.
- **Personal details:**
  - The prompt asks for lessons that help every user, never this user's own preferences or
    details.
  - Code then drops a draft with an email address, a phone or other long number (7 or more
    digits, not a date) or a web address.
  - The quote it came from is sent with those masked (`…`). The deck checks both again.
  - The manager reads every proposal before any user gets it, and catches the rest (a name,
    for one).
- **What the deck keeps:** `POST /fd/serving/lessons/propose`.
  - Only from a served user's own process (the caller owns the process it runs), and only
    when the template says so.
  - Kept in `fd-data/serving-lessons/<agent>/proposals.json`, outside every user's sandbox.
  - A proposal holds the lesson, the masked quote, the manager and a 10-character hash of
    the user's id. Never the id or a name.
  - One like a waiting proposal of the same manager adds its user to it, so the manager sees
    how many users taught it.
  - One the agent already knows (the template's or approved) or that was dismissed is not
    kept.
  - At most 5 waiting from one user, and 100 for an agent.
- **The manager** is a deck user with a link to the agent. Their bell rings for a new
  proposal.
  - `GET /fd/serving/lessons`: each agent they manage, with their users' waiting proposals,
    those approved in the last 14 days, and the agent's approved lessons.
  - `POST /fd/serving/lessons/<agent>/<id>/approve`, as drafted or reworded (`text`, `kind`,
    `always`).
  - `…/dismiss`; `…/undo`, which takes an approved lesson back and leaves the proposal
    waiting again.
  - Another manager of the same agent sees only their own users' proposals.
- **The layer:** `templates/<agent>/lessons/lessons.json`, beside the versions, so it
  outlives a release.
  - The deck writes it in one step.
  - Each user's process reads it after the template's own lessons. `LessonBook` re-reads
    either file when it changes, and a lesson in both counts once.
  - The sandbox lets the process read the folder, not write it. The grant is on the folder,
    because a file written in one step is a new file each time.
- **Back to dev:** the manager downloads `GET /fd/serving/lessons/<agent>/export`.
  - The dev deck's `POST /fd/agent-lessons/<slug>/import` teaches those lessons to the agent
    as `taught_by: served`, and the next release carries them.
  - A lesson the agent has already is counted, not taught again. At most 500 per file, and a
    fact is never always in mind.
  - A serving deck's wall refuses the import.
- **Checked:**
  - 17 tests in `tests/test_serving_lessons.py`, plus the import test and the sandbox test's
    lessons folder.
  - They cover which exchanges may teach; what is found and masked; the template's switch;
    link turns; the agent's draft going to the manager or nowhere; both layers; who may
    propose; what isn't kept; the manager's review, bell, approve, dismiss and undo; export
    and import; the wall; the sandbox grant.
  - Each of 50 deliberate breakages makes a test fail.
- **Not in P6:**
  - The review screen and the dev deck's label for imported lessons came after ("Screens").
  - Approved lessons belong to the agent. When two managers share one agent, either one's
    approval reaches both managers' users.
  - Telling users that the manager reads lessons drafted from their chats is for the
    template's words and the external system (open question 1).

**P7: releases (§6.11).** Promotion from dev to staging to prod, the template version
pointer, rollback.

*Built (branch `feat/serving-p7-releases`, on P6, not merged):*
- Deck side:
  - `serving_releases.py`: install, point, remove, and the overview.
  - `serving_deck.py`: an agent's versions, the pointer written in one step, the version a
    user's process starts on, where the records live. The wall lets the signing list through.
  - `server.py`: a served user's process moves to its agent's current version as it starts.
  - `agent_idle.py`: a running process behind the current version goes down at its first
    quiet moment.
- Agent side:
  - `serving.py`: the manager's instructions, read from the template.
  - `agent_context_mixin.py`: a served agent's prompt and lessons use them.
- **What a release is:** a `.captain` bundle exported on the dev deck with identity,
  onboarding and memory only, signed with that deck's key. A serving deck takes one only
  when:
  - it is signed, and unchanged since, by this deck or one whose fingerprint its admin
    trusts (`PUT /fd/agent-bundle/signing`);
  - it carries no keys (not a sealed backup) and no other category, such as conversations or
    data.
- **Installing:** `POST /fd/serving/releases`, admin only. Multipart: the file and `agent`;
  optionally `serving` (the serving profile as JSON), `expect_sha256` and `make_current`.
  - The version is named `r<10 hex of the file's sha256>-<6 hex of the profile's hash>`. The
    same file with the same profile is the same version on staging and on prod, and
    installing it again changes nothing. Given no profile, the current version's is kept.
  - `expect_sha256` refuses any other file, so prod gets the file staging tested.
  - It is built in a hidden folder and renamed into place, so no half-built version exists.
  - What goes in: `config.yaml` (the model with no key and no alternatives, the tools, the
    context window, the runtime, the serving profile); personality, cognitive mode, eco mode;
    lessons; skills (the older skills folder only where the newer one has nothing); the
    newest top-level reflection; knowledge; the manager's instructions as
    `fleet_instructions.md`.
  - Insights: facts, workflows, decisions, references and feedback only. Never contacts,
    preferences, projects or deadlines, which were the dev deck's own. The file is vacuumed,
    so nothing removed stays in it. Of `sessions.db`, playbooks only.
  - Each version's record is in `templates/<agent>/releases.json`, beside the versions: its
    hash, package, the Captain version it was made on, who signed it, the profile, what it
    holds, and who installed it when.
- **Pointing:** `POST /fd/serving/releases/<agent>/current {"version"}`. A promotion and a
  rollback are the same call.
  - The answer says how many users are behind: `running` (they move at their first quiet
    moment) and `not_running` (they move when they next start).
  - A release made on a newer Captain than the deck runs can't be made current. The deck is
    updated first (§6.11, step 5).
  - Each change goes in the record's history (who, when, from, to), the last 50.
- **Users moving:** a served user's process starts on its agent's current version, and the
  registry records it at once.
  - Asleep or stopped: as it wakes or starts. A message on its link wakes it.
  - Running: the idle controller puts it to sleep once nothing went through it for 2 minutes
    (`FD_SERVING_NEW_VERSION_QUIET_S`) and it isn't in a turn, whatever the idle setting. Its
    next message starts it on the new version.
  - No current version (one set up by hand): nobody moves.
- **Removing:** `DELETE /fd/serving/releases/<agent>/<version>`. Never the current version,
  nor one a running process uses. Users recorded on it and not running move to the current
  one.
- **The overview:** `GET /fd/serving/releases`: each agent's versions newest first, how many
  users each has and how many run, the current one, the history; the deck's Captain version
  and signing fingerprint.
- **The manager's instructions:** the deck sends a served process no identity frame, so
  they travel in the template. A served agent reads them only from there.
- **Checked:**
  - 11 tests in `tests/test_serving_releases.py`, plus a prompt test in
    `tests/test_tenant_context.py`. Their releases are made by the real exporter, from a dev
    agent laid out at the real paths.
  - They cover what a template holds and leaves out; signatures and trust; categories and
    keys; the version's name; the expected hash; promotion, rollback and history; the Captain
    version; starts and quiet moments; removing; the wall; the instructions.
  - Each of 50 deliberate breakages makes a test fail.
- **Not in P7:**
  - The releases screen came after ("Screens").
  - The staging run of fixed conversations and the load test (§6.11, step 3).
  - The serving profile is given when installing, on each deck, or kept from the current
    version. A different profile on prod makes a different version.
  - The dev deck has no "export as release" button. An export with identity, onboarding and
    memory, and nothing else, is one.
  - Captain code updates are not part of a release; the deck is updated on its own.

**P8: the checklist before real users (§8).** The items §8 lists, closed in code.

- **Built:**
  - **Files** (`deck_confine.py` and the tools): a served agent's file arguments stay in its
    user's home; the template's workspace is read only.
    - The datastore's other names for its file (`path`, `file`, `filename`) are checked as
      `file_path` is. Only an import reads its file; any other action given one,
      `export_table` included, is checked as a write.
    - A `file://` address is checked as the path it names.
    - A Word file's pictures, and the files a summary finds by pattern, are only those the user
      may read.
  - **Tools:** only the template's tools are built, and no MCP tools. The agent's web server
    listens on 127.0.0.1 only, and its OpenAI-compatible API is off.
  - **The web** (`web_fetch.py`): every fetch by a served agent (`web_fetch`, `web_get`,
    `web_fetch_batch`) takes the shared-agent member's path: plain HTTP to public addresses,
    checked as it connects on every redirect, a capped body, no headless browser, never the
    owner's Chrome, nothing saved beyond the turn.
  - **Credentials** (deck):
    - A served user's process is named by its own token. Deep memory and usage never go by
      the caller's source port on a serving deck.
    - Only an admin sets up the deck's deep memory connection.
    - A served user's process keeps the port the deck gave it.
    - The deck's Google app secret (`/fd/google/credentials`) is not served on a serving deck.
  - **Mail** (`imap_mail.py`): a mail server's name is resolved once and each address is
    checked. The connection goes only to an address that was checked, and TLS is checked
    against the server's name.
    - On a serving deck that means public addresses only, IPv4 addresses carried in IPv6
      (mapped, 6to4, Teredo, NAT64) included.
    - A person's own deck still reaches a local bridge. The connect form uses the same rule.
  - **Logs** (`log_redact.py`): on a served agent and on a serving deck, a line keeps its
    event, level and time, ids, the names of things (tool, action, model …) and numbers.
    - An error keeps a short sentence with emails, long numbers and web addresses masked. A
      traceback keeps its frames.
    - Any other text becomes its length. A field nobody listed is redacted.
    - No call's positional arguments reach a line. The stdlib's lines, LiteLLM's too, go
      through the same redaction, warnings and worse. LiteLLM never logs a request's messages
      nor puts them in an exception.
    - Never a debug level, a preview of what the model wrote, or the file-based LLM session
      log.
    - The tool-call register keeps a served user's call as its action and the length of each
      argument.
    - On a serving deck: tracebacks are plain text, without local variables; httpx's request
      lines are off; the access log never shows a connect link's token, a served user's id or
      a link file's id; a file a link couldn't send isn't named.
- **Checked:**
  - `tests/test_imap_mail_hosts.py`, `tests/test_serving_tools.py`,
    `tests/test_serving_logs.py`, and new tests in `tests/test_serving_deck.py`.
  - The log tests send canaries (text, an email address, a phone number) through the real
    pipelines and look for them in what was written.
  - The leak test: two users of one agent, and its manager, each reach only their own Google,
    Microsoft and mail accounts. Their conversations, memory and files are apart already (P1
    homes, P3 a process each, P4 the sandbox).
  - Each of 54 deliberate breakages makes a test fail.
- **Not in P8:** Google's verification, CASA and the privacy policy's Limited Use statement
  are the owner's.

**P9: forked start (§6.10).** On Linux, one parent per serving deck imports Captain once and
forks each user's process. P0's numbers and needs are in §4.

- **Agent side:** every path that comes from HOME or the template is computed when used,
  not at import. That covers the 22 in §4, and Hugging Face's and `tempfile`'s set again in
  the child.
- **The parent:**
  - imports the program's entry modules;
  - holds no keys and no user data;
  - runs with `OPENBLAS_NUM_THREADS=1` and LiteLLM's local price list;
  - is reserved for forking in LiteLLM, so no native call runs in it.
- **The child:**
  - sets its user's environment and working folder;
  - applies the sandbox in-process (`xtool_launch.sandbox` and `no_unix`);
  - runs the web server on its port.
- **The deck** starts and wakes users through the parent. Where there's no fork (macOS,
  Windows) or the parent is down, it starts a plain process, as today.

Tests:
- a child reads its own template's personality and writes only its own home;
- the sandbox probes from §4;
- after the parent's imports, no module value holds the parent's HOME or template;
- a child's model call works, which catches the import-order trap.

*Built 2026-12-04.*

- **Agent side:**
  - `serving.LazyPath` works a path out on each use, from HOME and `CLAW_TEMPLATE_DIR` as
    they are then (`home_path`, `agent_path`). The 22 paths of §4 are LazyPaths. The config's
    session database default is worked out when a config is made.
  - `serving_fork.py` is the parent and the child.
  - The parent:
    - imports the program and the modules a user's first turns load (`ENTRY_MODULES`: the
      chat, the agent, the turn's own modules, LiteLLM, OpenAI's client, tiktoken,
      model2vec);
    - reserves itself in LiteLLM, when its native extension is there;
    - freezes the GC, and lets its children reap themselves.
  - The child (`become`):
    - gets its own session, `/dev/null` for input and its log for output;
    - gets the user's environment and nothing else, and works in their home;
    - moves what other packages set from the parent's HOME, TMPDIR or template at import
      to its own (`move_paths`). That covers strings, paths, and lists of them at a module's
      top level. `tempfile`'s folder is worked out again.
    - confines itself with the launcher's own `parse` and `confine`, and the flags a plain
      process gets (`serving_deck.sandbox_flags`). If they fail, it exits 126 and runs
      nothing.
    - Then it runs the web server.
- **The launcher:** `xtool_launch.main` is split into `parse` and `confine`, so the same code
  confines both kinds of process.
- **The deck** (`flight_deck/serving_forker.py`):
  - A serving deck on Linux starts the parent as it starts, in `serving-fork/` under its
    data. The parent gets an empty home, temp folder and template there, and its log.
  - Its environment is the basics alone (`serving_deck.basic_env`): no key of any kind, one
    OpenBLAS thread, LiteLLM's price list from its package.
  - A user's process is forked first, with the same environment, sandbox flags, folder and
    log as a plain one. The deck tracks it by its pid, as sleep, stop and the liveness check
    already did.
  - A plain process starts instead when no parent is ready: still importing, down, macOS
    or Windows, or `FD_SERVING_FORK=off`. The parent is started again for the next user,
    at most once a minute after a failure.
  - The deck ends the parent when it goes down. Users' processes are stopped by pid, as
    before.
- **Tested** (`tests/test_serving_fork.py`, plus two deck tests in `test_serving_deck.py`).
  The Linux tests ran in Docker Desktop's VM (kernel 6.12, Landlock ABI 6).
  - After the parent's imports, no value in Captain's modules holds its HOME or template.
    After `move_paths`, no module's at all, and the lazy paths give the child's.
  - A forked child answers the sandbox probes as a launched process does. It also can't
    list the parent's HOME or signal it.
  - Two users forked from one parent, each from their own template:
    - each one's personality reaches the model, never the other's;
    - each one's model call works;
    - each writes only its own home, and nothing else under the deck's data changes.
  - The parent's environment holds no key. It has one thread and no event loop.
  - The deck forks when the parent is ready, and starts a plain process otherwise.
- **Not done:**
  - the numbers on the serving host;
  - preloading the embedding model in the parent (§4: 9 MB less per user, 42 MB more for
    the parent).
- **To run the Linux tests in Docker Desktop:** copy the code into the container. Landlock
  grants nothing on a bind mount from the Mac.

**Screens (after P0): the deck's pages for P6 and P7.** A serving deck's only UI is the
console. Two pages were added to it, and the console was made to fit a serving deck.

- **What a serving deck shows:**
  - `/fd/auth/status` says `serving`. With it the frontend shows no kiosk and no full Flight
    Deck: everyone signed in gets the console.
  - The console lists only pages whose routes the wall answers. An admin gets Releases,
    Lessons, Users and Usage. A manager is no admin there: they get Lessons alone.
  - The deck-wide helpers whose routes the wall refuses don't run. These are the bell and
    the Line, the agents' questions, the update notice, browser pairing, the lessons inbox
    and task links. Each would have asked again every few seconds.
- **Lessons** (`/console/lessons`, `LessonsConsole.tsx`), for each agent the caller manages:
  - What waits: the drafted lesson, its kind, whether it is always in mind, the user's
    masked words, and how many users taught it. Approve, Edit (kind, text, always) and
    approve, or Dismiss.
  - What was approved in the last 14 days, each with Undo. Every lesson the agent has, folded.
  - Export for the dev deck: the file its lessons page imports.
  - The bell can't reach a serving deck, so the menu counts what waits instead.
- **Releases** (`/console/releases`, `ReleasesConsole.tsx`), admins only:
  - Each agent's versions, newest installed first, show when and on which Captain each was
    made, who signed it, its users and how many run, and which is current.
  - Make current, or Roll back to an older one, after a dialog that says who moves when.
    Remove a version no one runs. A version's details: its sha256 to copy, its package,
    signer, what it holds and its serving profile.
  - The history of changes names the admin (`by_name`, from the deck's users).
  - Install a release: the file, the agent (a new name makes a new agent), whether to make
    it current, and optionally the serving profile and the expected sha256. The result gives
    the sha256 to install the same file on the next deck.
  - The deck's Captain version, and the trusted decks' editor (`/fd/agent-bundle/signing`).
- **Dev deck:** imported lessons read "taught by its served users".
- **Checked** on a serving deck started from the branch, with made-up users, lessons and
  versions:
  - a manager approved, edited, dismissed and undid lessons;
  - an admin rolled back, saw a newer Captain refused, opened details, and sent a file the
    deck refused as no bundle;
  - Users and Usage work there.
  - Not checked in a browser: installing a real release (the route's tests cover it) and
    the Export download (checked with a direct request).

**Later, separate plans:** the orchestrator or router across machines; per-user export and
erase driven by the external system; per-user schedules.

## 8. Checklist before real users (keep in sync)

- [x] User processes are sandboxed: no other homes, no `fd-data`, no registry (P4).
- [x] Shell and code execution are off; file tools are confined (P1, P8).
- [x] No route gives a user's process the manager's credentials (P2, P8).
- [x] Google and Microsoft tokens are sealed at rest (P4).
- [x] Every connection a serving deck makes to a user's mail server reaches a public address
      (P8).
- [x] Act-as is off for user accounts (P2).
- [x] Lessons are never drafted from turns that touched mail, Google data or files (P6).
- [x] Logs carry no message or mail content at the default level (P8).
- [ ] Google app verified, or still under 100 users; CASA done; the privacy policy states
      Limited Use. (The owner's.)
- [x] The leak test passes: two users of one agent never see each other's conversations,
      memory, files or mail (P1, P3, P4, P8).
- [x] A user's process restarts on its own port right after a stop (§4, found by P0).
- [x] A link's turn ends only with its answer: no background call sends "ready" while a turn
      runs (§4, found by P0; fixed by PR #842).

## 9. Decisions made in this plan (the owner can override any)

- Approved lessons live outside the release folder, so they survive releases.
- Playbooks and reflections are template-only while serving; users' insights, topics and
  semantic memory stay private in their homes.
- Act-as is off for user accounts.
- Captain's Google app runs only on serving decks Captain operates.
- Users are isolated with the process sandbox (Landlock + seccomp), not containers.
  Containers (cabins) can come later.
- Model calls through the deck are a "should", not a gate.
- The forked start comes as its own phase (P9), after P8, rather than inside P2, which was
  built before P0 ran.
- Served users' speech (Soniox) uses the deck's key, as their model calls and web search
  do.
- A serving deck takes releases only from decks its admin trusts, and only who the agent
  is, its onboarding and what it learned.
- A promoted or rolled-back version reaches running users at their first quiet moment, never
  in the middle of a turn.

## 10. Open questions for the owner

1. **Telling users about the review queue.** Lessons drafted from users' chats are read by
   the manager. Is it enough to tell users, or should they opt in? (P6 made it off by
   default, per agent: the template turns it on.)
2. **Which Gmail actions** the served agent needs. That decides the scopes Google reviews.
3. **Retention:** how long a home is kept after a user stops using the agent, and how the
   external system asks for a user to be erased.
4. **Who pays for model calls:** the manager's key with per-user daily allowances
   (`usage_quota.py` already does this per user), or per-user keys.
5. **Per-user schedules and cron:** when, if ever.
6. **Data location** (EU only?): see the compliance plan.
7. **Deleting a manager.** Their users' accounts and homes stay, but their link goes, so the
   external system can't reach those users. Should they move to another manager, or go too?
