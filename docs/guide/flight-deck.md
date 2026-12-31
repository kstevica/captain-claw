# Flight Deck — the multi-agent command center

[← README](../../README.md) · [All guides](README.md)

A full management dashboard for running teams of AI agents. Spawn, monitor, configure, and coordinate agents from a single UI.

<p align="center">
  <img src="../screenshots/flight-deck.png" width="100%" alt="Flight Deck's Agent Desktop: agent cards with their model, tools and status, and a chat with one of the agents beside them">
</p>

```bash
flight-deck        # http://0.0.0.0:25080   (alias: captain-claw-fd; add --simple-chat for a kiosk)
```

**On this page:** [Seven orchestration modes](#seven-orchestration-modes) · [Code](#code) · [Crew](#crew) · [Forge agents](#forge-agents) · [Archetypes](#archetypes) · [Captain Swarm](#captain-swarm) · [First Mate](#first-mate) · [Plan and Deep mode](#plan-and-deep-mode) · [Orchestrator / DAG mode](#orchestrator--dag-mode) · [Flows and the Observatory](#flows-and-the-observatory) · [Running the fleet](#running-the-fleet) · [The kiosk and simple layout](#the-kiosk-and-simple-layout) · [Team up](#team-up) · [Drive](#drive) · [I feel…](#i-feel) · [Keep on course](#keep-on-course) · [Playbooks](#playbooks) · [Onboarding](#onboarding) · [The Taskboard](#the-taskboard) · [The Line](#the-line) · [Custom tools](#custom-tools) · [Agents as colleagues](#agents-as-colleagues) · [Agent families](#agent-families) · [Agent files](#agent-files-export-import-and-backups) · [Course](#course) · [Your own AI keys and Profile](#your-own-ai-keys-and-profile) · [Activity and audit](#activity-and-audit) · [Running a deck for a team](#running-a-deck-for-a-team) · [Shared agents](#shared-agents) · [Public agents](#public-agents) · [Serving decks](#serving-decks) · [Updating the deck](#updating-the-deck) · [Idle agents sleep](#idle-agents-sleep)

## Seven orchestration modes

One agent isn't always the answer — and one orchestration strategy never is. Captain Claw ships **seven distinct modes**, each tuned to a different kind of work.

| | |
|---|---|
| **🛠️ Agent Forge** — describe a goal, an LLM designs the whole team (roles, models, tools, SOPs) | **🏛️ Agent Council** — specialists deliberate across moderated rounds, then vote and synthesize |
| [![Agent Forge](../screenshots/agent-forge.png)](../screenshots/agent-forge.png) | [![Agent Council](../screenshots/agent-council.png)](../screenshots/agent-council.png) |
| **🔀 Basna** — N agents answer the same question *blind*, merged by reliability into one high-confidence result | **🤝 Vatra** — a team collaborates on a shared blackboard, each owning sections, improving over review rounds |
| [![Basna](../screenshots/basna.png)](../screenshots/basna.png) | [![Vatra](../screenshots/vatra.png)](../screenshots/vatra.png) |

**Step by step:** [Vatra, Basna and Council](vatra-basna-council.md), from picking the right one to reading the result. Since 0.9.1 all three are in the kiosk too, under **More → Agents as a team** (and in **Settings**), and Basna and Vatra are separate pages: the full layout has a **Vatra** entry of its own under **Multi-Agent**.

The fifth mode is **💻 Code** (below) — a plan-gated, independently-reviewed engineering pipeline. The sixth is **Flight Deck** itself — spawn, monitor, and coordinate the whole crew from one dashboard. The seventh, new in 0.8.0, is **🦇 Bat** — the stubborn finisher: checkpointed steps with retries, survives restarts, and stops only when an independent, fail-closed judge says the task is done. Since 0.9.2 every [First Mate](#first-mate) run is a Bat run (or a list funnel).

- **Agent Forge** — Describe a business goal in plain text. An LLM designs a specialized team with roles, tools, operating procedures, and a lead coordinator. Review, customize, and spawn the entire team in one click. Since 0.8.5 the kiosk's **[Forge agents](#forge-agents)** goes further, to a standing team with its schedules and its software.
- **Agent Council** — Structured multi-agent deliberation. Run brainstorms, debates, reviews, or planning sessions with 2–6 agents it assembles, or the ones you pick. Each agent self-scores suitability, chooses actions (answer, challenge, refine, broaden), and responds in moderated rounds. A moderator synthesizes conclusions; all agents vote. Export as markdown minutes.
- **Basna** — A network-source ensemble. Describe a task and a router picks the smallest set of specialist archetypes, spawns them fresh, runs them blind and in parallel, and merges their answers weighted by each archetype's learned reliability (synthesizing only on disagreement). Attach files/images, edit each agent before the run, watch a live progress log, and download generated files. Reliability is learned per-archetype so routing improves over time.
- **Vatra** — A collaborative team on a shared blackboard: a lead splits the work, each agent owns sections, reads what the others wrote, and improves it over review rounds; a reporter assembles the deliverable. Since 0.8.0 workers run until they're done, under an in-turn context governor, reading a rule-built run map.
- **Code** — An agentic coding studio. A router sizes each request; big jobs run plan → your approval → build → three independent reviewers → triage → capped fix loop, each phase a git commit with diff timeline and rollback. Agents query a persistent Code Map instead of re-reading the tree; runs work on VFS folders or your own linked local repos, with per-turn token costs in chat and full process export.
- **Bat** (0.8.0) — A durable "stubborn finisher": plans, runs checkpointed steps with retries, survives restarts, and stops only when an independent judge says the task is done — behind a hard safety floor and a start gate for email, spending and accounts. Since 0.8.6 it **finishes for real**: it pins an acceptance contract and runs the checks itself (commands and tests for admins' runs), turns a refusal into fix steps for the next round (8 rounds at most, and two rounds failing the same check stop it), asks you at a stalemate, runs independent steps in parallel (`FD_BAT_MAX_PARALLEL`, 3), and counts the whole run's spend, child runs included. **A run with no cap stops at $50** (`FD_BAT_DEFAULT_LLM_USD`, 0 for none).

**Bat in 0.9.2: runs that finish their goals.** This applies to every Bat run, from the Bat page, the `bat` tool or a First Mate factory.

- **It keeps going while it makes progress.** A worker step has no fixed step count or time limit any more. Progress extends it, and only a long silence (a hung model call) ends it. A context overflow is trimmed instead of ending the step.
- **It saves as it goes and resumes.** Each step keeps its results in the run's folder and a short progress note. A step that runs again after a deck restart, a timeout or a failure starts from its note and its files, and an interruption doesn't use up its tries. A First Mate run stopped by its cap or by you goes on with **Continue**.
- **Plans and checks.** Many items of one kind are split into batch-sized steps (up to 12). Scripts check each finished step against your rules at no token cost, and a short review corrects the run's course. Before the verdict, Captain reads the files it delivered, and a run that stops short plans only for what's missing.
- **A run with no token cap stops at 20 million tokens** (`CLAW_BAT_TOKEN_CEILING`, 0 for none) and can be continued. Since 0.9.4 a run can set its own: on the Bat page, **Limits…** has **stop at** (the deck's, 10M to 1B tokens, or never), and the run's header shows *Tokens: used / where it stops*. A First Mate factory has the same choice as its **Safety stop**. Each step may use a third of it.
- **Coding steps start a real Code session** (0.9.4): a coding step starts a [Code](#code) session with the `code` tool, instead of the worker writing the code itself.
- **Admin console → Settings → Bat**: **Steps at the same time** (3; 1 or 2 on a single local model server), **Step ceiling per worker turn** (5,000), **Quiet minutes before a step stops** (15), **Minutes one model call may take** (20, so thinking models aren't cut off) and **Workers use**: a cheaper tier does the steps while planning, the checks between steps and the reviewers stay on the planning tier. A run going now takes a change up. The `FD_BAT_MAX_PARALLEL`, `FD_BAT_STEP_CEILING`, `FD_BAT_IDLE_MINUTES`, `FD_BAT_CALL_MINUTES` and `FD_BAT_WORKER_TIER` variables only set the defaults.

## Code

Describe what you want built. A router sizes the job; big work runs **plan → your approval → build → three independent reviewers in parallel → triage → capped fix loop**, every phase a git commit in the folder's own repo. Agents query a persistent **Code Map** (symbols + architecture, git-hash-fresh) instead of re-reading your tree; per-turn **token costs are shown in chat**; the whole process **exports as one auditable Markdown transcript**. Works on fresh folders or **your existing local repos linked in** — on any models you configure, including a cheap implementer with a premium reviewer.

Cursor and Claude Code give you one very good agent that plans, writes, reviews, and tests in a single context. Code splits those roles across **independent agents** — the reviewer never grades its own homework, QA actually runs the tests — and puts **you at the approval gate** before anything is built. Self-hosted, model-agnostic, no lock-in. A complete real run (an RTS game with 185 tests, ~$2.50 on DeepSeek) ships in [`examples/code/`](../../examples/code/). Details in [RELEASE_NOTES_0.7.0.md](../../release-notes/RELEASE_NOTES_0.7.0.md) and [USAGE.md](../../USAGE.md#code--the-agentic-coding-studio-new-in-070).

## Crew

New in 0.8.5: Crew lets Captain run **Claude Code, Codex, OpenCode and Pi** for you, and since 0.8.6 **Crush** too (an admin installs it, and someone already approved for Crew needs it ticked; its steps show a few seconds late and its licence is FSL-1.1-MIT). Code above is Captain's own pipeline, with its own agents. Crew is the other way round: your agent is the first mate, and those CLIs do the work. Talk to your agent ("have Codex fix the login test and Claude add dark mode") or open **Crew** from the sidebar, or in the kiosk from the agent column or **Settings**.

<p align="center">
  <img src="../screenshots/crew-0.8.5.webp" width="100%" alt="Crew's Overview: 1 task needs you, a Codex task waiting on a decision, a Claude Code task ready to look at, OpenCode and Pi tasks working, and two projects in the side rail">
</p>

**How a task flows.**

1. **Ask.** Pick a CLI and say what's wanted. **Change the code** (a `ship` task) works on a branch; **Only look, and report** (a `scout` task) changes nothing. Asking twice while the first is active is the same task.
2. **Say where.** **A project**, **a repository address** or, for admins, **a folder here**. Crew clones an address itself in the background, and `crew action=clone` gets one here with no work and no tokens.
3. **Say what it runs on.** *Its own* login or OpenCode's free models, *an agent's model*, *a deck tier*, or *enter one*: an address, a model, a context size and a key, for this task only. Through the deck, the CLI needs no login: it gets a key good for its current turn, and the real one stays on the deck. Those tokens count like an agent's: only what missed the prompt cache, plus output.
4. **Give it what it needs.** Paste or attach any file, on New task and in any later message (50 MB each, 30 files or 200 MB a task). Tick **folders of your files**: **Read** is its own copy, remade each turn; **Read and write** is your real folder, at once, with no undo. Drive and OneDrive aren't offered.
5. **It works.** Flight Deck watches without spending tokens, and a worker outlives a deck restart. **Send now** (Enter) stops what it's doing and it goes on with your message; **After this turn** (⌘/Ctrl+Enter) waits. A dropped connection shows as a grey note while the CLI retries, and if it gives up Captain starts it again from where it stopped, up to three times. After a quiet minute a line says what it's waiting on.
6. **It finishes.** Your agent is called back on the channel you asked from. Results reach your VFS at `vfs:crew/<project>/<task>/` (`report.md` and `files/`), and the **Files** tab shows them.
7. **A person lands it.** Every task works on its own branch and never pushes. **Merge**, or Approve in the bell on a merge your agent asked for. Captain pushes, opens and merges pull requests with the GitHub token in **Crew → Logins**, which no worker sees. Work that hasn't landed is never removed unless you say so.

**The environment.** A worker can only run and test what's installed, so a project's page has an **Environment** card. Prepare it once in the main folder: by hand, in a **terminal in the browser**, or with **Prepare it with**, where a worker works it out, checks it runs and reports the test and start commands. Each task then gets its own instant copy of package folders, the shared Python environment with `PYTHONPATH` on its own code, its own `CREW_PORT` and temp folder. Captain never runs anything a repository brings with it.

**Projects and Live sites.** Tasks group by project, what wants you first and what's finished folded. **Live sites** lists everything you've put online: **Stop** keeps the address, **Start** brings it back, **Publish** puts up what a task made or one of your folders.

**Who and whose.** An admin ticks Crew per user on **Users**: which CLIs, how many at once. Admins, and a deck with sign-in off, can always use it. Each person saves their own logins in **Crew → Logins**, and a non-admin's worker never falls back to the deck owner's. OpenCode's free models need no login; **Your own model** runs OpenCode and Pi on your llama.cpp or Ollama.

> **Approving someone trusts them with the server.** A worker runs as the same system user as Flight Deck, and no OS sandbox holds it to its worktree yet, apart from Codex's own. Merging is enforced at the `crew` tool: a non-admin's agent has no shell, so that's the whole way to a merge, while an admin's agent is told the rule rather than held to it.

Install the CLIs on the deck's host; Crew → Logins shows which are there. Every setting, and the `crew` tool's actions, are in [USAGE.md](../../USAGE.md#crew-coding-agents-working-for-you--new-in-085). The tool itself is [here](../../USAGE.md#crew--new-in-085).

## Forge agents

New in 0.8.5, in the kiosk and the simple layout: **New agent → Forge agents**, for someone who knows what they need but not which agents would do it. Close the dialog at any point: it carries on, and the bell opens it again.

<p align="center">
  <img src="../screenshots/forge-0.8.5.webp" width="100%" alt="Forge agents: the plan to review, with the agents Captain proposes, their jobs and its questions">
</p>

1. **Describe.** Your request in your own words, and up to 10 files of 25 MB each. **Team size** is **Captain decides, up to 8** or **At most 1** to **At most 12** (0.8.6); a number you write in the request wins too. **Plan my team** starts it.
2. **Review.** Vatra's planner opens your files, picks the fewest standing agents that cover the request, writes each one's job and may ask you questions. Rename, rewrite or leave out an agent; **Update the plan** starts from your edits, or from a new team size. When the size left work out, Review says how many agents Captain would have added. Nothing exists until you press **Create N agents**.
3. **Create.** Each agent gets its archetype's way of working, its job and its teammates. The team shares a folder (`vfs:<team>/`) and one set of data tables, and reaches each other with `consult_peer`.
4. **Finish.** Captain recommends what should run by itself and what software is worth building, with why. Only what you keep gets made. **What runs by itself** becomes scheduled tasks, under Scheduled tasks. **Software to build** goes to [Crew](#crew) as ordinary tasks, built to a [fixed contract](../../captain_claw/instructions/forge/app_contract.md): an HTTP API under `/api/agent/` with a bearer key and a manifest, a WebSocket at `/agent/ws`, or both. **Connect your agents** then reads the app's manifest, registers its API on the agents you choose and links them to its socket; the key is never in the plan or their instructions.

An agent now knows its job with no one in its chat: Flight Deck tells it before each scheduled turn and before a linked system's first turn after it starts, on a deck with accounts.

Known gaps: a team's tables aren't in the Data library, a non-admin can't host a runnable app (so Connect needs an admin or another host), and it isn't in an admin's dialog for a user's agents. Details in [USAGE.md](../../USAGE.md#forge-agents-say-what-you-need-and-get-a-team--new-in-085).

## Archetypes

An archetype is what a new agent starts from: its way of working, its tools and its limits. Since 0.8.6 there are **131**, in three kinds, as tabs in **New agent**, the **Library** and **Console → Archetypes** (All · Company · Generalists · Specialists):

- **Generalists** (31): research, writing, coding, data, operations, finance, multimedia.
- **Specialists** (100): 76 for work across 17 families, and 24 for your own life.
- **Company**: your deck's own, first in every list once an admin has published some.

Instructions are longer, with the hard limits first. **23 carry a disclaimer** (legal 12, health 6, clinical 5), shown in the picker, under the agent's chat (a shared agent's too) and in the Console, where an admin can edit an archetype's **Kind** and **Disclaimer**. No lawyer or clinician has reviewed the new instructions yet.

**Generate a group** (admins, Console → Archetypes): say who it's for, attach documents if you have them, and choose how many (up to 12, or let Captain decide). Captain drafts a group with its family, icon and colour, then writes each archetype's instructions in a call of its own, on the admin's Reason tier. Edit anything, disclaimers included; nothing reaches anyone until **Publish to everyone**, and **Remove this group for everyone** takes it back. Up to 300 per deck; the deck adds its own crisis and disclaimer rules under the hard limits.

**New agent** (0.8.6) shows families in a side rail with counts, an icon per archetype and a detail pane that's never empty, with **Forge agents** as a card. Type to search, Enter for the name, Enter again to create.

## Captain Swarm

New in 0.8.6, **for admins only while it's being tested** (with sign-in off, the one local user is the admin), and not part of the desktop app. Captain Swarm keeps improving one number. Open it next to Bat in the full layout, or from the kiosk's menu and tool tiles.

A run has an objective: what to improve, the cases to measure it on, and what an attempt may change. Each round it tries several ideas at once (**At once**, up to `FD_CAPTAIN_SWARM_MAX_LANES`), **measures every attempt itself** on the open cases and on held-out cases it keeps sealed, and keeps a gain only if it beats the noise, the held-out cases confirm it and a reviewing model passes it. It stops at its target, its budget, its time or attempt limit, when it stalls, or when you press **Stop now**.

| Kind of run | What improves | What you do with the winner |
|---|---|---|
| **Rules from your habits** | An agent's triage rules (up to 12), measured on its read-only exam lane against what you did: the mail you answered (**Build from my Gmail**), the invitations you accepted (**Build from my calendar**). The agent isn't changed during the run | **Teach these rules to** the agent, as lessons |
| **Best result for a task** | The answer to a real task, tried in **rehearsal**: reads and your own files run, mail, messages, bookings and payments are recorded as intents, code and the screen are refused, and a browser stops at Submit, Buy, Pay, Send. Captain opens every page an attempt claims, and a leaked call disqualifies the attempt | **Carry it out** once, as an ordinary Bat run with its usual start gate |
| **Write or research** | A document or research for a brief, graded against a checklist from the brief and a sealed one; Captain opens every cited source | **Save to my files** (`vfs:captain-swarm/`) |
| **Any repository** | A number a command prints; a Crew worker tries each idea in its own branch, inside the paths you allow | **Open a pull request** from the best branch; Captain never merges |
| **Mrav eval** | Mrav's small-model scores | A branch, as above |

**It learns.** Every objective has a **Kind of task**. What won and lost in earlier runs of that kind shapes the next run, **What it learned** shows those lessons and lets you forget one, and a one-task run's approach can be **saved as a playbook** on one of your agents. An idea-maker only hears whether the sealed cases confirmed a gain, never what's in them.

**Caps are in tokens** (`80M`, `500k`), with dollars shown as "about $x". **Practice sets** keeps the cases built from your Gmail or calendar, sealed per person. An agent with the `captain_swarm` tool can propose a run; it waits for your **Go**.

Settings: `FD_CAPTAIN_SWARM_DISABLED`, `FD_CAPTAIN_SWARM_MAX_RUNS` (1 per person), `FD_CAPTAIN_SWARM_MAX_LANES` (4), `FD_CAPTAIN_SWARM_PER_SITE` (1), `FD_CAPTAIN_SWARM_MEASURE_PARALLEL` (1), `FD_CAPTAIN_SWARM_BROWSER` (on). Known gaps: it has run on synthetic mail and throwaway decks; a real **Carry it out** and a gain kept live on code are still to come. The design: [docs/captain-swarm-plan.md](../captain-swarm-plan.md).

## First Mate

New in 0.9.2, **off until an admin turns it on**. First Mate runs standing jobs, called **factories**, for one person under their own account. Each works on a charter its owner approves, is checked against goals they choose on every run, and spends from a weekly budget in tokens, with a cap per run. Every run is a [Bat](#seven-orchestration-modes) run, or a **list funnel** for lists: code searches, reads and checks, and a model judges each item once.

- **Turning it on**: **Admin console → Settings → First Mate** → **On for this deck**. **Admins only** is on by default; switch it off to give First Mate to everyone signed in. **Limits** sets **Factories per person** (8) and **Runs per factory a day** (24).
- **Where people find it**: in the kiosk, **Settings → Your agents at work → First Mate**, or **More** under the agent column. In the classic layout (`?app=classic`), **Automation → First Mate**.
- **A factory**: **New factory**, then **Describe it** and **Draft it**, a template, or **From scratch**. Read the charter, switch its goals on or off, and **Approve and start**. Then **Run now**, or switch on **On their own** (off for everyone at first) so schedules and new mail start runs.
- **What comes back**: a **Results** tab with the result first and a box **Worth a look before you use it**, one thread per factory on [the Line](#the-line), and a weekly report every Monday. While a factory's trust is **Asks first**, mail is rehearsed and waits for **Carry out all, once**.
- **Agents** get the `first_mate` tool (`list`, `status`, `runs`, `run`, `pause`, `resume`, `report`, `draft`). It never approves anything for you. Since 0.9.3 `runs` gives a factory's newest runs with their result files, and a working run's folder is read-only to your other agents.
- **Since 0.9.3 the list funnel is a new factory's runner** unless its result isn't a list. Under **How it runs**, **List funnel** comes first and **Agents** second. Factories you already have keep theirs.
- **Since 0.9.4 you can tell a running run something.** The box under a run on its **Runs** tab (*"Tell this run something…"*) takes text and files: the step working now gets it, and later steps, the planner and the reviewers read it too. It widens no grants. With **Cap per run** on **No cap**, the Charter tab's **Safety stop** sets where a run stops: the deck's, 10M to 1B tokens, or never.

`FD_FIRST_MATE_DISABLED=true` stops it on a deck altogether. Step by step: [First Mate](first-mate.md).

## Plan and Deep mode

For when "probably right" isn't good enough: a reviewable DAG of verified steps, and frontier-quality answers via multiple rollouts + self-consistency voting + diverse-lens critics. Both are a single **Effort** choice (Standard · Deep · Plan) on the Basna page and work in Basna and Vatra alike; the full story is in [What's New in 0.6.4](whats-new.md#whats-new-in-064).

## Orchestrator / DAG mode

Decompose complex tasks into a dependency graph and execute subtasks in parallel across separate agent sessions.

```
/orchestrate Research startups in 3 countries, analyze founders, create comparison spreadsheet
```

- LLM decomposes the prompt into a task DAG with dependencies
- Parallel execution with configurable worker count
- Shared workspace for inter-task data flow
- Structured output validation (JSON Schema with auto-retry)
- Real-time trace timeline (Gantt-style visualization)
- Headless CLI mode for cron/scripts: `captain-claw-orchestrate`

## Flows and the Observatory

| | |
|---|---|
| **⚙️ Flows** — a deterministic automation DSL (triggers, `gosub`, parallel `spawn`/`join`, `on error`), validated by a parser, not interpreted by an LLM | **🔭 Observatory** — it keeps thinking when you're away: a live, auditable stream of thoughts, dreams, and standing intentions |
| [![Flows](../screenshots/flows.png)](../screenshots/flows.png) | [![Observatory](../screenshots/observatory.png)](../screenshots/observatory.png) |

Flows are written as code or in a visual Builder, compiled from plain English, scheduled, and controlled from any channel (`/flow status | pause | resume | stop`). The full language reference is [FLOWS.md](../../FLOWS.md); point your coding assistant at the [flow-builder skill](../../.claude/skills/flow-builder/SKILL.md) to author flows for you.

## Running the fleet

- **Library** — One place for your model tiers (Reasoning / Balanced / Fast / Long context, each with its own provider/model/key/base-URL/context) and the curated archetype gallery (one-click spawn). Agent Forge and Basna both resolve their models from here.
- **Fleet Communication** — Agents discover peers automatically. Consult (synchronous ask) or delegate (asynchronous queue) tasks to specialist agents. Shared workspace and file transfer across the fleet.
- **Director Panel** — Unified overview of all agents. Broadcast messages fleet-wide. Per-agent token/cost analytics, trace timelines, datastore browser, file browser, config editor.
- **Shared Virtual File System** — a host-sandboxed, per-user workspace the whole fleet reads and writes, with per-file authorship.
- **131 ready-made archetypes** (0.8.6) — an editable library of 31 Generalists (research, writing, a full coding family, data, ops, finance, multimedia) and 100 Specialists, plus your company's own; see [Archetypes](#archetypes).

## The kiosk and simple layout

<p align="center">
  <img src="../screenshots/kiosk-chat.webp" width="49%" alt="The kiosk chat: an agent greets you by name with its skill cards"> <img src="../screenshots/kiosk-share-dialog.webp" width="49%" alt="The Share on network dialog, saying plainly what other decks can and can't do with an agent">
</p>

The chat-first view your team's non-admins live in is a complete place to work.

**New in 0.9.5:**

- **How full the context is.** A ring with a percentage in the chat header shows how much of the model's context window the agent's last request used. It turns amber at 70% and red at 90%. Click it to see what fills the window (messages, tools, instructions, skills, memory), how much is **Free space**, and at what size older messages are summarised. It appears after the agent's first reply.
- **Today knows which agents you use.** Agents are listed under **Used in the last two weeks** and **Earlier** (five, then **Show N more**). Each has a line of what you **Talked about** and a line of what it **Can** do. An agent that is asleep isn't woken for it. On a phone, Today has a tile of its own.
- **More → Knowledge bases**: documents read once and searched by many of your agents. See [Knowledge bases](knowledge-bases.md).
- **A script says how it's going.** While an agent runs a script, its latest line shows under the busy line. A silent one says every 30 seconds that it's still running, and for how long.
- **A long job can take more steps.** From 70% of a turn's step limit an agent may raise it, up to 1,000 steps, and the chat says so: "Step limit for this turn raised 240 → 340: …", with what is left to do. More steps cost more tokens. It never happens at Drive **Relaxed**, or on a turn that isn't the owner's.
- **What was done on your computer.** After a turn that used [your Mac or PC](devices-and-channels.md#during-a-run-and-after-it), a line under the reply counts the actions that really ran.
- **The File and Data libraries** group the agents in their filter as **Active**, **Sleeping** and **Offline**, with the shared folders after them.

**New in 0.9.4:**

- **[Team up](#team-up)**: an agent splits a task among helpers, copies of itself, and the **Team** panel opens beside the chat.
- **How it runs**: the model, reasoning effort and Drive pickers are one button in the chat box, named after the model plus any pick that isn't Auto (*"Sonnet · High · Ambitious"*). Its menu has **Model**, **Reasoning effort** and **Drive**, each opening its list beside the menu (in its place on a phone, with a **‹ How it runs** link back). On a phone the button is a sliders icon, with a dot when something isn't at its default.
- **Messages written while the agent is busy go as one.** Several held messages wait as one bubble and go together when the agent is free, in one turn: *"These 3 send as one message when Researcher is free"*. **Send all at next step** hands the lot to the running turn as one note, and **Don't send** stays on each. A held message that starts with "new topic:" goes on its own.
- **⋯ → Rename**, in the **Who it is** row, for every agent except those Flight Deck runs itself. For your own process agents, **It goes by this name too** (on by default) also changes how the agent introduces itself; for an agent shared with you, the name is your own label for it. The agent's folder keeps its name.
- **The Chrome extension in the sidebar.** The nav is in groups: **For you** (Today, Inbox, Tasks, People) and **Work** (Agents, Playbooks, Automations, Activity) fold when you click their heading, and **Browser** holds a **Chrome extension** row. Its dot is amber when Captain for Chrome isn't connected, green when it is, and pulses while an agent works there (*"Researcher · Opening example.com"*, or *"Researcher needs you · robot check on example.com"*). Click it for the **Captain for Chrome** dialog: how to set it up, what each browser is lent for, and an **Activity** log of each step agents took there, said in full (*Clicked button "Post"*, *Typed 48 characters into textbox "Comment"*), the last 60, kept in memory only. Typed text, field values and scripts are never shown. Not on phones.
- **Agentic screenshots apart.** The File library's filters start with **Show**: **Files** or **Agentic screenshots**, each with its count (on a phone, in the Filters sheet). Screenshots the browser tool saves stay out of the file list, search and counts, and scans no longer spend a vision call on them.
- **CSV and TSV files open as tables** wherever a file opens, with search, sort and column filters; **Edit** switches to the text where the file can be changed.
- **When your background model stops working**, one **Needs you** item in the bell says so: *"Background work can't use <model>"*, why in plain words, what is waiting on it (library descriptions, skill cards, task triage, profile research, First Mate, email auto-replies…) and where to fix it, **Console → Models**. A refused key, no credit or a missing model raises it at once, other errors after 3 failures in a row. It never goes to phones, never shows the provider's error text, and clears itself when a call works again.
- **Public links for shared-folder files and whole folders**: **Public link** on a file in the File library or Shared folders, **Public link to the folder** in the Library when it's filtered to a folder, and **Public link to this folder** on a subfolder in Shared folders. A folder becomes one snapshot whose page lists its files beside **Download .zip** (hidden files and links left out; up to 5,000 files and the deck's size cap, `FD_PUBLIC_FILE_LINK_MAX_MB`). Only the folder's owner or someone with edit access can publish, and a link stops working when its publisher loses that access. Linked computer folders and Drive or OneDrive mounts can't be published.
- **[Shared agents](#shared-agents)** in the kiosk: **⋯ → Share…** and **Shared context…** on your own agents, with **Everyone on this deck**.

**New in 0.9.3:**

- **[Drive](#drive)**: a picker in the chat box for how far the agent pushes, beside the effort picker.
- **[Playbooks](#playbooks)** in the nav, between **Agents** and **Inbox**: a store of ready-made ways to get something done on a website.
- **Excel files open as tables** (`.xlsx`, `.xlsm`), read-only, with a tab per sheet, wherever a file opens: the File library, Shared folders, a chat's files, First Mate results. Old `.xls` files still download.
- **Every column has a filter.** Press the funnel in a column's header: **Values** (tick them, then **Show only** or **Hide**), **Range** (with quick picks such as **Top 10**, **Above average** and **Last 30 days**) or **Condition**. Filters add up and show as chips; **Clear all** removes them. It works in the Data library and on CSV and Excel tables.
- **A row in fullscreen**: the Data library's row panel and its new-row form open full screen, where you edit the row in place.
- **An MCP server can ask you something.** When a local (stdio) MCP server asks for input in the middle of an agent's call, you get a card titled **‹server› asks you**, with **Decline** and **Send**. Only you can answer it: the agent can't, and the model never sees what you type. A card nobody answers is cancelled after 20 minutes, and the deck stops an MCP call that has been quiet for 10 minutes.
- **The first next step waits in the chat box.** When a reply ends with next steps, the first one shows greyed in the empty box. Press **Tab** to write it in, then edit or send it.
- **Agents know their groups.** An agent is told which of your agent groups it's in and who else is in them, and its `flight_deck` tool can ask or task a whole group with `to='group:<name>'`.
- **Cognitive modes were rewritten.** The seven mode prompts are new and shorter, and a mode no longer sets how hard an agent pushes. That is [Drive](#drive) now. A mode only *suggests* a level (Ionian and Phrygian suggest Persistent) for an agent with no Drive default of its own.

**Since 0.9.2** a browser tab opens the kiosk for people and the **Admin console** for admins, who move between the two with **Switch to user view** and **Switch to admin view**. The classic layout opens only in a tab with `?app=classic` (Payments review links need it too).

**Since 0.9.1** it opens on **Today** when no chat is open: a greeting, **Waiting for you** (tasks that are your move, proposals and open questions, each with its own answer buttons), **Today’s priorities** and **Handled automatically**. The nav above the agent list reads **Today · Agents · Inbox · Tasks · People · Automations · Activity**: **Agents** is one card per agent with its picture and live state, **Inbox** is the [Line](#the-line), **Tasks** the [Taskboard](#the-taskboard), **People** everyone on your tasks (search, sort, a **Pending** filter), **Automations** the scheduled tasks. **New agent** opens the **Agent store** (**Featured**, **Add**, and **Advanced** for the old picker with **From a file** and **Forge agents**). There is no right column any more: an agent's files and tables open from **⋯ → Files & data**. Under the agent list, **Library · Data · Folders · More**; **More** holds Crew and Captain Swarm (where allowed), **Vatra**, **Basna** and **Council**, **[Anonymize](anonymization.md)** and **[Data rooms](data-rooms.md)**. An agent gets a picture with **⋯ → Picture**, and the chat box has a model picker beside the effort picker.

Besides that:

- a **getting-started guide** and one-click **"What can I do?" skill cards**;
- a **File library** and a **Data library** that summarise everything the agents keep;
- **Shared folders** (0.8.3): the shared VFS as a library — recent files, your folders, agent runs, what's shared with you, linked folders, and **Google Drive** and **OneDrive** folders mounted read-only — with preview, edit, rename, drag-and-drop upload, search and a `vfs:` address to hand your agents;
- **fullscreen** on the File library, the Data library and Shared folders (0.8.3);
- **Scheduled tasks** that deliver to chat, email or Telegram, and that [pause after 7 days away](#idle-agents-sleep) (0.9.2; since 0.9.3 a task waits at least twice its own period);
- a **[Taskboard](#the-taskboard)** of everything the agents were asked and sent, and what needs you (0.8.4);
- one **timeline** per agent with named topics, and a **reasoning-effort** picker;
- **agent groups**: folders in the agent list, with a name and a colour, that fold away and still show an agent at work or a new reply. Drag an agent onto a group, or use its **⋯ → Group**; a group's own **⋯** ticks its agents, renames, recolours and orders it. **Pin** one group to the top of the list, and as many agents as you like to the top of their group. Each person has their own, on all their devices;
- a **⋯** menu per agent, a card of tiles since 0.8.4, for its model, its instructions, insights and skills, and its **[Onboarding](#onboarding)**, which also **shares it on the network** and shows its **Activity** and **Tasks**; since 0.9.0 a wide card in four labelled rows, **At work**, **What it knows**, **Who it is** and **Its place**, with **Lessons to approve**, **Identity & email** and **Back up / export**;
- a **Files** menu in the composer with the last five files the agent made in this chat, with **Open** and **Show in library** (0.8.4);
- pictures the reply hands over, in the chat and the channel, and **compact cards** for automated results and the agent's rephrasing of your request (0.8.4);
- **⌘/Ctrl+Enter** to queue a message on the lane's queue, switched to Auto (0.8.3); Enter still sends. **Insert now** (or `I`) hands a queued message to the running turn, which reads it on its next step (0.8.4). A message you send while the agent is busy waits under the transcript and goes when it's free, or **Send at next step** hands it to the running turn (0.8.11).

Admins get an **Admin console**, invitations by email, a waitlist that answers applicants, branding and daily plan limits.

**Simple layout and kiosk** (0.8.0, grown up in 0.8.1) — a chat-first view (Cmd/Ctrl+\): agents with a busy pill and power switch on the left, one timeline per agent with named topics in the middle, a phone layout of its own. An admin picks who is locked into it (everyone, selected users, new users). Kiosk users get a getting-started guide, "What can I do?" skill cards, a File library and a Data library, Scheduled tasks, a reasoning-effort picker, a ⋯ menu per agent, an archetype picker for new agents, their own Connections and a clean sign-out.

[![The simple layout — agents with a power switch on the left, chat in the middle, the agent's files and datastore on the right](../screenshots/simple-layout.webp)](../team-deployment.md)

The chat-first **simple layout** (Cmd/Ctrl+\) with agents, chat, files and datastore — `flight-deck --simple-chat` turns it into a **kiosk** for non-admins. Before a second person logs in, set `FD_AUTH_ENABLED`, a fixed `FD_JWT_SECRET` and `FD_PUBLIC_URL` / `FD_ALLOWED_HOSTS`; the first account becomes the admin, **Admin → Users** adds the rest, and **Library → Publish to team** gives them models without pasting keys. The full checklist is [docs/team-deployment.md](../team-deployment.md).

## Team up

New in 0.9.4. When a task splits into parts that don't need each other, an agent can hand them to **helpers**: copies of itself, with its model, tools, memory and what was said in the chat so far. They work at the same time, and the agent writes you one reply from their results.

**How it starts.**

- With **Ask me** (the default), the agent offers a team on a card in the chat: the parts it would hand out, one line each. Press **Team up** to start them, or **Do it alone** to let the agent work as before.
- With **On**, it starts a team by itself when a task splits, and you see it working.
- Type `/team <task>` to start a team yourself, even when the agent wouldn't have offered one (not when Team up is **Off**).

**Watching it.** The **Team** panel opens beside the chat. **Helpers** has a card per helper with its part, its state and its last words; open one for its **Transcript**, every step it took. **Board** is where helpers leave findings and ask each other or the agent questions while they work. **Timeline** is every step of the team in order. **Tokens so far** counts what the team used; there is no budget cap. **Stop all** ends every helper at once, and the agent still gets their work so far.

**Afterwards.** The agent gets a turn with every helper's result and writes you one reply. While the panel shows a finished team, write more in the chat box and press **To team** (⌥Enter) to send it to the same helpers, who continue where they left off. **Teams**, in the bar above the chat, opens the team runs of this chat (the last 30 are kept), each with its helpers and transcripts; remove one from the history when you no longer need it. While a team works, the same pill shows **Team** and how many helpers are at it.

**What helpers can't do.** They don't send, post, publish, pay, change the calendar or mailbox, schedule anything or change the agent's memory or settings: the agent does such things once, after the team is done. Only one of them uses the browser at a time. A helper can't start a team of its own, and an agent runs one team at a time.

**Set it for an agent.** Open the agent's **⋯ → Settings**, then **Agent settings → Model & thinking → Team up**. Pick **Off**, **Ask me** or **On**, and **Helpers at most**, 2 to 4 (3 by default). It shows for process and Docker agents; in the classic layout it's in the agent's config editor. Set an agent to **Off** to keep it working as it did before 0.9.4.

**Where it works.** In your own web chat with the agent, and on Telegram and WhatsApp, where the agent offers a team in one line and starts it when you say yes (`/team` works there too). It isn't offered to members of a shared agent, to visitors of a public page, on automatic runs, in other channels, or while the agent runs on a model served from the same machine, where helpers would only take turns on it.

## Drive

New in 0.9.3. **Drive** is how far an agent pushes to finish what you asked. Reasoning effort is how hard the model thinks; Drive is how many steps a turn may take, how often a weak answer is sent back, and whether the answer is checked before you get it. Higher levels take more steps and more tokens.

| Level | What it does |
|---|---|
| **Relaxed** | Takes the first complete answer. Fastest, cheapest. Fewer steps, and an answer is never sent back for another try. |
| **Diligent** | The everyday level. What every agent did before 0.9.3. |
| **Persistent** | Keeps going longer. Slower, costs more. More steps, more tries when an answer falls short, and a check of the answer before it's delivered. |
| **Ambitious** | As Persistent, and may add the obvious next step. Costs the most. |

**Set it for a chat.**

1. In the chat box, open **How it runs** (the button named after the model; a sliders icon on a phone) and choose **Drive**. Before 0.9.4 Drive was a picker of its own, the gauge beside the effort picker.
2. Pick **Auto**, **Relaxed**, **Diligent**, **Persistent** or **Ambitious**. **Auto** means the agent's own default.
3. Your pick is remembered per agent and goes with every message you send from that chat box. Members of a shared agent don't see the picker.

**Set an agent's default.**

1. Open the agent's **⋯ → Settings**. In **Agent settings**, on the **Model & thinking** tab, find **How far it pushes**.
2. Pick a level, or **Not set**. Not set follows the agent's cognitive mode when the mode suggests a level (Ionian and Phrygian suggest Persistent), and is Diligent otherwise.
3. The switch **At Ambitious, add the obvious next step** turns the extra work on or off. Off, Ambitious works like Persistent.

The default applies from the agent's next message, with no restart. It is what scheduled runs, hand-overs, WhatsApp, Telegram and other channels use: a level picked in one chat box never reaches a scheduled run.

**Or ask the agent.** "Be more persistent on this one", "go back to the everyday level", "don't add extra work". The agent changes it with its `drive_level` tool, from any channel: for the rest of the turn, for the chat box, or as its default. Only the agent's owner can; on a member's turn or a public link the tool refuses.

**Which level a turn runs at:** your pick for the turn, else the agent's default, else what its cognitive mode suggests, else Diligent.

**What Persistent and Ambitious add.**

- **More room.** A turn may take up to 6 times its planned steps, 450 at most (Diligent: 4 times, 300 at most; Relaxed: 2 times, 100 at most). An answer that fails its checks is sent back up to 3 times (Diligent 2, Relaxed never).
- **A check before delivering.** After a turn that used tools, one more model call compares the answer with what you asked, and sends it back once when something asked for is missing.
- **The obvious next step** (Ambitious only, on your own turns). Once the answer is done, the agent may do one more thing nobody asked for. It has the tools of a normal turn, commands and scripts included, with the same approvals, and is told not to send, schedule, pay or delete anything you didn't ask for. It takes at most a quarter of the turn's base step budget in tool calls and about 3 minutes, and what it added is listed under the answer as **Also done (not asked for)**. Never on a scheduled run or another automation, never on a shared agent's member turn, and never after an answer that used no tools.
- **Short turns differ too.** Every level except Diligent adds a short paragraph to the agent's prompt, so a one-step answer is quicker at Relaxed and more thorough at Persistent or Ambitious.

**Cost.** Persistent and Ambitious turns are longer and make one more model call after every turn that used tools. Agents in the Ionian or Phrygian mode with **Not set** now run at Persistent; set **How far it pushes** to **Diligent** to keep one as it was. For the deck-wide settings, see [the team checklist](../team-deployment.md#what-093-changes-for-a-team-deck).

**Better answers at Persistent and Ambitious** (0.9.4). Diligent is unchanged. At the two higher levels a turn also goes back once when the reply hedges between two readings of your request (it settles on one), when the answer rests only on search snippets (it opens the sources), or when a data file the turn wrote doesn't parse (`.ics`, JSON, JSON Lines, XML, YAML, TOML), with the file, the line and why. The check before delivering reads a short request such as *"compare them"* against the exchange before it. On the [Taskboard](#the-taskboard), **What happened** shows what the agent's own checks caught on each turn.

## I feel…

How the agent talks with you, from a quick chat to everything it knows. Reasoning effort is how hard the model thinks and [Drive](#drive) is how far the work is pushed; **I feel…** is how the reply reads.

| I feel… | What you get |
|---|---|
| **The usual** | It answers the way it always does. |
| **Chatty** | Like texting a friend. One to three short sentences, no headings, lists or tables. |
| **Curious** | The answer and the why, in plain words, with a comparison from daily life. |
| **Nerdy** | Exact details, numbers and how it works underneath, in the field's own terms. |
| **Miss(ter) Know-It-All** | The smartest answer it has: the reasons, the exceptions, where experts disagree, the usual mistake. Longer, costs more. |

**Pick one.** In the chat box, open **How it runs** and choose **I feel…**. Your pick is remembered per agent, goes with every message you send from that chat box, and shows on the button (*"Sonnet · Chatty"*). It applies from the next reply, also in the middle of a conversation.

**It changes the talk, not the work.** An email to your landlord stays formal at **Chatty**, a list you asked for comes whole, and what failed or needs your decision is still said. When your message asks for another length or tone, that wins.

**Miss(ter) Know-It-All also thinks harder.** With **Reasoning effort** on **Auto**, a model that thinks less than **High** by itself runs at **High**, and the menu says so (*"Auto · High"*). An effort you picked stays as you picked it. No mood lowers the effort.

It covers your own messages from the chat box. Scheduled runs, WhatsApp, Telegram and other channels answer the usual way, and so do an agent's team helpers, whose reports go to the agent. Members of a shared agent don't see the picker.

## Keep on course

New in 0.9.4. Weaker models lose the request in a long chain of tool calls. Two things keep it in front of them.

- **The task anchor**, always on. From a turn's second model call on, the agent's live notes start with your request, what you added to it since, your latest message and the requirements.
- **A course check by Jev**, with a Jev key (**Connections → Jev**). At the start of a turn, every 6 tool steps, after the context is compacted and after 3 failed tool results in a row, Jev rates how far along the work is and whether it still serves your request. Only when it's sure does it add one line telling the agent to refocus, finish or ask you. The status line shows the stage, *"Stage 3 of 5 · producing"*, and each decision is a **Jev** line in the chat's steps, with how sure it was.

**Switch the Jev check** in the agent's **⋯ → Settings**, **Agent settings → Model & thinking → Keep on course → Check progress with Jev**. It is on by default and applies from the agent's next message. Without a Jev key the switch is greyed out: *"Needs a Jev key — Connections → Jev."*

**Basna and Vatra** workers get the run's goal and their own part as their anchor. Their cards show a **Stage n/5** pill, and two off-track checks in a row add **Off track** to it.

## Playbooks

New in 0.9.3. A **playbook** is a known way to get something done on a website: where to go, what to fill in, what to read, where to stop. Captain ships 440 of them in ten categories (439 in 0.9.3). Most **look something up**; some **fill something in**, and those stop before a named last button, which you press yourself.

1. Open **Playbooks** in the kiosk's nav.
2. Type in **What do you want done?**, or pick a category. **Mine** shows the ones you starred.
3. Open a playbook. It says **Looks it up** or **Fills it in for you**, which site it's for and which browser it needs (**Any browser**, **Best in your Chrome** or **Your Chrome, signed in**), and has a short form made from what it needs. **How it goes** lists the steps.
4. Under **Who does it**, pick one of your agents that is up.
5. Press **Run in ‹agent›'s chat**. The chat opens and the request goes to the agent as your message; you follow it there.

- **Add to mine** (the star) keeps a playbook in **My playbooks**. It is the same shelf as in [Captain for Chrome](devices-and-channels.md#captain-for-chrome), where your starred playbooks come first in the chips.
- A playbook that needs your own Chrome says so, and offers **Set up Captain for Chrome** when the extension isn't connected or **Agents can use this browser** is off.
- **Agents** find and run playbooks themselves with the `web_playbook` tool (`find`, `show`, `run`), wherever they have the `browser` tool. Your own [recordings](devices-and-channels.md#recordings-show-it-once-an-agent-does-it-after-that) count as playbooks too.
- While a fill-in playbook runs, the browser tool refuses a click on its stop button for the rest of the turn. It can't catch a click by coordinates or Enter in a field, so read what an agent is about to submit.
- **It asks once, up front** (0.9.4). What only you can give comes in one ask dialog before the page opens; if you decline or don't answer, the page doesn't open. Booking playbooks take your name, email and phone, filled from what the agent already knows, so the dialog asks only for what's missing. Answers the agent can guess wait greyed in their fields: **Tab** takes one and moves on.
- **Every playbook runs in your Chrome** when Captain for Chrome is connected (0.9.4), not only the ones that need it.

## Onboarding

New in 0.8.4: **⋯ → Onboarding** gets an agent ready for the job, on one page with five tabs: **Overview**, **Lessons**, **Practice**, **Materials** and **Exams**. Tick *Set up its way of working next* when you create an agent to start there.

**Way of working: your material goes in.**

- Up to 500 documents in one go (0.9.5; 12 before, and 100 in [Studio](creators-and-studio.md)), from **This computer**, **Shared folders** (a file, a subfolder or a whole folder) or the **File library**. PDF, Word, Excel, PowerPoint, CSV, Markdown, text and HTML, up to 3,000 PDF pages each. Say how the agent should use each one, and add instructions of your own.
- **A knowledge base that costs no tokens.** Every document reaches the agent whole: an overview, parts under 200 KB and a map of its sections. Semantic memory indexes `knowledge/` first, and the `knowledge` tool searches and reads it. Install `captain-claw[pdf]` for PDFs with headings and tables.
- **How much to read.** Quick (60k tokens), Standard (250k), Deep (1M) or, since 0.9.5, **All of it**, with no ceiling. Material over the budget is read by its most instructive sections, chosen without a model and pulled towards an optional **Focus on**. What isn't read is still searchable.
- **Read in the background, by the agent's own model, with thinking off.** Closing the dialog or restarting Flight Deck doesn't stop it, and the bell says when it's ready. Steps stay small, and rate limits are waited out. **Pause between parts** (0.9.5: None, or 1 to 20 seconds; 5 unless you pick) is for a provider that limits tokens per minute.
- **You review it**: rules, what to ask about first, skills, facts, templates and a glossary, each with its source. Since 0.9.5 everything the read finds is kept; only skills stop, at 256 for an agent.
- **Spreadsheets become tables**: one datastore table per sheet, with no model involved.
- **Read the rest later**: each document tracks which sections were read, and only the unread part costs tokens.
- **Add to it or replace it**, on new and existing agents. Learned facts and the agent's own files stay either way. "Put this in your knowledge" keeps a file from chat.
- **Start over** (0.9.5): **Materials → Reset…** removes what its setups gave the agent. Tick **Also what it was taught** and **Also its exams** to remove those too, then press **Reset knowledge**. It can't be undone. What an admin taught it, its conversations and its memory stay.
- **One set of documents for several agents** (0.9.5): make a [knowledge base](knowledge-bases.md) and attach it in **Materials**, in place of adding the same files to each agent.

**Lessons.** A setup's rules, ask-first items and facts are the agent's lessons, each with its source and who taught it. *Always in mind* stays in the instructions; *When it matters* reaches the agent with the messages it bears on, picked by words and by meaning, at most 6 items and 1,800 characters a turn. Add, reword or remove them here, or use **Save as a lesson** on a chat message.

**Exams.** Quick (10 questions), Standard (25), Deep (60) or Marathon (120), on all documents or the ones you tick. Flight Deck writes the questions, asks them through the agent's real chat on a private lane that keeps nothing, and grades every answer point by point. A wrong answer says why: it didn't look, looked in the wrong place, found it and got it wrong, or made things up. **Teach it this** makes it a lesson, **Read the parts it missed** queues those documents, and asking again shows better or worse.

**Exams in a loop** (0.9.5). The agent sits one exam after another and is taught in between, with nobody watching:

1. Pick **How many exams** (2, 5, 10, 20 or 50) and **Questions in each** (up to 120).
2. **Teach it what it gets wrong** turns every answer that isn't right into a lesson after each exam.
3. **Then ask again**: **Don't**, **What it was taught** or **Every question**. It shows whether the teaching stuck.
4. **Stop early** ends the loop when an exam scores 80, 90, 95 or 100%.

The form says about how many tokens and how long it will take; every question costs model calls. You can close the dialog: the loop goes on, and the bell says when it ends. If Flight Deck restarts, the loop stops where it was, and **Continue** goes on from there.

**Progress over all exams** charts them: **Accuracy**, **Loss** or **Perplexity**, **Why answers went wrong** and **Did the teaching stick?**. New questions are charted apart from the ones asked again, so knowing isn't mistaken for remembering. The last 40 exams are kept whole.

On a deck with accounts, teaching has a daily token allowance of its own for everyone who isn't an admin; see [Running a deck for a team](#running-a-deck-for-a-team).

**Practice.** Give it a real task, or take one of three suggested from its documents. Nothing is sent or kept. **Good**, or **Fix it**: the correction becomes a lesson and it tries again.

**For a team.** What an admin teaches a user's agent is its base, which the user adds to but can't change. On a shared agent, a member's *Suggest as a lesson* waits for the owner. **Pass it on** packages an onboarded agent's documents, tables, lessons, skills and exam questions as a new archetype.

**Materials** browses it all: a read meter per document, sections as a tree marked read or searchable only, a reader and search. **Instructions, insights & skills** (⋯) shows what the agent has learned as cards to search, teach, correct or forget, and its skills to read, switch and correct.

## The Taskboard

New in 0.8.4: everything your agents were asked and sent, on every channel, in lanes: **Needs me**, **Waiting on others**, **Agents working**, **Done** and **All**. Open it from **Tasks** in the kiosk, **⋯ → Tasks** on an agent or **Settings → Taskboard**. Every user has their own board: a member's tasks go to that member, and owners and admins never see them.

- **What's on it**: every agent turn, scheduled jobs, Autonomous Work proposals, follow-ups, held Gmail auto-replies and sends, linked systems, agents' to-do lists, and the last 30 days of each agent's chats, marked as history and never acted on.
- **Your own inboxes** (Telegram inbox, WhatsApp Web, Gmail) are off until you consent, kept 30 days, and deleted when switched off.
- **It reads the work.** The agent's own model writes the title, the ask, the result and who's involved; Jev decides whether it's a task, who owes the next move and whether it's done; without Jev, rules decide. **Why is this here?** shows every decision.
- **Keys like Gmail's**: `j`/`k`, `x` pick, `e` Done, `b` Snooze, `r` next step, `m` Next move, `f` Open bigger, `/` search, `g` then a lane, `?` for the list. Nothing approves a next step by key.
- **A reply brings the same task back** to Needs me, marked *New reply*, with its history. Your corrections stick against later sweeps, with Undo.
- **Open bigger** shows one task over the board, and a task with a Gmail thread shows the whole email, fetched with your token when you open it and kept nowhere.
- **Next steps wait for you.** With Jev, the agent's model drafts a reply, a reminder or a question as a proposal you edit, approve or reject. Email only ever becomes a draft, and recipients come only from verified parties.
- **Hand it to an agent**: Next move → *The agent…*, say what to do, **Hand over**. It runs as your own request, and your Email sending switch still applies.
- **Several at once** (0.8.5): tick tasks (or `x`, Shift+click for a run, `*` then `a` for all shown), then **Done**, **Snooze**, **Next move**, **Not a task**, **Reopen** or **Got it**, with Undo for the lot. **Hand to agent** takes one instruction for all ("thank them and politely decline"): the tasks leave Needs me, and the agent works through them one at a time, each with its own details. A line over the board says how far it has got, and **Stop the rest** sends what still waits back to you. A task you closed or moved on before its turn is passed over and says why, and a run a deck restart cut isn't sent again. Nothing approves a next step in bulk.
- **Then it checks**: the reply is compared with the tool-call register, and with Gmail and Google Calendar read with your token, and Jev compares your words with the record. **What the agent did** shows the verdict; in doubt, the task stays open and yours.
- **Merge, unmerge and split** with Undo, and export as CSV or JSONL. `?taskboard=<id>` links open a task.

<p align="center">
  <img src="../screenshots/taskboard-batch-0.8.5.webp" width="100%" alt="The Taskboard handing over four tasks: the four titles, an agent picked, one instruction for all of them, and Hand over 4">
</p>

Plan and known gaps: [docs/taskboard-plan.md](../taskboard-plan.md). `FD_TASKBOARD_DISABLED=true` stops the sweep and triage; `CLAW_TURN_REGISTER=off` stops an agent reporting its turns.

## The Line

New in 0.8.6: one timeline per person for everything the deck and your agents did on their own. **Line** in the full layout's navigation, a Line row above the agents in the kiosk, and a button next to the bell on a phone.

- **What's on it**: scheduled tasks' results, Autonomous Work's actions, Taskboard hand-overs, plan steps, coding sessions, Basna, Vatra and Bat runs that answered on another channel, proposals and questions waiting for you, nudges, payments to look at and fleet changes. Failures need you; a skipped scheduled run isn't posted. Kept 30 days, never while something still waits.
- **The bell is what needs you**, waiting items on top; *Nothing waits for you* links to the Line. Shares, sends, accepted invites and successful runs live on the Line only.
- **Reading it**: day groups, real headlines, an unread dot, **Failed**, **Needs you** and **Approve?** pills and a filter strip. The open item sits beside the list (from 720 px) with Markdown rendered and **Approve** / **Reject** in a card. A hand-over, its answer and everything about one Taskboard task are one **thread**. A fullscreen button gives it the window.
- **One composer**: pick any of your agents and ask, or hand it the open item with *Look into it*, *Draft a reply* or *What should I do?*, or **Hand to agent** on any item. A sleeping agent is woken; the answer lands on the Line and opens by itself, or "couldn't answer" after 5 minutes. Only your words are the request; the item is quoted as information, and the agent writes email only when you ask.
- **Channels** (on the Line, or **Connections → Notifications**): WhatsApp and Telegram each at **Everything**, **Needs you** (waiting items, failures, nudges) or **Off**, and one agent's chat at its own level, as a note that never starts a turn and doesn't wake a sleeping agent. Nothing rings twice; quiet hours let only nudges reach phones.
- **Daily summary**: a scheduled task, *Summary of your Line*, at the time you pick, on the Line's agent, to its chat and Telegram or email if ticked.
- **Agents read it**: the read-only `line` tool (`news`, `recent`, `search`, `read`), and on your own turns a one-line count of what's new, numbers only. Never on a shared agent's member turns.
- Agents no longer get "[Flight Deck] Agent X has joined the fleet" in the middle of their work; fleet changes go to the owner's Line.

Design and known gaps: [docs/autonomous-line-plan.md](../autonomous-line-plan.md).

## Custom tools

New in 0.9.0, off by default: **Python tools of your own**, built by [Crew](#crew)'s coding agents and run by Flight Deck for your agents. An admin turns them on in **Admin console → Settings → Custom tools**; then **Custom tools** is under **Multi-Agent** in the full layout and in the kiosk's **Settings** menu, with the tabs **Mine**, **Shared with me**, **Everybody** and, for admins, **Approvals**.

- **Making one** (people approved for Crew): **New tool** → **Name**, **Title** and **What it should do** → **Check it**. Your own model returns a fuller spec with a reason for each change and an **Already there?** warning when agents can do it already. Keep **Checked** or **Yours**, pick a coding agent, **Build it**. The worker writes the tool, its tests and its examples in the tool's own git repository; when you approve the merge, Flight Deck publishes it in the background, and it goes live only if the tests and every example pass. Otherwise the old version stays live, and the last three versions can be made live again under **Versions**.
- **Agents use them** through the `custom_tools` tool (`list`, `describe`, `run`, and `build`, `improve`, `propose`). Flight Deck runs every call, never the agent: one process per call, JSON in and out, as the person whose turn it is, with that person's secrets (**Your secrets for it**) and files, and nothing else from the deck. Calls are limited to 60 seconds (300 at most) and 1 GB of memory by default, and land in the agent's tool-call register.
- **Agents suggest tools.** After a long turn of repeated, mechanical work, the agent's own model may draft one; it waits in **Your agents suggest** at the top of **Mine**, and nothing is built until you click **Build it** (`tool_proposals` in `config.yaml`: 4 a day at most).
- **Offer it**: to **People…** or to **Everybody on this deck** (which waits for an admin's approval unless turned off). An offer runs for nobody until they click **Add**, which is their consent to what the tool says it needs. Others can run it and give it their own secrets, but never change it or see its code, versions or logs; when a new version asks for more, everyone who added it gets a bell.
- **A tool can ask** the agent that ran it to use its tools (declared in `tool.json` under `uses`, each with a reason; sending mail or messages only when the tool's owner runs it; never code, money or changes to the agent), run your other custom tools (3 levels deep at most), and ask the person running it a question in Flight Deck. **Try it** on the page has **Run as** for tools that call an agent.
- **The sandbox.** On Linux 5.13 or later each run is held in a Landlock sandbox: it reads only its own version and the system folders, writes only to the call's folder, has no TCP unless `tool.json` says `"network": true`, and can't signal anything outside. **macOS, Windows and the stock Raspberry Pi 5 kernel have no Landlock**, so tools there run as Flight Deck's own user and can reach what it can; the admin card says which this host is. **Run tools only in the sandbox** stops every tool on a host without one. Installing a tool's own packages at publish time runs outside the sandbox.

Needs `git` on the host (`uv` is optional). Tools live in `<FD data dir>/external_tools/`, so add it to backups. Design and what's still open: [docs/external-tools-plan.md](../external-tools-plan.md).

**Questions in Flight Deck.** The same dialog serves the new `ask_user` tool: an agent asks the person its turn is for one question (text, one choice, several, yes/no) or a short form, in every Flight Deck tab they have open, and waits 10 minutes by default (up to an hour). The bell says *‹agent› asks you something*; **Send** or **Don't answer**, and either way the agent says what it assumed. Automatic turns (schedules, flows, other agents, Autonomous Work, the Taskboard, the API, agent links, exams) have nobody to ask, and turns from Telegram, WhatsApp, glasses, devices or public links ask in their reply instead. The dialog always says never to type a password or key there. Since 0.9.4 a question can carry a suggested answer, greyed in the field with where it came from under it (*Suggested — your profile*): **Tab** takes it and moves to the next question, so a form the agent could fill is Tab, Tab, Enter. A suggestion you don't take is never sent, and a secret field never gets one. Number fields keep to their range, and scrolling over one no longer changes it.

## Agents as colleagues

New in 0.9.0: an agent can hand a piece of work to another of your agents and carry on with the answer. The `colleagues` tool has `list` (who is on the team), `hand_over` and `handed` (what it handed out and how far each one is).

- **A hand-over is its own Taskboard task**, under **Between your agents**, linked to the task the agent was on. The colleague's answer goes back to the agent that asked, in that task's session, and the work carries on; with no board task, it comes to its chat.
- **Authority never grows**: the turn's mail permissions travel with the work, read by code, not by the model, and the right to send a Gmail reply never passes on.
- **Limits**: no handing to itself or back along the chain, at most 4 agents in a chain, 60 hand-overs per owner a day, the owner's token allowance, and **Colleagues it may hand work to** in each agent's **⋯ → Identity & email**.
- **Identity & email** also gives an agent a role, its own inbox and the names it answers to, so email meant for it becomes its task; see [Agents in your inbox](devices-and-channels.md#agents-in-your-inbox).

**Files come back with the answer** (0.9.5). When an agent asks another of your agents and the answer names files it made, Flight Deck brings them along: up to 5 files, 25 MB each, saved with the asking agent. Only between your own agents. If an answer names a file that isn't there, Flight Deck says so under it. For more or bigger files, use a shared folder; the `vfs` tool can now `copy` a file there.

Only on the owner's own turns under Flight Deck. Design: [docs/agent-colleagues-plan.md](../agent-colleagues-plan.md).

## Agent families

New in 0.9.2: an agent made by another agent sits under it as its **child**, and agents with the same parent are **siblings**. Run workers (Bat, Vatra, Basna, Council, Code) are never moved into a family, and no longer show as your own agents in the agent column, on Today or on the Agents page.

- **The tree.** In the kiosk's agent column, children sit indented under their parent, and the arrow beside a parent folds them. To move an agent, use its **⋯ → Put under** (**None — one of your own** takes it back to the top), or hold it over another agent's row for half a second and let go. **Undo** shows for 8 seconds after a move. A family goes 3 levels deep at most, with up to 12 agents under one parent, and no loops. The Agents page shows family cards.
- **Workers in one line.** While a parent's runs are working, it shows "Working · 3 workers" under it instead of a row per worker. For a [First Mate](#first-mate) factory the line is "<factory> · Working · 3 workers".
- **Removing or powering off a parent** asks what happens to the agents under it. Remove: keep them (they move up a level, the default) or remove them too, with everything they keep. Power off: just the parent, or the parent and the ones under it.
- **⋯ → Info → Family** shows where an agent sits, who made it and what for, the agents under it and its history. It opens for an agent that's off too. A clone sits under its source's parent.
- **They know each other.** Each agent knows its parent, siblings and children, and a message from another agent says who is talking ("From X, your parent"). The `flight_deck` tool has three new actions: `report` sends the parent a report, and `ask` or `task` reach the `parent`, the `children`, the `siblings`, the whole `family`, an agent group (`group:<name>`) or one agent by name, up to 12 at once. The answers come back together. Groups need a deck with sign-in.

## Agent files: export, import and backups

New in 0.9.0: any process agent you own fits in one `.captain` file, to restore later, move to another deck or hand to someone else. In the kiosk: the agent's **⋯ → Back up / export** (in the *Its place* row) and **New agent → From a file**.

- **What goes in**: **Template** (who it is and what it was taught, for a fresh copy someone else starts from), **Trained** (and what it learned since, without its conversations and files) or **Full backup** (everything: conversations and files too), with an **Includes** list to fine-tune. Before a Template or Trained file leaves, **What it learned — look it over**: insights that are usually about you or your clients (preferences, feedback, projects, deadlines, people) start unticked, and **People it knows** is a separate tick.
- **Never in the file**: its `.env`, keys and tokens, connections, logs and your own profile. Connections travel by name only, and the import lists the ones to set up again with **Open Connections**. A **Full backup** can carry its keys with **Include its keys, sealed with a passphrase**; Flight Deck doesn't keep the passphrase.
- **Bringing one in**: the dialog shows what the file holds, who made it and when, and whether it is **Signed by this deck**, by a deck you trust, or unsigned, before anything is made. Make **A new agent** on **Its own model** or **One of your models**, or pour it **Into** an existing agent: **Add to what it has** (what it knows stays; the file only adds what it hasn't got) or **Replace it** (memory, files, conversations and tasks; its model and keys stay). A backup is taken first, kept a week, with **Undo**. Scheduled tasks always arrive switched off, and since 0.9.4 so do the jobs the agent set up for itself, so a copy doesn't fire its source's jobs; restoring a backup or undoing an import leaves them paused too.
- **Packages and updates**: name a Template or Trained export under **Updates later** ("Bookkeeper for Acme") and each export becomes its next version. Bringing in a newer one offers **Update to version N**: the old version's items are swapped for the new ones, and what the agent learned since, or what was changed there, stays. A package's onboarding becomes the agent's base, which the person adds to but can't change.
- **Scheduled backups**: kiosk **Settings → Agent backups** → **Back up my agents automatically**, every day or week from an hour you pick, keeping 1–60 per agent (7 by default), for all agents or chosen ones, with an optional copy into a folder of your files (those copies aren't pruned). **Backups kept** downloads, deletes or **Restore it**s any of them. Scheduled backups are full and never carry keys.
- **An admin acting for someone** (0.9.4) can't take their data out: an export gives only a **Template**, and the person's backups and the look-over of what their agent learned are refused.
- **Signed files**: every deck signs its bundles with its own key, and a file changed after signing is refused. **Agent backups** shows this deck's fingerprint to give to whoever imports your agents; admins list **Decks this one trusts** under **Admin console → Settings → Agent files** and can switch on **Only take files signed by this deck or a trusted one**.

Files go up to 2 GB (`FD_AGENT_BUNDLE_MAX_MB`); Docker agents can't be exported yet, and the dialogs are in the kiosk only. Design: [docs/agent-export-plan.md](../agent-export-plan.md).

## Course

New in 0.9.0: the goals your agents' work is for. **Course** is under **Workspace** in the full layout's sidebar and under **Settings → You** in the kiosk.

- **Three levels**: **The deck** (set by an admin, read by everyone), **You** and **Your agents** (one agent's own), each goal **Strategic**, **Long-term**, **Medium-term** or **Short-term**, with *Done when*, an optional metric and target, and a parent goal at its own level or a wider one, so they form a tree.
- **Agents work with them in mind**: every agent working for you gets the live goals in its prompt (**What your agents receive** previews it) and uses them to decide what matters next. A goal is never permission to do anything.
- **Suggestions wait for you**: agents (with the new `course` tool and their self-reflection) and Flight Deck can suggest a goal or a change; it waits on your Line (*Put this goal on the course?* → **Accept**, **Edit on Course**, **Decline**) and under **Waiting for you** on the page. **Let my agents add their own short-term goals without asking** is the one exception. Only a person marks a goal done.
- **Wired into the deck**: tasks, plans, projects, scheduled tasks and Swarm runs can be marked **Serves a goal**; the Taskboard sorts by **Serves your course**; Autonomous Work ranks work that serves a goal higher (never with more rights); Forge's review offers **Add this team's goal to your Course**. Goals nothing has moved show under **Off course**, and a goal that misses its review leaves the agents' prompts until someone says it's still on course.
- **Admins** set the horizons per level, caps, suggestion limits and the weekly progress estimate, conflict check and stalled-goal suggestions on **Admin console → Settings → Course: horizons, limits, suggestions and checks**.

Design: [docs/course-plan.md](../course-plan.md).

## Your own AI keys and Profile

**Your own AI keys** (0.8.4, Settings): add Anthropic, OpenAI, Google Gemini, OpenRouter or xAI keys, each checked with the provider and sealed at rest. While it's on, your tier set runs on them with **no daily limits**, and existing agents follow. An admin can turn it off for the deck.

**Profile** (0.8.4, Settings) is **Personal · Deck-wide · Password**. **Fill it in for me** reads your documents and links, looks you and your company up on the web, and drafts *About me*, *My company* and *My standing preferences* on the team's model. Nothing reaches your agents until you **Use** a draft and **Save**.

## Activity and audit

New in 0.8.3: the **tool-call register** records every tool call every agent on the deck makes — the agent, the time, the tool, its parameters with secrets masked, what started it, and how it ended (`ok`, `error`, `blocked`, `timeout`, `aborted`, `interrupted`). Calls are recorded before the safety checks, so refused calls show up too.

- **Activity** — in the kiosk's Settings and on each agent's **⋯**: your own agents' calls.
- **Admin console → Audit** — every call on the deck, an integrity check of the chain, and the retention (90 days by default, 7 to 3,650).
- CSV and JSON-lines export.
- **Tamper-evident**: rows are append-only and HMAC-chained, and gaps show. Someone with access to the host *and* the deck's key could still rebuild the chain, and tools a model provider runs on its own side aren't recorded.
- A shared agent's owner sees members' calls without their parameters or errors.
- Agents read their own record with the `activity` tool; see [Inside an agent](agents.md).

## Running a deck for a team

- **Admin console** (0.8.1) — `<deck>/console/<page>`: an overview with a setup checklist, model tier sets and team keys, archetypes, deck-wide connections, users with invitations and the waitlist, usage and daily plan limits, branding and sign-up settings. Admins start there.
- **Multi-user Auth & teams** — JWT authentication, admin dashboard, rate limiting, and quotas; owner-scoped routes, per-user Google/Microsoft, team tier sets, shared agents, and a kiosk mode (0.8.0); invitations by email, a waitlist, password changes, branding and daily plan limits per user (0.8.1).
- **Connections** — One tab per service: Google, Microsoft, ChatGPT, Antigravity, MCP Servers, A2A agents, WhatsApp, Telegram, Browser, Deep memory, Jev — each person connects their own accounts, and an agent only ever gets its owner's token. **Browser** (0.8.8) has the [Captain for Chrome](devices-and-channels.md#captain-for-chrome) extension, [Captain for Mac](devices-and-channels.md#captain-for-mac) and [Captain for Windows](devices-and-channels.md#captain-for-windows) ([how to get them](devices-and-channels.md#getting-captain-for-mac-and-captain-for-windows)), and lists the browsers, Macs and PCs connected to you. *Agent access for Claude (MCP)* issues the personal access tokens the HUD and the devices use too.
- **A2A agents** (0.9.5) — **Connections → A2A agents** adds agents that other people run, for your own agents to ask, and your agents can be asked the same way. See [A2A](botport-and-mcp.md#a2a--agents-on-other-systems).
- **MCP Connections** — Add Model Context Protocol servers (HTTP or stdio) once and every entitled agent in the fleet picks up their tools — no per-agent config. Phase 2 adds stdio transport for `npx`/`uvx`-shipped servers, per-agent allowlists, hot tool-list reload over SSE, and streaming tool calls.
- **Activity** (0.9.0) — **Console → Activity** (`/console/activity`): who is using the deck, who has gone quiet, who never started, and whether you've written to them. A bar per day for what each person typed on any channel (their agents' own work shows faint and never counts), **Write** from your own Gmail or Outlook (*Message* or *Ask for feedback*), and **Mark as written** for a call, WhatsApp or a chat in person. With Gmail read access it shows your mail with each person too: dates and subjects only, kept 10 minutes in memory.
- **Users page** (0.8.5) — last login with sorting, tokens used this month and all time, and **Ask for feedback**, an editable email from your own Gmail or Outlook.
- **Branding** — the deck's name and logo on the sign-in page and, since 0.8.3, in the browser tab.
- **Sign-up** (0.9.5) — **Console → Settings → Sign-up → Anyone can sign up** opens the deck to new accounts without a restart. Off by default. It comes with limits: 100 new accounts a day, no throwaway addresses, domains you name, and **Confirm the email first**. The details are in [docs/team-deployment.md](../team-deployment.md#what-095-changes-for-a-team-deck).
- **Training allowance** (0.9.5) — reading documents, exams and practice count against **Training AI tokens a day**, apart from the chat allowance: 2 million on the free plan, 10 million on premium, no limit on enterprise. Change it under **Usage & limits**. Admins have no limit.
- **Agents that use too much memory** (0.9.5) — **Console → Settings → Agents → Restart agents that use too much memory**, on by default. An agent whose memory, with the browser and programs it started, climbs past the limit is restarted, and its owner gets a note in the bell and in the agent's chat. The limit is a quarter of the server's memory, 1 GB at least; or pick 1 to 32 GB, or turn it off. After three restarts in an hour the agent stays off until its owner starts it. Docker agents are left alone.
- **Model relay** (0.9.5) — **Console → Settings → Agents → Model relay**, off by default. The deck's agents send their model calls through one shared LiteLLM instead of each loading its own, about 150 MB less memory per agent. Agents follow the switch when they restart. Not for Docker agents or the desktop app.
- **Admin fixes** (0.9.0) — a deck without sign-in (the desktop app's) applies its console Settings (branding, deck name, Docker); **Make it a company archetype** (since 0.9.4 it keeps an onboarded agent's documents, lessons, skills and exam); Plan limits shows only the limits the deck enforces, and limit messages say to ask the admin; **deleting a user stops and removes their agents, folders and chats**; an empty deck asks for **Create the admin account**; waitlist approvals can go **into kiosk mode**; **Recent activity** reads as sentences with people's names, and **Reset today** is recorded.
- **Confinement** (0.8.4) — with sign-in on, agents stay in their own files, non-admins' agents don't run code or drive the host, hosted apps and host folders are admin-only, and team keys are masked for non-admins and go only to the team's endpoints. See the [checklist](../team-deployment.md#what-the-launch-hardening-changed-08x).

The step-by-step checklist is [docs/team-deployment.md](../team-deployment.md).

## Shared agents

One agent, many people on the deck: each chats with it in their own chat, and the agent keeps what each of them does apart. It needs `FD_AGENT_SHARING=1` on the deck.

- **Share it from the kiosk** (0.9.4). On your own agent, **⋯ → Share…** (in the **Who it is** row) opens **Share**: **Add people** (search by name or email), each with **Can chat**, and **Revoke**. Before 0.9.4 sharing lived only in the classic layout. **⋯ → Shared context…** (**Share with this agent’s people**) adds what the agent knows on everyone's turns: **My profile (about me, company)**, **Folders (read-only)** and **My deep memory**.
- **Everyone on this deck** (0.9.4), one switch in **Share**, gives the agent to every account, and to every account made later. Turning it off removes only the people the switch added; people you added yourself keep it.
- **Everything a member does stays private** (0.9.4). A member opens only the files saved in their own chats or uploaded by them. Their data tables, context packs, insights, playbooks and topics are theirs and yours, the owner's. They read your tables and what the agent learned from you, but can't change them, and a process agent's `knowledge/` folder is read-only to them. Another member's item reads as "not found", so two members can each keep a table called "contacts". You open everything; the agent's own tools leave members' learnings out of your turns unless asked.
- **Room for members' tables.** Members' tables are counted apart from yours: 1,000 for all members together, 10 per member at most (`datastore.max_member_tables`).
- **Not on a member's turn**: [Team up](#team-up), the Drive picker and the obvious next step at Ambitious.
- **Apps.** You can make small web apps for the people an agent is shared with; see [Apps](public-agents.md#apps).

Account creation and password checks no longer stall the deck when many people sign up or sign in at once, so an agent shared with everyone holds up on a large deck.

## Public agents

New in 0.9.4. An admin can give one of their agents, and since 0.9.5 a [creator](creators-and-studio.md) one of theirs, a page of its own, such as `https://deck.example.com/a/front-desk`, for people who have no account on the deck: they open it with a code you give them, or with no code at all, and chat with the agent in a chat of their own. Off until the deck sets `FD_PUBLIC_AGENTS=1` and `FD_AGENT_SHARING=1`, with sign-in on and HTTPS. The **Public console** shows what visitors did; **Console → Public agents** lists every public agent on the deck. Everything about it is in [Public agents](public-agents.md).

**Creators** (0.9.5) are people on the deck who aren't admins and may publish agents. It's off until an admin chooses **Everyone** or **Selected users** under **Console → Settings → Creators**. They work in **Studio** (`/studio`), a simpler app with only their agents, their pages and their usage. See [Creators and Studio](creators-and-studio.md).

## Serving decks

New in 0.9.4. A **serving deck** serves one closed agent to many outside users through another system, such as a portal or a chat app. Each user gets a closed copy of the agent in its own process, made from a read-only template, with a private home for their conversations, memory, files and accounts. On Linux 6.7 or later each process runs in a sandbox.

It's a deployment of its own: `FD_SERVING=1`, with sign-in on. A serving deck has no kiosk and no full Flight Deck, only the Admin console, whose **Served agents** group has **Releases** (signed `.captain` versions: **Install a release**, **Make current**, **Roll back to this**) and **Lessons** (users' corrections, which become lessons for everyone only once the agent's manager approves them), beside **Users** and **Usage & limits**. Schedules, Bat, First Mate, Crew and the other background features are off, and the outside system talks to it through agent links (`/link/users`). Set one up with [docs/serving-closed-agents-plan.md](../serving-closed-agents-plan.md); its §8 is the checklist before real users.

## Updating the deck

New in 0.8.5: **Console → Updates → Check now**, then **Update now**, on a deck running from a git checkout. It follows the branch it's on, so a fork follows the fork, and it only moves forward, to the commit you saw.

1. **Test start.** The new commit runs from a temp folder on a spare port, with an empty data folder and none of the deck's keys. If that fails, nothing has been touched.
2. **Warning.** Everyone signed in gets a toast, then one they can't close, counting down as long as you pick: **Restart now** (10 seconds), 2, 5 or 10 minutes.
3. **Stop the agents.** Mid-turn ones can be waited for, up to 5 more minutes. Crew's workers keep going.
4. **Pull**, with any new packages already installed.
5. **Restart in place**: the same process, command line and tmux pane.
6. **Check.** If it doesn't come up, the old commit goes back and the deck starts on that, by itself.

Every admin gets an email saying how it went. **Automatically** is **Off** by default, or **Tell me**, or **Install by itself**, where whatever is merged to the branch goes live once it passes the test start. An admin's agent can ask with `crew action=update_deck`, which puts an Approve in the bell. A desktop build or a container has no checkout, so it's updated the way it was installed. See [USAGE.md](../../USAGE.md#updating-the-deck--new-in-085).

## Idle agents sleep

New in 0.8.3, off by default. **Admin console → Settings → Agents → Put idle agents to sleep** stops agents that have been idle for a while (10 minutes to a week) to free memory.

- A sleeping agent wakes **five minutes before** its scheduled tasks and cron jobs, and **when something needs it**: a chat, a channel message, a device, a link, a member, another agent, a Flow or an auto-reply.
- The kiosk shows *Asleep*, process cards an `asleep` badge, and the Processes page counts sleeping agents apart.
- Never put to sleep: run workers, Iskra beings, agents with a Telegram, Slack or Discord bot of their own, an agent with a run in flight, and Docker agents.
- `FD_AGENT_IDLE_STOP_S` (seconds) overrides the admin setting.

**Scheduled tasks on an agent that's off** (0.9.0): a sleeping agent is woken as before, one that crashed is started and stays on, and one its owner switched off is started about five minutes before the run and switched off again after, when nothing else needs it. A choice you make meanwhile wins.

**Scheduled tasks pause for people who are away** (0.9.2, on by default on a deck with accounts). When someone hasn't signed in or written to their agents for 7 days, their scheduled tasks and the jobs their agents set up for themselves are paused. Nothing is deleted. Their Line gets one item, "Scheduled tasks paused (N)", and they resume each task under Scheduled tasks. Since 0.9.3 a task waits the longer of that setting or twice its own period, so a weekly task isn't paused after one week away. Admins change the days (3 to 90) or turn it off under **Admin console → Settings → Agents → Pause scheduled tasks for people who are away**. Since 0.9.2 an admin's Scheduled tasks window lists only their own tasks and the deck's own, not everyone's.
