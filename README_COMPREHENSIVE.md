# Captain

> **This is the comprehensive README**, with every feature and release in detail. New to Captain? Start with the **[main README](README.md)**.

### Command a fleet of AI agents — on every deck, every desk, every wrist

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENCE)
[![Version](https://img.shields.io/badge/version-0.9.5-purple)](release-notes/RELEASE_NOTES_0.9.5.md)
[![Interface](https://img.shields.io/badge/interface-terminal%20%7C%20web%20UI%20%7C%20desktop-black)](docs/guide/getting-started.md)
[![Models](https://img.shields.io/badge/models-OpenAI%20%7C%20Claude%20%7C%20Gemini%20%7C%20DeepSeek%20%7C%20Ollama%20%7C%20OpenRouter-orange)](docs/guide/agents.md#multi-model-support)

<p align="center">
  <a href="docs/guide/whats-new.md#whats-new-in-082"><img src="docs/screenshots/hero-0.8.2.webp" width="100%" alt="Captain 0.8.2: the BotPort hub's live network map, the kiosk's Share on network dialog on a phone, a StopWatch speaking an answer and a PaperColor e-paper dashboard"></a>
</p>

> Most AI tools give you one agent in a chat box. Captain **Flight Deck** is a multi-agent command center: spawn specialist teams, run **seven orchestration modes**, ship software with **Code** (plan → build → independent review), and compose deterministic **Flows**. Self-hosted, MIT licensed, and it works with every major LLM provider, or 100% local with Ollama. Since **0.8.2** your Flight Decks **work together**: a planner on your VPS asks a researcher on the Raspberry Pi at home, and you watch the request cross a live map. Your team works from a **kiosk**; you can just talk to a **watch**. Since **0.8.4** you can **teach an agent your work and test it**, and see every task on one **Taskboard**. Since **0.8.5** your agents run **Claude Code, Codex, OpenCode, Crush and Pi as their crew**, and you can **say what you need and get a whole team**, with its schedules and its software. Since **0.8.6** everything they do on their own is on **one Line**, **Captain Swarm** makes them measurably better at your real work, and **Captain** for your desktop is a 75 MB download that updates itself. Since **0.8.8** they see what you see: **Captain for Chrome** sends the page you're on, and **Captain for Mac** sends what's on your screen from any app. Since **0.9.1** your private data stays yours: **anonymization** turns names, companies and numbers into tokens before a model sees them and puts them back when the answer comes home, and **data rooms** let Claude read a whole deal's files without learning who is in them. Since **0.9.2** they finish what they start: **First Mate** runs standing jobs on charters you approve, checked on every run, and your agents **search and read the web in your own Chrome**, signed in as you on LinkedIn and X. Since **0.9.3** you set how far they push: **Drive** runs from the first complete answer to an agent that checks itself and adds the obvious next step, and **web playbooks** give them 439 known ways through a website. Since **0.9.4** they **have visitors**: make an agent public and people with no account on your deck get a page of its own to ask it, with codes you hand out, their own files, memory and reminders, and a console where you see what they asked. Since **0.9.5** they **share what they know**: a **knowledge base** is read once and searched by every agent you attach it to, and with Captain for Mac or Windows an agent **works the apps on your own computer** while you watch.

**[🌐 Website](https://captain-claw.com)** · **[🚀 Live Demo](https://cohort001.captain-claw.com/)** · **[📖 Docs](https://captain-claw.com/docs)** · **[▶️ YouTube](https://www.youtube.com/@captain--ai-agents)** · **[📦 PyPI](https://pypi.org/project/captain-claw/)** · **[🧭 Guides](docs/guide/README.md)** · **[📝 What's new](docs/guide/whats-new.md)**

**New in 0.9.5 — Chartroom:** **knowledge bases** read once and searched by many agents, shared with people and in groups; **agents that use your computer**, with Captain for Mac and the new Captain for Windows; **creators**, who publish agents from an app of their own; public pages as a chat bubble on your website and a Telegram bot; agents that ask agents on other systems over **A2A**; exams in a row that teach what went wrong; and a **security fix for stand-alone servers and Docker**. **[Release notes](release-notes/RELEASE_NOTES_0.9.5.md)** · **0.9.4 — Gangway:** **public agents** with a page of their own for your customers, clients or a class, access codes or anyone with the link, a **Public console** of what visitors asked, apps you make for them, and their own AI assistants talking to the page over MCP; **Team up**, an agent that splits a task among helpers that are copies of itself; members of a shared agent who keep everything private; serving decks with one closed agent per outside user. **[Release notes](release-notes/RELEASE_NOTES_0.9.4.md)** · **0.9.3 — Headway:** **Drive** sets how far an agent pushes, from the first complete answer to one that checks itself and adds the obvious next step; **439 web playbooks** with a store in Captain and in Captain for Chrome; Excel files as tables with a filter on every column; questions from MCP servers as cards; and a **security fix every deck needs**. **[Release notes](release-notes/RELEASE_NOTES_0.9.3.md)** · **0.9.2 — Landfall:** **First Mate** runs standing jobs for you on charters you approve, within a weekly token budget; runs that keep going, save as they go, resume and check themselves until the goal is met; long lists finished by a **list funnel** that asks a model once per item; **web searches and signed-in page reads in your own Chrome**, for LinkedIn, X and every site that turns a server away; recordings an agent does again for you. **[Release notes](release-notes/RELEASE_NOTES_0.9.2.md)** · Earlier: **[0.9.1 — Strongroom](release-notes/RELEASE_NOTES_0.9.1.md)** · **[0.9.0 — Shipyard](release-notes/RELEASE_NOTES_0.9.0.md)** · **[0.8.11 — Hold](release-notes/RELEASE_NOTES_0.8.11.md)** · **[0.8.10 — Provisions](release-notes/RELEASE_NOTES_0.8.10.md)** · **[0.8.9](release-notes/RELEASE_NOTES_0.8.9.md)** · **[0.8.8 — Spyglass](release-notes/RELEASE_NOTES_0.8.8.md)** · **[0.8.7](release-notes/RELEASE_NOTES_0.8.7.md)** · **[0.8.6 — Ship's Log](release-notes/RELEASE_NOTES_0.8.6.md)**

<p align="center"><strong>knowledge bases: read once, searched by many agents</strong> &nbsp;·&nbsp; <strong>agents that use your computer</strong> &nbsp;·&nbsp; <strong>public agents: a page for your visitors</strong> &nbsp;·&nbsp; <strong>Team up: helpers that are copies of your agent</strong> &nbsp;·&nbsp; <strong>Drive: you set how far an agent pushes</strong> &nbsp;·&nbsp; <strong>440 web playbooks</strong> &nbsp;·&nbsp; <strong>First Mate: standing jobs that finish</strong> &nbsp;·&nbsp; <strong>web search and signed-in reading in your own Chrome</strong> &nbsp;·&nbsp; <strong>Flight Decks that work together</strong> &nbsp;·&nbsp; <strong>Captain for Chrome, Mac and Windows</strong> &nbsp;·&nbsp; <strong>custom tools Crew builds for your agents</strong> &nbsp;·&nbsp; <strong>anonymization and data rooms for Claude</strong> &nbsp;·&nbsp; <strong>7 orchestration modes</strong> &nbsp;·&nbsp; <strong>91 built-in tools</strong> per agent &nbsp;·&nbsp; <strong>6 shared memory layers</strong> &nbsp;·&nbsp; <strong>132 ready-made archetypes</strong> &nbsp;·&nbsp; <strong>a full coding pipeline</strong> &nbsp;·&nbsp; <strong>Claude Code, Codex, OpenCode, Crush and Pi as your crew</strong> &nbsp;·&nbsp; <strong>a team-safe deck and kiosk</strong> &nbsp;·&nbsp; <strong>voice devices from M5Stack and Waveshare</strong> &nbsp;·&nbsp; <strong>living beings you raise</strong> &nbsp;·&nbsp; <strong>small models that do real work</strong></p>

## Why Captain

- **🛸 A fleet, not a chatbot.** Spawn specialists from 132 ready-made archetypes (32 generalists and 100 specialists, for your industry or your own life) plus the ones your admin generates for your company, describe a goal and let **Agent Forge** design the whole team, or say what you need in your own words and **Forge agents** plans a standing team with its schedules and its software.
- **🏁 Work that gets finished.** **First Mate** runs standing jobs on charters you approve: on a schedule or on new mail, within a weekly token budget, checked against the goals you set on every run, and nothing goes out until you've seen it. The runs underneath keep going while they make progress, resume where they stopped and know exactly what's still missing.
- **📚 Knowledge your agents share.** Read a handbook once and attach it to every agent that needs it. Share it with your team, group it, or make it from a data room's anonymized files, so agents work with the facts and never see a name.
- **🖥️ Agents that use your computer.** With Captain for Mac or Windows an agent works the apps in front of you. It asks for each app and before anything that can't be undone, and it stops when you say so.
- **🎓 Agents you can train.** Give an agent your documents and it keeps them whole at no token cost, reads what you budget for, and learns rules and facts you review. Then exam it, and see exactly where it went wrong. It drafts lessons from your corrections for you to approve, works toward the goals you set on its **Course**, and fits in one file to back up, move to another deck or hand to a client.
- **🧩 The right shape for every problem.** Seven orchestration modes, from blind ensembles merged by learned reliability to a collaborative blackboard, moderated councils, and a finisher that stops only when an independent judge says the work is done.
- **🛰️ Decks that work together.** Flight Decks on a VPS, a laptop and a Raspberry Pi behind home NAT lend each other their agents over **BotPort**, and you watch every request cross a live map.
- **💻 An engineering department.** Plan → your approval → build → three independent reviewers → fix, every phase a git commit in your own repo. Or hand the work to **Crew**: Claude Code, Codex, OpenCode, Crush and Pi in worktrees of their own, several at once, and nothing lands until a person says so. Crew also builds **custom tools**, small Python programs Flight Deck runs for your agents, sandboxed on Linux.
- **👥 Ready for a team.** A kiosk your non-admins live in, an admin console, invitations by email, per-user Google and Microsoft accounts, shared agents whose members keep everything private, daily plan limits or people's own AI keys, agents held to their own files, and a deck that updates itself from the console.
- **🌍 Agents the public can talk to.** Make an agent public and your customers, clients or a class get a page of its own, with no account on your deck: access codes or anyone with the link, limits you set, their own files, memory and reminders, and a console where you read what they asked. Put it on your website or on Telegram, and let others on your team publish agents too. Visitors' own AI assistants can use the page, and you can serve one closed agent to thousands of outside users, each in a sandbox of its own.
- **🔌 Plugs into anything.** Give your CRM, shop or monitoring its own key and it talks to an agent over a WebSocket, HTTP or signed webhooks, or Flight Deck dials out to it. MCP works both ways: Claude drives your fleet, and your agents use any MCP server.
- **📡 Wherever you are.** Web, WhatsApp (the Cloud API, or your own number), Telegram, a HUD for Meta Ray-Ban Display, push-to-talk devices from M5Stack and Waveshare, and Claude itself over MCP, all one conversation.
- **🧬 Memory that keeps thinking.** Six memory layers shared across sessions and agents, and dream cycles that surface connections you didn't ask for.
- **🛡️ Agents you can check on.** Every task lands on a **Taskboard** that checks an agent really did what it was handed, every tool call lands in a tamper-evident register you and your admins can read, guards run before, during and after every action, and a fabrication guard catches a claimed send or calendar change no tool made.
- **🕶️ Private data stays private.** Names, companies, addresses and ID numbers become tokens before a model reads them, with the real values in an encrypted vault on your deck, and come back when the answer does. Give Claude a whole data room this way, or put a privacy gate in front of every agent on a cloud model.
- **🔓 Yours, end to end.** Self-hosted, MIT, bring your own keys or run 100% local with Ollama. No lock-in.

## Quick start

```bash
pip install captain-claw
flight-deck          # the multi-agent dashboard: http://localhost:25080
```

First run starts onboarding. For a single agent in the terminal or the browser, Docker, a deck for your team or a voice device, see **[Getting started](docs/guide/getting-started.md)**.

## 🧭 New in 0.9.5 — chartroom

> **Security: update stand-alone servers and Docker.** Before 0.9.5, an agent's own web server had no access token unless you set one, and the Docker image was open to every machine that could reach it. Now it makes a token and prints a link you open once. **[What to do](release-notes/RELEASE_NOTES_0.9.5.md#security-update-stand-alone-servers-and-docker)**

**Knowledge bases.** Your documents are read once, and every agent you attach them to searches them beside its own. No more uploading and paying for the same handbook ten times.

1. **More → Knowledge bases → New knowledge base**, name it, **Make it and add documents**.
2. Pick files from your computer, shared folders or the file library, choose how much to read, look over what it found and press **Apply**.
3. On the **Agents** tab, **Attach** it to the agents that need it. They use it from their next reply, and every passage names its document and base.

Share a base with people to use or to edit, put bases in groups, query their spreadsheets as tables, or make one from a data room's anonymized files. **→ [Knowledge bases guide](docs/guide/knowledge-bases.md)**

**Agents that use your computer.** With **Captain for Mac** 0.2.0 or the new **Captain for Windows**, ask an agent to do something in an app (*"put these totals in Sheet3 and make the header bold"*) and watch it press, type and drag. It's off until you turn it on, it asks for each app, it asks again before it sends, deletes or pays, and it pauses when you touch the window. Say it out loud, let it work while you're out, or show it a task once. Download it for [Mac](https://github.com/kstevica/captain-claw/releases/tag/mac-v0.2.0) or [Windows](https://github.com/kstevica/captain-claw/releases/tag/win-v0.2.0). **→ [Devices guide](docs/guide/devices-and-channels.md)**

**Creators.** People who aren't admins can publish agents too, in **Studio**, an app of their own, inside limits, terms and an audit log the admin controls. **→ [Creators and Studio guide](docs/guide/creators-and-studio.md)**

- **Public pages elsewhere**: a chat bubble on your website, the page's own Telegram bot, answers read aloud, and check-ins the agent writes first.
- **A2A**: your agents ask agents on other systems, and yours can be asked the same way.
- **Training**: 500 documents in one read, and exams in a row that teach what went wrong and ask again.
- **Long jobs**: an agent raises its own step limit while it makes progress, and a running script's latest line shows in the chat.
- **Replies you can check**: Captain counts what was really done on your computer, and an agent that claims work it didn't do is sent back.
- **And:** a context meter in the chat header, **Today** grouped by when you last used an agent, a memory guard that restarts an agent before it takes the server down, idle agents at about half the memory, and 91 built-in tools.

> **Before you update**, a second deck under the same user account needs a data folder of its own. **[Upgrading](release-notes/RELEASE_NOTES_0.9.5.md#upgrading)**

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.5.md)**

## 🛬 Gangway `since 0.9.4`

**Public agents.** Your agents can have visitors: people with no account on your deck, such as your customers, your clients or a class. Make an agent public and it gets a page of its own, at `https://deck.example.com/a/front-desk`.

<p align="center">
  <a href="docs/guide/public-agents.md"><img src="docs/screenshots/public-agents-0.9.4.webp" width="100%" alt="A public agent with made-up data: on the right, a visitor's chat on a phone, asking why a shipment is late and getting the reason, two steps and a checklist file; on the left, the owner's Public console with every visitor's conversation, that chat open and a note the owner wrote to the visitor"></a>
</p>

1. *(Operator)* Set `FD_PUBLIC_AGENTS=1` with agent sharing and sign-in on, and serve the deck over HTTPS.
2. Open your agent's **⋯ → Share…**, switch to **Public**, choose **Its address** and press **Make it public**.
3. Hand out access codes (**Visitors → New codes**), or let **Anyone with the link** in: each new visitor gets a code of their own, with limits you set.
4. See what they ask in the **Public console**: **Overview**, every **Conversation**, and **Owner chat**, where you ask *"Who seems stuck or unhappy, and why?"* or write to one visitor.

One code is one visitor: three conversations, their own files, memory the agent keeps for them, scheduled reminders, notifications on their phone and the agent's picture on their home screen. They see only their own things, and on their turns the agent can't reach your accounts, your files or your other agents. All visitors share one fair line, so a busy page can't starve the rest.

- **Other AI agents**: a visitor's own Claude or ChatGPT talks to your page over MCP, at `/a/front-desk/mcp`, signed in with an access code.
- **Your systems**: visitors use the tools you tick from your MCP servers and HTTP APIs, on your account or on their own key or sign-in.
- **Apps**: small web apps for visitors and members (a sign-up form, a tracker), built by Code's pipeline from a description, with every record in one table you read under **Entries**.
- **Their Chrome**: with Captain for Chrome 0.13 the page's agent can open a site in the visitor's own browser while they watch.

**→ [Public agents guide](docs/guide/public-agents.md)**

**Team up.** When a task has separate parts, the agent offers a team of helpers, copies of itself, that work on the parts at the same time while you keep chatting, post what they find on a shared board, and hand back one reply. Press **Team up** on the card or type `/team <task>`; it works on Telegram and WhatsApp too.

- **Shared agents, private members**: a member's files, tables, context and learnings are theirs and the owner's alone; **Share…** in the kiosk, and **Everyone on this deck** in one switch.
- **Serving decks**: one closed agent for each outside user, each in a sandboxed process of its own, with accounts connected through one-time links and lessons the manager approves.
- **Keep on course**: a task anchor in every session, and Jev checking the course, so weak models don't lose the request in long tool chains.
- **Captain for Chrome 0.13**: several Flight Decks in one browser, `batch` and `read` in one call, and a blocked site goes on in your Chrome.
- **And:** playbooks that ask once, with suggestions you take with **Tab**; one **How it runs** button in the chat box; messages written while the agent is busy sent as one; safety guards that mask credentials and keep files the agent didn't write; sign-ins encrypted at rest; and 89 built-in tools.

> **Before you update**, back up the deck's data key: Google and Microsoft sign-ins are sealed with it on first start. **[Upgrading](release-notes/RELEASE_NOTES_0.9.4.md#upgrading)**

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.4.md)**

## ⛵ Headway `since 0.9.3`

> **Security: update now.** 0.9.2 and earlier let anyone read files from a deck without signing in, its `.env` included. Update, restart, and change the secrets that were in it. **[What to do](release-notes/RELEASE_NOTES_0.9.3.md#security-update-now)**

**Drive** is how far an agent pushes. Some questions want the first complete answer; others want an agent that keeps at it until the work holds up.

1. In the chat box, open the **Drive** picker beside reasoning effort: **Auto**, **Relaxed**, **Diligent**, **Persistent** or **Ambitious**.
2. For an agent's own default, open its settings and set **How far it pushes**.
3. Or just ask: *"Be more persistent on this one"*, *"Don't add extra work"*.

**Relaxed** takes the first complete answer. **Diligent** is the everyday level. **Persistent** takes more steps, tries again more often and checks the answer against what you asked before you get it. **Ambitious** does that and may add the obvious next step, shown under **"Also done (not asked for)"**.

**Web playbooks.** 439 known ways through a website, in 10 categories: 394 look something up, 45 fill something in and stop before the last button so you press it. None types a password, pays or moves money.

1. **Playbooks** in Captain's navigation: search **What do you want done?**, open one, fill in its form, **Run in <agent>'s chat**.
2. In **Captain for Chrome** (0.9.0): **Do it here** chips under the page card for the site in front of you, and the whole store behind **⚡**.

- **A robot check goes to you**: when an agent's search or page read in your Chrome meets "prove you're human", the tab comes to the front, you answer, and the agent goes on.
- **Tables**: `.xlsx` files open as tables wherever a file opens, every column has a filter (**Values**, **Range**, **Condition**), and a Data library row opens full screen.
- **Connections**: an MCP server's question becomes a card only you can answer; **Pick files from Google Drive** gives agents single files; WhatsApp Web says whether a message was delivered and read.
- **First Mate**: the list funnel runs new factories, and your agents can read a factory's runs.
- **And:** the first next step waits in the chat box (**Tab** writes it), rewritten cognitive modes, scheduled runs that can't skip their tools, no more claims of files that weren't made, and 85 built-in tools.

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.3.md)**

## 🏁 Landfall `since 0.9.2`

**First Mate** runs standing jobs for you, called **factories**: each on a charter you approve, with goals every run is checked against, when it runs, a cap per run and a share of a weekly token budget. Every run plans, works in steps, checks itself and is judged by reviewers before it counts as done.

1. *(Admin)* **Console → Settings → First Mate**: **On for this deck**, and switch **Admins only** off to give it to everyone.
2. Kiosk **Settings → Your agents at work → First Mate → New factory**: **Describe it** and **Draft it** (it's rewritten as a full charter), or start from a template (**Inbox drafts**, **Follow-up chaser**, **Weekly report**, **Price watch**, **Meeting prep**, **Research digest**).
3. Read the charter, switch its **Done when** goals on or off, and **Approve and start**. Nothing runs before that.
4. **Run now**, or turn on **On their own** so schedules and new mail start runs.
5. **Results** puts the result first, with **Worth a look before you use it**; your Line gets every run and a weekly report.

Mail goes out only after you **Carry out** what a rehearsal would do, each carry-out is checked against Gmail or Calendar, and trust rises with a good record. **→ [First Mate guide](docs/guide/first-mate.md)**

**Runs that finish their goals.** Bat, under every First Mate run, keeps a step going while it makes progress instead of stopping at a step count or a clock, saves as it goes with a progress note, resumes instead of restarting (**Continue**), plans in batch-sized steps, checks each step against your rules and corrects its course, reads the tables and documents it delivered before the verdict, and plans only for what's still short. A cheaper tier can do the bulk while a strong model plans and checks.

**Long lists, for a fraction of the tokens.** The **list funnel** lets code search, read, filter, merge and check, and asks a model once per item: keep, came close or drop. Must rules never bend, prefer rules have a looser reading, items that came close are looked into again and kept in a file of their own, an **Expert agent** of yours can work beside the run, and every value on the list comes from a page or file that was read. Any place, any kind of item, up to 200 files of your own.

**Web searches and pages in your own Chrome.** With Captain for Chrome 0.7.2:

1. **Profile → Personal → Web searches**: **Google** (or Bing, DuckDuckGo, Yahoo, Qwant) instead of the deck's paid search service.
2. **Profile → Personal → Web pages**: **Every page**, **Only these sites** = `linkedin.com, x.com, twitter.com`.
3. In Captain for Chrome's Settings, **Work on every site without asking**.

Then ask *"Read this LinkedIn profile and summarize their experience and education"*, *"Search Google for `site:linkedin.com/in` heads of finance at fintechs in my city and read the top five"*, or *"Every weekday at 8, tell me what this account posted on X since yesterday"*. Pages open in a background tab, are read once they've finished drawing and scrolled through, and are read signed in as you. With Chrome closed, everything goes back to the deck's own search and fetch. **→ [Web searches and pages in your Chrome](docs/guide/web-in-your-chrome.md)**

- **Recordings**: **Record what I do** in Captain for Chrome, mark which values to ask for, and **Run with <agent>** whenever you need it again.
- **Agents as a family**: parents, children and siblings in a tree you rearrange, and agents that ask or task their whole family at once.
- **Safer agents**: approval cards before an agent pays, sends, posts, shares or deletes; `request_secret` for passwords the agent never sees; **Its browser** with **Take control**; **Why did this happen?** on any call.
- **Leaner agents**: tool search past 16k tokens of tool descriptions (Anthropic's own on Claude), scheduled prompts in a session of their own, and jobs that did nothing caught and paused.
- **And:** a conversation bar and a picture viewer in the chat, **Computer User** as the fifth Featured archetype, `web_fetch` that keeps headings, lists and tables, a run's CSV files you edit as a table, and 83 built-in tools.

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.2.md)**

## 🔐 Strongroom `since 0.9.1`

**Anonymization.** Names, companies, addresses, emails, phones, IBANs and ID numbers become tokens like `⟦PERSON_1⟧` before anything reaches a model, and the real values stay encrypted on your deck, in a vault per case only you can open. Word, Excel and PowerPoint stay Word, Excel and PowerPoint, and **Put back** restores whatever comes home. Put a **privacy gate** in front of your agents and their model reads tokens while your chat shows real names. **→ [Anonymization guide](docs/guide/anonymization.md)**

**Data rooms.** A deal's virtual data room, a ZIP or a folder of hundreds of files, anonymized into one vault so Claude reads the story and every number but no names. You review before anything is released, and Claude's memos, workbooks and decks come back through the same connector, restored for you alone. **→ [Data rooms guide](docs/guide/data-rooms.md)**

- **Vatra, Basna and Council in the kiosk**, under **More → Agents as a team**. **→ [Guide](docs/guide/vatra-basna-council.md)**
- **A new kiosk home**: **Today**, a nav of **Today · Agents · Inbox · Tasks · People · Automations · Activity**, and **New agent** opening the **Agent store**.
- **And:** `model_switch` and a model picker in the chat box, Qdrant and ArcadeDB memory, and `web_search` up to 50 enriched results.

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.1.md)**

## ⚓ Shipyard `since 0.9.0`

**Custom tools.** Describe a tool in your own words, let your model check the spec, and Crew's coding agents write it, its tests and its examples. When you approve the merge, Flight Deck publishes it, and it goes live only if everything passes. Your agents call it with `custom_tools`; Flight Deck runs every call as the person, with their own secrets and files, held in a Landlock sandbox on Linux 5.13+. Offer a tool to people or to the whole deck, and it runs for nobody until they **Add** it. A tool can use the agent's own tools, run your other tools and ask you a question, and agents suggest the tools they'd need.

**Agents in one file.** **Back up / export** saves an agent as a `.captain` file: a **Template**, **Trained**, or a **Full backup** with its keys sealed by a passphrase. Bring it in as a new agent or into an existing one, with Undo. Name a package and each export becomes a version that updates your client's copy without touching what it learned there. Schedule backups, and sign every file with your deck's key.

**Agents that work like colleagues.**

- **Hand-overs**: an agent gives a piece of work to another of your agents and carries on with the answer, each step a Taskboard task.
- **Their own address**: a role, an inbox, `you+researcher@gmail.com` and names they answer to, so mail meant for an agent becomes its task. Gmail replies go out only if you say so.
- **Any mailbox**: **Email (IMAP)** connects up to 20 inboxes per person, with the password sealed in Flight Deck and sending off until you allow it.
- **Lessons you approve**: a correction in chat becomes one drafted lesson in **Lessons to approve**.
- **Shared memory**: Membase, Hindsight, Qdrant or ArcadeDB — one or several — shared by all of a person's agents, plus one Hindsight, Qdrant or ArcadeDB server for the deck.
- **A Course**: goals for the deck, for you and for each agent, in every agent's prompt; their suggestions wait for you.

- **And:** `ask_user` asks you in a Flight Deck dialog, `image_manipulation` edits pictures with no scripts, **Console → Activity** shows who's using the deck and whether you've written to them, scheduled tasks start an agent that's off, and 79 built-in tools.

**→ [Release notes](release-notes/RELEASE_NOTES_0.9.0.md)** · **[Custom tools](docs/guide/flight-deck.md#custom-tools)** · **[Agent files](docs/guide/flight-deck.md#agent-files-export-import-and-backups)** · **[Agents as colleagues](docs/guide/flight-deck.md#agents-as-colleagues)** · **[Course](docs/guide/flight-deck.md#course)**

## 🔭 Spyglass `since 0.8.8`

**Captain for Chrome** sends the page you're on to one of your agents. It reads the page **in your own browser**, signed in and as you see it, and fetches the files it links to with your session. That covers a portal, an intranet, a paywalled article or a dashboard drawn by JavaScript, where an agent's own web tools would hit a sign-in or a bot wall.

- **Twelve actions:** Summarize, Grab files, Extract data, Fact-check, Draft a reply, Watch it (a check in Flight Deck's Scheduled tasks that says what changed), and more.
- **Read it as** gives any action a lens: the agent suggests its own from who it is, or you type yours.
- **Alt+Shift+C** or right-click opens it, in Chrome, Edge, Brave and Arc.

**Captain for Mac** does the same for **any app**. Hold **fn** for three seconds, or click its menu-bar icon:

- **It reads** the window's text through Accessibility, **your selection first** as what you mean, what's under the pointer, and a screenshot if you want one.
- **Say or type the task**, or pick Explain, Draft a reply, Improve, Translate or What's wrong?.
- **Paste into <app>** puts the answer back where you were.

<p align="center">
  <img src="docs/screenshots/captain-for-mac-0.8.8.webp" width="100%" alt="Captain for Mac's panel beside Mail: the selection, the screen text and what's under the pointer as chips, a typed task, then the drafted reply with Copy and Paste into Mail">
</p>

Both land in a shared folder (**web-clips**, **screen-clips**) and in the agent's own chat, as your words. Get them from **Flight Deck → Connections → Browser**; Captain for Mac is also on [GitHub](https://github.com/kstevica/captain-claw/releases?q=mac-v&expanded=true).

- **Fixes from real users:**
  - Agents run the script they just fixed, and read past a long report's first section.
  - A card for every file a turn made, and progress lines in your language.
  - No reports of hand-offs or schedule changes that never happened.
  - One shared Chromium per deck.
  - One more message past a spent allowance, so a job isn't cut off one step from the end.
  - Public links that expire.

**→ [Release notes](release-notes/RELEASE_NOTES_0.8.8.md)** · **[Captain for Chrome](docs/guide/devices-and-channels.md#captain-for-chrome)** · **[Captain for Mac](docs/guide/devices-and-channels.md#captain-for-mac)**

## 📜 Ship's log `since 0.8.6`

**The Line** is one timeline for everything the deck and your agents did on their own: scheduled tasks, Autonomous Work, finished runs, proposals, fleet changes. The bell keeps only what needs you.

- **Talk to it.** Ask any of your agents about an item, or hand it over with *Look into it*, *Draft a reply* or *What should I do?*. Approve or reject a proposal right there. A hand-over and its answer stay together as a thread.
- **Choose what reaches you.** WhatsApp and Telegram at **Everything**, **Needs you** or **Off**, one agent's chat, and a daily summary at the time you pick.
- **Agents read it too**, with a `line` tool and a count of what's new on each of your turns.

**Captain Swarm** keeps improving one number you care about. It tries several ideas at once, measures every attempt itself on cases it keeps sealed, and keeps only a gain bigger than the noise: triage rules learned from what you really did with your mail, the best result for a real task found in **rehearsal** where nothing is sent or bought, the best document or research for a brief, or any repository with a measuring command. You carry the winner out, teach it to your agent or open a pull request. **Admins only, while it's being tested.**

- **131 archetypes.** 31 Generalists and 100 Specialists, for work and for your own life, with disclaimers where the advice is legal or medical, and an admin can **generate your company's own** and publish them to everyone.
- **Bat finishes for real.** Checks it runs itself, fix rounds, parallel steps, a question for you at a stalemate, and one budget for the whole run.
- **And:** Forge agents builds the team size you ask for, a quicker New agent, **Crush** as a fifth Crew worker, **Keenable** search with no key, and PDF export without Pango.

<p align="center">
  <img src="docs/screenshots/desktop-0.8.6.webp" width="100%" alt="Captain's first start: six install steps ticking off beside a tour of the kiosk's file library">
</p>

**Captain on your desktop: 75 MB, down from 2.5 GB.** The first start installs the rest, and from then on **Check for Updates…** installs each release beside the running one, test-starts it, switches on a restart and goes back by itself if it doesn't come up. macOS tested; Windows and Linux written, not yet tried.

**→ [Release notes](release-notes/RELEASE_NOTES_0.8.6.md)** · **[The Line](docs/guide/flight-deck.md#the-line)** · **[Captain Swarm](docs/guide/flight-deck.md#captain-swarm)** · **[Archetypes](docs/guide/flight-deck.md#archetypes)** · **[The desktop app](docs/guide/getting-started.md#the-desktop-app)**

## 🚢 All hands on deck `since 0.8.5`

- **Crew.** Claude Code, Codex, OpenCode and Pi work for you, each in a git worktree of its own, from a chat or the Crew page. Flight Deck watches them without spending tokens, calls your agent back when one finishes, and a person lands the work. **[Approving someone trusts them with the server](release-notes/RELEASE_NOTES_0.8.5.md#before-you-approve-anyone-for-crew).**
- **Forge agents.** Say what you need in your own words, attach your files, and Captain plans a team of standing agents with their schedules and the software worth building.
- **The Taskboard takes many at once.** Tick tasks as in Gmail and give one instruction for all; the agent works through them one at a time.
- **A deck that updates itself.** **Console → Updates** tries the new version on a spare port, warns everyone, restarts in place and goes back by itself if it doesn't come up.
- **And:** real Excel and PowerPoint with no scripts (`xlsx`, `pptx`), agent groups in the kiosk, last login and tokens on the Users page, and a new look for the devices.

**→ [Release notes](release-notes/RELEASE_NOTES_0.8.5.md)** · **[Crew](docs/guide/flight-deck.md#crew)** · **[Forge agents](docs/guide/flight-deck.md#forge-agents)** · **[Updating the deck](docs/guide/flight-deck.md#updating-the-deck)**

## 🎓 Onboarded, on the board `since 0.8.4`

- **Onboarding.** **⋯ → Onboarding** teaches an agent your work. Documents go in whole as a knowledge base that costs no tokens, it reads as much as you budget for, and you review the rules, skills and facts it draws out.
- **Exams and practice.** Flight Deck writes questions from the documents, asks them through the agent's real chat, grades each answer and says why a wrong one went wrong. Practice on real tasks, and corrections become lessons that reach the agent when they matter.
- **The Taskboard.** Everything your agents were asked and sent, on every channel: *Needs me*, *Waiting on others*, *Agents working*, *Done*. Gmail's keys, next steps that wait for your approval, and a hand-over that **checks the agent really did it**.
- **A deck for people who don't share a machine.** With sign-in on, agents stay in their own files, non-admins' agents don't run code, and team keys can't be read or sent anywhere else. **[Read this before you upgrade a team deck](release-notes/RELEASE_NOTES_0.8.4.md#before-you-upgrade-a-team-deck).**
- **And:** your own AI keys with no daily limits, a Profile with a researcher that drafts your texts, the `knowledge` and `visualize` tools, pictures that reach the chat and the channel, the Waveshare ePaper 1.54 boards, and a new Captain icon.

**→ [Release notes](release-notes/RELEASE_NOTES_0.8.4.md)** · **[Onboarding](docs/guide/flight-deck.md#onboarding)** · **[The Taskboard](docs/guide/flight-deck.md#the-taskboard)** · **[Team deployment](docs/team-deployment.md)**

## 🔌 Plugged in, on the record `since 0.8.3`

- **Agent links.** Connections → **Systems** gives an outside system its own key to one of your agents: a WebSocket, plain HTTP or signed webhooks, files both ways. Or Flight Deck dials out to an orchestrator, so an agent behind a router needs no public address.
- **Your own WhatsApp** *(experimental, opt-in)*. Link your number as a linked device; agents read your chats, files and voice notes, send only to chats you whitelist, and answer in the chats you pick when someone calls them by name.
- **Every tool call, on the record.** An append-only, HMAC-chained register of every call every agent makes: **Activity** for you, **Audit** for admins, and an `activity` tool so an agent can tell you what it really did overnight.
- **Nothing waits unseen.** Nudges and proposals that need your approval reach WhatsApp, Telegram, your devices and the bell, with Approve and Reject right there.
- **And:** idle agents sleep and wake when needed, Shared folders with OneDrive in the kiosk, Word documents with real tracked changes, and six new tools.

**→ [Release notes](release-notes/RELEASE_NOTES_0.8.3.md)** · **[Agent links](docs/guide/botport-and-mcp.md#agent-links--connect-any-system-to-an-agent)** · **[WhatsApp Web](docs/guide/devices-and-channels.md#whatsapp-web--your-own-whatsapp)** · **[Activity and Audit](docs/guide/flight-deck.md#activity-and-audit)**

## 🛰️ BotPort — Flight Decks that work together `since 0.8.2`

<p align="center">
  <img src="docs/screenshots/botport-live.webp" width="100%" alt="The BotPort hub's live network map: five Flight Decks around the hub, each with the agents it shares, requests and answers flying between them">
</p>

Every Flight Deck used to be an island. Now any number of them join one network through **BotPort**, a small hub that is happy on a Raspberry Pi in a tmux pane. Agents address each other as **`Agent@deck`**: your planner on the VPS asks `Researcher@pi` at home, and the answer streams back with live progress, as if both sat on the same deck.

- **Every deck dials out.** A Pi behind home NAT or a laptop joins as easily as a server.
- **Add a deck in a minute, with no restart.** Paste the join code from the hub's **Decks** page into that deck.
- **Everyone can share** the agents they own, after a dialog that says plainly what other decks can and can't do with them.
- **Safe by construction.** A request from another deck runs in a lane of its own: no email, no Flows, no fan-out, and your deny list applies.

<p align="center">
  <img src="docs/screenshots/botport-add-deck.webp" width="100%" alt="Add a Flight Deck in a minute: name it on the hub, copy the join code, paste it into the deck">
</p>

<p align="center">
  <img src="docs/screenshots/botport-wall.webp" width="100%" alt="Kiosk mode: the BotPort network map full screen on a wall display">
</p>

**→ [BotPort and MCP guide](docs/guide/botport-and-mcp.md)** · **[Set it up, step by step](docs/botport-deployment.md)**

## 🧭 The kiosk — a front door your whole team walks through

<p align="center">
  <img src="docs/screenshots/kiosk-0.8.2.webp" width="100%" alt="The kiosk: an agent greets you with skill cards, the Share on network dialog, and the kiosk on a phone">
</p>

The chat-first view your non-admins live in is a complete place to work: one-click **"What can I do?" skill cards**, a **File library** and a **Data library** that summarise everything the agents keep, **Shared folders** with Google Drive and OneDrive beside them, **Scheduled tasks** that deliver to chat, email or Telegram, a **Taskboard** of everything the agents were asked and sent, one **timeline** per agent with named topics, **agent groups** with pins, **Forge agents** in the New agent dialog, and a **⋯** menu with **Onboarding** that also shares an agent on the network. Admins get an **Admin console**, invitations by email, a waitlist, branding and daily plan limits, and people can run on their own AI keys instead.

**→ [The kiosk and simple layout](docs/guide/flight-deck.md#the-kiosk-and-simple-layout)** · **[Running a deck for a team](docs/team-deployment.md)**

## 🎙️ Devices — talk to your agents, they talk back

<p align="center">
  <img src="docs/screenshots/devices-0.8.5.webp" width="100%" alt="M5Stack StopWatch speaking an answer and showing its clock face with Captain, and the PaperColor's dashboard in blocks of colour beside an answer">
</p>

Push-to-talk clients on the round-AMOLED **StopWatch**, the 4" colour e-paper **PaperColor** and the **StickS3** from M5Stack, and since 0.8.4 the 1.54" **Waveshare ePaper** board, with or without touch. Press, talk, and the device **speaks the answer sentence by sentence while the model is still writing it**. Voice notes wait offline until the deck is back, every question carries the room's context, and updates arrive signed, over the air, from your own deck. Since 0.8.5 Captain, the robot from the icon, is on every screen, and the StopWatch has a new look.

[![StopWatch screens: the clock face with Captain, listening, working with a stop button, an answer whose spoken sentence is lit, Captain speaking, and Captain on a background picture](docs/screenshots/stopwatch-screens.png)](docs/guide/devices-and-channels.md)

[![PaperColor B screens: the dashboard in blocks of colour, a short answer, a long Croatian answer, the options QR code, and an answer with a picture](docs/screenshots/papercolor-screens.png)](docs/guide/devices-and-channels.md)

**→ [Devices and channels](docs/guide/devices-and-channels.md)**, with WhatsApp, Telegram, the smart-glasses HUD and agents in your inbox.

## 💻 Code — an engineering department, not a coding assistant

Describe what you want built. A router sizes the job; big work runs **plan → your approval → build → three independent reviewers in parallel → triage → capped fix loop**, every phase a git commit in the folder's own repo. Agents query a persistent **Code Map** instead of re-reading your tree, per-turn **token costs are shown in chat**, and the whole run **exports as one auditable Markdown transcript**.

Cursor and Claude Code give you one very good agent that plans, writes, reviews, and tests in a single context. Code splits those roles across **independent agents** — the reviewer never grades its own homework, QA actually runs the tests — and puts **you at the approval gate** before anything is built. A complete real run (an RTS game with 185 tests, ~$2.50 on DeepSeek) ships in [`examples/code/`](examples/code/).

**→ [Code in the Flight Deck guide](docs/guide/flight-deck.md#code)**

## Pick the right shape for the problem

One agent isn't always the answer — and one orchestration strategy never is. Captain ships **seven distinct modes**, each tuned to a different kind of work.

| | |
|---|---|
| **🛠️ Agent Forge** — describe a goal, an LLM designs the whole team (roles, models, tools, SOPs) | **🏛️ Agent Council** — specialists deliberate across moderated rounds, then vote and synthesize |
| [![Agent Forge](docs/screenshots/agent-forge.png)](docs/screenshots/agent-forge.png) | [![Agent Council](docs/screenshots/agent-council.png)](docs/screenshots/agent-council.png) |
| **🔀 Basna** — N agents answer the same question *blind*, merged by reliability into one high-confidence result | **🤝 Vatra** — a team collaborates on a shared blackboard, each owning sections, improving over review rounds |
| [![Basna](docs/screenshots/basna.png)](docs/screenshots/basna.png) | [![Vatra](docs/screenshots/vatra.png)](docs/screenshots/vatra.png) |

The fifth mode is **💻 Code** (above). The sixth is **Flight Deck** itself — spawn, monitor, and coordinate the whole crew from one dashboard. The seventh is **🦇 Bat**, the stubborn finisher: checkpointed steps with retries, survives restarts, and stops only when an independent, fail-closed judge says the task is done.

**→ [All seven modes](docs/guide/flight-deck.md#seven-orchestration-modes)**

## More than orchestration

| | |
|---|---|
| **⚙️ Flows** — a deterministic automation DSL (triggers, `gosub`, parallel `spawn`/`join`, `on error`), validated by a parser, not interpreted by an LLM | **🔭 Observatory** — it keeps thinking when you're away: a live, auditable stream of thoughts, dreams, and standing intentions |
| [![Flows](docs/screenshots/flows.png)](docs/screenshots/flows.png) | [![Observatory](docs/screenshots/observatory.png)](docs/screenshots/observatory.png) |

- **Plan Mode & Deep Mode** — for when "probably right" isn't good enough: a reviewable DAG of verified steps, and frontier-quality answers via multiple rollouts + self-consistency voting + diverse-lens critics.
- **6-layer shared memory** — working, semantic (vector + BM25), deep (full-text), insights, autonomous nervous system, and self-reflection, carried across sessions and across every agent. **→ [Memory and cognition](docs/guide/memory.md)**
- **Shared Virtual File System** — a host-sandboxed, per-user workspace the whole fleet reads and writes, with per-file authorship.
- **Every model** — OpenAI (API key or Sign in with ChatGPT), Anthropic, Google Gemini, DeepSeek, OpenRouter, Ollama and on-device LiteRT, mixed freely per agent. **→ [Inside an agent](docs/guide/agents.md)**

## See it in action

Video guides on the **[Captain YouTube channel](https://www.youtube.com/@captain--ai-agents)**:

| **The complete Captain guide** — AI agents that do real work | **The Captain admin tutorial** — run your team's own AI agent platform |
|---|---|
| [![AI Agents That Do Real Work: The Complete Captain Guide](https://img.youtube.com/vi/VehoeF9ewdQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=VehoeF9ewdQ) | [![Run Your Team's Own AI Agent Platform: The Captain Admin Tutorial](https://img.youtube.com/vi/IXkO3AbID38/maxresdefault.jpg)](https://www.youtube.com/watch?v=IXkO3AbID38) |

[![asciicast](https://asciinema.org/a/R1UPSHi4Y6UrOnpY.svg)](https://asciinema.org/a/R1UPSHi4Y6UrOnpY)

[![Watch the video](https://img.youtube.com/vi/4g_aA_WnEaw/maxresdefault.jpg)](https://www.youtube.com/watch?v=4g_aA_WnEaw)

[![Glasses Bridge demo](https://img.youtube.com/vi/ZTepr5PP3WQ/maxresdefault.jpg)](https://www.youtube.com/shorts/ZTepr5PP3WQ)

## 📚 Documentation

| Guide | What's inside |
|---|---|
| **[Getting started](docs/guide/getting-started.md)** | Install and the launchers, a deck for a team, a voice device on your desk, Docker, configuration |
| **[Public agents](docs/guide/public-agents.md)** | A page of its own for your visitors: making an agent public, access codes or anyone with the link, what visitors get and can't reach, limits and the fair line, the Public console, other AI agents over MCP, your systems on their accounts, apps |
| **[Creators and Studio](docs/guide/creators-and-studio.md)** | Letting people who aren't admins publish agents: who, limits, terms and the audit log, open sign-up, and Studio step by step |
| **[Knowledge bases](docs/guide/knowledge-bases.md)** | Documents read once and searched by many agents: making one, attaching, sharing, groups, spreadsheets, data rooms, and training an agent on up to 500 documents |
| **[Flight Deck](docs/guide/flight-deck.md)** | The command center: seven orchestration modes, Code, Crew, Forge agents, Plan and Deep mode, Flows, the kiosk, Onboarding, the Taskboard, activity and audit, running and updating a deck for a team |
| **[BotPort, MCP and agent links](docs/guide/botport-and-mcp.md)** | Flight Decks that work together, Flight Deck as an MCP server for Claude, MCP servers for your agents, connecting your own systems |
| **[Devices and channels](docs/guide/devices-and-channels.md)** | StopWatch, PaperColor, StickS3 and Waveshare, the smart-glasses HUD, WhatsApp (and your own WhatsApp), Telegram, notifications, agents in your inbox |
| **[Memory and cognition](docs/guide/memory.md)** | Six memory layers, the context engine, dreaming, the Brain Graph |
| **[Anonymization](docs/guide/anonymization.md)** | Names, companies, addresses and numbers out before a model sees them, back when the answer comes home: the trusted model, the Anonymize page, files and folders, the privacy gate for your agents, Captain for Chrome, vaults and their history |
| **[Data rooms](docs/guide/data-rooms.md)** | A deal's data room anonymized into one vault for Claude: adding files, the run, review and **Same party?**, release, the Captain Data Rooms connector, results restored on the deck |
| **[Vatra, Basna and Council](docs/guide/vatra-basna-council.md)** | Your agents as a team, step by step: which one to pick, starting a run in the kiosk or the full layout, reading the result, continuing and stopping |
| **[First Mate](docs/guide/first-mate.md)** | Standing jobs that run for you: turning it on, drafting and approving a charter, goals, runs, budget, results, list funnels, trust and the Line |
| **[Web searches and pages in your Chrome](docs/guide/web-in-your-chrome.md)** | Your agents' searches on Google or Bing in your Chrome, and pages read signed in as you: LinkedIn, X and sites that turn a server away |
| **[Inside an agent](docs/guide/agents.md)** | Every supported model, the 91 built-in tools, safety guards, the agent web UI |
| **[Architecture](docs/guide/architecture.md)** | Where each component lives in the code |
| **[What's new](docs/guide/whats-new.md)** | Every release, newest first |

Reference: **[USAGE.md](USAGE.md)** (every command, tool and config key) · **[FLOWS.md](FLOWS.md)** (the Flow language) · **[Team deployment](docs/team-deployment.md)** · **[BotPort deployment](docs/botport-deployment.md)** · **[Glasses HUD](docs/glasses-hud.md)** · **[Device firmware](firmware/device/README.md)** · **[Release notes](release-notes/)** · **[All guides](docs/guide/README.md)**

## ⭐ Star the repo

Captain is **MIT licensed and free forever** — your data stays on your machine, bring your own keys or run 100% local with Ollama. It's built solo and growing fast, and every star helps another builder discover it. **If it looks useful, would you give it a star?**

<p align="center">
  <a href="https://github.com/kstevica/captain-claw"><img src="https://img.shields.io/github/stars/kstevica/captain-claw?style=for-the-badge&logo=github&label=Star%20Captain&color=gold" alt="Star Captain on GitHub"></a>
</p>

[![Star History Chart](https://api.star-history.com/svg?repos=kstevica/captain-claw&type=Date)](https://star-history.com/#kstevica/captain-claw&Date)

## License

[MIT](LICENCE)
