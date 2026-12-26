# Captain Claw v0.9.5 Release Notes

**Release title:** Chartroom
**Release date:** 2026-12-27

Your agents share what they know, and they can use a computer. A knowledge base is read once and searched by
every agent you attach it to. With Captain for Mac or the new Captain for Windows, an agent works the apps on
your own computer while you watch.

189 pull requests, #900 to #1091. Also in this release: **creators**, so people who aren't admins can publish
agents, in an app of their own; public pages as a chat bubble on your website and as a Telegram bot; agents
that ask agents on other systems (**A2A**); and exams that run in a row and teach what went wrong. **If you
run an agent's web server or the Docker image on its own, read the next section first.** Then restart Flight
Deck and every agent, hard-refresh the browsers, and reload Captain for Chrome.

## Security: update stand-alone servers and Docker

Before 0.9.5, an agent's own web server (`captain-claw-web`, which is what the Docker image runs) had no
access token unless you set one. Anyone who could reach its port could use the agent, its tools included. The
Docker image listens on every network address, so it was open to every machine that could reach it (#1091).

- **A server other machines can reach now always has an access token.** If you didn't set one, it makes one at
  its first start and prints a link. Open that link once in each browser; in Docker, read it with
  `docker logs <container>`. The steps are in [Upgrading](#upgrading).
- **In Docker, copy your settings out of the old container before you replace it.** Our instructions mounted the
  wrong folder, so they were only in the container: step 1 of [Upgrading](#upgrading).
- **A server only this machine can reach** still needs no token. It now refuses requests that come from other
  websites or under a name it doesn't know.
- **If such a server had no token on a network you don't trust**, change the API keys and passwords the agent
  could read.
- **A long, malformed tool argument can no longer hold the server up.** Tidying it took time that grew with
  the square of its length; now it's one pass.

Flight Deck gives every agent it makes a token of its own.

The slow argument was reported privately by **Siwen Jin, Jiahao Zeng, Yanwei Sun, and Zifeng Kang — Beijing
University of Posts and Telecommunications (BUPT)**, with a suggested fix. Looking into their report is how
the missing token was found. Thank you.

## Knowledge bases: read once, searched by many agents

Until now every agent had its own knowledge: ten agents that needed the same handbook meant ten uploads and
ten paid reads. A **knowledge base** belongs to you, not to one agent. Your documents are read once, and
every agent you attach it to searches it beside its own documents, from its next reply. Detach it and it
stops (#993, #995, #997–#999, #1002–#1004, #1006, #1010).

1. **More → Knowledge bases → New knowledge base**, name it, **Make it and add documents**.
2. Pick from **This computer**, **Shared folders** or **File library**. Keeping documents searchable costs no
   tokens; choose a **Reading model** and **How much to read** for the facts, terms and tables taken from
   them.
3. It reads in the background and the bell says when it's ready. Look it over, then **Apply**.
4. On the base's **Agents** tab press **Attach**, or attach it from the agent's **⋯ → Onboarding →
   Materials**. An agent can search up to 12.

- **What an agent does with it.** It gets a note naming up to five sections that match your message, with no
  model call, and opens them or searches further. Every passage it reads names its document and base, so you
  can ask where an answer came from.
- **Spreadsheets** in a base become read-only tables the agent queries with its datastore.
- **Rules, skills and templates are suggestions.** Attaching a base never changes how an agent works: press
  **Review…** and tick what this agent should take.
- **Share it with people**: **View** (search it, attach it to their own agents) or **Edit** (add documents
  too, on their own allowance). **Groups** of bases attach to an agent as one, and can be shared to view.
- **From an agent you already taught**: **Share as a knowledge base** moves its documents, facts and tables
  into a base without reading them again.
- **From a data room**: **From a data room** makes a base of the room's anonymized files, so agents work with
  tokens such as ⟦ORG_7⟧ and never see a name. **Real names** under a reply shows it with the names, only to
  the room's owner.

Everyone on a deck has them; creators in Studio don't yet. The walk-through is in the
[Knowledge bases guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/knowledge-bases.md).

## Agents that use your computer

Ask an agent to do something in an app on your computer, from Captain's window or from a chat: *"put these
totals in Sheet3 and make the header bold"*. It presses, types, picks menu commands, drags and scrolls, and
checks what changed. Where an app says nothing about its window (games, drawing apps), it works from a picture
of it. The computer needs **Captain for Mac** 0.2.0 or the new **Captain for Windows**, connected to your deck
(#1015–#1034, #1044, #1052, #1055–#1066, #1072, #1076, #1077, #1079, #1081–#1089).

1. In the app's settings, open **Hands** and turn on **Agents can use this Mac** (or **this PC**). It's off
   until you do.
2. Ask. The first time an agent wants an app, your computer asks you: **Never**, **Only now** or **Always**.
3. Watch it work: a pointer with the agent's name, and a frame around the window. Your own mouse always wins.

**You stay in charge.**

- Sending, deleting, paying, installing and closing without saving are asked every time, unless you switch
  that off.
- Password managers, system settings, sign-in prompts and Flight Deck's own pages are never an agent's to
  use, and password fields are never typed into.
- Click or type in the window yourself and the agent pauses until you press **Go on**. **Stop** ends it: press
  Esc twice, or use the window's label, the menu or **Connections → Browser**.
- Only your own agents, in your own chats. Never the members of a shared agent, and never a public page's
  visitors.

More you can do with it (settings below start off, unless noted):

- **Turbo** does short requests in seconds, without the agent's long conversation (#1046–#1049, #1051, #1053,
  #1054).
- **Live view** sends pictures of the window as it changes, for games and other things that don't wait. Every
  picture is a model call (#1067, #1069).
- **Away mode** lets a task from your phone or a schedule use the computer; its questions come to Flight Deck
  and Telegram (#1025).
- **Record what I do**: show a task once, and an agent does it again with what changes each time (#1022).
- **Talk to it** and hear a sentence when it's done. By default it listens while you hold the key, and
  answers aloud only when you asked by voice (#1024, #1037, #1039, #1040).
- **Go live**: stream the window an agent works to Twitch, YouTube, Facebook or any RTMP address (#1070,
  #1074).
- **Files both ways**, through one folder in your Downloads (on by default), and *"send me a picture of that
  window"* from another chat (#1030, #1076).
- **Add to a task while it runs**, and copy a run's log (#1068, #1071).

### Getting the apps

- **[Captain for Mac 0.2.0](https://github.com/kstevica/captain-claw/releases/tag/mac-v0.2.0)**
  for macOS 14 or later, Apple silicon and Intel.
- **[Captain for Windows 0.2.0](https://github.com/kstevica/captain-claw/releases/tag/win-v0.2.0)**
  for 64-bit Windows; tried on Windows 11. It's a small app beside the clock, not the desktop app that installs
  Flight Deck.
- Your deck links to both under **Connections → Browser**.
- Neither app is signed with a certificate yet, so the first time you open it the system stops you. On a Mac,
  press **Open Anyway** in System Settings → Privacy & Security. On a PC, choose **More info → Run anyway**.
- Coming from Captain for Mac 0.1.1? macOS asks for the app's permissions again.

The [devices guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/devices-and-channels.md)
goes through every setting.

## Creators: anyone on your team can publish an agent

In 0.9.4 only deck admins could make an agent public. Now an admin can let others do it, inside limits the
deck enforces (#900–#911, #913, #918, #949). It's off until you turn it on under **Console → Settings →
Creators**: **Admins only** (the default), **Selected users** or **Everyone**.

- **Studio**, at `/studio`, is what a creator sees in place of the full app: **New public agent** goes
  through Template, Page, Model, Documents and Publish, from a template or from a description (**Describe it
  → Draft it**). Each agent has its **Public page**, **Chat** and **Training**.
- **A page of their own**, `/u/<handle>`, lists a creator's agents. One access code works across them.
- **Limits by plan**: 1, 5 or 50 public agents, and visitors' replies at once, messages and AI tokens a day.
  A creator's visitors spend from this, not from the creator's own allowance. You can also cap the whole
  deck, and an agent on its creator's own model key isn't held to the token limits.
- **You stay in charge**: terms a creator accepts before publishing, how long visitors' conversations are
  kept, visitors' reports, **Take down…** with a reason, **Suspend…**, and an **Audit log** that never holds
  conversations or codes. **Console → Creators** shows each creator's pages, visitors and spend.
- **Open sign-up with limits** (**Console → Settings → Sign-up**, off by default): a daily cap on new
  accounts, throwaway addresses refused, domains you block, and an optional email confirmation (#941).

See the [Creators and Studio guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/creators-and-studio.md).

## Public pages go where people are

These are in a page's **Settings**, for admins and creators.

- **On your website**: one line of HTML adds a chat bubble to any site, limited to the websites you list if
  you want (#940).
- **Telegram**: give the page its own bot with a token from @BotFather. A visitor presses **Continue in
  Telegram** and keeps the same chat, limits and memory (#940, #948).
- **Voice for visitors**: answers read aloud as they arrive, and voice messages, in 63 languages. It's off by
  default and needs a Soniox key (#967, #968, #972).
- **Write to visitors first**: check-ins from twice a day to once a month, never at night in the visitor's
  time zone and never before they answered the last one. Off by default; visitors can turn them off too
  (#956).
- **Let search engines find it** (off by default), a **Share** button (on by default), and links that preview
  with the agent's name and picture (#925, #963, #964).
- **Your own words while a page is paused** (#966).
- Visitors can **Report this agent** or **Delete my data**, see their own code in the menu, get Word, Excel
  and PowerPoint files, have scans read, and see charts in the chat (#905, #910, #916, #924, #974, #976).

## Agents that ask other agents (A2A)

Captain speaks A2A, the open protocol for agents on different systems (#957, #960).

- **Use an outside agent**: **Connections → A2A agents → Add an A2A agent**, paste the address of its Agent
  Card, **Fetch the card**, and pick which of your agents may ask it. They use the new `a2a` tool.
- **Offer yours**: **Connections → Agent access for Claude (MCP) → Your agents over A2A** lists each
  agent's card address, called with your personal access token. A public page that lets AI agents connect
  has a card too.
- **A visitor's agents can ask each other**, for that visitor only: 30 asks an hour, one step deep. It's on by
  default; a page's owner turns it off with **Your other agents can ask it** (#960, #961).

## Training: bigger reads, and exams in a row

- **Up to 500 documents in one read** (12 before; 100 in Studio), also from the deck's shared folders, with
  search, filters and a reading view. **All of it** reads everything with no token ceiling, and what a read
  finds is no longer capped (#950, #953, #954, #991, #992).
- **A loop of exams**: 2 to 50 exams in a row that **Teach it what it gets wrong** and **Then ask again**. It
  goes on when you close the window; after a deck restart, press **Continue**. **Progress** charts how
  accuracy moves, why answers went wrong and whether the teaching stuck (#951, #952).
- **Pause between parts**, for providers with per-minute limits (#994, #996), and **Reset…**, which takes out
  what an agent was taught so you can start again (#1001).
- **Fairer grading**: a verdict that contradicts itself, or a "made up" detail that is in the documents after
  all, is checked again (#1014).
- **Knowledge search is faster and closer** with hundreds of long documents, and works while indexing goes on
  (#990, #1007, #1009).

## Agents that finish long jobs

- **More steps when the work needs them**: from 70% of its limit an agent can raise its own step limit, up to
  1,000 a turn, while it makes progress. The chat shows it, with what's left to do. Never at Drive
  **Relaxed** (#983).
- **Follow a running script**: its latest line shows in the chat, and a silent one says how long it has been
  running (#1011).
- **Files travel with answers**: when one agent asks another, the files the answer names come along, and one
  that isn't there is flagged (#978, #1035). Files in shared folders get a card in the chat (#988).
- **The agent list says Working…** for agents set to work by another agent, a schedule or a channel (#977).
- **Large CSV files**: a row that doesn't match the header is refused with its line number, and `edit` takes
  files up to 10 MB (#985).

## Replies you can check

- **What was really done on your computer** shows under the reply, counted by Captain and not by the agent:
  *"On your Mac: 5 actions in Numbers, each showed a change"*, or *"Nothing was done on your Mac"* (#1043).
- **An agent that says it did something, with no action behind it, is sent back to do it** (#927, #928, #1041,
  #1042). That catches many made-up claims, not all of them.
- **A tool call a model writes as text** is run or sent back, and no longer ends the turn (#1073).
- **A model that thinks in circles** is stopped and asked again (#1050).

## Chat and Flight Deck

- **Context meter**: a ring in the chat header shows how full the agent's context is. Click it to see what
  fills it and when older messages get summarised (#1036).
- **Today** groups your agents by when you last used them, each with what you talked about and what it can do,
  and there's a **Today** tile on phones (#1078).
- **The libraries' agent filter** groups agents as active, sleeping or offline (#1090).
- **One chat open on two devices** saves each message once (#930).
- **Answers are read once on voice devices** (#973).

## For operators

- **Memory guard**, on by default: an agent whose memory climbs past a quarter of the server's (at least 1 GB)
  is restarted and its owner is told. Change it under **Console → Settings → Agents** (#971).
- **Model relay**, off by default: one LiteLLM for the whole deck in place of one in every agent, about 150 MB
  less for each in our measurements (#943, #944, #946, #947).
- **Idle agents use about half the memory**, because optional libraries load on first use (#942).
- **Two decks under one user account** no longer run each other's scheduled tasks. The second one needs a data
  folder of its own; see [Upgrading](#upgrading) (#936).

## Fixes

- **A question with an apostrophe** (*"What's the client's notice period?"*) finds its documents again (#1005).
- **Exams lost questions** when a model's answer was cut off (#1000).
- **Nudges came back in new words**; repeats are dropped now, and nudges keep a gap (#919).
- **Results and hand-overs reach agents with long sessions** (#929), and a hand-over a busy agent didn't take
  no longer says it was delegated (#1035).
- **Scheduled inbox jobs** may archive mail again when you allowed it (#926).
- **"How do I send…" answers and tracking "events"** are no longer flagged as false claims (#931, #932).
- **"I'll run through the list"** is no longer run as a shell command (#989).
- **An Excel sheet that hides every row** no longer takes gigabytes of memory (#969).
- **Paging through one long file** isn't taken for a list to work through (#980), and a few reference links
  aren't either (#1008).
- **Some models saved a placeholder note** in place of a file's text (#1012).
- **A model that sends its reasoning back** no longer overflows its context (#984).
- **Visitors' chats never become goals** in the owner's Course (#937).
- **vast.ai machines** no longer look stuck in "creating" (#959).
- **Voice messages start on iPhone** with read aloud on (#968).
- **In the Docker image, the browser tool starts again.** Its browser was installed where the image's user
  couldn't read it.
- **The Docker instructions and `docker-compose.yml` mount the right folder** for settings, memory and the
  datastore. A mounted folder the container can't write to is now named in its log, with the command that
  fixes it.

## Upgrading

1. **Docker: copy your settings out before you replace the container.** The image keeps settings, memory and the
   datastore in `/home/claw/.captain-claw`, but our instructions and `docker-compose.yml` mounted
   `/root/.captain-claw`. If you followed them, that data goes when the container is removed. First:

   ```bash
   mkdir -p docker-data/home-config
   docker stop <container>
   docker cp <container>:/home/claw/.captain-claw/. ./docker-data/home-config/
   ```

   Then mount that folder at `/home/claw/.captain-claw`. With Docker Compose, do this before the next
   `docker compose up`. On Linux the folder also needs its owner set. The
   [Docker guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/getting-started.md#replacing-a-container-from-before-095)
   has both.
2. **Stand-alone `captain-claw-web` and Docker: open the sign-in link once.** A server whose `web.host` isn't
   this machine only, with no `web.auth_token`, makes a token at its first start and prints *"No
   web.auth_token is set, so this server made its own"* with a link.
   - Read it in the terminal or with `docker logs <container>`, and open it once in each browser. From another
     machine, put the server's address in place of `localhost`. The sign-in lasts 90 days.
   - Programs that call the server, `/v1` included, add `?token=…`. So does a Flight Deck you connected to it
     by hand.
   - The token is kept in the file `web_token` beside the sessions database. In Docker that's
     `/data/sessions`: mount it, or a new container makes a new token.
   - To choose your own, set `web.auth_token`. Behind a proxy that signs people in, `web.allow_no_token: true`
     turns this off. On this machine only, a server reached under another name needs that name in
     `web.allowed_hosts`.
3. **Two decks under one user account:** the second refuses to start without its own `FD_DATA_DIR`. Set it in
   that deck's `.env` before you update. If that deck has saved sign-ins, copy
   `~/.captain-claw-fd/data_key` into the folder first.
4. **Update the code** (`git pull` + `pip install -e .`, or **Console → Updates**; installed desktop apps
   update themselves), **restart Flight Deck, then every agent**, and **hard-refresh** every browser tab.
   Tables and columns are added on start; there are no migrations to run. An agent's first start builds two
   indexes over its memory, once, which can take a while when the memory is large.
5. **Soniox, before 15 January 2027:** from that day Soniox refuses connections made the old way, and a deck on
   0.9.4 or earlier loses live speech. Update, then run `pip install -U "soniox>=2.10.0"`, since updating the
   deck doesn't touch optional packages (#1038).
6. **Reload Captain for Chrome** (0.13.0 → 0.14.0): **Connections → Browser** → download it, unzip it over the
   folder Chrome loaded, then **Reload** in `chrome://extensions`.
7. **Defaults that change:**
   - The memory guard is on. Agents in Docker containers aren't covered by it.
   - A deck already open to sign-up takes at most 100 new accounts a day and refuses throwaway addresses.
   - Everyone who isn't an admin has a daily allowance for training agents.
   - Public pages show a **Share** button, and a visitor's agents may ask each other.
   - Requests from Captain for Mac and Captain for Windows think at **Low**, unless the agent has a level of
     its own.
   - An agent Flight Deck starts listens for the global hotkey only if its own config turns it on
     (`tools.screen_capture.hotkey_enabled`).
8. **Back up** `knowledge-bases/` in the deck's data folder, along with the data key.
9. **A reverse proxy with a list of paths** needs `/u/`, `/studio`, `/verify`, `/robots.txt`, `/sitemap.xml`,
   `/llms.txt` and `/fd/a2a/`.
10. **New in the config**: `web.allow_no_token`, `web.allowed_hosts`, `drive.max_turn_steps`,
   `memory.max_knowledge_file_bytes`, `autonomous_work.repeat_window_hours`,
   `autonomous_work.nudge_min_gap_minutes`; `tools.edit.max_file_bytes` is now 10 MB. **New environment
   variables** (all optional): `FD_LLM_RELAY`, `FD_AGENT_MEMORY_LIMIT_MB`, `FD_AGENT_MEMORY_TICK_S`,
   `FD_A2A_BLOCK_SECONDS`, `FD_SETUP_PAUSE_S`, `FD_WIN_APP_URL`, `SONIOX_STT_WS_URL`,
   `SONIOX_STT_RT_MODEL`. `FD_SETUP_TOKENS_PER_MIN` is retired.
11. **91 built-in tools** (90 in the desktop app): new are `mac` and `a2a`.

## Pull requests

- **Knowledge bases**: #993, #995, #997–#999, #1002–#1004, #1006, #1010
- **Agents that use your computer**: #1015–#1031, #1033, #1034, #1037–#1040, #1044, #1046–#1049, #1051–#1072,
  #1074–#1077, #1079
- **Captain for Windows**: #1081–#1089
- **Creators, Studio and sign-up**: #900–#911, #913, #918, #941, #949
- **Public pages**: #916, #917, #924, #925, #939, #940, #948, #955, #956, #958, #963, #964, #966–#968, #970,
  #972, #974, #976
- **A2A**: #957, #960, #961
- **Training, exams and knowledge search**: #912, #950–#954, #990–#992, #994, #996, #1000, #1001, #1005, #1007,
  #1009, #1013, #1014
- **Long jobs, files and agents working together**: #977–#989, #1008, #1011, #1012, #1035
- **Replies you can check**: #927, #928, #931, #932, #1041–#1043, #1050, #1073
- **Chat and Flight Deck**: #930, #938, #1036, #1078, #1090
- **For operators**: #936, #942–#944, #946, #947, #971
- **Security**: #1091
- **Fixes**: #919–#923, #926, #929, #933–#935, #937, #959, #969, #973
- **Tests**: #914, #915, #945, #962, #965, #975

Full list: [github.com/kstevica/captain-claw/pulls?q=is:merged](https://github.com/kstevica/captain-claw/pulls?q=is%3Apr+is%3Amerged+merged%3A2026-12-08..2026-12-25)
