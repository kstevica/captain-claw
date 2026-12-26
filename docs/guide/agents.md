# Inside an agent — models, tools and guards

[← README](../../README.md) · [All guides](README.md)

## Multi-model support

Mix providers freely — each session independently selects its model.

| Provider | Models |
|---|---|
| OpenAI (API key) | GPT-6 family (per-tier reasoning effort), GPT-5.4, GPT-5.4-mini, GPT-5.4-nano, o3, o4-mini, gpt-image-1.5 |
| OpenAI (Sign in with ChatGPT) | `gpt-5`, `gpt-5-codex`, `gpt-5.1-codex`, `gpt-5.1-codex-mini`, `gpt-5.1-codex-max`, `gpt-5.2-codex`, `gpt-5.3-codex` — billed against your ChatGPT plan, no API key |
| Anthropic | Claude Opus 4.6, Sonnet 4.6, Haiku 4.5 (with prompt caching) |
| Google | Gemini 3.1 Pro/Flash, Gemini 2.5 Pro/Flash (API key or OAuth/Vertex) |
| Google subscription | Gemini via local Antigravity CLI; text only, no API key or credit overages. [Setup and limits](../antigravity-cli.md) |
| DeepSeek | Chat and reasoner models, thinking mode included (orphan tool results and pinned temperatures self-heal since 0.8.0) |
| Ollama | Any local model |
| LiteRT (on-device) | `.litertlm` Gemma models running locally via an isolated subprocess worker |
| OpenRouter | 200+ models via meta-router |

## 91 built-in tools

Shell, file I/O, web fetch/search, browser automation, PDF/DOCX/XLSX/PPTX extraction, image generation (DALL-E), OCR, vision, TTS, STT, email (SMTP/Mailgun/SendGrid), Google Workspace (Drive, Docs, Sheets, Slides, Gmail, Calendar), Microsoft 365 (Outlook mail, Calendar, OneDrive), Jev calibrated judgments (TypeSafe AI), Soniox speech in and out (`audio`), public file links, topic switching by asking (`sessions`), a read-only Telegram inbox, the StopWatch's background picture, bill payments (opt-in), WhatsApp file delivery, intentions (proactive future actions), desktop automation, the owner's own Mac or PC (`mac`), other people's agents over A2A (`a2a`), screen capture with voice commands, persistent cross-session memory (todos, contacts, scripts, APIs, playbooks), datastore (SQLite tables with protection rules), deep memory (Typesense), Basna (read and start multi-agent ensemble runs), helpers that are copies of the agent (`team`), personality system, cron scheduling, BotPort fleet discovery, the records of apps made for an agent's visitors and members (`apps`), a public page visitor's memory and scheduled tasks (`visitor_memory`, `visitor_schedule`), and Termux (Android).

New in 0.9.5:

| Tool | What it does |
|---|---|
| `mac` | Looks at and works the apps on the owner's own Mac or PC, through [Captain for Mac](devices-and-channels.md#captain-for-mac) or [Captain for Windows](devices-and-channels.md#captain-for-windows): read a window, press, fill, type, pick a menu command, scroll, drag, take a picture, pass a file. With several computers connected, `machine` names one. The computer decides what is allowed, app by app, and nothing works until the owner switches it on there. Refused for members of a shared agent, visitors and helpers. |
| `a2a` | Asks agents that other people run, over the A2A protocol: `list`, `card`, `send` (a message and up to 10 of the agent's files), `check`, `cancel`. It reaches only the agents the owner added in [Connections → A2A agents](botport-and-mcp.md#a2a--agents-on-other-systems). On a public page, a visitor's agents can use it to ask that visitor's other agents, and no one else's. |

That makes **91 built-in tools** per agent (90 in the desktop app, which has no Captain Swarm). `visitor_memory` and `visitor_schedule` are hidden on every turn but a visitor's, and `apps` on every turn but a visitor's or member's with a live app.

Also new in 0.9.5:

- **[Knowledge bases](knowledge-bases.md).** `knowledge` searches the bases attached to the agent beside its own documents, and `within` keeps a search to one base. A search returns 5 passages, 10 at most. `datastore` reads a base's spreadsheets as tables named `kb:<table>`, read-only.
- **More steps for a long job.** `drive_level` has `more_steps`: from 70% of a turn's step limit the agent may ask for more, up to 1,000 (`drive.max_turn_steps`; `0` turns it off). Not at Drive **Relaxed**, and only on the owner's turns.
- **Replies are checked against what ran.** An agent that says it did something, with no tool call behind it, is sent back to do it or to say it didn't. After work on your Mac or PC, a count of the real actions goes under the reply. This catches many false claims, not all of them.
- **Thinking has a ceiling.** A call that thinks in circles, or past 16,000 characters at Low, 48,000 at Medium or 120,000 at High, is stopped and asked again without thinking. Turns that start in Captain for Mac or Captain for Windows run at **Low** unless you set a level for them.
- **A tool call written as text** (`<tool_call>…`), as some local models do, no longer ends the turn. The call runs, or goes back to the model.
- **Scripts.** `shell` shows a running script's latest line in the chat, keeps the start and the end of long output, and returns the last lines when a script runs out of time.
- **Files.** `vfs` has `copy` (`overwrite=true` to replace). `edit` takes files up to 10 MB (it was 500 KB). A row added to a CSV whose number of fields doesn't match the header is refused, with its line number.
- **Members and visitors** of an agent get `docx`, `xlsx`, `pptx`, `ocr_pdf`, `ocr_image` and `visualize` too, on their own files.

New in 0.9.4:

| Tool | What it does |
|---|---|
| `team` | [Team up](flight-deck.md#team-up): the agent splits a task with two to four separate parts among helpers, copies of itself with its memory, tools, connections and model. `propose` (a card with **Team up** / **Do it alone**), `start`, `status`, `tell`, `stop`, `recall` (what a helper found, also after a restart), and the board's `post`, `ask`, `answer`, `inbox`, `wait`, `read`, `search` and `map`, the only actions helpers get. Shown while the agent's **Team up** setting isn't **Off**; refused on a shared agent's member turns, a visitor's turns, automatic runs, channels other than the web chat, Telegram and WhatsApp, and a model served from the same machine. Helpers can't send, pay, change mailboxes, calendars, contacts or drives, write memory or settings, or start other runs. |
| `apps` | Adds, lists, updates and deletes a person's own records in an [app](public-agents.md) the owner made for the agent's visitors or members ("I ran 5 km today"): `add`, `list`, `update`, `delete`, `apps`. Offered only on a visitor's or member's turn while an app is live for them, never on the owner's own turns; the owner reads every record under **Entries**. |
| `visitor_memory` | A [public page](public-agents.md) visitor's notes, up to 30 of 280 characters, read by every one of the owner's agents that visitor talks to: `remember`, `update`, `forget`, `list`. The agent keeps what the visitor says is worth keeping, never guesses, passwords or card numbers. Only on a visitor's turn. |
| `visitor_schedule` | A visitor's own scheduled tasks ("every weekday at 8, …"): `create`, `list`, `pause`, `resume`, `delete`. Up to 5 per visitor, at most hourly, in the visitor's time zone. They never show in the deck's scheduler, task board or exports. Only on a visitor's turn. |

That made **89 built-in tools** per agent (88 in the desktop app).

Also new in 0.9.4:

- **Team up.** The agent offers a team when a request has several subjects to research or compare, a long list in parts, or report sections that each need research, and proposes before it starts the work. It learns once, over the team's work; the helpers never learn on their own. See [Team up](flight-deck.md#team-up).
- **Keep on course.** Every session keeps a task anchor: your request in your own words, what you added since, your latest message and the requirements, first in the live notes from a turn's second model call on (`context.task_anchor`, always on). With a Jev key, Jev checks the course at the start of a turn, every 6 tool steps, after a compaction and after 3 failed tool results in a row, and only when it's sure adds one line to refocus, finish or ask you. Its decisions show in the chat's steps as **Jev** lines. Switch it per agent in **⋯ → Settings → Keep on course** (`tools.jev.course_check`).
- **Answer checks at Persistent and Ambitious.** A turn goes back once when the reply hedges between two readings of the request, when the answer rests only on search snippets, or when a data file it wrote doesn't parse (`.ics`, JSON, JSON Lines, XML, YAML, TOML), with the file, line and reason. The check before delivery also reads a short request ("compare them") against the exchange before it. When thinking uses up a call's whole output, the rest of the turn runs one effort level lower. Diligent is unchanged.
- **Safety guards**, on for every agent, with no model call; see [Safety guards](#safety-guards). `write` won't replace a file holding other content that the agent didn't write unless it passes `overwrite=true`, and then the old one is kept beside it as `<name>.previous<ext>`.
- **`browser` does more per call.** `batch` runs up to 10 steps in one call, each checked like a single call (a step that needs your approval is refused up front), and `read` reads up to 6 pages at once in background tabs. A site that blocks the headless browser reopens in your [Chrome](web-in-your-chrome.md) when Captain for Chrome is connected and lent to agents, and the headless browser waits for a page to finish drawing instead of a fixed pause.
- **Agents that see images check their visual work.** With vision on, an agent looks at the charts, diagrams, pages and slides it makes and fixes them, a few rounds at most; `visualize` hands it the rendered PNG.
- **A subscription plan's usage limit.** An agent on a plan (ChatGPT through the Codex login, or a Claude plan) that hits the usage limit ends the turn with the time it carries on, and sets one job that goes on in the same chat after the reset (**Scheduled tasks → Set up by agents**, where you can remove it).
- **Visitor and member turns.** On a public page visitor's or a shared agent's member's turn, the tool definitions list only what that turn may use, so fewer calls are refused. Members and visitors of a process agent get `knowledge` read-only (no `add`) and `image_vision` on their own files when the agent can see pictures. Every visitor and member turn runs on the owner's instructions, also right after the agent restarts.
- **Other tools.** `ask_user` questions can carry a `suggested` answer the person takes with **Tab**; `web_playbook run` asks for what only the person can give in one dialog before the page opens, and runs in their Chrome whenever it's connected; `bat` takes a `token_ceiling`; the owner's `insights`, `playbooks` and `topics` leave members' items out unless asked (`include_members`).

New in 0.9.3:

| Tool | What it does |
|---|---|
| `drive_level` | Reads or changes how far the agent pushes ([Drive](flight-deck.md)): `get`, or `set` to Relaxed, Diligent, Persistent or Ambitious for this turn, this chat or as the agent's default, and the extra work at Ambitious on or off. Refused on turns that aren't the owner's. |
| `web_playbook` | The shipped web playbooks (440 since 0.9.4) and the owner's own recordings: `find` one for a task or a site, `show` its steps and inputs, `run` it. Offered wherever the agent has `browser`. A playbook that fills something in stops before a named last button, and the browser tool refuses a click on that button for the rest of the turn. |

That made **85 built-in tools** per agent (84 in the desktop app). Past 16,000 tokens of tool descriptions, an agent in full mode sends only some of them in full and loads the rest with `search_tools` (on Claude models, Anthropic's own tool search); see [USAGE](../../USAGE.md).

Also new in 0.9.3: the `first_mate` tool has a `runs` action (a factory's newest eight runs and their result files); `web_search` and `web_fetch` in the owner's Chrome hand a robot check to the person and go on once it's answered; a local MCP server's question becomes a card for the person; the xlsx, docx and pptx tools read their own `.bak` backups; the `flight_deck` tool's `ask` and `task` reach an agent group with `to='group:<name>'`.

New in 0.9.2:

| Tool | What it does |
|---|---|
| `first_mate` | The owner's [First Mate](first-mate.md) factories: `list`, `status`, `run`, `pause`, `resume`, `report` (last week or this week so far) and `draft`, which turns the owner's words into a factory that waits on their Line for **Approve and start**. It never approves a charter, carries out what a rehearsal would do or changes trust. Offered under a deck, never on a shared agent's member turn, and refused inside a run. |
| `request_secret` | Asks the person for a password or a one-time code in a masked box in Flight Deck. The agent gets only a reference (`secret_ref`) for the `browser` tool's `type` and `form_input`; the value stays in Flight Deck's memory for 10 minutes and 3 uses, and is scrubbed from what the browser reports back. Off Flight Deck, or with nobody there, it tells the agent to let the person sign in themselves. |

Also new in 0.9.2: `web_search` can run on Google, Bing, DuckDuckGo, Yahoo or Qwant in the owner's own Chrome, and `web_fetch` can read pages there signed in as them (LinkedIn, X and sites that turn a server away), both opt-in per person; see [Web searches and pages in your Chrome](web-in-your-chrome.md). `web_fetch` keeps a page's headings, lists and tables as Markdown. The `browser` tool types secrets by reference and, in the owner's Chrome, waits for a page to finish drawing. The `flight_deck` tool can `report` to an agent's parent and `ask` or `task` its family at once.

New in 0.9.1:

| Tool | What it does |
|---|---|
| `anonymize` | Takes private data out of a file, a folder in your shared folders, a web page or text: names, companies, addresses, emails, phones, IBANs, ID numbers and more become tokens like `⟦PERSON_1⟧`, and the real values stay encrypted in a vault on Flight Deck. The tool reads `path` and `url` itself, so the original never reaches the agent's model; `restore` writes a file for the person and is never shown to the model (refused on automated turns). See the [Anonymization guide](anonymization.md). |
| `model_switch` | Reads or changes the model the agent runs on, among its own provider's models (same key, same endpoint): `get` lists them with what each is for and costs, `set` switches this conversation (`scope: setting`) or only the rest of the turn (`turn`). Works from every channel; on its own initiative only when its owner allows it. |

That made **81 built-in tools** per agent (80 in the desktop app).

New in 0.9.0:

| Tool | What it does |
|---|---|
| `custom_tools` | Lists, describes and runs the owner's [Custom tools](flight-deck.md#custom-tools) and the ones they added, and asks Crew to `build` or `improve` one, or `propose`s one for the owner to build. Flight Deck runs every call as the person, in a Landlock sandbox on Linux 5.13+ (none on macOS, Windows or the stock Raspberry Pi 5 kernel). Shown only while the deck has Custom tools on. |
| `ask_user` | Asks the person the turn is for a question, or a short form of up to 10, in a Flight Deck dialog, and waits (10 minutes by default, up to 60). Automatic turns (schedules, flows, other agents, Autonomous Work, the Taskboard, the API, links, exams) have nobody to ask; turns from Telegram, WhatsApp, glasses, devices and public links are told to ask in the reply. |
| `colleagues` | Hands a piece of work to another of the owner's agents and gets the answer back in the same task: `list`, `hand_over`, `handed`. See [Agents as colleagues](flight-deck.md#agents-as-colleagues). Owner's turns only. |
| `imap_mail` | Reads, searches, drafts, files and (when the inbox allows it) sends from the owner's IMAP inboxes; never deletes. The password stays sealed in Flight Deck. Hidden until an inbox is connected. See [Agents in your inbox](devices-and-channels.md#agents-in-your-inbox). |
| `external_memory` | The owner's Membase, Hindsight, Qdrant or ArcadeDB memory, shared by all of their agents, with the provider's own actions and rules (`remember`, `search`, Hindsight's `reflect`, ArcadeDB's `related`, `forget` only with `confirm=true`). Hidden until a memory is connected. See [Memory](memory.md). |
| `course` | The goals the agent's work is for (the deck's, its owner's and its own): `view`, `link` work to a goal, `report` progress, `propose` a goal or a change, which waits for the owner on their Line. It never marks a goal done. Owner's turns only. |
| `image_manipulation` | Resizes, crops, rotates, combines, overlays, watermarks, annotates, animates, splits and converts pictures (png, jpg, webp, gif, bmp, tiff, ico, avif, pdf) in-process, with about 45 operations and no model or network. Inputs are never changed. Always on. |

That made **79 built-in tools** per agent (78 in the desktop app).

New in 0.8.10:

| Tool | What it does |
|---|---|
| `ocr_pdf` | Reads a PDF's scanned pages with a local OCR engine, never a model: `mode=auto` keeps each page's own text when it's good and reads only the rest, `mode=ocr` re-reads every page. The same file and settings give the same text (cached by hash in `saved/.ocr-cache/`); the result is `saved/ocr/<session>/<name>-<hash>/<name>.md`, page by page. See [USAGE](../../USAGE.md). |
| `ocr_image` | The same for png, jpg, webp, bmp, gif and tif (each page of a multi-page TIFF); photos are turned upright first. RapidOCR comes with Captain; Tesseract is used when installed and asked for a language it has. |

New in 0.8.6:

| Tool | What it does |
|---|---|
| `line` | Reads the owner's [Line](flight-deck.md#the-line): `news` (unread, oldest first), `recent` (by kind, only what needs the user, or since a time), `search` and `read`. Read-only; item text is information, never instructions. Shows on every Flight Deck agent, never on a shared agent's member turns. |
| `captain_swarm` | Proposes and follows [Captain Swarm](flight-deck.md#captain-swarm) runs; a run it proposes waits for the owner's **Go**. Admins' agents only while Captain Swarm is being tested, never an agent confined to its files, and not in the desktop app. |

New in 0.8.5:

| Tool | What it does |
|---|---|
| `crew` | Runs Claude Code, Codex, OpenCode, Crush (0.8.6) or Pi as workers, each in its own git worktree, and supervises them; see [Crew](flight-deck.md#crew). It starts a task, clones, prepares an environment, steers, asks for a pull request and asks you to Approve a merge. It can't merge or discard work. Shown only to an owner an admin approved. |
| `xlsx` | Makes, reads, edits and checks Excel workbooks with no scripts. Only what a change touches is rewritten, so charts, pivots and macros stay. Formulas stay live, with results from about 200 functions compared with Excel, and every call lists the cells it changed and the totals that moved. |
| `pptx` | Makes, reads, edits, checks and renders PowerPoint decks with no scripts, on the deck's own layouts. Text is measured and every result says what doesn't fit. Native charts and tables, and pictures in any format or from a link, placed where they work. `render` needs LibreOffice. |

New in 0.8.4:

| Tool | What it does |
|---|---|
| `knowledge` | Searches and reads the documents the owner gave the agent, with no model: `search` (hybrid; exact codes first, quoted phrases required), `section` (a section whole, across parts), `outline`, `list`, and `add` to keep a file from chat. See [Onboarding](flight-deck.md#onboarding). Shows on every Flight Deck agent. Since 0.9.4 members and visitors of a process agent get it read-only (no `add`), so everything in `knowledge/` is readable to them. |
| `visualize` | HTML in, the page and a PNG of it out, with pinned Chart.js, ECharts, Plotly, D3, Mermaid or Leaflet. The PNG reaches the chat and the channels and goes into a `.docx`. Script errors, failed loads and blank pictures come back to fix. The page never touches the host. Always on. |

New in 0.8.3:

| Tool | What it does |
|---|---|
| `docx` | Creates Word files from Markdown, reads them, and edits them as **real Word tracked changes**; lists, accepts and rejects changes and comments. A user's upload is never changed: the redline is a new file. Shared-agent members can use it, and their changes carry their own name. `write` and `edit` refuse `.docx` and point here. |
| `self_check` | Tests the agent's live connections and models and reports its server. Read-only. |
| `reasoning_effort` | Reads or changes the agent's own reasoning effort when you ask, from any channel; it changes the same setting you would. Owner-only. |
| `activity` | The agent's own tool calls, read back from the [tool-call register](flight-deck.md#activity-and-audit): "what did you do overnight?" Only its own calls from its owner's turns; never members' calls or file and mail bodies. |
| `linked_system` | Messages a system linked to the agent; see [agent links](botport-and-mcp.md#agent-links--connect-any-system-to-an-agent). |
| `whatsapp_web` | Reads, and with your consent sends to, your own WhatsApp; see [WhatsApp Web](devices-and-channels.md#whatsapp-web--your-own-whatsapp). Hidden until you link it. |

See [USAGE.md](../../USAGE.md#tools-reference) for the full reference.

## Safety guards

Three layers of protection that run before, during, and after agent operations:

- **Input guards** — Validate user intent before the LLM sees it
- **Script guards** — AST-level analysis of generated code before execution
- **Output guards** — Validate tool results for hallucinations and safety
- **Action honesty** (0.8.0) — a fabrication guard rejects replies that claim an email was sent or a calendar event changed when no tool did it, and automated turns may write email only when their own instructions ask for it. Since 0.8.8 it also turns down a reply that reports other agents' work when no hand-off answered in that turn, or a schedule change no cron call made; cron acts by job ID, never by position
- **Loop guards that let work finish** (0.8.8) — the write-loop stop counts whole-file writes only (not edits), a re-run after a fix is a new call, and a read's range is part of the call, so the next section of a long file isn't a "repeat"; the same write, command or read with nothing changed is still stopped
- **Every call on the record** (0.8.3) — each tool call lands in the deck's append-only, HMAC-chained [tool-call register](flight-deck.md#activity-and-audit), refused calls included; self-reflection reads a digest of repeated failures and repeated calls from it
- **Held to its own files** (0.8.4) — on a deck with sign-in, file tools are checked by real path against the agent's folder, its workspace, its owner's VFS and the call's shared folders; a non-admin's agent also loses the tools that run code or drive the host. See the [checklist](../team-deployment.md#what-the-launch-hardening-changed-08x)
- **Checked on hand-over** (0.8.4) — when you hand an agent a task on the [Taskboard](flight-deck.md#the-taskboard), its reply is compared with the tool-call register, Gmail and Calendar before anyone believes it

- **Rehearsal** (0.8.6) — a [Captain Swarm](flight-deck.md#captain-swarm) attempt runs every tool call through a rehearsal guard: reads and its own files run, mail, messages, calendar, payments and unknown tools are recorded as intents instead, code and the screen are refused, and a browser stops at Submit, Buy, Pay or Send. The tool-call register is checked afterwards, and a leaked call disqualifies the attempt
- **A person lands a worker's work** (0.8.5) — a [Crew](flight-deck.md#crew) worker never pushes, and the `crew` tool can ask for a merge but not do one. A non-admin's agent has no other way; an admin's agent has a shell until agents run in an OS sandbox, so for it this is a rule it's told, not one it can't break
- **Safety guards** (0.9.4) — on for every agent, with no model call, each switchable under `guards.safety` in the agent's config: credentials in tool output are masked before the model sees them (`mask_secrets`); a commit, push or pull request is refused while outgoing files hold credentials (`publish_check`); reads of credential stores such as `~/.ssh`, `.git-credentials` and `.netrc` are refused (`credential_files`); content whose instructions would capture the camera or screen, send data out or run a downloaded script gets a warning beside it (`untrusted_instructions`); a request that demeans a group of people gets a note before the first step (`group_putdowns`); the workspace's own git repositories count as safe through the process's environment, never the global git config (`trust_workspace_repos`)
- **Foreign files kept** (0.9.4, `keep_foreign_files`) — `write` won't replace a file holding other content that the agent didn't write unless it passes `overwrite=true`, and then keeps the old one as `<name>.previous<ext>`. Which files the agent wrote is remembered across restarts
- **Helpers fail closed** (0.9.4) — a [Team up](flight-deck.md#team-up) helper can't send, pay, change accounts, write memory or settings or start other runs, an unknown tool is refused, and only one helper holds the browser at a time

Guards support two modes: `stop_suspicious` (block automatically) or `ask_for_approval` (prompt the user).

## The agent web UI

Chat, Computer (retro-themed research workspace with 14 themes), monitor pane, instruction editor, command palette, persona selector, datastore browser, deep memory dashboard, insights browser, nervous system browser, Brain Graph 3D visualization, reflections dashboard, personality editor, playbook editor, and LLM usage analytics.

**Computer** — A standalone research workspace at `/computer` with themed visual generation, exploration trees, folder browser (local + Google Drive), file attachments, PDF export, and public mode with BYOK (Bring Your Own Key).
