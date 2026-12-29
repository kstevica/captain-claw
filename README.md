# Captain

### AI agents that do the work, on your own computer

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENCE)
[![Version](https://img.shields.io/badge/version-0.9.5-purple)](docs/guide/whats-new.md)

An agent is a helper for one job: your inbox, research, a weekly report. Pick a ready-made one, tell it what you need in plain words, and get the finished thing back. Captain is free and open source, and it works with the AI model you choose.

Want every feature in detail? Read the **[comprehensive README](README_COMPREHENSIVE.md)**.

<p align="center">
  <img src="docs/screenshots/today.webp" width="85%" alt="Captain's Today page with made-up data: one reply waiting for approval, today's priorities, and what the agents handled on their own">
</p>

## Install

You need **Python 3.11 or newer** (check with `python3 --version`) and a key from an AI provider, or a local model.

### With pip

```bash
python3 -m venv captain
source captain/bin/activate        # Windows: captain\Scripts\activate
pip install captain-claw
flight-deck
```

### With git clone

```bash
git clone https://github.com/kstevica/captain-claw.git
cd captain-claw
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
flight-deck
```

Then open **http://localhost:25080**:

1. **Create your account.** It stays on your computer.
2. Press **Create a tier set**, pick your AI provider and paste its key. For a local model, choose **One model**.
3. Press **Switch to user view**, then **New agent**, and pick one.
4. Tell it what you need.

> **pip says "No matching distribution found"?** Your Python is older than 3.11. The one that comes with macOS is.

Rather not use a terminal? There's a **[desktop app for Mac and Windows](https://captain-claw.com/download)**. Docker and servers are in **[Getting started](docs/guide/getting-started.md)**.

## What you can do with it

**1. Start with a ready-made agent.** There are 132 to pick from, for work and for your own life: a researcher, an inbox manager, a data analyst, an editor. **[See them](docs/guide/flight-deck.md#archetypes)**

**2. Get finished files, not just answers.** Ask for a spreadsheet with working formulas, a Word document, slides, a PDF or a chart. Everything your agents make is in one library you can search. **[What agents can make](docs/guide/agents.md#91-built-in-tools)**

**3. Put it on a schedule.** A briefing every morning, a price check every Monday, a report every Friday. The result comes to your chat, your email or Telegram. **[Scheduled tasks](docs/guide/flight-deck.md#the-kiosk-and-simple-layout)**

**4. Hand over your inbox.** It reads your mail, tells you what needs an answer and writes the replies as drafts. It can't send email until you allow it. Most mailboxes need only an address and a password (IMAP); connecting Gmail or Outlook directly takes a one-time setup. **[Agents in your inbox](docs/guide/devices-and-channels.md#agents-in-your-inbox)**

**5. Teach it your documents.** Add your handbook, contracts or notes and it answers from them. Then give it an exam, and see what it got wrong and why. **[Teach an agent](docs/guide/flight-deck.md#onboarding)**

**6. Let it use your browser and your apps.** It reads pages you're signed in to, in your own Chrome, and it can work the apps on your Mac or PC. That part is off until you turn it on. It asks you for each app, and again before it sends, deletes or pays. **[Chrome](docs/guide/devices-and-channels.md#captain-for-chrome)** · **[Mac and Windows](docs/guide/devices-and-channels.md#getting-captain-for-mac-and-captain-for-windows)**

**7. Reach it from your phone.** Message your agent on Telegram or WhatsApp, send it a photo or a file, and get the answer there. It's the same conversation you have on your computer. **[Set up a channel](docs/guide/devices-and-channels.md#chat-channels)**

**8. See what it really did.** Every action goes on a record you can read. When an agent says "I sent it", Captain checks that against the record. **[Tasks](docs/guide/flight-deck.md#the-taskboard)** · **[Activity](docs/guide/flight-deck.md#activity-and-audit)**

**9. Keep it yours.** Captain runs on your computer and your files stay there. What an agent works on goes to the AI provider you pick, or stays with you on a local model. You can also have names and numbers hidden before a model sees them. **[Models](docs/guide/agents.md#multi-model-support)** · **[Hide private data](docs/guide/anonymization.md)**

| Pick an agent | Put it on a schedule |
|---|---|
| ![The Agent store: Deep Researcher, Inbox & Calendar Manager, Data Analyst, Editor and Computer User](docs/screenshots/agent-store.webp) | ![Scheduled tasks: a morning briefing on weekdays at 8, with each day's result and where it was delivered](docs/screenshots/scheduled.webp) |

## When one person isn't enough

Captain also runs for a **[team](docs/team-deployment.md)**, with an account for each person, and can give an agent **[a page of its own](docs/guide/public-agents.md)** for your customers. Developers get **[coding agents](docs/guide/flight-deck.md#crew)**, **[MCP and an API](docs/guide/botport-and-mcp.md)**, and much more in **[all the guides](docs/guide/README.md)**.

## Learn more

- **[The comprehensive README](README_COMPREHENSIVE.md)**: every feature in detail, with more pictures
- **[Watch the complete guide](https://www.youtube.com/watch?v=VehoeF9ewdQ)** on YouTube
- **[Getting started](docs/guide/getting-started.md)**, step by step
- **[What's new](docs/guide/whats-new.md)**, every release
- **Updating from a version before 0.9.5?** Read the **[security notes](release-notes/RELEASE_NOTES_0.9.5.md#security-update-stand-alone-servers-and-docker)** first, and from before 0.9.3 **[these too](release-notes/RELEASE_NOTES_0.9.3.md#security-update-now)**.

## Star Captain

If Captain is useful to you, a star helps other people find it.

<p align="center">
  <a href="https://github.com/kstevica/captain-claw"><img src="https://img.shields.io/github/stars/kstevica/captain-claw?style=for-the-badge&logo=github&label=Star%20Captain&color=gold" alt="Star Captain on GitHub"></a>
</p>

[![Star History Chart](https://api.star-history.com/svg?repos=kstevica/captain-claw&type=Date)](https://star-history.com/#kstevica/captain-claw&Date)

## License

[MIT](LICENCE)
