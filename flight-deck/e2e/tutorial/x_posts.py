"""Posts for X: one per short clip, with its link in the first reply.

    python x_posts.py   →  docs/tutorial/x-posts.md   every post, ready to paste
                           .out/x/<clip>.srt          captions to add to each video on X

The clips are .out/streams/<video>/<clip>.mp4 (make_streams.py): 1080p H.264, which
X takes as they are. Each post fits X's 280 characters as X counts them (a link is
23, an emoji or a symbol like € or • is 2), hashtags included.

The first reply links to that clip's minute in the full video. Set YT_USER_URL /
YT_ADMIN_URL to the uploaded videos' links and run again to fill them in; the
minutes come from the joined streams, so run this again after make_streams.py
whenever a chapter is re-recorded.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from make_streams import DOCS, HERE, REPO, STREAMS, captions, chapter_of, duration, stamp, title_of

OUT = HERE / ".out" / "x"
GITHUB = "github.com/kstevica/captain-claw"
LIMIT = 280
PHONE_LIMIT = 140  # seconds: what the phone apps take from a free account

# One post per clip. Hook first (the line people see), what it does in plain words,
# one or two hashtags as labels: X's ranking doesn't use them.
POSTS = {
    "01-welcome": """Meet Captain: AI agents for your whole team, on a server you run.

Ask one, and it does the work. Everything it makes is kept and easy to find. Everything it was asked is on one board, so nothing slips.

Open source. Two full tutorials are out today.

#AIAgents #OpenSource""",

    "02-getting-in": """Getting a whole team onto AI agents shouldn't take a training day.

An invite email, a password you choose yourself (it never travels by email), and a short guide: your first agent, your mail, your chat apps.

#AIAgents #SelfHosted""",

    "03-finding-your-way": """One screen for a whole team of AI agents.

Green dot: ready. Amber: working. Blue: a reply is waiting.
The Line: everything they did on their own.
The bell: only what needs you. If it's quiet, nothing does.

#AIAgents #OpenSource""",

    "04-your-first-agent": """You don't build an AI agent from scratch.

Pick a role (researcher, editor, tender writer, accountant…), give it a name, and it's running in seconds with the right tools and model.

Or describe the job in your own words, and Captain plans the whole team.

#AIAgents #NoCode""",

    "05-talking-to-your-agent": """An AI agent you can actually check.

While it works, Activity shows every step: what it looked up, what it drew, what it wrote. Click a step to see exactly what came back.

Nothing happens out of sight.

#AIAgents #OpenSource""",

    "06-when-the-agent-needs-you": """What happens when an AI agent needs a decision?

It asks, and waits. Pick an answer and it carries on.

Thought of something while it's busy? Write it anyway: it goes the moment the agent is free, or at its very next step if it can't wait.

#AIAgents #Productivity""",

    "07-topics-and-lanes": """One AI agent, three conversations at once, none of them mixed up.

Lanes run side by side. Topics run one after another, and you can pick any of them up again later.

Scheduled jobs get a lane of their own, so they never land in the middle of your chat.

#AIAgents #LLM""",

    "08-the-queue": """Stop waiting for your AI agent to finish before you ask the next thing.

Paste a list, and every line becomes a task in its queue.
Auto: it works through them alone.
Step by step: you check each answer first.

Reorder, retry, undo. ⌘J opens it.

#AIAgents #Productivity""",

    "09-your-way-of-working": """Teach an AI agent how YOUR company works, from your own documents.

Drop in your writing guide, rates and process. It turns them into rules, skills and facts, points out where they contradict each other, and nothing reaches the agent until you've checked it.

#AIAgents #RAG""",

    "10-lessons-and-practice": """Correct your AI agent once, and it sticks.

Captain sees when a message reads like a lesson and offers to save it. The agent notices corrections too, and asks first: nothing is learned without your yes.

Then try it on a real request, in private.

#AIAgents #LLM""",

    "10b-exams": """How do you know your AI agent really learned your documents?

Give it an exam. Questions written from its own documents, each graded against the section it came from.

9 out of 10. You see why it missed one, and one click turns the right answer into a lesson.

#AIAgents #Evals""",

    "11-instructions-model-identity": """Everything that shapes how an AI agent works, in one menu:

what it remembers, the skills it follows, its instructions, how hard it thinks (low to max), the model it runs on, and who it is to the rest of your agents.

All yours to change.

#AIAgents #LLM""",

    "12-keeping-agents-tidy": """Eight AI agents and counting. How do you keep them in order?

Groups with colours, pins, search, and a power switch: an agent that's off costs nothing, and keeps everything it learned.

#AIAgents #Productivity""",

    "13-files-data-folders": """Stop scrolling through chats for the file your AI made.

Everything your agents make lands in one library, each file with a short summary, searchable by what's inside.

Tables export to Excel. Shared folders work for people and agents alike.

#AIAgents #Productivity""",

    "14-scheduled-tasks": """Some work should just happen every morning, without you asking.

Put an AI agent on a timer: daily, weekdays, weekly, every few hours. The result goes to its chat, your email or Telegram.

Here: a 7:30 price check that found two new tenders.

#AIAgents #Automation""",

    "15-the-taskboard": """"I sent the email." Did it, though?

Captain's Taskboard checks what your AI agents say they did against what was actually recorded. Agent says it sent an email and nothing went out? The task says: Not proven.

Every task, sorted by whose move it is.

#AIAgents #LLM""",

    "16-the-line": """Your AI agents keep working when you're not looking. Here's how you stay on top of it.

The Line: everything they did on their own, day by day.
The bell: only what needs you.
Proposals: the agent asks before it acts. Approve, and it does.

#AIAgents #Automation""",

    "17-connecting-accounts": """Let your AI agents into your Gmail, Calendar and Drive, with one connection.

The accounts stay yours: other people's agents never see them.

#AIAgents #Gmail""",

    "18-telegram-whatsapp": """Talk to your AI agents from Telegram and WhatsApp.

Your team gets one bot, you pick which agent answers you, and the chat shows up in the deck too.

Agents can read your chats if you let them. Sending in your name stays off unless you turn it on.

#AIAgents #Telegram""",

    "19-captain-on-your-phone": """Your whole team of AI agents, in your pocket.

Every agent is a card: tap it to chat. Lanes, topics, the queue and files all work on a phone, and there's an Android app.

#AIAgents #Android""",

    "20-beyond-the-deck": """Reach your AI agents from wherever you already work:

• Chrome: send it the page you're on
• Mac: hold fn and it reads your screen
• Claude Desktop and Claude Code
• Your CRM or shop, each with its own key

#AIAgents #ClaudeCode""",

    "21-profile-and-account": """AI agents work better when they know who they're working for.

Tell them once: your company, a few links, a one-pager. Captain drafts your profile from them, you read every word, and every agent picks it up on its next turn.

#AIAgents #Productivity""",

    "22-activity-backups": """"It said it saved the table." Here's the write.

Activity lists every tool call your AI agents made, with exactly what went in.

Backups run daily or weekly, restore an agent as it was, and every export is signed. Its keys never go in the file.

#AIAgents #SelfHosted""",

    "23-crew": """Real coding agents working for you, and nothing lands without your yes.

Say what to do, watch Claude Code work step by step, steer it, then see what git shows, not just what the agent says.

Merge it, open a pull request, or throw it away.

#ClaudeCode #AIAgents""",

    "24-crew-projects-sites": """Your coding agent built a page. Now put it on the web.

Crew projects come with a terminal in the browser, and Live sites gives anything a task made an address of its own.

Stop it, start it again, or take it down for good.

#ClaudeCode #WebDev""",

    "25-custom-tools": """LLMs are bad at exact counts, dates and sums. Don't make them guess.

Describe a tool in a sentence. A coding agent builds it, tests included. Your agents call it from any chat.

Working days, Dec 21 to 31? 8: Christmas and the weekend skipped. Every time.

#AIAgents #ClaudeCode""",

    "a01-what-an-admin-does": """Running AI agents for a whole team? This is the admin side of Captain:

models and keys in one place, people and their accounts, what their agents start from, a tamper-evident record of everything the agents did, and updates.

Self-hosted and open source.

#SelfHosted #AIAgents""",

    "a02-starting-a-deck": """Your team's own AI agent platform, on your own server:

pip install captain-claw, three lines in a .env file, then flight-deck.

It listens on port 25080. Put HTTPS in front of it, and your team can sign in.

#SelfHosted #OpenSource""",

    "a03-the-admin-console": """The admin console of a self-hosted AI agent deck.

Whatever needs you comes first, with a button to deal with it. Then the numbers: people, running agents, today's messages, a month's spend. And what's still left to set up.

#SelfHosted #SysAdmin""",

    "a04-the-teams-models": """Give your whole team AI models in a minute.

Pick a provider and paste one key. Captain checks it and fills every tier with current models: the strongest for reasoning and code, an everyday one, a fast one.

Your team uses the key without ever seeing it.

#AIAgents #SelfHosted""",

    "a05-naming-the-deck": """Make your team's AI deck your firm's own: your logo, your name, your sign-in page.

Then tell every agent who you are, once: what the company does, how it writes, the house rules. Every agent has it on its next turn.

#AIAgents #SelfHosted""",

    "a06-bringing-in-your-team": """Three ways to bring your team in:

• an invite email, sent from your own Gmail or Outlook
• a link that works once, for 7 days
• a waitlist when sign-up is closed: people apply, you approve

Everyone chooses their own password.

#SelfHosted #SysAdmin""",

    "a07-looking-after-accounts": """Looking after a team's AI accounts:

who signed in when and what they used, who's hit today's limit, a plan or role changed at once, a new password with a sign-out everywhere, and a hand with someone's agent when it needs one.

#SysAdmin #SelfHosted""",

    "a08-user-view-and-agents": """Give your team the simple view: their agents, their chats, and nothing to trip over.

Agents can run as containers, and quiet ones go to sleep to free the server's memory, waking the moment they're needed.

#SelfHosted #SysAdmin""",

    "a09-plans-limits-spend": """Keep your team's AI spend where you want it.

Daily limits per plan. Model spend by person and kind of run. Someone hit the limit? Reset their day, or give them a free reset to use themselves.

Or let people bring their own API keys.

#AIAgents #FinOps""",

    "a10-keeping-in-touch": """Rolling out AI to a team? The hard part is the people who never start.

Captain shows who's active, who's gone quiet, who never began, and who you haven't written to. Ask for feedback right from your own mailbox.

#AIAdoption #AIAgents""",

    "a11-archetypes": """Ready-made AI agents, written for YOUR firm's work.

Say who they're for, attach something about your company, and choose how many. Captain drafts the roles, writes each one's instructions, and you publish them to the whole team.

#AIAgents #SelfHosted""",

    "a12-google-microsoft": """Set up Gmail and Calendar for a whole team's AI agents, once.

One OAuth client, and you choose what agents may do: read, draft, send, use the calendar. Then everyone connects their own account in one click.

Microsoft 365 works the same way.

#GoogleWorkspace #SysAdmin""",

    "a13-telegram-whatsapp": """One Telegram bot for the whole team's AI agents.

Approve each person yourself, or let them through automatically. Then everyone talks to their own agent from Telegram.

#Telegram #AIAgents""",

    "a14-shared-tools-and-keys": """Share an MCP server once, and every AI agent on the deck can use its tools.

Team keys work the same way: one key for everyone who has none of their own. A member's own key always wins.

#MCP #AIAgents""",

    "a15-crew-and-custom-tools": """Coding agents on your server, with an admin in charge.

Choose who may run them, how many at once, and who gets a terminal. Tools offered to everyone wait for your approval, and on Linux every tool can be held to a sandbox.

#ClaudeCode #SysAdmin""",

    "a16-audit": """Every tool call every AI agent on your deck makes, each sealed to the one before it.

One check proves nothing was changed, added or taken out. Filter it, export it, and even removals are on the record.

An audit log you can actually trust.

#AIGovernance #AIAgents""",

    "a17-updating-the-deck": """Updating a self-hosted app, without the 2 a.m. fear.

Captain tries the new version first, so a broken one never goes live. Everyone gets a countdown, the deck restarts, and if it hadn't come up, it would have gone back by itself.

#SelfHosted #DevOps""",

    "b1-botport": """AI agents on one company's deck, working with agents on another's.

BotPort connects decks with a join code. You choose which agents others may use, from where, how many at once, for how long, and never a shell. A remote request can't send email.

#AIAgents #MultiAgent""",

    "b2-admin-extras": """Link a folder on the server to your AI agents: the files stay where they are, read-only or writable.

And as admin, your own coding agents can put a whole web app online, not just a page.

#SelfHosted #AIAgents""",

    "b2b-captain-swarm": """Captain Swarm: many attempts at a document, a task or your habits, each one measured, and only real gains kept.

Admin-only while it's being tested.

#AIAgents #MultiAgent""",
}

# Clips too short or too tied to the one before to stand alone: a reply under it.
THREAD = {
    "02b-create-account": ("02-getting-in", "Some decks let people create their own account, too."),
    "17b-connected-accounts": ("17-connecting-accounts", """Then decide what they may do. Drafts only, so nothing leaves without you. Or send, but only to the people you list, and only so many a day.

Outlook works the same way, and any other inbox through IMAP."""),
    "a02b-first-admin": ("a02-starting-a-deck", "An empty deck asks for its admin: the first account. Then it starts you on the team's models."),
    "a09b-recent-activity": ("a09-plans-limits-spend", "And every reset, agent start and admin action is listed, newest first."),
    "a11b-changing-company-archetypes": ("a11-archetypes", "Edit one, and the change reaches everyone. Or draft them from your own documents the same way."),
}

# Strongest first: a hook a stranger stops for. Pin the first; then one or two a day.
FIRST = ["01-welcome", "25-custom-tools", "15-the-taskboard", "10b-exams", "23-crew", "09-your-way-of-working",
         "a16-audit", "04-your-first-agent", "05-talking-to-your-agent", "a04-the-teams-models"]

URL = re.compile(r"https?://\S+|\b(?:[\w-]+\.)+(?:com|io|ai|dev|org|net|be)\b(?:/\S*)?", re.I)


def weight(text: str) -> int:
    """Length as X counts it: links 23, Latin text and common punctuation 1, the rest 2."""
    n = 23 * len(URL.findall(text))
    for ch in URL.sub("", text):
        cp = ord(ch)
        n += 1 if cp <= 4351 or 8192 <= cp <= 8205 or 8208 <= cp <= 8223 or 8242 <= cp <= 8247 else 2
    return n


def offsets(video: str) -> dict[str, float]:
    """Where each clip starts in the joined video."""
    listing = STREAMS / video / "parts.txt"
    if not listing.exists():
        sys.exit(f"no {listing}: run make_streams.py {video} first")
    t, out = 0.0, {}
    for line in listing.read_text().splitlines():
        part = Path(re.match(r"file '(.*)'", line).group(1))
        out[part.stem] = t
        t += duration(part)
    return out


def link(video: str, seconds: float) -> str:
    url = os.environ.get(f"YT_{video.upper()}_URL", "").strip()
    if not url:
        return f"[{video} video]?t={int(seconds)}"
    return f"{url}{'&' if '?' in url else '?'}t={int(seconds)}"


def reply(video: str, stem: str, at: float) -> str:
    if stem == "01-welcome":
        return (f"The user guide (59 min): {link('user', 0).removesuffix('?t=0')}\n"
                f"The admin guide (21 min): {link('admin', 0).removesuffix('?t=0')}\n\n"
                f"Open source, MIT: {GITHUB}")
    guide = "the full tutorial" if video == "user" else "the admin guide"
    return f"This part of {guide}, at {stamp(at, False)}: {link(video, at)}\n\nOpen source, MIT: {GITHUB}"


def block(text: str) -> str:
    return f"```text\n{text}\n```"


def build() -> str:
    starts = {v: offsets(v) for v in ("user", "admin")}
    OUT.mkdir(parents=True, exist_ok=True)
    problems, sections = [], []
    for video in ("user", "admin"):
        for stem, at in starts[video].items():
            if stem in THREAD:
                continue
            if stem not in POSTS:
                problems.append(f"{stem}: no post written")
                continue
            clip = STREAMS / video / f"{stem}.mp4"
            length = duration(clip)
            chapter = chapter_of(stem)
            title = title_of(chapter[1], video) if chapter else stem
            note = (f" · over 2:20: post it from x.com on a computer (or with Premium)"
                    if length > PHONE_LIMIT else "")
            lines = [f"### {title}", "",
                     f"`{clip.relative_to(REPO)}` · {stamp(length, False)}{note}  ",
                     f"Captions: `{(OUT / f'{stem}.srt').relative_to(REPO)}`", "",
                     block(POSTS[stem]), f"{weight(POSTS[stem])}/{LIMIT}"]
            for child, (parent, text) in THREAD.items():
                if parent == stem:
                    child_clip = STREAMS / video / f"{child}.mp4"
                    lines += ["", f"Reply 1, with `{child_clip.relative_to(REPO)}` "
                                  f"({stamp(duration(child_clip), False)}) attached:", block(text),
                              f"{weight(text)}/{LIMIT}"]
                    srt = captions([child_clip], [0.0])
                    if srt:
                        (OUT / f"{child}.srt").write_text(srt)
            first = reply(video, stem, at)
            label = "Reply 2, with the link:" if stem in {p for p, _ in THREAD.values()} else "Reply with the link:"
            lines += ["", label, block(first)]
            for text in (POSTS[stem], first):
                if weight(text) > LIMIT:
                    problems.append(f"{stem}: {weight(text)} characters")
            if not 1 <= len(re.findall(r"#\w+", POSTS[stem])) <= 2:
                problems.append(f"{stem}: wants one or two hashtags")
            srt = captions([clip], [0.0])
            if srt:
                (OUT / f"{stem}.srt").write_text(srt)
            sections.append((stem, "\n".join(lines)))
    for stem in [*POSTS, *THREAD]:
        if not any(stem in s for s in starts.values()):
            problems.append(f"{stem}: no such clip in the streams")

    by_stem = dict(sections)
    order = FIRST + [s for s, _ in sections if s not in FIRST]
    titles = {s: by_stem[s].splitlines()[0].removeprefix("### ") for s in order}
    head = f"""# Captain clips on X

{len(sections)} posts, one per clip ({len(THREAD)} more clips go as a reply under the one before). Each post fits {LIMIT} characters as X counts them, hashtags included.

How to post them for reach:
- **Attach the clip itself.** Native video plays in the feed; a YouTube link doesn't.
- **Put the link in the first reply, never in the post.** Posts with links reach fewer people. Each post below has its reply ready, linking to that minute of the full video.
- **One or two hashtags, at the end.** X's ranking doesn't use them; they only label the post. More looks like spam.
- **Answer every reply in the first hour.** Replies count far more than likes, and early ones decide how far a post goes.
- **One or two a day, not all at once.** Start with the ten below, and pin the first.
- **Add the captions.** Most people watch with the sound off. When you attach a clip on x.com, open Edit on the video and upload its .srt.
- **Clips over 2:20:** the phone apps take 2:20 from a free account. Post those from x.com on a computer (reports say free accounts go to about 10 minutes there), or with Premium.
- **The links:** once the videos are on YouTube, run `YT_USER_URL=… YT_ADMIN_URL=… python x_posts.py` to fill them in.

The people, companies and data in the clips are made up for the demo.

## Post these first

""" + "\n".join(f"{n}. {titles[s]} (`{s}`)" for n, s in enumerate(FIRST, 1)) + """

Then the rest, in the order below.

## The posts
"""
    body = "\n\n".join(by_stem[s] for s in order)
    (DOCS / "x-posts.md").write_text(head + "\n" + body + "\n")
    if problems:
        print("\n".join(problems))
    return f"{len(sections)} posts + {len(THREAD)} thread replies → {DOCS / 'x-posts.md'}; captions → {OUT}"


if __name__ == "__main__":
    print(build())
