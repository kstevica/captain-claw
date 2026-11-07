# 16 · The Line and notifications

**Length:** about 3½ minutes · **Part 4: Your work in one place** · Essentials ★

## Synopsis

Your agents also work when you're not watching: scheduled reports, replies, nudges, proposals. The **Line** is one timeline of all of it, so nothing they do on their own goes unseen. The **bell** shows only what needs you.

- **The bell:** what's waiting for you, such as a failed task or a proposal to approve, with Approve and Reject right there.
- **The Line:** day by day, with filters, and pills for what failed or needs you.
- **Acting on an item:** hand it to an agent ("Look into it") and the answer comes back on the Line. Approve a proposal, and its result lands a moment later.
- **Channels:** have the Line reach you on Telegram or WhatsApp, for everything or only what needs you. A daily summary is one click away.

## By the end, you can

- Tell the bell from the Line.
- Read the Line and filter it.
- Hand an item to an agent and read its answer.
- Approve or reject a proposal.
- Choose where the Line reaches you.

## Before you watch

Chapter 3, which introduces the Line and the bell.

## If you don't see it

- **No proposals:** your deck's Autonomous Work isn't proposing anything for you.
- **Telegram / WhatsApp say "isn't linked":** connect them first (Chapter 18).

## Demo state (for the recording)

- `seed_line.py` writes three days of Line for Maya:
  - inbox digests, a sent email, a nudge and a finished hand-over;
  - a **failed** "Weekly invoice check";
  - a question already asked on the Line, with its answer;
  - a **proposal** waiting for approval: update the open tenders table.
- Approval runs without the judge (`judge_mode: human`), so the agent's reply becomes the "Done" item.
- The Line's agent is the Inbox Assistant.
