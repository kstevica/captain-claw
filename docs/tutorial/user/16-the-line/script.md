# 16 · The Line and notifications: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The user view; the **Line** row says "2 waiting for you" | Cursor rests | Your agents keep working when you're not looking: scheduled reports, replies, little nudges. Here's how you stay on top of it. | 8 | The Line row |
| 2 | Click the bell: a failed task and a proposal, with **Approve** and **Reject** | Click | The bell is the short list: only what needs you. Something that failed, or a proposal waiting for your yes. | 8 | The bell |
| 3 | Close the bell; click **Line**; the Line opens: **Today**, **Yesterday**, an earlier day | Click, click; scroll | The **Line** is the whole story: everything the deck and your agents did on their own, day by day. Digests, emails sent, nudges, finished hand-overs. | 10 | Day groups |
| 4 | Filters: **Needs you**, then **Results**, then **All** | Click ×3 | Filter it to what needs you, or to one kind of thing. | 5 | Filters |
| 5 | Open the **Failed** item "Weekly invoice check"; its detail beside the list | Click | Pills tell you what to look at. This scheduled task failed last night. | 6 | Failed pill |
| 6 | Chip **Look into it** → **Hand it over**; "Inbox Assistant is on it…"; its answer appears in the thread | Click, click; wait | Hand any item to an agent with one click. **Look into it**, **Draft a reply**, **What should I do?**, or write your own. The answer comes back right here on the Line. | 11 | The chips |
| 7 | Open the proposal "Update the open tenders table…" (**Approve?** pill): the card **Waiting for your approval**, **Approve** | Click; click Approve | A proposal is an agent asking before it acts. Read it, and approve or reject. | 6 | Approve |
| 8 | A moment later, **Done: Update the open tenders table…** lands at the top | Wait | Approve, and the agent does it. What it did lands on the Line too. | 5 | Done item |
| 9 | **Channels**: WhatsApp and Telegram at **Off / Needs you / Everything**, one agent's chat, the **Daily summary** | Click; hover | And it can reach you elsewhere. Send it to Telegram or WhatsApp, for everything or only what needs you, and set up a daily summary of the whole Line. | 10 | Channels |
| 10 | Back; **Mark all read** | Click | When you've caught up, **Mark all read**. | 3 | — |
| 11 | The user view; the Line row now quiet | Close | That's everything your agents did on their own, in one place. Next: connecting your mail and calendar. | 6 | — |

**Total:** about 1 minute 20 seconds of narration, within 3½ minutes once the handing over and approving play out.

## Notes for the build and the edit

- **Beat 2:** open the bell before the Line. Opening a thread marks it read, which resolves it, and the bell shrinks.
- **Beat 6:** the hand-over prompt contains "from my Line in Flight Deck". Its reply is in `replies/16-line.json`.
- **Beat 8:** approving dispatches the agent in the background. The "Done" item takes a few seconds; the Line polls every 20 seconds, so the scene waits.

## Recorded

`.out/16-the-line/` (`TUTORIAL_KEY_FILE=… SCENES=16 run.sh`), 1:34.

- **The seed:** `seed_line.py` writes the history straight into the deck's databases, so the times are backdated.
- **Approving** dispatches the Proposal Writer for real. Its scripted reply becomes the "Done" item, because the judge is off for Maya (`judge_mode: human`).
- **Channels** shows amber notes on this deck: Autonomous Work isn't running, WhatsApp isn't set up, and Telegram isn't linked. On a set-up deck those lines are green.
