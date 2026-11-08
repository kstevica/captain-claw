# 14 · Scheduled tasks: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Some work should just happen, every morning, without you asking. | 4 | — |
| 2 | **Scheduled** → **Scheduled tasks**: **Morning price check** (every day at 07:30, the Research Assistant): **Next run**, **Delivers to**, **Status**; **History**: two runs, **Delivered**, **Chat** ✓, each with its answer | Click; click | **Scheduled tasks** puts your agents on a timer. This one checks prices every morning at half past seven. When it runs next, where the result goes, and every run it made, with what it said. | 14 | The tile; Next run; History |
| 3 | **New task**: the ideas (**Morning briefing**, **Weekly inbox digest**, **News watch**, **Check-in reminder**); "List new public tenders for logistics consulting in Denmark, with their closing dates."; **Research Assistant**; **Weekdays** at 08:00; "Next: Tomorrow, 08:00, then…" | Click; type; click ×2 | **New task**: describe the job, or start from an idea. Pick the agent, and when: every day, weekdays, weekly, every few hours, or once. You see exactly when it runs next. | 18 | The ideas; Next |
| 4 | **Send the result to**: **Agent chat** ✓; **Email** (**Connect**); **Telegram** (**Link**); **Name** "New logistics tenders" | Hover ×3; type | The result goes to the agent's chat. Connect your email or Telegram, and it can go there too. | 9 | Agent chat; Email; Telegram |
| 5 | **Create & run now** → **Running…** → **Delivered**: "New tenders this morning: 2" | Click; wait | **Create & run now** tries it straight away. Two new tenders this morning. | 12 | The result |
| 6 | **Continue in chat** → the Research Assistant's chat, the tasks' **Automatic** cards | Click | **Continue in chat** opens the conversation the task keeps: ask about a result, or ask for more. | 7 | — |
| 7 | **Line** → **Channels**: **One agent's chat** → Inbox Assistant; (the Line opened again) **Daily summary** → **Set it up** → "Added: Inbox Assistant sums up your Line every day at 08:00…" | Click ×2; pick; click ×3; click | One more you'll want: a daily summary of your Line. Pick an agent for your Line, and it sums up what happened every morning. | 25 | One agent's chat; Daily summary |
| 8 | **Scheduled tasks**: **Summary of your Line** in the list | Click | It's a scheduled task too, so you change it right here. | 7 | Summary of your Line |
| 9 | The list | Cursor rests | Your agents, on a timer. Next: the Taskboard, where everything they were asked to do comes together. | 6 | — |

**Total:** about 1 minute 30 seconds of narration, a 2-minute chapter.

## Notes for the build and the edit

- **Deck:** `SCENES=14 run.sh`, on the scripted model. The morning price check's answer is in `replies/07-topics.json`; the new tenders task's in `replies/14-scheduled.json`.
- **Beat 3:** the ideas go once something is typed, so they're pointed out first.
- **Beat 7:** the **Daily summary** card only follows the agent picked once the Line is opened again (a product issue), so the scene closes it and opens it again. The edit can cut the reopening.
- **Not shown:** **Edit** and **Delete** on a task; the **All activity** list; **Search every result…**.

## Recorded

`.out/14-scheduled-tasks/` (`SCENES=14 run.sh`), 1:43. No cuts needed (optionally the Line's close and reopen in beat 7).
