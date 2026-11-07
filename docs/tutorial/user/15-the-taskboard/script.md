# 15 · The Taskboard: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The user view; the **Tasks** button with a "2" badge; the Taskboard opens on **Needs me** | Click | Everything you ask your agents becomes a task, and they all land in one place: the **Taskboard**. The badge says two of them need you. | 9 | The Tasks button |
| 2 | The lanes: **Waiting on others** (Lindqvist, Brightline), **Agents working** (Weekly pipeline report), **Done** (five, "Answered in chat"), **All**; back to **Needs me** | Click ×5 | The board sorts every task by whose move it is. **Waiting on others**: a client promised to confirm. **Agents working**: a scheduled report that hasn't run yet. **Done**: answered in chat. And **Needs me**: your move. | 16 | — |
| 3 | Open **Swapfiets student prices**: **Partly done**, "What's still missing: the student page needs a login"; **Why is this here?** opens: a rule, and the model's reading | Click, click | Open a task to see what was asked and what came back. This one's only partly done: the student page needs a login. **Why is this here?** shows exactly what put it in this lane. | 13 | Why is this here? |
| 4 | **Done**: it leaves Needs me, with **Reopen** and **Undo last change**; Undo brings it back | Click, click | Change anything by hand. Mark it **Done**… and if that was a mistake, **Undo**. What you change holds: nothing automatic moves it again. | 10 | Undo last change |
| 5 | Tick both tasks; the bar shows **Hand to agent**, **Done**, **Snooze**, **Next move**, **Not a task**; **Snooze** → **Tomorrow 9:00**; "2 tasks snoozed." → **Undo** | Click ×4, Undo | Tick several to act on them together: hand them over, finish them, or snooze them until tomorrow morning. And undo that too. | 10 | Undo |
| 6 | Open **Meeting room for Friday's Lindqvist call** ("Agent couldn't do it"); **Next move** → **The agent…**; **Inbox Assistant**; type the instruction; **Hand over** | Click, click, choose, type, click | The Research Assistant couldn't book a room. Hand it to another agent: set the next move to **The agent**, pick one, and say what to do. It starts right away. | 16 | Which agent |
| 7 | **Keyboard shortcuts**: move around, several at once, on the open task | Key `?`, Esc | The whole board works from the keyboard, like Gmail. Press question mark for the list. | 7 | — |
| 8 | The task again, bigger: the Inbox Assistant's reply, and **What the agent did: On record** with the **write** it made | Click, Open bigger | When an agent says it did something, the board checks. **What the agent did** shows what Captain recorded, not just the agent's word. Here, the draft really is in your files. If an agent says it sent an email and nothing was sent, this says **Not proven**. | 16 | What the agent did |
| 9 | Back to the list; close the board | Click, click | That's the Taskboard: whose move it is, and why. Next, the Line: what your agents do on their own. | 7 | — |

**Total:** about 1 minute 45 seconds of narration, within 4½ minutes once the hand-over plays out.

## Notes for the build and the edit

- **Before the take:** the scene sends the five requests itself and waits until the board has sorted all five, which takes about two minutes.
- **Beat 6:** "Which agent" is a native select, so its list doesn't show in a recording. The scene sets it directly, under a callout.
- **Beat 8:** the board reads the hand-over's turn about a minute after it ends. The scene waits off camera (between beats 7 and 8), then presses **Check for new tasks now**. Cut the wait.
- **Narrated but not shown:**
  - **Not proven.** The agent's own guard stops a false "I've emailed reception" before it reaches you: it makes the model take it back. So a lie the board would catch can't be staged honestly with the scripted model.
  - **Drafted next steps** (Review or suggest a next step, `r`). They need Jev.

## Recorded

`.out/15-the-taskboard/` (`TUTORIAL_KEY_FILE=… SCENES=15 run.sh`), 3:07. About a minute of it is the wait in beat 8 (from 1:45 to about 2:45): cut it.

- **Before the take**, about 5 minutes: the boot, the seed, the five requests, and the board sorting them.
- **Why is this here?** names the model as `demo-model`, the scripted model's name. On a real deck it's the agent's model.
- **What the agent did** lists the draft as `write · Recorded by the tool`. A friendlier label for a saved file would read better (a product note, not fixed here).
