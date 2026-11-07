# 8 · The queue: line up work: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Research Assistant's chat | Cursor rests | Sometimes you have a whole list for an agent. Instead of waiting for each answer, line them up. | 6 | — |
| 2 | Click the queue button (or ⌘J); the queue opens beside the chat: **Line up work for Research Assistant** | Click | The queue opens beside the chat. You can also press Command and J. | 5 | Queue button |
| 3 | Type a task in **Describe a task…** → **Add to queue** | Type, click | Add a task the way you'd write any message. | 4 | Task box |
| 4 | Paste a bulleted three-line list → **Add as 3 separate tasks** | Paste, click | Got a list? Paste it as bullets or numbers, and Captain offers to make each line its own task. | 6 | That button |
| 5 | **Auto \| Step by step** switch | Hover each | Choose how it runs. **Auto** starts each task as soon as the one before finishes. **Step by step** waits for you to check each answer and mark it done. | 10 | The switch |
| 6 | Pick **Step by step**; **Start**; the top card: **Working on task 1 of 4**, a timer | Click, click | Let's go step by step. The card at the top always says what's happening right now. | 6 | Top card |
| 7 | Task 1 finishes: the card says **Your turn**, with **Mark done & start next** and **Show reply** | Wait | When an answer is in, it's your turn. Read it in the chat… | 5 | — |
| 8 | Click **Mark done & start next**; task 2 starts | Click | …and mark it done. The next one starts. | 4 | The button |
| 9 | Drag task 4 above task 3 in **Up next**; then task 4's ⋯ → **Do this next** | Drag; menu | Change the order any time: drag a task, or use **Do this next**. | 6 | Grip |
| 10 | While task 2 runs, a waiting task's **Insert now** | Click | **Insert now** hands a waiting task to the one running, as an extra instruction it reads on its next step. | 7 | Insert now |
| 11 | Switch to **Auto**; the rest run by themselves; one fails: **Error** with **Try again** · **Edit task** · **Skip it** | Click; wait | Switch to **Auto** and it works through the rest on its own. If a task fails, the card says so and offers to try again, edit it, or skip it. | 10 | Error card |
| 12 | **Try again**; it succeeds | Click | One click, and it's back on track. | 3 | — |
| 13 | A waiting task's ⋯ → **Edit**, change a word, **Save**; then another's **Remove**, then **Undo** | Menu, type; remove, Undo | Edit or remove anything that's still waiting. Removed the wrong one? **Undo**. | 7 | Undo toast |
| 14 | The **Done** list: open one row, showing how long it took and tokens; **Add again** | Click | Finished tasks collect under **Done**, with how long each took. **Add again** runs one once more. | 7 | Done list |
| 15 | In the chat box, type a task and press ⌘Enter: it lands in the queue | Type, ⌘Enter | A shortcut: in the chat box, Command and Enter puts your message in the queue instead of sending it now. | 7 | — |
| 16 | The wand: **Plan tasks**, glimpsed and closed | Click, close | And for big batches, **Plan tasks** turns one description into a list of tasks for you to check. | 6 | The wand |
| 17 | The queue panel | Cursor rests | One note: the queue lives in this browser, so it won't follow you to your phone. Next: everything your agents make, in one place. | 8 | — |

**Total:** about 1 minute 50 seconds of narration, a 5-minute chapter with the work happening on screen.

## Notes for the build and the edit

- Beat 9: dragging works with a mouse; the scene drags with `page.mouse` along the grip.
- Beat 11: the failing task is scripted to raise an error once, then succeed on retry (a step counter in the rule).
- Beat 17: Chapter 13 (files) is the next Essentials chapter. In the full series, Chapter 9 follows.

## Recorded

`.out/08-the-queue/` (`TUTORIAL_KEY_FILE=… SCENES=08 run.sh`), 2:13.

Differences from the beats above:
- **Beat 9:** reordering uses the task's ⋯ menu, where **Do this next** sits beside Move up, Edit, Skip and Remove. The drag grip only shows on hover, so the take doesn't drag. **Do this next** is offered only while a task runs.
- **Beat 11:** the failing task is scripted (a 400 from the model, once). The card and the chat show the raw provider error ("openai streaming callback failed: litellm.BadRequestError …"). Real users see the same on a real failure (a finding).
- **Beat 13:** the queue is paused (Queue options → Pause) so new tasks wait. Then one is removed and brought back with **Undo**. **Edit** is visible in the beat 9 menu.
