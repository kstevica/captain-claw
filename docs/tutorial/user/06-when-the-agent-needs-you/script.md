# 6 · When the agent needs you: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Inbox Assistant's chat | Cursor rests | Agents work on their own, but sometimes they need you. Here's what that looks like. | 6 | — |
| 2 | Send "Reply to the Lindqvist email about Thursday's call."; **Working…** | Type, send | Let's ask the Inbox Assistant to answer an email. | 4 | — |
| 3 | The **Inbox Assistant asks** window: "Which time should I offer?" with three options | Window opens | When it needs a decision, it asks. Here it wants to know which time to offer. The window waits for you, and the agent waits too. | 9 | The window |
| 4 | Pick "Friday 10:00", **Send**; the agent carries on and replies with a draft | Click, Send | Pick an answer and it carries on. If you'd rather not decide, **Don't answer**, and it will work around it or ask in its reply. | 9 | Send |
| 5 | Send a long request to the Research Assistant; **Working…** | Type, send | Now, what if you think of something while it's still busy? | 4 | — |
| 6 | Type a second message and send: a dashed bubble "Sends when Research Assistant is free" with **Send at next step** and **Don't send** | Type, send | Write it anyway. It waits under the chat and goes by itself as soon as the agent is free. | 7 | Dashed bubble |
| 7 | Click **Send at next step**; the bubble goes into the running turn | Click | If it can't wait, **Send at next step** hands it to the agent right now: it reads it before its next step. **Don't send** takes it back. | 9 | The buttons |
| 8 | The Proposal Writer's chat, open; it dozes off: "Proposal Writer is asleep" and **Wake up now** | (cut) the agent falls asleep | An agent that's been idle for a while takes a nap to save resources. Its chat says so. | 6 | Asleep banner |
| 9 | Click **Wake up now**: "Waking Proposal Writer up…", then ready | Click | Press **Wake up now**, or simply write to it: your message waits while it wakes, then goes. | 7 | — |
| 10 | The allowance bar: "16 of 20 messages left today · AI usage 1% · Resets 01:00" | Hover | Above the chat is your daily allowance: messages and AI use left today, and when it resets. | 7 | The bar |
| 11 | The bar turns amber: "Today's 5 messages are used up. Your next message still goes through, so your agent can finish what it's doing. After that, chat waits until 01:00." | Cut to the spent state | When it runs out, your next message still goes through so the agent can finish what it's doing. After that, chat waits for the reset. Unless: | 9 | The bar |
| 12 | **Free reset (1)** → "Start today over?" → **Reset now**; "5 of 5 messages left today" | Click, click | if your admin gave you free resets, use one here, and today starts over. | 6 | The button |
| 13 | The refilled bar | Cursor rests | And if your deck allows your own AI keys, add them in **Settings**: then there are no daily limits at all. More on that in your profile chapter. | 8 | — |
| 14 | Back to the chat | Cursor rests | That's everything an agent might need from you. Next: running several conversations with one agent. | 6 | — |

**Total:** about 1 minute 45 seconds of narration, a 3-minute chapter with the waiting.

## Notes for the build and the edit

- Beat 3: the scripted turn calls `ask_user` with three choices. The dialog has no ✕: answer or decline only.
- Beats 8–9 come from a second deck boot with a short idle time. Join them with a soft cut.
- Beats 11–13: set the allowance through the admin API before the cut (a per-user limit, plus one free reset).

## Recorded

`.out/06-when-the-agent-needs-you/` (`TUTORIAL_KEY_FILE=… SCENES=06 run.sh`), 1:46.

Cut points in `beats.json`:
- **7x:** the Proposal Writer is put to sleep with its chat open. Opening an asleep agent's chat wakes it at once, so the banner only shows when it dozes off on screen.
- **10x:** the allowance is set to what's used, one free reset is granted, and the page reloads.

The compact bar showed no "Own keys" button on this deck, so beat 13 points to Settings instead (Chapter 21).
