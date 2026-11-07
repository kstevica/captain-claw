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
| 8 | The **Proposal Writer** row with its asleep dot; open it: "Proposal Writer is asleep" and **Wake up now** | Click the row | An agent that's been idle for a while takes a nap. Its chat says so. | 6 | Asleep banner |
| 9 | Click **Wake up now**: "Waking Proposal Writer up…", then ready | Click | Press **Wake up now**, or simply write to it: your message waits while it wakes, then goes. | 7 | — |
| 10 | The allowance bar: "N of 20 messages left today · AI usage …% · Resets …" | Hover | Above the chat is your daily allowance: messages and AI use left today, and when it resets. | 7 | The bar |
| 11 | The bar turns red: "You've used your messages on the Premium plan" / "Today's 20 messages are used up"; the message box closes | Cut to the spent state | When it runs out, the message box closes until the reset. Two ways to keep going: | 6 | — |
| 12 | **Use a free reset** → **Start today over?** → **Reset now**; the bar refills | Click, click | if your admin gave you free resets, use one here… | 4 | The button |
| 13 | **Use my own keys** (hover) | Hover | …or, if your deck allows it, add your own AI keys. Then there are no daily limits at all. More on that in your profile chapter. | 8 | The button |
| 14 | Back to the chat | Cursor rests | That's everything an agent might need from you. Next: running several conversations with one agent. | 6 | — |

**Total:** about 1 minute 45 seconds of narration, a 3-minute chapter with the waiting.

## Notes for the build and the edit

- Beat 3: the scripted turn calls `ask_user` with three choices. The dialog has no ✕: answer or decline only.
- Beats 8–9 come from a second deck boot with a short idle time. Join them with a soft cut.
- Beats 11–13: set the allowance through the admin API before the cut (a per-user limit, plus one free reset).
