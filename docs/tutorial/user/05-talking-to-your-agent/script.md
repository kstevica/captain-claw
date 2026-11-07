# 5 · Talking to your agent: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Research Assistant's chat | Cursor rests | Now let's put an agent to work. We'll use the Research Assistant. | 5 | — |
| 2 | Typing in **Ask anything, or try a skill…**: a two-line request, using Shift+Enter between lines | Type | Write what you need the way you'd brief a colleague: the goal, the context, and what you want back. Enter sends. If you want a new line, use Shift and Enter. | 11 | Message box |
| 3 | Send; **Working…**; the **Activity** panel fills with tool rows | Press Enter | While it works, **Activity** shows each step: what it searched, what it read, what it wrote. Nothing happens out of sight. | 9 | Activity |
| 4 | Click one tool row in Activity; its output opens | Click | Click a step to see exactly what came back. | 4 | — |
| 5 | The reply: text, a chart picture card, a file card (**Open**, **Download**) | Scroll | The reply is the summary. Anything it made comes with it: here a chart, and the full report as a file you can open or download. | 9 | File card |
| 6 | Click **Open** on the file card; the viewer; close | Click | **Open** shows it right here. | 4 | — |
| 7 | **Files 1 ▾** in the composer → **Recent files** → **Show in library** (hover) | Click; hover | **Files** keeps the last five files this agent made in the chat, so you never scroll back for them. **Show in library** finds the file with everything else your agents made. | 10 | Files menu |
| 8 | Suggested next-step chips under the reply → click one | Click a chip | Under a reply you'll often see a few next steps. One click asks for it. | 5 | Chips |
| 9 | A long request sent; while **Working…**, press **Stop** | Type, send, Stop | Changed your mind, or it's going the wrong way? **Stop** ends the reply. You can always ask again. | 7 | Stop |
| 10 | Click **+**; pick a CSV price list; its chip appears | Click; pick file | To give it a file, press the **+**. Documents, spreadsheets and pictures all work. | 6 | + button |
| 11 | Drag a PDF from the side onto the chat: "Drop files to attach" | Drag | Or drag a file onto the chat. You can also paste a picture straight in. | 6 | Drop area |
| 12 | Type "Which of these prices changed since last month?" and send; the reply uses the file | Type, send | Then ask about it, as you would a colleague who just got the attachment. | 6 | — |
| 13 | Click **What can I do?** → **Things I can do**: the agent's skill cards | Click | Not sure what to ask? **What can I do?** shows the agent's skills as cards. | 6 | The button |
| 14 | Click a card marked "Asks you for details first"; its small form; fill; **Start** | Click, type, Start | Some cards ask for a detail or two first, like which company or which file. Then it starts. | 8 | The form |
| 15 | Hover a reply: **Copy**, **Send to another agent** → pick **Proposal Writer** | Hover, click | Hover over any message to copy it, or to send it to another agent with its context. Here the research goes straight to the Proposal Writer. | 9 | Actions |
| 16 | The Proposal Writer's chat opens with the passed-on research | Cursor rests | That's how you work with one agent. Next: what happens when the agent needs you. | 5 | — |

**Total:** about 2 minutes of narration. With typing, working and reading time, the chapter runs about 5 minutes.

## Notes for the build and the edit

- Beat 3: the scripted turn runs 3–4 tools (search, read, write, chart) with short pauses, so the panel visibly fills.
- Beat 9: give the long turn a slow first step, so **Stop** lands while it's working.
- Beat 11: Playwright can't drag from the desktop. Use a drop event with a file (DataTransfer), and show a drag ghost in the edit if needed.
- Beat 15: on a phone these actions stay visible (fixed in PR #473). Chapter 19 shows that.
