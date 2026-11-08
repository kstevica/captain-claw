# 11 · Its instructions, model and identity: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Tender Writer's chat | Cursor rests | You've given the Tender Writer documents and lessons. Here's everything else that shapes how it works. | 5 | — |
| 2 | ⋯: the agent's menu, in groups: **At work**, **What it knows**, **Who it is**, **Its place** → **Instructions, insights & skills** | Hover, click; click | It's all in the ⋯ menu, grouped by what it's about. Start with what it knows. | 9 | What it knows |
| 3 | **Insights**: two it noted ("About you"), each with **Edit** and **Forget**; **Teach it something** → "Lindqvist Logistics' tender closes on 28 November at 12:00, Copenhagen time." → **Remember it** | Click; hover; click; type; click | **Insights** are what it remembers between conversations. These two it noted by itself. Correct one, or make it forget. Or teach it something yourself: a deadline it should know. | 18 | Edit; Forget |
| 4 | **Skills**: eight from your setup; **Fee build**: when it applies, its steps, the documents it came from; the switch off and on | Click; click; click ×2 | **Skills** are the procedures it follows when a request fits. Each says where it came from. Switch one off, and it stops using it. | 13 | The switch |
| 5 | **Instructions**: the end of the text, "## Sign-off / Sign every cover letter as Maya Novak, Partner." → **Save** | Click; type; click | **Instructions** are what it always keeps in mind. Add a line, save, and it goes with its next reply. | 14 | — |
| 6 | The chat box's **Auto** → **Reasoning effort**: Auto, Off, Low, Medium, High, Extra high, Max → **Low**; "In one line: what's our analyst day rate?" → "EUR 750 per day…"; back to Auto | Click ×2; type, Enter; click ×2 | The picker in the chat box sets how hard it thinks before answering. Low is faster and cheaper, for quick questions. Max is for the hard ones. | 22 | — |
| 7 | ⋯ → **Settings**: **Model & thinking** (the model, **Vision**, **How it thinks**); **Reasoning effort** (**By source**); the model → claude-haiku-5-5 → **Save model** → "Saved. It applies once the agent restarts." → **Restart now** → "Restarting — it's back in a moment." | Click ×2; click tab ×2; type; click ×2 | **Settings** has its model and key, whether it looks at pictures itself, and how it thinks. **Reasoning effort** sets a level for everything that isn't the web chat, with its own for each source: Telegram, scheduled tasks, other agents. A new model needs a restart: one click. | 34 | The model; Vision; How it thinks; By source; Restart now |
| 8 | ⋯ → **Identity & email**: **Role** "Tender writer", **What it does**; **Its own inbox** (None: connect one under Connections → Email (IMAP)); **Names it answers to** "Tender Writer, TW"; **Colleagues it may hand work to** → **Only these** → **Proposal Writer** → **Save** | Click ×2; type; type; type; click ×3 | **Identity & email** is who it is to the team. Your other agents see its role when they look for someone to hand work to. It can have an inbox of its own, and names it answers to in your email. And you choose which colleagues it may hand work to. | 30 | Its own inbox |
| 9 | The chat | Cursor rests | Instructions, memory, skills, its model and who it is: all yours to change. Next: keeping a growing team of agents tidy. | 7 | — |

**Total:** about 2 minutes 30 seconds of narration, a 3-minute chapter.

## Notes for the build and the edit

- **The agent:** the Tender Writer as Chapter 10 left it (`KEEP_RUN=1 SCENES=11 run.sh`), on the team's real model. Its two insights came from the Chapter 10 corrections; its eight skills from the Chapter 9 setup.
- **Beat 5 last:** **Save** in **Instructions** closes the dialog, so insights and skills come first.
- **Beat 7:** **Restart now** asks the browser's own "Restart Tender Writer?" first, which the recording doesn't show. While it restarts, the chat pane shows **Pick an agent** and the row says "Starting…".
- **Beat 6:** the answer is real, at **Low**.
- **Not shown:** **Correct it** on a skill (it opens the skill's text to edit), and the cognitive modes one by one.

## Recorded

`.out/11-instructions-model-identity/` (`KEEP_RUN=1 TUTORIAL_KEY_FILE=… SCENES=11 run.sh`, on the deck Chapter 10 left), 2:33. No cuts needed.

- **Before the take:** the post-Chapter 10 deck is restored from a copy of `.run` (the take changes the agent).
- **The answer at Low (beat 6):** "Our analyst day rate is EUR 750 per day. This comes from the 2026 day-rate sheet." The EUR format is the lesson from Chapter 10.
- After the take the Tender Writer runs on claude-haiku-5-5.
