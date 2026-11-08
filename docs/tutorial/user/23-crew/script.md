# 23 · Crew: coding agents working for you: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Some jobs need code. Crew hands them to real coding agents, and you decide what lands. | 5 | — |
| 2 | The **Crew** tile → **All caught up**; **Working**, **Needs you**, **To look at**, **Live sites**; the project **tender-deadlines** | Click | Crew's overview: what's working, what needs you, what's ready to look at. Your projects are on the left. | 9 | The tile; the counts; the project |
| 3 | **Logins**: **Your coding agents** (Claude Code ready, on your saved login); **GitHub** | Click | Each coding agent runs on your own account: a Claude Code token or an Anthropic key. A GitHub token lets Crew push and open pull requests for you. | 9 | Your coding agents; GitHub |
| 4 | **New task**: "In formatDate, show the dates as 21 November 2026 instead of 2026-11-21."; **Who does it** (Claude Code), **Model**, **Where** (tender-deadlines), **What kind of task** (Change the code) → **Start** | Click; type; click | Say what to do; you can paste a screenshot too. Who does it, on which model, where, and whether it changes the code or only looks and reports. | 18 | Who does it; Model; Where; What kind |
| 5 | The task working: its Activity, each command and what it says | Wait (cut) | You watch it work, step by step, and you can steer it while it does. | 30 → 6 | — |
| 6 | **Ready for review**: "2 files changed"; **Changes** (the diff); **Files**; **Activity** | Click ×3 | When it's done, you see what git shows, not just what the agent says: every line it changed, and the files. | 14 | Files changed |
| 7 | **Merge into main** → "Merged into main." (**Landed**) | Click | Happy with it? Merge it. Or open a pull request, or discard it. | 5 | — |
| 8 | **Finished** → **Check the page for accessibility problems**: its report, nothing changed | Click ×2 | A task that only looks reports what it found and changes nothing. | 7 | — |
| 9 | Crew | Cursor rests | Code, done for you, and nothing lands without your yes. Next: running Crew from a chat, and putting a page on the web. | 7 | — |

**Total:** about 1 minute 20 seconds of narration, a 1¾-minute chapter (the wait in beat 5 cut).

## Notes for the build and the edit

- **Deck:** `TUTORIAL_KEY_FILE=… SCENES=23 run.sh`. `crew.cjs` approves Maya (admin API), saves her Claude login from the key file, sets Claude Code to Haiku, and runs the two tasks before recording (about a minute, under a cent).
- **Beat 5:** a real run, about 30 seconds on Haiku. Its Activity can include a failed command of its own (here `ls test*` in zsh), shown in red: that's honest, and it carries on.
- **Not shown:**
  - steering (**After this turn**, **Send now**);
  - a pasted screenshot;
  - **Folders from your files**;
  - **Open a pull request** (no GitHub token on the demo deck);
  - **Discard**;
  - the results under `crew/` in Shared folders.

## Recorded

`.out/23-crew/` (`TUTORIAL_KEY_FILE=… SCENES=23 run.sh`), 1:46. Cut the wait in beat 5, from about 0:45 to `5x` at 1:11, which leaves about 1:20.
