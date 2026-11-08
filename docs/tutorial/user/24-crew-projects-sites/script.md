# 24 · Crew: projects, live sites and the terminal: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Crew keeps its work in projects, and can put what it builds on the web. | 4 | — |
| 2 | Crew → **tender-deadlines**: **Working**, **Needs you**, **To look at**, **Finished** (3); **Environment** (**Not prepared**, **Open a terminal here**, **Prepare it with** Claude Code); **Tasks** | Click ×2 | A project page: its tasks at a glance, and its environment, meaning what's installed so tasks can run the code. Prepare it yourself, or have a coding agent do it. | 14 | The counts; Environment; Tasks |
| 3 | **Open a terminal here**: "This is the project's main folder…"; `ls` → index.html, app.js, README.md, styles.css | Click; type | The terminal is a shell in the project's folder, right in the browser. | 8 | — |
| 4 | **Live sites** → **Publish**: **What a task made** (the formatDate task), **Its address** (…/vfs/tender-deadlines/) → **Publish** | Click ×2; click | **Live sites** puts a page a task made on the web, at an address of its own. | 13 | What a task made; Its address |
| 5 | The address: **Upcoming Tender Deadlines**, the dates as "21 November 2026" | Open | Anyone with the address can open it, without signing in. There's the change from the last chapter. | 6 | — |
| 6 | Crew → **Live sites**: **Stop**, start, **Remove** → "Nothing on the web yet" | Click ×3 | Stop it, start it again, or take it down for good. | 17 | — |
| 7 | **tender-deadlines** → **Tidy up 3 finished** → **Yes, clear them off this page** → "Cleared 3. Their reports and files stay in your VFS, under crew/." | Click ×2 | Tidy up clears finished tasks off the page. Their reports and files stay in your files. You can also start Crew from a chat: ask your agent, and it asks you before anything is merged. | 10 | Tidy up |
| 8 | The empty project | Cursor rests | Projects, a terminal, and pages on the web. Next: custom tools. | 6 | — |

**Total:** about 1 minute 10 seconds of narration, a 1¼-minute chapter.

## Notes for the build and the edit

- **Deck:** `KEEP_RUN=1 SCENES=24 run.sh` on the deck scene 23 left. The scene's runs restore it from a copy first, because publishing and tidying change it.
- **Beat 5:** the scene opens the address in the same tab, then goes back.
- **Blur in the edit:** the **Environment** card's **Folder** shows the recording machine's full path, with a user name.
- **Not filmed:**
  - Crew from a chat (an agent with a model that calls the `crew` tool), and **Approve** in the bell for its merge;
  - **New project**;
  - **Prepare it with**;
  - publishing an app.

## Recorded

`.out/24-crew-projects-sites/` (`KEEP_RUN=1 SCENES=24 run.sh`), 1:19. No cuts needed.
