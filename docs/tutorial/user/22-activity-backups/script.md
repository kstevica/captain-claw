# 22 · Checking the work: Activity, backups and restore: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Two things worth knowing: what your agents actually did, and that you'll never lose one. | 4 | — |
| 2 | **Settings** → **Activity**: every tool call; the filters (agent, tool, kind, outcome); **Research Assistant**; a **write** opened | Click ×2; pick; click | **Activity** lists every tool your agents used: when, with what, and how it went. Filter it to one agent, a tool, or an outcome, and open a call to see exactly what went in. It said it saved the table, and here's the write. | 19 | The filters |
| 3 | **Settings** → **Agent backups**: **Back up my agents automatically**, **How often** / **From** / **Keep per agent**, **Save**, **Back up now** → **Backups kept**: three agents | Click ×2; tick; click ×2 | **Agent backups** takes them on a schedule, every day or every week, and keeps as many as you like. Or back them up right now. | 19 | How often; Backups kept |
| 4 | Download the Research Assistant's backup; **Restore** the Proposal Writer → "Put it back as it was then? **Yes, restore**" → it restarts; **Signed files**: the fingerprint | Click; click ×2 | Download any of them. Or restore an agent as it was then. Captain signs every file it exports: give its fingerprint to whoever imports your agents. | 14 | Yes, restore; Signed files |
| 5 | ⋯ (Inbox Assistant) → **Back up / export**: **Template**, **Trained**, **Full backup**; "Keys, tokens and its connections… never go in the file."; **Make backup** | Click ×2; click ×3; click | One agent on its own: a template, for a fresh copy someone else starts from; trained, with what it learned since; or a full backup, conversations and files too. Its keys never go in the file. | 22 | The keys note |
| 6 | **New agent** → **From a file** → the Research Assistant's backup: **Signed by this deck**, what's in it, **Where** (a new agent or an existing one), **Name**, **Model**; **Cancel** | Click ×2; pick a file; click | And **From a file** brings an agent in, signature checked, as a new agent or over an existing one. | 16 | Signed by this deck; Where |
| 7 | The deck | Cursor rests | Every action on the record, and every agent safe. Next: Crew, coding agents working for you. | 6 | — |

**Total:** about 1 minute 30 seconds of narration, a 2-minute chapter.

## Notes for the build and the edit

- **Deck:** `SCENES=22 run.sh`, on the scripted model. The take saves the two downloaded files into `.run/`.
- **Beat 4:** the restore is real. The Proposal Writer restarts ("Starting…") and opens as it was when backed up.
- **Beat 6:** the take stops at the preview (**Cancel**): the backup has no key, and on this deck **Its own model** would need one.
- **Not shown:**
  - the Taskboard's *What the agent did* next to the register (Chapter 15 covers that card);
  - a refused call (the seed has none);
  - **Include its keys, sealed with a passphrase**;
  - **Bring a file into it…** and **Back up on a schedule…** in **Back up / export**.

## Recorded

`.out/22-activity-backups/` (`SCENES=22 run.sh`), 1:41. No cuts needed.
