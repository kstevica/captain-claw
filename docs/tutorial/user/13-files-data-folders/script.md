# 13 · Files, data and shared folders: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The user view | Cursor rests | Your agents make things: reports, notes, charts, tables. You never have to dig through chats to find them. | 7 | — |
| 2 | Click **Library**; the **File library**: every file with a title, a summary and tags | Click; pause | **Library** has every file your agents made. Captain reads each one and writes a short summary, so you can tell what it is without opening it. | 10 | The list |
| 3 | Click **Plan** under Categories, then **Proposal Writer** under Agents, then back to **All files** | Click, click, click | Narrow it down by category, by agent, or by type of file. | 5 | Filters |
| 4 | Type "€48,000" in **Search summaries, tags, the text inside…** | Type | Or search. It looks in the summaries and in the text inside the files, so you can search for what a file says, not just its name. | 9 | Search |
| 5 | Click **Lindqvist Logistics: route review proposal outline**; its detail opens | Click | Open one to see its summary, its tags and what you can do with it. | 5 | Detail |
| 6 | **Open**; the document in the viewer; close | Click | **Open** shows it right here. **Download** saves a copy. | 6 | — |
| 7 | **Share — public link** → "Before you share" → **Create public link**; the link and **Expires: After 7 days** | Click, click | To send it to someone outside Captain, make a public link. Check it for private details first: anyone with the link can open it. It stops working after seven days, or whenever you choose. | 12 | The link |
| 8 | Close the dialog; hover **Chat with Proposal Writer** | Close; hover | And **Agent chat** takes you back to the agent that made it, to ask for changes. | 5 | — |
| 9 | Close; click **Data**; the **Data library**; click **open_tenders** | Click, click | **Data** is the same idea for tables. Agents keep lists here: competitors, tenders, contacts. | 7 | — |
| 10 | The table: what it holds, **Key facts**, then the rows | Scroll | Each table comes with what it holds and a few key facts, then the rows themselves. Here, four open tenders worth 268,000 euros. | 9 | Key facts |
| 11 | **Export ▾** → **Excel** | Click, click | **Export** gives you a spreadsheet: Excel, CSV or JSON. | 5 | Export |
| 12 | Close; click **Folders**; **Shared folders**; **New folder** → "Pricing review" → **Create** | Click, type, click | **Folders** are shared spaces you and your agents work in together. Make one for a project… | 7 | New folder |
| 13 | **Add files** → a price list arrives in the folder | Click; pick | …and add files to it: click **Add files**, or drag them in. | 5 | Add files |
| 14 | The folder's ⋯ → **Share with people** (show, close) | Click; close | Share it with colleagues: they can open it here, to view or edit. | 6 | Share |
| 15 | The folder's address under its name: `vfs:Pricing-review/` | Hover | Every folder has an address. Give it to an agent, and it can read and write the files there. | 7 | Address |
| 16 | In the Research Assistant's chat: "Read vfs:Pricing-review/price-list-november.csv and tell me what stands out." → the reply | Type, send | Like this: the agent reads the price list from the shared folder and answers. | 6 | — |
| 17 | Back in **Shared folders**: **Connect Google Drive** / **Connect OneDrive** | Hover | And if you connect Google Drive or OneDrive, their folders show here too, read-only. | 6 | Drive buttons |
| 18 | The user view | Cursor rests | Everything your agents make, in three places. Next: work that runs by itself. | 5 | — |

**Total:** about 2 minutes 10 seconds of narration, a 5-minute chapter with the clicking and reading.

## Notes for the build and the edit

- Beat 4 searches a number from inside the outline ("€48,000"), to show full-text search.
- Beat 7: the deck's public links must be on (the default).
- Beat 13: the scene uses the file picker. Dragging works too, as narrated.
- Beat 17: the Drive buttons route to Connections; the scene doesn't press them.

## Recorded

`.out/13-files-data-folders/` (`TUTORIAL_KEY_FILE=… SCENES=13 run.sh`), 2:05.

- **Summaries:** the libraries' titles, summaries, tags and key facts are written by the deck's real model, so their wording differs from take to take.
- **The picture card** says "Not described: its agent's model doesn't see pictures". That's true of the demo model.
- **The public link** shows Captain's amber note that a `127.0.0.1` link only works on this computer. A real deck with a public address doesn't show that note.
- **A fix this chapter needed:** the Share dialog didn't close on Escape and its ✕ had no label. That's fixed in PR #475 (`ShareModal`).
