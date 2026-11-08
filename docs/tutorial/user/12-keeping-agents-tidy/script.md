# 12 · Keeping your agents tidy: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | Eight agents in one list, with a search box above them | Cursor rests | Eight agents, and counting. Here's how to keep them in order. | 5 | The list |
| 2 | **New group** → "Tenders", an amber colour, **Bid Scout** and **Proposal Writer** ticked → **Create group** | Click; type; click ×3; click | **New group**: name it, pick a colour, tick the agents that belong in it. | 8 | — |
| 3 | Contract Checker dragged onto **Tenders** ("Drop here for a new group" shows while dragging) | Drag | Or drag an agent onto a group to move it in. | 4 | — |
| 4 | **Edit group Tenders** → **Pin to the top** on → **Save**; the group's pin | Click; click; click | **Edit group** changes its name, colour and order. Pin it to the top, and it stays first. | 7 | Pin to the top |
| 5 | **Pin Proposal Writer**: it moves to the top of Tenders | Click | Pin an agent, and it stays at the top of its group. | 5 | The pin |
| 6 | Search "contr" → only Contract Checker; cleared | Type; clear | Past six agents, a search box finds the one you want. | 5 | — |
| 7 | Travel Planner's power switch: off, then on again ("Starting…") | Click ×2 | The switch turns an agent off: off, it costs nothing. And on again when you need it. | 7 | The switch |
| 8 | ⋯ → **Info**: **Intentions** (pending decisions, active intentions), **Topics** | Click ×2; click tab | **Info** shows what it means to do and what waits for your call, and the topics you've talked about. | 8 | — |
| 9 | ⋯ → **Remove agent**: "Remove Meeting Notes for good?", what goes with it, "This can't be undone.", the File library and Data library hints → **Remove agent** | Click ×2; click | **Remove agent** deletes it with everything it keeps. Want a file or a table from it? Download it from the libraries first. | 9 | The library hints |
| 10 | Partner Desk ("Shared by Jonas Berg"), **Leave Partner Desk** → gone | Click | An agent someone shared with you has **Leave** instead of a power switch. Jonas can share it again any time. | 7 | The row; Leave |
| 11 | The tidy list: Tenders pinned on top | Cursor rests | Groups, pins, search, and a clean list. Next: everything your agents made, in one place. | 6 | — |

**Total:** about 1 minute 15 seconds of narration, a 1½-minute chapter.

## Notes for the build and the edit

- **Deck:** `FD_AGENT_SHARING=true SCENES=12 run.sh`. The scene adds Maya's four extra agents and Jonas's shared agent (`team.cjs`, with Jonas in `lib.cjs`).
- **Beat 3:** a real drag with the mouse. The drop point is measured before the drag starts, because the column changes during one ("Drop here for a new group" appears).
- **Beat 10:** **Leave** asks the browser's own "Leave Partner Desk? You'll lose access until Jonas Berg shares it again." first, which the recording doesn't show.
- **Not shown:** **Higher / Lower in the list** in **Edit group** (one group only), and **Delete** of a group.

## Recorded

`.out/12-keeping-agents-tidy/` (`FD_AGENT_SHARING=true SCENES=12 run.sh`), 1:33. No cuts needed.

- **Info's topics:** none for the Research Assistant ("0 topics"), so the shot just shows the tab.
