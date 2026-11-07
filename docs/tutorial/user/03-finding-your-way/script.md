# 3 · Finding your way around: script

How to read this: each row is one beat. **On screen** is what the viewer
sees; **Action** is what the recording does (`scenes/03-finding-your-way.cjs`
follows these beats and marks each one in `beats.json`); **Narration** is the
voice-over, written to be read aloud at about 140 words a minute. UI labels are
in bold, spelled as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The whole user view, Research Assistant's chat open | Cursor rests | This is Captain. Everything you do with your agents happens on this one screen, so let's take a quick tour before we put anyone to work. | 9 | — |
| 2 | The agents column | Glide down the list | On the left are your agents. Each one is an assistant with its own job, tools, memory and files. You might have one, or a dozen. | 9 | Agents column |
| 3 | The dots beside each name | Point at each dot in turn | The dot tells you what an agent is doing. Green means it's on and ready. Amber means it's working on something right now. A blue dot means a new reply is waiting for you. | 12 | Each dot |
| 4 | Click **Proposal Writer**; its chat opens; the blue dot clears | Click the row | Click an agent to open its chat in the middle. The blue dot goes once you've seen the reply. | 7 | — |
| 5 | The power switch on a row | Hover the switch on **Research Assistant** | The power button turns an agent off when you don't need it, and back on later. Turning it off keeps everything: its conversations, its files, what it has learned. | 11 | Power switch |
| 6 | The **Line** row at the top of the column | Hover, then click; the Line opens; close it | Above your agents is the **Line**. Whenever an agent does something on its own, like a scheduled report or a reply that came in by email, it shows up here as one timeline. | 12 | Line |
| 7 | The bell | Click the bell; its list opens; close it | The bell is narrower. It holds only what's waiting for you: something to approve, a question, a failure. If the bell is quiet, nothing needs you. | 10 | Bell |
| 8 | The tiles at the bottom | Glide across **Tasks**, **Scheduled**, **Library**, **Data**, **Folders** | Along the bottom are your tools. **Tasks** is the Taskboard: everything your agents were asked and still owe. **Scheduled** is work that runs by itself. **Library**, **Data** and **Folders** hold everything your agents made: documents, tables and shared folders. | 16 | Each tile |
| 9 | Click **Settings**; the Settings sheet opens | Click; pause on the sheet | **Settings** opens everything else: your profile, your connections to mail and chat apps, your own AI keys, and more. We'll come back to these one by one. | 10 | — |
| 10 | Close Settings; click **Info** (ⓘ) | Click; scroll the Info dialog slowly | **Info** is a read-only summary: your plan and what's left of it today, your agents and their models, and what your agents know about you. | 10 | — |
| 11 | Close Info; click the **Hide agents** chevron; the column folds into a rail | Click; pause; click again to open | Need more room? Fold the column into a narrow rail. Your agents and tools stay one click away. | 7 | — |
| 12 | Settings → **Dark theme**; the screen turns light; back to dark | Click the switch twice | And if you prefer it light, it's one switch in Settings. | 5 | — |
| 13 | The whole screen again | Cursor rests | That's the tour. Next, we'll create an agent of your own. | 5 | — |

**Total:** about 2 minutes 15 seconds of narration, which fits a 3-minute chapter with room for pauses.

## Notes for the edit

- Beats 3 and 8 carry the most callouts. Keep each ring on screen while its word is spoken.
- Beat 6: on a fresh deck the Line holds only the three "joined the fleet" items. Keep the shot short. Chapter 16 shows a full Line.

## Recorded

`.out/03-finding-your-way/` (`TUTORIAL_KEY_FILE=… SCENES=03 run.sh`), 1:56. Re-shot after the Escape fixes (PR #475), and it replaces the rig-test take.
