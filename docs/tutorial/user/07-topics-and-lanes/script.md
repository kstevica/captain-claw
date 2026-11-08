# 7 · Topics and lanes: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Research Assistant's chat on lane **A**: the Aarhus tender dates at the bottom | Cursor rests | One agent can keep several conversations going without mixing them up. Lanes are for things at the same time. Topics are for one subject after another. | 10 | — |
| 2 | The lane row: **A**, **B**, **C**, **Auto** | Hover along the row | These are the agent's lanes. **A**, **B** and **C** are three rooms with the same agent. Each has its own conversation and its own queue, and they run side by side. | 11 | The lanes |
| 3 | **B**: a fresh room, with skill cards; type "Draft five interview questions for the Brightline customer survey." → Enter | Click, type, Enter | Open **B** and give it something new. | 7 | — |
| 4 | Back on **A** while B works: A is as it was, B's dot pulses; B finishes and its dot turns blue | Click A; wait | While B works, lane **A** is free, so carry on there. The dot shows how each lane is doing. Blue means a reply you haven't read. | 11 | B's dot |
| 5 | **B**: the five questions | Click | And here's the answer, in its own room. | 4 | — |
| 6 | Back on **A**, then **Auto**: the morning price check, a scheduled task, has just started. It reads the saved comparison, then answers | Click A; click Auto; wait | **Auto** is the agent's own lane. Scheduled tasks, plans and work handed over by other agents run here, so they never land in the middle of your conversation. Right now, the morning price check is running. | 15 | Auto |
| 7 | **A**: the **Automatic** card, **Morning price check**; **Open** shows the whole result | Click A; click Open; Esc | What's meant for you comes back to lane **A** as an **Automatic** card. **Open** shows all of it. | 8 | The card |
| 8 | **New topic** → a divider → type "Give me a checklist for next week's Lindqvist workshop." → the checklist | Click; type; Enter | For one subject after another, use **New topic**. The agent starts fresh, and everything said before stays above the divider. It keeps its memory and your files. | 13 | New topic |
| 9 | **Topics**: three, newest first, the newest marked **current** | Click | **Topics** lists every subject in this lane, newest first. | 5 | — |
| 10 | The pencil on the current topic: "Lindqvist workshop prep" → Enter; the divider takes the name | Click, type, Enter | Give one a name you'll recognise. | 5 | — |
| 11 | **E-bike subscription comparison**: the chat jumps up to it | Click | Jump back to an old one to read it. | 4 | — |
| 12 | **Topics** → **Resume** on **Aarhus tender deadlines** → "Back on an earlier topic"; ask "Which of those deadlines comes first?" → the answer names 21 November | Click, click, type, Enter | Or **Resume** it, and the agent picks that conversation up again. Ask "which of those comes first?", and it knows which deadlines you mean. | 14 | Resume |
| 13 | The chat | Cursor rests | That's lanes and topics: rooms that run side by side, and subjects one after another. Next: lining up a whole list of work. | 7 | — |

**Total:** about 1 minute 55 seconds of narration, a 3-minute chapter with the agent's work on screen.

## Notes for the build and the edit

- **Before the take:** off camera, the scene starts a second topic in lane A (the Aarhus deadlines), so the seed's e-bike comparison becomes an earlier topic and gets its title. The **Morning price check** task is made then too, and hasn't run.
- **Beat 6:** the scene runs the scheduled task through the deck's API just before it clicks **Auto**, as if its time had come. Nothing on lane A shows a run starting in Auto (its dot stays grey until the lane is opened), so the scene opens Auto straight away.
- **Not shown:**
  - **Earlier messages.** It only appears in a lane with more than 500 messages.
  - **Lane C.** It works like B.
- **Next chapter:** 8, the queue.

## Recorded

`.out/07-topics-and-lanes/` (`SCENES=07 run.sh`, no key needed), 1:59.

- **Before the take**, about 4 minutes: the boot, the seed, and the second topic.
- **Beats 1 and 2** are shorter on screen than their narration (9 s and 11 s): hold the frame in the edit.
- **Beat 6:** a scheduled task runs in a session of its own. Once it ends, the agent goes back to Auto's own session, so **Auto shows automatic work only while it runs** (or what a browser had open then). Afterwards the result is the **Automatic** card in lane A and the task's history in **Scheduled**. The narration says what Auto is for, not that it keeps a history (a product note).
- The topic titles ("E-bike subscription comparison", "Aarhus tender deadlines") are written by the agent's model when you leave a topic. Here they're scripted.
