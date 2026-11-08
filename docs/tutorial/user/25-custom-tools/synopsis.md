# 25 · Custom tools

**Length:** about 2 minutes · **Part 7: Building with Crew and custom tools**

> Custom tools need an admin first: they switch them on for the deck, and approve you for Crew.

## Synopsis

Some jobs a model does badly: exact counts, dates, sums. A **custom tool** is a small program Crew's coding agents build for one job, which your agents then call, and which gets it right every time:

- **Custom tools:** **Mine**, **Shared with me**, **Everybody**.
- **New tool:** name it and describe it in a sentence or two. **Check it** turns that into a full spec: it fixes what doesn't add up (here, a wrong example), says what's already there, and shows exactly what the coding agent will get. Edit it if you like, then **Build it**.
- **The build** is a Crew task: the coding agent writes the tool, its tests and its examples. You approve the merge on the Crew page, and once every test and example passes it goes **Live**.
- **The tool sheet:**
  - **Try it** runs it with your input;
  - **Publishing** and **Versions** show what's live;
  - **Change it** sends it back to a coding agent ("fix this failure");
  - **Offer it** shares it with people, or with everybody on the deck (which may wait for an admin).
- **Your agents** use the tools you have, in chat, as part of their work.

## By the end, you can

- Get a small tool built for a job a model does badly.
- Try it, change it, and offer it to others.

## Before you watch

Chapters 23 and 24 (Crew).

## Good to know

- A tool runs as you, with your secrets and files, and only with the network access its spec allows.
- A version goes live only when its tests and every example pass. If publishing fails, the sheet says why.
- Tools offered to you appear under **Shared with me**; **Add** one to let your agents use it.

## Demo state (for the recording)

- The deck as Chapter 23 left it (`KEEP_RUN=1`), with Custom tools switched on in setup.
- The check runs on the team's model. The build is a real Crew task (Claude Code on Haiku, about 3 minutes).
