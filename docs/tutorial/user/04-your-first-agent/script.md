# 4 · Your first agent: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The user view with Maya's three agents | Cursor rests | You don't build an agent from scratch in Captain. You pick a role, give it a name, and it's ready to work. Let's make one. | 8 | — |
| 2 | Click **New agent**; the picker opens | Click | **New agent** opens the archetypes: ready-made roles, each with the right tools and the right kind of model for the job. | 8 | — |
| 3 | The left side: **Generalists**, then **Specialists** by industry | Glide down the shelves | On the left are the shelves. **Generalists** fit any team, like a researcher or an editor. **Specialists** know an industry: accounting, legal, consulting, sales and more. | 11 | Shelves |
| 4 | Type "tender" in **Search by role, task or skill…**; results narrow | Type | Or just search. Northwind answers a lot of tenders, so let's look for that. | 6 | Search box |
| 5 | Click **RFP & Tender Response Writer**; the detail panel fills | Click the card | The panel on the right says what this agent is for, which model it runs on, how it thinks, and what it can do: read documents, write them, search the web. | 11 | Detail panel |
| 6 | **Agent name**: type "Tender Writer" | Clear, type | Give it a name you'll recognise in your list. | 4 | Name field |
| 7 | **Set up its way of working next** switch | Hover, don't switch | This switch takes you straight to teaching it your documents and rules after it's created. We'll do that in its own chapter, so leave it off for now. | 9 | The switch |
| 8 | Click **Create agent**; the picker closes; "Tender Writer" appears, starting, then its chat opens with suggestions | Click; wait | Create it. In a few seconds it's running, and its chat opens by itself, with a few things it can do to get you started. | 9 | New row |
| 9 | **New agent** again → click **Inbox & Calendar Manager**; the **Connect Google** note in the panel | Click; hover the note | Some agents work with your mail and calendar. Those tell you up front if you haven't connected an account yet. You can create them anyway and connect later. | 10 | The note |
| 10 | The **Forge agents** card at the bottom left → **Describe it** | Click | Not sure which one you need? **Forge agents** works the other way round: describe the job, and Captain plans the team. | 7 | Forge card |
| 11 | **What should your agents take care of?**: type "We answer public tenders: find new ones each week, draft our answer, and check the pricing." → **Plan my team** | Type, then click | Say what you need, in your own words. You can attach documents too. | 7 | — |
| 12 | Captain plans ("Writing each agent's job"), then **Here's the team Captain suggests**: Weekly tender scout, Tender answer drafter, Pricing checker | Wait (trimmed in the edit), scroll the plan | Captain comes back with a plan: which agents, what each one does, and anything it wants to ask you first. Change what you like. | 9 | The plan |
| 13 | **Create 3 agents** → "Recommending what comes next" → **3 agents are ready to work** | Click; wait (trimmed) | When you approve, it creates them. Closing this window doesn't stop it: the bell tells you when the team is ready. | 8 | — |
| 14 | The agent list with the new agents | Cursor rests | That's it: one agent, or a whole team, in a minute. Next, we put one to work. | 5 | — |

**Total:** about 1 minute 55 seconds of narration, within 3½ minutes once creating and planning take their time.

## Notes for the build and the edit

- Beat 8: the Create button reads **Create agent** because the role is long. A short role shows its name ("Create Fact Checker").
- Beats 10–13 run on the team's real model (decision D5, settled: an Anthropic key on the demo deck). Planning takes about 45 seconds, and creating the team about 15; trim both.
- Beat 9: cancel out of the picker after the note. Don't create a mail agent here.

## Recorded

`.out/04-your-first-agent/` (`TUTORIAL_KEY_FILE=… SCENES=04 run.sh`), 2:28.

- The new Tender Writer and Forge's team run on the real model (Sonnet / Haiku), so the plan's agent names and the skill cards differ from take to take.
- `8x` is a cut point: back into the picker.
- The ready screen also offers a weekly scheduled scan (**Create 1 task**). Chapter 14 is the place for it, so it isn't clicked here.
