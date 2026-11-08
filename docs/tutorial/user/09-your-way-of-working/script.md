# 9 · Teach it your way of working: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Tender Writer's chat, with its skill cards | Cursor rests | The Tender Writer knows how tenders work in general. Now teach it how Northwind writes them, from your own documents and rules. | 8 | — |
| 2 | ⋯ → **Onboarding**: **Overview**, "0 documents · 0 lessons · no exam yet"; **What to do next** → **Add documents** | Click, click | Every agent has an **Onboarding** page: what it was given, what it was taught, and how well it knows it. Start with **Add documents**. | 9 | Add documents |
| 3 | **Set up Tender Writer · Your way of working**: two documents dropped on it ("Drop to add to Tender Writer's documents"); **Upload** adds the PDF; **From your library** | Drop; click Upload; hover | Drop in the documents it should go by: our writing guide, our day rates and our tender process. You can also pick files your agents already made, from your library. | 12 | From your library |
| 4 | The PDF's card: **What is it?** "Our tender process, from go/no-go to submission"; **How should Tender Writer use it?** → **Procedures** | Type; click | For each one, say what it is and how to use it: rules to follow, procedures, reference or templates. Or let it decide. | 10 | How to use it |
| 5 | The spreadsheet's card: "Also 2 tables Tender Writer can query, one per sheet" | Callout | A spreadsheet also becomes tables the agent can query, so prices come back exact. | 6 | The tables line |
| 6 | **How you work**: "Write in British English. Never promise a start date." | Type | Add anything it should always keep in mind. | 5 | — |
| 7 | **Usage**: about 8k tokens, read by Tender Writer's own model | Callout | You see what reading will cost before it starts. It uses the agent's own model. | 6 | Usage |
| 8 | **Read 3 documents** → **Reading your material** | Click | Then read. Your material becomes rules, skills, facts, templates and a glossary. | 6 | — |
| 9 | Close it, close Onboarding: the chat; the bell lights up → **Tender Writer's way of working is ready to review** | Click, Esc; wait; click the bell | It keeps reading with the window closed. When it's done, the bell tells you. | 7 | The bell |
| 10 | The notice → **What Tender Writer starts with**: **Check first**, contradictions and gaps | Click | Nothing reaches the agent until you've checked it. **Check first** lists where your material contradicts itself, or leaves gaps. | 10 | Check first |
| 11 | **Rules**: each with where it came from and **Always in mind**; one left out | Click; untick | Every rule says where it came from. Keep it, reword it, or leave it out. | 7 | — |
| 12 | **What it handles** (the tender steps), **Facts** (the day rates), **When to ask you** (fees over €50,000), **Templates**, **Glossary** | Click ×5 | Procedures become skills, step by step. Facts, like the day rates, come up when they matter. And it knows when to stop and ask you. | 13 | — |
| 13 | **Apply to Tender Writer** → **Tender Writer now works your way**: the counts, and the spreadsheet going in as 2 tables | Click | Apply, and it goes by this from its next reply. | 6 | The counts |
| 14 | **Done**; ⋯ → **Onboarding** again, "3 documents · N lessons"; **Materials**: the tender process, its sections, **The model read all of it** | Click; click, click; click tab; click | **Materials** keeps every document whole. The agent looks things up in them when it needs to. | 8 | — |
| 15 | Close; ask: "What's our day rate for a senior consultant, and when do you need to check with me before quoting?" → the answer | Type, Enter; wait | Now ask it something only your documents know. | 4 | — |
| 16 | The answer: €1,350 a day; ask Maya before a fee over €50,000 | Cursor rests | €1,350, and it checks with you above fifty thousand. That's onboarding: your documents, read once, checked by you. Next: correcting it once, and having it stick. | 11 | — |

**Total:** about 2 minutes 15 seconds of narration, a 5-minute chapter with the read and the answer playing out.

## Notes for the build and the edit

- **The agent:** the scene creates the Tender Writer off camera (`/fd/spawn-process`, archetype `rfp-responder`) on the team's real model.
- **Beat 3:** the drop is a real drop event on the dialog (the files come from `make_docs.py`). The PDF goes through **Upload**, with the file chooser answered off screen.
- **Beat 9:** the read takes about 25 seconds. The bell only rings for a read nobody is watching, so the dialog closes straight after it starts. Cut the wait.
- **Beat 16:** a real model's answer: its words differ from take to take.
- **Not shown:**
  - the reading budget and **Focus on**. They appear only over about 60,000 tokens of material;
  - the **Lessons** tab. Chapter 10 starts there.

## Recorded

`.out/09-your-way-of-working/` (`TUTORIAL_KEY_FILE=… SCENES=09 run.sh`), 3:01. Cut the wait at beat 9, from 0:53 to `9x` at 1:31, which leaves about 2:25.

- **Before the take**, about 6 minutes: the boot and the seed, then the new Tender Writer settling for 2½ minutes. A read in an agent's first minute, while its own first-start model calls run, took over 3 minutes once (a product note). One started later takes about 30 seconds.
- **This take's read:** 8,370 tokens. **Check first** listed 6 points. Applied: 10 rules, 7 skills, 9 facts, 4 ask-first, 3 documents, 2 tables, 2 templates, 4 glossary terms. The rule left out is "Speak to the client as you…".
- **Opened from the bell**, the review starts on any section and closes to the chat. Beat 14 opens Onboarding again from the menu: "3 documents · 23 lessons".
- **The answer (beat 16):** €1,350 a senior-consultant day, from the day-rate sheet. It checks with Maya before quoting over €50,000, naming a reference, or giving a start date.
- **Kept off camera:** in **Materials**, an uploaded Word document lists a temp file name ("tmp….docx") as its first section, so the take opens the tender process instead (a product bug).
