# 10 · Lessons, practice and exams: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

Two recordings: `10-lessons-and-practice` (beats 1–12) and `10b-exams`
(beats 13–18), edited together.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The Tender Writer's chat, empty | Cursor rests | The Tender Writer knows Northwind's documents now. But you'll still want to correct it, and a correction should stick. | 7 | — |
| 2 | Ask: "Draft the fee section for the Lindqvist Logistics tender: 12 senior consultant days and 20 analyst days." → the fee, in euros with the € sign, and its checks under it | Type, Enter; wait | Ask it for a fee section. It builds the fee from the day rates and the volume discount, and rounds it the way the guide says. | 9 | — |
| 3 | Correct it: "From now on, write amounts as EUR 29,500, never with the € sign…" → **Save as a lesson?** under your message | Type, Enter; click the chip | Now correct it. Captain sees that this reads like a lesson, and offers to save it. | 6 | Save as a lesson? |
| 4 | **Save as a lesson**: a drafted **Rule**, **Always in mind** ticked → **Teach it** → "Taught — it's in its lessons now." | Click Teach it; Done | The agent's model drafts the lesson from your words: a rule, something to ask first, or a fact. Check it, keep it always in mind, and teach it. | 9 | The lesson; Always in mind |
| 5 | Its answer: the same fee, in EUR | Cursor rests | It answers with the change, and from now on every conversation starts with that rule. | 5 | — |
| 6 | "Going forward, keep your checks out of my drafts. Put them in a short list after the draft." → the draft, its checks after it; the graduation-cap badge beside the bell lights up | Type, Enter; wait | You won't always stop to save a lesson. That's fine: the agent noticed this one, and asks. | 7 | The badge |
| 7 | **Lessons to approve**: the rule it drafted, **Noticed in your chat**, your words under it; **Edit** → **Every chat** → **Approve**; "Tender Writer learned it"; **Undo** | Click; click, tick, click | Every lesson it notices waits here, with the words it came from. Approve it, edit it first, or dismiss it. Nothing is learned without your yes, and Undo takes it back. | 11 | The card; Undo |
| 8 | ⋯ → **Onboarding** → **Lessons**: the note; **Always in mind**: "taught in a chat", "noticed in a chat"; the pin off and on again | Click ×3; click the pin twice | Here's everything it was taught. **Always in mind** lessons are part of every conversation. The rest come up when a message is about them. The pin moves a lesson between the two. Lessons your admin set are locked: you add to them, not change them. | 15 | The note; the two new lessons |
| 9 | **Practice**: "A buyer emails: 'What is your day rate for an analyst?' Write the two-line reply." → **Try it** → its answer, in EUR | Type; click; wait | **Practice** tries it on a task, the way a client would ask. It answers in private: nothing is sent, nothing is kept. And the EUR lesson is already at work. | 10 | — |
| 10 | **Fix it**: "Sign replies to buyers as Maya Novak, with her direct line: +44 7700 900123." → **Make it a lesson** → the drafted rule → **Teach it** | Click; type; click; click | When an answer isn't right, say what it should have done. That becomes a lesson too. | 7 | The drafted lesson |
| 11 | **Try again** → try 2, signed with Maya's name and line → **Good** | Click; wait; click | Try again, and it does. | 4 | — |
| 12 | Close: the chat | Cursor rests | Corrections in chat, lessons it notices, and practice: that's how it learns. Exams check how well. | 6 | — |
| 13 | ⋯ → **Onboarding** → **Exams**: **A new exam**: the 3 documents ticked, **Quick** · 10 questions, its token estimate, **Focus**, **Start the exam** | Click ×3 | **Exams** check how well it knows all this. Questions are written from its own documents, asked in private, the way your users would ask them, and each answer is graded against the section it came from. **Quick** asks ten. | 12 | Quick |
| 14 | **Start the exam** → **Writing the questions**, then asking, then grading | Click; wait (cut) | It takes a couple of minutes. You can close the window: the bell tells you when it's done. | 6 | — |
| 15 | **Excellent · 9 of 10 right**, 95%; questions and situations; by document | Callout | Nine of ten, and a breakdown: plain questions, situations where a rule decides, and each document. | 7 | The score |
| 16 | **Not right** → "In our tender process, what is a red team and when does it read the draft?" (**Partly right**, **Looked elsewhere**): its answer, what its documents say, what it looked up, **Why it went wrong** | Click; click the question | One was only partly right. You see its answer next to what the document says, what it looked up, and why: it found the process instead of the glossary, and mixed in details from there. | 12 | Why it went wrong |
| 17 | **Teach it this** → "Taught — a lesson from its next message"; **Ask the same again** → (cut) → **8 of 10 right**, **Since last time**: 1 better, 2 worse, 7 the same; the question it was taught: **Right**, "was partly right" | Click; click; wait (cut); click the question | **Teach it this** makes the right answer a lesson. Then ask the same questions again. The one it was taught is right now. Two others slipped: with ten questions, some change is chance, so for a steadier picture, use a bigger exam. | 14 | Since last time |
| 18 | The results | Cursor rests | That's onboarding: your documents, your corrections, and a way to check what stuck. Next: its instructions, model and identity. | 7 | — |

**Total:** about 2 minutes 50 seconds of narration, a 5½-minute chapter with the answers, the exam and its re-run playing out.

## Notes for the build and the edit

- **The agent:** a fresh Tender Writer every take (`SCENES=10 run.sh`). It also keeps what it's told in its own memory, so a second take on the same deck would already write EUR. Before recording, the scene settles it for 2½ minutes, then gives it the three documents and applies the read (about 40 seconds), off camera.
- **Beat 3's words matter.** "From now on" brings up the chip in chat.
- **Beat 6's words matter too.** "Going forward" doesn't bring up the chip, but the agent notices it: the agent drafts a lesson only when your words state a standing rule. "Shorter, please: leave your checks out…" read as a one-off, and nothing came.
- **Beat 6, the wait:** the agent drafts its own lesson a few seconds after its answer. The scene waits for it through the API, then for the badge.
- **No duplicate:** the agent drafted a lesson from the EUR correction as well, but the chip had taught the same one, so it never reaches **Lessons to approve**. If it ever does, beat 7 dismisses it first.
- **Beats 2, 5, 6, 9, 11:** real answers, so the words differ from take to take.
- **Beat 10's fix:** something the model can't guess: Maya's direct line, a UK number from the range set aside for drama. A fix like "say it's excluding VAT" sometimes came unasked.
- **Exams (beats 13–18) needed grader fixes first.** In a trial Quick exam, all four "partly right" answers were actually right:
  - a figure written "EUR 1,850" didn't match "1850" in the spreadsheet's table, so the grader called it made up;
  - two of the grader's explanations came back in Spanish and German.

  Both fixed in [kstevica/captain-claw#478](https://github.com/kstevica/captain-claw/pull/478). A second trial found two more:
  - a figure the question itself gave counted as made up;
  - a situation question set a discount the documents contradict.

  Both fixed in [kstevica/captain-claw#479](https://github.com/kstevica/captain-claw/pull/479).
- **Beat 16 picks itself:** the scene opens a "not right" answer it can explain (a point missed, or a wrong place looked, before "made things up"). If none is wrong, it shows how a right one was graded. The narration follows the take.
- **Not shown:** **Suggest tasks from its documents** in Practice, **Read the parts it missed** in Exams (it needs material too big to read in full), **Pass it on**.

## Recorded

`.out/10-lessons-and-practice/` (`TUTORIAL_KEY_FILE=… SCENES=10 run.sh`), 3:46. Cut the wait in beat 6, from about 1:35 to `6x` at 1:56, which leaves about 3:25 for beats 1–12.

- **Before the take**, about 6 minutes, off camera:
  - the boot and the seed;
  - the new Tender Writer settling for 3½ minutes;
  - the read and Apply, about 40 seconds.
- **The settle needs to run past the agent's first waking.** A new agent makes its own first model call about 2½ minutes in, and a read sent alongside it hung for the whole 300-second timeout ("litellm.Timeout … Connection timed out"). That happened in a first take, and once in Chapter 9 (a product note). The scene also reads once more if a read fails.
- **This take:**
  - **The fee (beat 2):** €29,500. 12 × 1,350 + 20 × 750 = 31,200, less 5% is 29,640, rounded down to the nearest €500.
  - **The EUR lesson (beat 4), drafted:** "Write all amounts as 'EUR 29,500' (the currency code before the number), never with the € sign…", **Always in mind** ticked.
  - **The noticed lesson (beat 7):** "Keep the draft free of checks, assumptions and open points so it contains only text ready to paste. Put those checks in a short list after the draft."
  - **The Lessons tab:** 44 lessons, 12 always in mind.
  - **Practice:** try 1 said "EUR 750", the EUR lesson at work. Try 2 was signed "Maya Novak, Direct line: +44 7700 900123".
- **Small things on screen:**
  - **Lessons to approve** calls it **Every chat**, while the lesson dialogs and the Lessons tab say **Always in mind**;
  - in Practice, the signature's line breaks run together ("Kind regards, Maya Novak Direct line: …").

`.out/10b-exams/` (`KEEP_RUN=1 TUTORIAL_KEY_FILE=… SCENES=10b run.sh`, on the deck scene 10 left), 4:13. Cut two waits:
- the exam, from about 0:24 to `14x` at 2:02;
- the second run, from about 2:27 to `17x` at 3:52.

That leaves about 2:20.

- **The exam:** 10 questions, 95%, about 480k tokens. "Partly right · Looked elsewhere" was the red team question. It answered from the tender process ("three working days"), while the question came from the glossary ("three days before submission"). The demo documents word it two ways, and the exam caught it.
- **Asked again:** 90%, "1 better · 2 worse · 7 the same". The taught question is now right ("was partly right"). The panel's own note says with few questions some change is chance, and the narration says so too.
