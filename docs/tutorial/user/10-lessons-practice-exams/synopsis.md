# 10 · Lessons, practice and exams

**Length:** about 5 minutes · **Part 3: Making agents yours**

## Synopsis

Correct an agent once and it should stay corrected. Captain keeps each correction as a **lesson**, and lets you check that it learned:

- **In chat:** when you correct it ("from now on…", "no, …"), **Save as a lesson?** appears under your message. The agent's model drafts the lesson; you check it and **Teach it**.
- **It notices too:** when you don't save one yourself, the agent drafts it and asks. The badge beside the bell opens **Lessons to approve**: **Approve**, **Edit** or **Dismiss**. Nothing is learned without your yes, and **Undo** takes it back.
- **Its lessons:** rules, things to ask first, and facts, each with where it came from. **Always in mind** lessons are part of every conversation. The rest come up **when it matters**: when a message is about them.
- **Practice:** give it a task the way a client would. It answers in private: nothing is sent or kept. **Good**, or **Fix it**: say what it should have done, and that becomes a lesson. **Try again** shows the difference.
- **Exams:** questions written from its own documents, asked in private and graded against the section each came from. A wrong answer says why: it didn't look, looked in the wrong place, found it and still got it wrong, or made something up. **Teach it this**, then **Ask the same again** to see it improve.

## By the end, you can

- Turn a correction into a lesson, from chat or from **Lessons to approve**.
- Choose which lessons it always keeps in mind.
- Try it on a task and correct the answer.
- Run an exam and teach it what it got wrong.

## Before you watch

Chapter 9 (the Tender Writer, set up from Northwind's documents).

## Good to know

- A lesson counts from the agent's next message. Nothing is retrained: it's part of what the agent reads.
- A lesson's pin decides where it lives. **Always in mind** is for how it should always write: tone, language, format. Everything else comes up when a message is about it, so a long list doesn't crowd every conversation.
- Lessons your admin taught the agent, or that came with the archetype it was made from, are its **base**. You add to them, but they show a lock and you can't change them.
- Practice and exams run on the agent's own model and count against your daily allowance. A **Quick** exam asks 10 questions; the larger ones ask 25, 60 or 120.

## Demo state (for the recording)

- The **Tender Writer** from Chapter 9, on the team's real model (`TUTORIAL_KEY_FILE`). Before the take, the scene gives it the three Northwind documents (`make_docs.py`) and applies the read, off camera.
- Everything it says is real, so the wording differs from take to take.
- The exam part (`10b`) is filmed separately. See the script's notes.
