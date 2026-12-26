# Knowledge bases — documents read once, searched by many agents

[← README](../../README.md) · [All guides](README.md)

New in 0.9.5. A knowledge base is a set of documents that belongs to you, not to one agent. You add the
documents once and attach the base to every agent that needs them. Each agent searches it beside its own
documents, from its next reply. This guide also covers what is new in training one agent on documents: up
to 500 at a time, exams that run in a loop, and progress charts.

**On this page:** [What a knowledge base is](#what-a-knowledge-base-is) · [Make one and add documents](#make-one-and-add-documents) · [Attach it to an agent](#attach-it-to-an-agent) · [Spreadsheets, facts and exams](#spreadsheets-facts-and-exams) · [Share, group and copy](#share-group-and-copy) · [Train an agent on documents](#train-an-agent-on-documents) · [For the operator](#for-the-operator)

## What a knowledge base is

*Velora d.o.o.* (every name in this guide is made up) has a staff handbook, a travel policy and a price
list. Three of its agents need them: one answers staff questions, one prepares offers, one sits at the front
desk. Without a knowledge base you would add the same files to each agent, and pay for reading them three
times. With one, you make **Firm handbook**, add the files once and attach it to all three. When the travel
policy changes, you replace it in one place.

| | The agent's own knowledge | A knowledge base |
|---|---|---|
| Belongs to | one agent | you; many agents search it |
| Holds | documents, facts, terms, tables, rules, skills, exam lessons | documents, facts, terms and tables; rules, skills, ask-first items and templates only as suggestions |
| Change a document | in each agent that has it | once |
| Who reads it | the agent's own model | one of your models, which you pick |
| Best for | how this one agent should work | what several agents should know |

Use the agent's own knowledge for material only that agent needs, or that tells it how to behave. Use a
knowledge base when a second agent needs the same documents, or when you want to share them with a
colleague. An agent can have both.

**Where it is.** Knowledge bases are in the kiosk:

- **More** in the agent column → **Knowledge bases**;
- or **Settings** → **Knowledge bases** (under *What they keep*). On a phone, use this one.

Everyone on the deck can make them, and there is nothing to switch on. The full (classic) layout has no page for
them, and neither does Studio.

## Make one and add documents

### 1. Make it

1. Open **Knowledge bases** and click **New knowledge base** (**New** on a phone).
2. Give it a **Name**, up to 120 characters. Your agents see this name, so say what is in it: *HR
   policies*, *Firm handbook*. Two of your bases can't have the same name.
3. Click **Make it and add documents**. The dialog **Add to Firm handbook** opens.

To add more later, open the base and click **Add documents**. When it already holds something, choose at the
top of the dialog:

- **Add to it**: what you add joins it. A document you give again replaces its earlier copy, and a
  spreadsheet its earlier tables.
- **Replace it**: everything it holds is taken out, and the new documents go in its place.

### 2. Pick the documents

| Source | What it takes |
|---|---|
| **This computer** | Drop files on the dialog, or browse. |
| **Shared folders** | Files, or whole folders, from the folders your agents work in: your own, linked ones, ones shared with you, and mounted Google Drive or OneDrive. Tick a folder and every document in it is added, from its subfolders too. |
| **File library** | Documents your agents made or were given. |

It reads PDF, Word, Excel, PowerPoint, text, Markdown, CSV and HTML, up to 25 MB a file and 500 documents
at a time. A base keeps up to 5,000 documents, so a larger set goes in over several rounds.

Files it can't read are left out, and the dialog says how many and why. A folder is read as it is at that
moment. The base doesn't follow later changes in it.

### 3. Say what to do with each one

Every document is kept whole and is searchable. That costs no tokens. **Reading** is a separate step: a
model goes through the text and takes facts, terms and suggestions out of it. Each document has:

- a switch: **Read** or **Search only**. **Search only** costs nothing;
- how to use it: **Let it decide**, **Rules to follow**, **Procedures**, **Reference** or **Templates**.
  **Reference** sets it to **Search only**, the others to **Read**; you can change the switch afterwards;
- **What is it?**: a line in your words, such as *Travel policy, updated March 2026*. The model that reads
  sees it, and it is kept with the document.

With seven documents or more there is also **Find a document** and the filters **All**, **To read**,
**Search only** and **Problems**. Pick several (hold Shift for a run) to change or remove them together.

A good first round for a big pile: set everything to **Search only**, then switch **Read** on for the few
documents your agents get asked about most.

### 4. Set the cost

The panel at the side has:

- **Reading model**: which of your models reads. A base has no model of its own. A careful model finds
  more.
- **How much to read**: shown when the documents come to more than 60,000 tokens.

  | Choice | Reads at most |
  |---|---|
  | **Quick** | 60,000 tokens |
  | **Standard** | 250,000 tokens |
  | **Deep** | 1,000,000 tokens |
  | **All of it** | everything, with no ceiling |

  You see only the choices that make sense for your pile; the first one that covers everything is called
  **All of it**. With less than all, the sections with the most rules, steps and definitions are read, and
  **Focus on** pulls it towards a subject you name. The rest stays searchable.
- **Pause between parts**: **None**, **1 s**, **3 s**, **5 s**, **10 s** or **20 s**. A long read goes in
  parts, and a short wait after each one keeps you clear of a provider's per-minute limits. It is 5 seconds
  unless you change it, and none for a model on the deck's own machine.
- **Usage**: about how many tokens the read takes, in how many steps, by which model.

On a deck with plans, reading spends your **training allowance**, not the tokens your chats use. See
[For the operator](#limits-on-reading).

### 5. Let it read, then review

1. Click **Read N documents**. If nothing is set to be read, the button is **Continue — knowledge only**.
2. The reading view shows the part it is on, the time and the tokens so far. You can close it: the read
   goes on, and the bell tells you when it is ready. A restart of the deck doesn't lose it either.
   **Stop** ends the read, and what it had found is not kept.
3. Open the base again and look through what was found: facts, terms, and suggestions for how to work. Fix
   what is wrong and take out what you don't want. The review waits for a day.
4. Click **Apply to Firm handbook** (or **Replace what Firm handbook holds**). Nothing in the base changes
   before this.

**Read more later.** A document can be kept but not read, or read in part. **Add documents** lists those under
**Not read yet**. Tick them and click **Add N documents to read**. Only the part that wasn't read before
costs tokens.

### What you may see on the way

| Message | What it means |
|---|---|
| *no text could be read from it (a scanned PDF or a picture?), so it was left out* | The file is only pictures of pages. Run text recognition (OCR) on it first, then add it again. |
| *larger than 25 MB, left out* | Split the file, or save a smaller copy. |
| *… is busy (a rate limit, or overloaded) — trying again in 30 s* | It waits by itself, for about 5 minutes in all. If the model is still busy after that, the read stops and keeps what it has. Next time, pick a longer pause or another model. |
| *Part 4 of 12 (…) couldn't be read by the model, so nothing was taken from it* | The other parts are fine, and that part is still searchable. Read it again later. |
| *Today's training allowance ran out after part 6 of 12* | What was read is kept. Add the rest tomorrow. |
| *A document added more than a day ago is gone — add it again* | Files wait a day between being added and being read. |
| *No model is set up to read with* | Keep the documents as **Search only**, or ask your admin for a model. |

### The base's page

| Tab | What it shows |
|---|---|
| **Documents** | Every document, how much of it was read (**All read**, *40% read*, **Not read**), its sections and its text. The search looks through all of them. |
| **Agents** | Who searches it, and **Attach** and **Detach**. |
| **Tables & suggestions** (**More** on a phone) | The tables from its spreadsheets, what it suggests to agents, and which model read it last. |

The pencil renames it. The bin deletes it for good: its documents, facts and tables go, and its agents stop
searching it.

## Attach it to an agent

From the base:

1. Open it and go to **Agents**.
2. Find the agent under **Your other agents** and click **Attach**.

From the agent:

1. Open the agent's **⋯** → **Onboarding** → **Materials**.
2. On the **Knowledge bases** line, click **Attach** and pick one or more.

You can also pick **Knowledge base** as a source while you set an agent up. It attaches a base instead of
adding documents.

The agent searches the base from its next reply, with no restart. **Detach** stops it at once. The
documents stay in the base and aren't copied into the agent. Its own documents and setup stay as they are.

### What a base suggests

Rules, skills, ask-first items and templates found in the documents never go to an agent by themselves.
After you attach a base that has some, a card says *Firm handbook also suggests …*:

1. Click **Review…** (or **Not now**).
2. Everything is ticked. Untick what this agent shouldn't go by.
3. Click **Add N to Front desk**.

To do it later, open the base's **Agents** tab and click **Suggestions** beside the agent. In the agent's
**Lessons** they are marked *from a knowledge base*. They now belong to the agent and stay if you detach the
base.

### What the agent does with it

1. **Before it answers**, a short note tells it which bases it has and what is in them. If your message
   fits something in its documents or its bases well, the note names up to five sections to look at. This
   calls no model.
2. **Facts** from the base arrive with the messages they bear on, like its own lessons.
3. **It looks things up** with its `knowledge` tool. A search covers its own documents and all its bases
   together, and brings back 5 passages, or 10 at most. It can open a whole section, list the documents, or
   keep to one base or group.

You can steer it in plain words: *Look only in Firm handbook.* To find an exact phrase, put it in quotes and
ask for a search: *Search our contracts for "notice period".*

**Where an answer comes from.** Every passage the agent gets names the document, the section and the base it
came from. Ask for it when you need it: *Name the document and section for each point.* You can check it
on the base's **Documents** tab.

The agent only reads a base. When you ask it to keep a file from the chat, the file goes into its own
knowledge.

### Limits

- An agent searches at most **12** knowledge bases, attached one by one and through groups together.
- You can attach a base to your own agents that run on this deck, but not to Docker agents. An agent
  somebody shared with you gets its bases from its owner.
- The members of a [shared agent](flight-deck.md#shared-agents) get answers from its bases, but can't change
  them.
- Visitors of a [public page](public-agents.md) get no answers from them. For a public agent, add the
  documents to the agent itself.
- An agent's `.captain` file holds its own documents, not the bases attached to it. After you bring an agent
  in on another deck, attach what it needs there.

## Spreadsheets, facts and exams

### Spreadsheets become tables

An `.xlsx` or `.csv` file is searchable as text like any other document. Each sheet with data also becomes a
table, and no model is involved. Agents query the tables for exact values, such as a price or a code,
instead of searching for them in the text.

In the **Tables & suggestions** tab each table has a name such as `kb:price_list_2026`, with the file and
sheet it came from and its number of rows. You don't need the name in a chat: *What does the 5 kg box cost
in the price list?* is enough.

- The tables are read-only. Nothing an agent does changes them. Add the changed spreadsheet again to update
  them.
- A sheet gives up to 100,000 rows and 200 columns, a workbook up to 20 tables, and a base holds up to 50.
- An agent can run SQL on them with its `datastore` tool: `SELECT` only, one base in a query, stopped after
  5 seconds.

### Facts work like lessons

What a read finds as a fact is kept with the base, with the document it came from. For the agents, these
facts work as [lessons](flight-deck.md#onboarding): with each message an agent gets the few that bear on it,
picked by words and by meaning, its own and the bases' together, at most 6 items. When you change the base,
its agents have the new facts from their next reply.

Reading a document is what makes facts. A document set to **Search only** has none, but the agent still
finds its text.

### Exams over a base

An exam checks how well an agent knows its documents, and that includes the bases attached to it.

1. Open the agent's **⋯** → **Onboarding** → **Exams**.
2. Under **Materials**, the documents of a base are listed with the base's name. All are ticked. To test one
   base only, click **None** and tick its documents.
3. Pick the size and click **Start the exam**.

**Teach it this** on a wrong answer makes a lesson for this agent. It isn't added to the base, and other
agents don't get it. If the document itself is unclear, fix the document and add it to the base again.
[More on exams](#exams-in-a-loop) is below.

## Share, group and copy

### Share it with people

This needs a deck with sign-in.

1. Open the base and click the people icon (**Share with people on this deck**).
2. Under **Add people**, pick who and choose **View** or **Edit**.

| | They can |
|---|---|
| **View** | search it, look through it, and attach it to their own agents |
| **Edit** | also add documents to it, read by their own model and on their own allowance |
| Only you | rename it, replace what it holds, delete it, share it |

They find it in their own **Knowledge bases**, with your name on it. You see your own agents by name on the
**Agents** tab, and other people's only as a number. When you stop a share, or they click **Leave**, their
agents stop searching the base.

### Groups

A group is several bases that you attach as one, for example **Legal** with *Contracts*, *Court rules* and
*Firm handbook* in it.

1. On the **Knowledge bases** page, click **New group**, name it and click **Make it**.
2. Under **Add**, click **Add** beside each base that belongs in it.
3. Under **Your other agents**, click **Attach**.

A base you add later reaches the group's agents from their next reply. **Take out** removes one from the
group. Deleting a group leaves its bases as they are.

You can share a group too, to view only. People attach it to their own agents, and the group passes on only
the bases that are yours. A base someone else shared with you stays theirs to share: people with the group see
its name but their agents don't search it.

If a shared group grows and takes somebody's agent past 12 bases, the agent searches the first 12. The rest
are named as *not searched*, so its owner can detach some.

### From an agent you already taught

You set up one agent well, and now a second one needs the same documents.

1. Open the first agent's **⋯** → **Onboarding** → **Materials**.
2. Click **Share as a knowledge base** and check the name.
3. Click **Move into a knowledge base**.

Its documents, the facts found in them, its glossary and its spreadsheets' tables move into the new base.
Nothing is read again. The base is attached back to the agent, which searches it as before. The agent keeps
its rules, skills and templates, and what its exams taught it. Then open **Knowledge bases** and attach the
new base to the other agents.

It is refused for an agent with a public page, because its visitors couldn't reach the documents any more,
and while documents are still being read into the agent.

### From a data room

A [data room](data-rooms.md) keeps a deal's files with every name replaced by a token. You can make a
knowledge base from one, so that your own agents, on any model, work with the deal without seeing a name.

1. [Release](data-rooms.md#release) the files in the room. Only released files are copied.
2. On the **Knowledge bases** page, click **From a data room**. The button shows when you have a room.
3. Pick the room. A room with nothing released can't be picked.
4. Check the **Name**. Agents see it, so keep real names out of it. The room's codename is safe.
5. Click **Make it**. No model reads anything, so it costs no tokens.

**What stays private.**

- The base holds what Claude would read in the room: text with tokens such as ⟦ORG_7⟧, each file's
  anonymized name and its one-line description, and tables from the anonymized spreadsheets. Amounts, dates
  and the story are there, as in the room.
- Every file is checked against the room's vault once more on the way in. One that still carries a real value
  is held back. The base's page says how many were; point at the number to see which.
- A spreadsheet is checked beyond its text too. If that check fails, its text goes in and its tables don't.
- Agents are told to keep the tokens as they are and never to guess who one is.
- In the chat, **Real names** under a reply shows it to you with the names back. Only the room's owner can do
  that, on the deck. The agent never gets them, and people you share the base with see tokens.

**Copy again.** The base is a copy, and it doesn't follow the room. After a new run, newly released files, a
file taken back, or two tokens joined under [Same party?](data-rooms.md#same-party), open the base and click
**Copy again**. It replaces everything the base holds with the room as it is now: documents, terms and
tables. The agents stay attached.

**Limits.** An agent searches one data room's base at a time, because ⟦ORG_1⟧ in one room isn't ⟦ORG_1⟧ in
another. Such a base takes no other documents and can't go in a group. If you delete the room, the base
keeps what was copied, but **Copy again** no longer works. If the room's vault goes too, nobody can put the
names back.

## Train an agent on documents

This part is about one agent and its own knowledge. [Onboarding](flight-deck.md#onboarding) in the Flight
Deck guide explains the page as a whole; here is what 0.9.5 adds.

### Up to 500 documents in one go

1. Open the agent's **⋯** → **Onboarding** → **Materials** → **Add documents**.
2. Add up to 500 documents (it was 12). The sources, filters and bulk changes are those
   [described above](#2-pick-the-documents), **Shared folders** included. You can also write instructions of
   your own.
3. Choose **How much to read** and **Pause between parts**.
4. Click the read button, review what was found, and click **Apply to Front desk**.

It works as for a knowledge base, with these differences: the agent reads with its own model, and the rules,
skills and templates go straight into its setup when you apply.

**All of it** (since 0.9.5) reads everything, however long. The rules, facts, terms and templates it finds
are all kept; earlier versions kept only so many of each. Skills stop at 256.

A long read takes time and tokens, so plan it. With the pause at 5 seconds, a read of 200 parts waits about 17
minutes in all, on top of the reading itself. Set **None** for a fast provider with generous limits, and 10
or 20 seconds if you keep seeing *is busy*.

### Reset…

**Reset…** in **Materials** starts an agent's knowledge over.

- Always removed: what its setups gave it. That is its documents and their tables, its skills, and the
  rules, facts, glossary and templates read from them.
- **Also what it was taught**: lessons from you, its chats, practice and exams.
- **Also its exams**: every exam and loop, and the progress curves.

Then click **Reset knowledge**. It can't be undone: you would have to give it the documents again. Its
conversations, memory and practice tasks stay. What an admin taught someone's agent stays when that person
resets it. Knowledge bases stay attached. Stop a running exam first.

### Exams in a loop

One exam (**Quick** 10 questions, **Standard** 25, **Deep** 60, **Marathon** 120) shows where an agent
stands. A loop repeats exam, teaching and asking again, like rounds of training.

1. Open **Onboarding** → **Exams** and choose **A loop of exams**.
2. Tick the documents to ask about under **Materials**.
3. **How many exams**: 2, 5, 10, 20 or 50. Each has new questions, and leans to parts no exam has asked about
   yet.
4. **Questions in each**: 5, 10, 20, 30, 60, or a number of your own, up to 120.
5. **Teach it what it gets wrong**: every answer that wasn't right becomes a lesson.
6. **Then ask again**: **Don't**, **What it was taught** or **Every question**. The last one also shows
   answers that a new lesson broke.
7. **Stop early**, if you like: when an exam scores 80%, 90%, 95% or 100%.
8. **Focus** (optional) and **Pause between calls** work as for one exam. The pause is for the calls that
   write and grade the questions; the agent answers at its own pace.
9. Read the line with the number of questions, tokens and time, then click **Start N exams**.

Look at that line before you start: a loop of 50 exams with 120 questions each asks 6,000 questions, plus the
ones asked again. Start with 5 exams of 10.

You can close the dialog. The bell tells you when the loop ends. It stops when your training allowance runs
out, and also when the deck restarts. Nothing done so far is lost: open the loop and click **Continue**, and it
goes on from where it was, in the middle of an exam too.

The agent answers in private. Nothing from an exam goes into its memory, and it can't send or change anything
while it is examined.

In Studio, one read takes up to 100 documents, and a loop has up to 10 exams of 20 questions.

### Progress

**Progress** in **Exams** draws every finished exam as a point, so you see a direction and not only the last
score.

- **New questions** and **Asked again** are apart. The first shows what the agent knows, the second what the
  teaching left. If only the second goes up, it is remembering answers, not learning the material.
- **Accuracy**: the share of right answers, where partly right counts half. You can split it into
  **Questions**, **Situations**, **Parts it read** and **Parts never read**.
- **Loss** or **Perplexity**: lower is better.
- **Why answers went wrong**: **Didn't look**, **Looked elsewhere**, **Found it, got it wrong**, **Made
  things up**.
- **Did the teaching stick?**: taught answers that are right now, beside wrong ones that came right without
  teaching.
- **Getting better**, **Getting worse** and **Every topic**: where to add documents or correct lessons.

With few questions, some of the change is chance. **Smoothing** shows the trend through it. **Start over**
empties the curves; the exams stay. The deck keeps an agent's last 40 exams whole.

What to do with a result:

| You see | Try |
|---|---|
| **Didn't look** is high | A lesson such as *Check the price list before you quote a price*, marked *Always in mind*. |
| **Looked elsewhere** is high | Clearer headings and titles in the documents. Take out old versions. |
| **Parts never read** scores much lower | Read more: **Read the parts it missed** on an exam, or a bigger budget. |
| **Found it, got it wrong** is high | A stronger model for this agent, or a simpler text. |

## For the operator

### Where it is kept

Everything is under `knowledge-bases/` in the deck's data folder (`FD_DATA_DIR`):

| Path | What it is |
|---|---|
| `kb.db` | The list of bases, who owns them, groups, and which agents have them |
| `<id>/knowledge/` | The documents as Markdown, with the index page, facts and glossary |
| `<id>/kb.json` | What the base holds and what was read of it |
| `<id>/tables.db` | The spreadsheets' tables |
| `<id>/index/` | The search index, made from the documents |

**Back up** the whole `knowledge-bases/` folder together with the rest of the data folder. Shares between
people are in the deck's main database, so back the two up together. `index/` can be left out: it is made
again from the documents.

An agent's own knowledge stays in that agent's folder, as before.

### The first start after the update

- **Restart the agents, not only Flight Deck.** The new search, the `knowledge` tool's bases and the `kb:`
  tables run in the agent.
- **Each agent's first start adds two indexes** to its memory database. This happens once. On an agent with
  many long documents it can take a while.
- **A file named after the memory database, ending in `.vectors.npz`**, appears beside it once there are
  enough passages. It lets search start fast. It is a cache: safe to delete, and no need to back up.
- A new or changed base is indexed in the background after **Apply**. A big one takes longest the first
  time, since every passage gets its vector then.

### Memory

Flight Deck itself searches the bases, so their indexes are in its memory, not in the agents'. It holds up to
12 at once, within 15% of the machine's memory (or the container's limit), and never less than 200 MB. The
least used go first, and one nobody searched for 30 minutes is let go when another is opened. It opens again
on its next search.

### Limits on reading

Reading documents, exams, practice and drafting lessons spend a person's **training allowance**, apart from
their tokens for chats. It is **Training AI tokens a day** in **Admin console → Usage & limits**: 2,000,000 on
the free plan, 10,000,000 on premium and no limit on enterprise, unless you change them. `0` means no
limit. It doesn't hold admins, people whose agents run on their own AI keys, or a deck without sign-in.

### Settings

Environment variables of Flight Deck:

| Variable | Default | What it does |
|---|---|---|
| `FD_DATA_DIR` | the deck's data folder | Where `knowledge-bases/` is. |
| `FD_SETUP_PAUSE_S` | `5` | Since 0.9.5. Seconds between the parts of a read, and between an exam's calls, when nobody picks. `0` for none. A model on the same machine gets no pause unless someone picks one. |
| `FD_SETUP_REASONING` | off | How hard a thinking model thinks while it reads: a level, or `auto` for the model's own. |
| `FD_SETUP_TOKENS_PER_MIN` | – | Retired in 0.9.5. `0` still means no pause, unless `FD_SETUP_PAUSE_S` is set. Other values do nothing. |

Keys in `config.yaml`. For a base, the deck's own configuration counts; for an agent's own documents, the
agent's.

| Key | Default | What it does |
|---|---|---|
| `memory.max_knowledge_file_bytes` | `10000000` | Since 0.9.5. The largest file in a `knowledge/` folder that is indexed. |
| `memory.max_knowledge_files` | `3000` | Files indexed in an agent's own `knowledge/` folder. It doesn't limit a base. |
| `datastore.max_tables` | `50` | Tables in one base, and in an agent's datastore. |
| `datastore.max_query_rows` | `500` | The most rows one query brings back. |

### Fixed limits

| What | Limit |
|---|---|
| Documents in a base | 5,000 |
| Documents in one read | 500 (100 in Studio) |
| One file | 25 MB, and the first 6,000,000 characters of its text |
| Bases an agent searches | 12 |
| Data-room bases for one agent | 1 |
| Passages from one search | 5, or 10 at most |
| Sections named before a reply | 5 |
| Rows in one table | 100,000 |
| Exams in a loop | 50, with up to 120 questions each (10 of 20 in Studio) |
| A finished read waiting for review | a day |
