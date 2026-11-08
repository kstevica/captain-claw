# Admin 16 · The audit register

**Length:** about 3 minutes · **Part 5: Keeping it running** · Essentials ★

## Synopsis

Every tool call every agent on the deck makes goes into one register: which agent, when, which tool, with what, what started it and how it ended. Each person sees their own agents' calls under Activity; **Audit** shows everyone's.

- **Integrity → Check now:** each row is sealed to the one before it, and agents number their records. The check finds any row that was changed, added or removed, and any record that never arrived.
- **Tool calls:** filter by person, agent, tool, kind (such as Sends out or Money) and outcome (Done, Failed, Refused…), search the parameters and errors, and export what you see as CSV.
- **Keep tool calls for:** older rows are removed automatically. Each removal is logged, and the check starts from the last row removed.
- **Register history:** what happened to the register itself: checks, exports, retention changes and removals.

## By the end, you can

- Find what any agent on the deck did, and when.
- Show that nothing was taken out of the record.

## Before you watch

Chapter 3 (the admin console).

## Good to know

- The register records calls, not chats: what an agent did, not what people said to it.
- An export is itself recorded in **Register history**.

## Demo state (for the recording)

The admin deck after Chapter 11. Setup has Maya's Research Assistant and Proposal Writer and Jonas's Bid Checker (on the scripted model, `replies/a16-audit.json`) do three small jobs with real tools, off camera, so the register lists two people, several tools and one failed call: the Lindqvist outline isn't there to read.
