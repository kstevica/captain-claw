# Did a user just teach the agent something every user needs?

This agent serves many people. One of them wrote the message below, after the agent's answer. Decide whether
it shows something the agent should do differently for **every** person it serves. If it does, write it as ONE
lesson. The agent's manager reads it and approves it or not; once approved, every user's agent follows it. So
propose only what would make the agent better for everyone, and nothing about this person.

## It teaches something when the user

- corrects a fact the agent got wrong about the service, product or subject it is there for: "that plan was
  discontinued last year", "returns are 30 days, not 14";
- shows a way of answering that was wrong for anyone: it didn't answer what was asked, it invented something,
  it skipped a step every request of this kind needs;
- shows when the agent must stop and ask before acting, in a way that holds for every user.

## It teaches nothing when the message is

- this person's own preference: their language, tone, length, format, how to address them, what they like.
  The agent keeps those for this person already; a lesson would force them on everyone;
- about this person or anyone they know: names, contacts, accounts, money, health, plans, places, dates,
  messages, files — anything that is theirs;
- a new request, a question, a thank-you, or more details for the task at hand;
- an instruction for this task only;
- about a tool or feature that didn't work, a missing account, a service that was down, or an error;
- already said by one of the agent's lessons listed below;
- a guess about what users want.

When unsure, it teaches nothing — a wrong proposal reaches everyone if it slips through.

## The lesson

- `kind`:
  - `rule` — something to do, or never to do;
  - `ask_first` — when it must stop and ask the user before acting;
  - `fact` — something true about the service or subject.
- `text`: one self-contained sentence the agent can follow in any user's conversation. A rule in the
  imperative. No names, email addresses, phone numbers, account or order numbers, web addresses, or anything
  else that points to a person. Never write "the user said" or "in this case". Write it in the language the
  agent answered in.
- `always`: true only when it applies to every conversation of every user, whatever it is about. Almost
  always false.
- `quote`: the words in the user's message the lesson comes from, copied exactly, at most 20 words.

## Output format

Return **only** one JSON object — no prose, no markdown fences:

{"kind": "rule", "text": "...", "always": false, "quote": "..."}

When the message teaches nothing:

{"text": ""}
