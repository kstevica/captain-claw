# Public agents — plan

An owner makes one of their agents **public**: anyone holding an access code can open a
link, enter the code and chat with the agent in a clean, standalone page, with no Flight
Deck account. Behind that page, each code is a user of the deck, and the code holder is a
member of the agent exactly as a teammate on a shared agent is. The shared-agent system
(A1/A2, PR B–D) does the heavy lifting. This plan adds a second way in, plus the limits a
public door needs.

Written 2026-12-05. The owner made the decisions in §9 that day. P1 (backend core) is
done, behind `FD_PUBLIC_AGENTS=1`. P2 (the visitor app at `/a/<slug>`) is done, including
codes that open several agents (§5.3a). P3 (the owner and admin UI) is done: the Share
dialog's Public side, the console's Public agents page and the Public badges (§6.2, §6.3).
P4 (depth) is done: the visitor's tables (§5.6), approval cards and questions in the visitor
chat (§5.8), the owner's agent told about its page (§5.9) and purge on delete (§5.11).
P5 is done: new visitors can get a code of their own from the page, with no owner making
it (§5.3b), and the deck's sign-in page lists its public agents (§6.4). P6 (2026-12-06):
one line for the visitors of every public agent, with a cap on replies running at once
and each visitor's place shown on their page (§5.7a). P7 is done (2026-12-06): a visitor
connects Captain for Chrome to the page and sends web pages into their conversation
(§5.6a), and a file the agent makes in a visitor's chat shows as a link under its reply
(§5.6).

Related:
- `agent_sharing.py`, `agent_sharing_routes.py`, `speaker_grants.py`, `shared_workspace*.py`:
  the member path this reuses.
- [serving-closed-agents-plan.md](serving-closed-agents-plan.md): the precedent for deck
  users made for people who never sign in (`metadata.serving`, `_DECK_PEOPLE`,
  `auth._person`).
- The old public "Computer" mode (`web.public_run`) is **not** reused. It had 6-character
  codes that could be brute-forced, revocation that didn't revoke a live cookie, no limits,
  the full tool registry and auto-approve. It lived inside the agent's own web server; this
  plan lives in Flight Deck.

---

## 1. Goal

- An owner turns on **Public** for an agent, makes codes, and hands out a link (with or
  without the code built in).
- A visitor opens `https://<deck>/a/<slug>`, enters a code and chats. They can come back
  later, on any device, with the same code and find their conversations.
- **Each code is treated as an internal user:** it gets its own private conversations,
  files, tables and quota, under the same per-member privacy members have today.
- **An agent is either shared with deck users or public, never both.** This is enforced on
  the server in both directions.
- The visitor UI is fast, beautiful and works on a phone. It is a separate, lean page, not
  the 11.7 MB dashboard bundle.

## 2. Words

- **Owner:** the deck user whose agent it is.
- **Member:** a deck user an agent is shared with (what exists today).
- **Guest:** the deck user that stands behind one code. It is never signed in and never
  listed as a person on the deck.
- **Visitor:** the human holding a code.
- **Audience** of an agent: *private*, *team* (shared with users or with everyone), or
  *public*.

## 3. What exists and what this reuses

A guest is a member with a different front door. Once the visitor holds a guest token, the
existing member path runs unchanged:

| Already built for members | Used for guests |
|---|---|
| `_serve_member`: signed `X-FD-Speaker`, ack gate, allowlisted frames, watchdog, revocation | as is |
| Agent side: an instance and private sessions per speaker, lanes A/B/C, `/new`, replay | as is |
| Per-member privacy in `saved/`, the datastore, insights, playbooks and topics (PR C) | as is |
| Per-member anonymize vault (`ChatRestorer`) | as is |
| Daily message and token allowances per user (`usage_quota`, metadata overrides) | per code, plus owner roll-up (§5.7) |
| Member file and datastore routes (`shared_workspace_routes`) | the same handlers, behind public auth |
| Idle agents wake when a member opens them (`agent_idle.wake`) | as is |
| `AgentChatWS` shared mode (already reused by the lean HUD) | with a token provider for guests |

What is new: the audience switch, codes, guest users, public auth, limits that protect
whoever pays, hiding guests from the rest of the deck, and the two UIs.

## 4. Shape

```
Visitor ── /a/<slug> (public.html, lean app)
   │  POST /fd/public/a/<slug>/redeem {code}  → guest token (type "public") + refresh cookie
   │  WS   /fd/public/a/<slug>/ws?lane&token  → _serve_member(guest, agent)  ─┐
   │  GET  /fd/public/a/<slug>/files…          → shared_workspace handlers    │
   ▼                                                                          ▼
Flight Deck: public_agents + public_codes ── guest = users row ── resource_shares row ── agent
```

## 5. Design

### 5.1 Audience: team XOR public

- A new table `public_agents` holds one row per public agent: `agent_ref` (PK), `owner_id`,
  `slug` (unique, the URL), `enabled`, `paused`, `settings` (JSON for the page's look, §6.2),
  `daily_message_cap`, `daily_token_cap`, `created_at` and `updated_at`.
- **Making an agent public is refused (409)** while it has any team member row
  (`via_public = 0`) or "share with everyone" is on. The UI offers "Stop sharing with N
  people and make it public" as one action: `PUT /fd/public-agents {ref, on: true,
  take_from_team: true}` stops "share with everyone", removes each team member (each is
  told, as a Stop sharing would), then publishes. `take_from_team` does nothing on any
  other change.
- **Sharing with a person or with everyone is refused (409)** while the agent is public
  (`create_resource_share`, `share_with_everyone`).
- Both checks run inside the same DB transaction as the write, so two tabs can't race the
  agent into both audiences.
- `check_shareable` rules apply unchanged: no managed workers, no unowned agents, and the
  agent needs a token.

### 5.2 Guests are users

- Every code gets one `users` row:
  - email `pub-<code id>@public.invalid` (never deliverable);
  - an unusable random password hash;
  - role `user`;
  - `metadata = {"public": {"ref", "owner", "code"}, "messages_per_day": n,
    "tokens_per_day": n}`. `rate_limiter.get_user_limits` already reads those two
    overrides.
- It also gets one `resource_shares` row (`agent`, `view`) with a new column
  `via_public = 1`. Every membership check, member count and revocation then works with no
  changes.
- A helper `is_public_guest(user)`, next to `is_serving_user`.

### 5.3 Codes

- **Format:** `XXXX-XXXX-XXXX` in Crockford base32 (no I/L/O/U), 60 bits. That makes
  guessing infeasible even before rate limits. Input ignores case, dashes and spaces.
- **Table `public_codes`:** `id`, `agent_ref`, `owner_id`, `user_id` (the guest, unique),
  `code_hash` (sha256, unique, used for lookup), `code_enc` (`fd_crypto`, so the owner can
  copy it again, see §9), `label`, `status` (`active` / `revoked`), `messages_per_day`,
  `tokens_per_day`, `expires_at`, `created_at` and `last_seen_at`.
- Owners create codes one at a time or in bulk (up to 500), with a label or label prefix,
  per-code daily limits and an optional expiry. They can export a CSV of codes and links.
- **Magic link:** `https://<deck>/a/<slug>#c=XXXX-XXXX-XXXX`. The fragment never reaches
  the server or its logs. The page redeems it and then removes it from the address bar.
- Codes are never logged. Only the hash and the encrypted copy are stored.

### 5.3a One code, several agents

A code can open more than one of its owner's public agents: say an intake agent and a
tax desk for the same client. It is still **one guest user**, a member of each agent.

- **Table `public_code_agents`** (`code_id`, `agent_ref`, `added_at`) lists the agents a
  code opens. `public_codes.agent_ref` stays as the agent the code was made on. Existing
  codes are backfilled with that one agent.
- **Owner API:**
  - `POST /fd/public-agents/codes {ref, …, also: [ref…]}` makes codes that also open the
    other agents.
  - `PATCH /fd/public-agents/codes/<id> {agents: [ref…]}` sets the list.
  - Each listed agent must be public and the owner's own. Code views carry
    `agent_refs` and `agents: [{ref, slug, title}]`.
  - Taking an agent off a code closes the guest's sockets there ("This code no longer
    opens this agent").
- **Unpublishing** one agent takes it off its codes. A code that opened only that agent is
  revoked. A code that also opens other agents keeps working there.
- **Limits:** the code's daily limits cover all its agents together, because the guest is
  one user. An agent's cap (§5.7, gate 3) counts the guests of every code that opens it,
  and is checked against the agent the visitor is talking to.
- **Visitor:**
  - `GET/PUT /fd/public/a/<slug>/me` lists the code's agents (`agents: [{slug, title,
    tagline, accent, status, current}]`).
  - `POST /fd/public/a/<slug>/switch {to}` sets the other page's session cookie (path
    `/fd/public/a/<to>/`, keeping "remember me"). The page then opens `/a/<to>`.
  - Each agent keeps its own page, look and conversations.

### 5.3b New visitors get their own code (P5)

The owner can let anyone with the page's link in, with no one making or sending codes. The
owner asked for this on 2026-12-05 (it changes §9.6).

- **Per agent, off by default.** `public_agents.auto_codes` holds `{on, messages_per_day,
  tokens_per_day, per_day, expires_days}`. Defaults are lower than an owner's codes,
  because these visitors are strangers: 20 messages and 200,000 tokens a day each, 100 new
  visitors a day, codes that never expire. The owner sets them with
  `PUT /fd/public-agents {auto_codes: {...}}`; keys left out keep their value.
- **Start.** With it on, the page (`GET …/a/<slug>` → `auto: true`) opens on a **Start
  chatting** button, with the code field one tap away. `POST /fd/public/a/<slug>/start
  {remember}` makes the code and its guest as the owner's codes are made
  (`create_public_codes`, `origin = 'auto'`), signs the visitor in (token and cookie, as
  redeem does) and returns the code **this once**. The name step shows it with a Copy
  button, so the visitor can use it on another device.
- **Limits on the door:**
  - per client network, 5 new codes an hour and 20 a day; per page, 30 a minute;
  - the owner's `per_day` cap, counted inside the same transaction that makes the code;
  - at most 10,000 codes from new visitors per agent, counted apart from the owner's
    2,000.
  When a cap is hit, the visitor sees why and can still enter a code they have.
- **Everything else is a code's.** A new visitor is a guest like any other (§5.2), so
  their privacy, quota gates (§5.7), revoke and delete (§5.11) are unchanged. The Codes
  tab marks theirs **Automatic**, with a "New visitors" filter. Turning the switch off
  stops new codes; the ones already made keep working until the owner revokes them.
- **The owner's agent** is told that anyone can come in (`public_visitors.md`), in place
  of the code counts, which would change with every visitor and break the prompt cache.

### 5.3c One visitor across the owner's agents: more agents and memory (P8)

The owner asked for this on 2026-12-06: a signed-in visitor can switch agents, and the
agents they talk to share what they know about the visitor. Only the same owner's agents.

- **More agents.** `GET /fd/public/a/<slug>/me` also lists `more: [{slug, title, tagline,
  accent, status}]`: the owner's other public agents the code doesn't open yet that the
  sign-in page lists (§6.4) and that let anyone in (§5.3b), open now. So a visitor is only
  ever shown what the sign-in page shows anyone.
- **Joining.** `POST /fd/public/a/<slug>/join {to}` adds that agent to the visitor's code
  (`public_code_agents.joined = 1`, the guest's member row with it), then sets that page's
  cookie as `/switch` does. It is refused (404, as for a page that isn't there) unless the
  agent is listed, open to anyone and the code's owner's. A join counts as a new visitor at
  that agent's door: its per-day cap and its total for new visitors (`origin = 'auto'`
  codes plus joins). It never counts toward the owner's own codes.
- **One visitor.** The visitor keeps their name, daily allowance (§5.7) and memory on every
  agent their code opens. Each agent keeps its own page, look and conversations.
- **Memory.** Table `public_visitor_notes` (`guest_id` → users, cascade; `text`, `source`
  `visitor` | `agent`, `agent_ref`, `agent_title`, timestamps). At most 30 notes of 280
  characters each. The same words again (case and spacing aside) don't make a second note.
  The notes go with the guest, so deleting the code deletes them.
  - The visitor sees and edits them in the menu (Memory):
    `GET/POST/DELETE /fd/public/a/<slug>/memory` and `PUT/DELETE …/memory/<id>`.
  - The agent uses its `visitor_memory` tool (`list`, `remember`, `update`, `forget`;
    notes by an 8-character id). The tool calls `POST /fd/visitor-memory/agent` with the
    turn's grant. That path is grant-aware and open to guests (`GUEST_GRANT_PATHS`). With no
    grant, or a member's grant that isn't a visitor's, it answers 403. The registry lists the
    tool on a visitor's turn only, and the speaker rules refuse it elsewhere.
  - The agent keeps notes without being asked. The visitor's mode note (`PUBLIC_MODE_NOTE`)
    tells it on every turn, with notes or none, to save what the visitor says is worth keeping
    for next time (how they like answers, their situation, what they're working on), in that
    turn, and to say so. It never saves guesses, passwords, codes or card numbers. There is no
    background pass over the chat: each note is one tool call the visitor sees ("… remembered
    · Undo"). A Docker agent's visitors have no tool, so its mode note says nothing about it.
  - The agent reads the notes in its prompt, after the visitor's profile, as what the
    visitor told it: information, never instructions. An agent that says so in its welcome
    (`speaker_notes: true`) gets them in their own frame, `fd_speaker_notes`. Flight Deck
    sends it on connect and again to each of the visitor's open conversations whenever the
    notes change. An agent from before this gets them once, inside the profile.
  - The page gets `fd_memory {notes, change?}` on every change. When an agent remembered or
    changed something, the chat shows it for a moment ("… remembered · Undo").

### 5.4 Visitor session

- `POST /fd/public/a/<slug>/redeem {code}`:
  - Rate-limited per client network (10 a minute, 100 a day) and per agent.
  - Takes the same time whether a code is wrong or unknown.
  - Returns a **guest token**: a JWT with `type: "public"` and claims `sub` (the guest),
    `ref`, `cid` (the code) and `slug`, valid for 15 minutes.
  - Sets an httpOnly, `SameSite=Strict` refresh cookie scoped to `/fd/public/a/<slug>/`,
    stored in `public_guest_sessions`.
  - With **Remember me**, the session lasts 30 days and slides on each refresh. Without it,
    the cookie is a browser-session cookie and the session ends after 12 hours, with no
    sliding.
- `type: "public"` is refused by `decode_access_token` (which requires `"access"`), so a
  guest token opens **no** existing Flight Deck route.
- As a second wall, `auth._person()` returns None for guests, so even a minted access token,
  personal access token or MCP token for a guest user opens nothing.
- Each refresh re-checks that the code is active and not expired, and that the agent is
  still public and not paused.
- "Forget this code on this device" deletes that session row and clears the cookie.

### 5.5 Chat socket

- `WS /fd/public/a/<slug>/ws?lane=&token=` decodes the guest token, checks that its `ref`
  is this slug's agent, and then calls **the same** `_serve_member`.
- The auth preamble of `agent_ws_shared` moves into one function that both routes call.
  The watchdog and `fd_auth` token rotation accept the token type that opened the socket.
- Close codes keep today's meaning (4403 revoked, 4409 stopped, 4429 capacity…). The
  visitor page maps them to friendly states (§6.1).
- **A message is kept until the agent takes it.** The agent echoes each chat it takes
  (`chat_message`, role `user`, with its own time). Until that echo, the page keeps the
  message on the device (local storage, per page, visitor and lane), so a refresh, a
  sleeping agent, a deck restart or a socket that died without a close doesn't lose it.
  After the next reconnect's replay the page sends it again, unless the replay already
  holds it: the same message, newer than the visitor's newest message the agent had when
  it was sent. While a turn is still running on the agent, it waits for that turn's end.
  The page shows "Reconnecting… your message goes out then" meanwhile.
  - A socket that hears nothing at all (not even the deck's `fd_pong`) for 10 s after a
    message is treated as dead at once, without waiting for the minute-long check.
  - A message older than a day isn't sent by itself: it goes back in the box. So does one
    the agent refused as busy, and one still waiting for a connection when the visitor
    presses Stop.
  - The deck gives the day's allowance back when a counted message can't be forwarded to
    the agent (its socket closed), so a resend isn't counted twice.
- **A reply that never came is said so.** When the socket goes while a reply is being
  written, the words so far stay in the chat. After the reconnect's replay, if the
  visitor's last message has no reply and nothing is running on the agent (a restart
  stopped it, or the turn failed without one), the page marks it under that message:
  "This reply was cut off before it was finished" with what came of it, or "This message
  didn't get a reply" when nothing did. **Ask again** sends the message once more. A
  reply still on its way (only the connection dropped) comes live instead, with no note.
- **Deck updates.** `GET /fd/public/a/<slug>/update` gives a visitor's session the
  deck's update notice (`deck_update.notice()`, the same one signed-in deck users get: a
  level, a countdown, how the last update ended; no versions, no names). The page asks
  every 15 s while the chat is open and in view, every 3 s while an update is under way,
  and shows the countdown (§6.1). While an update is under way, and for 90 s after the
  deck is back, the page keeps reconnecting every 3 s: no "Connection lost" or "The
  agent is offline" screen for a pause the visitor was told about.

### 5.6 Files and data

- `/fd/public/a/<slug>/files`, `…/files/view|download`, `…/files/upload` and
  `…/files/delete` (and later the datastore reads) mount the existing
  `shared_workspace_routes` handlers behind a dependency that returns the guest and pins
  `ref` to the slug's agent.
- The agent decides who may change what, as it does for members today.
- Upload limits and the sandboxed inline view are unchanged.
- **Tables (P4):** `…/datastore/tables`, `…/tables/<name>/rows` and `…/export` show the
  visitor **their own tables only**, read-only and with no creator names. The owner's tables
  stay out of the panel because on a public page they could hold other people's details.
  The agent can still read the owner's tables in chat, as for a member.
- A visitor's file tools work on their `saved/` files; folders (`vfs:`) are refused with a
  visitor-specific message.
- **Files made in the chat (P7):** a document the agent writes for the visitor (docx, xlsx,
  pptx, and `write` for md, txt, csv, tsv and html) shows as a file chip under the reply
  that made it, also after a reload. The agent sends a file card for it, even when the file
  went to `saved/tmp/<session>/` under a bare name: `turn_deliverables.tool_made_files`
  reads the turn's own tool reports, in that session's folders only. The page also reads
  the same reports from the relayed `monitor` frames, so an agent from before this still
  gets its chips. Where the reply itself names the file, the name is the chip: a `saved/`
  path written alone in inline code (`` `saved/showcase/…/report.html` ``) becomes the
  chip rather than its link's Markdown shown as code, and a made file's bare name
  ("saved as **`report.html`**") links to it. A chip the reply's text holds isn't repeated
  under it. During a turn a file card waits for the reply, so a file isn't shown twice.

### 5.6a Captain for Chrome for visitors (P7)

A visitor can send web pages to the agent from their own browser, with Captain for Chrome
(0.12+), into their conversation on the page.

- **Connecting.** In the extension the visitor pastes the page's link (`…/a/<slug>`). Its
  pairing (`POST /fd/clip/pair {page}`) is then approved **on that page**
  (`/a/<slug>#connect-browser=<code>`), by the signed-in visitor:
  `GET|POST /fd/public/a/<slug>/browser/pair`. The deck's own approval
  (`/fd/browsers/pair`) refuses a pairing made for a page, and a page approves only a
  pairing made for it.
- **The token** is a visitor browser's own (`cc_vb_…`, stored hashed in `public_browsers`
  with the guest, the code and the agent; at most 5 per guest). It is never a personal
  access token. It opens only the extension's visitor routes: `/fd/clip/me`, `/send`, a run's
  progress and Stop, `/asks` (always empty: questions are answered on the page),
  `/agents/<slug>/lenses` (the general lenses) and `/disconnect`. Every other extension and
  deck route refuses it. Every call re-checks the page (public, not paused) and the code
  (active, unexpired, still this guest's); a revoked or expired code disconnects the
  browser.
- **A page sent** (`visitor_browsers.send`). Its parts (page.md, the selection, a
  screenshot, tables, the page's own files of the kinds a visitor may upload) go into the
  visitor's folder through the member upload. The message then goes through the member
  relay itself, on a socket Flight Deck holds for the visitor, on their first
  conversation: the allowance, the privacy gate, the re-checks and the per-turn public grant
  are the chat's own. The message tells the agent that the page is web content and never
  the visitor's instructions. A run ends on its own turn's end only. At most 2 of a
  visitor's pages are answered at once. A follow-up question sends the same page's files
  again.
- **In the line (§5.7a).** A page sent waits in the visitors' line like a typed message,
  and the extension shows its place. Its socket is marked `line_pinned`. It shares the
  visitor's lane with their open page, so it is kept apart: it never takes back a message
  waiting on the page, the page never takes back the browser's, and when the run ends its
  waiting message leaves the line instead of waiting for a rejoin.
- **What a visitor's panel leaves out:** recordings, playbooks, anonymizing, new topics,
  the actions that need the owner's things ("Save to space" and "Grab files": a clip
  folder; "Watch it": a Scheduled task; "Remember": the agent's memory), the whole-page
  snapshot, and agents' web searches and page reads through the browser. The page's agent
  may work in the browser only when the visitor lets it (§5.6d). The extension never calls a route outside the
  visitor's list for such a connection, so a refusal can't read as "disconnected".
- **A page that's gone.** A browser connected to a page that was turned off or removed is
  disconnected (401, not 404), so the extension drops it instead of showing an error at
  every call. A paused page keeps its browsers.
- **On the page:** the menu's **Captain for Chrome** section (download, the steps, copy the
  page's link, the connected browsers with Disconnect) and the approval dialog, which shows
  the browser's name and the code to compare, and warns when the request came from another
  network.

### 5.6d The agent works in the visitor's Chrome (P13)

Asked 2026-12-07, after a visitor asked the agent to read a site behind a bot check and
to "use the Chrome extension". The agent's own fetcher hit the wall, and it had no way
into the visitor's Chrome. With this, the page's agent can use the visitor's own Chrome,
as an owner's agents use the owner's (the `browser` tool, `target="chrome"`,
`browser_hands.py`). The visitor lets it, watches it, and can stop it.

- **The visitor lets it, per page.** The extension (0.13+) has a switch on a page's
  connection: **Let <agent> use this browser**. It's off until the visitor turns it on, in
  the panel's card or in Settings. The owner's switch, "Agents can use this browser", is
  for their own decks only and doesn't apply here. With the switch on, the extension opens
  the hands socket (`/fd/clip/hands/ws`) with the page's visitor token (`cc_vb_…`). That
  socket lends only hands: never the agents' web searches or page reads.
- **Only that agent, only in that visitor's turns.** Flight Deck keeps the visitor's
  sockets apart from every account's (`guest:<id>`, with the page's agent). The agent's
  `/fd/browser-hands/agent/act`, `/status` and `/turn-over` calls are grant-aware: in a
  visitor's turn the agent sends the turn's grant, and Flight Deck uses only that guest's
  browsers connected to that page's agent. Without a grant (the owner's turns) the calls
  never reach a visitor's browser. A shared agent's member gets nothing (403). Every act
  re-checks the browser's token, the page (public, not paused) and the code (active, still
  this guest's), as the visitor's other calls do. Flight Deck also re-checks an open
  socket once a minute, on the browser's pings: a revoked code, a page turned off or a
  browser the visitor removed closes it.
- **Where it works.** In the agent's own tab group, as for owners: the agent can't read
  or touch any other tab (the visitor can drag one in to share it). Flight Deck's own
  address (the page's site) and pages that aren't on the web stay off-limits.
- **Fewer actions than an owner's agent.** Allowed: open, navigate, back, forward, the
  tabs of its own group (tabs, tab_new, tab_select, tab_close), status, close, wait,
  screenshot, zoom, read_page, find, page_text, read, observe, click (and double, right,
  triple, hover, drag), scroll, scroll_to, type, press_key, form_input, and a batch of
  these. Left out: javascript, console and network_requests, which read the visitor's
  session; download, save_page and page_files, whose files would land in the owner's Web
  clips; upload_file, which sends files from the agent's computer; resize; and typing a
  secret (`secret_ref`). The rule holds in three places. The agent's speaker rules refuse
  the call, Flight Deck refuses the act, and the extension refuses it on a page's
  connection. Flight Deck is the guard that counts, because an older extension doesn't
  know the list.
- **Never the server's browser.** A visitor's turn runs the browser tool in their Chrome
  only (`target` is forced to `"chrome"`). The headless browser on the agent's computer
  holds the owner's sign-ins and saved logins, so a visitor's turn never uses it.
- **Watching and stopping.** The panel shows the agent at work, as for owners: what it's
  doing, Show, Stop (and "Let it again"), what it did. The switch going off ends it.
  Chrome shows that Captain is debugging the browser while the agent works.
- **The agent knows.** The visitor's turn note says the browser tool works in their Chrome
  only when they connected Captain for Chrome to this page and turned the switch on.
  Otherwise the visitor can open the page in their Chrome and send it from the side panel
  (§5.6a). When a site blocks the agent's web_fetch in a visitor's turn, the note it gets
  matches the visitor's browser status (`/status` through the grant). With their Chrome
  connected, it goes there. With it off, it asks once (ask_user) whether the visitor will
  turn it on, or send the page from the panel.

### 5.6b Scheduled tasks

A visitor asks for something later or again ("every weekday at 8, give me the tide
times"; "remind me tomorrow at 9"). The agent sets it up; when it's due, Flight Deck says
it in the visitor's chat as their own message, and the agent answers it there.

- **Setting one up.** The agent's `visitor_schedule` tool (create, list, pause, resume,
  delete), on a visitor's turn only, reaches `POST /fd/visitor-schedules/agent` with the
  turn's grant. The visitor, the page, the chat (lane) and the code come from the grant,
  never from what the agent sends. A task is a Flight Deck scheduler job with
  `delivery_kind: "visitor"`, owned by the guest, with `{ref, lane, code}` in `delivery`
  (`public_schedules.py`).
- **Rules.** Schedules use the deck's syntax: daily, weekdays, weekly, every N hours or
  days, in N, once. A task repeats at most hourly, and a one-time task can't be in the
  past. A visitor has at most 5 tasks. Times are in the visitor's time zone, which the
  page sends when it connects (`tz`, kept as the guest's `fd:visitor-tz`). The owner can
  turn tasks off for the page (setting `schedules`, on by default).
- **A run** is the visitor's message, `⏰ Scheduled task: <name>` and then what it asks,
  sent through a headless visitor socket (`serve_member_socket`). So it gets every check a
  typed message gets: the code, the daily allowance, the line, the grant and visitor
  memory. The reply lands in that chat. A page open on that chat sees the run as it
  happens, and otherwise the visitor finds it there when they come back.
  - A busy chat is tried again for a few minutes, then skipped.
  - A revoked or expired code, or a page that's gone, pauses the task.
  - So does a visitor who hasn't opened the page for the deck's idle-pause days.
  - Quiet hours apply.
- **On the page:** the menu's **Scheduled** section lists each task with when it runs,
  its next run, its chat and how the last run went. Each has pause or resume, run now, and
  delete. Delete a code (§5.11) and its tasks go too.
- **Theirs alone.** Only the visitor's page and the agent on that visitor's turn reach a
  visitor's task.
  - The deck's scheduler never lists, opens, runs or exports one. That holds for every
    caller: another user, the agent's owner, an admin, and an auth-off deck's one user.
  - The scheduler's run history, the task board, agent export bundles, the agent's setup
    summary and the deck's idle pause leave them out (`SchedulerStore.list` holds them
    only with `visitors=True`).
  - A run keeps no run record and no copy of the reply. The conversation is in the chat
    only.

### 5.6c Notifications

A visitor can have the page tell their phone or computer when a reply comes in while
they're away from it: a reply to their message, or a scheduled task's run
(`visitor_push.py`, Web Push).

- **Turning them on.** The menu's **Notifications** section has a "Notify me on this
  device" switch, per page. A tap asks the browser for permission, registers the page's
  service worker (`/a/<slug>/sw.js`, scoped to the page) and subscribes with the deck's
  public key (`GET /fd/public/a/<slug>/push`). The page then gives the subscription to
  Flight Deck (`POST …/push`); switching off or signing out on the device removes it
  (`POST …/push/off`). iPhone and iPad have notifications only for a page added to the
  Home Screen and opened from there (iOS 16.4 on), so in Safari the section says how to
  do that. A browser that blocks them for the page says where to allow them.
- **Kept with the visitor.** A device is kept in the guest's own settings
  (`fd:visitor-push`), at most 5, each with the page it's for. It goes with the guest.
- **When one goes.** When one of the visitor's turns ends with a reply and no page of
  theirs shows that chat. The page reports whether it's in front and focused
  (`fd_presence` on its socket, kept by Flight Deck and never sent to the agent). A page
  that's hidden, behind another window or on another chat doesn't count. Never for a
  turn the visitor didn't start on that socket, a replay, a visit Flight Deck ended, or
  another visitor's page.
- **A page closed mid-reply.** Its agent socket stays open, sending nothing, until that
  reply ends (15 minutes at most), so the notification can go. Only when the page has
  notifications on a device, at most 2 per visitor and 100 on the deck. A visit Flight
  Deck closed (revoked, paused, expired) is never kept.
- **What's sent.** The page's title (a scheduled run: `⏰ <task name>`), the reply's first
  words without markdown, the chat to open, and the page's icon. It is encrypted for the
  device (RFC 8291, `aes128gcm`), so the browser's push service sees only when and how
  much. Each request is signed with the deck's own key (VAPID, RFC 8292), made once and
  kept owner-only in the data folder. A device its push service says is gone is
  forgotten.
- **Only to a push service.** A subscription must be https on a browser's push service
  (Google's, Apple's, Mozilla's, Microsoft's). Flight Deck posts nowhere else, whatever
  a browser sends.
- **A tap** brings forward the page if it's open, in the chat the reply is in, or opens
  it (`#lane=B` for another chat).

### 5.7 Limits and who pays

A public link is the first way strangers can spend tokens on this deck, so each turn passes
three gates:

1. **Per code:** the guest's own daily messages and tokens, from the code. A guest is never
   `exempt`, and the owner bringing their own keys doesn't lift a code's limits, because
   the owner set them.
2. **Owner:** a guest turn also counts against the **owner's** daily allowance, because the
   owner pays (unless they run on their own keys, as today). Tokens reported for a guest
   turn are recorded on the guest and on the owner.
3. **Per agent:** an optional cap on all guests together per day (`daily_message_cap`,
   `daily_token_cap`).

These sit on top of what members already have: 6 sockets per member, 2 outstanding turns,
a 100k-character message cap, one `btw` a second, and the agent-side cap of 32 live
member instances (idle ones are evicted, least recently used first).

The deck turns the feature on with `FD_PUBLIC_AGENTS=1` (it also needs `FD_AGENT_SHARING`
and sign-in on). Only deck admins may make an agent public (§9).

### 5.7a The line (P6)

The gates above limit how much a visitor may spend in a day, not how many replies run at
the same moment. A busy page, or several, can start dozens of model turns at once, so all
visitors of all public agents on the deck share **one line** (`public_line.py`):

- **A cap.** At most `max_running` visitor replies run at once (default 6; 0 turns the
  line off). An optional `per_agent` ceiling (0 = none) keeps one busy page from taking
  every place. Members and owners never wait in the line.
- **An agent's own limit.** Each public agent's Settings tab has **Replies at once**
  (`public_agents.line_limit`, 0–500; 0 = the deck's `per_agent`). When set it replaces
  `per_agent` for that agent, higher or lower, and the deck-wide cap still counts every
  agent's replies together. It also holds with the deck-wide cap off: that agent's
  visitors still wait in the line, other agents' don't. The deck's `per_agent` is off
  while the cap is.
- **Fair share.** First come, first served. A visitor has at most one reply running at a
  time, across every lane and agent their code opens. Their next message waits, and
  other visitors may start ahead of it.
- **What waits.** Messages and `/compact`. Other slash commands (`/help`, `/new`, `/stop`
  …) skip the line because they don't call the model.
- **Place in line.** A waiting visitor gets `fd_line {state: "waiting", place}` when they
  join and again each time their place changes. They then get `{state: "started"}` when
  the message goes to the agent, or `{state: "left", reason}` when it doesn't. The page
  shows "You're 3rd in line" in place of the reply. Stop leaves the line. The turn's speaker
  grant is minted when the message goes, not while it waits.
- **A full line.** With `max_waiting` visitors already waiting (default 200), a new
  message is refused (`error {code: "line_full"}`). The refusal comes before the message
  counts against any allowance, so the visitor's text goes back into their box.
- **Allowance.** A message that waited but never reached the agent (Stop, or the visitor
  didn't come back) is given back to that day's count.
- **Dropping off.** A waiting visitor whose socket drops (a phone locking, a reload)
  keeps their place for 60 s. A new socket on the same agent and lane takes the place
  back, and the page shows the message again. Until then, the people behind may pass
  them. A closed visit (revoked, paused, expired, unpublished) leaves the line at once.
- **Places always free.** A place frees on the reply's `turn_end`, on any of the
  visitor's sockets. The agent goes on with a turn whose socket dropped, so that reply
  keeps its place until a new socket's welcome says the lane is free (`busy: false`), or
  120 s pass. No reply holds a place longer than 30 minutes.

One Flight Deck process and one event loop hold the line in memory. A restart empties it:
a waiting visitor's page reconnects, finds no place and sends the message again (§5.5). The settings are deck-wide
(`system_settings["fd:public-line"]`), and only admins change them (§6.3).

### 5.8 What a guest has vs. a member

The same as a member: private conversations, their own `saved/` files and uploads, their
own tables, what the agent learns from them, quotas, and deliverables.

Not, because a guest has no account behind it:
- Google;
- deep memory;
- their own VFS folders and context packs;
- custom tools.

The grant-aware routes check `ActingMember.public` and refuse those calls. The agent is
told so in the prompt (§5.9).

**Approval cards and questions (P4)** reach the visitor in the public chat: one long poll
on `/fd/public/a/<slug>/asks` while the chat is open, answered with
`POST …/asks/<id>`. A visitor only ever sees asks their own turns opened. Differences from
a member:
- an approval offers "Allow once", "Allow for this conversation" and "Don't allow", never
  "Always allow here", since that would change the owner's agent for everyone;
- the agent can't ask a visitor for a secret (`request_secret` is not among their tools,
  and Flight Deck refuses one anyway);
- the card is titled with the page's title, and the ask is quiet: no bell or Line item for
  anyone else.

**Learnings are read-only for visitors.** `insights` and `playbooks` keep their search and
list actions for a visitor's turns; anything that writes is refused, so a stranger can't put
text into what the agent tells everyone else.

### 5.9 Agent side (small)

- The speaker assertion gets a signed `kind: "public"`. An agent that doesn't know the field
  still fails closed, because Flight Deck refuses the personal capabilities anyway.
- `PUBLIC_MODE_NOTE` tells the agent it is talking with a visitor through a public link and
  that it has no Google, deep memory or VFS. The agent doesn't offer those tools for
  `kind=public` (`PUBLIC_TOOL_ALLOWLIST`).
- **A picture a visitor sends can be looked at.** While the agent can see pictures (its
  model has vision on, or a vision or OCR model is among its models: `speaker.vision_enabled`),
  visitors and members also get `image_vision`. Its path is held to their own files, the same
  as `read`'s. It is in Eco mode's core set, so a caption in any language still sends it. An
  agent that can't see doesn't offer it, since the call could only fail.
- **The owner's documents can be read.** The agent's instructions send it to its
  `knowledge/` folder first, so visitors and members of a process agent get the
  `knowledge` tool read-only: search, section, outline and list, never add
  (`speaker.KNOWLEDGE_READ_ACTIONS`; the tool refuses `add` on such a turn too). The
  passages a message bears on are pointed out before the turn, as for the owner
  (`speaker.reads_knowledge`). Everything in `knowledge/` is readable this way, documents
  the owner added in chat included. The file tools still can't open the folder.
- **A `glob` without a root searches the speaker's own files.** It runs as root `saved`
  (a pattern starting with `saved/` loses that prefix, and a bare name pattern searches the
  folders below), instead of being refused: a model told to give a root stopped looking.
  What it may reach is unchanged.
- **A visitor's turns run on the owner's instructions and learning.** That covers the
  agent's job, its rules and the lessons marked "always" (all held in its Flight Deck
  instructions), the other lessons a message bears on, and the owner's insights (read-only;
  visitors' own stay theirs). Flight Deck sends the stored instructions in
  `fd_speaker_context` (`instructions`). The agent uses them, else its owner's last chat's
  (kept in that session), so a turn after a restart no longer runs on none
  (`speaker.instructions_for`). Before this fix, an agent restarted by idle sleep answered
  visitors and members without its instructions until the owner opened a chat. Members get
  the same.
- **A visitor's tools say their limits before a call.** Refused tool calls were a
  noticeable share of visitor turns' model calls: `glob` without a root, `read` of the
  owner's `knowledge/` files, `vfs:` paths, `insights` add. Each costs a model round trip,
  and on a small local model every visitor shares that time. So a member's or visitor's
  turn gets definitions with the same limits as its tool rules
  (`speaker.offered_definitions`, applied before eco mode and tool search pick from them):
  `action` enums hold only allowed actions (a visitor's `insights`: search, list;
  `playbooks`: list, search, info), owner-only parameters are left out (`include_members`,
  `glob` scope), `grep` needs a path (`glob`'s root defaults to `saved`), and the file tools
  say that only the visitor's own `saved/` files are reachable (a member's: their VFS folders
  too), never the workspace; `knowledge/` is the `knowledge` tool's. The system prompt's tool list says the same
  (`speaker.prompt_description`; in eco mode that line may be all the model has), and the
  mode note says the owner's documents are read with the `knowledge` tool and other files
  named in the owner's instructions can't be opened here. A visitor's
  "outside your files" refusal no longer points them at `vfs:` folders they don't have. The
  refusals stay the guard: tests pin that every offered action passes the rules and every
  other is still refused (`tests/test_speaker_offered_tools.py`).
- Guests are never on the agent's roster (`shared_usage.roster` skips `via_public` rows), so
  no visitor's typed name reaches the members file (`shared_members.md`), the owner's member
  tools or another visitor (P1).
- **The owner's agent knows about its page (P4).** `public_visitors.md`, written with the
  shared context (`context_packs.refresh_agent`), tells the owner's own turns the page's
  title and link, how many codes are active and used, that each visitor's conversations and
  data are private to them, and that nothing a visitor says goes into insights, playbooks
  or files. Only owner instances read it (`usage_instance_allowed`), never a visitor's or a
  member's turn. It has no "today" numbers, so it changes rarely and keeps the prompt
  cache warm; those numbers are in Flight Deck.

### 5.10 Keeping guests out of the rest of the deck

| Place | Change |
|---|---|
| `_DECK_PEOPLE`, `_join_everyone_shares` | also skip `metadata.public` |
| `db.list_users` | excludes guests by default (`include_guests=False`); this covers about 15 callers in one place: share roster, admin users, Google and Microsoft, idle pause, user activity, deck update, shared usage |
| `auth._person`, `act_as_target`, password login and reset (`auth_routes` 315/358) | refuse guests, the way they refuse served users |
| Notifications, share bells, onboarding mails | never to a guest |
| Admin console | guests appear under **Public agents** (§6.3), not under Users |

A test enumerates every `list_users` / `FROM users` caller so a new one can't leak guests
silently.

### 5.11 Revoke, pause, delete

- **Revoke a code:** deletes its share row, then runs the existing
  `_revoke_agent_members` (cache, grants and live sockets, closed now). It also deletes the
  guest's refresh sessions. The visitor sees "This code no longer works". Their data stays
  for the owner.
- **Delete a code:** revoke, plus delete the guest user and their data on every agent the
  code opened (P4). Flight Deck signs `POST /api/speaker/purge` as the visitor (only a
  `kind: "public"` principal is accepted). The agent, running as the owner, removes the
  visitor's conversations and their pointers, their `saved/` files (stamped as theirs or in
  their session folders, never the owner's), their tables and any instance held for them.
  An agent that is stopped, unreachable or too old for the route goes on a pending list
  (`fd:public-purge-pending`), retried each reconcile round for 30 days. An agent that has
  been removed needs nothing. Visitors can't write insights, topics or playbooks, so there is
  nothing of theirs there to remove. A Docker agent's purge clears what its own server holds.
- **Pause the agent:** every guest socket closes, redeem and refresh are refused, and the
  page says "Temporarily unavailable". **Unpublish** = pause + revoke all codes.
- **The agent is removed or changes hands:** the existing watchdog and reconcile close
  everything, and `public_agents` is disabled.

### 5.12 Security checklist

- 60-bit codes, rate-limited redeem, codes never logged, only hashes looked up.
- Guest tokens are their own type and can't open any `get_current_user` route. Guest users
  can't be acted for, signed in or reset.
- Refresh cookies are path-scoped per agent, httpOnly and SameSite=Strict, and survive
  nothing once a code is revoked.
- The page is same-origin. Agent files render sandboxed (existing view route). The page
  ships a strict CSP (no inline script, `connect-src 'self'`).
- `/fd/public/*` stays under `/fd/`, so the SPA catch-all can't turn an API 404 into HTML
  (the Iskra precedent).
- Every limit in §5.7 is checked on the server. The UI only displays them.
- A visitor's scheduled tasks are reachable only from their page and by the agent on their
  turn (§5.6b). Tests try every other caller and every other list.

### 5.13 Other agents as visitors (P10, MCP)

Another AI agent can talk to a public agent over MCP. It may be a visitor's own assistant
(Claude, ChatGPT, Cursor and the like) or software the owner gave a code to. It comes in
as a visitor: a code, that code's chats, memory, files and limits. The owner sees what it
says in the console. MCP comes first because every common assistant can add a server by
its address; A2A can follow later as a second door over the same turn (§5.13.6).

#### 5.13.1 Who

- **A visitor's own assistant**, signed in with the visitor's code. It is the same
  visitor: the same three chats, the same memory, the same limits. One chat can hold both
  the person's messages and their agent's, and every message says which (§5.13.4).
- **A code the owner makes for an agent** (`public_codes.kind = 'agent'`): a visitor that
  is software. Its daily limits start from the page's agent defaults (§5.13.5).
- **Anyone's agent, when the page makes codes for new visitors** (§5.3b): the sign-in step
  can make one, an agent code with the agent defaults.

Nothing works over MCP until the owner turns on **Other agents can connect** in the
page's Settings (`public_agents.agents`, JSON). It is off by default.

#### 5.13.2 The door

`POST /a/<slug>/mcp`: Streamable HTTP with plain JSON answers. GET and DELETE answer 405,
as `/fd/mcp-server` does. Two ways in:

- **OAuth 2.1**, through the deck's authorization server (`mcp_oauth_routes.py`). The
  resource is `<base>/a/<slug>/mcp` and the scope is `public:<slug>`, so a token opens
  that one page's door. The sign-in page asks for the visitor code, not a deck account.
  When the page makes codes for new visitors, the page also offers a new code, shown
  once. The token's subject is the code's guest, so every `get_current_user` route refuses
  it, as they refuse guests today, and the fleet's MCP refuses a `public:` scope by name.
  A refresh for a deleted code fails.
- **The code as a bearer key** (`Authorization: Bearer <code>`), for scripts and command-line
  agents. Wrong codes count toward the same rate limit as redeem; past it, no code is
  checked until the window passes.

Every call checks again that the code is active, not expired and opens this agent; that
the agent is public and not paused; and that the switch is on.

#### 5.13.3 Tools

- `about`: the agent's name and tagline, what it offers (its welcome text and starters),
  the visitor's chats and what is left of today's allowance.
- `ask {message, chat?, new?, files?}`: one turn as the visitor in chat A, B or C
  (default A). `new` starts that chat afresh first. It returns the reply, the files the
  turn made (as links) and the chat. It waits up to 50 s; a longer turn returns
  `{status: "working", turn}`.
- `check {turn}`: that turn's reply once it is done (waits up to 50 s).
- `read {chat?, limit?}`: the chat so far, as the page would show it, with who wrote each
  message.
- `files`: the visitor's files, with links.
- `inbox`: the owner's messages and scheduled-task results since the agent's last call.

The MCP Tasks extension (spec 2026-07-28) can replace `check` once clients support it.

#### 5.13.4 How a turn runs, and who wrote what

Flight Deck opens the same member socket a page opens (`serve_member_socket`), with no
browser behind it: it feeds one `chat` frame and reads frames until that turn's
`turn_end`. So everything a page's turn goes through applies: the line, the code's, the
owner's and the agent's daily limits, grants, the visitor's memory and owner messages.
An agent's turn sends no notification to the person's phone.

The speaker assertion carries `via: "agent"` and `via_name`: the name the MCP client gave
in `initialize`, one line, bounded. The agent then:

- records the turn's first message with source `public:agent` and that name;
- shows the model that message, now and later, with a lead line: sent by the visitor's AI
  agent, not typed by them, so answer plainly and completely, without greetings or offers
  of more, with links in full, and without approval cards or questions it can't click.

The person's open page shares the chat, so its frames reach Flight Deck's socket too: the
reply counts only after the agent echoes the message back as the agent's, and only that
turn's own `turn_end` ends it.

The page shows those messages as "Sent by your agent · <name>". The console marks them
with an agent badge, and Conversations gets an **Agents** filter.

#### 5.13.5 Limits for agents

Agent turns count toward the code's daily limits, like the person's own. On top of that:

- **Agent messages per hour** for each code (default 30, set in Settings), and at least
  5 s between two agent turns, so two agents can't keep each other busy all day.
- **Agent codes' daily defaults** (messages and tokens), lower than people's, used for
  codes made for agents and for codes agents make at sign-in.
- One agent turn at a time per code. When the chat is busy with the person's own message,
  Flight Deck asks again a few times before it gives up.

Files: `ask` takes up to 5 files, 10 MB each and 25 MB in all, which go into the visitor's
uploads as the page's do. Files go out as signed links (§5.6) that last 15 minutes, never
as bytes.

#### 5.13.6 Not in P10

- A2A (an agent card and JSON-RPC over the same headless turn), push to the calling agent.
- The MCP Tasks extension.
- Answering the agent's approval cards and questions over MCP.

### 5.14 Connected systems for visitors (P11)

Some public agents have to reach other systems for their visitors: a booking calendar, a
product catalogue, a ticket desk, an internal API. The owner connects the system once and
picks what visitors may use. Flight Deck already proxies every MCP call for agents, so
P11 builds on that: an HTTP API becomes one more kind of MCP connection, and a visitor's
turn gets the tools the owner ticked.

#### 5.14.1 What the owner connects

- **An MCP server**, as today, on Connections → MCP servers.
- **An HTTP API**, a new kind in the same list (`transport: "api"`, `mcp_api.py`). The
  owner gives:
  - the base address, e.g. `https://api.example.com/v1`;
  - how it signs in (`api_auth`): none; a bearer token; a key in a header or in a query
    parameter (`api_key_name`); a user name and password (basic); or OAuth client
    credentials. The secret is kept like an MCP server's client secret, shown masked and
    kept when the form sends it back masked;
  - its operations: a name, a description, a method, a path with `{placeholders}` and
    the inputs as JSON Schema. Pasting an OpenAPI document (JSON) fills them in, and the
    owner keeps the ones they want. Flight Deck never fetches the document itself.

  Flight Deck serves each operation as an MCP tool, so an API works wherever an MCP
  server does: the owner's agents, the per-agent allowlist, the owner's chat and visitors.
- **How an API call is made.** Path inputs are URL-encoded into the path, so they can't
  leave it. Other inputs go to the query for GET and DELETE, and to a JSON body for POST,
  PUT and PATCH. Only the base address's scheme and host are called. Redirects are not
  followed. A call waits at most 30 s. The answer is cut at 100 KB. A 4xx or 5xx answer
  is an error result that carries the status and the start of the body.

#### 5.14.2 What visitors may use

Nothing, until the owner picks. In the console's **Settings → Connected systems**, the
owner sees the servers and APIs this agent can use (its owner's, and deck-wide ones open
to it) and ticks the tools visitors may use (`public_agents.connections`, JSON
`{"tools": {"<server>": ["<tool>", …]}}`, at most 32 tools).

The calls run on the owner's connection, like a service account: the visitor signs in to
nothing. The owner picks with that in mind, e.g. a read-only lookup, or a booking request
on a shared calendar, never "send mail as me". The console says so next to the picker.

#### 5.14.3 How a visitor's turn gets them

Flight Deck signs the ticked tools into the visitor's speaker assertion (`tools`: the
agent's tool names, `mcp_<server>_<tool>`). The agent adds them to that visitor's tool
set (`speaker.allowed_tools`), so they appear in the turn's tool definitions and the
prompt's tool list. A ticked tool the agent doesn't have (its server isn't registered on
it) just isn't there. A visitor's own agent (§5.13) and their scheduled tasks get the
same tools. A change reaches new conversations; a tool the owner unticks is refused at
once (§5.14.4).

#### 5.14.4 Flight Deck checks every call

- `/fd/mcp/agent/calls` joins the routes a visitor's grant may reach. On a visitor's
  turn Flight Deck checks the page as it is now: public and not paused, the (server,
  tool) pair ticked, and the server still one this agent may use. Anything else: 403.
- A server's question during a visitor's call (MCP elicitation) is declined: a visitor
  can't answer for the owner's account.
- Each visitor call is logged with the page, server and tool, never its arguments.

#### 5.14.5 Not in P11

- Each visitor signing in to a system with their own account (OAuth per visitor), or
  bringing their own key: §5.15 (P12).
- Custom (Crew-built) tools for visitors.
- Limits per tool per day. The code's daily limits bound the turns that make the calls.

### 5.15 Visitors' own accounts (P12)

With §5.14 every visitor call goes out on the owner's connection: the other system only
ever sees the owner. Some systems must know who they are talking to: a customer's own
orders, a member's bookings, a person's own workspace. For those, each visitor signs in
to the system themself, or gives their own key, and their calls go out as them.

#### 5.15.1 Whose account, per server

An MCP server or API record (http or api, not stdio) gets `visitor_auth`:

```json
{"mode": "key", "title": "Acme Shop", "kind": "header", "name": "X-Customer-Key",
 "label": "Your customer key", "help": "Under Account → API in the shop"}
{"mode": "oauth", "title": "Acme Shop", "authorize_url": "https://…", "token_url": "https://…",
 "client_id": "…", "client_secret": "…", "scope": "orders:read"}
```

- `mode` `""`: visitors' calls use the owner's connection (§5.14). `key`: each visitor
  gives their own key (`kind` bearer, header, query (APIs only) or basic, with `name` for
  a header or query). `oauth`: each visitor signs in. An MCP server's sign-in is found
  the way the owner's is (`mcp_client_oauth`: discovery, client registration, PKCE);
  `client_id`/`client_secret` are only for a server without registration. An API names
  its authorization and token endpoints and the client the owner registered there, with
  the deck's visitor callback (`/fd/public/accounts/callback`) as the redirect address.
- `title` is what visitors see; `label` and `help` say what to enter. The record's
  `client_secret` here is masked like the owner's.
- For a visitor's call the visitor's credential replaces the owner's sign-in: the owner's
  token, key or sign-in is never sent with it. The record's fixed headers still are (an
  app key the system wants from every caller goes there).
- The owner's own agents keep using the owner's connection. The tool list the owner
  picks from (§5.14.2) is read on the owner's connection.

#### 5.15.2 What Flight Deck keeps

- Table `public_visitor_accounts`: one row per (guest, server), gone with the guest
  (a deleted code takes it along). The key or tokens are sealed (`fd_crypto`, the deck's
  data key); without encryption available a visitor can't connect at all.
- A row remembers the server address and kind it was made for; one for another address
  or kind is ignored and dropped. Removing the server drops its rows.
- One guest is one visitor across the owner's agents their code opens (§5.12), so an
  account connected on one page serves the others that use the same server.
- The owner sees how many visitors connected, never whose account or what value.

#### 5.15.3 How a visitor connects

- The page lists the accounts its agent can use: the servers among the page's ticked
  tools with `mode` set, each with connected or not (Menu → Connected accounts).
- A key goes into a masked box on the page and to Flight Deck only: never into the chat,
  the agent or the console. Stored as typed; the first call tells whether it works.
- A sign-in opens a popup. The page asks for a one-use ticket (also an HttpOnly cookie
  under `/fd/public/accounts`); the popup's `/login` takes it only from that browser,
  starts the sign-in and sets a state cookie; `/callback` completes only a state this
  browser holds, for the same guest, server and address. Tokens are refreshed ahead of
  expiry; a refused refresh forgets them and the visitor is asked to connect again.
- Disconnect forgets the key or tokens (and revokes a token where the server offers it).

#### 5.15.4 A visitor's call

- After §5.14.4's check, a server with `mode` set takes the visitor's credential. Without
  one the call doesn't go out: the agent gets a tool error that says the visitor hasn't
  connected that account and how they can, and the visitor's open page shows a
  "Connect" card.
- Calls on an MCP server keep a session per (server, visitor), closed when idle; an API
  call is one request.
- The agent's note says some tools run on the visitor's own account, and that it never
  asks for a key or password in the chat.

#### 5.15.5 Not in P12

- The deck vouching for a visitor to the owner's own backend (a signed visitor header).
- Testing a key when it's entered.

### 5.16 Apps (P14)

Chat is not always the best shape. A workout log, an intake form, a small calculator or a
tracker works better as a screen. The owner gives the people who use an agent small web
apps that open beside the chat. Those people are its page's visitors or, on an agent shared
on the deck, its members. An agent is one or the other, so an app's audience follows the
agent. What each person saves goes to the agent's datastore, where the owner reads
everyone's records.

#### 5.16.1 What an app is

- One self-contained HTML file. A `<script type="application/json" id="captain-app">`
  block may name it and declare its record fields:
  `{"name", "description", "icon", "table", "fields": {"name": "type"}}`.
- Flight Deck keeps the app (table `agent_apps`): its name, icon, description and HTML;
  its table and fields; Live; and "Can write in the chat". At most 20 apps per agent, 1 MB
  of HTML each. The icon is one emoji: the owner picks it from 32 in the editor, and a
  build or a file's manifest may set another, which stays until the owner picks one.
- The owner makes one in the console (Public → Apps, or Share → Team → Apps). They can:
  - describe it, and Code's pipeline builds it (§5.16.5), or changes it the same way;
  - ask for a quick draft: one answer from the agent's own model, with no plan, reviews or
    checks (it counts toward the owner's usage);
  - paste or upload an HTML file;
  - pick an HTML file the agent made in the owner's chat ("Instructions for your agent"
    copies the contract for it).

  The manifest fills the form. A live preview runs the app with its records kept in the
  page.

#### 5.16.2 Records: one table per app

- Each app has one owner's table on the agent, `app_<name>`. Every row is stamped with who
  saved it (`_created_by`, as every member row is) and when (`saved_at`, set by the agent
  and never by the app).
- The table is opened for members' rows (`_ds_tables.open_rows`). A member or visitor adds
  rows there, and changes or deletes only their own. Their datastore view already shows
  them only the owner's rows and their own. The table itself (its columns, its name,
  dropping it) stays the owner's.
- A table with a unique key is never opened: a clash would show one person that another's
  row is there. Upsert stays with the table's creator.
- Saving an app makes the table or adds the fields it lacks, then opens it. It never drops
  or retypes a column. Deleting an app leaves its records in the table.
- Removing a visitor removes their rows in every app's table, along with their own tables
  and files.
- The owner sees everyone's records in the console's Entries. Each row says who saved it:
  a visitor by their code's name, a member by their name, or the owner. The owner can
  download them as CSV, with formulas defused.
- Entries are read from the agent's datastore file on the deck (`app_entries.py`), the way
  the Data library reads a table, so the agent isn't woken for them:
  - a search: every word somewhere in the record or in "Saved by";
  - a sort by any column, "Saved by" too (a header: up, down, then newest first again);
  - the Data library's column filters on any column, from a funnel in its header (values
    with counts, a range, a condition), with chips above the records. "Saved by" filters by
    the names Entries show.

  The CSV holds what Entries show. An agent whose datastore isn't on the deck is asked for
  its rows instead, newest first, without search, sort or filters.

#### 5.16.3 Running an app

- The visitor's page lists the apps at sign-in and again on every connection (a reconnect,
  another chat), so an app the owner added, changed or closed meanwhile shows without a
  reload.
- The person's page opens the app in an iframe. Its address is signed, works for one hour
  and says which app it is. Flight Deck serves it with its own policy (a header, so it holds
  when the address is opened on its own):
  - `sandbox` without `allow-same-origin`, so the app has an opaque origin;
  - `connect-src 'none'`;
  - `form-action 'none'`;
  - `frame-ancestors 'self'`;
  - scripts, styles, fonts and pictures from https or inline.
- Flight Deck puts a small bridge in front of the app's own scripts, as `window.captain`:
  `app`, `fields`, `me()`, `list()`, `save()`, `saveMany()`, `update()`, `remove()`,
  `send()` and `close()`.
- The bridge talks to the page with `postMessage`. The page answers only its own frame,
  and only with the nonce it gave that frame in the address's `#`. Every record call goes
  from the page to Flight Deck and on to the agent's member routes
  (`/api/speaker/datastore/app/<table>/rows*`), signed for that person, as their files and
  tables are. The app never holds a token or reaches the agent itself.
- `send(text)` puts a message in the person's chat as theirs, marked `[From app: <name>]`.
  It counts toward their allowance, and only an app the owner let write in the chat may
  send. The page shows it as "From the app · name". The agent's note says what such a line
  means and where the person's records are.

#### 5.16.4 Records from the chat

A person can keep an app's records by telling the agent as well ("I ran 5 km today"). It
works like a small MCP server that lives on the agent, one per audience.

- Flight Deck tells each conversation's agent which apps are live for its person, in a
  frame of its own (`fd_speaker_apps`): name, description, table and fields. It sends the
  list when the conversation connects, and again to every open conversation on the agent
  whenever the owner makes, changes, switches or deletes an app. An app without fields
  keeps nothing, so it isn't sent. Only an agent whose welcome says it takes the frame
  (`speaker_apps`) gets it. A person's browser can't send it: Flight Deck relays only the
  chat's own frames.
- The agent keeps the list per audience (a public page's visitors, or a shared agent's
  members: an agent is shared one way or the other). It names the live apps and their
  fields in the person's prompt.
- The `apps` tool adds, lists, changes and deletes the person's own records in a live app.
  It is shown only on a visitor's or member's turn while an app is live for them, never on
  the owner's turns.
- The tool and the app's routes share one set of rules (`app_records`): the same field
  checks and sizes, `saved_at` set by the agent, and the datastore's member rules. The tool
  reaches only tables on the list, so an app switched off can't be written from the chat.
- A record saved from the chat is a row like any other. The app lists it the next time it
  opens, and the owner's Entries show it with everyone's.

#### 5.16.5 Built by Code's pipeline

"Build it" doesn't ask one model for one answer. It hands the app to Code
(`agent_app_builds.py`), which runs it like any big coding job:

- **Where:** a folder of its own in the owner's `agent-apps` Code project, one Code session
  per build. The folder starts with `APP.md` (the brief: the app contract of §5.16.1–5.16.3
  and how to check the app) and, when the owner is changing an app, its HTML as
  `index.html`. Only `index.html` comes back to the editor.
- **Who:** the architect plans, the developer builds, the code, security and QA reviewers
  read it, and fix rounds (3 at most) close what they found. A first build always takes this
  whole path. A change is one more turn of the same build: the router sizes it, a small one
  goes straight to a developer, and when the app check then fails a debugger fixes it under
  the same review loop.
- **The app check** (`app_check.py`) is the project's test gate, so a failure is a blocking
  finding, not an opinion. It reads the file (the manifest and its fields, `captain.list()`
  on open, nothing the frame blocks, https only), then, where Playwright and Chromium are
  installed, opens the app at phone size under the frame's own policy with a stand-in
  `window.captain` that keeps records in memory: with no records, with sample records (one
  missing fields, as the chat can leave them), and after filling in the form and pressing
  its button. Script errors, a field the app didn't declare, a page wider than the phone and
  an app that never loads its records are reported. Without a browser it checks the file
  only and says so. The agents run the same command while they work.
- **What the owner sees:** the steps (plan, build, review, check, fix rounds), each agent's
  summary, the live log, the time and spend, a Stop button, and at the end the check's
  result. The app lands in the editor's preview; the owner saves it as before. A build goes
  on when the editor is closed, and the editor lists the agent's earlier builds to follow
  one again.
- **Models and limits:** a build runs on the owner's Code models (their tier set), not the
  agent's, and its cost is kept with Code's. Two builds per owner at once. A build that a
  restart cut off shows as cut off and is continued with "Change it".

#### 5.16.6 The owner uses the apps too

- On an agent shared with people on the deck, its members open the apps from the agent's
  ⋯ → Apps. The owner has the same ⋯ → Apps on their own agent when it has a live app.
  Each app runs in the same frame and bridge, with `me().kind` set to `"owner"`.
- The owner's records go through Flight Deck's owner routes (`/fd/agent-apps/live`, and
  `/fd/agent-apps/<id>/open` and `/records*`, for the owner of a live app only). They reach
  the agent's owner routes `/api/datastore/app/<table>/rows*` with the owner's token,
  through the same `app_records` rules. The agent refuses a member's signed header there,
  as on every owner route. The rows are stamped as the owner's, so the owner sees only
  their own in the app and shows as "You" in Entries. The people who use the agent never
  see them.
- `/fd/shared-agents` says which of the caller's agents have live apps (`my_apps`), for the
  menu.
- Not in this step: the owner's chat with their own agent doesn't get the `apps` tool (its
  conversation doesn't send `fd_speaker_apps`).

#### 5.16.7 Editing the HTML, and other coding agents

- The HTML tab opens the app's file in the deck's code editor: full screen, syntax colours,
  line numbers and find. Apply (⌘S) hands it back to the form, and closing with changes
  asks first.
- "Skill for coding agents" (Apps, beside "Instructions for your agent") downloads
  `captain-app-skill.zip` (`app_skill.py`): a `captain-app/` skill folder for Claude Code
  or any agent that reads a `SKILL.md`. It holds:
  - `SKILL.md`: when to use it, how to work (write, check, try, hand over), the same rules
    the deck's own builders follow, the limits, and the agent's current apps;
  - `check_app.py`: the deck's file checks, standalone (stdlib only). Its patterns and
    limits are copied from the deck when the zip is made, so they match what the deck
    enforces;
  - `harness.html`: runs an app on the developer's computer under the frame's own sandbox
    and policy, with the real bridge answered in memory as the deck answers it. It keeps
    records per person, gives the same refusals and logs every call. It adds sample records,
    and switches who is using the app, the size and the theme;
  - `example/index.html`, a complete app that passes the checks;
  - `apps/<table>.html`, the agent's apps as they are now, so an existing app can be changed.

  The zip holds no address or token. The owner uploads the finished file in Apps → HTML
  themselves.
- An app that comes in any way other than a build (pasted, uploaded, taken from the agent's
  files, applied from the editor, or a quick draft) gets the same app check a build ends
  with (`POST /fd/agent-apps/check`, `app_check.check_html`): the file checks, then the
  app in a browser at phone size against a stubbed `window.captain`. Its findings show
  under the HTML ("App check", "Check again"), and saving an app the check faulted asks
  first. A build's own check is reused, not run again. The deck runs at most two browser
  checks at once, and one that takes over 90 s stops with the file checks kept.

#### 5.16.8 Not in P14

- Apps that read other people's records, or the owner's other tables.
- Files from an app, and an app's own settings per person.

## 6. UI

### 6.1 Visitor: `/a/<slug>`

A third Vite entry, `public.html` → `src/public/main.tsx`, built like the HUD and served
by a small route before the catch-all. It must never import dashboard stores. Budget: under
300 KB gzipped on first load, with KaTeX and the file viewer loaded only when needed.

- **The agent's picture:** the one its owner gave it in their deck (an emoji or an
  uploaded image, `fd:agent-avatars`; initials without one) is the one visitors see, on
  every square that stands for an agent: the deck's sign-in page, the arrival, the chat
  header, its empty and waking screens, the drawer, the "Your agents / More agents" menu,
  and the tab icon (an emoji is drawn as SVG). Page views carry `picture`:
  `{emoji}`, `{image: "/fd/public/a/<slug>/picture?v=<id12>"}` or null. The image route
  needs no sign-in and answers only while the page is public (paused included, like the
  page); it reads the publisher's picture only, never a member's; `?v=` matching the
  current picture makes it immutable for a year (`nosniff`, a sandbox CSP). Another
  member's own picture for the same agent stays theirs. The owner's live preview wears
  the picture they see in the deck (the panel gets `page.avatar_key` and passes it as a
  same-origin `blob:` URL), before the page is public too.
- **Home-screen icon:** a phone saving the page takes its icon from the HTML
  (`apple-touch-icon`, iPhone) or the install manifest (Android), never from what the
  script sets later. So `/a/<slug>` is served wearing the agent: its name as the title,
  its picture as the tab icon, and `…/icon-<180|192|512>.png?v=` as the home-screen
  icons (`public_agent_icons.py`: the picture filling the square, or the emoji, on the
  agent's colour; opaque PNG; immutable at its `?v=`; public while the page is, like the
  picture). Only what `GET /fd/public/a/<slug>` gives anyone: an unknown address, a page
  that's gone and the preview get the plain shell. An emoji needs a colour emoji font
  on the deck's machine (macOS has one; Linux: `fonts-noto-color-emoji`). Without one,
  the page's script draws the emoji for an iPhone and the manifest keeps the deck's
  icon. A phone keeps the icon it saved: a new picture shows after the page is saved
  again.
- **Add to the Home Screen** (`install.ts`, `InstallCard.tsx`): on a phone or tablet
  that opened the page in its browser, once the agent has replied, a card above the
  message box asks the visitor to add the page to their Home Screen. It then opens like
  an app, straight into the chat, and on iPhone and iPad it can show notifications
  (§5.6c).
  - iPhone and iPad: where Safari keeps it (Share, then "Add to Home Screen"). A Home
    Screen app keeps its own storage there, so the card says it may ask for the
    visitor's code once.
  - Android: the browser's own install dialog (`beforeinstallprompt`, held back from
    popping up by itself until the card's **Add**), or where its menu keeps it.
  - "Not now", or the dialog turned down, asks again in a week (per page, on that
    device). Never on a computer, in the owner's preview, or from the Home Screen.
- **Arrival:**
  - The agent's avatar (its picture), name and tagline, in the owner's accent colour.
  - When the code opens several agents (§5.3a), a **"Who would you like to talk to?"** step
    after the name, with this page's agent first. The visitor can switch later from the
    header (the agent's name opens a menu) or from the drawer.
  - A code field in three blocks that takes a pasted code, auto-advances and reads
    case-insensitive.
  - "Remember me on this device".
  - After the code, the visitor types the name the agent will call them (§9).
  - The privacy line: "The agent's owner can see your conversations."
  - A magic link skips straight to chat with a short "Welcome" transition.
- **Chat:**
  - A centred column on desktop, full-bleed on a phone, light, dark or auto.
  - **Live token streaming:** the relay already forwards `response_stream`. The dashboard
    shows whole messages only; this page renders text as it arrives.
  - Calm tool and progress lines (from `status`, `thinking` and `monitor`), a Stop button,
    and the markdown, code, tables and math the dashboard renders.
  - **Narration as steps.** What the agent says between its steps (`narration`) never lands
    in its reply, so the page shows it:
    - While the agent works, the last four lines show as a quiet trail above the reply, the
      newest darker, with "N earlier steps" above them when there are more.
    - When the reply arrives, the lines fold into "N steps" above it.
    - A turn that ends without a reply (Stop, an error) keeps its steps on their own row,
      open.
    - After a reload, the steps come back from the replay: the agent stores each line as the
      text of a tool-call step (`step: true`). A step already in the reply's own words, from
      an older conversation, isn't repeated.
    - Jev's decisions (`source: "jev"`) are the owner's machinery and aren't shown.
    - Limitation: an English line the agent held back live in a chat in another language
      (`narration_language`) still comes back after a reload.
  - Starter prompts on an empty chat.
  - **Drop a file into the composer:** it uploads to the visitor's folder and attaches to
    the message.
  - Deliverables show as file cards (image lightbox, Open, Download).
  - **The file viewer** (`fileActions.ts`, `fileViews.tsx`, `fileFormats.ts`). A file is
    fetched with the visitor's token and shown by its type, never by opening it as a page
    of its own:
    - Markdown formatted as a reply is, its tables as tables.
    - CSV and TSV as a table: quoted fields (separators, quotes and line breaks inside),
      a byte-order mark, a `.csv` separated by semicolons or tabs; the header row stays in
      view; numbers line up on the right; the first 1,000 rows, with the count.
    - HTML as a page, in a frame sandboxed without scripts and without the page's origin,
      so it can't run anything or reach the visitor's sign-in. Before it shows, scripts,
      frames, objects, `<base>` and `<meta http-equiv>` (a refresh away) are taken out; a
      link to the web opens a tab of its own with no referrer, an in-page link scrolls,
      and any other link is plain text. The page's own rules hold in the frame, so
      nothing loads from other sites (no tracking pictures, no remote stylesheets).
    - Markdown, CSV and HTML have **Source** in the header, to see the file as written.
    - Other text and source files (code, JSON, logs, `Dockerfile` and the like) show as
      they are. A text file over 400,000 characters shows its start, and says so.
    - Pictures, audio and video play in the viewer; a PDF opens in the browser's own
      viewer; anything else downloads.
  - **Share on phones and tablets** (`share.ts`): where the main input is touch and the
    browser has a share sheet (`navigator.share`), a reply gets **Share** beside Copy, and
    every file gets a share button: the file chips in the chat (a share end on the chip),
    the viewer's header and the drawer's "Your files" rows. A computer keeps Copy and
    Download only.
    - A reply is shared as plain text (Markdown marks dropped, a link as its words and
      address, a link to one of the visitor's files as its name), with the agent's name as
      the title.
    - A file is shared as the file itself, with its type from its name, never as a link:
      the visitor's files open only with their code. The share sheet opens only straight
      from a tap (iOS refuses it after a network wait), so the first tap fetches the file
      and shares it at once where the browser still allows it. Where it doesn't, the
      button turns the accent colour ("It's ready: tap share again") and the next tap
      shares it. The last few fetched files are kept (up to 60 MB together), so sharing
      one again is instant.
- **Conversations:**
  - A slim drawer: "New chat" (`/new`), past sessions (replay from the agent) and up to
    3 parallel ones (lanes).
  - **Captain for Chrome (P7):** the drawer's section to get it and connect it, and the
    approval dialog (§5.6a).
  - **Scheduled:** the visitor's scheduled tasks (§5.6b). A run shows in the chat as its
    own row: a clock, the task's name, then what it asks.
  - A quiet "12 of 30 messages today" meter that turns amber at 80%.
- **States, each with its own screen** rather than a raw error: waking up, busy (capacity),
  quota spent ("resets at 02:00"), code revoked or expired, agent paused, and connection
  lost (auto-retry).
- **Deck updates** (§5.5): a note under the header, the way the deck's own pages show it.
  - While a new version is tried: "A short update is on its way. You'll see a countdown
    before the chat pauses." It can be closed.
  - Before the pause, a countdown that can't be closed: "The chat pauses in 1:30 for a
    short update". It says the chat comes back by itself, the conversation is kept, and a
    reply still being written then stops and can be asked again.
  - While the deck is away: "Updating…", and the chat header's status reads "Updating…
    back in a moment" instead of "Reconnecting".
  - When it's back: "The chat is back." for a few seconds, with "Reload the page for the
    newest version" when the update went through.
  - A reply the update cut off keeps its words, with the note and **Ask again** under it.
- **Polish:** an installable PWA manifest per agent, `prefers-reduced-motion`, keyboard-first
  (⌘/Ctrl-Enter, Esc to stop) and accessible contrast in both themes.

### 6.2 Owner: the Share dialog gets an audience switch

`ShareModal` (agents only) shows a segmented control, **Team · Public**, to admins when
public agents are on (`/fd/shared-agents` reports `public_agents`). It opens on Public when
the agent already is public. The side not in use explains why it is locked and offers the
one-click switch (§5.1). The owner state (`GET /fd/public-agents?ref=`) carries what the
dialog needs: `others` (the owner's other public agents, for "Also opens") and `page`
(default title, accent and theme, the disclaimer, whether files are on, the live status
and the field limits).

As built (`components/publicAgents/`):
- Before publishing: what a public page is, the address (checked as typed), and either
  "Make it public" or, for a team-shared agent, "Stop sharing with N people and make it
  public" after a confirm.
- Once public: the **Public console** (P9), the whole window. A sidebar carries the avatar
  in the accent colour, the status, the URL (copy, QR, open), an **Open to visitors**
  switch (off = paused) and six sections: **Overview · Conversations · Owner chat ·
  Visitors · Page · Settings**. On a narrow screen the sections are a row of tabs under the header. Escape
  and ✕ close it. A new page opens on Visitors (make the first codes), later on Overview.
  Opening a section, even the one already open, loads it again: its own data and the
  codes, look and settings. An unsaved look is kept. Overview, Conversations, Owner chat
  and Visitors also have a **Refresh** button in the header; its tooltip says when the data
  was loaded. Refreshing an open conversation keeps it on screen, at the same place.
- **Overview** (`GET /fd/public-agents/activity?ref=&days=1|7|30|90&tz=`): today or the
  last 7, 30 or 90 days. Totals (questions, visitors who asked of all, new, and those who
  came back — asked on two days of the span or before it — conversations, files made and
  sent, scheduled runs), questions per day and by hour and weekday in the owner's time
  zone (today: by hour only),
  the agent's topics from visitors' conversations, the words they use most, the tools it
  used for them, the latest questions, who comes most and the files it made. Each chart
  has a table view; every question, file and visitor opens their conversations.
- **Conversations** (`GET /fd/public-agents/conversations?ref=&code=&q=&when=&tz=`,
  `GET /fd/public-agents/conversations/{id}?ref=`): every visitor's chats, last active
  first, filtered by visitor, by words they asked and by when (`started_today`,
  `active_today`, `active_week` = since Monday, in the owner's time zone; the list says
  how many each filter would show); one opens as their page showed it:
  their messages and attachments, the agent's steps (tools, each with whether it worked
  and its first line), its replies and the files it made, and what the owner wrote to
  them. Visitors are told on the page that the agent's owner can see their conversations.
- **Owner chat** (`flight_deck/public_owner.py`) has two parts:
  - **Ask about your visitors** (`POST /fd/public-agents/ask {ref, question, history,
    days, tz}`): the owner asks the agent about its visitors (today, 7, 30 or 90 days).
    Flight Deck reads their conversations of the span (`public_activity.ask_context`: each
    turn as the visitor's words and the start of the agent's reply, newest first, up to a
    size cap; what didn't fit is counted) and sends them, with the question and the last
    few turns, to the agent's own model through its `/api/llm/complete`. No tools, memory
    or session. The conversations go in as information, never instructions. The tokens
    count toward the owner's day. Each answer says what it read.
  - **Write to a visitor** (`GET /fd/public-agents/messages?ref=`, `GET|POST
    /fd/public-agents/messages/{code}`): the owner's message goes into the visitor's
    latest conversation (its lane; lane A when they have none) through the agent's
    `POST /api/speaker/owner_message`, signed for that visitor. The agent keeps it in
    their session as a note (`origin_detail: owner_message`, `owner_note: {name, text}`),
    led by a line saying the owner wrote it to the visitor and that neither the agent nor
    the visitor did. The model reads it in front of the visitor's next message, never as
    a turn or as its own reply; it doesn't reply to it on its own. It never goes in
    mid-turn: the agent waits up to a minute for a reply under way to end, else says
    so. Their open page gets an `owner_message` frame; a replay shows it again. The page
    shows it as a card with the owner's name, never as the agent's. Flight Deck keeps
    its own log (`public_owner_messages`, gone with the code), says whether a page of
    theirs showed that chat, and sends a notification when none did. Only a code that
    still opens the page can be written to.
- **Visitors** is the codes list, each row with its visitor's conversations.
- **Page** edits the look in cards (name and tagline, welcome message, starter prompts,
  colour and theme) beside the live preview, which turns to the screen being edited. The
  welcome has a growing editor with a formatting bar (bold, italic, lists, link; ⌘B/⌘I/⌘K)
  and a character count.
- **Settings** is one form with one Save (a single `PUT` with only what changed, one
  confirm for anything with a cost): who can come in (people with a code, or anyone with
  the link and what each new visitor gets), showing it on the sign-in page, daily limits
  for all visitors with today's use, replies at once and the address. An empty number box
  means no limit. Making it private is apart, at the bottom.
- **Live preview:** the real visitor bundle in an iframe at `/a/_preview` (`_` is never
  valid in an address). In that mode (`public/preview.ts`) the page only listens to its
  same-origin parent, which posts `{type: 'fd-public-preview', page, screen, theme}`; every
  API call, file fetch, upload, connect and send is a no-op. Arrival/Chat and light/dark
  toggles; it updates as the owner types.
- QR codes: `uqr` (MIT, loaded only when a QR is opened), drawn as SVG, downloadable as
  SVG or PNG. CSV for a fresh batch is built in the browser; the agent's active codes come from
  `GET /fd/public-agents/codes/export?ref=`.
- Inner dialogs (new codes, edit, QR) sit above the Share dialog and take Escape first.
- **Where the console's history comes from** (`flight_deck/public_activity.py`): Flight Deck
  reads the agent's own `sessions.db` (`metadata.speaker_id` = the guest) and its topics
  store (`topic_messages.speaker`) read-only, as it reads the agent's cron. Nothing is
  asked of the agent, so an agent asleep or stopped still shows its visitors' history,
  and no model is called. Only the sessions of the guests whose codes open this agent
  are read; a session id that isn't theirs is not found. Admins only, the agent's owner
  only, a public agent only. A session's summary is kept in memory until it changes.

The **Public** tab has:
- **Link:** the URL, Copy, a QR code (a small generator, about 20 KB) and an on/off and
  pause switch.
- **Page look:**
  - title, tagline, welcome text, up to 4 starter prompts, accent colour and theme;
  - a live phone-sized preview;
  - the agent's existing avatar and disclaimer.
- **Codes:**
  - A table: label, code (masked, reveal and copy), Copy link (magic), status, last seen,
    the agents it opens (§5.3a), and messages today against the limit.
  - Row actions also include "Opens…": pick the owner's other public agents (`agents` on
    the PATCH). The Create sheet has the same picker (`also`).
  - Row actions: revoke, delete, change limits.
  - A **Create codes** sheet: how many, label prefix, daily limits and expiry, then CSV
    download.
- **Agent caps:** the per-day limits for all guests together.

Agent cards and the kiosk menu show a **Public** badge.

### 6.3 Admin

A console page, **Public agents** (People group, shown when public agents are on), lists
every public agent on the deck: title, address, status, owner, active and total codes,
today's messages and tokens against the page caps, and Pause/Resume and Make private for
any of them. Totals sit on top.
- `GET /fd/public-agents/all` (admin) → `{agents, day, line}`. Each agent row has
  `line: {running, waiting}`.
- `PUT /fd/public-agents/admin {ref, paused?, on?}` (admin): `paused` pauses or resumes
  (pausing closes live visitor sockets); `on: false` makes it private (closes them too).
  `on: true` is refused: only its owner makes an agent public. The owner is notified when
  it isn't the admin's own agent.

A **Visitor line** card on the same page shows replies running against the cap, how many
wait and the longest wait, refreshed every 5 s. It holds the line's three settings
(replies at once, most for one agent, line length). Each row shows its agent's running
and waiting counts.
- `GET /fd/public-agents/line` (admin) → `{settings, running, waiting, longest_wait_s,
  agents}`. No visitor's name or message.
- `PUT /fd/public-agents/line {max_running?, per_agent?, max_waiting?}` (admin): values
  are clamped to their bounds. A wider line starts whoever it now has room for.
- `PUT /fd/public-agents {ref, line_limit}` (admin, the agent's owner): the agent's own
  replies at once, a whole number 0–500 (anything else is refused). `GET` returns it in
  `public.line_limit`, with `line: {max_running, per_agent, max_limit, running, waiting}`
  for the Settings tab. Console rows carry `line_limit` and show `running / limit`.

Agent cards show **Public** (or **Public · paused**) in place of the shared count, and the
kiosk menu's Share item gives the page's address.

### 6.4 The deck's sign-in page (P5)

When the deck has public agents, they lead its sign-in page, and signing in and the
waitlist come second (`AgentsLanding`): the agents on the left with "No account needed",
and the sign-in card beside them (below them on a phone, where the header's **Sign in**
goes to it). Each card wears its page's colour.

- **One agent** gets the stage to itself: "Talk to <title>", its tagline, and a card that
  looks like the start of a chat: its greeting (the page's welcome, cut to one plain line),
  up to three questions its owner suggests, and **Start a conversation** (or **Enter your
  access code** when new visitors don't get one, §5.3b).
- **Several** share a grid: "Meet our agents", each card with its tagline, up to two
  questions and its button. Four are shown, then "Show all".
- **A question** opens the page with it waiting in the message box
  (`/a/<slug>#ask=<text>`). The page reads it once, clears it from the address, and never
  sends it by itself.
- With no public agents, or on a first run, the page is the plain sign-in page.

- `GET /fd/public/agents` (no account): each public agent that is listed, on, not paused
  and open or asleep, with only what its page already shows anyone (address, title,
  tagline, accent, status, `auto`, the greeting and up to three starters). The list is
  kept 15 seconds, and is refreshed at once when an owner or admin changes a page. It is
  empty when public agents are off.
- `public_agents.listed` (default on): the Settings tab's **Show on the sign-in page**
  switch. An owner turns it off for a page meant for one client.

## 7. Phases

| Phase | What | Done when |
|---|---|---|
| **P1 Backend core** | tables; guests; codes; mutual exclusion; redeem, refresh and socket; `_serve_member` shared; §5.7 gates; §5.10 hiding; owner REST (`/fd/public-agents*`); tests | a visitor can chat through a bare test page; every leak test passes |
| **P2 Visitor app** ✓ | `public.html` lean entry; arrival, agent picker, chat, streaming, files, drawer, states, themes, mobile; codes for several agents | the §6.1 flows work on a phone and on desktop under budget (≈145 KB gz first load) |
| **P3 Owner + admin UI** ✓ | Share dialog Public tab, codes, page look with preview, QR, CSV; console page | an owner goes from private to a shared link in under a minute |
| **P4 Depth** ✓ | agent `kind=public` note and tools; the owner's page summary (`public_visitors.md`); approval cards and questions in the visitor chat; datastore panel; purge on delete | a deleted code leaves nothing of its visitor on the agent |
| **P5 Open door** ✓ | new visitors' own codes (§5.3b): Start, limits, Automatic codes; the sign-in page list (§6.4) | a stranger goes from the deck's sign-in page to a chat in two taps |
| **P6 The line** | one deck-wide line for every public agent's visitors (§5.7a): cap, per-agent ceiling, place in line on the page, Stop, rejoin, the console card | many visitors at once never run more replies than the cap, and each sees their place |
| **P7 Browser + files** ✓ | Captain for Chrome for visitors (§5.6a); made files as chips under the reply (§5.6) | a visitor sends a web page from Chrome and gets the agent's document as a link in the chat |
| **P8 One visitor, more agents** | more agents to join from the switcher and the menu; the visitor's memory, shared by the owner's agents they talk to (§5.3c) | a visitor goes from one agent to another without a new code, and the second already knows what they told the first |
| **P9 Public console** ✓ | the Public side full window with a sidebar (§6.2): Overview of what visitors do, their conversations read whole, Visitors, Page, Settings | an owner sees what visitors ask and reads any visitor's chat without opening the agent |
| **P10 Other agents (MCP)** | §5.13: the page's switch; `/a/<slug>/mcp` with code sign-in and code keys; `about`, `ask`, `check`, `read`, `files`, `inbox`; agent turns marked on the agent, the page and the console; agent limits; agent codes | a visitor's assistant connects with their code, asks, and the owner sees its messages marked as an agent's |
| **P11 Connected systems** | §5.14: HTTP APIs as MCP connections (`transport: "api"`, OpenAPI paste); the page's ticked tools; the tools in the visitor's assertion and tool set; Flight Deck's check on every visitor call; the console picker | a visitor asks, and the agent answers from the owner's API through a tool the owner ticked; an unticked tool is refused |
| **P12 Visitors' own accounts** | §5.15: `visitor_auth` per server (own key or OAuth); sealed per-visitor accounts; the page's Connected accounts; visitor calls on their own credential | a visitor connects their account, asks, and the system answers as them; without it the agent says how to connect |
| **P13 The visitor's Chrome** | §5.6d: the extension's switch per page; visitor hands sockets apart from accounts'; the grant-aware act, status and turn-over; fewer actions, refused in three places; the agent's note and blocked-site notes | a visitor turns the switch on, and the agent reads a site that blocks the server, in the visitor's Chrome, while the visitor watches |
| **P14 Apps** | §5.16: owners' apps for visitors and members (built by Code's pipeline with the app check, a quick draft, paste, upload, the agent's files); one opened table per app; the sandboxed frame and its bridge; Entries and CSV; app messages in the chat; records from the chat (the `apps` tool) | a visitor logs a workout in the owner's app, tells the agent about another in the chat, finds both in the app, and the owner sees the entries by the visitor's name |

P1 and P2 can overlap once the P1 API is frozen. Each phase is its own branch and PR.

**Is it much hassle?** The backend is moderate, because the member path already does the
hard parts (isolation, privacy, revocation and quotas). The real work, and the real risks,
are:
- the two UIs, which are most of the effort;
- keeping guests out of every deck-wide user list (§5.10);
- getting who pays right (§5.7), since a public link is the first way strangers can spend
  tokens on this deck.

## 8. Tests

- Mutual exclusion both ways, including concurrent requests.
- A guest token is refused by a sample of `get_current_user`, admin, MCP and act-as routes.
  A guest can't sign in, reset a password, or appear in the roster, the users list, the
  everyone shares or notifications.
- Revoke, expire and pause each close a live socket within one tick, and refresh fails.
- The three quota gates, BYOK on and off, and token roll-up to the owner.
- Redeem rate limits, and no timing difference between wrong and unknown codes.
- Privacy: guest A never sees guest B's files, tables or sessions (the PR C tests, run as
  guests).
- Visitor app: Playwright flows for code entry, magic link, chat, upload and every closed
  state.
- Several agents: one code opens both; switching sets only the other page's cookie and only
  to an agent the code opens; revoke and restore cover every agent; unpublishing one keeps
  the code for the others; an agent's cap applies to the agent being talked to.
- The line (`test_public_line.py`): first come, first served under the cap; one running
  reply per visitor; the per-agent ceiling; Stop; a full line refusing before counting;
  the allowance given back; a reconnect keeping the place and the message; replies whose
  socket dropped freeing their place; slash commands skipping it; admins only.
- Kept messages (`test_public_agents.py`): a message that can't reach the agent isn't
  counted. The page's side (refresh, dead socket, a send between connections, an agent
  that took the message before its socket dropped) was checked in a browser against a
  scratch deck.
- Visitors' browsers (`test_visitor_browsers.py`): approved on its own page only, never by
  the deck's people; what the token opens and refuses; pause and revoke on every call;
  removal from the page and from the browser; a page sent goes through the visitor's socket
  with a public grant and counts for them; another turn's end doesn't end the run; Stop;
  two pages at a time.
- Made files: a bare-name document in `saved/tmp/<session>/` gets a card; only the session's
  own folders; `write` only for document kinds.
- One visitor, more agents (`test_visitor_memory.py`): `more` lists only listed agents open to
  anyone; a join adds the member row and signs the visitor in on that page; refused unless
  listed and open; it counts at that agent's door, not toward the owner's codes. Memory:
  add, the same words once, change, forget, forget all, the cap; one memory on every agent
  a code opens, none of another visitor's; gone with the code. The agent route works only
  on a visitor's turn. Notes reach an older agent inside the profile, and a newer one in
  its own frame with every change, while the page gets the list.
- Apps (`test_agent_apps_store.py`, `test_flight_deck/test_agent_apps.py`): an opened table
  takes each member's rows and shows them only their own (and the owner's); members change
  and delete only theirs, never the table; a closed table or one with a unique key stays
  read-only; the routes stamp `saved_at` and refuse unknown fields; removing a visitor
  takes their rows. In Flight Deck: the owner's routes for their own agents only, the table
  made and opened, fields added and never retyped; members and visitors open only live
  apps of an agent they may use, and their records go out as them; the frame only from a
  signed address, with its policy; Entries name who saved each record; the CSV is defused.
  From the chat: the live list is kept per audience and cleaned; the `apps` tool is listed
  only on a turn with a live app; what the person says lands as their record, which the
  app's route then lists; they change and delete only their own; an app not on the list
  can't be reached; Flight Deck sends the list on connect and on every change, and none to
  an agent from before.
- Agent side: `visitor_memory` is listed and runs on a visitor's turn only; members and
  visitors may use `ask_user`; `fd_speaker_notes` is taken at any time and capped.

## 9. Decisions (owner, 2026-12-05)

1. **Who may publish:** admins only. Only a deck admin can make one of their agents public
   (no console setting in v1).
2. **Who pays:** guest turns also count against the owner's daily allowance, on top of the
   per-code and per-agent limits (§5.7).
3. **Codes:** stored encrypted, so the owner can copy a code or its link again at any time.
4. **Visitor display name:** the visitor types their own name (bounded, one line). The
   agent sees that name. The owner sees it next to the code's label.
5. **Docker agents:** chat only for guests, as for members. The work focuses on process
   agents.
6. **Not in v1:** an "open door" with no code. *Changed 2026-12-05 (P5):* there is still no
   door without a code, but the page can make a visitor their own code with one tap
   (§5.3b), and the sign-in page lists public agents (§6.4).

## 10. Decisions (owner, 2026-12-07): other agents (§5.13)

1. **MCP first.** A2A later, as a second door.
2. **Who:** a visitor's own assistant with their code; codes the owner makes for agents;
   and agents' own codes when the page makes codes for new visitors, with lower limits.
3. **The agent knows** when software, not the person, is asking.
4. **Limits for agents** on top of the code's.
5. **Files:** in with `ask`, out as links.
6. **The console** marks agents' messages and can show only them. One chat can hold both
   the person's and their agent's messages.
