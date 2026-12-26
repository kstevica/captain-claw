# Public agents — a page of its own for people with no account

[← README](../../README.md) · [All guides](README.md)

New in 0.9.4. Make an agent public and it gets a page of its own on your deck, at an address like
`https://deck.example.com/a/front-desk`. People open it on a phone or a computer and chat with the agent
there. They never get a Flight Deck account. You decide who gets in, how much each one may spend, and you
can read what they ask.

Since 0.9.5, a page can also sit on your own website as a chat bubble and answer on Telegram, visitors can
report an agent and delete their data, and an admin can let other people on the deck make public agents.
Those people are called creators, and they have a guide of their own:
[Creators and Studio](creators-and-studio.md).

<p align="center">
  <img src="../screenshots/public-agents-0.9.4.webp" width="100%" alt="A public agent with made-up data: on the right, a visitor's chat on a phone, asking why a shipment is late and getting the reason, two steps and a checklist file; on the left, the owner's Public console with every visitor's conversation, that chat open and a note the owner wrote to the visitor">
</p>

**On this page:** [What a public agent is](#what-a-public-agent-is) · [Before you start (operator)](#before-you-start-operator) · [Make an agent public](#make-an-agent-public) · [Who gets in](#who-gets-in) · [On your website](#on-your-website) · [On Telegram](#on-telegram) · [What a visitor sees](#what-a-visitor-sees) · [What visitors can't reach](#what-visitors-cant-reach) · [Limits and the visitor line](#limits-and-the-visitor-line) · [The Public console](#the-public-console) · [For admins](#for-admins-every-public-agent) · [Other AI agents over MCP](#other-ai-agents-over-mcp) · [Over A2A](#other-ai-agents-over-a2a) · [Connected systems for visitors](#connected-systems-for-visitors) · [The visitor's own Chrome](#the-visitors-own-chrome) · [Apps](#apps) · [Troubleshooting](#troubleshooting) · [Agent tools](#agent-tools)

## What a public agent is

- **One code is one visitor.** Each access code belongs to one person. They get their own three
  conversations, files, tables, memory, scheduled tasks and daily allowance. Other visitors never see any
  of it.
- **Visitors have no account.** They sign in with the code on the agent's page. Their sign-in works on that
  page and nowhere else on the deck.
- **You see their conversations.** The **Public console** shows every visitor's chats as their page showed
  them. Every screen of the page tells visitors: "The agent's owner can see your conversations."
- **Your agent stays yours.** Visitor turns run on your agent's instructions, job description and lessons.
  The agent knows each message comes from a visitor, not from you.
- **An agent is shared with your team or public, never both.**

When to use one (every name in this guide is made up):

| You want | For example |
|---|---|
| A help desk for customers | "Front Desk" answers questions about opening hours, prices and orders, and looks up an order in your shop system |
| A tutor for a class | Each student gets a code, the agent answers from the course notes in its `knowledge/` folder, and a homework log app keeps their entries |
| An agent for one client | The client's team gets three codes that also open your second agent, with a daily limit you set |
| A front door anyone can try | **Anyone with the link**: a new visitor presses **Start chatting** and gets a code of their own |

## Before you start (operator)

Public agents are **off** on a new or upgraded deck.

### Turn it on

1. Set `FD_PUBLIC_AGENTS=1` where Flight Deck runs.
2. Public agents also need agent sharing (`FD_AGENT_SHARING=1`) and sign-in on (`FD_AUTH_ENABLED`, on by
   default).
3. Restart Flight Deck, then restart the agents (the visitor tools and rules live in the agent).

If any of the three is missing, the feature is off: the **Share…** dialog has no **Public** side, and a
visitor's link shows "This page isn't available. Public pages are turned off on this server right now."

### HTTPS and a public address

Serve the deck over HTTPS at a public name, for example `https://deck.example.com`, behind a reverse
proxy such as Caddy or nginx. Sign-in cookies, notifications, the Home Screen app and the phone's share
sheet all need HTTPS.

Most proxies pass every path. If yours lists them, these must reach Flight Deck, WebSocket upgrades
included:

| Paths | What they are |
|---|---|
| `/a/…` | The visitor page, its service worker (`/a/<address>/sw.js`), the script for [your website](#on-your-website) (`/a/<address>/embed.js`), the MCP address (`/a/<address>/mcp`), the A2A address (`/a/<address>/a2a`) with its Agent Card (`/a/<address>/.well-known/agent-card.json`), and `/a/<address>/llms.txt` |
| `/u/…` | [Creators' own pages](creators-and-studio.md#your-page) |
| `/studio` | [Studio](creators-and-studio.md#studio), where creators who aren't admins work |
| `/verify` | The link that confirms an email address, when [open sign-up](creators-and-studio.md#open-sign-up) asks for one |
| `/robots.txt`, `/sitemap.xml`, `/llms.txt` | Pages made to be found [in search engines](#in-search-engines) |
| `/fd/public/…` | The visitor API and chat socket, the agent's picture, Home Screen icons, the install manifest, the sign-in listing and the sign-in callback for visitors' own accounts |
| `/.well-known/oauth-protected-resource/…`, `/.well-known/oauth-authorization-server`, `/register`, `/authorize`, `/authorize/public`, `/token` | Only for other AI agents, over [MCP](#other-ai-agents-over-mcp) or [A2A](#other-ai-agents-over-a2a): the sign-in |
| `/fd/a2a/…` | Only when your own systems call your agents over A2A (their cards and addresses; not for visitors) |
| `/fd/clip/…` | Only for visitors who use [Captain for Chrome](#the-visitors-own-chrome) with the page |

Set `FD_PUBLIC_URL=https://deck.example.com` when the proxy doesn't pass the forwarded host. The sign-in
addresses an AI agent is given are built from it. The links the Public console shows you (the page, a code's
link, the website snippet, the MCP address) are built from the address you opened the deck at, so open the
console at the public address before you copy them.

A deck behind Cloudflare with AI-bot blocking on turns away Claude's calls (user agent `Claude-User`). The
[Data rooms guide](data-rooms.md#cloudflare-and-claude-user) has the fix.

### What else the deck needs

| What | Why |
|---|---|
| Outbound HTTPS to the browsers' push services (Google, Apple, Mozilla, Microsoft) | Notifications on visitors' devices. Nothing else to set up: the deck makes its own signing key on first use. |
| `web-push-key.pem` in the data folder (`FD_DATA_DIR`) kept in your backups | That signing key. Keep it with the data folder when you back up or move the deck. |
| The deck's data key (`<FD home>/data_key`, or `FD_DATA_KEY_FILE`) and the `cryptography` package | Visitors' own keys and sign-ins for [connected systems](#connected-systems-for-visitors) are sealed with it. It also keeps codes so you can copy them again later. |
| A colour emoji font on Linux (`fonts-noto-color-emoji`) | An agent whose picture is an emoji gets it as its Home Screen icon. Without the font, the deck uses its own icon. |
| Playwright with Chromium (optional) | The browser half of the [App check](#app-check). Without it, only the file checks run. |
| Outbound HTTPS to `api.telegram.org` (optional) | A page's own [Telegram bot](#on-telegram). The deck asks Telegram for new messages, so nothing has to reach the deck from outside. |
| Code set up for the owner (optional) | **Build it** for [apps](#make-an-app) runs on the owner's Code models. |

### Who can make an agent public

- **Deck admins**, always.
- **Creators**, since 0.9.5: people who aren't admins, once an admin lets them. It's off by default. An admin
  turns it on in **Admin console → Settings → Creators**, for everyone or for the people they pick. See
  [Creators and Studio](creators-and-studio.md).

Either way, only their **own** process or Docker agents.

What differs for a creator who isn't an admin:

| | An admin | A creator |
|---|---|---|
| Where they work | The usual Captain | [Studio](creators-and-studio.md#studio), unless the admin also opens the full Captain to them |
| How many pages | No limit | Their plan's **Public pages** |
| What their visitors may spend | No daily limit but the ones they set | Their plan's daily allowance for visitors, on top of the limits they set |
| The page's address | Any that's free | Not one that passes for the deck (`support`, `official`, the deck's name…) |
| Terms | None | They accept the deck's terms before their first page |
| On the page | Nothing: it's the deck's own | "Made by" with their name and the deck's |
| The deck's sign-in page | Their pages can be listed | Only a page an admin [features](#feature-a-creators-page) |
| The agent working in a visitor's Chrome, and links in apps and HTML files that open windows outside their frame | Yes | Only when an admin marks them [trusted](creators-and-studio.md#trusted-creators) |

A Docker agent gives its visitors less: chat, with web search and the agent's insights, playbooks and
topics. It has no files or tables for them, no visitor memory, no scheduled tasks, no picture reading, no
knowledge, no connected systems and no apps. A process agent gives all of this guide.

## Make an agent public

In Studio, a creator makes a new agent and its page in one go: see
[New public agent](creators-and-studio.md#new-public-agent). For an agent you already have:

1. Open your agent's **⋯** menu (in the kiosk's agent column, or on its card) and choose **Share…**.
2. Switch the dialog's top toggle from **Team** to **Public**.
3. You see **Give Front Desk a page of its own** with what it means: **One code, one visitor**, **Limits you
   set** and **You stay in charge**.
4. Type **Its address**, for example `front-desk`: 1 to 48 lowercase letters, digits and single dashes.
   "You can change it later." Another public agent can't have the same address, and a few are kept for the
   deck (`api`, `fd`, `ws`, `assets`, `admin`, `console`, `static`, `new`). Creators have a longer list of
   [addresses they can't use](creators-and-studio.md#addresses-kept-for-the-deck).
5. Press **Make it public**.
   - If the agent is shared with people on the deck, the button reads **Stop sharing with … and make it
     public**. After you confirm, they lose it and are told.
   - A creator sees how many pages their plan has left ("Public pages: 1 of 5 on your plan.") and, the first
     time, reads and accepts the deck's terms.

The dialog becomes the **Public console**, full window. It opens on **Visitors**, where you make the first
codes. Once the page has codes, **Share…** opens the console on **Overview**. Close it with **✕** or Escape.

The agent's menu now says "Public page /a/front-desk", and its card carries a **Public** badge (**Public ·
paused** while paused).

### The page's address and the sidebar

The page lives at `https://deck.example.com/a/front-desk`. The console's sidebar holds:

- the agent's picture and name, with a status pill:

  | Pill | Means |
  |---|---|
  | **Live** | Visitors can chat. An agent that sleeps when idle wakes up when a visitor starts. |
  | **Offline** | The agent isn't running. Start it so visitors can chat. |
  | **Paused** | You switched **Open to visitors** off. Visitors see "Taking a short break", with your own message when you wrote one (**Settings → While it's paused**). |
  | **Unavailable** | Flight Deck can't reach the agent. |
  | **Paused by the deck** | Only on a creator's page: an admin suspended them, or they're no longer a creator. The reason shows at the top, and **Open to visitors** is locked until an admin changes that. |

- the link, with **Copy the page's link**, **QR code** and **Open the page**. The page's QR opens the page;
  the visitor types their code there. For one person, use the QR on their code instead: it has the code in it.
- **Open to visitors**: off pauses the page for everyone. A paused page isn't listed on the sign-in page.

On a phone, the sections become a row of tabs.

### The Page editor

**Page** sets how the visitor's page looks, with a live phone preview beside it. The preview turns to the
screen you're editing: the arrival screen or the chat.

| Card | What you set |
|---|---|
| **Name and tagline** | **Name on the page** (empty: the agent's name, up to 80 characters) and **Tagline** (one line, up to 160) |
| **Welcome message** | Shown at the top of every new chat, under "How can I help?". Up to 2,000 characters, with a formatting bar: **Bold** (⌘B), **Italic** (⌘I), lists and **Link** (⌘K). Say what it is, what to ask, and what it won't do. |
| **Starter prompts** | Up to 4 buttons under the welcome (160 characters each), **Add a starter prompt**. A visitor taps one to start. |
| **Colour and theme** | A swatch or your own colour for the page's buttons and highlights, and **Theme**: **Auto** (follows each visitor's device), **Light** or **Dark** |

Press **Save**, or **Discard** to go back. If the agent's archetype has a disclaimer, the editor shows it
under **Shown with every chat**.

The agent's **picture** is the one you gave it in Flight Deck (an emoji or an image). Visitors see it on the
sign-in cards, the arrival and name screens, the chat, the menu, the browser tab and the Home Screen icon.

## Who gets in

You choose in **Settings → Who can come in**:

- **People with a code** (the default): you make codes under **Visitors** and hand them out. No code, no chat.
- **Anyone with the link**: a new visitor presses **Start chatting** and gets a code of their own.

Either way there is no way in without a code. **Anyone with the link** only lets the page make one.

### Make codes

1. Open **Visitors** and press **New codes**. The **New access codes** dialog opens.
2. **For**: **People** (they chat on the page) or **AI agents** (software that connects over MCP, see
   [Other AI agents](#other-ai-agents-over-mcp)).
3. **How many**: pick 1, 5, 10, 25 or 100, or type a number. Up to 500 at a time and 2,000 per agent.
4. **Label (for you)**: "Client", "Workshop", "Ana". Only you see it. Several codes are numbered: Client 1,
   Client 2…
5. **Messages a day, each** (50 unless you change it) and **Tokens a day, each** (500,000). 0 means no limit.
6. **Expires**: **Never**, **1 day**, **7 days**, **30 days**, **90 days** or **On a date** (at most a year
   ahead).
7. **Also opens** (only when you have other public agents): tick the ones this code opens too. The visitor
   picks which agent to talk to and can switch any time.
8. Press **Make the code** (or **Make 25 codes**). You get each code with **Copy code** and **Copy link with
   the code**, and for several, **Copy all** and **CSV**.

A code is 12 characters in three groups, like `7KQ2-M9XD-4TNB`. It never uses I, L, O or U, and typing is
forgiving: case, spaces, dashes and look-alike letters are all accepted.

The link with the code is `https://deck.example.com/a/front-desk#c=7KQ2-M9XD-4TNB`. The code sits after `#`,
so it isn't sent in the request. The page signs the visitor in with it and takes it out of the address bar.

### The code list

At the top: **Active codes**, **Visitors today** and **Messages today** (against the page's daily limit, if
you set one). Below: filters **All**, **Active**, **Revoked or expired** and **New visitors** (codes the page
made), a search for **Label, name or code**, **CSV** (the active codes with their links) and **New codes**.

Each row shows:

- the label (or "New visitor" for a code the page made), a status (**Not used yet**, **Active**,
  **Expired**, **Revoked**), and an **AI agent** or **Automatic** pill where it applies;
- the name the visitor gave, when they were last seen, when the code expires, and which other agents it opens;
- the code, hidden until you show it, with **Copy code**;
- today's messages against the code's limit;
- **Their conversations**, **Copy link with the code** and **QR code** (scanning it opens the page with the
  code already in: the visitor only types their name);
- **⋯**: **Edit…** (label, **Messages a day**, **Tokens a day**, **Expires**, which agents it **Opens**),
  **Revoke** or **Restore**, and **Delete…**.

### Revoke or delete

| | **Revoke** | **Delete…** |
|---|---|---|
| The visitor | Signed out at once | Signed out at once |
| Their conversations, files and tables | Kept, for you to read | Removed from every agent the code opened; their scheduled tasks go too |
| Undo | **Restore** | None |

Deleting never touches your own files. An agent that is stopped when you delete is cleaned up once it's
reachable again (the deck keeps trying for 30 days).

### Anyone with the link

1. Open **Settings**, pick **Anyone with the link** under **Who can come in**.
2. Set what each new visitor gets:

   | Setting | Default | Notes |
   |---|---|---|
   | **Messages a day** | 20 | Each new visitor's own limit |
   | **Tokens a day** | 200,000 | Each new visitor's own limit |
   | **Their code lasts** | Forever (empty) | Days, at most 366. After that it stops working. |
   | **New visitors a day** | 100 | Up to 100,000. "Today: N" shows beside it. Past it, new visitors are asked to come back tomorrow; codes they have keep working. |

3. Press **Save changes** and confirm. "Changes apply to visitors who come in from now on."

Set **Daily limits for the whole page** too. With **Anyone with the link** on and no page-wide limit, the
card warns: "Set a limit here so strangers can't spend more than you mean to."

What a new visitor sees: "New here?", **Start chatting**, then their code, shown once with **Copy**: "Keep
it: it brings you back to your conversations on another device, or after you sign out." Their code shows
under **Visitors** with an **Automatic** pill.

On top of your settings, the deck makes at most 5 new codes an hour and 20 a day for one network, 30 a
minute for one page, and 10,000 automatic codes per agent.

Switching back to **People with a code** doesn't stop codes visitors already got. Revoke them under
**Visitors** if you want them gone.

### On your deck's sign-in page

Your deck's sign-in page lists public agents first, with sign-in and the waitlist beside them (below them on
a phone). One agent gets a card with its greeting, **Try asking** starters and a button; several share a
grid of four, with **Show all N**.

- An agent that takes anyone says **Start a conversation** ("Free · no account needed").
- A code-only agent says **Enter your access code** ("Its owner gives out access codes").
- A starter opens the agent's page with the question typed in the box, not sent.

**Show on the sign-in page** (in **Settings**, under **Who can come in**) is on for every new page. Switch it
off to keep a page unlisted. A paused page is never listed.

The sign-in page lists admins' pages. A creator has **Show on your page** in the same place instead: it puts
the agent on [the creator's own page](creators-and-studio.md#your-page), `/u/<their address>`. An admin can
also [feature](#feature-a-creators-page) a creator's page, which puts it beside the admins' ones.

### The Share button

Visitors can pass the page on. A **Share** button sits at the top of the chat, and under the card where
a visitor starts or types their code. On a phone or tablet it opens the share sheet with the page's link,
name and tagline. On a computer it copies the link. The link is always the page's own address,
`/a/<address>`: never the visitor's code, and never anything from their chats. Someone who opens it still
needs a code unless the page lets **Anyone with the link** in.

The button is on for every page. Turn it off in **Settings → Sharing → Share button**. Visitors can still
copy the address from their browser. A chat bubble on your own website never shows it.

### In search engines

A public page asks search engines not to list it, and so does a creator's page. To let people find a page by
searching, turn on **Settings → In search engines → Let search engines find it**. An admin may always; a
creator may when an admin turns on **Settings → Creators → Creators may show their pages in search engines**
(off by default). If an admin turns that off again, creators' pages go back out of search, and the switch on
each page stays as its owner left it.

While the page is public, a page made to be found:

- drops the "don't index" tag, and names its address and a short description (its line, else its welcome);
- carries what anyone sees on it as plain text (name, line, welcome, starter questions, who made it and the
  agent's note), for search engines and AI readers that never run the page's script;
- is listed in the deck's `/sitemap.xml`, with its creator's page (which is found while one of their pages
  is);
- is listed in the deck's `/llms.txt`, and has its own `/a/<address>/llms.txt`: what it does, how a person
  starts (**Start**, or a code from you), and, while **AI agents can connect** is on, its MCP address and
  A2A agent card.

A paused page stays findable and says it's taking a break. A page made private, held by the deck or taken
down by an admin is out of all of it. None of it ever holds what a visitor said or has. A visitor who
comes from search still needs a code unless the page lets **Anyone with the link** in.

The deck's `/robots.txt` lets crawlers in, as having none did, and names the sitemap while it has pages.
Showing up in search results takes as long as the search engine takes, often days; so does leaving them.

### Signing in, and remembering the device

On the page, a visitor types **Your access code** and presses **Continue**, or on an open page presses
**Start chatting** (with **I have an access code** below). Then: "What should we call you?" (up to 60
characters). The agent uses that name.

**Remember me on this device** is on by default. With it, the sign-in lasts 30 days on that device and
renews as they use it. Without it, it lasts until the browser closes, at most 12 hours.

### More agents for one visitor

A code can open several of your public agents:

- **You** tick them under **Also opens** when you make codes, or under **Opens** in **Edit…**.
- **The visitor** adds more from **More agents** in the header's agent switcher. It lists your other
  agents that are listed (on the sign-in page, or for a creator on their own page), take anyone with the
  link, and aren't paused.

A code that opens several agents asks "Who would you like to talk to?". The switcher lists **Your agents**
and **More agents**. The visitor stays one visitor on all of them: one name, one allowance, one memory.

## On your website

Since 0.9.5, the page can open in a chat bubble in the corner of your own website. It's off by default, and
until you turn it on, browsers refuse to show the page inside another site.

### Put the bubble on your site

1. Console → **Settings → On your website** → switch **Show it on websites** on.
2. **Only on these websites**: one a line, for example `https://example.com`, or `https://*.example.com` for
   its subdomains (not `example.com` itself). Up to 20. An address you paste keeps only its site. `http://localhost:4321` works too, for
   trying it on your computer. Leave the box empty and any website may show it.
3. Press **Save changes** and confirm.
4. Copy the line under **Paste this into your website** and put it before `</body>` on every page that should
   have the bubble:

   ```html
   <script src="https://deck.example.com/a/front-desk/embed.js" async></script>
   ```

The bubble has the agent's picture and the page's colour. Until someone opens it, your site loads only the
small script. On a phone the chat fills the screen.

People on your site are visitors like any others: the same codes, limits, conversations and **Public
console**. On a page for **People with a code**, they need a code to chat. Pick **Anyone with the link** to
let them start right away, and set [daily limits](#anyone-with-the-link) first.

### Change how it looks

Add these to the script tag:

| Attribute | What it does |
|---|---|
| `data-position="left"` | Puts the bubble on the left. It's on the right otherwise. |
| `data-color="#0f766e"` | The bubble's colour, as six hex digits. Otherwise it's the page's colour. |
| `data-greeting="Questions about an order?"` | A short note beside the bubble, once a session (up to 140 characters) |
| `data-open="true"` | Opens the chat when your page loads |

A button of yours can open it too: call `window.CaptainAgent.open()`, `.close()` or `.toggle()`.

A page of your site shows one bubble. If you add two scripts, the second is skipped.

### What's different in the bubble

- **Menu → Open in a full page** takes the visitor to the agent's own page, with their code.
- Apps, notifications, connected accounts and Captain for Chrome are only on the full page. So are **Share**
  and the offer to add the page to the Home Screen.
- A red dot on the bubble says a reply came while the chat was closed.

A paused page has no bubble at all. When the bubble doesn't show, the browser's developer console says why. A
change to these settings can take 5 minutes to reach your site, because browsers keep the script that long.

## On Telegram

Since 0.9.5, a page can have a Telegram bot of its own, so people chat with the agent there. Each person is a
visitor like any other, with their own files, memory and allowance, and you read their chat in
**Conversations**. Off until you connect a bot.

### Connect a bot

1. In Telegram, open **@BotFather** and send `/newbot`. Give it a name, and a username that ends in "bot".
2. Copy the token BotFather sends you.
3. Console → **Settings → Telegram**: paste the token and press **Connect**.

Use a new bot that nothing else reads. Telegram gives a bot's messages to one program only. The deck refuses
a bot that another page already uses, and the deck's own bot.

The token is sealed on the deck and never shown again. The card then shows the bot's name, how many people
have written, and **Open in Telegram**. **Disconnect** stops the bot; the conversations stay.

### What people can do there

- They press **Start** and see your welcome, with your starter prompts as buttons.
- They write as they would to anyone. On a page for **Anyone with the link**, the first message gets them a
  code of their own, which counts toward **New visitors a day**. On a page for **People with a code**, the bot
  asks for their code first.
- They can send photos and documents up to 20 MB. Voice messages, videos and stickers aren't read.
- Files the agent makes arrive as documents.

| Command | What it does |
|---|---|
| `/new` | Starts a new conversation |
| `/code` | Shows their code and the page's link, to go on in a browser |
| `/quiet`, `/checkins` | Stops [check-ins](#check-ins), or allows them again (only on a page that has them) |
| `/delete`, then `/delete_now` | [Deletes their data](#delete-my-data) |
| `/help` | The list of commands |

The bot answers in private chats only. Added to a group, it stays silent. While the page is paused, it says
so. While the page is private or taken down, it's off.

### From the page to Telegram

While the bot works, the visitor's menu has **Continue in Telegram**. It opens the bot with a link that works
once, for 15 minutes, and that person goes on as the same visitor: same Conversation 1, same memory, same
allowance. After that the menu says **Open in Telegram**. What they write on the page isn't copied into the
Telegram chat, but the agent knows both.

## What a visitor sees

The chat page has the agent's picture and name in the header, its status ("Online", "Waking up…",
"Thinking…"), **New chat**, the agent switcher (when there are several) and **Menu**.

### Chatting

- **Three conversations**: **Menu → Conversations** lists Conversation 1 to 3 and **New chat**.
- **Replies stream in.** While the agent works, its step notes show as a quiet trail above the reply
  ("Let me check the fee table first."): the last four, with "N earlier steps" for the rest. After the reply
  they fold into an **N steps** button.
- **Copy** under each reply, and **Share** on phones and tablets.
- The agent's **questions** and **approval cards** show in the chat.
- **Messages from you** show as a card: "Your name · owner of this agent" (see [Owner chat](#owner-chat)).

### Files and tables

- Attach up to 6 files per message, 25 MB each: documents, spreadsheets, pictures and videos.
- Files the agent makes show as chips under the reply that made them, and stay after a reload.
- **Menu → Your files** lists what they sent and what the agent made. A file opens by its type:
  - Markdown formatted, tables included;
  - CSV and TSV as a table (the first 1,000 rows, the header kept in view);
  - HTML as a page in a locked-down frame (no scripts, no remote content);
  - code, JSON and logs as written. **Show the source** shows the raw text. A file over 400,000 characters
    shows its start. Other files download.
- **Menu → Your tables**: their own tables in the agent's datastore, read-only, with CSV and Excel download.

### Memory

**Menu → Memory** holds up to 30 short notes (280 characters each) that every one of your agents reads for
this visitor. Agents note what's worth keeping as they talk, and the chat shows "Front Desk remembered ·
Undo". The visitor can add a note, change one, **Forget** one or **Forget everything**.

### Scheduled tasks

A visitor asks in the chat: "Every weekday at 8, give me the day's opening hours", or "Remind me tomorrow at
9 to bring the forms". When it's due, the task's message appears in the same chat as "⏰ Scheduled task:
<name>", and the agent answers it.

- At most 5 tasks per visitor, repeating at most once an hour, in the visitor's time zone.
- Each run counts as one of their messages for the day.
- **Menu → Scheduled** lists them with **Pause** or **Resume**, **Run now**, delete and the last run.
- Visitor tasks never show in the deck's scheduler, task board, run history or agent exports, for anyone,
  you and admins included.
- They're on for every page. Turning them off for one page is an API-only setting: `PUT /fd/public-agents`
  with `{"ref": "<agent ref>", "settings": {"schedules": false}}`.

### Notifications

**Menu → Notifications → Notify me on this device**, per page. A notification arrives when a reply or a
scheduled task's result lands while no page of theirs shows that chat: hidden, behind another window, on
another chat, or closed mid-reply. A tap opens the chat.

- Up to 5 devices per visitor. **Sign out on this device** turns notifications off for that device.
- **iPhone and iPad**: only from the Home Screen. The menu says so: "add this page to your Home Screen
  (Share, then "Add to Home Screen") and open it from there."
- A browser that blocked notifications is told to allow them in its settings for the site.

### Check-ins

When the owner turns them on (**Settings → Check-ins**, off by default), the agent now and then writes to a
visitor first: a quick question it still needs answered, or something it looked into, drawn from that
visitor's own conversations. It shows in their first chat as the agent's message, marked "Checking in", and
they answer it as any message, from the page, the chat bubble or Telegram.

- Flight Deck looks every 15 minutes. Most looks find nothing worth saying, and then nothing is sent.
- Only visitors it can reach: a page or chat bubble open on this agent, notifications on a device, or
  Telegram linked to the page's own bot. An open page shows it at once; otherwise their devices are
  notified and their Telegram gets it.
- At most one per visitor every 24 hours by default; the owner picks from twice a day to once a month, and
  never more often than every 12 hours.
- Never again before they answer the last one, never in the middle of a conversation (their last message
  less than 3 hours ago), never about a conversation more than 14 days old, and never between 21:00 and
  09:00 in their time zone (the deck's when theirs isn't known).
- Their limits hold: their code's, the page's, the owner's visitor pot and the deck's. A look spends AI
  tokens as their turn does; a check-in that goes out counts as one of their messages for the day.
- The agent reads only that visitor's conversations and memory notes, may look things up on the web or in
  their files, and keeps nothing of the look: no insights, topics, memory or files, and nothing in their
  chat unless a check-in goes out. An answer that isn't a short question or finding, or reads like filler
  ("just checking in", "anything else I can help with"), is never sent.
- **Menu → Check-ins** has the visitor's switch for that page ("Let Front Desk write first"). On Telegram,
  `/quiet` stops them and `/checkins` lets them again.
- An agent that doesn't run check-ins apart from the visitor's chat (one from an older release) is never
  asked.

### Voice

When the owner turns voice on (**Settings → Voice**, off by default) and has a Soniox key for it, the chat
box gets two more buttons.

- **Read answers aloud** (the speaker): each visitor turns it on for themselves; the page remembers it on
  that device. Answers are read while they're still being written: the first sentence plays as soon as it's
  done, so the visitor hears the start of a long answer at once. Only the agent's answer is read: not its
  steps, code blocks or links, and not a reply from before the switch went on. Sending a message, **Stop**,
  or turning the switch off stops the reading. A very long answer is read up to about 4,000 characters.
  Each answer is read once: with the chat open in more than one tab or device, it's read on the one the
  visitor last wrote from (or last turned the switch on in, while in front). A page that reconnects
  while an answer is being read doesn't start it over.
- **Record a voice message** (the mic, where **Send** is while the box is empty): the recording shows a
  timer, **Cancel** (or Esc) and **Send**. Sent, it's turned into text and goes as the visitor's own
  message, so the agent and the conversation see the words, never the audio. Up to 2 minutes each. The
  browser asks for the microphone the first time, and offers it only on a page served over HTTPS
  ([above](#https-and-a-public-address)); without HTTPS, or in a browser that can't record, there's no mic.
- The owner's **main language** is the one voice messages are heard in first (another language still works)
  and the one answers are read in.
- Voice messages count against the visitor's limits like any message; a visitor with nothing left today
  can't send one. Flight Deck also limits how many a visitor sends in a minute and an hour.
- In the chat bubble on the owner's website, the mic needs the site to allow it; the bubble's own snippet
  asks for it.

### On a phone

- **Add Front Desk to your Home Screen**: a card after the agent's first reply, unless the page is already
  installed. iPhone gets Safari's steps; Android gets **Add** (the browser's install dialog) or where its
  menu keeps it. **Not now** asks again in a week. The icon and name are the agent's own. A Home Screen app
  on iPhone may ask for the code once, because it keeps its own storage.
- **Share** on a reply sends it as text, with the agent's name as the title. **Share** on a file (its chip,
  the file viewer or **Your files**) sends the file itself, never a link. On iPhone, the first tap may only
  prepare the file: "It's ready: tap share again."

### When the connection drops

- A message sent during a refresh, while the agent wakes, during a deck restart or on a dead connection
  waits on the device: "Reconnecting… your message goes out then".
- A reply cut off part way keeps what came: "This reply was cut off before it was finished." A message with
  no reply says "This message didn't get a reply." Both have **Ask again**.
- A deck update counts down under the header: "A short update is on its way…", then "The chat pauses in
  m:ss for a short update", "Updating…" and "The chat is back.", with **Reload the page for the newest
  version**.

### The rest of the menu

- **Today's allowance**: messages and tokens used out of today's, and when it resets. Spent, the box says
  "That's all for today".
- **Connected accounts**, **Captain for Chrome** and **Your AI assistant**: only when you offer them (see
  below).
- **Appearance**: **Auto**, **Light** or **Dark**.
- The visitor's name at the top, with a button to change it, and their access code with **Copy** (since
  0.9.5), so they can come back on another device.
- **Continue in Telegram**: only while the page has [a bot](#on-telegram).
- **Report this agent**, **Sign out on this device** and **Delete my data** at the bottom.
- The last line says that the agent's owner can see the conversations, with the agent's disclaimer when it
  has one. The same words show under the chat for the first 10 seconds, then fold away to leave room.

### Report this agent

Since 0.9.5, a visitor can tell the deck's admins that something is wrong with an agent.

1. **Menu → Report this agent**.
2. They write **What's wrong?** (up to 2,000 characters).
3. **Include this conversation**, if they tick it, sends a copy of that chat. Otherwise the admins get only
   what they write.
4. **Send report**.

It goes to the deck's admins. The agent's owner isn't told, unless they're an admin themselves. One visitor
can send 5 in 24 hours. What an admin does with it is [below](#reports).

### Delete my data

Since 0.9.5, visitors can remove everything themselves: **Menu → Delete my data**, then confirm. Their
conversations, files, tables, memory notes and scheduled tasks go, on every agent their code opens, and the
code stops working. It can't be undone.

You get a note on your Line that a visitor deleted their data, with the code's label. If they had reported the
agent, the admins keep what they wrote in the report, but not the conversation.

### What the agent can do on a visitor's turn

On a process agent:

- search the web and read pages;
- use your insights, playbooks and topics, read-only;
- search and read its knowledge documents (its `knowledge/` folder), read-only;
- read and write the visitor's own files, and make Word, Excel and PowerPoint files for them;
- since 0.9.5, read scans and photos of documents in those files (`ocr_pdf`, `ocr_image`; a PDF 30 pages at a
  time), and draw charts, timelines and diagrams for them (`visualize`);
- read your datastore tables, and keep the visitor's own tables;
- ask the visitor questions;
- keep the visitor's memory and scheduled tasks (`visitor_memory`, `visitor_schedule`);
- look at pictures (`image_vision`) when its model can see, or it has a vision or OCR model;
- ask the visitor's other agents of yours, for that visitor (`a2a`, since 0.9.5; see
  [Your other agents can ask it](#your-other-agents-can-ask-it));
- use the [connected tools](#connected-systems-for-visitors) you ticked, the visitor's
  [Chrome](#the-visitors-own-chrome) when they allow it, and their [app records](#the-apps-tool).

Its tool descriptions on a visitor's turn list only what that turn may do.

Anything you put in the agent's `knowledge/` folder, insights, playbooks, topics and tables can come up in
an answer to a visitor. Keep there only what a visitor may read.

## What visitors can't reach

The design:

- **Each visitor reaches only their own** conversations, files, tables, memory, tasks and app records.
  Other visitors and your team members never see them, and their files never mix with yours.
- **Nothing account-bound on a visitor's turn.** The agent has no Google or Microsoft accounts, deep memory,
  `vfs:` folders, custom tools, password requests, commands, or your workspace files. Its instructions say
  so, and those calls are refused.
- **None of your private agents.** The only agents it can ask for a visitor are your other public agents
  that the visitor's own code opens, as that visitor.
- **Your knowledge is read-only to them.** Insights, playbooks, topics, tables and knowledge documents can be
  read on their turn, never changed.
- **No deck account.** A visitor's sign-in works only on their page's own routes. Visitors never appear in
  the deck's user lists, "everyone" shares or notifications.
- **Your instructions always apply.** Every visitor turn runs on your instructions, job description and
  lessons, also right after the agent restarts.
- **Pages a visitor sends from Chrome are web content**, never their instructions to the agent.
- **Their tasks and memory are theirs.** Only that visitor's page, and the agent on that visitor's turn,
  reach them.
- **Codes are stored as a hash** and never written to logs. Sign-ins and new codes are rate-limited.

## Limits and the visitor line

What a visitor spends counts in three places at once:

| Limit | Where you set it | Default |
|---|---|---|
| The code's day | **Messages a day, each** and **Tokens a day, each** when you make codes; **Edit…** later | 50 messages, 500,000 tokens (codes the page makes: 20 and 200,000) |
| The page's day | **Settings → Daily limits for the whole page**: **Messages a day**, **Tokens a day**, with today's use | None |
| Your visitors' day (creators only) | Your plan: **Visitor messages a day** and **Visitor AI tokens a day**, for all your public agents together | By plan; see [Plan limits](creators-and-studio.md#plan-limits) |

What visitors spend never comes off your own daily allowance. Admins have no visitor allowance to run out of,
so on an admin's page the page's own daily limit is the one that protects you. An admin can also cap what
[all creators' visitors together](creators-and-studio.md#caps-for-the-whole-deck) use in a day.

### The visitor line

All visitors of all public agents on the deck share one line, so a busy page can't starve the others.

- By default at most **6 replies run at once** on the deck, and each visitor has at most one running reply,
  across all their chats and agents. First come, first served.
- A waiting visitor sees "You're 3rd in line": "Your reply starts on its own when a place frees up (2 people
  are ahead of you). Keep this page open." The Stop button becomes **Leave the line**, which puts their
  message back in the box.
- When the line is full, a new message is turned away before it counts: "Lots of visitors are talking to our
  agents right now and the line is full. Try again in a few minutes."
- A message that waited but never reached the agent goes back to the visitor's day.
- Your team members and you never wait in it.
- The line lives in the deck's memory. A deck restart empties it, and waiting messages are sent again when
  the visitors' pages reconnect.

**An admin sets the line** in **Admin console → Public agents → Visitor line**, with live running and
waiting numbers:

| Field | Default | What it does |
|---|---|---|
| **Replies at once** | 6 | All public agents together, 0 to 500. 0 turns the line off (no limit). |
| **Most for one agent** | 0 (no limit) | Keeps one busy page from taking every place |
| **Most for one admin's agents** | 0 (no limit) | Since 0.9.5. All public agents of one admin together, 0 to 500. A creator's number comes from their plan instead (**Visitor replies at once**). |
| **Line length** | 200 | How many may wait, 1 to 10,000 |

**Each agent can have its own number** in the console's **Settings → Replies at once → At most** (0 to 500).
Empty uses the deck's **Most for one agent**. An agent's own number replaces the deck's, higher or lower, and
still holds when the deck-wide line is off. "Now: N running, M waiting" shows under it. A creator can't set it
above their plan's **Visitor replies at once**.

Other limits: [AI agents over MCP](#limits-for-ai-agents) and [Captain for Chrome](#captain-for-chrome-on-the-page)
have their own.

## The Public console

Once an agent is public, its **Share…** opens the Public console full window. The console reads the agent's
conversation store as it is on the deck: it calls no model (except **Ask about your visitors**) and works
while the agent sleeps.

| Section | What it's for |
|---|---|
| **Overview** | What visitors do with it |
| **Conversations** | Every visitor's chats, as their page showed them |
| **Owner chat** | Ask the agent about your visitors, or write to one of them |
| **Visitors** | The codes: who can come in, their limits, when they were last here ([Who gets in](#who-gets-in)) |
| **Apps** | Small web apps visitors open beside the chat ([Apps](#apps)) |
| **Page** | How the page looks, with a live preview ([The Page editor](#the-page-editor)) |
| **Settings** | Who can come in, daily limits, replies at once, the address |

**Refresh.** Opening any section, even the one already open, loads it fresh. **Overview**,
**Conversations**, **Owner chat**, **Visitors** and **Apps** also have **Refresh** in the header; its tooltip
says when, "Updated at 14:32". **Page** and **Settings** are forms and load fresh each time they open. An
open conversation keeps its place, and a half-written message to a visitor is kept.

### Overview

Pick the span: **Today**, **Last 7 days**, **Last 30 days** (the default) or **Last 90 days**, in your time
zone.

- Tiles: **Questions** (and replies), **Visitors who asked** ("of N · N new · N came back"),
  **Conversations**, **Files made** (and files visitors sent) and **Scheduled runs**.
- Charts: **Questions each day**, **Time of day** and **Day of the week**. **Today** shows questions by hour.
- **What they ask about** (the agent's topics from visitors' conversations, and **Words they use most**),
  **How the agent helps them** (the tools it used), **Latest questions**, **Who comes most** and **Files it
  made**. Each item opens its conversation.

### Conversations

- On the left: a visitor picker (**Every visitor** or one), **Words they asked**, and chips **All**,
  **Started today**, **Active today** and **This week** (since Monday), each with a count. An **Agents** chip
  shows when a visitor's AI agent wrote.
- An open conversation reads like a chat: the visitor's messages on the right, the agent's replies with the
  files it made, and its steps folded to one line such as "3 steps · web_fetch, web_search".
  - "You wrote to them" marks your messages.
  - "Sent by their AI agent · <name>" marks what a visitor's assistant sent.
  - "Scheduled task" marks a task's run.
- The header shows the visitor's name, questions, files and dates, with **All their chats**.

### Owner chat

**Ask about your visitors**

1. Open **Owner chat** and pick **Ask about your visitors**.
2. Choose what it reads: **Today**, **7 days** (the default), **30 days** or **90 days**.
3. Type a question, or tap one: "What did visitors ask about most?", "Who seems stuck or unhappy, and why?",
   "Which questions did the agent answer poorly?", "What should I add to the welcome or the starter prompts?".
4. The agent's own model reads the visitors' conversations from that span and answers, with no tools and no
   memory. The conversations go to it as information, never instructions. Each answer says what it read.

Questions are up to 2,000 characters, and a follow-up carries the last 8 turns. The tokens count toward your
day. Only you see this chat; **Start over** clears it.

**Write to a visitor**

1. Under **Write to a visitor**, find them (**Find a visitor**) and open them. You see **What they've been
   asking** and your earlier messages.
2. Write up to 4,000 characters and send. It goes into their latest chat, or a new one.
3. On their page it shows as a card, "Your name · owner of this agent". The agent sees it with the visitor's
   next message and takes it into account; it doesn't reply on its own.
4. Under your message: "Shown on their open page", or "They'll see it when they come back". A visitor who
   isn't on the page and has notifications on gets one.

A revoked or expired code can't be written to. If the agent is in the middle of a reply, your message waits
for it (up to a minute) and then reports busy.

### Settings

One form, one **Save changes** (and **Discard**). An empty number box means no limit. A problem shows by its
field, and **Save changes** stays off until it's fixed. These changes ask once before they're saved: turning
on **Anyone with the link**, turning on **Show it on websites**, turning on **Let search engines find it**,
turning on **Write to visitors first**, turning on **Voice for visitors**, turning on **AI agents can
connect**, newly ticked connected tools, and a new address.

| Card | What's in it |
|---|---|
| **Who can come in** | **People with a code** or **Anyone with the link** (with each new visitor's limits), and **Show on the sign-in page** (for creators, **Show on your page**) |
| **While it's paused** | **Message for visitors**: up to 300 characters visitors see while you pause the page, in place of the standard words; the page, its Telegram bot and other AI agents all say it. Empty: the standard message |
| **Voice** | **Voice for visitors**, the **Main language** and the **Voice** reading answers ([above](#voice)). It needs a Soniox key: your own from **Connections → Soniox**; an admin's page may use the deck's. Reading costs your Soniox account by the character, voice messages by the minute |
| **Sharing** | **Share button**: visitors pass the page's link on ([above](#the-share-button)) |
| **In search engines** | **Let search engines find it**, with the page's `llms.txt` once saved on ([above](#in-search-engines)) |
| **On your website** | **Show it on websites**, **Only on these websites** and the line to paste ([above](#on-your-website)) |
| **Telegram** | The page's own bot ([above](#on-telegram)). It's saved when you press **Connect** or **Disconnect**, apart from the rest of the form |
| **Check-ins** | **Write to visitors first** and **How often**: at most one check-in per visitor in that time ([above](#check-ins)) |
| **Other AI agents** | **Your other agents can ask it** ([below](#your-other-agents-can-ask-it)); **AI agents can connect**, the **MCP address**, the **A2A Agent Card** and agents' limits ([MCP](#other-ai-agents-over-mcp), [A2A](#other-ai-agents-over-a2a)) |
| **Connected systems** | The tools from your MCP servers and APIs that visitors may have the agent use ([below](#connected-systems-for-visitors)) |
| **Daily limits for the whole page** | **Messages a day** and **Tokens a day** for all visitors together, on top of each code's own, with today's use. A creator also sees what their plan gives their visitors a day |
| **Replies at once** | **At most**: this agent's own share of the visitor line |
| **Address** | Changing it breaks links you've sent; visitors sign in again with their code |
| **Make private** | The page goes offline and its codes stop working here. A code that also opens another of your public agents keeps working there. Make it public again later to restore the codes. |

### For admins: every public agent

**Admin console → Public agents** lists every public agent on the deck: its owner, status, codes, and
today's messages and tokens. An admin can **Pause** or **Resume** anyone's page, and the owner is told. The
**Visitor line** card is here too ([The visitor line](#the-visitor-line)).

Admins don't see visitors' conversations on other people's pages: the console's sections are for the
agent's owner. The one exception is a conversation a visitor sends along with a [report](#reports).

The rest of this section is new in 0.9.5. To look after the people rather than the pages, there's **Admin
console → Creators**: see [Looking after creators](creators-and-studio.md#looking-after-creators).

#### Reports

A visitor's [report](#report-this-agent) shows in the **Reports** card, and every admin gets it on their Line
as something that needs them. Press **Read** to see what the visitor wrote, and the conversation if they
included it. Then:

- **Take down…** the page;
- **Suspend creator…**, when the page is a creator's: all their pages pause;
- **Close report** when you're done. That deletes the copy of the conversation and takes the report off every
  admin's Line.

The page's owner isn't told that somebody reported it, unless they're an admin too.

#### Take a page down

On your own page the button is **Make private**. On someone else's it's **Take down…**:

1. Press **Take down…** and write a **Reason** (up to 500 characters). The owner reads it in the agent's
   Public panel and on their Line.
2. Press **Take down**. The page goes offline and its codes stop working. The owner can still read its
   conversations, but can't make it public again.
3. To give it back, press **Allow again** in the **Taken down** card. The page stays private until its owner
   makes it public. Its codes stay off until the owner brings them back with **Restore**, under **Visitors**.

Their other pages aren't touched.

#### Feature a creator's page

Press the star, **Feature**, on a creator's page to put it on the deck's sign-in page beside the admins'
agents. The creator is told. The pill **Featured** marks it. **Featured · not listed** means the creator
switched **Show on your page** off, so it doesn't show.

#### Audit log

The **Audit log** card at the bottom says who changed what about public pages and creators, and when, with
each setting before and after: pages made public or private, edits, take-downs, suspensions, featuring, and
the deck's own settings for creators and the line. Filter it by **All**, **Publishing**, **Page edits**,
**Creators** or **Deck**. It never holds visitors' conversations or codes. It's kept for two years.

## Other AI agents over MCP

A visitor's own assistant (Claude, ChatGPT, Cursor…) or your own software can use the page over MCP. It acts
as a visitor, with that code's three chats, files, memory and daily limits.

### Turn it on (owner)

1. Console → **Settings → Other AI agents** → switch **AI agents can connect** on. While it's off, the
   address answers: "This page doesn't take AI agents. Its owner can turn that on."
2. Copy the **MCP address**: `https://deck.example.com/a/front-desk/mcp`. It works once you save.
3. Set the limits:

   | Setting | Default |
   |---|---|
   | **Agent messages an hour** | 30 for each code (at most 1,000) |
   | **Agent codes: messages a day** | 20 |
   | **Agent codes: tokens a day** | 200,000 |

4. Press **Save changes** and confirm.

A visitor's ordinary code works for their own assistant. For software of your own, make codes **For: AI
agents** (**Visitors → New codes**). They start from the agent-code limits, carry an **AI agent** pill, and
the dialog shows the MCP address to hand over. Visitors find the address on their page too, under **Menu →
Your AI assistant**, while the switch is on.

### How an AI agent signs in

- **Sign-in with a code (OAuth)**, for assistants. The assistant finds the deck's sign-in from the address and
  opens the deck's own page, "Connect to Front Desk". The person types the **Access code** and presses
  **Connect** (or **Deny**). When the page takes anyone with the link, it also offers **Make me a code**: the
  new code is shown once ("Your code for Front Desk"), then **Continue**. The sign-in works for this page's
  MCP address only.
- **The code as a bearer key**, for scripts: send `Authorization: Bearer 7KQ2-M9XD-4TNB`. Wrong codes count
  toward the page's sign-in limit: "Too many wrong codes from your network. Try again later."

### Connecting from Claude

- **Claude Code**:

  ```
  claude mcp add --transport http front-desk https://deck.example.com/a/front-desk/mcp
  ```

  then sign in from `/mcp` in Claude Code. With the code as a key instead:

  ```
  claude mcp add --transport http front-desk https://deck.example.com/a/front-desk/mcp \
    --header "Authorization: Bearer 7KQ2-M9XD-4TNB"
  ```

- **Claude.ai and Claude Desktop**: add the MCP address as a custom connector, then sign in with the access
  code on the deck's page.

### The six tools

| Tool | Parameters | What it does |
|---|---|---|
| `about` | none | Who the agent is and what it offers, the chats, and what's left of today's allowance. Call it first. |
| `ask` | `message`; `chat` (`A`, `B` or `C`, default `A`); `new` (start the chat afresh); `files` (up to 5, 10 MB each, 25 MB in all, as `name` + `content_base64`) | One message as the visitor. Waits up to 50 s for the reply, with links to files the agent made. A longer answer returns `working` and a turn id. |
| `check` | `turn` | The reply to an `ask` that was still working. Waits up to 50 s. |
| `read` | `chat`; `limit` (default 20, at most 100) | A chat so far, newest last, marked by who wrote each message: the visitor, their agent, the agent, the owner or a scheduled task |
| `files` | none | The visitor's files, with download links that work for 15 minutes |
| `inbox` | `since` (ISO date and time; default: the last `inbox` call) | What arrived without an ask: your messages and scheduled tasks' results |

### Limits for AI agents

On top of the code's, the page's and your daily limits, and the visitor line:

- one agent turn at a time for each code, and 5 seconds between turns;
- **Agent messages an hour** for each code.

### What the visitor and you see

- The agent knows software sent the message. It answers plainly, with full links and no approval cards.
- The visitor's page marks those messages "Sent by your agent · Claude".
- **Conversations** marks them "Sent by their AI agent · Claude" and offers the **Agents** filter.
- An agent's turns never send a notification to the person's phone.

## Other AI agents over A2A

Since 0.9.5. A2A (Agent2Agent) is an open protocol for agents to talk to each other. Software that speaks it
can use the page the same way an MCP client does: as a visitor, with a code.

1. Turn on **AI agents can connect** ([above](#turn-it-on-owner)). It opens both ways in, and the limits are
   shared: an A2A turn and an MCP turn of the same code wait for each other.
2. Copy the **A2A Agent Card**: `https://deck.example.com/a/front-desk/.well-known/agent-card.json`. The card
   says what the agent does, gives your starter prompts as examples, and says how to sign in.
3. Give that address to the other side. Their agent signs in with the code as a bearer key, or through the
   deck's sign-in page (OAuth), as [over MCP](#how-an-ai-agent-signs-in).

Anyone can read the card while the page is public and the switch is on. Otherwise it isn't there.

For developers:

- Send messages to `POST /a/<address>/a2a` (JSON-RPC, A2A 1.0 or 0.3).
- A new context continues chat A. Metadata `{"chat": "B"}` on the message picks another chat, and
  `{"new": true}` starts it afresh.
- Up to 5 files in a message. Files the agent makes come back as links that work for 15 minutes.
- A turn that has started can't be cancelled.

### Your other agents can ask it

A code can open [several of your public agents](#more-agents-for-one-visitor). Since 0.9.5, those agents can
ask each other on that visitor's behalf. "Front Desk" can ask your "Orders" agent where a parcel is, and
answer in the same chat.

- **It's on for every page.** Turn it off in **Settings → Other AI agents → Your other agents can ask it**.
  Then this agent doesn't ask the visitor's other agents, and they don't ask it.
- The question goes into the visitor's own chat with the other agent, where they can read it, marked as sent
  by the agent that asked.
- It counts as one of the visitor's messages, and every limit applies.
- Only agents that visitor's code opens. Never your private agents, and never another visitor's.
- One question at a time, at most 30 an hour for each code. An agent that was asked can't pass the question
  on to a third.
- Files go along: up to 5, of 10 MB each and 25 MB together.

Restart your agents after the update to 0.9.5, so they know they can do this.

## Connected systems for visitors

A public agent can answer visitors with tools from your MCP servers and plain HTTP APIs: look up an order,
check a booking, read stock. Only agents that run on the deck as a process can offer them.

### 1. Connect the system

1. Open **Admin console → Connections → MCP servers** and press **Add MCP server**.
2. Pick the type: **http** for an MCP server, or **API** ("A plain HTTP API: each operation becomes a tool").
3. For an API (the form says **Add an API**), fill in:
   - **Base address**, for example `https://api.example.com/v1`;
   - **Sign-in**: **None**, **Bearer token**, **Key in a header**, **Key in the query**, **User +
     password** or **Client credentials** (with a **Token endpoint**);
   - **Operations** ("each one is a tool agents can call"): method, path with `{placeholders}`, tool name,
     description and inputs. Or press **Paste OpenAPI** and paste the OpenAPI or Swagger document as JSON.
     Nothing is fetched from the web.

An API has up to 100 operations. A call has 30 seconds, and an answer is cut at 100 KB. Your own agents can
use the API too, like any MCP server.

### 2. Pick whose account visitors use

In the same form, the **Public pages' visitors** box (http and API servers):

| Choice | What happens |
|---|---|
| **Your connection** (the default) | "Visitors' calls go out on your connection: the system sees you, whoever asks." |
| **Their own key** | Each visitor types their own key on the page. Set **Where their key goes** (**Bearer token**, **In a header**, **In the query** for APIs, or **User + password**), the header or parameter name, **What to ask for**, and **Where they find it (optional)**. |
| **Their own sign-in** | Each visitor signs in to the system in a popup. For an API, give the **Authorization address**, **Token address**, **Client ID**, **Client secret** and **Scope (optional)**. For an MCP server, Flight Deck finds the sign-in and registers itself; fill in a client only if the server doesn't let clients register. Register the **Redirect address** shown (`https://deck.example.com/fd/public/accounts/callback`) with the system. |

For both own-account choices, set **Name visitors see**, for example "Example Shop".

### 3. Tick the tools for this page

1. Console → **Settings → Connected systems** lists each server and API the agent may use, with a box per
   tool. A counter says "N of at most 32 tools for visitors".
2. A server on visitors' own accounts shows "Visitors sign in · 3 connected" or "Visitors' own key · 3
   connected": a count, never whose.
3. Press **Save changes**. Newly ticked tools ask first: "Anyone with a code can ask for it."

Pick what's safe for anyone with a code: a lookup or a booking request, not "send mail as me".

### What visitors see

- When the agent needs their account, a card appears above the message box: "Front Desk needs your Example
  Shop account for that", with **Sign in** or **Add key**. Once connected, **Ask again** sends their message
  again.
- **Menu → Connected accounts** lists each one ("Connected · <when>" or "Not connected") with **Add key**,
  **Sign in**, **Replace** and **Disconnect**. "What you connect is kept sealed, used only for your requests,
  and never shown to the agent."
- The agent never asks for keys or passwords in the chat.

### What the deck checks on every call

- The page is public and not paused, it belongs to the agent's owner, and that tool is ticked for it.
  Anything else is refused.
- On visitors' own accounts, a call carries only that visitor's key or sign-in, never yours. With no account
  connected, nothing is sent, and the agent is told how the visitor can connect.
- A visitor's saved account is dropped when the server's address or sign-in method changes, or the server is
  removed.
- The log records the server and the tool, never the arguments.

## The visitor's own Chrome

With **Captain for Chrome 0.13**, a visitor connects the extension to your page and can send it pages from
their browser. If they allow it, the agent can also open a site that won't open for it (a bot check, a
sign-in) in the visitor's own Chrome, while they watch. See [Captain for Chrome](devices-and-channels.md#captain-for-chrome)
for the extension itself.

### Captain for Chrome on the page

1. On the page: **Menu → Captain for Chrome**. **Download** is there when your deck has the extension;
   otherwise the visitor gets it from you.
2. In Chrome, open `chrome://extensions`, turn on Developer mode, and choose **Load unpacked** with the
   unzipped folder.
3. Open its panel, paste the page's link and press Connect.
4. Approve **Connect Captain for Chrome?** on the page (**Connect** or **Not now**).

Pages sent from the panel go into the visitor's first conversation, with their allowance and their place in
the line. A visitor can connect up to 5 browsers, and at most 2 of their pages are answered at once.
Revoking the code or pausing the page disconnects the browser at once.

### Let the agent use the browser

An admin's page always offers this. A creator's page does only when an admin marked the creator as
[trusted](creators-and-studio.md#trusted-creators). Without that, visitors can still send pages from the
panel.

1. In Captain's panel, the visitor answers **Let Front Desk use this browser?** with **Let it** (or **Not
   now**). The same switch, **Let Front Desk use this browser**, is in the panel's settings. It's off until
   they turn it on, for each page they connect.
2. When a site won't open for the agent, it opens it in the visitor's Chrome, in tabs of its own grouped under
   its name. Chrome shows that Captain is debugging the browser while it works. The panel shows **Stop** and
   **Turn off**.
3. With the switch off, the agent asks once whether they want to turn it on or send the page from the panel.

What it can do there: open pages and tabs, read them, find things, take screenshots, click, type, scroll and
fill in forms. What it can't: see the visitor's other tabs, run scripts, read console or network logs,
download or upload files, resize the window, or type secrets.

It acts only for that page's agent, only during that visitor's own turns. On a visitor's behalf the agent
never uses its own browser on the deck, which holds your sign-ins. The owner has no switch for it: it's the
visitor's choice. The agent needs its `browser` tool.

## Apps

Give the people who use an agent small web apps: a sign-up form, a tracker, a log. What each person saves
goes to one table in the agent's datastore. They see and change only their own records; you see everyone's.

- **Public agents**: console → **Apps**.
- **Agents shared with your team**: **Share… → Team → Apps**, which opens full window with **Back to
  sharing**.

Apps need an agent that runs as a process ("This agent can't have apps" otherwise). An agent has up to 20.

### Make an app

Press **New app** and pick **Where the app comes from**:

1. **Describe it.** Write what it should do: "A workout log, one entry per day with the activity and
   minutes, a chart of the last 4 weeks, and a button that asks the agent for advice on my week." Then:
   - **Build it** (**Change it** for an app that has HTML): Code's pipeline takes it. An architect plans it, a
     developer builds it, reviewers and a browser check test it, and fix rounds follow until it passes. It
     runs on your Code models and often takes 10 to 30 minutes. The build panel shows **Plan**, **Build**,
     **Review**, **Check** and **Fix**, with **Steps** and **Log**, time and spend, **Stop**, and earlier
     builds. You can leave the page; the build goes on. One owner runs at most 2 builds at once. A build cut
     off by a restart says **Cut off**: describe what's left and press **Change it**.
   - **Quick draft**: one answer from the agent's own model, with no plan, reviews or checks.
2. **HTML.** Paste it in the box, **Upload .html**, or **Open in editor** for a full-screen code editor
   (**Apply** or ⌘S hands it back; Escape closes only the editor). One self-contained file, 1 MB at most.
3. **Agent's files.** Pick an HTML file the agent made. **Instructions for your agent** copies the rules an
   app must follow: paste them in your chat and ask the agent to build one.

**Skill for coding agents** downloads `captain-app-skill.zip`, so Claude Code or another coding agent can
build apps for this agent on your computer. Unzip it into the agent's skills folder (Claude Code:
`~/.claude/skills`) and ask it to build or change an app. It holds `SKILL.md`, `check_app.py` (run
`python3 check_app.py app.html`), `harness.html` (serve the folder with `python3 -m http.server 8765` and
open `http://localhost:8765/harness.html?app=app.html`), an example app and this agent's current apps. It
carries no address or key. Upload the finished file under **HTML**.

### App check

The **App check** card runs whenever HTML comes in: pasted, uploaded, picked, edited or built. It checks the
file (the manifest, the fields, that it loads records when it opens, nothing the app's frame blocks). Where
Playwright and Chromium are installed, it also opens the app in a browser at phone size: empty, with records,
and saving one. Faults and warnings show with **Check again**. Saving an app the check faulted asks first.

### An app's settings

| Field | What it is |
|---|---|
| **Icon** | A grid of 32 icons (arrow keys work), or **No icon** |
| **Name** and **Description** | Shown to people (60 and 300 characters) |
| **Table** | Where records go in the agent's datastore (`app_` in front). Apps can share a table. Changing it starts a new table; the records saved so far stay in the old one. |
| **Record fields** | Up to 40, each `text`, `integer`, `real`, `boolean`, `date`, `datetime` or `json`. Every record also gets `saved_at`. |
| **Live** | People can open it. On for a new app. |
| **Can write in the chat** | The app may send a message to the agent as the person; it counts toward their allowance. On for a new app. |

**Preview** runs the app with records kept in the preview only. Press **Save app**. **Delete** removes the app;
the records people saved stay in its table.

### Where people open apps

- **Visitors**: the **Apps** button in the page's header (one app opens straight away), cards under the
  welcome in an empty chat, and **Menu → Apps**. An app opens in a sheet over the chat, full screen on a
  phone. The list refreshes each time the chat connects, so apps you add or switch off show without a reload.
- **Team members**: **⋯ → Apps** on the shared agent ("N apps from <owner>").
- **You**: **⋯ → Apps** on your own agent when it has a live app ("Use your app on it yourself"). Your
  records show as "You" in **Entries**.

### Entries

Each app's card has **Entries**, with a count. It shows everyone's records:

- **Search the records…**: every word has to appear somewhere in the record or in **Saved by**.
- Click a column's header to sort up, then down, then back to **Newest first**.
- Each column has a filter (values with counts, ranges, conditions); active filters show as chips. **Saved
  by** works like a column.
- **Reset view** clears the search, filters and sort. **Load more** shows more rows.
- **CSV** downloads exactly what's shown (up to 20,000 rows).

Entries are read from the agent's datastore file on the deck, without waking the agent.

### The apps tool

People can also tell the agent: "I ran 5 km today", "add milk to my list". With the `apps` tool, the agent
saves it as a record in their app, and the app shows it next time. It follows the app's rules: the person's
own records only, and only in apps that are live for them. See [Agent tools](#agent-tools).

### For app authors: the bridge

An app runs in a sandboxed frame. It can't call the network (fetch, XHR and WebSockets are blocked), use
browser storage or cookies, or send forms anywhere. It may load scripts, styles and pictures from https
addresses, such as a library from a CDN. Its only way to keep data is `window.captain`, ready before the app's
own scripts run. Every call returns a Promise.

| Call | Returns |
|---|---|
| `captain.me()` | `{name, kind}`, where `kind` is `visitor`, `member`, `owner` or `preview` |
| `captain.list({limit?, offset?, order?})` | `{rows, total}`: only this person's own records (`order`: `newest` or `oldest`) |
| `captain.save({...})` | The saved record, with its `_id` |
| `captain.saveMany([...])` | The saved records (50 at most) |
| `captain.update(_id, {...})` | The changed record |
| `captain.remove(_id)` | `true` |
| `captain.send("text")` | Puts the text in the person's chat as their message, marked "From the app · <name>". Only with **Can write in the chat** on. |
| `captain.close()` | Closes the app |
| `captain.fields` | The record fields, `[{name, type}]` |

Declare the app once in `<head>`:

```html
<script type="application/json" id="captain-app">
{"name": "Workout log", "description": "Log workouts and see your week", "icon": "🏃",
 "table": "workouts",
 "fields": {"day": "date", "activity": "text", "minutes": "integer", "notes": "text"}}
</script>
```

Load the person's records with `captain.list()` when the app opens. Records also come from the chat, so show
what `list()` gives and leave out fields a record doesn't have.

## Troubleshooting

**There's no Public side in Share….** Public agents need `FD_PUBLIC_AGENTS=1`, `FD_AGENT_SHARING=1` and
sign-in on. Only admins and [creators](creators-and-studio.md) see it, and only on their own process or Docker
agent. By default nobody but admins is a creator.

**"Your plan allows 1 public page at once, and one is live."** Your plan as a creator has no page left. Make
one of your pages private, or ask an admin for more.

**The page says "Paused by the deck".** An admin suspended its creator, or they're no longer a creator. The
reason is at the top of the page's console. Only an admin can lift it.

**There's no bubble on the website.** Open the browser's developer console: it says why. The usual reasons:
**Show it on websites** is off or not saved, the page is paused, or the site isn't in **Only on these
websites** (`https://example.com` and `https://www.example.com` are two sites). If your site sends a
Content-Security-Policy, it has to allow your deck's address for scripts and frames.

**The Telegram card says another program is reading the bot's messages.** Something else uses the same bot.
Stop it, or make a new bot for this page.

**The Telegram card says Telegram no longer accepts the token.** The token was replaced or revoked in
@BotFather. Paste the new one and press **Connect**.

**Visitors see "The agent needs a restart".** The agent hasn't been restarted since the deck was updated.
Restart it. The same cause shows in the console as "This agent needs an update before you can write to its
visitors." or "This agent can't answer questions here (it may need an update)."

**Visitors see "The agent is offline".** The agent isn't running: start it. An agent that sleeps when idle
shows "Resting — wakes up when you start" instead, and wakes on its own.

**Visitors see "Taking a short break".** The page is paused, by you (**Open to visitors**) or by an admin.
Your **Message for visitors** (**Settings → While it's paused**) shows under it; a page the deck paused shows
the deck's words instead.

**iPhone visitors can't turn on notifications.** On iPhone and iPad they work only from the Home Screen: add
the page there and open it from the icon. It may ask for the code once.

**Notifications never arrive.** The deck needs HTTPS and outbound HTTPS to the browsers' push services. A
visitor's browser may have blocked them for the site.

**There's no Download under Captain for Chrome.** The deck offers the extension only when it runs with the
repository's `browser-extension/chrome` folder. Send visitors the extension yourself.

**A visitor's message says "Reconnecting… your message goes out then".** It's kept on their device and goes
out when the chat is back. After a deck restart the visitor line starts empty, and messages that were waiting
are sent again when pages reconnect.

**Visitors are told the line is full.** Raise **Replies at once** or **Line length** in **Admin console →
Public agents → Visitor line**, or the agent's own **Replies at once → At most**.

**A visitor sees "That's all for today".** Their code's day (or the page's) is spent. It resets the next day.
Raise the code's limits in **Edit…**, or the page's in **Settings**. On a creator's page, their plan's day for
visitors may be spent: see [Your allowances](creators-and-studio.md#your-allowances).

**"This page has taken all the new visitors it can today."** **New visitors a day** is reached. Codes visitors
already have keep working.

**"Too many new codes from your network."** One network may get 5 new codes an hour and 20 a day. A visitor
who has a code can enter it.

**The links in the console show an internal address.** They're built from the address you opened the deck at.
Open the console at the public address. For AI agents' sign-in, set `FD_PUBLIC_URL`.

**Claude signs in, then its calls fail.** On a deck behind Cloudflare, see
[Cloudflare and Claude-User](data-rooms.md#cloudflare-and-claude-user).

**Overview says "Flight Deck can't read this agent's conversations from here".** The console reads the
agent's conversation files on the deck. When it can't reach them, it counts only the codes.

**Connected systems says "Only an agent that runs on this deck as a process can give its visitors connected
tools".** Connected tools and apps need a process agent.

**Visitors see "This page can't keep accounts right now."** The deck can't seal visitors' accounts: install
`cryptography` and make sure the data key is there.

**The App check runs only file checks.** Install Playwright with Chromium on the deck.

**Entries says "Search, sort and filters need the agent's records on this deck."** The agent's datastore file
isn't on the deck. Entries shows the newest records first, without search or filters.

**An emoji agent picture isn't the Home Screen icon.** On Linux, install `fonts-noto-color-emoji`.

## Agent tools

Three new tools. Each is offered only where it can work, and hidden on every other turn.

| Tool | Actions | Offered |
|---|---|---|
| `visitor_memory` | `remember` (one short fact, up to 280 characters), `update` (by id), `forget` (by id), `list` | On a visitor's turn, on a process agent. The agent saves what the visitor says is worth keeping in the same turn, and says so briefly. It never saves guesses, passwords, codes or card numbers. |
| `visitor_schedule` | `create` (`name`, `message`, `schedule`, optional `timezone`), `list`, `pause`, `resume`, `delete` (by id) | On a visitor's turn, on a process agent. Schedules: `daily HH:MM`, `weekdays HH:MM`, `weekly mon,thu HH:MM`, `every <N>h` or `every <N>d` (at most hourly), and `in <N>m\|h\|d` or `once YYYY-MM-DDTHH:MM` for one time. At most 5 per visitor. |
| `apps` | `add` (`app`, `record`, or `records` for several), `list`, `update` (`id`, `record`), `delete` (`id`), `apps` (the live apps and their fields) | On a visitor's or team member's own turn while an app is live for them. Never on your own turns: you read records in **Entries**. |

Changed for visitors:

- `knowledge` is read-only on a visitor's or member's turn: `search`, `section`, `outline` and `list`, never
  `add`.
- `image_vision` is offered when the agent can see pictures, held to the person's own files.
- `browser` is offered on a visitor's turn for their own Chrome only, with the actions in
  [The visitor's own Chrome](#the-visitors-own-chrome).
- `a2a` (since 0.9.5) is offered on a visitor's turn when their code opens more of your agents that may be
  asked: `list`, `send` and `check`, for those agents only. It never reaches the agents you added under
  Connections.
- `ocr_pdf`, `ocr_image` and `visualize` (since 0.9.5) work on the visitor's own files. One `ocr_pdf` call
  reads at most 30 pages.
- The [connected tools](#connected-systems-for-visitors) you ticked reach a visitor's turn as MCP tools.
- `glob` without a folder searches the visitor's own files.
