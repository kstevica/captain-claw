# Creators and Studio — let other people make public agents

[← README](../../README.md) · [All guides](README.md)

New in 0.9.5. A [public agent](public-agents.md) has a page of its own for people with no account on the
deck. Until now only a deck admin could make one. Now an admin can let other people on the deck make them
too. Those people are called **creators**. They work in **Studio**, a simple home with their agents, their
pages and what they used today.

It's off by default. The first half of this guide is for the admin who turns it on and looks after creators.
The second half is for the creator.

**On this page:** For the admin: [Before you start](#before-you-start) · [Turn creators on](#turn-creators-on) · [Who becomes a creator](#who-becomes-a-creator) · [Plan limits](#plan-limits) · [Caps for the whole deck](#caps-for-the-whole-deck) · [Addresses kept for the deck](#addresses-kept-for-the-deck) · [Terms for creators](#terms-for-creators) · [How long conversations are kept](#how-long-conversations-are-kept) · [Looking after creators](#looking-after-creators) · [Open sign-up](#open-sign-up). For the creator: [Studio](#studio) · [New public agent](#new-public-agent) · [Your own model and key](#your-own-model-and-key) · [Your page](#your-page) · [Training](#training) · [Your visitors' data](#your-visitors-data) · [Your allowances](#your-allowances). [Troubleshooting](#troubleshooting)

## Before you start

Creators need a deck where public agents already work: `FD_PUBLIC_AGENTS=1`, `FD_AGENT_SHARING=1`, sign-in
on, and HTTPS at a public address. See [Before you start](public-agents.md#before-you-start-operator) in the
Public agents guide. Without them, the **Creators** settings don't show.

If a proxy in front of the deck lists its paths, let `/u/…`, `/studio` and `/verify` through as well.

## Turn creators on

1. Open **Admin console → Settings** and find the **Creators** card.
2. Pick who may make agents public:

   | Choice | Who |
   |---|---|
   | **Admins only** (the default) | Nobody but admins |
   | **Everyone** | Every person with an account on the deck |
   | **Selected users** | The people you mark as creators |

3. Before you invite anybody, look at the [plan limits](#plan-limits), the
   [caps for the whole deck](#caps-for-the-whole-deck) and the [terms](#terms-for-creators). They decide what
   creators can spend on your models.

Three more switches in the same card, all off by default:

| Switch | What it does when on |
|---|---|
| **New users are creators** | Marks accounts made from now on (added, invited, signed up or approved) as creators. It counts under **Selected users**. |
| **Creators may open the full Captain** | Studio gets an **Open full Captain** button that leads to the deck's usual layout, with a way back. While it's off, the deck refuses a creator everything outside Studio. |
| **Creators may show their pages in search engines** | A creator can turn on **Let search engines find it** for a page. See [In search engines](public-agents.md#in-search-engines). |

A creator who isn't an admin works in Studio. Admins keep the usual layout and make public agents as before.

## Who becomes a creator

Under **Selected users**, you mark people one by one:

- **Admin console → Users**: open the person and tick **Creator**.
- **The waitlist**: tick **Make them a creator** when you approve someone. It starts ticked under **Selected
  users**.
- **New users are creators** marks everyone who joins from then on.

If you take the mark away, or go back to **Admins only**, the person keeps their pages, but the deck pauses
them. Visitors see that the agent is taking a break. The owner can still read the conversations. When they're
a creator again, their pages open again by themselves.

### Trusted creators

Two things on a public page reach into a visitor's own things, so creators don't get them by default:

- the agent working in the [visitor's own Chrome](public-agents.md#let-the-agent-use-the-browser);
- links in apps and HTML files that open windows outside their locked-down frame.

To allow them for one person, tick **Trusted creator** on **Users**, or switch **Trusted** on in **Admin
console → Creators**. Turning it off works at once. Admins are always trusted.

## Plan limits

Each person's plan says how much they can do. You change the numbers in **Admin console → Usage & limits →
Plan limits**, and a person's own numbers on **Users**. These are what a new deck starts with:

| Limit | Free | Premium | Enterprise | What it covers |
|---|---|---|---|---|
| **Public pages** | 1 | 5 | 50 | Pages that are public at the same time. 0 = none. |
| **Visitor replies at once** | 2 | 6 | 20 | Replies to visitors running at once, on all of a creator's pages together |
| **Visitor messages a day** | 200 | 2,000 | No limit | All of a creator's visitors together |
| **Visitor AI tokens a day** | 1 million | 10 million | No limit | All of a creator's visitors together |
| **Training AI tokens a day** | 2 million | 10 million | No limit | Teaching agents: exams, practice, reading documents, drafting lessons |
| **Agents** | 2 | 20 | 100 | Agents a person has, public or not |

In every row but **Public pages** and **Agents**, 0 means no limit. Days start at midnight UTC.

- **Visitors don't spend the creator's own allowance.** They have the two visitor rows to themselves, so a
  busy page never locks its creator out of their own chat.
- **Training is separate too.** It applies to everyone on the deck who isn't an admin, not only to creators.
- **Admins aren't held to plans.** For their pages, use the page's own daily limit, and **Most for one
  admin's agents** in the [visitor line](public-agents.md#the-visitor-line).
- When the visitors' day is spent, visitors read that the agent reached its limit for today, and the creator
  gets a note on their Line, once a day.

**Own keys.** **Let users bring their own API keys** on **Usage & limits** is on unless you turn it off. While
it's on, an agent that runs on its creator's own key isn't held to these daily limits: their provider bills
them, and the deck pays nothing for it. **Public pages** and **Visitor replies at once** still hold.

## Caps for the whole deck

Plans limit each creator. These four limit all creators together, so many small accounts can't add up to a
large bill. They're in **Settings → Creators**, each with today's number beside it. Empty or 0 means no cap,
which is the default.

| Cap | When it's reached |
|---|---|
| **Creators' visitors, AI tokens a day** | Creators' pages tell visitors they're busy until midnight UTC |
| **Creators' own AI tokens a day** | Creators' own chats and scheduled tasks wait until midnight UTC. Their public pages keep answering. |
| **Creators' training, AI tokens a day** | Exams, practice and reading documents wait until midnight UTC. Chats and pages go on. |
| **Creators' agents on the deck** | A creator can't make another agent until one is removed. Admins still can. |

You get an item on your Line that needs you when a cap is reached. Admins' own use and agents never count. For
the three token caps, neither does what runs on a creator's own key.

If you open the deck to people you don't know, set at least the first two.

## Addresses kept for the deck

A creator can't give a page an address that passes for the deck. Refused always:

- these words, as any part of the address: `admin`, `admins`, `administrator`, `official`, `support`,
  `login`, `logon`, `signin`, `password`, `passwords`, `billing`, `security`, `verify`, `verification`,
  `staff`, `moderator`, `captain`;
- the deck's own name;
- these as the whole address: `help`, `account`, `accounts`, `team`, `system`, `root`, `deck`,
  `flight-deck`, `owner`, `operator`, `mod`.

Add your own under **Addresses kept for the deck**, separated by commas: your company's name, your products.
Up to 200. The same rules hold for a creator's own page (`/u/…`). Admins' pages aren't held to them.

## Terms for creators

Creators read and accept your terms before their first page goes public. The deck comes with a default text.
Read it, and change it to fit your rules, in **Settings → Creators → Terms for creators** (up to 20,000
characters).

- **Save as a new version** asks every creator to accept the new text before they next make a page public.
  Pages that are already public stay up.
- **Use the default** goes back to the deck's own text, also as a new version.
- **Admin console → Creators** shows which version each creator accepted.
- Admins never have to accept them.

## How long conversations are kept

**Delete visitors' conversations after**, in **Settings → Creators**: **Never** (the default), **30 days**,
**90 days** or **1 year** after the last message.

- It covers every public page on the deck, admins' pages too.
- A creator can pick a shorter time for their own pages, never a longer one.
- Only conversations go. Files, tables and memory notes stay until the visitor or the owner deletes them.
- The deck checks every 6 hours. An agent that isn't running is cleaned up in a later round.

Visitors can also remove everything themselves, any time: see
[Delete my data](public-agents.md#delete-my-data).

## Looking after creators

**Admin console → Creators** lists the people who make public agents.

- **At the top**: creators, live pages, visitors today and their tokens, replies running now, and seven days
  of spend, with the part their visitors cost.
- **How creators get on**: how far new creators get, from joining to their first visitor, and how long it
  takes them.
- **The list**: each creator's public pages out of their plan's number, visitors, tokens, spend and terms.
  Filter it by **All**, **Live**, **Reported** or **Suspended**.
- **For one creator**: **Trusted**, **Suspend…**, **Pages** (their pages, on **Public agents**) and
  **History** (what they and admins changed).

### Suspend a creator

1. Press **Suspend…** and write a **Reason** (up to 500 characters). They read it in Studio and on their Line.
2. All their public pages pause at once. They can't make a page public or make new codes. They can still sign
   in and read their pages and conversations.
3. **Lift suspension…** opens their pages again.

An admin can't be suspended.

### Pages, reports and the audit log

These are on **Admin console → Public agents**, and the Public agents guide has them:

- [Reports](public-agents.md#reports) from visitors;
- [Take a page down](public-agents.md#take-a-page-down), and allow it again;
- [Feature a creator's page](public-agents.md#feature-a-creators-page) on the deck's sign-in page;
- [Audit log](public-agents.md#audit-log): who changed what, kept for two years.

## Open sign-up

By default nobody can make their own account: you add or invite people, or they apply on the waitlist. Since
0.9.5 you can open sign-up from the console, with limits.

1. Open **Admin console → Settings** and find the **Sign-up** card.
2. Set the limits first:

   | Setting | Default | What it does |
   |---|---|---|
   | **New accounts a day** | 100 | Accounts people make themselves in a UTC day, with emails still waiting to be confirmed. When it's reached, sign-up asks people to come back tomorrow, and you get an item that needs you. Empty or 0: no limit. |
   | **Refuse throwaway addresses** | On | Turns away addresses at well-known throwaway-mail services |
   | **Also refuse these domains** | Empty | Your own list, separated by commas. Subdomains are refused too. |
   | **Confirm the email first** | **Off** | **From my Gmail** or **From my Outlook**: the account opens only from a link sent to the address, good for 24 hours. The link goes out from your own connected account. |

3. Switch **Anyone can sign up** on and confirm. It takes effect at once, with no restart.

Good to know:

- One internet address may try 5 times an hour and 20 a day, and the wider network around it 20 an hour and
  60 a day.
- Accounts you add or invite don't count toward **New accounts a day**.
- The waitlist isn't used while sign-up is open.
- If the admin whose mailbox sends the links is no longer an admin, accounts open without a link again. The
  card says so. Choose again to send from yours.
- `FD_REGISTRATION_OPEN=1` still opens sign-up, until you choose in the console. `FD_REGISTRATION_DISABLED=1`
  keeps it closed, whatever the console says.

To let people sign up and publish straight away, also set creators to **Everyone**, or keep **Selected users**
and turn on **New users are creators**. Set the [caps for the whole deck](#caps-for-the-whole-deck) before you
do.

## Studio

The rest of this guide is for creators.

When you sign in, you land in Studio, at `https://deck.example.com/studio`.

**Along the top**: the bell, your **Inbox** (what your agents and the deck did or need from you), and your
account menu with **Profile**, **Connections**, **Visitors' data**, **Your keys**, the theme and **Sign out**.
If your admin allows it, there's also **Open full Captain**.

**Below that, your day**: **Public pages**, **Replies at once**, **Visitors today**, **Visitors cost today**,
**Spend today** and **Training today**, against what your plan gives you.

**On the left**: **New public agent**, your own [page](#your-page), and your agents. Each says how its page
stands: public, private, paused, paused by the deck, or taken down.

Pick an agent and you get three views:

| View | What it's for |
|---|---|
| **Public page** | The page's own console: conversations, codes, look, apps and settings. It's the same one admins use; see [The Public console](public-agents.md#the-public-console). |
| **Chat** | Talk to the agent yourself |
| **Training** | Its documents, lessons, practice and exams ([below](#training)) |

The agent's **⋯** menu has **Name**, **Picture**, **Training**, **Instructions & insights**, **Lessons to
approve** and **Model & key**. When you rename an agent, its page's name follows, unless you gave the page a
name of its own.

## New public agent

Press **New public agent**. Five steps, and you can go back at any point.

1. **Template.** Pick one of the **Featured** ones, or search them all. A template brings the tools and a way
   of working. Or choose **Describe it**: write **What it's for** ("Answers questions about our opening hours,
   prices and orders. Friendly and short. Anything about a refund comes to us."), add documents if you have
   them, and press **Draft it**. The next steps open filled in, for you to check. A draft uses a little of
   your [training allowance](#your-allowances).
2. **Page.** **Name**, **Picture** (an emoji, or **Upload** your own), **Welcome** (what visitors read before
   they ask) and up to four **Starter prompts** they can tap.
3. **Model.** Pick one of the models your deck offers. The one the template suggests is marked. Or turn on
   [Its own model and key](#your-own-model-and-key).
4. **Documents.** What it should know: PDF, Word, Excel, PowerPoint, text, Markdown, CSV or HTML, up to 100
   files of 25 MB each. **Skip for now** is fine; you can add them later under **Training**.
5. **Publish.**
   - **Address**: the end of the link, for example `front-desk`. Leave it empty for one made from the name.
     Some words are [kept for the deck](#addresses-kept-for-the-deck).
   - **Who can come in**: **Anyone with the link** (already picked) or **Only people with a code**.
   - Press **Publish**. The first time, you read the deck's terms and press **Accept and publish**. **Not
     now** leaves the agent private.

You get the link, a QR code and **Open the page**. If you added documents, **Next: its documents** shows what
the agent took from them, and you check it before it's taught.

Then look at **Public page → Settings → Daily limits for the whole page**, so one busy day on this page can't
use up what your plan gives all your visitors. For codes, the look of the page, a
[chat bubble on your website](public-agents.md#on-your-website) and
[Telegram](public-agents.md#on-telegram), see the [Public agents guide](public-agents.md).

If your plan's pages are all in use, or you're suspended, the last button is **Make the agent**: the agent is
made and stays private. If publishing fails, the agent is there already. Press **Try again**, or **Keep it
private**.

## Your own model and key

An agent can run on your own account with an AI provider, in place of the deck's models. Your provider bills
you for it.

**One agent**: turn on **Its own model and key** in the **Model** step, or later open **⋯ → Model & key**. Give
the **Provider**, the **Model** as the provider writes it, and your **API key**. **Endpoint** is optional: leave
it empty for the provider's own address. A server of your own, such as Ollama, may not need a key. The agent
restarts to change over.

**All your agents**: account menu → **Your keys**.

The key is sealed on the deck and never shown again. As long as your admin allows own keys (they do unless
they turned it off):

- that agent's visitors, chats and training don't count against your plan's daily allowances;
- each code's own limits and the page's daily limits still hold, so set them: they protect your bill;
- your plan's number of public pages and replies at once still holds.

## Your page

One link for all your public agents: `https://deck.example.com/u/example-studio`. Off until you make it.

1. In Studio, press **Make your page**.
2. Fill in the **Address**, your **Name** (up to 60 characters), **About you** (one line, up to 160) and a
   **Picture**: an emoji, an upload, or your initials.
3. Press **Make my page**. You get the link and a QR code.

What visitors see:

- your name, picture and line, then your agents that are public and open;
- a button on each: **Start a conversation**, or **Enter your code** when it needs one;
- **Continue**, once they've signed in to one of your agents on that device: the same code takes them to your
  others, as the same visitor.

An agent shows there while **Show on your page** is on, in its **Settings → Who can come in**. It's on for new
pages. Your name also stands on each agent's own page: "Made by" you, with a link to your page.

**Changing the address.** You can do it 3 times in 30 days. The old one stays yours for 30 days and leads to
the new one. If you empty the address, your page goes away.

The deck's own sign-in page doesn't list creators' agents. An admin can feature one of yours there; you're
told when they do.

## Training

Training is where an agent learns its job. It's the same as [Onboarding](flight-deck.md#onboarding) elsewhere
in Captain, with **Overview**, **Lessons**, **Practice**, **Materials** and **Exams**.

- **Materials → Add documents** gives it more to work from: up to 100 documents.
- **Practice**: give it a real task, correct what it got wrong, and the correction becomes a lesson.
- **Exams** ask it questions from its documents and grade the answers. In Studio, a loop runs up to 10 exams
  of 20 questions each, and can teach the agent what it got wrong between them.
- **Lessons to approve**, in the **⋯** menu, are things it noticed in its chats. They count only once you
  approve them.

All of it spends your training allowance (**Training today**), not your chat allowance. When it's used up,
training waits until midnight UTC, and you continue from there. Your chats and your pages aren't affected.

Everything you teach an agent can come up in an answer to a visitor. Give it only what a visitor may read.

## Your visitors' data

Account menu → **Visitors' data**:

- **Delete visitors' conversations after**: **Never**, **30 days**, **90 days** or **1 year**. If the deck
  deletes them sooner, the deck's time holds.
- **Terms for creators**, with **Read**, shows what you accepted.

You can read your visitors' conversations, and every page tells them so. They can delete everything of theirs
from the page's menu, and you get a note in your Inbox when someone does. They can also report an agent to
the deck's admins.

## Your allowances

| | What counts | When it's used up |
|---|---|---|
| **Your own day** | Your chats with your agents, and their scheduled tasks | They wait until midnight UTC. Your pages keep answering. |
| **Your visitors' day** | Everything visitors of all your pages use | Visitors read that the agent reached its limit for today. Your own chats go on. |
| **Training** | Reading documents, exams, practice, drafting | Training waits until midnight UTC. Everything else goes on. |

An admin may also have set a cap for all creators together. Then your pages can say they're busy today, or
your chats can wait, before your own numbers are used up. Studio says so.

To get more, ask an admin for a bigger plan, or run the agent on
[your own key](#your-own-model-and-key).

## Troubleshooting

**There's no Creators card in Settings.** Public agents are off on the deck, or sign-in is off. See
[Before you start](#before-you-start).

**Someone is marked as a creator but can't publish.** Look at **Settings → Creators**: under **Admins only**,
the mark does nothing. They may also be suspended, or have no **Public pages** left on their plan.

**"That address is kept for the deck. Pick another one."** The address holds one of the
[words kept for the deck](#addresses-kept-for-the-deck), or the deck's name.

**My page says "Paused by the deck".** You were suspended, or you're not a creator any more. The reason is at
the top of the page's console and in your Inbox. Only an admin can lift it.

**An admin took my page down.** The reason is in the agent's **Public page** and in your Inbox. You can still
read its conversations. When an admin allows it again, you can make it public. Its codes stay off until you
bring them back with **Restore**, under **Visitors**.

**Visitors read that the agent is busy today.** All creators' visitors together reached the deck's cap. It
starts over at midnight UTC. An admin can raise **Creators' visitors, AI tokens a day**.

**A page of the deck says "Studio doesn't open this".** It's outside Studio, and your admin hasn't let creators
open the full Captain.

**The confirmation link doesn't work.** It's good for 24 hours and works once. Sign up again to get a new one;
the old one stops working.
