# 17 · Connecting your accounts: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

Two takes, joined by Google's own sign-in:
- **Part A** (`scenes/17-connecting-accounts.cjs`): up to **Connect Google**.
- **The insert:** Google's consent screen. You record it yourself while connecting the demo account, or use the still part A keeps.
- **Part B** (`scenes/17b-connected-accounts.cjs`): from **Granted access** to the end.

## Part A

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| A1 | The user view | — | Your agents can work in your mail and calendar too. | 4 | — |
| A2 | **Settings** → **Connections** | Click, click | You let them in from **Settings**, **Connections**. | 5 | Connections |
| A3 | The tabs: **Google**, **Microsoft**, **Email (IMAP)**, **Telegram**, … **Notifications** | Hover along the tabs | Each account you can connect has a tab. They're yours: other people's agents never see them. | 6 | The tabs |
| A4 | **Google** → **Connect Google** → Google's sign-in opens | Click | Connect Google once, and your agents get Gmail, Calendar and Drive. | 6 | Connect Google |

**The insert:** Google's sign-in and consent for **Captain** in the demo account, then back. Narration: "Google asks you to agree, then you're back." (5 s)

## Part B

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| B1 | The user view → **Connections** → **Google**: the demo account, **Granted access** | Click | You're connected, and you can see what you allowed. | 6 | Granted access |
| B2 | **Email sending** (**Drafts only**) → **Let my agents send email from this account**; **Only to these recipients** `@northwind.example.com`, `@aarhus-kommune.example`; **Daily limit** 20 | Click; type | Then decide what they may do. Keep it to **drafts**, and nothing leaves without you. Or let them send, but only to the people you list, and only so many a day. | 14 | Email sending |
| B3 | **Agentic signature**: "Maya Novak / Northwind Advisory"; **Save** | Type; click | And how they sign off. | 4 | — |
| B4 | **Recently sent by your agents** | Scroll | Everything they send is listed here. | 4 | Recently sent |
| B5 | **Microsoft**: **Connect Microsoft** | Click tab | Microsoft works the same way, for Outlook, Calendar and OneDrive. | 5 | Connect Microsoft |
| B6 | **Email (IMAP)** → **Connect an inbox**: `tenders@northwind.example.com`, **Tenders**, the password (dots); the suggested servers; **Connect inbox**; the inbox listed, **Drafts only**; opened: the same sending rules, **Which agents can use this inbox** | Click; type; save; open | Any other inbox works through IMAP: its address, an app password, and its servers. Captain suggests them, and checks the login before saving. It gets the same sending rules, and you choose which agents may use it. | 18 | Incoming mail; the inbox; Which agents |
| B7 | **Notifications** → Telegram set to **Needs you** | Click tab; choose | Here you choose where the deck reaches you, and for what: only when something needs you, or everything. | 8 | Telegram |
| B8 | Close; the Inbox Assistant's chat: "What's on my calendar today? And if anything in my inbox needs an answer from me, draft the reply." | Type; send | Now try it. Ask what's on today. | 5 | — |
| B8x | _(cut the wait)_ The answer: today's three events, Anna Holm's request with a reply drafted (Friday is free), the two emails that need no reply | — | It reads your calendar and your inbox, and drafts the reply you need. | 8 | — |
| B9 | The draft in the answer | Point | The draft waits in your Gmail. It sends only when you tell it to, and only within your rules. | 7 | The draft |
| B10 | The user view | — | Next: talking to your agents from Telegram and WhatsApp. | 4 | — |

**Total:** about 2 minutes of narration with the insert.

## Notes for the build and the edit

- **The demo account:**
  - Only Maya Novak's demo Google account appears, never a real one.
  - Its contents come from `google_demo.py`, put there by Gmail's import, so nothing is sent:
    - three emails: Anna Holm asking to move Thursday's call, a procurement notice, a note from Jonas;
    - three events today (09:30, 11:00, 15:00) and Anna's call on Thursday at 10:00, in the calendar's own time zone (a new account's is UTC; its settings are left alone).
  - Before each take it also tidies up: an earlier take's draft goes to Trash, stale events are removed, and Google's own account emails are archived, since one names your personal address.
  - The chat runs on the team's real model (Claude Sonnet) and really reads them. The Inbox Assistant is made from the `inbox-manager` archetype, because only an archetype spawn gets the team's tier. A bare spawn took this machine's own default model.
- **B6:** the inbox is the local test server (README: Chapter 17). The password is that server's fixture and shows only as dots. The servers read `mail.northwind.localhost`, because a real host can't point at a test server. Blur them if that looks odd.
- **B8x:** the answer is the real model's, so the wording changes from take to take. Check it names the three events and drafts the reply to Anna Holm before using a take.
- **Gmail itself isn't shown:** opening Gmail would need a Google sign-in in the recorder. If the edit should show the draft in Gmail, take it from the demo account in your own browser.
- **Rehearsal without Google:** `NO_GOOGLE=1 SCENES=17b` records B5–B7 on any deck.

## Recorded

Recorded on 8 November 2026, with the demo account `maya.novak.captain@gmail.com` on the project's existing OAuth client:

- **Part A** (`.out/17-connecting-accounts/clip.mp4`, 0:33):
  - beats A1 0:00, A2 0:04, A3 0:13, A4 0:19, end 0:30.
  - `shots/google-sign-in.png` was taken before the redirect URI was added, so it shows Google's error. Use your own recording of the consent screen for the insert.
- **Part B** (`.out/17b-connected-accounts/clip.mp4`, 2:01): beats B1 0:03, B2 0:16, B3 0:26, B4 0:32, B5 0:34, B6 0:39, B7 1:08, B8 1:15, B8x 1:47, B9 1:49, B10 1:56.
  - **Cut** the agent's wait between 1:16 and 1:47 to about 3 s. Part B is then about 1:33.
  - **The answer:** today's three events at 09:30, 11:00 and 15:00; Anna's request, with the reply drafted and not sent, and her Thursday call still on the calendar; the two emails that need no reply.
- **Retakes:** `KEEP_RUN=1 TUTORIAL_KEY_FILE=… TUTORIAL_GOOGLE_FILE=… SCENES=17b run.sh`, on a deck where the demo account is connected. Setup makes a fresh Inbox Assistant and a fresh copy of Anna's email each time, so the chat and the answer never show an earlier take. Allow about 6 minutes, most of it the new agent settling.
