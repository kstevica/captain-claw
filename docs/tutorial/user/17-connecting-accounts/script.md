# 17 · Connecting your accounts: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.
Beats marked **D6** need the demo Google account. The others can be filmed on the demo deck as it is.

| # | On screen | Action | Narration | ~s | Callout | Needs |
|---|---|---|---|---|---|---|
| 1 | The user view; **Settings** → **Connections** ("Google, Microsoft, MCP and Jev") | Click, click | Your agents can work in your mail and calendar too. You let them in from **Settings**, **Connections**. | 7 | Connections | — |
| 2 | The tabs: **Google**, **Microsoft**, **Email (IMAP)**, **Telegram**, **WhatsApp Web**, … **Notifications** | Hover down the tabs | Each account you can connect has a tab. They're yours: other people's agents never see them. | 6 | The tabs | — |
| 3 | **Google** → **Connect Google** → Google's consent screen (Gmail, Calendar, Drive) → back, connected: **Granted access** | Click; consent; return | Connect Google once, and your agents get Gmail, Calendar and Drive. Google asks you to agree, then you're back. | 12 | Connect Google | D6 |
| 4 | **Email sending**: **Drafts only** on; then **Let my agents send email from this account**; **Only to these recipients** (`@northwind.example.com`); **Daily limit** 20 | Click; type; set | Then decide what they may do. Keep it to **drafts**, and nothing leaves without you. Or let them send, only to the people you list, and only so many a day. | 14 | Email sending | D6 |
| 5 | The **signature** your agents add to what they send | Scroll; type | And how they sign off. | 4 | — | D6 |
| 6 | **Recently sent by your agents** (empty) | Scroll | Everything they send is listed here. | 4 | — | D6 |
| 7 | **Microsoft**: **Connect** for Outlook, Calendar and OneDrive | Click tab | Microsoft works the same way, for Outlook, Calendar and OneDrive. | 5 | — | — |
| 8 | **Email (IMAP)**: email address, **Incoming mail (IMAP)** server and port, **Outgoing mail (SMTP)**; **Connect inbox**; the inbox listed, **Receive only** | Click; type; save | Any other inbox works through IMAP: its address, its servers and an app password. It gets the same sending rules, and you choose which agents may use it. | 14 | Connect inbox | IMAP inbox |
| 9 | **Notifications**: WhatsApp, Telegram, Devices, each at **Off / Needs you / Everything** | Click tab; set Telegram to **Needs you** | Here you choose where the deck reaches you, and for what: only when something needs you, or for everything. | 9 | Needs you | — |
| 10 | Close; chat with the Inbox Assistant: "What's on my calendar today, and is there anything in my inbox I should answer?" → it lists today's events and drafts a reply | Type; wait | Now try it. Ask what's on today. It reads your calendar and inbox and drafts the reply you need. | 14 | — | D6 |
| 11 | The draft in Gmail's Drafts (the reply open in the chat's link) | Click the draft link | The draft is in your Gmail, waiting for you. With **Drafts only**, nothing is sent without you. | 8 | — | D6 |
| 12 | The user view | Close | Next: talking to your agents from Telegram and WhatsApp. | 4 | — | — |

**Total:** about 1 minute 45 seconds of narration, within 5 minutes once the consent and the agent's answer play out.

## Notes for the build and the edit

- **Beat 3:** Google's consent screen is Google's own page. Film it in the demo account only, never a real one. The deck's placeholder OAuth client can't finish the flow, so D6 also means a real OAuth client in Testing mode with the demo account as a test user.
- **Beat 8:** the password field is a test fixture. Type it off camera, or blur it in the edit.
- **Beats 10–11:** the Inbox Assistant runs on the scripted model, so its calls to `google_mail` and `google_calendar` are scripted. They run for real against the demo account, so the events and the draft must exist there. Script them once D6 is in place.
- **Without D6:** record beats 1, 2, 7 and 9, and the Google tab before connecting ("Connect Google", with sending **Off on this deck** until connected). Then film 3–6 and 10–11 when the account is ready.

## Recorded

_Not yet: waiting for D6 and an IMAP test inbox._
