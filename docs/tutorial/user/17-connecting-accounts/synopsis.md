# 17 · Connecting your accounts

**Length:** about 5 minutes · **Part 5: Your accounts and channels** · Essentials ★

## Synopsis

Agents become much more useful once they can read your mail and calendar. **Connections** is where you let them in, and where you decide what they may do there. It's your own account, and nobody else's agents see it.

- **Google:** connect once to give your agents Gmail, Calendar and Drive. Then choose how email goes out:
  - **Drafts only**, or let them send;
  - only to certain recipients;
  - a daily limit;
  - a signature.
  **Recently sent by your agents** lists every email they sent.
- **Microsoft:** the same for Outlook, Calendar and OneDrive.
- **Email (IMAP):** any other inbox, by server and password, with the same sending rules, and a choice of which agents may use it.
- **Notifications:** where the deck reaches you (WhatsApp, Telegram, devices), and for what (**Off**, **Needs you**, **Everything**).
- **Then use it:** an agent reads today's calendar and drafts a reply, and the draft waits in Gmail for you to send.

## By the end, you can

- Connect Google or Microsoft, and know what you've allowed.
- Keep email to drafts, or allow sending with limits.
- Add another inbox by IMAP.
- Choose where notifications reach you.

## Before you watch

Chapter 5 (talking to an agent).

## If you don't see it

- **"Google isn't set up on this deck yet" / "Ask an admin…":** your admin hasn't set up Google or Microsoft sign-in yet.
- **Sending says "Off on this deck":** your admin has turned sending off for everyone. Drafts still work.

## Demo state (for the recording)

- **A demo Google account** (Maya Novak) on a real OAuth client in Testing, connected off camera between the two takes. Its emails and today's events are put there by `google_demo.py`.
- **The IMAP inbox:** a local test mail server (GreenMail), `tenders@northwind.example.com`.
- **Microsoft:** the tab is only shown, not connected.
- **The Inbox Assistant** runs on the team's real model.
- How to set it all up: `flight-deck/e2e/tutorial/README.md`, "Chapter 17: real accounts".
