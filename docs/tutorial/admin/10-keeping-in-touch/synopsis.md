# Admin 10 · Keeping in touch

**Length:** about 3 minutes · **Part 2: People**

## Synopsis

See who's using Captain, and reach the ones who aren't, from **Activity**.

- **The tiles:** **Active this week**, **Quiet** (nothing typed this week), **Never started**, and **Not written to**. Click a tile to show only those people. The window is 14, 30 or 90 days.
- **Your Gmail:** with your Google account connected, the page also reads your own Gmail. It takes only the date and subject of the newest email each way between you and each person. It's read when the page opens, kept in memory for 10 minutes, and never saved.
- **Each row:** a strip of the days they typed, when they last typed and were seen, and the last time you wrote to them. **Replied** shows when they answered, and **Typed since** when they typed on a later day.
- **Details:** **What they did** (joined, first typed, messages all time and this week, their agents' work, last seen) and **You and them** (your newest email each way, and every time an admin got in touch).
- **Write:** a **Message** or **Ask for feedback**, sent from your own Gmail or Outlook, so their reply comes straight to you.
- **Mark as written:** for when you got in touch another way (WhatsApp, a phone call, in person…). It's kept on the deck, and every admin sees it.

## By the end, you can

- See who uses Captain, who's gone quiet and who never started.
- Write to them, and keep track of when you did.

## Before you watch

Chapter 7 (looking after accounts) and Chapter 12 (Google and Microsoft for the team).

## Good to know

- Activity is in the Admin console in a browser. The desktop and Android apps leave it out.
- *Typed* counts the messages someone sent their agents on any channel. Their agents' own work, scheduled tasks included, shows apart.
- Without the gmail.readonly or gmail.modify scope, the page says so and counts only the deck's own records.

## Demo state (for the recording)

The admin deck after Chapter 9, in the browser layout. The seeded month ends today (`shift_history.py`). In the demo Google account, which is Lena's mailbox (A7), `google_demo.py … lena@northwind.example.com --activity` put in:
- the feedback request to Jonas that `seed_admin.py` recorded;
- emails Lena "sent" to Maya and Elif, and Elif's reply.

It used Gmail's import, so nothing was sent, and it archived the bounce notices from Chapter 17's update emails. The scene's setup takes back an earlier take's note for Ingrid. **Ask for feedback** stops short of **Send email**, because the members' addresses are made up.
