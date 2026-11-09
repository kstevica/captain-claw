# Admin 13 · The team Telegram bot and WhatsApp

**Length:** about 3 minutes · **Part 4: Connections for everyone**

## Synopsis

Give the team one Telegram bot, and decide on WhatsApp, from **Connections**.

**Telegram → Team Telegram bot:**
- One bot for everyone on the deck. People ask for it in their own Connections → Telegram, picking which of their agents answers them. The deck holds the token and passes each person's messages to their agent.
- The bot's line shows its name, the end of its token, and whether it's **listening**. **On** switches it off and on.
- **Approve requests automatically:** anyone who asks gets the bot at once. Someone you turned down still waits for you.
- **Waiting for approval:** each request, with the person and their agent. **Approve** or **Reject**. Approved people are listed below, and you can remove them.
- **Telegram inbox:** approved people may let their agents read their Telegram (private chats they connect, and groups they add the bot to). It's read-only and kept encrypted on the deck. The card also says whether the bot's Secretary Mode and group privacy are set the way the inbox needs.
- **Replace the bot token:** the deck checks a new token with Telegram before it saves it. Use a bot nothing else reads.

**WhatsApp Web:**
- Each person links their own WhatsApp as a device, so their agents can read it like their email.
- It's an unofficial client: it goes against WhatsApp's terms, and accounts do get banned. So it's off until an admin presses **Allow WhatsApp Web**. **Turn off** pauses every link on the deck; the links are kept until it's on again.

## By the end, you can

- Run one Telegram bot for the whole team, and approve who uses it.
- Decide whether your team may link WhatsApp.

## Before you watch

Chapter 3 (the admin console).

## Good to know

- A person's own Telegram bot, if their agent has one, keeps working alongside the team bot.
- `FD_WHATSAPP_WEB=off` switches WhatsApp Web off for the deck whatever the switch says.

## Demo state (for the recording)

The admin deck after Chapter 10. The team bot's token is a placeholder. `run.sh` points the deck at `fake_telegram.py`, a stand-in for Telegram's Bot API, so the bot reads as @NorthwindTeamBot, listening, with Secretary Mode on and group privacy off. Maya's request with her Inbox Assistant waits for approval (`seed_admin.py`). The scene's setup puts back what a take changes: Maya's request waiting again, WhatsApp Web off.
