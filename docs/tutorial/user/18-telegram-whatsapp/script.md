# 18 · Talk to your agents from Telegram and WhatsApp: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Your agents can answer you on Telegram and WhatsApp too. | 4 | — |
| 2 | **Settings** → **Connections** → **Telegram**: **Telegram — team bot**, **Not connected**; **Agent that answers you on Telegram** → Research Assistant | Click ×3; pick | Your admin sets up a team bot for the deck. You pick which of your agents answers you there. | 14 | Team bot; the agent |
| 3 | **Connect** → **Approved — open the bot**; **Switch agent**, **Disconnect** | Click | Connect, and once your admin approves, open the bot from the link and say hello. From then on you chat with your agent in Telegram, and the deck shows it too. | 6 | Approved |
| 4 | **Inbox — let your agents read your Telegram**: "They only read: nothing is ever sent, replied to or marked read in your name." | Callout | Once you're connected, you can let your agents read your Telegram chats, the way they read your email. They only read: nothing is sent in your name. | 5 | Inbox |
| 5 | **WhatsApp Web — your own account**: "An admin hasn't allowed WhatsApp Web on this deck." | Click tab | WhatsApp Web links your own WhatsApp as a device: scan a QR code, pick which chats your agents may read, and switch sending on only if you want it. Your admin turns it on for the deck first. | 8 | WhatsApp Web |
| 6 | Connections | Cursor rests | Your agents, in the apps you already use. Next: Captain on your phone. | 5 | — |

**Total:** about 45 seconds of narration on 40 seconds of screen: slow the beats in the edit, or add phone shots of the bot chat to beat 3.

## Notes for the build and the edit

- **Deck:** `SCENES=18 run.sh`. The team bot is written into the deck's settings by `run.sh` with `auto_approve` on, so **Connect** goes straight to **Approved**. A deck that approves by hand shows a waiting state until the admin does.
- **Not filmed:**
  - the bot chat in Telegram, and "via Telegram" bubbles in the deck;
  - WhatsApp Web's QR pairing, chat whitelist and sending switch (it needs an admin to allow it, and a phone to link).
- **Order in the video:** after Chapter 17, before Chapter 19.

## Recorded

`.out/18-telegram-whatsapp/` (`SCENES=18 run.sh`), 0:43. No cuts needed.
