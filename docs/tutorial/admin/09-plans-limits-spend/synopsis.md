# Admin 9 · Plans, limits and spend

**Length:** about 4 minutes · **Part 2: People**

## Synopsis

Keep usage and cost where you want them, from **Usage & limits** and **Users**.

- **The tiles:** messages and AI tokens today, the people active today (and when the new day starts), and what the deck spent on models.
- **Today, by person:** each person's messages and tokens since midnight UTC, against their plan's limits. Anyone at a limit shows in amber.
- **Model spend:** what runs cost, priced from each model's rates, by person and by kind of run (Code, Basna, Bat), over 7 days, 30 days or all time.
- **Plan limits:** for each plan (Free, Premium, Enterprise), **Messages a day**, **AI tokens a day**, **Agents** at once and **New agents an hour**. 0 is unlimited. Change any of them, then **Save limits**.
- **Let users bring their own API keys:** a member adds their own Anthropic, OpenAI, Gemini, OpenRouter or xAI key and turns it on. Their agents run on it, their provider bills them, and their plan's daily limits don't apply.

On **Users**, a member's row has:
- **Reset today:** gives them the day's messages and tokens back.
- **Free resets:** **Give 1** and **Take 1**. A member spends a free reset themselves, from the chat's usage bar, when they run out.
- **Give free resets…** gives resets to the selected people or to everyone. **Most a user can hold** caps them, so repeated grants don't pile up.

**Recent activity** lists what happened on the deck in plain words, newest first: agents started, resets, own keys, deck-wide changes, and what an admin did for someone.

## By the end, you can

- See who uses the deck and what it costs.
- Set each plan's limits, and help someone who's run out.

## Before you watch

Chapter 7 (looking after accounts).

## Good to know

- A day is a UTC day. Admins are never held to the limits.
- Turning off own API keys moves everyone using them back to the deck's models, and their running agents restart.
- The desktop app's one-person deck has no limits.

## Demo state (for the recording)

The admin deck after Chapter 16, with the seeded month (`seed_admin.py`) moved forward to end today (`shift_history.py`): Tomás Ruiz at the free plan's 30 messages, Sofie Lund at 27 of her 300. The scene's setup puts back what a take changes: the Premium limit, Tomás's day and his free resets.
