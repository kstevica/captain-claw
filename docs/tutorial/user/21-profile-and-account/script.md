# 21 · Your profile and account: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The user view | Cursor rests | Your agents work better when they know who they're working for. Tell them once, in your profile. | 6 | — |
| 2 | **Settings** → **Profile**; the **Personal** tab | Click, click | **Profile** is what every agent of yours receives alongside its own instructions: who you are, what your company does, how you like things done. | 9 | — |
| 3 | **Company name**: type "Northwind Advisory"; **Upload** a one-pager | Type; upload | Start with the basics: your company, links about you, and any documents that describe you or your company, like a one-pager or a CV. | 9 | Who you are |
| 4 | **Save details** | Click | Save them. Your agents don't see these directly… | 3 | — |
| 5 | **Fill it in for me** → **Research and draft**; **Working…** | Click | …because Captain turns them into three short texts for you. **Fill it in for me** reads your documents and links and drafts them on your team's AI model. | 10 | Fill it in for me |
| 6 | Drafts appear for **About me**, **My company**, **My standing preferences**, each with **Use this**, and **Use all three** | Wait (trimmed); scroll | You read every word first. Nothing reaches your agents until you say so. | 6 | A draft |
| 7 | **Use all three**; the texts fill; **Save** → "Saved — updated 3 agents." | Click, Save | Use them, all three or one by one, change anything you like, and save. Your agents pick it up on their next turn. | 7 | Save |
| 8 | **What your agents receive**: **Compact**, then **Full** | Click | And here's exactly what your agents receive. Most agents get the compact version, so put what matters most first. | 8 | The preview |
| 9 | **Deck-wide** tab: the admin's company text and instructions for everyone | Click | **Deck-wide** is what your admin tells every agent on the deck. You can read it here; your own profile adds to it. | 8 | — |
| 10 | **Password** tab: current and new password, **Sign out my other devices and browsers**, **Change password** | Click; hover the checkbox | **Password** is where you change yours, and sign out everywhere else at the same time if you like. Forgot it? Ask your admin to set a new one. | 9 | The checkbox |
| 11 | Close; **Info** (ⓘ): **Your account**: plan, today's messages and AI usage, then **Your agents** and their models | Click; scroll | **Info** shows your account at a glance: your plan, what's left of today's allowance, and every agent with the model it runs on. | 9 | Your account |
| 12 | Close; **Settings** → **Your own AI keys**: **Use my own keys**, **Add key** (the provider list; nothing typed) | Click, click; close | If your deck allows it, add your own AI keys here. Your agents then run on them, with no daily limits. Keys are checked with the provider and sealed. | 10 | Add key |
| 13 | **Settings** → **Sign out** | Click | And when you're done on a shared computer: **Sign out**. | 4 | — |

**Total:** about 1 minute 45 seconds of narration, a 3½-minute chapter with the waiting.

## Notes for the build and the edit

- **Beat 5–6:** the drafting runs on the real model and takes 30–90 seconds; trim it.
- **Beat 12:** no key is typed on camera. The dialog and the provider list are enough.
- **Beat 13:** the take ends on the sign-in page.

## Recorded

`.out/21-profile-and-account/` (`TUTORIAL_KEY_FILE=… SCENES=21 run.sh`), 1:38.

- **Fill it in for me** ran on the real model in about 6 seconds here, so the take barely needs trimming. Its drafts differ from take to take.
- **Beat 12:** the own-keys dialog lists Anthropic, OpenAI, Google Gemini, OpenRouter and xAI. **Add key** opens an empty key row; nothing is typed.
