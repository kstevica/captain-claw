# 2 · Getting in: script

How to read this: each row is one beat. **On screen** is what the viewer
sees; **Action** is what the recording does; **Narration** is the voice-over,
at about 140 words a minute. UI labels are in bold, spelled as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | Title card: "Getting in" | — | Let's get you into Captain. | 3 | — |
| 2 | The invitation page: who invited you, your email, name and password fields | Page opens from the invite link | When your admin adds you, you get an email with a link. It opens this page: it says who invited you and the email your account will use. | 10 | "Invited by" line |
| 3 | Typing a password twice; **Create account and continue** | Type, then click | Choose your own password here. Nobody else ever sees it, and it never travels by email. | 7 | Password fields |
| 4 | The user view, with **Getting started** open on its first step | Lands after the button | You're in. The first time, Captain opens a short guide. | 5 | — |
| 5 | Clicking through the guide's steps on the left | Click **Create an agent**, **Give it work**, then **Good to know** | It walks through the basics: creating an agent, giving it work, connecting your mail and chat apps, and your profile. Each step has a button that takes you straight there. | 12 | Step list |
| 6 | **Do not show again**, then close | Tick, then close | Tick **Do not show again** when you've seen it. It stays off on all your devices, and you can always reopen it from **Settings** or **Info**. | 9 | The checkbox |
| 7 | Settings → **Sign out**; the sign-in page | Click through | When you're done, **Sign out** is at the bottom of **Settings**. | 5 | — |
| 8 | The sign-in page: email, password, **Sign in** | Type and sign in | Next time, sign in with your email and the password you chose. | 6 | — |
| 9 | The sign-in page with the **Create account** tab | Cut to a deck with open sign-up | Some decks let you create your own account. If yours does, you'll see **Create account** here. | 7 | The tab |
| 10 | The **Join waitlist** tab, then "You're on the waitlist" | Cut; submit the form | Others keep a waitlist: you apply, and your admin lets you in. | 6 | The tab |
| 11 | **Choose your own password** after signing in | Cut; sign in as an account the admin made | And if your admin made the account and gave you a password, Captain asks you to replace it with your own the first time you sign in. | 9 | — |
| 12 | Back in the user view | — | However you got here, you're in. Next, a quick tour of the screen. | 5 | — |

**Total:** about 1 minute 25 seconds of narration, which leaves room in a 2½-minute chapter for typing and page loads.

## Notes for the edit

- Beats 9 to 11 come from other deck settings. Join them with a soft cut and a lower-third: "Depends on your deck".
- Don't show the password being typed in clear. The field masks it anyway.

## Recorded

- Main take: `.out/02-getting-in/` (`NO_MAYA=1 SCENES=02 run.sh`), with beats 2–8 and 10–12. Beats `8x` and `10x` in `beats.json` are cut points, the in-between steps that the edit drops.
- Beat 9: `.out/02b-create-account/` (`FD_REGISTRATION_OPEN=true NO_MAYA=1 SCENES=02b run.sh`).
