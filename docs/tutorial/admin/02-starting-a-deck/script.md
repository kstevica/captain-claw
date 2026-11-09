# Admin 2 · Starting a deck: script

Two takes, `a02` (beats 1–6, the terminal) and `a02b` (beats 7–9, the browser). Beats 10–12 (the desktop app) are recorded by hand.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | A terminal: `lena@northwind:~/captain$` | — | A team deck runs on a server, in a folder of its own. | 3 | — |
| 2 | `python3 -m venv .venv`, `source .venv/bin/activate` | Type | Make a Python environment for it, and turn it on. | 7 | — |
| 3 | `pip install captain-claw` | Type | Install Captain. | 6 | — |
| 3x | (most of the install is cut) | — | — | — | — |
| 4 | Three `echo` lines into `.env`, then `cat .env` | Type | Three settings go in a .env file: the deck's public address, a secret that keeps people signed in across restarts, and where its data lives. | 19 | Card: `FD_PUBLIC_URL`, `FD_JWT_SECRET`, `FD_DATA_DIR`; sign-in is on unless `FD_AUTH_ENABLED=false` |
| 5 | `flight-deck` → "Uvicorn running on http://0.0.0.0:25080" | Type | Start it with flight-deck. It listens on port 25080. | 8 | — |
| 6 | The running deck | — | Put HTTPS in front of it, and open it in a browser. | 5 | — |
| 7 | `localhost:25080`: **Create the admin account** | — | An empty deck asks for its admin account. | 3 | The heading |
| 8 | **Display name**, **Email**, **Password** → **Create admin account** | Type; click | The first account becomes the admin. | 7 | — |
| 9 | The console: "Start by creating your models" | — | You land in the admin console, and it starts you on the team's models: that's Chapter 4. | 9 | The header |
| 10 | The desktop app's first launch: "Setting up Captain" | — | Or start the desktop app. The first time, it sets itself up. | 6 | — |
| 11 | The desktop app's console | — | It's a deck for one person, on this computer, with no sign-in: you're its admin. | 6 | — |
| 12 | The app menu → **Check for Updates…** | Click | And it keeps itself current from its menu. | 4 | — |

**Total:** about 83 seconds of narration.

## Recorded

Recorded on 9 November 2026:
- `.out/a02-starting-a-deck/clip.mp4`, 1:16: beats 1 0:00, 2 0:03, 3 0:10, 3x 0:16, 4 0:44, 5 1:03, 6 1:11. The install took about half a minute, from pip's cache. PyPI served `captain-claw-0.8.8`; the rest of the video shows 0.8.11.
- `.out/a02b-first-admin/clip.mp4`, 0:20: beats 7 0:00, 8 0:03, 9 0:10.

Beats 10–12 (the desktop app) aren't filmed yet.
