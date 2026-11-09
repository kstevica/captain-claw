# Admin 2 · Starting a deck

**Length:** about 4 minutes · **Part 1: Setting up** · Essentials ★

## Synopsis

Get a team deck running and become its admin, or start the desktop app.

**A team deck, on a server:**
1. In a folder of its own, make a Python environment (Python 3.11 or newer) and turn it on: `python3 -m venv .venv`, then `source .venv/bin/activate`.
2. `pip install captain-claw`.
3. Put the deck's settings in a `.env` file in that folder:
   - `FD_PUBLIC_URL`: the deck's public address. Invite links, file links and the Google sign-in come back to it, and the deck answers to that name.
   - `FD_JWT_SECRET`: signs people's sessions. Without it, everyone is signed out at every restart. `openssl rand -hex 32` makes one.
   - `FD_DATA_DIR`: where all the deck's data lives. Unset, it's `./fd-data` beside wherever you start the deck, so start it from the same folder every time, or set this.
4. `flight-deck` starts the deck on port 25080.
5. Open it in a browser. An empty deck asks you to **Create the admin account**: the first account becomes the admin, and lands in the admin console, which starts you on the team's models.

**The desktop app:** its first launch sets itself up ("Setting up Captain"), then starts a one-person deck on this computer, with no sign-in: you're its admin. Later launches only say "Starting…". **Check for Updates…** in its menu keeps it current.

## By the end, you can

- Start a team deck on a server and make its admin account.
- Know what the desktop app gives you instead.

## Before you watch

Nothing.

## Good to know

- Sign-in is on by default. `FD_AUTH_ENABLED=false` turns it off, and then anyone who reaches the port is an admin.
- HTTPS, a reverse proxy, Docker and backups are in `docs/team-deployment.md`.
- The desktop app's deck uses ports 25090–25099 and its own data folder, so it doesn't clash with a team deck on the same computer.

## Demo state (for the recording)

Two takes, and desktop-app shots still to film:
- **`a02`, the terminal.** `web_terminal.py` puts a real bash in a browser page on :26994. The shell has a throwaway home, the prompt `lena@northwind:~/captain$`, Python 3.11 first on its PATH, and pip's own cache. `pip install captain-claw` installs what PyPI has today (0.8.8 when filmed), for real. The deck's start-up lines name the machine (its host allowlist): `TERM_REDACT` swaps the Mac's name for `northwind` on its way to the screen, like a blur.
- **`a02b`, the first account.** This checkout's deck (0.8.11) on `localhost:25080`, with an empty data folder and the same `FD_PUBLIC_URL`, started off camera after the terminal take, so it has the first-run heading (F6). A retake needs it started again on a fresh data folder.
- **The desktop app's first launch and Check for Updates…:** not filmed yet. They need the Captain app on a Mac where it hasn't run before, so they're recorded by hand.
