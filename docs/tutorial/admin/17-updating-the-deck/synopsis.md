# Admin 17 · Updating the deck

**Length:** about 3 minutes · **Part 5: Keeping it running** · Essentials ★

## Synopsis

Move the deck to a new version safely, from **Updates**.

1. **Check now** looks for newer commits on the deck's branch: "2 new commits", with what they are.
2. **Update now** asks first. If agents are mid-turn, **Stop them after the countdown** or **Wait for them too**.
3. The deck tries the new version first. Then it gives everyone a countdown, stops the agents, pulls, and restarts. If the new version doesn't come up, it goes back by itself. Admins get an email either way.
4. The page follows the restart and shows "Updated from … to …".

**Automatically** decides what happens when there's a new version:
- **Off:** only when you press Check now.
- **Tell me:** it looks every 15 minutes and tells admins in the bell.
- **Install by itself:** it installs a new version when no agent is mid-turn, as long as the test start passes.

The desktop app has its own **Check for Updates…** in its menu.

## By the end, you can

- Update the deck without breaking anyone's work.
- Choose whether it updates by itself.

## Before you watch

Chapter 3 (the admin console).

## Good to know

- A deck that isn't a git checkout can't update itself. The page says so and why.
- Everything merged to the deck's branch goes live with **Install by itself**, so use it on a branch you trust.

## Demo state (for the recording)

The deck runs from a throwaway clone of the rig on a `main` branch, two docs-only commits behind a local upstream served by `git daemon` as `git://localhost/northwind/captain.git`, so the page shows a neutral address. `FD_UPDATE_REPO` and `PYTHONPATH` point at the clone; the deck uses the rig's own data folder, with `FD_UPDATE_COUNTDOWN_S=30` (scratchpad `update-deck.sh`). The real update runs: the test start, the countdown, the restart in place.

To retake: stop the deck, `git reset --hard f9528a1` in the clone, restore the data snapshot from after Chapter 16, and start `update-deck.sh` again.

The finished update emails the admins through the deck's mail, here the demo Gmail, to Lena's made-up address, so each take leaves a bounce notice in the demo inbox.
