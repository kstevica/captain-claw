# Admin 8 · The user view, and the team's agents

**Length:** about 3 minutes · **Part 2: People** · Essentials ★

## Synopsis

Decide what your team sees, and how their agents run. It's all in **Settings**.

- **Kiosk mode:**
  - **Off:** everyone gets the normal layout.
  - **Everyone:** every member gets the user view: their agents and chats, connections and profile, and nothing else.
  - **Selected users:** only the members you mark on Users.

  **New users start in kiosk mode** marks every account made from now on.
- **Agents:**
  - **Docker containers** lets people start agents as containers.
  - **Put idle agents to sleep** frees the server's memory after a quiet spell. A sleeping agent wakes when someone opens its chat, when a message reaches it, and before its scheduled work.
- **Agent files:** every agent file exported from this deck is signed. **Decks this one trusts** and **Only take files signed by this deck or a trusted one** control which files people may import.

## By the end, you can

- Put your team in the user view.
- Keep idle agents from holding the server's memory.
- Choose which agent files people may import.

## Before you watch

Chapter 7 (looking after accounts).

## Good to know

- **Kiosk mode is a layout, not a lock.** A change reaches people already signed in within about 15 minutes. Admins are never held to it.
- **Members' agents are confined** to their own folders (the environment setting `FD_AGENT_CONFINE`, on by default with sign-in). Admins' agents aren't.
- **`FD_AGENT_IDLE_STOP_S`** overrides the idle setting from the environment, and the page doesn't show that it has.

## Demo state (for the recording)

The admin deck after Chapter 7. Setup puts kiosk mode on Selected users, with new users not in kiosk mode and idle sleep off.
