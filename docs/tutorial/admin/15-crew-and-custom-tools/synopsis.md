# Admin 15 · Crew and custom tools for the team

**Length:** about 4 minutes · **Part 4: Connections for everyone**

## Synopsis

Let chosen people use coding agents, and run the tools they build safely.

**Crew, on Users:** open a member, then tick **Crew — coding agents run for them**:
- which coding agents they may use (Claude Code, Codex, OpenCode, Crush, Pi);
- **At once:** how many run at the same time;
- **Terminal:** whether they can open a shell on the server from the browser, in their own projects;
- the first time, **I trust {name} with this server**. Their coding agents run commands on the server as the deck's own system user, so they can reach what it can, including other people's files and the deck's database.

**Custom tools, in Settings:**
- **On for this deck:** agents get small Python tools that Crew's coding agents build, and the deck runs each call with time and memory limits. Making a tool needs Crew.
- **Approve tools shared with everybody:** a tool someone offers to everybody waits for an admin. Off: everyone is offered it at once.
- **Run tools only in the sandbox:** on Linux, each tool runs in a Landlock sandbox: its own files only, no network unless it says it needs it. On, a host without the sandbox runs no tools. The card says what this host has.

**Approvals:** in the user view, **Settings → Custom tools → Approvals** lists the tools waiting, with what each does and what it needs (internet, secrets, time). **Approve** offers it to everyone; **Decline** doesn't. The bell tells you when one arrives.

## By the end, you can

- Approve someone for Crew, knowing what that trusts them with.
- Turn custom tools on, and approve one offered to everybody.

## Before you watch

Chapter 7 (looking after accounts).

## Good to know

- Approving a tool offers it: each person still adds it before their agents use it, and it runs with their own secrets and files.
- `FD_CREW=off` and `FD_CREW_TERMINAL=off` turn Crew or its terminal off for the deck. An admin can always use Crew.
- The sandbox is Linux-only. On a Mac (as here), tools run as the deck's own user.

## Demo state (for the recording)

The admin deck after Chapter 14. Jonas is approved for Crew (`seed_admin.py`). The scene's setup takes Elif off Crew and runs `seed_custom_tool.py`. That does off camera what Crew would do: Jonas makes a tool, its code is committed, and the deck publishes it, testing it and running its example. Jonas then offers "Working days left" to everybody, so it waits for the admin. Custom tools are left off for the take to turn on.
