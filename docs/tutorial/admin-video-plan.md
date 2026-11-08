# Captain admin video: plan

Status: **approved** (2026-11-08), with the defaults below. F1–F11 are fixed
(#484, merged). Phase 2 then writes each chapter's synopsis and narration and records
it, the same way as the [user video](user-video-plan.md).

The source of truth for features is [admin-feature-inventory.md](admin-feature-inventory.md).
It marks everything an admin can do in **admin kiosk mode**: the Admin console,
plus the admin-only parts of the user view.

## Decisions (defaults proposed: approving the plan accepts them)

| # | Question | Proposed default | Why |
|---|---|---|---|
| A1 | Which surface counts as "the admin's"? | **Admin kiosk mode**: the Admin console plus the user view's admin-only parts, the two views the desktop and Android apps give an admin. The full Flight Deck's admin pages are left out (inventory §16) | Matches the user video's D1. The old Admin Panel and Users page duplicate the console, and the apps can't reach them |
| A2 | Who is the viewer? | The person who sets up and runs **a small firm's team deck** (web, sign-in on). The desktop app's one-person deck appears in Chapter 2, and where it differs | Teams first. A solo desktop user is their own admin, but sees fewer pages |
| A3 | How much installation to show | Chapter 2 films `pip install captain-claw`, a `.env` with `FD_PUBLIC_URL`, `FD_JWT_SECRET` and `FD_DATA_DIR`, then `flight-deck`, on a throwaway deck. Then the desktop app's first launch. HTTPS, reverse proxies and Docker are left to `docs/team-deployment.md` | A first-time admin needs the first ten minutes, not a server course |
| A4 | Demo persona | The same **Northwind Advisory** deck as the user video. Its admin gets a name: **Lena Park**, operations lead. Members: Maya, Jonas and about six more, on different plans, with different usage and states | One world across both videos. Maya's chapters already show the members' side |
| A5 | Provider keys on camera | A **filming-only Anthropic key** you made for the shoot, kept off the repo in a private scratchpad file and typed into the Quick start key field by the rig; the field is blurred in the edit as well. **Revoke it after the shoot** | Quick start checks the key with the provider, so a fake key can't pass. The everyday Anthropic key never goes on screen |
| A6 | Google and Microsoft client setup | The deck side is filmed with your existing OAuth client (project 570068157586). The client ID and secret are pasted by the rig, then blurred. Google Cloud Console's own steps are an on-screen checklist card, not filmed | Google's console is your account's UI. The deck's form is the part admins get wrong |
| A7 | Emails the admin sends (invites, approvals, feedback, update notices) | **Maya Novak's demo Google account** (`maya.novak.captain@gmail.com`, from the user video's Chapter 17) is also Lena's mailbox on the demo deck, so the sender shows as that address. Invites go to that same inbox, so the arrival can be filmed, and imported emails to and from the members fill Activity's Gmail bar | Every one of these sends from the admin's own mailbox; there's no SMTP. One demo account is enough |
| A8 | History for Usage, Activity and Audit | Seeded on the throwaway deck before recording: real agent runs for the audit register, plus 30 days of usage and activity for the members | These pages are empty on a new deck, and a real month can't be waited for |
| A9 | Updates on camera | The demo deck runs from a throwaway clone, whose upstream is a local repository two commits ahead. The real update runs: the test start, the countdown, the restart | A real update is the only honest way to show the countdown and rollback guard |
| A10 | BotPort | A bonus, recorded only if a hub is available (yours, or one we start for the shoot) | It needs a second deck and a hub |
| A11 | Length | Like the user video: each chapter is its own 2–5 minute video, with an **Essentials** path marked ★ | Short chapters can be re-shot one at a time |

## The chapters

★ = Essentials path (12 chapters, about 42 minutes). The 17 chapters run about
60 minutes, plus 2 bonuses.

Each chapter lists: **Goal** (what the viewer can do afterwards), **Shows**,
**Demo state** (what must already be on the deck), and **Watch out** (where
the narration warns about an environment setting or a limit of the feature).

### Part 1: Setting up

**1 ★ What an admin does** (1.5 min)
- **Goal:** know what the admin's job is and how the series is laid out.
- **Shows:** a montage. The console's Overview with its checklist; a tier set published; an invite going out; Maya's user view; the audit register; an update's countdown.
- **Demo state:** the fully set-up deck, with every later chapter's state on it.

**2 ★ Starting a deck** (4 min)
- **Goal:** get a team deck running and become its admin, or start the desktop app.
- **Shows:**
  - a terminal: `pip install captain-claw`, the `.env`, then `flight-deck`;
  - a card listing the variables a team deck needs: `FD_PUBLIC_URL`, `FD_JWT_SECRET`, `FD_DATA_DIR`;
  - the sign-in page on an empty deck → **Create account** → the first account becomes the admin, and lands on **Models**;
  - the desktop app's first launch ("Setting up Captain"): a one-person deck, no sign-in, you're the admin.
- **Demo state:** an empty folder and a fresh virtual environment; the desktop app not yet installed (or its first-run screens recorded once).
- **Watch out:** start the deck from the same folder every time, or set `FD_DATA_DIR` (N3). Sign-in is on by default; turning it off makes anyone who reaches the port an admin.

**3 ★ The admin console** (2.5 min)
- **Goal:** find your way around the console, and between it and the user view.
- **Shows:**
  - the sidebar, with its **Start** and waitlist badges;
  - **Overview**: the needs-you rows, the tiles, **Set up the deck**, **This machine**, **Quick actions**;
  - **Switch to user view** / **Switch to admin view** (apps), and the shield icon on the web;
  - your own agents in the user view, which aren't confined.
- **Demo state:** a deck with the checklist half done; one waitlist application; one Telegram request.

**4 ★ The team's models** (5 min)
- **Goal:** give the whole team working models and keys.
- **Shows:**
  - **New tier set** → **Quick start**: a provider, its key (checked), what each kind of work runs on → **Create**;
  - the tier editor, and **One model for all**;
  - **Designs teams in Agent Forge**, and **Extra keys for agents**;
  - **Team API keys**;
  - **Publish to team** → "the team now runs on this set"; then a change, **Team · changed**, **Publish changes**.
- **Demo state:** no tier set yet; a filming-only key (A5).
- **Watch out:** publishing puts the set's keys, extra keys included, into everyone's agents (F8).

**5 ★ Naming the deck, and what every agent knows** (2.5 min)
- **Goal:** make the deck look like your firm's, and give every agent the basics.
- **Shows:**
  - Settings → **Branding**: logo, **Instance name**, **Short description**, **"Powered by Captain"**, and the sign-in page after;
  - **Deck-wide profile defaults**: **Company**, **Instructions for everyone**, with "no restart", and how members see it read-only under Profile → **Deck-wide**.
- **Demo state:** a Northwind logo file.

### Part 2: People

**6 ★ Bringing in your team** (5 min)
- **Goal:** get people onto the deck the way that suits you.
- **Shows:**
  - **Invite by email** → role, kiosk, personal note → **from Gmail** → Maya's inbox gets it; then a link-only invite → **Copy link**;
  - the invite list: **Pending / Expired / Accepted**, **Resend**, **New link**;
  - **Add user** with **They choose their own password at first sign-in**, which sends no email;
  - **Sign-up** → **Take waitlist applications**; an application → **Approve & email**, **Reject**;
  - the sign-in page's three modes: waitlist, closed, open (`FD_REGISTRATION_OPEN`, which needs a restart).
- **Demo state:** Lena's Gmail connected (A7); one expired invite; two waitlist applications.
- **Watch out:** without `FD_PUBLIC_URL`, invite links point at localhost.

**7 ★ Looking after accounts** (4 min)
- **Goal:** keep the member list in order.
- **Shows:**
  - filters and badges: temporary password, kiosk, crew, daily limit reached;
  - **Plan** and **Role**;
  - **Set password**, with **Sign them out everywhere**, which is the only way to sign someone out;
  - **Agents of {name}**: start, stop or set up a member's agent for them;
  - **Delete**.
- **Demo state:** eight members in varied states; Jonas with a stuck agent.
- **Watch out:** you can't change your own role. Acting for someone is logged.

**8 ★ The user view, and the team's agents** (3 min)
- **Goal:** decide what members see, and how their agents run.
- **Shows:**
  - Settings → **Kiosk mode**: **Off / Everyone / Selected users**, **New users start in kiosk mode**, and a member's kiosk switch on Users;
  - **Put idle agents to sleep**, and **Docker containers**;
  - **Agent files**: the deck's signing fingerprint, **Decks this one trusts**, **Only take files signed by…**.
- **Demo state:** kiosk mode on Selected users; an agent asleep.
- **Watch out:** kiosk mode reaches signed-in members within about 15 minutes. It's a layout, not a security boundary (N2).

**9 Plans, limits and spend** (4 min)
- **Goal:** keep usage and cost where you want them.
- **Shows:**
  - **Usage & limits**: the tiles, **Today, by person**, **Model spend** by person and by kind of run;
  - **Plan limits** → **Save limits**;
  - **Let users bring their own API keys**;
  - on Users: **Reset today**, **Give 1 / Take 1**, and bulk **Give free resets…** with a cap;
  - **Recent activity**.
- **Demo state:** 30 days of seeded usage (A8); one member at the daily limit.
- **Watch out:** limits are off on the desktop app's deck.

**10 Keeping in touch** (3 min)
- **Goal:** see who's using Captain and reach the ones who aren't.
- **Shows:**
  - **Activity**: **Active this week / Quiet / Never started / Not written to**;
  - the Gmail bar, a row's **Details**;
  - **Write** → **Ask for feedback**, and **Mark as written** for a phone call.
- **Demo state:** seeded activity (A8); Lena's Gmail with a few emails to and from members (A7).

### Part 3: What agents start from

**11 ★ Archetypes for your team** (5 min)
- **Goal:** give the team ready-made agents for your firm's work.
- **Shows:**
  - **Generate a group**: a brief and Northwind's service sheet attached → **Draft the group** → review → **Write N sets of instructions** → **Publish to everyone**, and Maya's New agent picker showing it;
  - the warning about legal, medical and financial text;
  - **Forge from documents**, briefly;
  - editing a company archetype ("Changes reach everyone"), and **Remove this group for everyone**.
- **Demo state:** a tier set published; Northwind's service sheet.
- **Watch out:** **New archetype** makes a private one (F2).

### Part 4: Connections for everyone

**12 ★ Google and Microsoft for the team** (4 min)
- **Goal:** let everyone connect their own Google or Microsoft account.
- **Shows:**
  - a card with Google Cloud's steps (A6);
  - Connections → Google: **Client ID**, secret, **Requested scopes** and their badges, the redirect URI → **Save credentials**;
  - what members see now: "Your admin already set up Google for everyone…";
  - Microsoft 365's app registration, briefly;
  - a card with the kill switches (`FD_GMAIL_SEND`, `FD_IMAP_SEND`, …).
- **Demo state:** the OAuth client from Chapter 17 of the user video.
- **Watch out:** changing the client ID or scopes disconnects everyone.

**13 The team Telegram bot and WhatsApp** (3 min)
- **Goal:** give the team one Telegram bot, and decide on WhatsApp.
- **Shows:**
  - **Team Telegram bot**: the token, **On**, **Approve requests automatically**;
  - a request → **Approve**;
  - **Telegram inbox**;
  - WhatsApp Web: **Allow WhatsApp Web** / **Turn off** (experimental).
- **Demo state:** the team bot (D6 of the user video); one waiting request.

**14 Shared tools and keys** (3 min)
- **Goal:** give everyone the same tools and keys.
- **Shows:**
  - an MCP server → **Share with everyone**, the **Deck-wide** badge, a stdio server;
  - **Jev team key** and **Soniox team key**: a member's own key still wins.
- **Demo state:** one HTTP MCP server and one stdio server.

**15 Crew and custom tools for the team** (4 min)
- **Goal:** let chosen people use coding agents, and run custom tools safely.
- **Shows:**
  - on Users: **Crew — coding agents run for them**, which CLIs, **At once**, **Terminal**, and **I trust {name} with this server**;
  - what an admin's own Crew can do: **A folder here**, **An app that runs**;
  - Settings → **Custom tools**: the switch, **Approve tools shared with everybody**, **Run tools only in the sandbox**;
  - a pending tool → **Approvals** → **Approve**.
- **Demo state:** Crew set up as in the user video's Chapter 23; one custom tool offered to everybody.
- **Watch out:** approving Crew trusts someone with the server itself. The sandbox is Linux-only.

### Part 5: Keeping it running

**16 ★ The audit register** (3 min)
- **Goal:** see everything your team's agents did, and prove nothing was removed.
- **Shows:**
  - **Integrity** → **Check now**;
  - **Tool calls**: filtered by person, agent and tool, then exported as CSV;
  - **Keep tool calls for**, and **Register history**.
- **Demo state:** real agent runs on the deck (A8).

**17 ★ Updating the deck** (3 min)
- **Goal:** move to a new version safely.
- **Shows:**
  - **Check now** → **2 new commits** → **Update now** → **Stop them after the countdown**;
  - the countdown members see;
  - the restart, and "updated";
  - **Automatically**: **Off / Tell me / Install by itself**;
  - the desktop app's **Check for Updates…**.
- **Demo state:** the staged clone and upstream (A9).
- **Watch out:** a deck that isn't a git checkout can't update itself. The deck tries the new version first and rolls back if it doesn't answer.

### Bonus

**B1 Connecting decks with BotPort** (3 min, only with a hub, A10): the join code, **Connect to BotPort**, **Exposed agents** and the limits on them, **Network** and **Activity**.

**B2 Admin-only extras in the user view** (2 min): **Captain Swarm**, **Link a folder** from the server, and Crew's **An app that runs**.

## Fix before filming

These would show on camera, wrong or confusing. Each one is marked in the inventory.

| # | What's wrong | Where | Chapter | Proposed fix |
|---|---|---|---|---|
| F1 | On the desktop app's deck (no sign-in), console Settings saves but the server ignores it: the branding reverts after a reload, **Name the deck** goes back to undone, and **Docker containers** does nothing | `server.py:10394, 10420, 3623` | 2, 5, 8 | Read the stored config on a no-sign-in deck too |
| F2 | **New archetype** makes a private archetype under a header that says these are "what your team can create"; a hand-made one can't become a company archetype | `ArchetypesPage.tsx:163`; `archetype_routes.py:206` | 11 | A **For everyone** choice in the editor (or **Publish to everyone** on a card), and an accurate header |
| F3 | **Storage (MB)** is shown and editable but nothing enforces it; **Requests a minute** is checked only when an agent starts; the limit message says "Upgrade your plan", which members can't do | `UsageConsole.tsx:22`; `server.py:3630`; `rate_limiter.py:186` | 9 | Enforce it or drop the row; say what the limit counts; "ask your admin" |
| F4 | **Delete** leaves the member's agents running | `admin_routes.py:228-285` | 7 | Stop and remove their agents with the account |
| F5 | Pointers to the old pages: "(Admin → Settings)" under the kiosk switch; Telegram's "Admin → Integrations"; custom tools' "An admin turns them on under Settings"; the Profile hint "Settings → Switch to admin view → Profile → Deck-wide" | `deckConfig.ts:59`; `TelegramConnection.tsx:166`; `CustomToolsPage.tsx:135`; `external_tools_routes.py:29`; `ProfilePage.tsx:515` | 5, 8, 13, 15 | Name the console pages: **Admin console → Settings**, **→ Connections** |
| F6 | An empty deck greets the first person with "Welcome back", and nothing says the first account becomes the admin | `LoginPage.tsx:11, 95-99` | 2 | A first-run heading: "Create the admin account" |
| F7 | Settings: **Take waitlist applications** stays switchable while sign-up is open; doubled headings ("Custom tools" twice, "Agent files" over "Signed files") | `SettingsConsole.tsx:103-120, 196`; `AgentBackupsDialog.tsx:231` | 6, 8, 15 | Disable it, with the reason; one heading each |
| F8 | The publish confirm mentions API keys, but **Extra keys for agents** go to the team too | `ModelsPage.tsx:115-118` | 4 | Say both |
| F9 | Approving from the waitlist can't choose kiosk (the API can); an invite's **Personal note** is silently dropped with link-only delivery | `admin_routes.py:298`; `invite_routes.py:614` | 6 | A kiosk choice on approve; hide the note for link-only |
| F10 | Small mismatches on screen: the **Invitations** count includes expired ones; **Keep tool calls for** takes under 7 days, which the server refuses; Updates says "2-minute" whatever the setting; Activity says "never stored" but caches for 10 minutes; Crew approval shows when `FD_CREW` is off | `InvitesAdmin.tsx:133`; `AuditConsole.tsx:153`; `UpdatesConsole.tsx:182`; `user_activity.py:74`; `UsersAdmin.tsx:373` | 6, 10, 15, 16, 17 | Fix each line |
| F11 | **Reset today** wipes that day's "Typed" count on Activity | `user_activity.py:5-7` | 9, 10 | Keep the typed count apart from the allowance |

**Not on camera, but worth fixing** (inventory §17):
- **N1** shows the host's ChatGPT account to every member. That's a privacy leak, and I'd fix it first.
- **N2:** kiosk mode and the forced password change are enforced only in the browser.
- **N3:** the data folder follows the start folder.
- **N5:** endpoint team keys have no UI.
- **N9:** there's no suspend, no plain sign-out, and no per-user limits.

## Phase 2: how each chapter gets made

Each chapter is made the same way as the user video (`user-video-plan.md`, "Phase 2"):
- a folder `docs/tutorial/admin/NN-slug/` with `synopsis.md` and `script.md`;
- scenes in `flight-deck/e2e/tutorial/scenes/`, recorded by the same rig, as **Lena**, the deck's admin;
- the rig's `PEOPLE.admin` gets her name.

**New for the admin video:**
- **A seed** (`seed_admin.py`): about eight members on mixed plans; a month of usage and activity; invites (one expired); waitlist applications; a Telegram request; a custom tool waiting for approval.
- **Lena's demo Google account** (A7), connected off camera.
- **A staged update** (A9): a clone and a local upstream two commits ahead.
- **Chapter 2's terminal** recorded as a screen capture of a real shell, on a throwaway folder.
- **Keys and secrets:** a filming-only key (A5); the client ID and secret pasted by the rig and blurred (A6).

**Order of work after approval:**
1. Fix what you approve from F1–F11.
2. The seed and Lena's account.
3. The Essentials chapters (2, 3, 4, 5, 6, 7, 8, 11, 12, 16, 17), then 9, 10, 13, 14 and 15, then the bonuses.
4. The Chapter 1 montage last.

## Not in this plan

- The full Flight Deck's admin pages: the Admin Panel, Users, System Processes, Agent Folders, and Hosting and Library as pages (inventory §16).
- Server deployment: HTTPS, reverse proxies, Docker, backups of the data folder, and the full environment-variable reference (`docs/team-deployment.md`).
- Payments and agent sharing, which are deck-wide environment flags rather than admin screens (agent sharing is in the user video, Chapter 12).
- Final editing, music and voice-over.
