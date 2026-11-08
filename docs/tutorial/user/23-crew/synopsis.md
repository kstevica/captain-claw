# 23 · Crew: coding agents working for you

**Length:** about 2 minutes · **Part 7: Building with Crew and custom tools**

> Crew needs an admin first: they approve it for your account, and which coding agents you may use.

## Synopsis

**Crew** hands coding jobs to real coding agents (Claude Code, Codex, OpenCode, Crush, Pi) and lets you decide whether their work lands:

- **The overview:** what's working, what needs you, what's ready to look at, and your live sites. Projects are on the left, each with its tasks.
- **Logins:** each coding agent runs on your own account. Claude Code needs a token (`claude setup-token`) or an Anthropic key. A GitHub token lets Crew clone, push and open pull requests for you; the coding agent itself never sees it.
- **New task:** what to do (paste a screenshot if it helps), who does it, which model, where (a project, or a repository address), and what kind: **Change the code**, or **Only look, and report**.
- **Watching:** the Activity shows each command it runs and what it says. You can steer it while it works.
- **What changed:** what git shows, not what the agent says: the **Changes** diff, the **Files**, and its report.
- **Your call:** **Merge into main**, **Open a pull request**, or **Discard**.
- **A report:** an "Only look" task changes nothing and reports what it found.

## By the end, you can

- Give a coding job to a coding agent.
- Check exactly what it changed.
- Merge it, open a pull request, or throw it away.

## Before you watch

Your admin approved Crew for you (the Users page).

## Good to know

- Each task works in its own copy of the project, so nothing lands until you merge it.
- A coding agent runs with a shell on the deck's computer, which is why an admin has to approve it.
- Results also appear in Shared folders, under `crew/`.

## Demo state (for the recording)

- Maya is approved for Claude Code. Her login is the team's Anthropic key, saved through the API, never on screen (`crew.cjs`). Claude Code runs on Haiku.
- Before recording, two real tasks have run: one made the project's page and was merged; one is a look-and-report task. The filmed task is a third, live run.
