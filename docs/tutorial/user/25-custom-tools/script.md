# 25 · Custom tools: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Some jobs a model does badly: exact counts, dates, sums. That's what custom tools are for. | 5 | — |
| 2 | **Settings** → **Custom tools**: **Mine**, **Shared with me**, **Everybody**; "No custom tools yet" | Click ×2 | Small programs, built by Crew's coding agents, that your agents call and that get it right every time. | 10 | The tabs |
| 3 | **New tool**: "working-days", "Count the working days between two dates, skipping weekends and Danish public holidays." → **Check it** | Click; type ×2; click | Name it, and say what it should do in a sentence or two. | 14 | — |
| 4 | **Check it and build**: **What the check changed** (the holidays listed, the edge cases); **The spec the coding agent gets** | Wait; callouts | The check turns that into a full spec: it fills the gaps, lists the holidays, and shows exactly what the coding agent gets. You can edit it. | 23 | What the check changed; The spec |
| 5 | **Build it** → "Claude Code is building…"; Danish working days counter, **Not published** | Click; wait (cut) | **Build it**: a coding agent writes the tool, its tests and its examples. | 180 → 6 | — |
| 6 | Crew → **Build custom tool working-days** → **Merge into main** → "Merged into main." | Click ×3 | When it's done, you approve its merge in Crew. | 16 | Merge into main |
| 7 | **Custom tools**: **Live** | Click ×2 | Every test and example passed, so it's live. | 14 | Live |
| 8 | The tool sheet: **Try it**: 2026-12-21 to 2026-12-31 → **Run** → working_days 8, the holidays skipped | Click; type ×2; click | **Try it**: the working days between the 21st and the 31st of December. Eight, skipping Christmas and the weekend. | 9 | — |
| 9 | **Versions**, **Change it**, **Offer it** (**People…**, **Everybody on this deck**) | Callouts | Every version is kept. **Change it** sends it back to a coding agent, to add something or fix a failure. And **Offer it** shares it with people, or with everyone on the deck. | 7 | Versions; Change it; Offer it |
| 10 | The tool sheet | Cursor rests | Your agents can now use it in any chat. That's the user guide: thanks for watching. | 6 | — |

**Total:** about 1 minute 40 seconds of narration, a 2-minute chapter (the build's wait cut).

## Notes for the build and the edit

- **Deck:** `KEEP_RUN=1 TUTORIAL_KEY_FILE=… SCENES=25 run.sh`, on the deck scene 23 left. Setup switches Custom tools on (`external_tools_enabled`).
- **Restoring the deck:** a live tool's version folder is read-only, so `chmod -R u+w .run/fd-data/external_tools` before restoring from a copy.
- **A first take failed to publish:** the coding agent wrote a `tool.json` description over the 600-character limit, and nothing had told it the limit. Fixed in [kstevica/captain-claw#481](https://github.com/kstevica/captain-claw/pull/481) (merged); this take is that fix's live test.
- **Beat 8:** the optional `include_start` and `include_end` checkboxes show unticked, although their default is true. The run uses the default (both ends counted). A small product note.
- **Not shown:**
  - **Your agents suggest** → **Build it**;
  - **Shared with me** → **Add** from a second member;
  - **Run as** an agent, **Your secrets for it**, **Tools it runs**, **How it's used**;
  - an agent using the tool in chat;
  - a tool asking a question mid-run.

## Recorded

`.out/25-custom-tools/` (`KEEP_RUN=1 TUTORIAL_KEY_FILE=… SCENES=25 run.sh`), 4:43. Cut the build's wait, from about 0:55 to `5x` at 3:50, which leaves about 1:50.
