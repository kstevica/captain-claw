# 20 · Captain beyond the deck: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The deck | Cursor rests | Your agents can be reached from outside the deck, too. | 4 | — |
| 2 | **Settings** → **Connections** → **Browser**: **Captain for Chrome** (download, Developer mode, this deck's address, the code; what it can ask); **Captain for Mac** (hold **fn**) | Click ×3 | **Captain for Chrome** sends the page you're on to an agent: summarise it, pull out the data, draft a reply. **Captain for Mac** reads what's on your screen when you hold the fn key. | 16 | Chrome; Mac |
| 3 | **MCP Servers** → **Agent access for Claude (MCP)**: the address for Claude Desktop and claude.ai; the command for Claude Code; "my-laptop" → **Generate token** → "Copy this token now — it won't be shown again." | Click ×2; type; click | Claude can work with your agents too: Claude Desktop with one address, Claude Code with a token you generate here. It's shown once, so copy it now. | 16 | Claude Desktop; Claude Code |
| 4 | **Add MCP server**: "docs", https://docs.example.com/mcp, **Allowed agents** | Click; type ×2 | Add another service's tools by their address, and choose which agents may use them. | 11 | Allowed agents |
| 5 | **Systems**: **How a system connects**; **New link** → "Shop orders", "For each new order, check the stock table and reply with the delivery date." → the key, shown once; **Shop orders** in the list | Click; click; type ×2; click | And **Systems** link a CRM, a shop or a monitoring tool to one of your agents, each with its own key and its own conversation. What it sends is content, not instructions: the agent goes by yours. | 21 | How a system connects |
| 6 | Connections | Cursor rests | That's how your agents reach beyond the deck. Next: your profile and account. | 5 | — |

**Total:** about 1 minute 10 seconds of narration, a 1¼-minute chapter.

## Notes for the build and the edit

- **Deck:** `SCENES=20 run.sh`.
- **Beats 3 and 5:** the token and the key are real, for a throwaway deck that's wiped after the take. Blur them if you prefer.
- **Beat 4:** the server isn't saved (**Test connection** would fail on a made-up address).
- **Not filmed:**
  - the extension's pairing and a clipped page;
  - the Mac app;
  - Claude using the token;
  - a voice device.

  These need the apps and a device on the recording machine, and are added in the edit.

## Recorded

`.out/20-beyond-the-deck/` (`SCENES=20 run.sh`), 1:15. No cuts needed.
