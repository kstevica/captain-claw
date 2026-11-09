# Admin 14 · Shared tools and keys

**Length:** about 3 minutes · **Part 4: Connections for everyone**

## Synopsis

Give everyone the same tools and keys, from **Connections**.

**MCP servers:**
- Everyone's MCP servers are their own: only their agents use them, and only they see them.
- The **For everyone on this deck** card lists yours. **Share with everyone** turns one deck-wide: every user's agents may use it (within the agents it allows), and only admins can change it. **Stop sharing** takes it back.
- A shared server shows **Deck-wide** in the list, next to how many tools it has.
- **stdio** servers run a command on the deck's own machine, so only an admin can add or change them. Name it, give the command (and its arguments and environment), tick **Share with everyone on this deck**, and **Save server**. **Test** starts it and lists its tools.

**Team keys:**
- **Jev team key** (legal research) and **Soniox team key** (speech-to-text and voices): **Share** one key with everyone. The deck checks it with the provider first.
- Everyone without a key of their own uses the team key, and calls are billed to it. A member's own key always wins.
- **Replace** or **Stop sharing** at any time.

## By the end, you can

- Share an MCP server's tools with the whole team.
- Add a stdio server, and share team keys for Jev and Soniox.

## Before you watch

Chapter 3 (the admin console).

## Good to know

- An MCP server that signs in with OAuth acts, when shared, as the account that signed it in. The share box warns about this.
- Agents never see the Jev or Soniox key: the deck makes the calls for them.

## Demo state (for the recording)

The admin deck after Chapter 13. `run.sh` serves the tender portal's MCP server (`demo_mcp.py`, HTTP, at `tenders.northwind.localhost:26993`) and puts `bin/` on the deck's PATH, so the handbook's stdio server is the command `northwind-handbook-mcp`. `fake_apis.py` answers Jev's and Soniox's key checks, so the keys typed on camera are demo values. The scene's setup leaves the tender portal as Lena's own private server, with no handbook server and no team keys.
