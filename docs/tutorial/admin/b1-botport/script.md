# Admin B1 · Connecting decks with BotPort: script

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | BotPort: **Status** Off | — | BotPort connects Flight Decks, so agents on one can work with agents on another. This deck isn't on the network yet. | 5 | Status |
| 2 | **Join code** pasted → "Filled in for northwind" → **Connect to BotPort** → the hub address → **Save** | Paste; click | The hub's admin gives you a join code. Paste it, and the address, name, key and secret fill in. Turn it on, and save. | 8 | The join code; the hub address |
| 3 | **Status**: Connected, `northwind`, the hub | — | Connected. | 3 | Status |
| 4 | **Exposed agents**: Research Assistant → **Only these decks** `lindqvist` → **Remote tasks at once** 2 → **Longest remote task** 600 → **Tools remote requests may not use** `shell, scripts` → **Save** | Click; type | Choose what other decks may use: only the Research Assistant, only from Lindqvist's deck, two at a time, ten minutes at most, and no shell or scripts. | 18 | The agent; the tools |
| 5 | **Network**: Lindqvist Logistics, **Route Planner@lindqvist** | Point | Network shows the other decks and the agents they share: here, Lindqvist's Route Planner. | 5 | Network |
| 6 | **Activity** | Point | Activity counts the work done for others, and asked of them. | 4 | Activity |
| 7 | BotPort | — | A remote request always runs in its own lane, never sends email, and can't reach back into the network. | 5 | — |

**Total:** about 48 seconds of narration.

## Recorded

Recorded on 9 November 2026 (`.out/b1-botport/clip.mp4`, 0:48): beats 1 0:00, 2 0:05, 3 0:13, 4 0:16, 5 0:34, 6 0:39, 7 0:43.

Saving the exposed agents reconnects the link: the scene waits for Connected again before Network. Activity's **Connects** counts every take since the deck started; nothing has crossed the link, so the work counters are 0.
