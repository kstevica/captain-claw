# 19 · Captain on your phone: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute). UI labels in bold, as on screen.

| # | On screen | Action | Narration | ~s | Callout |
|---|---|---|---|---|---|
| 1 | The phone layout: the Line, three agent cards, **New agent** | Cursor rests | Everything you've seen works from your phone too. | 4 | — |
| 2 | The header: bell, Line, Taskboard, Scheduled, Library, Data, Folders, Info, Settings | Callout | Every tool is in the header. | 3 | The header |
| 3 | An agent card: power, ⋯ → the agent's menu as a sheet | Tap ⋯; close | Each agent is a card, with its power switch and its menu. | 6 | The card |
| 4 | The Research Assistant's chat (lanes, **New**, Topics, queue); "Which of these prices changed since last month?" → "Two changed: Swapfiets went up and Rebike came down." | Tap; type; send | Tap one to chat. Lanes, topics and the queue are all here. | 15 | — |
| 5 | The folder icon → **File library** for this agent: the comparison, with its summary and tags | Tap; close | Its files are a tap away, with what's in them. | 8 | — |
| 6 | The queue, full screen (**Chat** · **Queue**) | Tap; close | The queue opens full screen. | 5 | — |
| 7 | ⋯ → the menu sheet; closed; **Back to agents** | Tap; close; tap | And back to your agents. | 7 | — |
| 8 | **Scheduled tasks** from the header, full screen; closed | Tap; close | Tools open full screen, and close back to where you were. In the Android app, your phone's Back button closes things in order, and **Settings → Switch deck** moves between decks. | 11 | — |
| 9 | The agent cards | Cursor rests | Your agents, in your pocket. Next: what else can reach them. | 5 | — |

**Total:** about 50 seconds of narration, a 1-minute chapter (add the Android app's own shots, if recorded, to beat 8).

## Notes for the build and the edit

- **Deck:** `TUTORIAL_KEY_FILE=… SCENES=19 run.sh`, with the phone form (`form: 'phone'` in the scene, recorded at 1170×2532).
- **Closing things:** with Escape. In a browser, `Back` leaves the page, so the phone's Back button is narrated, not filmed (beat 8).
- **Beat 5:** without a real model, the File library says "Couldn't summarise it", hence the key.
- **The Android app** (Back closing things in order, **Settings → Switch deck**) needs a device or emulator recording, added in the edit.

## Recorded

`.out/19-captain-on-your-phone/` (`TUTORIAL_KEY_FILE=… SCENES=19 run.sh`), 1:01. No cuts needed.
