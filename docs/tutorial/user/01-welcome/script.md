# 1 · Welcome to Captain: script

Each row is one beat: what's **on screen**, what the recording **does**, and
the **narration** (about 140 words a minute).

| # | On screen | From | Narration | ~s |
|---|---|---|---|---|
| 1 | The Research Assistant's answer arrives: a chart of monthly prices | Ch 5, 0:31 | This is Captain: AI agents that work for you. Ask one, and it does the work. | 6 |
| 2 | The File library: summarised files from every agent | Ch 13, 0:05 | Everything they make is kept, summarised, and easy to find. | 6 |
| 3 | The Taskboard: Needs me, Waiting on others | Ch 15, 0:09 | Everything they were asked to do is on one board, so nothing slips. | 6 |
| 4 | The Line: what the agents did on their own | Ch 16, 0:16 | What they do on their own reaches you on the Line. | 6 |
| 5 | The same agent answering on a phone | Ch 19, 0:25 | And they're with you on your phone. Let's start: getting in. | 6 |

**Total:** about 30 seconds of narration on the 30-second montage. Add the series title and the chapter list over beat 1, or after the montage.

## Notes for the build and the edit

- `make_montage.sh` cuts the five segments (six seconds each, faded) from `.out/`, and writes `.out/01-welcome/clip.mp4`. Re-run it after re-taking any of those chapters.
- The phone take (1170×2532) is centred on a dark 1920×1080 frame.
