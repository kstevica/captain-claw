**Captain for Mac** is a menu-bar app that sends what's on your screen to one of your agents, from any app. From this version, your agents can also work the apps on your Mac, when you allow it.

**Agents that work your Mac need Flight Deck 0.9.5 or newer.** Asking about your screen works from 0.8.8.

## What's new since 0.1.1

- **Agents can use this Mac.** Ask an agent to do something in an app, and watch it press, type, pick menu commands, drag and scroll. It's off until you turn it on in **Settings → Hands**.
- **You stay in charge.** Your Mac asks you for each app: **Never**, **Only now** or **Always**. It asks again before an agent sends, deletes, pays or installs. Click in the window yourself and the agent pauses. Press Esc twice to stop it. Password managers, System Settings and password fields are never an agent's to use.
- **Turbo** does short requests in seconds. **Live view** sends pictures of a window that changes by itself. **Away mode** lets a task from your phone or a schedule use the Mac. All three are off until you turn them on.
- **Record what I do.** Show a task once, and an agent does it again with what changes each time.
- **Voice.** Say the task, and hear a sentence when it's done. Your deck's Soniox key can do the listening and speaking instead of the Mac.
- **Go live.** Stream the window an agent works to Twitch, YouTube, Facebook or any RTMP address.
- **Settings** has pages, a search and an overview. The panel keeps its size, **Select application** picks another window, and the agent list is grouped into Active, Asleep and Turned off.
- **Updates.** The app tells you when your deck hands out a newer version. Nothing installs itself.

Every setting is explained in the [devices guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/devices-and-channels.md#captain-for-mac).

## Install

1. Download **Captain-for-Mac-0.2.0.zip**, unzip it, and move **Captain for Mac** to Applications. It runs on macOS 14 or later, Apple silicon or Intel.
2. The app isn't signed with an Apple certificate or notarized yet. If macOS won't open it, go to System Settings → Privacy & Security and press **Open Anyway**.
3. Allow **Accessibility**. Screen Recording and Microphone are needed only for screenshots, pictures of a window and voice.
4. In **Settings → Flight Deck**, type your deck's address, press **Connect**, and approve the code in Flight Deck.

**Updating from 0.1.1?** Quit Captain, replace the app in Applications and open it. macOS ties permissions to the build, so it asks for them again.

The build is universal (arm64 and x86_64) and signed ad hoc. The SHA-256 is in `Captain-for-Mac-0.2.0.zip.sha256`. `Captain-for-Mac.zip` is the same file under a fixed name, which decks link to.
