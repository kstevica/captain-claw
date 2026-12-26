**Captain for Windows** is a small app beside the clock. It sends what's on your screen to one of your agents, from any app, and lets your agents work the apps on your PC when you allow it. This is its first release. It has the same version number as Captain for Mac, because the two do the same things.

**It needs Flight Deck 0.9.5 or newer.** It isn't the desktop Flight Deck installer: it connects to a Flight Deck you already have.

## What it does

- **Ask about your screen.** Hold **Right Ctrl** for 3 seconds, or click the icon by the clock. Captain reads the window in front of you, your selection first, and sends it with what you type or say. Copy the answer, or paste it back where you were.
- **Agents can use this PC.** Ask an agent to do something in an app, and watch it press, type, pick menu commands, drag and scroll. It's off until you turn it on in **Settings → Hands**.
- **You stay in charge.** Your PC asks you for each app: **Never**, **Only now** or **Always**. It asks again before an agent sends, deletes, pays or installs. Click in the window yourself and the agent pauses. Press Esc twice to stop it. Password managers, Windows' settings, administrator prompts and password fields are never an agent's to use.
- **Turbo**, **Live view** and **Away mode** are there too, and off until you turn them on.
- **Record what I do.** Show a task once, and an agent does it again.
- **Go live.** Stream the window an agent works to Twitch, YouTube, Facebook or an RTMP address of your own.

Every setting is explained in the [devices guide](https://github.com/kstevica/captain-claw/blob/main/docs/guide/devices-and-channels.md#captain-for-windows).

## Install

1. Download **Captain-for-Windows-0.2.0.zip**, unzip it anywhere you like, and open **Captain for Windows.exe**. Nothing is installed.
2. The app isn't signed with a certificate yet, so Windows warns before it opens. Choose **More info → Run anyway**.
3. In the settings, open **Flight Deck**, type your deck's address, press **Connect**, and approve the code in Flight Deck.

## Good to know

- It's for 64-bit Windows and has been tried on Windows 11. It's meant for Windows 10 22H2 too, but hasn't been tried there.
- Voice needs a Soniox key on your deck. Without one, Windows' own dictation (**Win+H**) works in the task field.
- Handing a web page over to Captain for Chrome works from the Mac app only. On a PC, the agent works the browser's window itself.
- Going live hasn't been tried with a real streaming service yet, only with a test server.

The SHA-256 is in `Captain-for-Windows-0.2.0.zip.sha256`. `Captain-for-Windows.zip` is the same file under a fixed name, which decks link to.
