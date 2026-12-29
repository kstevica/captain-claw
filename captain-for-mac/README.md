# Captain for Mac

What's on your screen, to one of your agents — from any app, not just the
browser. The Mac sibling of Captain for Chrome (`browser-extension/chrome/`);
it uses the same deck API (`/fd/clip/*`, `captain_claw/flight_deck/browser_clip.py`).

## Get it

Download it from GitHub — [Captain for Mac releases](https://github.com/kstevica/captain-claw/releases?q=mac-v&expanded=true)
(tags `mac-v*`, e.g. [`mac-v0.2.0`](https://github.com/kstevica/captain-claw/releases/tag/mac-v0.2.0)), or from your
deck: Connections → Browser → Download Captain for Mac (the deck's own build when it has one, else that release).
It needs a Flight Deck 0.8.8 or newer.
Settings → About says which version you have and who signed it; when your deck hands out a newer one, the
menu says so ([Updates](#updates)).

## Use

- **Ask**: hold **fn** alone for 3 s (key and time in Settings → Trigger), click
  the menu-bar icon, or the optional floating button. A ring by the pointer
  fills while the key counts; any other key cancels it, so fn shortcuts keep
  working.
- Captain reads the front app: its window's text through Accessibility (on
  screen first, the rest of the window after), **your selection — what you
  mean**, what's under the pointer (and the line around it), a screenshot when
  Settings → What it reads asks for one, and the screen image's text (OCR) when
  an app doesn't share its text. Each shows as a chip; switch any off before
  sending, or look at what was read (the eye).
- Type the task, or say it (hold the key until the ring is full and talk, or click the mic; with
  "Send when I stop talking" a pause — or letting go of the held key once you
  said something — sends it). You can let go as soon as the ring is full and then talk. Empty = *Handle it*. One-click actions: Explain, Summarize, Draft a
  reply, Improve, Translate, What's wrong?, Make tasks, Remember, Save it.
- **Which agent gets it** is the name at the top of the panel. Its list is read again from Flight Deck each
  time you open it (what is known shows at once, the open list is redrawn with the answer), in three groups,
  each by name: Active, Asleep (the deck wakes one for a request) and Turned off.
- The agent's steps and answer show in the panel; **Copy** or **Paste into
  <app>** puts it back where you were; ask follow-ups about the same capture.
- **Tell the agent something while it works.** The message box stays in the panel during a run: what you write
  (or say) there goes into the agent's turn, which reads it at its next step. Nothing is stopped or begun again,
  and what you added shows among its steps ("You added: …"). Before the agent's turn has begun it waits for it;
  while the quick way works a request, the request goes to the full agent with what you added. A message that
  came too late to be read (the agent was already writing its answer) is sent by itself as the next message
  after a run that ended well, and waits in the box after one that was stopped or failed.
- **Select application**, always there. Captain reads the app that was in front when you called it, and that
  isn't always the one you mean (you look at one window while the keyboard is in another). The menu is in
  Captain's window in every state — while you write a request and after an answer — and lists the open apps:
  pick one and Captain reads that app's window afresh, without your leaving Captain to click it. What you had
  written stays. The app an agent last worked in is first in the list, marked. The list is read again
  whenever an app starts, quits, hides or comes forward and when Captain's window takes the keyboard, so a
  game you have just started is in it and an app you have closed is not; with it, the record of what was
  done on your Mac in the run on show is asked for once more, and "Paste into …" goes away with its app.
- **The app in hand moves with the agent.** When an agent goes to another app for a request, Captain's window
  says where it is now ("→ now in …"). A request you ask from Captain's own window afterwards is about that
  app, until you go to another one yourself.
- **Speech to text: this Mac or Soniox.** Settings → Voice → Speech to text: "This Mac (Apple)", or "Soniox,
  through Flight Deck" — what you say goes to your deck while you speak and from there to Soniox, with the
  deck's Soniox connection (the Mac holds no key), and the words come back as you go. The language is a hint;
  others are understood too. When the deck can't listen (no connection, no answer, a deck from before this),
  this Mac's own recognition takes over with everything said so far, and the panel says so. If listening breaks
  off midway, the words so far stay in the box and aren't sent by themselves (`Ear.swift`, `Voice.swift`).
- **Hear how it goes.** While an agent works on a task you asked by voice, Captain says its short notes on
  what it is doing ("Also say what the agent is doing" in Settings → Voice, on until you turn it off): one at a
  time, the newest when several came meanwhile. When the task ends, or waits for your answer on the Mac,
  Captain says one short sentence, two at most — the whole answer stays in the panel (Settings → Voice: never,
  when asked by voice, always). The voice is streamed: it begins while the line is still being made
  (`LineSound.swift`). **Esc** stops the voice, and the notes for the rest of that task. With "Stop talking when I speak" (off until you
  turn it on) and headphones **speaking** stops it too: while Captain tells how a task ended the microphone listens, its
  own words coming back are not taken for you, and what you said is put in the message box for you to
  send. Through speakers the microphone would hear Captain itself, so it never opens by itself there
  (`SoundOutput.swift`; an output macOS doesn't call headphones counts as speakers): hold the key or click the
  mic, which also stops the voice. The voice is your Flight Deck's (its Soniox connection; the spoken line goes there) and, where
  the deck has none or is slow, this Mac's own. A question on the Mac is answered with a click, never by
  voice. Dictating "stop" alone while a task runs stops it.
- Captures go to the **screen-clips** shared folder
  (`vfs:screen-clips/<day>-<app>-<title>/`: screen.md, selection.md,
  screenshot.png, clip.json) and into the agent's own chat, as your words.

## Settings

Menu-bar icon → **Settings…**. The pages are listed down the side, in four groups (set up, asking Captain,
agents on this Mac, more), with a search above them that finds a page by what is on it ("stream key",
"turbo", "login"). **Overview** comes first: it says in a line each how things stand (connected or not, what
macOS allows, the trigger, voice, whether agents can use this Mac, turbo, live view, away mode, the stream)
and has a button to the page that changes it. Every switch says in a line what it does; the long explanation
of a section is folded under "How this works". The window can be made larger, and **General → Text size**
(Small, Medium, Large, Larger) sets the size of the text in Settings as well as in Captain's window; the
value shown in a drop-down stays at the system's size.

`CaptainForMac --settings-picture <folder>` (debug build) lays every page out off the screen and writes a
picture of each, without changing what you set.

## Agents working this Mac

Off until you switch it on: **Settings → Hands → Agents can use this Mac**. With it on, the app keeps a
connection open to your Flight Deck (`/fd/clip/desk/ws`, `captain_claw/flight_deck/mac_hands.py`) and your own
agents can ask it to look at a window, find a control and work it. The Mac decides, not the deck:

- **App by app.** The first time an agent wants an app, a small window asks you: Never / Only now / For
  30 min / Always.
  Only a click of your own mouse answers it.
- **Or any app, without asking for each** (Settings → Hands, off until you turn it on at the Mac). It lifts
  that one question and nothing else: a step that can't be taken back still needs your yes, apps
  that run commands are still asked for one by one, a task that didn't start at the Mac (away mode) is still
  asked app by app, an app you answered Never for stays never, and what is never theirs stays so. The record
  says which apps were used this way.
- **Or no question before steps that can't be taken back** — "Don't ask before steps that can't be taken back", off
  until you turn it on at the Mac and confirm it. With it on an agent sends, deletes, pays and installs in the
  apps it may use without asking, also inside a batch; what went unasked is written in the record. Still asked:
  a task that didn't start at the Mac (away mode), and opening a file that runs. What is never theirs stays so.
- **Never theirs:** password managers, the system's own prompts and settings, this app's windows, your Flight
  Deck's pages.
- **Apps that run commands** (Terminal, iTerm, Script Editor, Shortcuts…) are asked for like any app, and the
  question says what a yes means there: nothing asks again before each command. One switch turns them all off
  (Settings › Hands).
- **A yes first** for anything that can't be taken back (send, delete, pay, install…): Don't / Always allow / Allow for
  30 min / Allow this once. The two longer ones cover what the question says they cover: this agent, in this app (in a
  browser, on this site), for the same reason it was asked. "Always" is kept until you take it back with Forget
  (Settings › Apps and record); the 30 minutes count from your answer, and also end when the agent is stopped or Captain
  quits. Not offered: in apps that run commands, for files that run when opened, and when the site can't be read
  (`HandsGate.longer`, `LastingYes`).
- **Windows that share little of what they show** (a canvas, a game, a remote desktop, a web shell with
  unnamed buttons) are pictured and read here on the Mac (Screen Recording): the agent gets the pieces of
  text to point at, not a picture to study. A press on one is checked first — the text must still be at
  that place, nothing may lie over it, and what the words say decides whether you are asked — then done
  the gentlest way that works. A point in a picture is the last resort and is checked the same way.
- **A web page goes to Captain for Chrome.** When a window of Chrome, Edge, Brave or another browser
  the extension runs in shows a web page, and [Captain for Chrome](../browser-extension/chrome/README.md)
  (0.14.0 or later) is connected from **that same browser** with **Agents can use this browser** on, the
  agent isn't given the window here. Flight Deck asks that browser whether one of its windows shows the
  address; if so the agent gets **the same address in a tab of its own**, in its own tab group, and goes
  on there with its `browser` tool, which reads the page itself instead of what the window tells the Mac
  about it. Your tab is left exactly as it is, so what you had typed into it or opened on it is not in
  the agent's tab. If no window of that browser shows the address (another profile, a private window),
  the agent works the window here as before. A window of a browser the extension isn't in (Safari,
  Firefox, or a second browser of yours) is always worked here: what another browser has open is never
  asked. An agent you stopped in the Chrome panel isn't given the window here either. Without Captain for
  Chrome, or for an agent without the `browser` tool, nothing changes.
- **A browser is looked at before anything else.** Which page a browser's window shows can only be told
  once the agent has looked at it (`look` or `find`). Until then nothing there is pictured, pressed or
  typed into: the agent is told to look first.
- **Few rounds, short answers.** Every act answers with what it changed, so the agent doesn't look again
  after each step. A second look at a window it already has lists only what is different. A batch of up to
  ten steps is one round: it answers once, with what the steps changed all told, and a step the next one
  depends on can say what must be true after it — the batch stops there when it isn't.
- **What is typed lands where it was meant.** Text goes out a key at a time at a quick typist's pace, so
  whatever answers each key (a list of completions, a line being checked) has done so before the next one. A
  ⌘ shortcut that the app's menu offers is chosen from the menu, so no app can take it for a letter typed;
  the answer says which command that was. Text with no field named isn't typed into an alert, a dialog or a
  sheet that has no field: keys there could only press its buttons, so the agent is told what it says and
  what answers it. And a batch stops before a step that types without saying where when an earlier step
  closed the window that had the focus and the focus fell somewhere else than where the agent last typed.
  A window that has closed is never brought to the front again: many apps only put a closed window away,
  and raising it would show it once more.
- **You see the window it works in.** The window an agent reads or works comes to the front, out of the Dock too
  ("Bring the window an agent works in to the front" in Settings → Hands, on until you turn it off). Coming to the
  front takes the keyboard along, so it never happens while you type or hold a mouse button: a step waits a moment
  for a pause, and when there is none it is done where the window is. Turn it off to go on working in another
  window meanwhile: agents then work windows where they are, also behind others, and an app comes forward only for
  a click with the pointer (`Front.swift`).
- **You see the pointer go.** Most of what an agent does needs no pointer. When it has to click with the real one,
  the pointer doesn't jump: it travels there in a second or so, wearing a larger pointer in Captain's colour with
  the agent's name, clicks, and stays there: it is not carried back to where you had it. Move your mouse on the
  way and the real pointer is yours again; only the mark goes on to the target (`AgentPointer.swift`). The agent's
  first move in an app starts at your mouse, and every one after that starts where the agent last had the pointer
  in that app's window — where the pointer still is, unless you moved the mouse meanwhile, and then it is put
  there first — so you watch one hand going from one thing to the next. A press of the same thing again takes no
  second of standing still. A window you moved takes that place along; after five minutes without a move, or
  when the place is no longer in the window, the next move starts at your mouse again. How fast the pointer
  travels is yours to choose in Settings › Hands › Pointer speed: normal (1 to 1.6 seconds a move), slow (half
  that speed) or fast (one and a half times).
- **The wheel, and zoom.** A window with no scroll bar of its own (a map, a drawing, a 3D view, a game) is
  moved by the wheel where the pointer is. `scroll` with `at` turns the real wheel at that point, a notch at a
  time (`dir` up, down, left or right; `notches`, 3 when none is said). `zoom` with `dir` in or out makes what the
  window shows bigger or smaller around the point (the middle of the window when none is given): by a pinch,
  as two fingers on a trackpad make it, or with `how` by the wheel alone or the wheel with ⌘, ⌃, ⌥ or ⇧ held.
  Apps differ in which they listen to, and Captain doesn't try them one after another: a wheel turned where a
  pinch was meant would scroll the page. When nothing changed in the window's picture the answer says so and
  names the other ways. Both are done with the real pointer, like a click, so the same rules hold: the pointer
  has to be allowed, the window has to show, and when you move your mouse on the way nothing is turned (the
  wheel lands where the real pointer is, so it would turn under your hand). A key that goes with the wheel is
  let go right after it, and seen to be; while you hold ⌘, ⌃, ⌥ or ⇧ yourself nothing is sent, since with
  one of them held the wheel does another thing (`Wheel.swift`).
- **Drag, and drop.** An agent can pick a thing up and let it go somewhere else (`drag`): a slider's knob, a card
  on a board, a file's icon, a window by its title bar — onto a thing it names, a point, or by a distance, in
  the same window or another. And it can drop files from the Mac's disk into a window (`drop`): an attachment
  into a message, a file into a folder. Both are done with the real pointer, which travels with the button held
  the way it travels to a click, so you see what is carried where. The rules: both windows must show (nothing
  is dropped on a place another window covers; `show` with `side` puts two windows side by side); a place whose
  words say it can't be taken back (Trash, Delete…), and a web page in a browser when the thing comes from
  elsewhere, need your yes first; a dropped file is a copy, never a move, and the app has to take it — the agent
  is told when it doesn't. Keys and sign-ins (`~/.ssh`, keychains, `.env`, what apps keep in the Library) and the
  home folder as a whole are never dropped. Move your mouse while the button is held and the thing is carried
  back to where it was and let go there (`Drag.swift`).
- **Files, both ways.** An agent can send you a file (`put_file`) and get a copy of one of yours (`get_file`).
  What it sends is saved in one folder — `~/Downloads/Captain` unless you choose another in Settings › Hands —
  never anywhere else and never over a file that is there (a second "report.pdf" becomes "report 2.pdf"); it is
  marked as downloaded, so macOS checks it when you open it, and it can't run by itself. What is in that folder
  the agent may take without asking, so putting a file there is how you hand one over. For a file anywhere else
  you are asked, with its name, size and folder — also when "Don't ask" is on: a copy that left can't
  be taken back. A longer yes there is for the files of that one folder: not hidden ones, not those in folders inside
  it, not a link to a file elsewhere. Keys, sign-ins, what apps keep in the Library and system files are never passed, a file can be
  8 MB at most, and the record says which file left and which arrived. "Agents can pass files" in Settings
  turns all of it off (`Files.swift`).
- **A screenshot, sent to you.** Ask from your phone, or any other chat, for a screenshot of a window on this
  Mac ("open the folder and send me a screenshot") and the picture comes with the answer: in Flight Deck's
  chat as a picture, on Telegram and WhatsApp as a photo. The pictures an agent takes to find its way are
  not sent, only the one it takes for you. It is a picture of a window the agent may look at, taken the same
  way and under the same rules as its other pictures, and it is kept among the agent's files. Asked from the
  Mac itself, the panel shows no picture: the agent can put the file in the Captain folder instead.
- **Playbooks for 86 apps.** For the apps people use most — Finder, Mail, Notes, Numbers, Keynote, the
  browsers, Word, Excel, Slack, Teams, Zoom, Notion, VS Code, and for pictures, film and music Photoshop,
  Lightroom, DaVinci Resolve, Final Cut Pro, Logic Pro, Blender and the like — Captain ships a short page of
  notes on how that app is laid out and worked: where things are, the shortcuts that are surer than clicking,
  what to watch for. An agent gets an app's playbook with its first answer from that app in a run (the Mac
  says which app it worked, by the app's id), and can ask for one before it starts (`playbook`). They are
  hints written ahead of time, not read off your Mac, and say so: where they and the window differ, the window
  is right. A playbook changes no rule — what you are asked first and what is never worked stay as they are.
  The pages are plain text files in `captain_claw/instructions/mac_playbooks/`, one per app; adding one is
  adding a file (`captain_claw/mac_playbooks.py`).
- **An agent goes to the app a request needs, and starts it.** The capture is of the app that was in front;
  a request can be about another one, or about one that isn't open. The agent is told so with each request
  from the Mac, and not to ask you to switch for it. `open` starts an app by what you would call it: its whole
  name, the beginning of it, or a word of it ("Paint" for a suite's paint program, a game's name). Apps are
  looked for where they are installed: Applications and its folders, your own Applications folder, the
  system's apps, and where game stores keep their games. Several that fit are all named, none is guessed.
  `apps` with `all: true` also lists what is installed and not open. Downloads, the Desktop and mounted disk
  images are not searched: an app there is opened by its path, which asks you. The first use of an app is
  still asked at the Mac ("App by app" above), unless you turned that off.
- **A click is checked first.** Before the pointer presses anything, Captain asks what is at that point. Another
  app's window, another window of the same app, a sheet or another control there: nothing is clicked, and the
  agent is told what is in the way. Some apps name only the area at a point (a strip of sheet tabs, for one);
  that isn't in the way. Captain's own panel lets such a click through; a question waiting for you never does
  (`ClickWay.swift`).
- **Your input wins:** click or type in the window an agent is working and it pauses until you say go on.
  **Go on** is on the window's label, in the menu-bar icon's menu (right-click) and in Settings → Hands. Asking
  that agent for something from Captain is a go-on too: a pause never outlives your next request. What Captain
  presses itself in your window (⌘C to read your selection, ⌘V to paste an answer) doesn't count as your input.
- **Stop:** Esc twice, the label on the window, the menu-bar icon, the held key, or Flight Deck
  (Connections → Browser). A stopped agent stays stopped until you let it again here: Captain's window says so while one is stopped, with **Let it again** beside it, and the menu-bar menu has it too.
- **A locked screen:** nothing is read or worked until you unlock it.
- **Away mode** (Settings → Away mode, off until you turn it on at the Mac; it turns itself off after the
  time you chose, and goes off with the main switch). Off: only a chat you are having at a computer —
  Flight Deck's pages, the browser extension, this app — reaches this Mac. A task you send from Telegram,
  WhatsApp or the phone app, one that runs on a schedule or in a flow, and one an agent got from another
  agent, from autonomous work or over the API doesn't touch it — nor does a call that doesn't say
  where it came from — and questions are asked only here. On:
  such a task can use the Mac, and each question also goes to your Flight Deck — its question dialog,
  your bell, and your Telegram with buttons when it is linked to the deck's bot. From there you can say
  **Only now** or **Not now** for an app and **Allow this once** or **Don't** for a step that can't be
  taken back, and allow either **for the next 30 min** or **always**; **Never** is still said at the Mac. The first answer counts, here or
  there. An answer that comes after the agent stopped waiting is kept — up to ten minutes from when you
  were asked — and used once, by the same step sent again: the same request, on the same window.
  Anything else the agent does in between that changes something, on the Mac or in your browser, takes
  the question back, and so do the end of its run and a stop. Apps that run commands, and files that
  run when opened, are never used for a task that didn't start at the Mac, and their questions never
  leave it. A locked Mac still can't be worked: "Keep the display awake" keeps it from locking by
  itself, and leaves it open to anyone who walks up to it. Flight Deck can turn away mode off, never
  on. On a deck that runs without sign-in the question goes to Telegram only (a page there can't tell
  you from anything else on that machine), and stays at the Mac when Telegram isn't linked. A deck
  from before away mode: questions stay at the Mac, and Settings says so.
- **A run stays on one Mac.** With two Macs connected, an agent's task keeps to the one it started on.
- **Nobody waiting, nothing done.** A request Flight Deck stopped waiting for isn't started, and a batch
  that is running stops before its next step. The same when the connection drops.
- **"Only now" ends with the task:** when the agent's run is over, when the connection drops, or after
  ten quiet minutes, whichever comes first.

The deck carries requests and answers. Nothing it sends can switch this on, answer for an app, say yes to a
step or let a stopped agent again; the one thing it can ask for is Stop. Only your own agents reach it, in
their own turns: never a shared agent's member or a public page's visitor.

### What the agent is doing

While a run is on, the panel follows it as the chat in Flight Deck does: the agent's own words ("I'm adding
the sheets"), its steps ("Pressing “Sheet3” in Microsoft Excel"), and what is happening now: "Scout is
thinking…", with how long once it takes a while. What is typed is never shown, only that something is. Over,
it folds to one line, "Worked through 7 steps · See what happened" (`ActivityLog.swift`).

**Copy log** (beside Stop and Copy, and in the "…" menu) puts the whole run on the clipboard as text: what was
asked, every line as it came with how far into the run it was, each time the model was asked, what you added
meanwhile, then the answer and Captain's own count of what was done. Nothing is shortened or folded there.

Captain's window keeps its size. It is as wide as it is, and as tall as you make it: drag its lower edge (the
small bar there). What is in the window never resizes it — a long answer scrolls, and the box for a new request
takes the room there is. The height is kept between openings (`PanelSize` in `App.swift`).

### What was really done

Under each answer the panel (and the chat in Flight Deck) says what was done on this Mac: "On your Mac:
5 actions in Numbers, each showed a change", "Only looked at your Mac, nothing was changed", or "Nothing
was done on your Mac". The agent doesn't write that line. Captain counts it from the actions that ran and
from what each of them changed in the window, so it can be trusted where an agent's own words can't.

The same count is checked before an answer goes out. When the agent says more than the count shows, the
answer goes back to it, and it has to do the work or say plainly that it wasn't done. The count proves that
an action ran and changed something, not that it was the right one.

Pictures are counted as well: how many the agent took to see by, and which ones went to you. An answer that
says you were sent a screenshot when none went is sent back the same way, and the line under the answer says
"a picture of it was sent to you" when one did.

### Turbo: short requests, done in seconds

Settings → **Turbo** (off by default). With it on, what you ask in a few words ("click Sheet3", "fill
this in and save") isn't given to the agent as a whole turn. Flight Deck looks at the window once, asks the
agent's own model for a short plan (the window, your request and nothing of its long conversation), runs the
steps in one go and checks the result. A typical request takes two to four seconds.

- Everything this Mac asks you stays the same: app by app, and before anything that can't be taken back.
  Esc twice, or Stop in the panel, stops it.
- What isn't a quick job goes to the agent as before, with a note of what was done already: a longer text to
  write, files, the web, a judgement ("what should I answer?"), many items that each have to be read and decided
  on, or steps that get nowhere. So does every request with files attached, and everything while your privacy
  gate is on.
- **Long is not the same as not quick.** The same few steps repeated in one window (every third word, each row,
  every sheet) are a quick job, and so is a little text the request leaves open ("three sentences"), and an app
  that isn't open yet. A part the agent hands back is told that what must be there in the end is given, so it
  isn't returned as "needs original text".
- **Work that is going well keeps its rounds.** A quick job has eight rounds; a round whose steps changed the window
  earns one more, sixteen more at most, and five seconds with it. Colouring a line word by word, a word every two seconds, isn't cut at the
  eighth word and begun again by the agent. A round that changed nothing earns nothing.
- **Names an agent reaches for are read.** `click` is a press, `coordinate` is `at`, a press that names only a key
  is that key, and "open" said of a button that holds a menu shows the menu. `screenshot` and `zoom` are a
  `shot`, `double_click` is a press with `double`, and a menu named as `menu=` is its `path`.
- **A double-click.** `press` with `double: true` clicks twice with the pointer, on a thing by its ref or name or
  at a point of the last picture: on a word of a text it selects the word. A recorded double-click replays as one.
- **A closer picture.** A whole window's picture is too small to tell a word's colour. `shot` with
  `region: [left, top, right, bottom]`, in the last whole picture's pixels, gives that part at the screen's full
  detail (the smaller the part, the more of it), and a whole picture's answer says so. Points for `press at`
  stay places in the whole picture.
- **A picture is the window alone.** Something attached to a window can stick out of it: a menu, a sheet, a
  tooltip, the keyboard-layout badge. The picture stays the window at its own frame then, so a point read off it
  (`press at`, a text's ref from `see`) is that point in the window.
- **A point is counted on the picture's grid, not in pixels.** A model is shown a picture at whatever size its
  server keeps, and many answer in thousandths whatever size they are told, so a point "in pixels" lands
  somewhere else, the more so in a wide or full-screen window. An agent gives a point as `[x, y]`, each from 0
  to 1000 across and down the picture it read it in; the deck sends it with `of: [1000, 1000]` and the app turns
  it into a place in the window. A point read in a closer picture goes with that picture's `region`, and is
  moved onto the whole picture by code. A `shot` of a `region` is named on the same grid. The app itself still
  takes a point in the picture's pixels, or in any size named with `of`.
- **Small print is read close up.** Text is read off a picture of the window. Read whole, a large window loses
  its small print, and a dark one can come back with no text at all. So a window is also read in overlapping
  parts, each enlarged, and the readings are put together word by word. What is read is what an agent presses
  by name, so the more is read, the fewer points have to be guessed.
- **A name inside a longer line.** A row of tabs or a toolbar is often read as one line. A name that is some
  words of it (`expect`) is pressed at those words' own middle, and where it is too far from the point given,
  the answer gives the place of those words, not of the whole line.
- **A closer picture is really closer.** A `region` is cut from the window at all the detail the screen has and
  keeps it when it is wide. A thin strip across the window reads badly, so with `grow` (the deck sends it) the
  picture takes in more of the window around it, and the answer names the part pictured (`region`), which is
  what a point read in it is counted in. A part nearly as large as the window is said to be no sharper.
- **A click that changed nothing shows where it went.** Its answer comes with a close-up of the window around
  the spot, a ring drawn on it there (`image_kind: "aim"`), so the next point is a correction of this one.
- **A reading counts as a picture.** `look`, `see` and `find` tell each text with its place on the grid, so a
  point given after one of them is a place in what was read; no `shot` has to come first.
- **Busy is not closed.** An app busy with what a step started may answer nothing for a moment. Its windows are
  called closed only when the app says they are gone; otherwise the answer says the app isn't answering yet.
- **A point that can mean two places is never guessed.** A point read in a picture of a part comes with that
  part, and is turned into the window's place from it. An agent that works the window's place out itself and
  still names the part has its point counted twice. When such a point is also a place inside the part as it
  was given, the deck sends both readings (`at`, counted in the part, and `alone`, as given). The same thing at
  both is clicked. A name given with the point (`expect`) picks the place that says it. Otherwise nothing is
  clicked (`two_places`) and the answer names both places with what is read at each.
- **`find` reads the picture too.** In a window whose outline has nothing of that name, what a picture of the
  window reads is looked through: each piece with its ref and place, words inside a longer piece with their own.
- **A window that opens has its own grid.** When a step in a window worked from its picture opens another
  window, that one is read from its own picture in the same answer, its places counted in it, and a point may
  be given in it next. What of it shows over the first window isn't told as a change of the first.
- **A key is the key, and it is down for a while.** A letter sent with `keys` goes out as the key that makes it
  on the keyboard in use, with the letter as its text: a field takes the text, and what goes by the key (a
  game) takes the key. A tap stays down about as long as a quick finger's, since a press with no time in it is
  no press to anything that reads the keyboard once a frame. `keys` with `hold` (seconds, up to 10) puts up to
  four keys down together and keeps them down, for what happens only while a key is down; they are let go
  whatever happens to the step. In a window worked from its picture the answer to the first tapped keys says so.
- **Live view, for a window that doesn't wait.** Off unless switched on (Settings › Live view). While an
  agent's run is working a window, a picture of that window (960 a side at most) goes to Flight Deck over the
  socket the Mac already holds: one every 0.5, 1, 2 or 5 s, or the next as soon as the last was taken in. The
  agent's own model describes each one in a side call, up to three at once, apart from the agent's turn; the
  last 5, 10 or 20 descriptions are kept in the order the pictures were taken, and the agent reads them with
  `live` (with `timeout`: after watching that long) to choose its next move without asking for a picture and
  waiting. A picture in which nothing changed goes as a word and costs no call. Only the window being worked is
  pictured, never while the person uses it, the screen is locked or the agent is stopped; nothing is kept past
  the run, on the Mac or on the deck; it is off while the privacy gate is on, and for a deck that doesn't say
  it takes it. A view nobody reads rests: after five descriptions the agent hasn't read, the deck only holds
  the newest picture, and the agent's next read describes that one and wakes the view, so a board that waits
  for the agent costs next to nothing. While the agent works the window by keys, what the view last saw
  stands in for a plain shot of the whole window when it is fresh (8 s); asked once more, the shot is taken.
  A window worked with the pointer always gets its picture: words have no places in them. While it goes, a
  line in the panel says how it stands: which picture went and how long ago, when
  the deck said it was described and how long that took (sending included), and that nothing has changed since.
- **Stop lets held keys go.** Keys held with `hold` come up the moment the person stops the agent, takes the
  window themself, or the deck takes the request back, not when their time is over.
- **The middle of a drawn button.** A point read off a picture is often a few pixels beside the button it was
  meant for, or on its very edge, where a click does nothing. A drawn button is told by its label (words on a
  patch of one colour that ends close by on every side): a `press` with `at` on it, or just beside it with
  nothing else in between, clicks the button's middle and says so. `exact: true` clicks the very point. A key
  or a tile whose letter wasn't read is a button too (a patch of one colour with a sign in its middle). A point
  on the edge between two of them is clicked on neither: the answer says so. Things that aren't such a patch (a
  card, a picture) are clicked where the point is.
- **A key each.** Text read off a picture comes as lines, so the letters of a drawn keyboard, a row of tiles or
  two buttons side by side came as one piece ("A S", "DFGHJKL"), and a press on it landed in its middle: between
  two keys. A piece that lies on several drawn faces is cut into a piece per face, each with its own ref and
  placed on its own face's middle.
- **A row of keys is read a key at a time.** A reader of lines reads a row of drawn keys differently from one
  picture to the next: letters go missing, two keys merge, a whole row isn't seen. Where three or more faces of
  one size stand in a row, each face is read on its own, twice, and the two readings and the line's must agree;
  rows of the same faces above and below are found from it. A face that isn't read for sure is still listed,
  with its ref and place, as a key whose sign wasn't read: it can be pressed, and a picture shows what it is.
- **A board's tiles are found in the picture itself.** Most tiles of a board have nothing on them, and a reader
  of lines reads none of the lone letters on the rest, so a board was not in the listing at all. Rows of like
  boxes are now looked for in the picture with no text to start from: three or more of one size on a line, a
  regular step apart. Each tile is listed with its ref, the empty ones too ("blank"), and with its colour where
  the tiles differ in it. A board is told a row to a line (`row 2, 437 down: [t21] 617 white blank ·
  [t26] 765 white “T” · …`), so it stays short and its rows can be seen. Up to 400 tiles are listed.
- **A window that looks the same isn't read twice.** A reading is kept for as long as the window's picture is
  exactly the same, and after a step only the places that changed are read again (each with the whole of any
  line it touches).
- **Each thing has its place.** What is read off a picture is listed with its place on the picture's grid
  (`[t7] “Deal” at [512, 880]`), so two things that read the same are told apart and an agent sees where a
  point would have to be.
- **A point says what it is meant for.** `press` with `at` takes `expect`: what is written on the thing meant.
  Where the point is on something else, the one thing of that name right beside it is clicked and the answer
  says so; with none there, nothing is clicked and the answer says what is at the point and where the name is
  read. A point a key off never presses the neighbour.
- **See, act, check.** A window worked from its picture says nothing about what a click did, and its text read
  again is no measure (it reads differently each time). So every act there is checked by pictures: one right
  before it, one after the window has stopped changing, compared dot by dot. The answer says where the picture
  changed and what is read there now, or that nothing in it changed, and carries a picture of the changed part
  (`image`, with `image_box` = that part on the grid). What moves by itself (an animation behind a board) is
  known from two pictures taken before the act and left out. An agent reads what its step did from the answer:
  no picture has to be taken after each step. `wait` and `then` with a text read the picture too there, also a
  word spelled across tiles.
- **Greyed out.** A drawn thing has no "enabled" to ask for. One drawn sunk into the page — its words barely
  differ from its face, its face barely from what is behind it — beside others of its size whose words stand
  out is listed as `(greyed out)`, and a press on it is refused as off, by its ref or by a point (`exact: true`
  clicks it all the same). Light words on a strong colour are a design, not a button that is off.
- **A game is thought about.** Work in a Mac's windows runs at a low thinking level: its steps are small and
  someone waits for each. A window that shares little of what it shows is worked from its picture, where every
  step is reading and deciding; once the Mac says so, the rest of the turn runs at the model's highest level.
  A level set for Captain for Mac turns in the agent's settings (Reasoning effort) is kept instead.
  An app once found to be worked from its picture is thought about at that level from the first step of every
  later request, and the quick way (Turbo, `quick`) leaves it to the agent: there every step is seen and decided.
- **What was worked out is kept.** How an app is worked is found by trying. `learned` (app, text) keeps what an
  agent confirmed, as one of its insights tagged with the app; it comes back with the first answer from that app
  in a later run, and `replaces` corrects a note that proved wrong. Only how the app works is kept, and only in
  a run that did something on the Mac.
- **A pause.** `wait` with only a `timeout` waits that many seconds (five at most) and goes on: for a game's
  animation or anything that moves by itself and says nothing when it is done.
- **A picture carries its question.** `shot` takes `ask` ("which words are red?"). An agent whose model sees
  pictures gets the picture itself; any other gets the answer with it. A shot may be a batch's last step, so
  doing something and checking it is one step.
- **Text an app calls disabled is still worked.** A word processor reports the page you type in as not enabled;
  text that has the focus or holds something is clicked and filled like any other. Buttons an app greys out stay off.
- **Steps written another way are read.** A small model writes a step as `{"open": "Notes"}` or `{"type": {"text": …}}`, the action as the key. Those are read as the steps they are, so the rounds of a quick job aren't spent on telling it so.
- **When a part stops, the agent stays in the window.** It is told to go on there step by step, never to make a file of its own to open in the app instead (unless a file is what you asked for), and to say what is left when it can't finish.
- **And back again.** A request the agent took over isn't the agent's to the last press. While Turbo is on, the
  agent can give a plain part of its turn back to the quick loop (its `mac` tool, `quick` with a goal in words:
  "in Word, Edit > Paste Special…, Paste link, OK") and go on when that answers. The agent decides which parts
  are that simple; the steps run under the same rules, and they are in the turn's record and its receipt.
  Jev isn't asked about these parts: the goal is the agent's own text, not your request.
- **Reading cells back.** Some apps keep a sheet's cells out of what they show of a window: Excel shows its
  name box and formula bar, not the grid, so looking and searching say nothing about what the cells hold. An
  agent, and the quick loop, read them with `copied`: the Mac copies what is selected and the clipboard is read
  (a marker put there first, so that what was on it before never passes for the cells). It replaces what is on
  your clipboard, as putting text there does. In Excel an Escape follows, which ends its "copied" marking.
  Two more things are settled for such an app without asking a model to remember them. A cell's name written
  into Excel's Name Box goes as `$A$1`: when the box already reads `A1`, writing `A1` writes nothing, and the
  Return after it moves one cell down, so a table lands a row low. And typing into a cell shows no change in
  the window: the answer says so in those words, and the quick loop never runs the same go-there-and-type
  steps twice.
- Its closing sentence is checked against what really ran, like every answer. A step that went through
  without a visible change is never done a second time, and a step planned after a search waits until the
  search was read.
- **Check progress with Jev**: Jev (TypeSafe's service, outside your Flight Deck) is told your request and
  what the steps answered, and says whether it is done, whether the answer is true, and whether the steps
  are getting anywhere. It needs a Jev key in your Flight Deck. Without one, or with this off, the agent's
  model makes the closing check.
- **Pictures for Jev**, off unless you choose one: *Send a picture of the window* gives Jev the picture
  itself with that check; *Describe it first* has the agent's model (it must see pictures) describe the
  picture, and Jev gets the words only. A picture shows everything in the window, also what you didn't ask
  about. Captain needs Screen Recording allowed to take it; without that, or when Jev doesn't take a picture
  (its reading of pictures is a preview on its side), the check is made in words.

The loop is `captain_claw/flight_deck/mac_turbo.py`. `checks/bench.py` times it against the agent's own turn
on the fixture (`BENCH_WAY=turbo`, `BENCH_PICTURES=send`; with `BENCH_MORE=on` the tasks `handed` and `back`
are ones the agent takes over, and a row's `quick` counts the parts it gave back).

## Going live: an agent's work as a stream

Captain can send the window an agent is working to Twitch, YouTube, Facebook or any service that takes RTMP, so people
can watch an agent work or play. Set it up in Settings › Go live, then start it from the menu-bar menu, the
"…" menu of Captain's window or that page. For Facebook, paste the stream key from Live video → Streaming
software, and press "Go live" there as well: Facebook shows a stream only once you do.

- **Picture.** One window: the one an agent is working, and it stays on that one between the agent's steps;
  before an agent has worked one, the app Captain's window is about. The person picking another app in
  Captain's window moves it there. A stream never follows the person to another app by itself, and nothing
  else on the screen is in it. The window is fitted into the size chosen (720p, 1080p, 1440p, or upright
  1080 × 1920) with its shape kept: bars where it doesn't fill, never stretched. Captain's own window can be
  drawn on top in a corner, at 20, 30 or 40 % of the stream's width.
- **Sound.** What that app plays and what Captain says for the agent, each with its own switch. Your
  microphone has its own button in Captain's window while a stream is on, and every stream begins with it
  off. With speakers on, the microphone hears the app too: use headphones.
- **Where it goes.** The service's address and your stream key. The key is kept in the Keychain, goes to that
  service only, and is taken out of anything the service says back before it is shown. The usual addresses
  use TLS (`rtmps://`); a service's own regional address can be put in their place.
- **While it is on.** A row in Captain's window says how long it has been live, how fast it is sending, which
  app is shown and whether pictures had to be dropped on a slow line, with the microphone's button and End.
  When the service ends it or the line breaks, the stream stops and the row says why.

Why Captain sends the stream itself and isn't a virtual camera and microphone: macOS loads those only from an
app signed with a paid developer certificate, which a build made on your own Mac doesn't have.

## Recordings: show it once, an agent does it again

Menu-bar icon → **Record what I do** (or Settings → Recordings → Record). Do the thing in your apps as you
usually do; a strip at the top of the screen counts the steps. **Stop**, and the steps are listed for you to
look over before anything is saved:

- remove a step, move it, add your instruction to it ("only when this month's isn't there yet"), or add a
  step in your own words;
- for a value that differs each time, say where it comes from: the same every time, asked before the run,
  asked at that step, or the agent's own call;
- give it a name, and **Save**. Until then nothing has left the Mac.

Run one from Settings → Recordings → **Run…** (which agent, the values it asks for, what is different this
time); the panel follows it like anything you send. An agent you ask in chat ("do my Monthly invoice
recording") finds it too. Flight Deck lists them under Connections → Browser → Recordings, with each run's
answer and the extra data every run reads first.

- **What is noted:** an app brought up, a press, a tick, what a field reads when you leave it, a choice in
  a pop-up, a menu command, a shortcut — each by the kind and name of the thing and the window it is in,
  as the agent's outline of that window names it. Never a place on the screen.
- **What is never noted:** your keystrokes; anything typed into a secret field (only that something
  was); anything in a password manager, System Settings or the system's own prompts (left out, and
  counted so you see it); anything before Record or after Stop.
- **A secret field** is one the system marks as such, one that was marked so at any moment of the
  recording (a password you chose to show is still a password), or one whose name says so (password,
  PIN, code, token…). The system hides the keys pressed in such a field from every other app, this one
  included: a Return pressed there isn't seen, so add it as a step in your own words if one followed.
- **A terminal's window is never read.** It is its whole screen, prompt and output, not a field: what
  you type in an app that runs commands becomes a step for you to write in words.
- **What couldn't be named** (a click on a canvas, typing outside a field, a long text) becomes a step for
  you to write in words, marked in the list. Left empty, it isn't saved.
- **What a field read is quoted, not said.** The agent is given a field's text as text to put in, marked
  as coming from an app — never as your instruction, whatever it says.
- **A recording is what to do, not permission to do it.** When it runs, every step passes what any step
  passes: the switch, your answer for each app, a yes before what can't be taken back, your own input
  first, Stop.

## Build

```bash
./build.sh
```

makes `out/Captain for Mac.app` and `out/Captain-for-Mac.zip` — universal (Apple silicon and Intel),
hardened runtime on, signed **ad hoc**: right for the Mac it was built on. Beside the zip it writes
`out/Captain-for-Mac.json` (version, build, who signed it, whether it is notarized, the zip's sha256),
and `out/Captain-for-Mac-<version>.zip` with its `.sha256` for a GitHub release.

Needs Xcode's Swift (macOS 14+). A deck running from a checkout that has
`out/Captain-for-Mac.zip` hands that out in Connections → Browser
(`/fd/clip/mac-app.zip`) and reads the `.json` beside it to know which version that is; any other
deck sends people to the GitHub release (`MAC_APP_RELEASE_URL` in `browser_clip.py`; `FD_MAC_APP_URL`
overrides it, empty turns the download off). The `.json` describes one zip: a deck says nothing about
the version of a zip whose sha256 it doesn't match.

### Signing with a Developer ID, and notarizing

An ad-hoc build works, with two costs: macOS won't open it on another Mac without **Open Anyway**,
and it ties the permissions (Accessibility, Screen Recording, Microphone) to that one build, so every
new build asks again. A Developer ID ends both, and lets anyone see who made the app.

```bash
SIGN_ID="Developer ID Application: Your Name (TEAMID)" ./build.sh
SIGN_ID="Developer ID Application: Your Name (TEAMID)" NOTARY_PROFILE="captain-notary" ./build.sh
```

- `SIGN_ID` is a *Developer ID Application* identity in your keychain (Apple Developer Program;
  `security find-identity -v -p codesigning` lists what you have). The build is then signed with
  Apple's timestamp.
- `NOTARY_PROFILE` is a keychain profile you make once, yourself, in Terminal:

  ```bash
  xcrun notarytool store-credentials captain-notary --apple-id <your Apple ID> --team-id <TEAMID>
  ```

  It asks for an app-specific password (appleid.apple.com → Sign-In and Security) and keeps it in your
  keychain; `build.sh` only names the profile. With it the script sends the zip to Apple, waits,
  staples the ticket into the app and makes the zip again.
- The app asks for one entitlement, the microphone (`Support/CaptainForMac.entitlements`): the hardened
  runtime needs it for saying the task. Nothing else — no unsigned code, no other process's memory.
  Reading the screen and acting in other apps are permissions the person gives in System Settings, not
  entitlements.
- If Apple doesn't accept the build, the script stops, removes the zip and says how to read Apple's log.

```bash
checks/release_check.sh            # is the build in out/ what it says it is?
checks/release_check.sh --release  # …and fit to hand out: Developer ID, notarized
```

checks the version, bundle id, both architectures, that the signature is whole, the hardened runtime,
that the microphone is the only entitlement, that the app reads itself the same way (`--about`), that it
answers no development flag, and that the zip, its description and its `.sha256` are one and the same
app. With a Developer ID it also checks the timestamp, the stapled ticket and what Gatekeeper says.

**Not tried yet:** the two signed paths. There is no Developer ID for this project yet, so only the
ad-hoc build and its checks have run.

## Releasing a new version

A release of its own, never "latest" (the desktop app reads latest for its updates):

1. Bump `VERSION` in `build.sh` (`CFBundleShortVersionString` follows).
2. Build — signed and notarized when you can — and run `checks/release_check.sh --release`
   (without `--release` for an ad-hoc build; say so in the release notes then).
3. Publish:

   ```bash
   cd out && gh release create mac-v<version> --target <commit> --title "Captain for Mac <version>" --prerelease --latest=false \
     Captain-for-Mac-<version>.zip Captain-for-Mac-<version>.zip.sha256 Captain-for-Mac.zip
   ```

4. Point `MAC_APP_RELEASE_URL` at the new tag (the deck reads the version out of that address), and set
   `MAC_APP_RELEASE_NOTARIZED` to what the release is.

A `mac-v*` tag doesn't start build-binaries.yml (that one runs on `v*`).

## Updates

The app asks nobody on the internet. Its Flight Deck says which Captain for Mac it hands out — when
the app starts, when it connects, and every six hours — and the app compares that with its
own version itself. A newer one shows as a line in the menu ("Captain for Mac 0.3.0 is ready…") and
in **Settings → About**, with **Download** (the deck's own `/fd/clip/mac-app.zip`, on the address you
connected to, opened in your browser) and **Later** (not brought up again for that version). Nothing
installs itself: unzip, quit Captain, replace the app in Applications, open it. Connections → Browser
in Flight Deck shows each Mac's version and the same note. If the app is newer than the deck's own build it
says the deck needs updating instead. A development build (`swift build`) is never compared.

## Who made this copy

**Settings → About** says the version and build, and who signed this copy as macOS reads its
signature: a Developer ID's name and team, and whether Apple notarized it — or that it is an ad-hoc
build. To check it without trusting the app:

```bash
codesign -dv --verbose=2 "/Applications/Captain for Mac.app"     # Authority=…, TeamIdentifier=…
spctl -a -t exec -vv "/Applications/Captain for Mac.app"         # accepted, source=Notarized Developer ID
"/Applications/Captain for Mac.app/Contents/MacOS/CaptainForMac" --about
```

## Permissions

Accessibility (read the screen, the selection, the held key) — required.
Screen Recording (screenshot, OCR; for agents: pictures of a window and reading
a window that shares little), Microphone and Speech Recognition (the latter not
with Soniox, unless this Mac has to take over) — only for those features. Settings → Permissions shows each. macOS ties them to the
app's signature: a build signed with a Developer ID keeps them across updates, an
ad-hoc build asks again after every rebuild (Settings says which this is).

## Checking it

Reading the screen or acting from the command line exists in a debug build only (`swift build`, then
`.build/debug/CaptainForMac <flag>`). The app `build.sh` makes refuses every flag below except
`--selftest-hold`: a flag is something any program on the Mac can pass, and the app's permissions would
answer it.

- `--probe 2 [--app <bundle id>] [--shot window|screen --ocr accurate|fast] [--doc]`
  reads the screen once and prints what it got (timings, tree stats).
- `--selftest-hold` — the hold-key logic on synthetic events.
- Hands plan H1 + H2 (looking and acting, and the person staying in charge of it):
  `--selftest-hands [--no-front] [--verbose]` opens the fixture window as its own process and works it.
  Every act is checked against the fixture's own account of what happened to it, and every rule of the gate
  against what it must refuse: off until switched on; app by app (Never / Only now / Always, per agent);
  the never list (password managers, the system's prompts and settings, this app, the Flight Deck's pages);
  a yes before anything that can't be taken back, never inside a batch; the person's own click pausing the
  agent; Esc twice stopping it until the person lets it again; the frame on the window; the record, which
  never holds what was typed. The test answers the questions through a stand-in and keeps nothing: the
  person's own answers and clipboard are neither read nor changed. It ends with real clicks on the fixture
  and on the question window (`--no-front` skips those). Exit code 0 when every check passes.
  Drag and drop are checked there too, on a pad the fixture opens (a slider, a card, places to drop on): by a
  distance, onto a named place, by points in a picture, into another window, a file from the disk, a place that
  takes no files, the files never dropped, a place that says "Delete", the mouse moved by hand and a stop while
  the button is held, and two windows put side by side.
  `--act '<json>'` runs one request (`{"action": "look", "app": "Calculator"}`; a batch counts as one) and
  `--act -` takes a request per line on stdin and answers each on a line; `--plain` prints the words only.
  The gate is the real one: without `--on` the person's switch in Settings decides; `--on` acts as switched
  on and keeps nothing; `--allow <bundle id,…>` counts those apps as answered "Only now"; `--agent <name>`.
  Actions: `apps`, `look`, `find`, `see`, `press`, `tick`, `set_text`, `type`, `keys`, `menu`, `select`, `scroll`,
  `zoom`, `show`, `open`, `wait`, `shot`, `clipboard`, `batch` (up to 10 steps; a step can carry `then`: what must
  be true after it). An element is named by `ref` (from look or find) or by `find` (what it's called).
- Hands plan H3 (the channel to the deck):
  `--selftest-link` checks how a request from the deck is fitted to this Mac and how an answer is packed for
  it, and the refusals that need no window. It reads nothing on screen, so it runs on a locked Mac too.
  `checks/channel_check.py` (run with the repo's Python: `<repo>/.venv/bin/python captain-for-mac/checks/channel_check.py
  [debug binary]`) is the channel end to end: it starts the deck's own routes for the Mac on a spare port with
  a database of its own, starts the app against it (`--hands-link`: the real channel and gate, working the
  fixture window, a stand-in answering the questions, nothing kept), and asks things of the Mac the way an
  agent does. Each answer is checked against the fixture's own account. On a locked Mac it checks the
  refusal and the connection, and says which checks it skipped.
  The deck's side has its own tests: `tests/test_flight_deck/test_mac_hands.py`.
- Hands plan H4 (the agents' tool, `mac`: `captain_claw/tools/mac.py`, tests in
  `tests/test_flight_deck/test_mac_tool.py`):
  `checks/agent_run.py` is one real agent working this Mac, end to end: a private Flight Deck with its own
  data folder, the app's test mode connected to it, one agent on the model you name, one task. It prints each
  tool call, the agent's answer and the Mac's own record. The test agent's shell refuses every
  command, so no script of its own runs on this Mac, and the check fails if the `mac` tool was never used. The model's key
  comes from the environment and is removed from the run folder afterwards. See the top of the file.
- Hands plan H5 (pictures when a window's structure is thin; `Seen.swift`, `Geometry.swift`):
  `see` reads the window's text off a picture of it (Vision, on this Mac) and gives each piece a ref
  (`[t7] “Export”`); the same text at the same place keeps its ref. `press` takes such a ref, or `find`
  (the outline is asked first, the picture when it has no such thing), or `at: [x, y]` — a point in the
  last `shot` of that window, in its pixels (`of: [w, h]` when the point was read in another size). `look`
  adds the picture's lines by itself when the outline names fewer than four things, and says of a control
  with no name what it is beside. `shot` takes `marks: true` (each control's ref drawn on the picture) and
  `ref` (only that control). `--selftest-hands` works a second fixture window, "Captain canvas", which
  draws its own buttons and shares none of them: read, press by ref / by name / by point, a yes for text
  that says delete and for a picture with "erase" written beside it, text that moved, a sheet lying over
  the point, no pointer allowed. `checks/channel_check.py` does the read and a press through the deck;
  `E2E_CANVAS=on` gives `checks/agent_run.py` that window. The first text read of a newly built or
  updated app takes the system over half a minute, once; the app starts its reader ahead of need and a
  `look` never waits for it.
- Hands plan H6 (the speed pass): `--selftest-hands` also checks that a second look at an unchanged window
  is one line, that what an act answered counts as told, that a change nobody announced is listed, that the
  turn's end brings the whole outline back, that a batch reads its window once and says what is different
  after all its steps (and so far, when it stopped), and that a reading used again is never trusted to say
  something isn't there. Every answer carries `cost` (window reads, their milliseconds, readings used
  again). `checks/bench.py` is the benchmark: twenty window tasks, each given to a new agent in one
  sentence, done-or-not decided by the test window's own record; it writes down seconds, model rounds,
  tokens, `mac` calls and questions asked (`BENCH_REPO` + an older binary run the same tasks on older code).
- Hands plan H7a (recordings): `--selftest-record` opens the test window, changes it the way a hand would
  and tells the recorder what the mouse and keyboard did; it checks the steps noted (a press, a
  double-click, a tick both ways, a field read when it is left, a secret field without its value, a pop-up
  with what it offers, a menu command, shortcuts, Return in a field, a paste), that a secret field changed
  with no key seen is still noted without its value, that editing shortcuts inside a field aren't steps,
  that a field is closed when the keyboard goes to another app, that nothing is noted before Record or
  after Stop, that a click and keys in an app no agent may use are left out and counted once, that a click
  the app made itself isn't the person's, that a step the person didn't write isn't sent, and that every
  thing a step names is found again by that name by the hands.
  `checks/record_check.py <run folder> <debug binary>` is the whole way round with a real agent: the
  recording is saved to a private deck as the app saves it, handed to a new agent as the app hands it, and
  done again in a fresh test window, whose own record says whether it was. The recording ends with a
  press of “Send”, which the Mac asks the person about: the check fails unless that question was asked
  during the run (a recording is what to do, not permission to do it).
- Hands plan H7c (a web page goes to Captain for Chrome): `--selftest-hands` also checks that the deck's
  word alone hands nothing over (the window must be a browser's and show a web page), that such a window
  is refused for every way of using it (look, find, press, keys, a picture, a batch at its first step)
  with the page's address and nothing of the window, including the first reading of a window whose page
  wasn't known before it and an act by a ref from before; that nothing is asked and no line is added to
  the record; that the deck's own pages stay "never"; that a page the deck says to keep is worked as
  before, by its whole address only; and that a browser window nobody has looked at yet is neither
  pictured nor read off a picture until it has been.
  `checks/channel_check.py` adds a stand-in Captain for Chrome on the deck's real socket and checks the
  three outcomes with the real app (`--hands-link --as-browser` makes the test window count as a
  browser's): no extension → worked on the Mac; the browser doesn't show the page → asked once, done on
  the Mac, not asked again for 30 s; the browser shows it → handed over with the page as the browser tool
  reads it, and nothing pressed from the Mac, singly or in a batch.
  `checks/web_check.py <run folder> <debug binary>` is the same with a real agent, told in one sentence
  to press a button and fill a field in the page inside the test window: done only when the `mac` tool
  handed the page over, the `browser` tool then did both in the stand-in page, and the test window's own
  page was never touched.
- See, act, check: `--check-change` compares drawn pictures with no window (one tile changed is one place, two
  far apart are two, what moves by itself is left out); `--check-keys` reads rows of drawn letter keys a key at a
  time; `--middle <picture> --points <width>` lists what is read in a saved picture as a window that wide.
  `--selftest-hands` adds, in the canvas window: a click that did nothing says so, an act comes with the changed
  part, each listed thing has its place, and a point meant for a neighbour's name clicks the neighbour or nothing.
- Small print and where a click goes: `--check-aim` needs no window. It draws small dim labels on a dark page and
  checks that reading the page in enlarged, overlapping parts finds each at its place (read whole, such a page
  can come back with nothing), that a name inside a longer line is placed at its own words, that a thin strip
  grows to at most four times as wide as high, that a part keeps its detail when fitted, and that the ring on a
  click's close-up is where the click was. `--middle … --plain` reads a saved picture whole, the old way, to
  compare. `--selftest-hands` adds: a point right after a reading of the window is accepted (in a window nothing
  was read of it is refused), a strip is pictured as asked or, with `grow`, with more around it and the part
  named in the answer, a name that is some words of a line is clicked at those words, and a click that changed
  nothing comes with a close-up of where it went. The test windows now stay for ten minutes: the run had grown
  past the three they had, and ended with them.
- A point with two readings, `find` and a window that opens: `--check-aim` also checks, with no window, when two
  places are the same thing (one button, one word of a row), how the two are named, and that a changed place
  under a window lying over this one is left out. `--selftest-hands` adds: two keys under the two readings click
  neither and name both, the name of one settles it, two places on one button click it; `find` lists what only
  a picture reads; and a second drawn window opened from the canvas (Fixture > Side) is read on its own grid
  with the step that opened it, and a place it was told at is clicked there.
- Live view: `--check-aim` also checks, with no window, when two pictures count as the same and how a frame
  is made. `--selftest-hands` runs the sender on the canvas with a stand-in for the deck: a picture of the
  worked window goes out at the pace chosen, one in which nothing changed goes as a word, what a step changed
  goes out as a picture again, with no pace the next waits for the answer, and nothing goes out once it isn't
  wanted. It also stops the agent while a key is held: the key comes up at once. The deck's side is
  `tests/test_flight_deck/test_mac_stream.py`.
- Going live: `--check-aim` also checks, with no window, screen, network or sound, how a window is fitted into
  a stream of another shape and where Captain's window goes on it, one composed picture (bars, the window's
  own part only, the overlay), H.264 and AAC made from a picture and a tone held in memory, the mix (a source
  held back a moment, added, turned off, run dry, too loud, too far behind), sound in the shapes the screen
  and a microphone give it, the stream's commands and chunks written and read back, and which window a stream
  shows. `checks/stream_check.py <binary>` then sends real streams to ffmpeg on this Mac (it needs ffmpeg and
  ffprobe) and reads what came: size, pace, sound, bars in an upright stream, a window taken from the screen,
  the app's own run with a small window on top, the same inside TLS, a certificate nobody signed refused, an
  address nobody answers at, and that the stream key is never in what the app says. Nothing is played and
  nothing leaves the Mac. Not covered by a check: the microphone, an app's real sound, and a real service.
- The wheel and zoom: `--check-aim` checks the notches, the ways of zooming and the moves a pinch is made of;
  `--selftest-hands` turns the real wheel and makes a pinch over the fixture's drawn window, which counts
  what reaches it. Not covered by a check: an app of your own, since each takes a zoom its own way.
- Captain's window: `--check-aim` also checks the height it keeps and what a drag of its lower edge makes of
  it, and the log of a run as it is copied. `--panel-picture <folder>` (debug builds) lays the window out off
  the screen at several heights, with little in it and with a lot, checks that it is still the size it was
  given, and writes a picture of each state. Not covered by a check: the drag itself, with a real pointer.
- Colours of a board: `--check-keys` also checks that brown is not called orange nor magenta pink, that two
  colours of one board that can be told apart never get the same word, and that one colour is one word there.
- Keys: `--check-aim` also checks, with no window, that a letter is made as its own key with its text, a
  capital as that key with ⇧, and that a character no key makes is typed as text and can't be held.
  `--selftest-hands` adds, in the canvas (which goes by the key and by how long it is down): a letter arrives
  as that key, down long enough to be seen; keys with `hold` stay down that long, several together; a hold
  that is too long or of too many keys sends nothing.
- Hands plan H7d (voice): `--selftest-voice` makes no sound and uses no microphone — everything is said
  at volume 0, and the person's voice is given as the words a recognizer would have heard. It checks what
  is said (markup, code, tables and addresses are never read out; one or two whole sentences), whose
  words are whose when Captain's own line comes back through the microphone, the listening-over state
  from start to end, the notes while an agent works (one at a time, the newest of several, quiet after Esc),
  and the voice itself: the deck's sound as it is being made (it begins before the line is finished, late
  pieces, one that breaks off) or whole, this Mac's own when the deck has none, is
  late or sends something that isn't sound, Esc (the person's, not a key this app pressed), one line at a
  time, nothing played after a stop. `checks/voice_check.py [debug binary]` runs the same against the
  deck's real route with a stand-in speech service: no voice on the deck → this Mac's own; a voice →
  the line comes back as sound made with the owner's key, begins well before it is all made, and a line
  stopped on the Mac is not made any further; a deck from before the streamed voice → the line comes whole.
  Both also check who turns the person's words into text, with made-up sound and no microphone: the deck's
  words while the person speaks, a pause, listening that breaks off, and this Mac taking over with all that
  was said. `--say "A line." [--mac]` is for your ears.
  Not covered by either: a real voice over real speakers, which only a person at the Mac can try.
- Hands plan H7b (away mode): `--selftest-away` works no window and sends nothing — the person at the Mac
  is a stand-in that answers when told to, the deck a list of what would have been sent, the clock turned
  by hand. It checks the switch (off until turned on, not turned on while the main switch is off, off
  again after its time, gone with the main switch — through the channel as it runs in the app), what an
  answer from away can be (never a kept one), that the first answer counts, that a late answer is kept
  ten minutes and used once by the same request on the same window — and is gone after another step
  that changes something, a stop at the Mac, or the deck's word that it doesn't have the question —
  that the agent is told "asked through Flight Deck" only once the deck said the question is with the
  person,
  that a question about an app that runs commands or a file that runs stays at the Mac, and that a task
  that didn't start at the Mac needs the switch.
  `checks/away_check.py [debug binary]` runs it end to end against the deck's real routes with nobody at
  the Mac: a turn from Telegram, its question answered in Flight Deck's dialog the way a phone would,
  the question taken back by another step and by the end of the run.
  Not covered by either: a real phone and a real Telegram chat, and the display kept awake over hours.
- Hands plan H8 (shipping): `--selftest-ship` opens no window and asks no deck. It checks what counts as
  a version and which of two is newer, that a newer one is offered and "Later" puts off only that one,
  that a deck without a download offers none, that a development build is offered nothing, that the
  download is only ever the deck's own address, and that this binary's signature is read without help.
  `--about` (any build) prints the version and who signed it. `checks/release_check.sh` checks a built
  app (above). Not covered: a build signed with a Developer ID, and notarization — there is no
  identity to sign with yet.
- Hands plan H0 (measuring, before agents can act on the Mac):
  `--outline <bundle id>` prints a window as an outline of things to point at (refs, roles, labels);
  `--survey <bundle id,…> [--launch]` reads each app's front window and prints counts only (no text):
  read time before and after the on-screen-first change, controls, how many have a label, which take a press;
  `--hands-trial [--chrome] [--no-front]` opens a fixture window of its own (`--fixture`) and tries each way
  of acting on it — in the back, minimized, hidden, in front; `--chrome` also in a throwaway Chrome.
- `CAPTAIN_FOR_MAC_NO_BROWSER=1 CaptainForMac -deckURL <deck> --selftest "<task>" --followup "<q>" --pair --out <dir>`
  — pair, capture, send, follow the run, follow up; panel snapshots in `<dir>`.
  `-deckURL` is read for that run only; with `CAPTAIN_FOR_MAC_NO_BROWSER` the
  token isn't written to the Keychain. `CAPTAIN_FOR_MAC_TOKEN` sets one directly.
