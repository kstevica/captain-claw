import AppKit
import Combine
import Foundation

/// One question and its answer, kept while the panel follows up on a capture.
struct Exchange: Identifiable {
    let id = UUID()
    let asked: String
    let answer: String
    let failed: Bool
    var receipt: MacReceipt?
}

/// The app's state: what was captured, what the person asks, the agent's run.
@MainActor
final class Captain: ObservableObject {
    static let shared = Captain()

    let prefs = Prefs.shared
    let deck = DeckClient()
    let reader = ScreenReader()
    let voice = VoiceInput()
    let speaker = Speaker.shared

    enum Phase { case capturing, compose, sending, running, finished }

    @Published var phase: Phase = .compose
    @Published var capture: ScreenCapture?
    @Published var useSelection = true
    @Published var useScreen = true
    @Published var usePointer = true
    @Published var useShot = true
    @Published var task = ""
    @Published var error: String?

    @Published var me: MeInfo?
    @Published var meError: String?
    @Published var loadingMe = false

    // The run
    @Published var clipID: String?
    @Published var folder: String?
    @Published var asked = ""
    @Published var events: [RunEvent] = []
    /// When the last of them came.
    var lastEventAt: Date?
    /// When each of *events* came, one for one: the log of a run says how far into it each line was.
    var eventTimes: [Date] = []
    @Published var live = ""
    @Published var answer = ""
    @Published var receipt: MacReceipt?   // what was done on this Mac, by count
    @Published var runError: String?
    @Published var files: [RunFile] = []
    @Published var startedAt = Date()
    @Published var history: [Exchange] = []
    @Published var followUp = ""
    @Published var note: String?          // a passing line ("Copied")
    /// The run in the panel is a recording an agent is doing again (its name), not something sent from the screen.
    @Published var recordingName: String?
    /// The Settings tab to show ("recordings": the menu's Recordings… opens there).
    @Published var settingsTab = "overview"

    // Pairing
    @Published var pairing: PairStart?
    @Published var pairState = ""

    var showPanel: ((CGPoint?) -> Void)?
    var focusPanel: (() -> Void)?
    var hidePanel: (() -> Void)?
    var openSettings: (() -> Void)?

    private var nextEvent = 0
    private var pollTask: Task<Void, Never>?
    private var pairTask: Task<Void, Never>?
    private var lastApp: NSRunningApplication?
    /// When the person last went to an app themself.
    private var lastAppAt = Date.distantPast
    /// The app an agent last worked in on this Mac, and when: the app in hand moves with the agent, so a
    /// request asked from Captain's own window after it is about that app.
    @Published private(set) var agentApp: NSRunningApplication?
    private var agentAppAt = Date.distantPast
    private var sourceApp: NSRunningApplication?
    private var bag: Set<AnyCancellable> = []
    // The voice (Speech.swift): a run asked by voice ends with a short spoken line.
    private var byVoice = false          // words of what is being written came by voice
    private(set) var runByVoice = false  // … and so did the run that is going on
    private var stopAsked = false        // the person stopped this run: they know how it ended
    /// Added to the run when it was already ending: sent as its own message once it is over.
    private var addedLate: [String] = []
    private let over = OverSpeech()
    private var captureSerial = 0

    private init() {
        deck.base = prefs.deckBase
        deck.token = Self.testToken ?? Keychain.token(for: prefs.deckBase)
        prefs.$deckURL
            .dropFirst()
            .removeDuplicates()
            .debounce(for: .milliseconds(600), scheduler: RunLoop.main)
            .sink { [weak self] _ in self?.deckChanged() }
            .store(in: &bag)
        NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didActivateApplicationNotification)
            .sink { [weak self] n in
                guard let app = n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                      app.processIdentifier != ProcessInfo.processInfo.processIdentifier else { return }
                self?.lastApp = app
                self?.lastAppAt = Date()
                self?.refreshApps()
            }
            .store(in: &bag)
        HandsStore.shared.$working
            .sink { [weak self] working in
                guard let name = working?.app, !name.isEmpty, let app = HandsSession.findApp(name),
                      app.processIdentifier != ProcessInfo.processInfo.processIdentifier else { return }
                self?.agentApp = app
                self?.agentAppAt = Date()
                self?.refreshApps()
            }
            .store(in: &bag)
        // What Captain's window says about the Mac's apps is read when it is drawn, and it was drawn before
        // the person started a game or closed the app an agent had worked in: the menu offered an app that
        // was gone and not the one in front. An app that starts, quits, hides or comes back, and Captain's
        // own window taking the keyboard, each have it read again.
        let ws = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.didLaunchApplicationNotification, NSWorkspace.didTerminateApplicationNotification,
                     NSWorkspace.didHideApplicationNotification, NSWorkspace.didUnhideApplicationNotification] {
            ws.publisher(for: name)
                .sink { [weak self] n in self?.appsChanged(started: n.name == NSWorkspace.didLaunchApplicationNotification) }
                .store(in: &bag)
        }
        NotificationCenter.default.publisher(for: NSWindow.didBecomeKeyNotification)
            .merge(with: NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification))
            .sink { [weak self] _ in self?.focused() }
            .store(in: &bag)
        $capture.dropFirst().receive(on: RunLoop.main).sink { [weak self] _ in self?.refreshApps() }.store(in: &bag)
        refreshApps()
        voice.onFinish = { [weak self] text, _ in self?.voiceDone(text) }
        voice.$text.sink { [weak self] heard in self?.heardOver(heard) }.store(in: &bag)
        speaker.fetch = { [weak self] text, language in
            guard let self else { throw DeckError(message: "Captain is closing.", status: 0) }
            return try await self.deck.speak(text, language: language, voice: self.prefs.speakVoice)
        }
        speaker.useDeck = { [weak self] in self.map { $0.prefs.speakWith == .deck && $0.connected } ?? false }
        speaker.speaksQuestions = { [weak self] in
            self.map { $0.prefs.speakMode.speaks(askedByVoice: $0.runByVoice && $0.phase == .running) } ?? false
        }
        speaker.micOn = { [weak self] in self?.voice.busy ?? false }
        speaker.onStart = { [weak self] line, kind in self?.listenOver(line, kind) }
        speaker.onEnd = { [weak self] _, why in self?.spoke(why) }
        lastApp = NSWorkspace.shared.frontmostApplication
        linkHands()
    }

    /// The channel agents' requests come over (Hands.swift) uses the same deck and token.
    private func linkHands() { HandsLink.shared.configure(base: deck.base, token: deck.token) }

    /// For checking the app against a test deck: a token that never touches the Keychain.
    static let testToken = ProcessInfo.processInfo.environment["CAPTAIN_FOR_MAC_TOKEN"]
    static let testing = ProcessInfo.processInfo.environment["CAPTAIN_FOR_MAC_NO_BROWSER"] == "1"

    static let sentFiles: Set<String> = ["clip.json", "screen.md", "selection.md", "screenshot.png", "recording.md"]

    static var label: String { "Captain for Mac on \(Host.current().localizedName ?? "this Mac")" }

    var connected: Bool { deck.connected }

    var agent: Agent? {
        guard let agents = me?.agents, !agents.isEmpty else { return nil }
        return agents.first { $0.slug == prefs.agentSlug } ?? agents.first { $0.running } ?? agents.first
    }

    var actions: [ScreenAction] {
        (me?.screen?.actions ?? Self.fallbackActions).filter { $0.id != "auto" && $0.id != "ask" }
    }

    static let fallbackActions: [ScreenAction] = [
        ScreenAction(id: "explain", label: "Explain", icon: "lightbulb", hint: nil, needs_text: nil),
        ScreenAction(id: "summarize", label: "Summarize", icon: "summary", hint: nil, needs_text: nil),
        ScreenAction(id: "reply", label: "Draft a reply", icon: "reply", hint: nil, needs_text: nil),
    ]

    var appForPaste: NSRunningApplication? { sourceApp }
    /// The demo's fictional scene has no real app behind it (--demo only).
    var demoMode = false
    var pasteAppName: String { sourceApp?.localizedName ?? capture?.appName ?? "the app" }
    /// An app that has quit since is not one to paste into.
    var canPaste: Bool { !answer.isEmpty && ((sourceApp != nil && sourceApp?.isTerminated == false) || demoMode) }

    // ── The deck ──

    private func deckChanged() {
        // The same address written again (a field re-setting it) is no change.
        guard prefs.deckBase != deck.base else { return }
        pairTask?.cancel()
        pairing = nil
        pairState = ""
        deck.base = prefs.deckBase
        deck.token = Keychain.token(for: prefs.deckBase)
        Updates.shared.forget()          // another deck: what the last one handed out isn't this one's
        linkHands()
        me = nil
        meError = nil
        if connected { Task { await refreshMe() } }
    }

    /// Ask the deck which Captain for Mac it hands out (Settings › About, and a few times a day).
    func checkForUpdate() async {
        guard connected, !Updates.shared.checking else { return }
        Updates.shared.checking = true
        await refreshMe()
        Updates.shared.checking = false
    }

    func refreshMe() async {
        guard connected else {
            me = nil
            return
        }
        loadingMe = true
        defer { loadingMe = false }
        do {
            let info = try await deck.me()
            me = info
            meError = nil
            if let app = info.mac_app {      // a deck from before H8 says nothing: what is known stays
                Updates.shared.heard(["version": app.version ?? "", "notarized": app.notarized ?? false, "download": app.download ?? false,
                                       "own": app.own ?? false])
            }
            if !info.agents.contains(where: { $0.slug == prefs.agentSlug }),
               let pick = info.agents.first(where: { $0.running }) ?? info.agents.first {
                prefs.agentSlug = pick.slug
            }
        } catch let e as DeckError where e.status == 401 {
            Keychain.removeToken(for: deck.base)
            deck.token = nil
            Updates.shared.forget()
            linkHands()
            me = nil
            meError = "Flight Deck doesn't know this Mac any more — connect it again."
        } catch {
            meError = error.localizedDescription
        }
    }

    func connect() {
        let base = prefs.deckBase
        guard !base.isEmpty else {
            pairState = "Type the Flight Deck address first (like http://localhost:25080)."
            return
        }
        pairTask?.cancel()
        deck.base = base
        deck.token = nil
        me = nil
        pairState = "Asking Flight Deck…"
        pairTask = Task { [weak self] in
            guard let self else { return }
            do {
                let p = try await self.deck.pairStart(label: Self.label)
                self.pairing = p
                self.pairState = "Approve the code in the browser window that opened."
                if !Self.testing, let url = URL(string: base + p.approve_path) { NSWorkspace.shared.open(url) }
                let until = Date().addingTimeInterval(TimeInterval(max(60, p.expires_in)))
                while Date() < until && !Task.isCancelled {
                    try await Task.sleep(nanoseconds: UInt64(max(1, p.interval)) * 1_000_000_000)
                    let r = try await self.deck.pairPoll(p.pair_id)
                    switch r.status {
                    case "approved":
                        guard let token = r.token else { break }
                        if !Self.testing { Keychain.setToken(token, for: base) }
                        self.deck.token = token
                        self.linkHands()
                        self.pairing = nil
                        self.pairState = ""
                        await self.refreshMe()
                        return
                    case "denied":
                        self.pairing = nil
                        self.pairState = "Turned away in Flight Deck."
                        return
                    case "expired":
                        self.pairing = nil
                        self.pairState = "The code expired — press Connect again."
                        return
                    default:
                        continue
                    }
                }
                if !Task.isCancelled {
                    self.pairing = nil
                    self.pairState = "The code expired — press Connect again."
                }
            } catch is CancellationError {
                return
            } catch {
                self.pairing = nil
                self.pairState = error.localizedDescription
            }
        }
    }

    func cancelPairing() {
        pairTask?.cancel()
        pairing = nil
        pairState = ""
    }

    func disconnect() {
        let base = deck.base
        Task {
            await deck.disconnect()
            Keychain.removeToken(for: base)
            deck.token = nil
            Updates.shared.forget()
            linkHands()
            me = nil
        }
    }

    // ── A capture ──

    /// The button, the menu or the held key: read what's on screen, open the panel. *held*: by the key,
    /// which also listens.
    /// The apps a request can be about: the ones with windows of their own, by name (never this app).
    var openApps: [NSRunningApplication] {
        NSWorkspace.shared.runningApplications
            .filter { $0.activationPolicy == .regular && !$0.isTerminated
                && $0.processIdentifier != ProcessInfo.processInfo.processIdentifier && !($0.localizedName ?? "").isEmpty }
            .sorted { ($0.localizedName ?? "").localizedCaseInsensitiveCompare($1.localizedName ?? "") == .orderedAscending }
    }

    /// One row of the "Select application" menu.
    struct PickRow: Identifiable, Equatable {
        let app: NSRunningApplication
        let title: String
        var id: pid_t { app.processIdentifier }

        /// The app's icon; one that has none of its own (a game started by a store's launcher) gets its file's.
        var icon: NSImage {
            if let icon = app.icon { return icon }
            if let path = (app.bundleURL ?? app.executableURL)?.path { return NSWorkspace.shared.icon(forFile: path) }
            return NSWorkspace.shared.icon(for: .application)
        }

        static func == (a: PickRow, b: PickRow) -> Bool { a.id == b.id && a.title == b.title }
    }

    /// The agent's app, while it still runs.
    private var agentAppNow: NSRunningApplication? {
        guard let a = agentApp, !a.isTerminated else { return nil }
        return a
    }

    /// The menu's rows as they were last read: the app an agent last worked in first, then the others by name.
    /// Kept, not worked out when the menu is drawn: a menu is drawn once and then shown as it was.
    @Published private(set) var appsToPick: [PickRow] = []

    /// Read the open apps again, and say so only when the rows are other rows.
    func refreshApps() {
        let open = openApps
        let order = OpenApps.rows(open: open.map { ($0.processIdentifier, $0.localizedName ?? "") },
                                  agent: agentAppNow?.processIdentifier, captured: capture?.pid)
        let rows = order.compactMap { row in open.first { $0.processIdentifier == row.pid }.map { PickRow(app: $0, title: row.title) } }
        if rows != appsToPick { appsToPick = rows }
    }

    /// An app started, quit, hid or came back. One that has just started is often not yet an app with windows
    /// and a name (a game behind its launcher): it is looked for again shortly after.
    private func appsChanged(started: Bool) {
        refreshApps()
        if sourceApp?.isTerminated == true { objectWillChange.send() }     // nothing left to paste into
        guard started else { return }
        for wait in [1.0, 4.0] {
            DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in self?.refreshApps() }
        }
    }

    /// Captain's window took the keyboard: what it says about the Mac is read again, and so is the record of
    /// what was done there in the run it shows.
    private func focused() {
        refreshApps()
        refreshRun()
    }

    private var runReadAt = Date.distantPast

    /// The finished run on show, asked for once more: what was done on the Mac, by the deck's record, and
    /// anything that came after the last time it was asked for.
    private func refreshRun() {
        guard phase == .finished, let id = clipID, Date().timeIntervalSince(runReadAt) > 3 else { return }
        runReadAt = Date()
        Task { [weak self] in
            guard let self, let r = try? await self.deck.run(id, since: self.nextEvent),
                  self.clipID == id, self.phase == .finished else { return }
            self.apply(r)
        }
    }

    /// The app Captain's window is about, for a stream to show while no agent is working a window (GoLive.swift).
    /// Only ever the app Captain was opened on or the one picked in its window: a stream never follows the
    /// person to another app by itself.
    var stagePlace: (GoLive.Target, Date)? {
        guard let c = capture, c.pid != 0 else { return nil }
        return (GoLive.Target(pid: c.pid, frame: c.windowFrame, name: c.appName), c.capturedAt)
    }

    /// The app a request asked from Captain's own window is about: the one the person was in last, or the one
    /// an agent has worked in since. Never one that has quit.
    private var appBehind: NSRunningApplication? {
        if let a = agentAppNow, agentAppAt > lastAppAt { return a }
        guard let last = lastApp, !last.isTerminated else { return nil }
        return last
    }

    /// Start over. *chosen*: the app the person picked in Captain's window; else the one in front (or, with
    /// Captain itself in front, the one they were in last, or the one an agent has worked in since).
    func trigger(held: Bool = false, app chosen: NSRunningApplication? = nil) {
        if phase == .sending || phase == .running {
            showPanel?(nil)
            focusPanel?()
            if held && phase == .running && !voice.busy { startVoice() }
            return
        }
        let front = NSWorkspace.shared.frontmostApplication
        let app = chosen ?? (front?.processIdentifier == ProcessInfo.processInfo.processIdentifier ? nil : front) ?? appBehind
        if chosen != nil {
            lastApp = chosen
            lastAppAt = Date()
        }
        // Another app picked while a request is being written: what is written stays.
        let written = chosen != nil && phase == .compose ? task : ""
        let mouse = Self.mouseTopLeft()
        sourceApp = app
        resetRun()
        task = written
        error = nil
        capture = nil
        phase = .capturing
        // Shown, but the keyboard stays with the app until the reading is
        // done: the ⌘C fallback for the selection must reach that app.
        showPanel?(mouse)
        // The person talks from now on, not once the screen has been read (that can take a second). Where
        // macOS still has to ask about the microphone, it asks after the reading: its window would be in the way.
        listenAfter = prefs.voiceMode.listens(held: held)
        if listenAfter && VoiceInput.micAllowed && (deckEar != nil || VoiceInput.speechAllowed) {
            listenAfter = false
            startVoice()
        }
        if me == nil && connected { Task { await refreshMe() } }
        guard let app else {
            captured(ScreenCapture())
            return
        }
        captureSerial += 1
        let serial = captureSerial
        let reader = self.reader
        let prefs = self.prefs
        Task.detached(priority: .userInitiated) {
            var cap = reader.capture(app: app, mouse: mouse, prefs: prefs)
            let mode = prefs.screenshotMode
            var image: CGImage? = nil
            if mode != .off {
                image = await ScreenImage.capture(mode: mode, pid: cap.pid, windowFrame: cap.windowFrame, pointer: mouse)
                if image == nil && !ScreenImage.allowed {
                    cap.notes.append("Screen Recording isn't allowed, so there's no screenshot.")
                }
            }
            if prefs.ocrFallback && prefs.includeScreenText && cap.visibleText.count < 120 && ScreenImage.allowed {
                var source = mode == .window ? image : nil
                if source == nil {
                    source = await ScreenImage.capture(mode: .window, pid: cap.pid, windowFrame: cap.windowFrame, pointer: mouse)
                }
                if let source {
                    let text = ScreenImage.ocr(source)
                    if text.count > cap.visibleText.count + 40 {
                        if !cap.visibleText.isEmpty {
                            cap.moreText = [cap.visibleText, cap.moreText].filter { !$0.isEmpty }.joined(separator: "\n\n")
                        }
                        cap.visibleText = text
                        cap.textFrom = "ocr"
                    }
                }
            }
            if let image {
                // The text was read off the sharp one; the agent looks at a smaller picture anyway.
                let sent = ScreenImage.fitted(image, ScreenImage.sentSide)
                cap.screenshot = ScreenImage.png(sent)
                cap.screenshotPixels = CGSize(width: sent.width, height: sent.height)
            }
            let done = cap
            await MainActor.run {
                guard serial == self.captureSerial else { return }
                self.captured(done)
            }
        }
    }

    /// Listen once the screen has been read.
    private var listenAfter = false
    /// Said, and over, before the screen had been read.
    private var saidEarly: String?

    func captured(_ cap: ScreenCapture) {
        capture = cap
        useSelection = !cap.selection.isEmpty
        useScreen = cap.hasText
        usePointer = !(cap.pointer?.text ?? "").isEmpty || !(cap.pointer?.near ?? "").isEmpty
        useShot = cap.screenshot != nil
        phase = .compose
        focusPanel?()
        if listenAfter { startVoice() }
        listenAfter = false
        if let heard = saidEarly {
            saidEarly = nil
            voiceDone(heard)
        }
    }

    static func mouseTopLeft() -> CGPoint {
        let m = NSEvent.mouseLocation
        let h = NSScreen.screens.first?.frame.height ?? 0
        return CGPoint(x: m.x, y: h - m.y)
    }

    // ── Voice ──

    func startVoice() {
        guard prefs.voiceMode != .off else { return }
        speaker.stop()                  // the microphone is for the person, not for Captain's own voice
        voice.start(locale: prefs.voiceLocale, onDevice: prefs.onDeviceSpeech, deck: deckEar,
                    skip: SoundOutput.inEars() ? 0 : speaker.dyingAway)
    }

    /// The deck that turns speech into text, where the person chose it over this Mac.
    private var deckEar: DeckEar.Deck? {
        guard prefs.hearWith == .deck, connected, let token = deck.token else { return nil }
        return .init(base: deck.base, token: token, languages: DeckEar.languages(locale: prefs.voiceLocale))
    }

    func toggleVoice() {
        voice.listening ? voice.stop() : startVoice()
    }

    /// The held key went up after it opened Captain.
    func keyReleased() { voice.released() }

    // ── Captain's own voice (hands plan H7d) ──

    /// Captain began to say how a run ended: listen for the person over it — where they asked for that,
    /// have let the microphone in already, and the recognizer listens in the line's own language (in
    /// another, every word of Captain's own would come back as somebody else's). A question on the Mac
    /// and the sample in Settings are never listened over. Nor is anything through speakers: the microphone
    /// would hear Captain itself.
    private func listenOver(_ line: String, _ kind: Speaker.Kind) {
        guard kind == .status, phase == .finished, prefs.speakInterrupt, prefs.voiceMode != .off, SoundOutput.inEars(),
              deckEar != nil || VoiceInput.speechAllowed, VoiceInput.micAllowed, !voice.busy,
              BargeIn.hears(line, locale: prefs.voiceLocale) else { return }
        over.began()
        voice.hold = true
        voice.start(locale: prefs.voiceLocale, onDevice: prefs.onDeviceSpeech, deck: deckEar)
    }

    private func heardOver(_ heard: String) {
        if over.listening && speaker.speaking && !SoundOutput.inEars() {
            dropVoice()                 // the headphones came off: this is Captain's own voice
            return
        }
        if over.heard(heard, saying: speaker.line) { speaker.stop(.voice) }
    }

    private func spoke(_ why: Speaker.End) {
        guard over.listening else { return }
        voice.hold = false              // the person's pause counts from now
        if over.ended(why) { voice.cancel() }   // also a start still on its way
    }

    /// Stop listening and use none of it — whoever turned the microphone on.
    private func dropVoice() {
        over.reset()
        voice.hold = false
        voice.cancel()
    }

    /// The run ended: say so, shortly, when it was asked by voice (or always, as set).
    private func ended() {
        guard !stopAsked, prefs.speakMode.speaks(askedByVoice: runByVoice),
              let line = SpokenLine.done(answer: answer, error: runError, receipt: receipt) else { return }
        speaker.say(line)
    }

    private func voiceDone(_ heard: String) {
        if over.listening {
            // Said over Captain's voice. Only the person's own words are kept; they are shown in the
            // message box and never sent by themselves: what the microphone took for the person while
            // Captain was talking is theirs to look at first. "Stop" alone only meant the voice.
            voice.hold = false
            let onlyStop = BargeIn.stopOver(heard: heard, spoken: over.over ?? "")
            let theirs = over.done(heard)
            guard !theirs.isEmpty, !onlyStop, phase == .finished else { return }
            byVoice = true
            followUp = followUp.isEmpty ? theirs : followUp + " " + theirs
            showPanel?(nil)
            return
        }
        let text = heard
        guard !text.isEmpty else { return }
        if phase == .running && BargeIn.isStop(text) {
            stop()
            return
        }
        byVoice = true
        switch phase {
        case .compose:
            task = task.isEmpty ? text : task.trimmingCharacters(in: .whitespaces) + " " + text
            if prefs.voiceAutoSend && !voice.brokeOff { send() }
        case .finished, .running:
            followUp = followUp.isEmpty ? text : followUp + " " + text
            if prefs.voiceAutoSend && !voice.brokeOff {
                if phase == .finished { sendFollowUp() } else { addToRun() }
            }
        case .capturing:
            saidEarly = text
        default:
            break
        }
    }

    // ── Sending ──

    func send(action: String? = nil) {
        guard phase == .compose, let cap = capture else { return }
        if over.listening { dropVoice() }
        if voice.listening {
            let heard = voice.text
            voice.cancel()
            if !heard.isEmpty {
                task = task.isEmpty ? heard : task + " " + heard
                byVoice = true
            }
        }
        guard connected else {
            error = "Connect Captain to your Flight Deck first."
            settingsTab = "deck"
            openSettings?()
            return
        }
        guard let agent else {
            error = me == nil ? "Still loading your agents — try again in a moment." : "You have no agents to send to."
            return
        }
        let note = task.trimmingCharacters(in: .whitespacesAndNewlines)
        let act = action ?? "auto"
        HandsLink.shared.personAsked(slug: agent.slug, name: agent.name)
        var screen: [String: Any] = [
            "app": cap.appName, "bundle": cap.bundleID, "window": cap.windowTitle, "url": cap.url,
            "text_from": useScreen ? cap.textFrom : "none",
        ]
        if usePointer, let p = cap.pointer, !(p.text.isEmpty && p.near.isEmpty) {
            screen["pointer"] = ["role": p.role, "text": p.text, "app": p.app, "x": Int(p.x), "y": Int(p.y)]
        }
        var meta: [String: Any] = [
            "kind": "screen", "agent": agent.slug, "action": act, "note": note, "browser": Self.label,
            "captured_at": ISO8601DateFormatter().string(from: cap.capturedAt), "screen": screen, "aloud": aloud,
        ]
        if let turbo = prefs.turboMeta(hands: HandsStore.shared.on) { meta["turbo"] = turbo }
        var parts = [FormPart(name: "screen", filename: "screen.md", type: "text/markdown",
                              data: Data(ScreenDoc.markdown(cap, screenText: useScreen, selection: useSelection,
                                                            pointer: usePointer).utf8))]
        if useSelection && !cap.selection.isEmpty {
            parts.append(FormPart(name: "selection", filename: "selection.md", type: "text/markdown",
                                  data: Data(ScreenDoc.selection(cap).utf8)))
        }
        if useShot, let png = cap.screenshot {
            parts.append(FormPart(name: "screenshot", filename: "screenshot.png", type: "image/png", data: png))
        }
        let label = actions.first { $0.id == act }?.label
        error = nil
        phase = .sending
        Task {
            do {
                let r = try await deck.send(meta: meta, parts: parts)
                folder = r.folder
                history = []
                begin(r.clip_id, asked: note.isEmpty ? (label ?? "Handle it") : (label.map { "\($0): \(note)" } ?? note))
            } catch {
                self.error = error.localizedDescription
                phase = .compose
            }
        }
    }

    /// Will what comes back to what is being written now be said aloud? The agent is told, and keeps it short.
    private var aloud: Bool { prefs.speakMode.speaks(askedByVoice: byVoice) }

    func sendFollowUp() {
        let note = followUp.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !note.isEmpty, let folder, let agent, phase == .finished else { return }
        HandsLink.shared.personAsked(slug: agent.slug, name: agent.name)
        dropVoice()
        let cap = capture ?? ScreenCapture()
        // About a recording the agent ran: its name stands where the window's would.
        let about: [String: Any] = recordingName.map { ["app": "", "window": $0] } ?? ["app": cap.appName, "window": cap.windowTitle]
        var meta: [String: Any] = [
            "kind": "screen", "agent": agent.slug, "action": "ask", "note": note, "browser": Self.label,
            "follow_up": ["folder": folder], "screen": about, "aloud": aloud,
        ]
        // (Not for a question about a recording that was run: that is the agent's to answer.)
        if recordingName == nil, let turbo = prefs.turboMeta(hands: HandsStore.shared.on) { meta["turbo"] = turbo }
        history.append(Exchange(asked: asked, answer: answer.isEmpty ? (runError ?? "") : answer, failed: answer.isEmpty,
                                receipt: receipt))
        followUp = ""
        phase = .sending
        Task {
            do {
                let r = try await deck.send(meta: meta, parts: [])
                begin(r.clip_id, asked: note)
            } catch {
                runError = error.localizedDescription
                phase = .finished
            }
        }
    }

    /// What the person writes while the agent works goes into its turn: it reads it at its next step,
    /// and nothing is stopped or begun again. Too late for the turn, it is sent once the run is over.
    func addToRun() {
        let text = followUp.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, phase == .running, let id = clipID else { return }
        guard !stopAsked else {
            flash("It is stopping — send that once it has.")
            return
        }
        if let agent { HandsLink.shared.personAsked(slug: agent.slug, name: agent.name) }
        dropVoice()
        followUp = ""
        Task {
            do {
                let r = try await deck.say(id, text: text)
                guard clipID == id else { return }
                if r.taken == "over" {
                    if phase == .running { addedLate.append(text) } else { notRead([text], sends: true) }
                }
            } catch {
                guard clipID == id else { return }
                // Back in the box: nothing of theirs is lost to a deck that didn't take it.
                followUp = followUp.isEmpty ? text : text + " " + followUp
                let e = error as? DeckError
                flash(e?.status == 404 && e?.message == "Not Found" || e?.status == 405
                      ? "Your Flight Deck needs an update to take a message while an agent works."
                      : error.localizedDescription)
            }
        }
    }

    /// What was added and never read by the agent. After a run that ended well it goes as the next
    /// message by itself; after one that was stopped or failed, it waits in the box.
    private func notRead(_ texts: [String], sends: Bool) {
        let text = texts.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        let typed = followUp.trimmingCharacters(in: .whitespacesAndNewlines)
        followUp = typed.isEmpty ? text : text + "\n" + typed
        if sends && typed.isEmpty && phase == .finished && runError == nil && folder != nil {
            sendFollowUp()
        } else {
            flash("It ended before it read what you added — it is in the box.")
        }
    }

    /// Hand one of the person's recordings to an agent, and follow it in the panel like anything sent.
    func runRecording(_ rec: RecordingInfo, agent slug: String, inputs: [String: String], note: String) async throws {
        guard phase != .sending && phase != .running else {
            throw DeckError(message: "An agent is still working on what you sent. Wait for it, or stop it in the panel.", status: 0)
        }
        HandsLink.shared.personAsked(slug: slug)
        let r = try await deck.runRecording(rec.id, agent: slug, inputs: inputs, note: note, label: Self.label,
                                            hands: HandsStore.shared.on)
        guard phase != .sending && phase != .running else {
            // Something else was sent while this one was starting: the panel stays with that; this
            // run goes on, and its answer is in the agent's chat and under the recording's runs.
            throw DeckError(message: "It was started, but the panel is following what you sent meanwhile. Its answer will be in the agent's chat and in Flight Deck › Connections › Browser › Recordings.", status: 0)
        }
        dropVoice()
        byVoice = false                        // a recording is run with a click
        prefs.agentSlug = slug                 // a follow-up goes to the agent that ran it
        capture = nil
        folder = r.folder
        history = []
        followUp = ""
        recordingName = rec.name
        begin(r.clip_id, asked: "▶ " + rec.name)
        showPanel?(Self.mouseTopLeft())
    }

    private func begin(_ id: String, asked: String) {
        clipID = id
        self.asked = asked
        events = []
        eventTimes = []
        lastEventAt = nil
        live = ""
        answer = ""
        receipt = nil
        runError = nil
        files = []
        nextEvent = 0
        startedAt = Date()
        runByVoice = byVoice
        byVoice = false
        stopAsked = false
        addedLate = []
        speaker.newRun()
        // Said aloud, what the agent does is asked for twice as often: the voice is to keep up with it.
        let pause: UInt64 = saysSteps ? 350_000_000 : 700_000_000
        phase = .running
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            var misses = 0
            while !Task.isCancelled {
                guard let self, self.clipID == id else { return }
                do {
                    let r = try await self.deck.run(id, since: self.nextEvent)
                    misses = 0
                    self.apply(r)
                    if r.done {
                        self.phase = .finished
                        self.ended()
                        let left = (r.unsaid ?? []) + self.addedLate
                        self.addedLate = []
                        self.notRead(left, sends: r.status == "done" && !self.stopAsked)
                        return
                    }
                } catch {
                    misses += 1
                    if misses > 10 {
                        self.runError = error.localizedDescription
                        self.phase = .finished
                        self.ended()
                        return
                    }
                }
                try? await Task.sleep(nanoseconds: pause)
            }
        }
    }

    private func apply(_ r: RunState) {
        if !r.events.isEmpty {
            events.append(contentsOf: r.events)
            lastEventAt = Date()
            eventTimes.append(contentsOf: Array(repeating: Date(), count: r.events.count))
        }
        nextEvent = r.next
        live = r.live ?? ""
        if let res = r.result { answer = res }
        if let mac = r.mac { receipt = mac }
        if let e = r.error { runError = e }
        // What the agent made: what this app sent is no news.
        if let f = r.files { files = f.filter { !Self.sentFiles.contains($0.path) } }
        if !r.done, !stopAsked, saysSteps, let said = r.events.last(where: { $0.narration == true }) { speaker.step(said.text) }
    }

    /// Is what the agent does in this run said aloud?
    private var saysSteps: Bool { prefs.speakSteps && prefs.speakMode.speaks(askedByVoice: runByVoice) }

    func stop() {
        guard let id = clipID else { return }
        stopAsked = true
        speaker.stop()
        Task { await deck.stop(id) }
    }

    private func resetRun() {
        pollTask?.cancel()
        pollTask = nil
        clipID = nil
        folder = nil
        asked = ""
        events = []
        eventTimes = []
        lastEventAt = nil
        live = ""
        answer = ""
        receipt = nil
        runError = nil
        files = []
        history = []
        followUp = ""
        note = nil
        recordingName = nil
        byVoice = false
        speaker.stop()
        dropVoice()
        saidEarly = nil
        listenAfter = false
    }

    func close() {
        dropVoice()
        hidePanel?()
    }

    // ── With the answer ──

    /// Is there a run to copy the log of?
    var hasLog: Bool { (phase == .running || phase == .finished) && !(asked.isEmpty && events.isEmpty) }

    /// The whole run as text to the clipboard: what was asked, every line as it came, the answer. (The window
    /// shows the lines shortened and the repeated ones as one; this is all of them.)
    func copyLog() {
        guard hasLog else { return }
        let about = capture.map { $0.windowTitle.isEmpty ? $0.appName : "\($0.appName) — \($0.windowTitle)" } ?? ""
        let text = ActivityLog.text(asked: asked, events: events, times: eventTimes, startedAt: startedAt, agent: agent?.name ?? "",
                                    about: about, answer: answer.isEmpty ? live : answer, receipt: receipt?.text, error: runError,
                                    running: phase == .running)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        flash("Log copied")
    }

    func copyAnswer() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(answer, forType: .string)
        flash("Copied")
    }

    /// Back into the app the person was in, with the answer pasted where they were.
    func pasteBack() {
        guard !answer.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(answer, forType: .string)
        hidePanel?()
        sourceApp?.activate()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
            Synth.command(9)      // ⌘V, as this app's own
        }
    }

    func openDeck() {
        if let url = URL(string: prefs.deckBase.isEmpty ? "http://localhost:25080" : prefs.deckBase) {
            NSWorkspace.shared.open(url)
        }
    }

    func newTopic() {
        guard let agent else { return }
        Task {
            do {
                try await deck.newTopic(agent.slug)
                flash("New topic with \(agent.name)")
            } catch {
                flash(error.localizedDescription)
            }
        }
    }

    /// A file the agent left in the capture's folder: into Downloads/Captain, then opened.
    func open(_ file: RunFile) {
        guard let id = clipID else { return }
        Task {
            do {
                let data = try await deck.file(id, path: file.path)
                let downloads = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
                    ?? FileManager.default.temporaryDirectory
                let dir = downloads.appendingPathComponent("Captain").appendingPathComponent(folder ?? "capture")
                let target = dir.appendingPathComponent(file.path)
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: target)
                NSWorkspace.shared.open(target)
            } catch {
                flash(error.localizedDescription)
            }
        }
    }

    func flash(_ text: String) {
        note = text
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            if self?.note == text { self?.note = nil }
        }
    }
}

// ── screen.md: what the agent reads first ────────────────────────────

enum ScreenDoc {
    static func markdown(_ c: ScreenCapture, screenText: Bool, selection: Bool, pointer: Bool) -> String {
        var out: [String] = []
        let title = c.windowTitle.isEmpty ? c.appName : c.windowTitle
        out.append("# \(title.isEmpty ? "Screen" : title)")
        out.append("")
        if !c.appName.isEmpty { out.append("- App: \(c.appName)\(c.bundleID.isEmpty ? "" : " (\(c.bundleID))")") }
        if !c.windowTitle.isEmpty && c.windowTitle != c.appName { out.append("- Window: \(c.windowTitle)") }
        if !c.url.isEmpty { out.append("- Address: \(c.url)") }
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss ZZZZZ"
        out.append("- Captured: \(f.string(from: c.capturedAt))")
        if screenText && c.textFrom == "ocr" { out.append("- The text below was read from the screen image (OCR) — the app doesn't share it.") }
        if selection && !c.selection.isEmpty {
            out += ["", "## Selected (what I mean)", "", quote(c.selection)]
        }
        if pointer, let p = c.pointer, !(p.text.isEmpty && p.near.isEmpty) {
            out += ["", "## Under the pointer", ""]
            var line = p.role.isEmpty ? "" : "\(p.role.capitalizedFirst): "
            line += p.text.isEmpty ? "(no label)" : "“\(p.text)”"
            if !p.app.isEmpty && p.app != c.appName { line += " — in \(p.app)" }
            out.append(line)
            if !p.near.isEmpty { out += ["", "Around it:", "", quote(p.near)] }
        }
        if screenText {
            if !c.visibleText.isEmpty { out += ["", "## On screen", "", c.visibleText] }
            if !c.moreText.isEmpty { out += ["", "## The rest of the window (not on screen)", "", c.moreText] }
            if !c.hasText { out += ["", "(No text could be read from this window.)"] }
        }
        return out.joined(separator: "\n") + "\n"
    }

    static func selection(_ c: ScreenCapture) -> String {
        var head = "# Selected in \(c.appName.isEmpty ? "the app" : c.appName)"
        if !c.windowTitle.isEmpty && c.windowTitle != c.appName { head += " — \(c.windowTitle)" }
        return head + "\n\n" + c.selection + "\n"
    }

    private static func quote(_ s: String) -> String {
        s.components(separatedBy: "\n").map { "> " + $0 }.joined(separator: "\n")
    }
}

extension String {
    var capitalizedFirst: String { prefix(1).uppercased() + dropFirst() }
}
