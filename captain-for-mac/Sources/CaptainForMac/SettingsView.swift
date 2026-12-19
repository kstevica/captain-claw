import AVFoundation
import Combine
import ServiceManagement
import Speech
import SwiftUI

enum Permissions {
    enum Pane: String {
        case accessibility = "Privacy_Accessibility"
        case screen = "Privacy_ScreenCapture"
        case microphone = "Privacy_Microphone"
        case speech = "Privacy_SpeechRecognition"
    }

    static func open(_ pane: Pane) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane.rawValue)") {
            NSWorkspace.shared.open(url)
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        TabView(selection: $captain.settingsTab) {
            ConnectionTab().tabItem { Label("Flight Deck", systemImage: "antenna.radiowaves.left.and.right") }.tag("deck")
            TriggerTab().tabItem { Label("Trigger", systemImage: "keyboard") }.tag("trigger")
            CaptureTab().tabItem { Label("What it reads", systemImage: "text.viewfinder") }.tag("capture")
            VoiceTab().tabItem { Label("Voice", systemImage: "mic") }.tag("voice")
            PermissionsTab().tabItem { Label("Permissions", systemImage: "lock.shield") }.tag("permissions")
            HandsTab().tabItem { Label("Hands", systemImage: "hand.point.up.left") }.tag("hands")
            RecordingsTab().tabItem { Label("Recordings", systemImage: "record.circle") }.tag("recordings")
            GoLiveTab().tabItem { Label("Go live", systemImage: "dot.radiowaves.left.and.right") }.tag("live")
            AboutTab().tabItem { Label("About", systemImage: "info.circle") }.tag("about")
        }
        .padding(18)
        .frame(width: 660, height: 470)
    }
}

struct ConnectionTab: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                TextField("Flight Deck address", text: $prefs.deckURL, prompt: Text("http://localhost:25080"))
                    .textFieldStyle(.roundedBorder)
                if captain.connected {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.seal.fill").foregroundStyle(.green)
                        VStack(alignment: .leading, spacing: 2) {
                            if let me = captain.me {
                                Text("Connected as \(me.user.name.isEmpty ? me.user.email : me.user.name) to \(me.deck.name)")
                                Text("\(me.agents.count) agent\(me.agents.count == 1 ? "" : "s") · captures go to \(me.screen?.folder ?? "screen-clips")")
                                    .font(.caption).foregroundStyle(.secondary)
                            } else if let err = captain.meError {
                                Text(err).foregroundStyle(.orange)
                            } else {
                                Text("Connected")
                            }
                        }
                        Spacer()
                        Button("Disconnect") { captain.disconnect() }
                    }
                } else if let p = captain.pairing {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Approve this code in Flight Deck (a browser window opened):")
                        Text(p.code)
                            .font(.system(size: 26, weight: .semibold, design: .monospaced))
                            .tracking(4)
                            .foregroundStyle(accent)
                            .textSelection(.enabled)
                        HStack {
                            ProgressView().controlSize(.small)
                            Text("Waiting for the approval…").foregroundStyle(.secondary)
                            Spacer()
                            Button("Open it again") {
                                if let url = URL(string: prefs.deckBase + p.approve_path) { NSWorkspace.shared.open(url) }
                            }
                            Button("Cancel") { captain.cancelPairing() }
                        }
                    }
                } else {
                    HStack {
                        Text("Not connected").foregroundStyle(.secondary)
                        Spacer()
                        Button("Connect") { captain.connect() }
                            .buttonStyle(.borderedProminent).tint(accent)
                            .disabled(prefs.deckBase.isEmpty)
                    }
                }
                if !captain.pairState.isEmpty && captain.pairing == nil {
                    Text(captain.pairState).font(.caption).foregroundStyle(.orange)
                }
            } header: {
                Text("Your Flight Deck")
            } footer: {
                Text("Captain asks the deck for a connection; you approve it there, signed in. The app gets a token of its own — remove it any time in Flight Deck → Connections → Browser.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if captain.connected, let agents = captain.me?.agents, !agents.isEmpty {
                Section("Send to") {
                    Picker("Agent", selection: $prefs.agentSlug) {
                        ForEach(agents) { a in
                            Text(a.name + (a.running ? "" : " · \(a.status ?? "")")).tag(a.slug)
                        }
                    }
                }
            }
            Section("Look") {
                Picker("Text size", selection: $prefs.textSize) {
                    Text("Small").tag(12.0)
                    Text("Medium").tag(13.0)
                    Text("Large").tag(15.0)
                    Text("Larger").tag(17.0)
                }
                LaunchAtLogin()
            }
        }
        .formStyle(.grouped)
        .task { if captain.connected && captain.me == nil { await captain.refreshMe() } }
    }
}

struct LaunchAtLogin: View {
    @State private var on = SMAppService.mainApp.status == .enabled
    @State private var problem: String?

    var body: some View {
        VStack(alignment: .leading) {
            Toggle("Open Captain when I log in", isOn: Binding(get: { on }, set: { want in
                do {
                    if want { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
                    on = want
                    problem = nil
                } catch {
                    problem = error.localizedDescription
                }
            }))
            if let problem { Text(problem).font(.caption).foregroundStyle(.orange) }
        }
    }
}

struct TriggerTab: View {
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                Picker("Hold this key", selection: $prefs.holdKey) {
                    ForEach(HoldKey.allCases) { k in Text(k.label).tag(k) }
                }
                if prefs.holdKey != .off {
                    HStack {
                        Text("For")
                        Slider(value: $prefs.holdSeconds, in: 0.5...5, step: 0.5)
                        Text(String(format: "%.1f s", prefs.holdSeconds)).monospacedDigit().frame(width: 44, alignment: .trailing)
                    }
                }
            } header: {
                Text("Hold a key")
            } footer: {
                Text(prefs.holdKey == .fn
                     ? "Hold fn alone; a ring by the pointer fills, then Captain opens. Any other key cancels it, so fn shortcuts keep working. If the 🌐 key also opens emoji or dictation, set System Settings → Keyboard → “Press 🌐 key to” → Do Nothing."
                     : "Hold the key alone; a ring by the pointer fills, then Captain opens. Any other key cancels it.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Toggle("Show a floating Captain button", isOn: $prefs.floatingButton)
                Text("Click it — or the Captain icon in the menu bar — to ask about what's on screen. Drag it anywhere.")
                    .font(.caption).foregroundStyle(.secondary)
            } header: {
                Text("Or click a button")
            }
            Section {
                Text("While Captain is open, keep holding the key and talk: letting go ends it (set Voice → Listen when Captain opens).")
                    .font(.caption).foregroundStyle(.secondary)
            } header: {
                Text("Hold to talk")
            }
        }
        .formStyle(.grouped)
    }
}

struct CaptureTab: View {
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                Toggle("The window's text", isOn: $prefs.includeScreenText)
                Toggle("What's under the pointer", isOn: $prefs.includePointer)
                Toggle("Read the screen image when an app doesn't share its text (OCR)", isOn: $prefs.ocrFallback)
            } header: {
                Text("Read")
            } footer: {
                Text("The selection always goes first — it's what you mean; the rest is context. Each piece shows as a chip you can switch off before sending.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Toggle("Copy the selection when the app doesn't share it", isOn: $prefs.copyFallback)
                Text("Presses ⌘C for you and puts your clipboard back as it was.")
                    .font(.caption).foregroundStyle(.secondary)
            } header: {
                Text("Selection")
            }
            Section {
                Picker("Screenshot", selection: $prefs.screenshotMode) {
                    ForEach(ScreenshotMode.allCases) { m in Text(m.label).tag(m) }
                }
                Text("The agent sees the picture too. Needs Screen Recording (Permissions).")
                    .font(.caption).foregroundStyle(.secondary)
            } header: {
                Text("Screenshot")
            }
        }
        .formStyle(.grouped)
    }
}

struct VoiceTab: View {
    @EnvironmentObject var prefs: Prefs
    @ObservedObject private var speaker = Speaker.shared
    @State private var deckVoice: VoiceInfo?
    private let locales = VoiceInput.locales()

    private var deckNote: String {
        guard prefs.speakWith == .deck else { return "This Mac's own voice makes the sound; nothing leaves the Mac for it." }
        guard let info = deckVoice else { return "Flight Deck's voice needs Soniox connected there; without it this Mac's own voice speaks." }
        return info.connected
            ? "Flight Deck makes the sound with your Soniox connection: the line that is spoken goes to Soniox."
            : "Your Flight Deck has no Soniox connection (Connections → Soniox), so this Mac's own voice speaks."
    }

    private var earNote: String {
        guard prefs.hearWith == .deck else {
            return "Apple's speech recognition. Not every language works offline; with “Only on this Mac” off, Apple may process the audio."
        }
        let usual = "What you say goes to Soniox through your Flight Deck, with its Soniox connection, while you speak; the language is a hint, others are understood too. If Soniox can't listen, this Mac's own recognition does."
        guard let info = deckVoice else { return usual }
        if info.listens != true { return "Your Flight Deck needs an update before it can do this; until then this Mac's own recognition listens." }
        if !info.connected { return "Your Flight Deck has no Soniox connection (Connections → Soniox), so this Mac's own recognition listens." }
        return usual
    }

    var body: some View {
        Form {
            Section {
                Picker("Microphone", selection: $prefs.voiceMode) {
                    ForEach(VoiceMode.allCases) { m in Text(m.label).tag(m) }
                }
                Toggle("Send when I stop talking", isOn: $prefs.voiceAutoSend)
                    .disabled(prefs.voiceMode == .off)
            } header: {
                Text("Say the task")
            } footer: {
                Text("Hold the key until the ring is full, then talk: let go right away, or keep holding while you talk. Your words go into the task box as you speak; a pause ends it, and so does letting go after you said something. With “Send when I stop talking”, that also sends it.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Picker("Speak", selection: $prefs.speakMode) {
                    ForEach(SpeakMode.allCases) { m in Text(m.label).tag(m) }
                }
                Toggle("Also say what the agent is doing", isOn: $prefs.speakSteps)
                    .disabled(prefs.speakMode == .never)
                Picker("Voice", selection: $prefs.speakWith) {
                    ForEach(SpeakWith.allCases) { w in Text(w.label).tag(w) }
                }
                .disabled(prefs.speakMode == .never)
                if prefs.speakWith == .deck, let info = deckVoice, info.connected {
                    Picker("Flight Deck's voice", selection: $prefs.speakVoice) {
                        Text("The usual one (\(info.voice))").tag("")
                        ForEach(info.voices, id: \.self) { v in Text(v).tag(v) }
                    }
                    .disabled(prefs.speakMode == .never)
                }
                Toggle("Stop talking when I speak (with headphones)", isOn: $prefs.speakInterrupt)
                    .disabled(prefs.speakMode == .never || prefs.voiceMode == .off)
                HStack {
                    Button(speaker.speaking ? "Stop" : "Try it") {
                        speaker.speaking ? speaker.stop() : speaker.say("This is how Captain sounds when a task is done.", kind: .sample)
                    }
                    if speaker.speaking || !speaker.through.isEmpty {
                        Text(speaker.through == "deck" ? "Flight Deck's voice" : (speaker.through == "mac" ? "This Mac's voice" : "…"))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                if let problem = speaker.problem {
                    Text(problem).font(.caption).foregroundStyle(.orange)
                }
            } header: {
                Text("Hear how it went")
            } footer: {
                Text("When a task ends or waits for your answer on the Mac, Captain says one short sentence, two at most; the whole answer stays in the panel. With “Also say what the agent is doing”, you hear its short notes while it works. Esc stops the voice, for the rest of that task's notes too. With “Stop talking when I speak” and headphones on, the microphone listens while Captain tells how a task ended (when your dictation language is the answer's), and what you say then is put in the message box for you to send; through speakers it would hear Captain itself, so there it stays off: hold the key or click the mic to speak up. A question on the Mac is answered with a click, never by voice. \(deckNote)")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Speech to text") {
                Picker("Speech to text", selection: $prefs.hearWith) {
                    ForEach(HearWith.allCases) { h in Text(h.label).tag(h) }
                }
                Picker("Language", selection: $prefs.voiceLocale) {
                    Text("This Mac's (\(Locale.current.identifier))").tag("")
                    ForEach(locales, id: \.identifier) { l in
                        Text(Locale.current.localizedString(forIdentifier: l.identifier) ?? l.identifier).tag(l.identifier)
                    }
                }
                Toggle(prefs.hearWith == .deck ? "If this Mac has to listen instead: no audio leaves it" : "Only on this Mac (no audio leaves it)",
                       isOn: $prefs.onDeviceSpeech)
                Text(earNote)
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .disabled(false)
        .task { deckVoice = try? await Captain.shared.deck.voiceInfo() }
    }
}

struct PermissionsTab: View {
    @State private var tick = 0
    private let timer = Timer.publish(every: 1.5, on: .main, in: .common).autoconnect()

    var body: some View {
        Form {
            Section {
                row("Accessibility", "Read the screen's text, the selection and the held key.",
                    ScreenReader.trusted, ask: { ScreenReader.askForTrust() }, pane: .accessibility)
                row("Screen Recording", "Screenshots, and reading text off the screen (OCR).",
                    ScreenImage.allowed, ask: { ScreenImage.askForPermission() }, pane: .screen)
                row("Microphone", "Saying the task.", VoiceInput.micAllowed,
                    ask: { AVCaptureDevice.requestAccess(for: .audio) { _ in } }, pane: .microphone)
                row("Speech Recognition", "Turning what you say into text on this Mac (with Soniox: only when it can't listen).", VoiceInput.speechAllowed,
                    ask: { SFSpeechRecognizer.requestAuthorization { _ in } }, pane: .speech)
            } header: {
                Text("What macOS lets Captain do")
            } footer: {
                Text("Screen Recording takes effect after Captain restarts. "
                     + (AppSignature.current.keepsPermissions
                        ? "An update keeps what you allowed."
                        : "This build isn't signed with a Developer ID, so a new build of the app asks again."))
                    .font(.caption).foregroundStyle(.secondary)
            }
            .id(tick)
            Section {
                Button("Restart Captain") {
                    let path = Bundle.main.bundlePath
                    let task = Process()
                    task.launchPath = "/bin/sh"
                    task.arguments = ["-c", "sleep 0.6; open \"\(path)\""]
                    try? task.run()
                    NSApp.terminate(nil)
                }
            }
        }
        .formStyle(.grouped)
        .onReceive(timer) { _ in tick += 1 }
    }

    private func row(_ name: String, _ why: String, _ ok: Bool, ask: @escaping () -> Void, pane: Permissions.Pane) -> some View {
        HStack(alignment: .top) {
            Image(systemName: ok ? "checkmark.circle.fill" : "circle.dashed")
                .foregroundStyle(ok ? .green : .orange)
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                Text(why).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !ok {
                Button("Allow…") {
                    ask()
                    Permissions.open(pane)
                }
            }
        }
    }
}

// ── Hands: may agents use this Mac ───────────────────────────────────

struct HandsTab: View {
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var prefs = Prefs.shared
    @ObservedObject private var link = HandsLink.shared

    private struct Row: Identifiable {
        let agent: String
        let app: String
        let answer: String
        var id: String { agent + "\n" + app }
    }

    private var rows: [Row] {
        store.answers.keys.sorted().flatMap { agent in
            (store.answers[agent] ?? [:]).keys.sorted().map { Row(agent: agent, app: $0, answer: store.answers[agent]?[$0] ?? "") }
        }
    }

    private var linkColor: Color {
        switch link.state {
        case .connected: return .green
        case .connecting, .waiting: return .orange
        case .denied: return .red
        case .off, .noDeck: return .gray
        }
    }

    private func chooseFilesFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = store.filesURL.deletingLastPathComponent()
        panel.prompt = "Use this folder"
        panel.message = "Files from your agents are saved here, and an agent may take what is in this folder without asking."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if let why = HandsStore.badFilesFolder(url) {
            let alert = NSAlert()
            alert.messageText = "That folder can't be used"
            alert.informativeText = why
            alert.runModal()
            return
        }
        store.filesFolder = (url.path as NSString).abbreviatingWithTildeInPath
    }

    var body: some View {
        Form {
            Section {
                Toggle("Agents can use this Mac", isOn: $store.on)
                Toggle("Terminal and scripting apps too", isOn: $store.terminals)
                    .disabled(!store.on)
                Toggle("Any app, without asking for each", isOn: $store.anyApp)
                    .disabled(!store.on)
                if store.on, store.anyApp {
                    Text("Your agents use any app without the “let it use this app?” question. Still asked, each time: anything that can't be taken back (unless you switch that off below). Still asked, app by app: apps that run commands, and any task that didn't start at this Mac (away mode). An app you answered Never for stays never.")
                        .font(.caption).foregroundStyle(.orange)
                }
                Toggle("Don't ask before steps that can't be taken back", isOn: Binding(get: { store.noAsk }, set: { want in
                    if want {
                        // Said twice: this is the switch that takes the last question away.
                        let alert = NSAlert()
                        alert.alertStyle = .critical
                        alert.messageText = "Let your agents send, delete, pay and install without asking?"
                        alert.informativeText = "With this on, an agent presses anything in the apps it may use — Send, Delete, Buy, Install, OK in a warning — without asking you first. What it did without asking is written in the record below. You can stop an agent with Esc twice.\n\nStill asked: a task that didn't start at this Mac (away mode), and opening a file that runs. Password managers, System Settings and the system's own prompts stay off limits."
                        alert.addButton(withTitle: "Keep asking")
                        alert.addButton(withTitle: "Don't ask")
                        guard alert.runModal() == .alertSecondButtonReturn else { return }
                    }
                    store.noAsk = want
                }))
                    .disabled(!store.on)
                if store.on, store.noAsk {
                    Text("Your agents send, delete, pay and install without asking you first. Still asked: a task that didn't start at this Mac (away mode), opening a file that runs, and taking a file from outside the folder for files. The record below says what went without a question.")
                        .font(.caption).foregroundStyle(.red)
                }
                Toggle("Bring the window an agent works in to the front", isOn: $store.front)
                    .disabled(!store.on)
                Text(store.front
                     ? "You see what an agent is doing: the window it reads or works comes in front of your others, out of the Dock too. It waits while you are typing. To go on working in another window meanwhile, switch this off."
                     : "Agents work windows where they are, also behind others. An app comes to the front only for a click with the pointer, and goes back after it.")
                    .font(.caption).foregroundStyle(.secondary)
                Toggle("Agents can pass files", isOn: $store.files)
                    .disabled(!store.on)
                if store.on, store.files {
                    HStack(spacing: 8) {
                        Text((store.filesURL.path as NSString).abbreviatingWithTildeInPath)
                            .font(.callout).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Choose…") { chooseFilesFolder() }
                        Button("Show") {
                            try? FileManager.default.createDirectory(at: store.filesURL, withIntermediateDirectories: true)
                            NSWorkspace.shared.open(store.filesURL)
                        }
                    }
                    Text("Files your agents send to this Mac are saved in this folder, and an agent may take what is in it without asking. For a file anywhere else you are asked each time, also when other questions are switched off. Keys, sign-ins and what apps keep in the Library are never passed. A file can be 8 MB at most.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                HStack(spacing: 6) {
                    Circle().fill(linkColor).frame(width: 8, height: 8)
                    Text(link.state.words).font(.callout).foregroundStyle(.secondary)
                }
            } footer: {
                Text("Off: no agent reads or works anything here, and this Mac isn't on your Flight Deck's list for agents. On: your own agents can, app by app — the first time one wants an app, this Mac asks you (unless you let them use any app without asking). Anything that can't be taken back (send, delete, pay, install…) needs your yes each time, unless you switch that question off. Password managers, System Settings, the system's own prompts, Captain's windows and your Flight Deck are never theirs. Esc twice stops an agent.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Toggle("Turbo: do short requests the quick way", isOn: $prefs.turbo)
                    .disabled(!store.on)
                Toggle("Check progress with Jev", isOn: $prefs.turboJev)
                    .disabled(!store.on || !prefs.turbo)
                Picker("Pictures for Jev", selection: $prefs.turboPictures) {
                    ForEach(TurboPictures.allCases) { Text($0.label).tag($0) }
                }
                .disabled(!store.on || !prefs.turbo || !prefs.turboJev)
                if store.on, prefs.turbo, prefs.turboJev, prefs.turboPictures != .off {
                    Text(prefs.turboPictures == .send
                         ? "After the steps, a picture of the window they were done in goes to Jev (TypeSafe's service, outside your Flight Deck) with the check. A picture shows everything in the window, also what you didn't ask about. Jev's reading of pictures is still a preview. Needs Screen Recording allowed for Captain."
                         : "After the steps, your agent's model looks at a picture of the window and Jev gets its description, never the picture. A few seconds slower. The agent needs a model that sees pictures, and Captain needs Screen Recording allowed.")
                        .font(.caption).foregroundStyle(.orange)
                }
            } header: {
                Text("Turbo")
            } footer: {
                Text("On: what you ask in a few words (“click Sheet3”, “fill this in and save”) is done in seconds. Your agent's model plans the steps from the window alone, without its long conversation, and its closing sentence is checked against what really ran. Anything bigger (writing, files, the web, a judgement) goes to the agent as before, and so does everything while your privacy gate is on. The questions this Mac asks you stay the same, and Esc twice still stops it. Jev is told your request and what the steps answered, and says whether it is done and on track; it needs a Jev key in your Flight Deck. Without one, your agent's model does that check.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Toggle("Live view: send pictures of the window an agent is working", isOn: $prefs.liveView)
                    .disabled(!store.on)
                Picker("A picture", selection: $prefs.liveEvery) {
                    ForEach(LiveView.paces, id: \.self) { pace in
                        Text(pace <= 0 ? "As fast as they are described" : pace == 1 ? "Every second" : "Every \(pace.formatted()) s").tag(pace)
                    }
                }
                .disabled(!store.on || !prefs.liveView)
                Picker("The agent goes by the last", selection: $prefs.liveKeep) {
                    ForEach(LiveView.keeps, id: \.self) { Text("\($0) pictures").tag($0) }
                }
                .disabled(!store.on || !prefs.liveView)
                if store.on, prefs.liveView {
                    Text(!link.deckLive && link.state.isConnected ? "Your Flight Deck doesn't take a live view yet: it needs an update."
                         : link.liveWords.isEmpty ? "Nothing is going out now: pictures go only while an agent is working a window here." : link.liveWords)
                        .font(.caption).foregroundStyle(link.liveWords.hasPrefix("Sending") ? .orange : .secondary)
                }
            } header: {
                Text("Live view")
            } footer: {
                Text("For windows that don't wait, like a game. While an agent's run is working a window here, a picture of that window goes to your Flight Deck every so often. Your agent's model describes each one, apart from the agent's turn, and the agent chooses its next move from the last few descriptions instead of asking for a picture and waiting. Every picture is a call to the agent's model, so a faster pace costs more; a picture in which nothing changed costs nothing. Only the window being worked is pictured, never while you use it yourself, and no picture is kept. Needs Screen Recording allowed for Captain and a model that sees pictures; off while your privacy gate is on.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Toggle("Away mode", isOn: Binding(get: { store.away }, set: { store.setAway($0) }))
                    .disabled(!store.on)
                Picker("Stays on for", selection: $store.awayHours) {
                    Text("1 hour").tag(1.0)
                    Text("4 hours").tag(4.0)
                    Text("8 hours").tag(8.0)
                    Text("24 hours").tag(24.0)
                    Text("Until I turn it off").tag(0.0)
                }
                .disabled(!store.on || store.away)
                Toggle("Keep the display awake while it is on", isOn: $store.awayKeepAwake)
                    .disabled(!store.on)
                if case .connected = link.state, !link.deckAway {
                    Text("Your Flight Deck is older and doesn't know away mode yet: until it is updated, questions stay on this Mac and a task from your phone isn't told apart from one you start here.")
                        .font(.callout).foregroundStyle(.orange)
                }
                if store.away, let until = store.awayUntil, until < Date.distantFuture {
                    Text("On until \(until.formatted(date: .omitted, time: .shortened)).").font(.callout).foregroundStyle(.secondary)
                }
            } header: {
                Text("When you're not at the Mac")
            } footer: {
                Text("Off: a task you send from your phone, or one that runs on a schedule, doesn't touch this Mac, and questions are asked only here. On: such a task can use this Mac, and each question also goes to your phone through Flight Deck — from there you can say “Only now” or “Not now” for an app, and “Allow this once” or “Don't” for something that can't be taken back. “Always” and “Never” are still said here. Apps that run commands are never used for a task that didn't start at the Mac. It can only be turned on here, and turns itself off after the time you chose. A locked Mac can't be worked: keeping the display awake keeps it from locking by itself — and leaves it open to anyone who walks up to it.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let w = store.working {
                Section("Now") {
                    HStack {
                        Text("\(store.label(w.agent)) \(w.paused ? "is paused in" : "is working in") \(w.app)")
                        Spacer()
                        if w.paused { Button("Go on") { HandsLink.shared.goOn(w.agent) } }
                        Button("Stop") { store.stop(w.agent) }
                    }
                }
            }
            if !store.stopped.isEmpty {
                Section("Stopped") {
                    ForEach(store.stopped, id: \.self) { agent in
                        HStack {
                            Text(store.label(agent))
                            Spacer()
                            Button("Let it again") { store.letAgain(agent) }
                        }
                    }
                }
            }
            Section("Your answers") {
                if rows.isEmpty {
                    Text("No agent has asked for an app yet.").foregroundStyle(.secondary)
                }
                ForEach(rows, id: \.id) { row in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.names[row.app] ?? row.app)
                            Text(store.label(row.agent)).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(row.answer == "always" ? "Always" : "Never")
                            .foregroundStyle(row.answer == "always" ? Color.green : Color.orange)
                        Button("Forget") { store.set(row.agent, row.app, name: "", nil) }
                    }
                }
            }
            if !store.log.isEmpty {
                Section("Recent") {
                    ForEach(store.log.suffix(12).reversed()) { line in
                        HStack(alignment: .top) {
                            Text(line.at, style: .time).font(.caption).foregroundStyle(.secondary)
                            Text((line.agent.isEmpty ? "" : store.label(line.agent) + ": ") + line.words)
                                .font(.caption)
                                .foregroundStyle(line.refused ? Color.orange : Color.primary)
                        }
                    }
                }
            }
        }
        .formStyle(.grouped)
    }
}
