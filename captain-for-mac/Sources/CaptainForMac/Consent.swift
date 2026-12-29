import AppKit
import ApplicationServices
import Combine
import Foundation

// Hands plan H2: the person stays in charge. Everything an agent asks of this
// Mac passes the gate first:
//   · off until switched on;
//   · app by app — Never / Only now / Always, asked in a window of this app;
//   · never, whatever the answers: password managers, the system's own prompts
//     and settings, this app's windows, the person's Flight Deck;
//   · a yes before anything that can't be taken back (Risk.swift says which) —
//     for that one step, for half an hour, or always: a longer yes covers one
//     agent, one app and one reason, and is taken back in Settings;
//   · the person's own input in the window pauses the agent;
//   · Stop, which holds until the person lets the agent again.
// The decisions are code in this app. No request can change them.

extension Notification.Name {
    static let handsStopped = Notification.Name("captain.hands.stopped")
}

/// A yes that lasts: one agent, one kind of step (or one app), for half an hour or until the person takes it back.
struct LastingYes: Codable, Equatable, Identifiable {
    let agent: String
    /// What it covers, exactly (`HandsGate.stepKey`, `copyKey`, `appKey`).
    let key: String
    /// The app or the folder, and what is allowed there, for the list in Settings.
    let app: String
    let words: String
    /// Nil: always.
    let until: Date?
    var id: String { agent + "\n" + key }
}

/// What the person has decided, and what is going on now.
@MainActor
final class HandsStore: ObservableObject {
    static let shared = HandsStore(defaults: .standard)

    struct Working: Equatable {
        var agent: String
        var app: String
        var paused: Bool
    }

    struct Line: Identifiable {
        let id = UUID()
        let at: Date
        let agent: String
        let app: String
        let words: String
        let refused: Bool
    }

    private let d: UserDefaults?
    @Published var on: Bool { didSet { d?.set(on, forKey: "handsOn") } }
    @Published var terminals: Bool { didSet { d?.set(terminals, forKey: "handsTerminals") } }
    /// Any app without the "let it use this app?" question (off until the person turns it on here). It lifts that one
    /// question, for a task started at the Mac — nothing else: see `HandsGate.anyApp`.
    @Published var anyApp: Bool { didSet { d?.set(anyApp, forKey: "handsAnyApp") } }
    /// No yes-question before a step that can't be taken back (off until the person turns it on here, and says so
    /// twice). What it doesn't lift: see `HandsGate.goesUnasked`.
    @Published var noAsk: Bool { didSet { d?.set(noAsk, forKey: "handsNoAsk") } }
    /// The window an agent works in comes to the front (Front.swift). On unless the person turns it off.
    @Published var front: Bool { didSet { d?.set(front, forKey: "handsFront") } }
    /// How fast an agent's pointer travels (AgentPointer.swift). Normal unless the person chooses another.
    @Published var pointerSpeed: PointerSpeed { didSet { d?.set(pointerSpeed.rawValue, forKey: "handsPointerSpeed") } }
    /// Files pass between this Mac and an agent (Files.swift). On unless the person turns it off.
    @Published var files: Bool { didSet { d?.set(files, forKey: "handsFiles") } }
    /// The folder files from agents are saved in; what is in it an agent takes without a question.
    @Published var filesFolder: String { didSet { d?.set(filesFolder, forKey: "handsFilesFolder") } }
    /// agent → app → "always" | "never". "Only now" is never kept.
    @Published var answers: [String: [String: String]] { didSet { d?.set(answers, forKey: "handsAnswers") } }
    /// The longer answers. "Always" is kept; "for 30 min" is over when this app is.
    @Published private(set) var lasting: [LastingYes] {
        didSet { d?.set(try? JSONEncoder().encode(lasting.filter { $0.until == nil }), forKey: "handsLasting") }
    }
    /// The clock the longer answers go by (the self-test turns it by hand).
    var now: () -> Date = { Date() }
    /// app → its name, for the list in Settings.
    @Published var names: [String: String] { didSet { d?.set(names, forKey: "handsAppNames") } }
    /// Agents the person stopped: nothing of theirs runs until "Let it again".
    @Published var stopped: [String] { didSet { d?.set(stopped, forKey: "handsStopped") } }
    /// An agent's id → the name it goes by (the deck says both; answers are kept by id, so a rename keeps them).
    @Published var agentNames: [String: String] { didSet { d?.set(agentNames, forKey: "handsAgentNames") } }
    /// Away mode is on until then (nil: off). Turned on only here, at the Mac; kept across a restart.
    @Published var awayUntil: Date? { didSet { d?.set(awayUntil, forKey: "handsAwayUntil") } }
    /// How long away mode stays on once turned on, in hours (0: until it is turned off).
    @Published var awayHours: Double { didSet { d?.set(awayHours, forKey: "handsAwayHours") } }
    /// Keep the display awake while away mode is on (a Mac that locks itself can't be worked).
    @Published var awayKeepAwake: Bool { didSet { d?.set(awayKeepAwake, forKey: "handsAwayKeepAwake") } }
    @Published var working: Working?
    @Published var log: [Line] = []
    /// Agents with a session open on this Mac.
    var active: Set<String> = []

    /// *defaults* nil: nothing is kept (the self-test never touches the person's own answers).
    init(defaults: UserDefaults?) {
        d = defaults
        on = defaults?.bool(forKey: "handsOn") ?? false
        // On unless the person turned them off: a terminal is asked for like any app, with its own words.
        terminals = (defaults?.object(forKey: "handsTerminals") as? Bool) ?? true
        anyApp = defaults?.bool(forKey: "handsAnyApp") ?? false
        noAsk = defaults?.bool(forKey: "handsNoAsk") ?? false
        front = (defaults?.object(forKey: "handsFront") as? Bool) ?? true
        pointerSpeed = PointerSpeed(rawValue: defaults?.string(forKey: "handsPointerSpeed") ?? "") ?? .normal
        files = (defaults?.object(forKey: "handsFiles") as? Bool) ?? true
        filesFolder = defaults?.string(forKey: "handsFilesFolder") ?? HandsStore.usualFilesFolder
        answers = (defaults?.dictionary(forKey: "handsAnswers") as? [String: [String: String]]) ?? [:]
        lasting = defaults?.data(forKey: "handsLasting").flatMap { try? JSONDecoder().decode([LastingYes].self, from: $0) } ?? []
        names = (defaults?.dictionary(forKey: "handsAppNames") as? [String: String]) ?? [:]
        stopped = defaults?.stringArray(forKey: "handsStopped") ?? []
        agentNames = (defaults?.dictionary(forKey: "handsAgentNames") as? [String: String]) ?? [:]
        awayUntil = defaults?.object(forKey: "handsAwayUntil") as? Date
        awayHours = (defaults?.object(forKey: "handsAwayHours") as? Double) ?? 8
        awayKeepAwake = defaults?.bool(forKey: "handsAwayKeepAwake") ?? false
    }

    /// Away mode: questions also go to the person's phone, and a task that came from there may use this Mac.
    var away: Bool { on && (awayUntil.map { $0 > Date() } ?? false) }

    func setAway(_ wanted: Bool) {
        if wanted, !on { return }                  // it is part of agents using this Mac at all
        if !wanted, awayUntil == nil { return }
        awayUntil = wanted ? (awayHours > 0 ? Date().addingTimeInterval(awayHours * 3600) : .distantFuture) : nil
        note("", "", wanted ? "The person turned away mode on." : "Away mode is off.")
    }

    /// The time the person chose is over: away mode turns itself off. True when it just did.
    @discardableResult
    func awayTick() -> Bool {
        guard let until = awayUntil, until <= Date() else { return false }
        awayUntil = nil
        note("", "", "Away mode turned itself off: its time is over.")
        return true
    }

    /// The name *agent* goes by.
    func label(_ agent: String) -> String { agentNames[agent] ?? agent }

    func answer(_ agent: String, _ app: String) -> String? { answers[agent]?[app] }

    func set(_ agent: String, _ app: String, name: String, _ answer: String?) {
        var mine = answers[agent] ?? [:]
        mine[app] = answer
        answers[agent] = mine.isEmpty ? nil : mine
        if answer != nil { names[app] = name }
    }

    // ── A yes that lasts ──

    static let halfHour: TimeInterval = 1800

    /// Does it still hold? (One that ends later than half an hour from now is from before the clock was set back.)
    func holds(_ y: LastingYes) -> Bool {
        guard let until = y.until else { return true }
        let left = until.timeIntervalSince(now())
        return left > 0 && left <= Self.halfHour
    }

    func allowed(_ agent: String, _ key: String) -> LastingYes? {
        lasting.first { $0.agent == agent && $0.key == key && holds($0) }
    }

    func allow(_ y: LastingYes) {
        lasting = lasting.filter { holds($0) && !($0.agent == y.agent && $0.key == y.key) } + [y]
    }

    func forget(_ y: LastingYes) { lasting.removeAll { $0.agent == y.agent && $0.key == y.key } }

    func stop(_ agent: String) {
        if !stopped.contains(agent) { stopped.append(agent) }
        // Stopped: what was allowed "for 30 min" is over. "Always" stays, as it does for an app.
        if lasting.contains(where: { $0.agent == agent && $0.until != nil }) { lasting.removeAll { $0.agent == agent && $0.until != nil } }
        if working?.agent == agent { working = nil }
        note(agent, "", "Stopped by the person.", refused: true)
        NotificationCenter.default.post(name: .handsStopped, object: agent)
    }

    /// Stop from anywhere: every agent with a session here.
    func stopAll() {
        var all = active
        if let w = working { all.insert(w.agent) }
        all.forEach(stop)
    }

    func letAgain(_ agent: String) { stopped.removeAll { $0 == agent } }

    /// The record: plain words, never typed text or a field's value.
    func note(_ agent: String, _ app: String, _ words: String, refused: Bool = false) {
        log.append(Line(at: Date(), agent: agent, app: app, words: words, refused: refused))
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }
}

/// Apps no answer can open to an agent.
enum NeverList {
    static let passwords: Set<String> = [
        "com.apple.Passwords", "com.apple.Passwords.MenuBarExtra", "com.apple.keychainaccess", "com.1password.1password",
        "com.agilebits.onepassword7", "com.agilebits.onepassword-osx", "com.bitwarden.desktop", "com.dashlane.Dashlane",
        "com.dashlane.dashlanephonefinal", "com.lastpass.LastPass", "com.lastpass.lastpassmacdesktop", "org.keepassxc.keepassxc",
        "in.sinew.Enpass-Desktop", "com.callpod.keepermac.lite", "me.proton.pass.electron", "com.nordpass.macos.nordpass",
        "com.markmcguill.strongbox.mac", "com.siber.roboform",
    ]

    /// The system's own prompts (passwords, permissions, "are you sure you want to open…"), and its settings.
    static let system: Set<String> = [
        "com.apple.SecurityAgent", "com.apple.coreservices.uiagent", "com.apple.UserNotificationCenter",
        "com.apple.LocalAuthentication.UIAgent", "com.apple.loginwindow", "com.apple.systempreferences",
        "com.apple.AuthenticationServicesCore.AuthenticationServicesAgent", "com.apple.accessibility.universalAccessAuthWarn",
        "com.apple.AskPermissionUI", "com.apple.security.Keychain-Circle-Notification", "com.apple.ScreenTimeAgent",
        "com.apple.installer", "com.apple.SoftwareUpdate",
    ]

    /// This app, and the app that shows the person's Flight Deck.
    static let captain: Set<String> = ["com.captainclaw.formac", "com.captainclaw.desktop"]

    static let terminals: Set<String> = [
        "com.apple.Terminal", "com.googlecode.iterm2", "dev.warp.Warp-Stable", "net.kovidgoyal.kitty", "com.github.wez.wezterm",
        "org.alacritty", "io.alacritty", "co.zeit.hyper", "com.mitchellh.ghostty", "org.tabby", "com.apple.ScriptEditor2",
        "com.apple.Automator", "com.apple.shortcuts",
    ]

    // ── Files ──

    /// Folders whose contents are keys or sign-ins, wherever they are.
    static let secretFolders: Set<String> = [".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", "keychains", ".1password"]
    static let secretNames: Set<String> = [
        ".netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "cookies", "cookies.binarycookies",
        "login data", "logins.json", "key4.db", "credentials", "credentials.json", "htpasswd", ".htpasswd",
    ]
    static let secretKinds: Set<String> = ["pem", "p12", "pfx", "keychain", "keychain-db", "kdbx", "kdb", "1pux", "opvault",
                                            "agilekeychain", "ovpn", "jks", "keystore"]
    /// In ~/Library, the two places that hold the person's own documents (iCloud Drive, other cloud drives).
    static let libraryDocuments: Set<String> = ["mobile documents", "cloudstorage"]

    /// Why the file at *url* is never an agent's to hand to an app or to take (nil: it may be).
    /// Keys and sign-ins by where they are kept or what they are called, what apps keep for themselves, and
    /// the whole home folder at once.
    static func file(_ url: URL) -> String? {
        let real = url.resolvingSymlinksInPath().standardizedFileURL
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().standardizedFileURL
        let parts = real.pathComponents.map { $0.lowercased() }
        let name = real.lastPathComponent.lowercased()
        let label = "“\(url.lastPathComponent)”"
        if home.path.hasPrefix(real.path), home.path == real.path || home.path.hasPrefix(real.path == "/" ? "/" : real.path + "/") {
            return "\(label) holds the whole home folder: an agent never handles that at once."
        }
        // ".key" is a private key, and also a Keynote presentation: a key is a small plain file.
        var keyFile = false
        if real.pathExtension.lowercased() == "key" {
            var isDir: ObjCBool = false
            let there = FileManager.default.fileExists(atPath: real.path, isDirectory: &isDir)
            let size = ((try? FileManager.default.attributesOfItem(atPath: real.path))?[.size] as? NSNumber)?.intValue ?? 0
            keyFile = !there || (!isDir.boolValue && size < 64 * 1024)
        }
        if parts.contains(where: secretFolders.contains) || secretNames.contains(name) || secretKinds.contains(real.pathExtension.lowercased())
            || keyFile || name == ".env" || name.hasPrefix(".env.") {
            return "\(label) looks like a key or a sign-in: an agent never handles such a file."
        }
        let inHome = real.path.hasPrefix(home.path + "/") ? Array(real.pathComponents.dropFirst(home.pathComponents.count)) : nil
        if let inHome, inHome.first?.lowercased() == "library", !(inHome.count > 1 && libraryDocuments.contains(inHome[1].lowercased())) {
            return "\(label) is in the Library, where apps keep what is theirs (sign-ins among it): an agent never handles files from there."
        }
        // (Temporary files are nobody's: /tmp and the per-user folders, with or without /private before them.)
        let path = real.path.hasPrefix("/private/") ? String(real.path.dropFirst(8)) : real.path
        if inHome == nil, ["library", "system", "private", "etc", "var", "usr", "bin", "sbin"].contains(parts.dropFirst().first ?? ""),
           !path.hasPrefix("/tmp/"), !path.hasPrefix("/var/folders/") {
            return "\(label) belongs to the system: an agent never handles files from there."
        }
        return nil
    }

    /// Why *bundle* is never an agent's to use (nil: it can be asked for).
    static func why(_ bundle: String, name: String, terminalsOn: Bool) -> String? {
        if passwords.contains(bundle) { return "\(name) keeps passwords: an agent never reads or works it." }
        if system.contains(bundle) {
            return bundle == "com.apple.systempreferences"
                ? "System Settings is the person's to change: an agent never works it."
                : "\(name) is the system asking the person something: only the person answers it."
        }
        if captain.contains(bundle) { return "\(name) is where the person answers their agents: an agent never works it." }
        if terminals.contains(bundle), !terminalsOn {
            return "\(name) runs commands, and the person has such apps switched off for agents (Captain for Mac › Settings › Hands)."
        }
        return nil
    }
}

/// Is the person's session locked (the lock screen is up, or the display sleeps behind a password)?
enum ScreenLock {
    static var locked: Bool {
        guard let d = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
        return (d["CGSSessionScreenIsLocked"] as? Bool) == true || (d["CGSSessionScreenIsLocked"] as? Int) == 1
    }

    static let lockedNote = Notification.Name("com.apple.screenIsLocked")
    static let unlockedNote = Notification.Name("com.apple.screenIsUnlocked")
}

struct AskRequest {
    enum Kind { case app, yes }
    struct Answer {
        let id: String
        let title: String
    }

    let kind: Kind
    let agent: String
    let title: String
    let detail: String
    /// The first is the one that changes nothing.
    let answers: [Answer]
    /// What a longer yes covers, in a sentence ("": this question has none — from away, for an app that runs commands).
    var covers = ""
    let timeout: Double

    /// The words under the title.
    var says: String { covers.isEmpty ? detail : detail + " " + covers }
}

/// Where a question to the person goes. At the Mac it is a window of this app
/// that only real mouse input answers (AskPanel.swift).
@MainActor
protocol Asker: AnyObject {
    /// The answer's id; nil when the person didn't answer in time or the question was taken back.
    func ask(_ r: AskRequest) async -> String?
    func cancel()
}

@MainActor
final class HandsGate {
    typealias Fail = HandsSession.Fail

    /// The person hasn't said yet whether this agent may use this app.
    struct NeedAnswer: Error {
        let key: String
        let name: String
    }

    enum Use { case read, act, keys }

    /// What a longer yes to a step covers.
    struct Longer {
        let key: String
        /// "every step in Mail asked about for this same reason"
        let covers: String
        /// The same for the list in Settings, where the reason isn't beside it.
        let words: String
    }

    let store: HandsStore
    /// The agent's id: what the person's answers are kept by.
    let agent: String
    /// The name it goes by, for what the person and the agent read.
    var who: String { store.label(agent) }
    var asker: Asker
    var askTimeout: Double = 60
    /// Apps allowed "only now": for this session, never kept.
    var once: Set<String> = []
    /// Apps let in by "any app without asking", so the record says it once for each.
    private var waved: Set<String> = []
    /// This app's own windows are never an agent's.
    var ownPids: Set<pid_t> = [getpid()]
    /// Where the person's Flight Deck is (its pages are never an agent's).
    var decks: [String]
    var inBatch = false
    /// The deck says Captain for Chrome is connected for this agent: a browser window that shows a web
    /// page isn't worked here; the answer names the page and the deck sees to it there (Hands.swift
    /// sets this for each request; a request from the command line never has it).
    var handWeb = false
    /// Pages the deck found no browser of Captain for Chrome's showing: worked here after all.
    var webKept: Set<String> = []
    /// Apps that count as browsers besides the known ones (the checks' own test window).
    var alsoBrowsers: Set<pid_t> = []
    /// Where this request's task came from when it didn't start at the Mac ("Telegram", "a scheduled task");
    /// nil for one that did. The deck says it for each request; such a task needs away mode.
    var remote: String?
    /// Apps this agent has looked at or searched: a browser's page can be told only after that.
    var looked: Set<pid_t> = []
    private(set) var paused = false
    private(set) var pausedBy = ""
    private(set) var workingWindow: AXUIElement?
    private(set) var workingPid: pid_t = 0
    private(set) var workingName = ""
    private(set) var lastUse = Date.distantPast
    private var pages: [AXKey: [AXUIElement]] = [:]
    private var watching: NSObjectProtocol?

    init(store: HandsStore? = nil, agent: String, asker: Asker? = nil, decks: [String]? = nil) {
        let store = store ?? HandsStore.shared
        self.store = store
        self.agent = agent
        self.asker = asker ?? PanelAsker()
        self.decks = decks ?? [Prefs.shared.deckBase].filter { !$0.isEmpty }
        store.active.insert(agent)
        watching = NotificationCenter.default.addObserver(forName: .handsStopped, object: nil, queue: .main) { [weak self] n in
            let stopped = n.object as? String
            MainActor.assumeIsolated {
                guard let self, stopped == self.agent else { return }
                self.asker.cancel()
                self.release()
            }
        }
        InputWatch.shared.add(self)
    }

    deinit {
        if let watching { NotificationCenter.default.removeObserver(watching) }
    }

    static func key(_ app: NSRunningApplication) -> String {
        app.bundleIdentifier ?? app.executableURL?.path ?? "pid:\(app.processIdentifier)"
    }

    /// What an agent is told when the question went to the person's phone and no answer came yet.
    static func askedAway(_ what: String) -> String {
        "Away mode is on: the person may not be at the Mac. They have been asked \(what), on the Mac and through their Flight Deck, and haven't answered yet. Nothing was done. Send this same step again, unchanged, as your next step on the Mac: it waits for their answer, and uses it if it has come. Any other step that changes something on the Mac or in their browser takes the question back. Don't ask them the same thing yourself."
    }

    /// The same, for a step of a batch that earlier steps came before: those are done, and sending the batch
    /// again would do them twice. The question is taken back; the step alone asks again.
    static func askedInBatch(done: Int) -> String {
        "Away mode is on: the person was asked, on the Mac and through their Flight Deck, and hasn't answered yet. The \(done == 1 ? "step" : "\(done) steps") before this one \(done == 1 ? "was" : "were") done: don't send \(done == 1 ? "it" : "them") again. The question was taken back. Send this step by itself, not in a batch: it asks again and waits for their answer."
    }

    // ── Before anything ──

    func general() throws {
        if store.stopped.contains(agent) {
            throw Fail("stopped", "The person stopped \(who) on this Mac. Only they can let it work here again (“Let it again”, in Captain for Mac's window, its menu or Settings › Hands).")
        }
        guard store.on else {
            throw Fail("switched_off", "Agents can't use this Mac: the person hasn't switched it on (Captain for Mac › Settings › Hands › Agents can use this Mac).")
        }
        // A locked Mac shows its windows to nobody, and the person isn't there to see what is done.
        if let remote, !store.away {
            throw Fail("away_off", "This task came from \(remote), not from the Mac, and away mode is off there. Nothing on the Mac is read or worked for it. The person turns it on at the Mac: Captain for Mac › Settings › Away mode.")
        }
        if ScreenLock.locked {
            throw Fail("locked", "This Mac's screen is locked. Nothing on it is read or worked until the person unlocks it. Tell them, and go on with what doesn't need the Mac.")
        }
    }

    // ── Which app ──

    func admit(_ app: NSRunningApplication) throws {
        if ownPids.contains(app.processIdentifier) {
            throw Fail("never", "Captain for Mac's own windows are never an agent's to read or work.")
        }
        try admit(bundle: app.bundleIdentifier ?? "", key: Self.key(app), name: app.localizedName ?? "that app")
    }

    func admit(bundle: String, key: String, name: String) throws {
        if let why = NeverList.why(bundle, name: name, terminalsOn: store.terminals) { throw Fail("never", why) }
        if remote != nil, NeverList.terminals.contains(bundle) {
            throw Fail("never", "\(name) runs commands: for a task that didn't start at the Mac it is never used.")
        }
        switch store.answer(agent, key) {
        case "always": return
        case "never": throw Fail("not_allowed", "The person doesn't let \(who) use \(name) on this Mac.")
        default:
            if once.contains(key) || store.allowed(agent, Self.appKey(key)) != nil { return }
            if anyApp(bundle) {
                if waved.insert(key).inserted { store.note(agent, name, "Uses \(name) without asking: any app is allowed (Settings › Hands).") }
                return
            }
            throw NeedAnswer(key: key, name: name)
        }
    }

    /// Does "any app without asking" let this app in? Only the app question is lifted, and only where the person is
    /// there to see it: a task that didn't start at the Mac (away mode) still asks app by app, and an app that runs
    /// commands always does — there, nothing asks again before each command. A "Never" stays never, and what is
    /// never an agent's (`NeverList`) was refused before this is reached.
    func anyApp(_ bundle: String) -> Bool {
        store.anyApp && remote == nil && !NeverList.terminals.contains(bundle)
    }

    /// May its name and window titles be told? Without asking the person anything.
    func mayList(_ app: NSRunningApplication) -> Bool {
        if ownPids.contains(app.processIdentifier) { return false }
        let key = Self.key(app)
        if NeverList.why(app.bundleIdentifier ?? "", name: "", terminalsOn: store.terminals) != nil { return false }
        switch store.answer(agent, key) {
        case "always": return true
        case "never": return false
        default: return once.contains(key) || store.allowed(agent, Self.appKey(key)) != nil || anyApp(app.bundleIdentifier ?? "")
        }
    }

    /// What the "let it use this app?" question says under its title. An app that runs
    /// commands gets its own words: there, nothing asks again before each command.
    static func appDetail(_ name: String, key: String) -> String {
        if NeverList.terminals.contains(key) {
            return "\(name) runs commands. It could read what is there and type and run anything you can run in it, without asking you before each command."
        }
        return "It could read what is in \(name)'s windows, and press, type and choose things there. Anything that can't be taken back still needs your yes."
    }

    // ── A yes that lasts: what it covers ──

    static func appKey(_ key: String) -> String { "app\n" + key }
    static func stepKey(app: String, site: String, why: String) -> String { ["step", app, site, why].joined(separator: "\n") }
    static func copyKey(_ folder: String) -> String { "copy\n" + folder }

    /// The end of the sentence that says what a longer yes covers.
    static let takenBack = "until you take it back in Captain for Mac › Settings › Apps and record."

    /// The site a browser's window shows: its host, and its port when it isn't the usual one. Nil: no page, or pages of several sites.
    static func site(_ addresses: [String]) -> String? {
        let hosts = Set(addresses.filter(isWeb).compactMap { a -> String? in
            guard let u = URL(string: a), let host = u.host?.lowercased(), !host.isEmpty else { return nil }
            guard let port = u.port, port != (u.scheme?.lowercased() == "https" ? 443 : 80) else { return host }
            return "\(host):\(port)"
        })
        return hosts.count == 1 ? hosts.first : nil
    }

    /// What a longer yes to a step in this window covers: this app — in a browser, this one site — and this one
    /// reason to ask. Nil when that can't be told: then it is allowed once at most.
    func longer(_ why: String, _ app: NSRunningApplication, _ win: AXUIElement?, name: String) -> Longer? {
        var site = ""
        if isBrowser(app) {
            guard let win, let shown = Self.site(addresses(win)) else { return nil }
            site = shown
        }
        let place = name + (site.isEmpty ? "" : " on \(site)")
        return Longer(key: Self.stepKey(app: Self.key(app), site: site, why: why),
                      covers: "every step in \(place) asked about for this same reason",
                      words: "Steps\(site.isEmpty ? "" : " on \(site)") asked about because \(why)")
    }

    /// Until when "for 30 min" holds: from when the person said it, which from away can be before it is used.
    private var halfHourOn: Date {
        let from = (asker as? AwayAsker)?.answeredAt ?? store.now()
        return min(from, store.now()).addingTimeInterval(HandsStore.halfHour)
    }

    static func clock(_ d: Date) -> String { d.formatted(date: .omitted, time: .shortened) }
    static func howLong(_ until: Date?) -> String {
        guard let until else { return "always" }
        return "until " + clock(until)
    }

    /// Ask the person about an app, and keep what they said.
    func settle(_ need: NeedAnswer) async throws {
        let runs = NeverList.terminals.contains(need.key)
        (asker as? AwayAsker)?.about(need.name, target: need.key, onlyHere: runs)
        let a = await asker.ask(AskRequest(
            kind: .app, agent: agent, title: "Let \(who) use \(need.name)?",
            detail: Self.appDetail(need.name, key: need.key),
            answers: [.init(id: "never", title: "Never"), .init(id: "once", title: "Only now"),
                      .init(id: "half_hour", title: "For 30 min"), .init(id: "always", title: "Always")],
            // An app that runs commands: a longer yes is said at the Mac only.
            covers: runs ? "" : "“30 min” and “Always” hold in \(who)'s later tasks too, \(Self.takenBack)",
            timeout: askTimeout))
        try general()
        switch a {
        case "always":
            store.set(agent, need.key, name: need.name, "always")
            store.note(agent, need.name, "The person lets it use \(need.name), always.")
        case "half_hour":
            let until = halfHourOn
            store.allow(LastingYes(agent: agent, key: Self.appKey(need.key), app: need.name, words: "Use the app", until: until))
            store.note(agent, need.name, "The person lets it use \(need.name) until \(Self.clock(until)).")
        case "once":
            once.insert(need.key)
            store.note(agent, need.name, "The person lets it use \(need.name), only now.")
        case "not_now":
            store.note(agent, need.name, "The person said not now.", refused: true)
            throw Fail("not_allowed", "The person said not now: \(who) may not use \(need.name) for this.")
        case "never":
            store.set(agent, need.key, name: need.name, "never")
            store.note(agent, need.name, "The person doesn't let it use \(need.name).", refused: true)
            throw Fail("not_allowed", "The person doesn't let \(who) use \(need.name) on this Mac.")
        default:
            if (asker as? AwayAsker)?.wentOut == true { throw Fail("asked", Self.askedAway("whether \(who) may use \(need.name)")) }
            throw Fail("no_answer", "The person hasn't answered whether \(who) may use \(need.name). Nothing was read or done there.")
        }
    }

    // ── Which window ──

    private static func url(_ area: AXUIElement) -> String? {
        let (err, v) = AX.raw(area, "AXURL")
        guard err == .success else { return nil }
        if let u = v as? URL { return u.absoluteString }
        return v as? String
    }

    private static func areas(in win: AXUIElement) -> [AXUIElement] {
        var found: [AXUIElement] = []
        var queue = [win]
        var seen = 0
        while !queue.isEmpty, seen < 900, found.count < 4 {
            let cur = queue.removeFirst()
            seen += 1
            let v = AX.many(cur, [kAXRoleAttribute, kAXChildrenAttribute])
            if (v[0] as? String) == "AXWebArea" {
                found.append(cur)
                continue
            }
            queue.append(contentsOf: AX.elements(v[1]))
        }
        return found
    }

    private static func origin(_ s: String) -> String? {
        guard let u = URL(string: s), let scheme = u.scheme?.lowercased(), var host = u.host?.lowercased() else { return nil }
        if ["127.0.0.1", "::1", "[::1]", "0.0.0.0"].contains(host) { host = "localhost" }
        let port = u.port ?? (scheme == "https" ? 443 : 80)
        return "\(host):\(port)"
    }

    /// A web page's address (not a browser's own page, a file or an extension's).
    static func isWeb(_ address: String) -> Bool {
        guard let scheme = URL(string: address)?.scheme?.lowercased() else { return false }
        return scheme == "http" || scheme == "https"
    }

    func showsDeck(_ address: String) -> Bool {
        guard let o = Self.origin(address) else { return false }
        return decks.contains { Self.origin($0) == o }
    }

    /// Pages a walk of *win* met: remembered, and refused when one is the deck's — or handed to
    /// Captain for Chrome: a browser window's page often can't be told before the window was read
    /// once, so what that reading met is never given out either.
    func saw(_ win: AXUIElement, pages met: [AXUIElement]) throws {
        if !met.isEmpty { pages[AXKey(el: win)] = met }
        let urls = met.compactMap(Self.url)
        if urls.contains(where: showsDeck) { throw Self.deckFail }
        var pid: pid_t = 0
        AXUIElementGetPid(win, &pid)
        if pid > 0, let app = NSRunningApplication(processIdentifier: pid) { try handOver(app, urls) }
    }

    private func isBrowser(_ app: NSRunningApplication) -> Bool {
        ScreenReader.browsers.contains(app.bundleIdentifier ?? "") || alsoBrowsers.contains(app.processIdentifier)
    }

    /// The browser Captain for Chrome can be in, by bundle id ("" for any other app). The deck asks
    /// only that browser about the page: another browser's tabs are none of this window's business.
    private func takesExtension(_ app: NSRunningApplication) -> String {
        let bundle = app.bundleIdentifier ?? ""
        if ScreenReader.chromium.contains(bundle) { return bundle }
        return alsoBrowsers.contains(app.processIdentifier) ? "com.google.Chrome" : ""
    }

    /// A window of a browser Captain for Chrome can be in, showing a web page, goes there when the deck says it is.
    private func handOver(_ app: NSRunningApplication, _ urls: [String]) throws {
        guard handWeb, let page = urls.first(where: Self.isWeb), !webKept.contains(page) else { return }
        let bundle = takesExtension(app)
        guard !bundle.isEmpty else { return }
        throw Fail("use_browser", "That \(app.localizedName ?? "browser") window shows a web page, and web pages are worked through Captain for Chrome, not here.", url: page, bundle: bundle)
    }

    private static let deckFail = Fail("never", "That window shows the person's Flight Deck. An agent never reads or works the deck's own pages (it would be answering itself).")

    /// The addresses the window shows now (empty: no page in it that can be told).
    private func addresses(_ win: AXUIElement) -> [String] {
        let k = AXKey(el: win)
        var urls = (pages[k] ?? []).compactMap(Self.url)
        if urls.isEmpty {
            let found = Self.areas(in: win)
            pages[k] = found
            urls = found.compactMap(Self.url)
        }
        if urls.isEmpty, let doc = AX.string(win, kAXDocumentAttribute) { urls = [doc] }
        return urls
    }

    /// Entering a window, to read it or to act in it.
    func enter(_ app: NSRunningApplication, _ win: AXUIElement?, _ use: Use) throws {
        let name = app.localizedName ?? "the app"
        if let win {
            let urls = addresses(win)
            if urls.contains(where: showsDeck) { throw Self.deckFail }
            try handOver(app, urls)
            // A browser builds its page's tree when a look or a find asks for it. Before that the page
            // can't be told, so nothing is pictured, pressed or typed there either.
            if urls.isEmpty, isBrowser(app), use == .keys || !looked.contains(app.processIdentifier) {
                throw Fail("unknown_page", use == .keys
                    ? "It can't be told yet which page that \(name) window shows, so no keys are sent to it. Look at the window first."
                    : "It can't be told yet which page that \(name) window shows. Look at the window first (look).")
            }
        }
        if use != .read, paused {
            throw Fail("paused", "The person is using that window themself, so \(who) is paused. It goes on when they say so: Go on, on the window's label, in Captain's menu-bar menu (right-click) or in Settings › Hands; or when they ask you again from Captain for Mac.")
        }
        workingWindow = win
        workingPid = app.processIdentifier
        workingName = name
        lastUse = Date()
        store.working = .init(agent: agent, app: name, paused: paused)
        HandsOverlay.shared.show(self)
    }

    /// The agent's turn here is over, or it was stopped: the frame goes.
    func release() {
        workingWindow = nil
        workingPid = 0
        if store.working?.agent == agent { store.working = nil }
        HandsOverlay.shared.hide(self)
    }

    // ── The person's own input ──

    /// *how*: "clicked", "typed", "scrolled".
    func pause(_ how: String = "is working") {
        guard !paused else { return }
        paused = true
        pausedBy = how
        store.working = .init(agent: agent, app: workingName, paused: true)
        store.note(agent, workingName, "Paused: the person \(how) in the window.", refused: true)
        HandsOverlay.shared.refresh()
    }

    /// The person says go on: the label on the window, Settings › Hands, the menu-bar menu. *asked*: they
    /// asked this agent for something from this Mac, which is their go-on too — a pause outlived the run
    /// that set it, and the next request was answered "you're using that window" step after step.
    func goOn(asked: Bool = false) {
        guard paused else { return }
        paused = false
        if store.working?.agent == agent { store.working?.paused = false }
        store.note(agent, workingName, asked ? "The person asked it for more: it goes on." : "The person let it go on.")
        HandsOverlay.shared.refresh()
    }

    // ── A yes before what can't be taken back ──

    /// *what*: "press button “Send”"; *why*: "it says “send”".
    /// *bundle* and *window* say where the step lands (a kept answer from away is for that app and window only);
    /// *onlyHere*: a question that never leaves the Mac, away mode or not.
    /// Does "don't ask before steps" let this step go without the question? For a task started at the Mac only: one
    /// that came from elsewhere (away mode) still asks, the person not being there to see it. And never for what is
    /// asked at the Mac only — opening a file that runs. Which apps and windows an agent may touch at all is decided
    /// before this, and stays as it is.
    func goesUnasked(onlyHere: Bool) -> Bool {
        store.noAsk && remote == nil && !onlyHere
    }

    /// *always*: asked whatever is switched off (a file that leaves this Mac).
    /// *longer*: what a yes for 30 minutes, or for always, covers (nil: allowed once at most). What is asked at the
    /// Mac only, and any step in an app that runs commands, never has one.
    func yes(_ what: String, why: String, in app: String, bundle: String = "", window: String = "", onlyHere: Bool = false,
             always: Bool = false, longer: Longer? = nil) async throws {
        let longer = onlyHere || NeverList.terminals.contains(bundle) ? nil : longer
        if let longer, let given = store.allowed(agent, longer.key) {
            // The person's own answer to this very thing, so it holds for a task from elsewhere and in a batch too.
            let how = Self.howLong(given.until)
            store.note(agent, app, "Not asked (allowed \(how)): it went on to \(what) — \(why).")
            return
        }
        if !always, goesUnasked(onlyHere: onlyHere) {
            // What would have been asked is written down instead: the person can read what went without their yes.
            store.note(agent, app, "Not asked (asking is switched off): it went on to \(what) — \(why).")
            return
        }
        if inBatch {
            throw Fail("alone", "To \(what) in \(app) needs the person's yes (\(why)), and such a step is never inside a batch. Send it on its own.")
        }
        store.note(agent, app, "Asked the person: may it \(what)?")
        // "Allow this once" keeps its place at the end, where it is when there is no longer yes.
        var answers: [AskRequest.Answer] = [AskRequest.Answer(id: "no", title: "Don't")]
        var covers = ""
        if let longer {
            answers.append(AskRequest.Answer(id: "always", title: "Always allow"))
            answers.append(AskRequest.Answer(id: "half_hour", title: "Allow for 30 min"))
            covers = "“30 min” and “Always” cover \(longer.covers), for \(who) only, \(Self.takenBack)"
        }
        answers.append(AskRequest.Answer(id: "yes", title: "Allow this once"))
        (asker as? AwayAsker)?.about(app, target: bundle + "\n" + window, onlyHere: onlyHere || NeverList.terminals.contains(bundle))
        let a = await asker.ask(AskRequest(
            kind: .yes, agent: agent, title: "\(who) wants to \(what) in \(app)",
            detail: "It asks first because \(why), and that may not be something you can take back.",
            answers: answers, covers: covers,
            timeout: askTimeout))
        try general()
        // An answer the question didn't have is no answer.
        let lasts = a == "always" || a == "half_hour"
        switch lasts && longer == nil ? nil : a {
        case "yes": store.note(agent, app, "The person said yes.")
        case "half_hour", "always":
            guard let longer else { break }
            let until: Date? = a == "always" ? nil : halfHourOn
            store.allow(LastingYes(agent: agent, key: longer.key, app: app, words: longer.words, until: until))
            let how = Self.howLong(until)
            store.note(agent, app, "The person said yes, \(how): \(longer.covers).")
        case "no":
            store.note(agent, app, "The person said no.", refused: true)
            throw Fail("refused", "The person said no: \(who) may not \(what) in \(app).")
        default:
            if (asker as? AwayAsker)?.wentOut == true { throw Fail("asked", Self.askedAway("whether \(who) may \(what) in \(app)")) }
            throw Fail("no_answer", "The person hasn't answered whether \(who) may \(what) in \(app). It was not done.")
        }
    }
}
