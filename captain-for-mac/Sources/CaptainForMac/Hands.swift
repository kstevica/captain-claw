import AppKit
import Combine
import Foundation

// Hands plan H3: the channel to the person's Flight Deck.
//
// With "Agents can use this Mac" on, the app keeps one socket open to the deck
// it is connected to (/fd/clip/desk/ws). The deck sends what one of the
// person's own agents asks ("act"); the answer goes back ("result").
//
// The channel carries requests and answers. It decides nothing: every request
// passes the gate (Consent.swift) exactly as one from the command line does,
// and there is no message that switches the Mac on, answers for an app, says
// yes to a step, or lets a stopped agent again. The deck can ask for less —
// "stop" — never for more.
//
// Off (the switch, no deck, no token): no socket at all.

@MainActor
final class HandsLink: ObservableObject {
    static let shared = HandsLink()

    enum State: Equatable {
        case off                    // the switch is off
        case noDeck                 // on, but this Mac isn't connected to a deck
        case connecting
        case connected(String)      // the person's name on the deck
        case waiting(String)        // lost; trying again (why)
        case denied(String)         // the deck doesn't take this Mac's token

        var words: String {
            switch self {
            case .off: return "Off. No agent can reach this Mac."
            case .noDeck: return "This Mac isn't connected to a Flight Deck yet (Settings › Flight Deck)."
            case .connecting: return "Connecting to Flight Deck…"
            case .connected(let who): return "Connected to Flight Deck" + (who.isEmpty ? "." : " as \(who).")
            case .waiting(let why): return "Not connected to Flight Deck (\(why)). Trying again…"
            case .denied(let why): return why
            }
        }
    }

    static let protocolVersion = 1
    /// The longest a question to the person may stay open for one request.
    static let longestAsk = 45.0

    @Published private(set) var state: State = .off

    let store: HandsStore
    /// Who answers the questions (nil: a window of this app). The checks use a stand-in.
    var makeAsker: (() -> Asker)?
    /// Apps counted as answered "only now" for every agent (the checks' own fixture).
    var preAllowed: Set<String> = []
    /// Apps that count as browsers besides the known ones (the checks' own test window).
    var alsoBrowsers: Set<pid_t> = []

    private var base = ""
    private var token = ""
    private var socket: URLSessionWebSocketTask?
    private var generation = 0
    private var retries = 0
    /// Requests that came in and haven't been answered yet.
    private var pending: Set<String> = []
    /// Of those, the ones the deck no longer waits for (it gave up, or the connection went):
    /// one not started yet isn't started, one that is running stops before its next step.
    private var dropped: Set<String> = []
    /// When each agent last asked for something. One that has been quiet this long has
    /// finished its run as far as this Mac can tell, whether or not the deck said so.
    private var lastAsked: [String: Date] = [:]
    static let quietMeansOver: TimeInterval = 600
    private var lastHeard = Date()
    private var sessions: [String: HandsSession] = [:]
    private var queues: [String: Task<Void, Never>] = [:]
    /// The request an agent has running now: a "cancel" for it takes back the question it may be asking.
    private var current: [String: String] = [:]
    private var bag = Set<AnyCancellable>()
    private var timer: Timer?
    private let urlSession: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 30
        c.waitsForConnectivity = false
        return URLSession(configuration: c)
    }()

    init(store: HandsStore? = nil) {
        let store = store ?? HandsStore.shared
        self.store = store
        store.$on.dropFirst().removeDuplicates()
            .sink { [weak self] _ in DispatchQueue.main.async { self?.reconnect() } }
            .store(in: &bag)
        store.$stopped.dropFirst().removeDuplicates()
            .sink { [weak self] list in self?.send(["type": "stopped", "agents": list]) }
            .store(in: &bag)
        store.$working.dropFirst().removeDuplicates()
            .sink { [weak self] w in self?.sendState(working: .some(w)) }
            .store(in: &bag)
        NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.didWakeNotification)
            .sink { [weak self] _ in DispatchQueue.main.async { self?.reconnect() } }
            .store(in: &bag)
        // Locked or unlocked: the deck hears it, so an agent is told before it asks.
        for name in [ScreenLock.lockedNote, ScreenLock.unlockedNote] {
            DistributedNotificationCenter.default().publisher(for: name)
                .sink { [weak self] n in
                    let locked = n.name == ScreenLock.lockedNote
                    DispatchQueue.main.async { self?.sendState(locked: locked) }
                }
                .store(in: &bag)
        }
        let t = Timer(timeInterval: 20, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.beat() }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    /// Where the deck is and this Mac's token for it ("" or nil: none).
    func configure(base: String, token: String?) {
        let token = token ?? ""
        guard base != self.base || token != self.token else { return }
        self.base = base
        self.token = token
        reconnect()
    }

    /// What this Mac is doing for an agent now, and whether its screen is locked.
    private func sendState(working: HandsStore.Working?? = nil, locked: Bool? = nil) {
        send(["type": "state", "working": Self.working(working ?? store.working), "locked": locked ?? ScreenLock.locked])
    }

    private static func working(_ w: HandsStore.Working?) -> Any {
        guard let w else { return NSNull() }
        return ["agent": w.agent, "app": w.app, "paused": w.paused]
    }

    // ── The socket ──

    private var address: URL? {
        guard var c = URLComponents(string: base), let scheme = c.scheme?.lowercased() else { return nil }
        c.scheme = scheme == "https" ? "wss" : "ws"
        c.path = (c.path.hasSuffix("/") ? String(c.path.dropLast()) : c.path) + "/fd/clip/desk/ws"
        return c.url
    }

    /// Close what is open and, if the person lends this Mac, connect.
    func reconnect() {
        generation += 1
        socket?.cancel(with: .goingAway, reason: nil)
        socket = nil
        guard store.on else {
            state = .off
            dropSessions()
            return
        }
        guard !token.isEmpty, let url = address else {
            state = .noDeck
            return
        }
        let gen = generation
        let task = urlSession.webSocketTask(with: url)
        task.maximumMessageSize = 32 * 1024 * 1024
        socket = task
        if case .waiting = state {} else { state = .connecting }
        lastHeard = Date()
        task.resume()
        send(["type": "hello", "token": token, "mac": Host.current().localizedName ?? "Mac",
              "version": (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "dev",
              "protocol": Self.protocolVersion, "stopped": store.stopped, "working": Self.working(store.working),
              "locked": ScreenLock.locked])
        Task { await self.listen(task, gen) }
    }

    private func listen(_ task: URLSessionWebSocketTask, _ gen: Int) async {
        var why = "the connection closed"
        do {
            while gen == generation {
                let message = try await task.receive()
                guard gen == generation else { return }
                lastHeard = Date()
                if case .string(let text) = message { handle(text) }
            }
        } catch {
            why = (error as NSError).code == NSURLErrorCannotConnectToHost ? "the deck isn't answering" : error.localizedDescription
        }
        guard gen == generation else { return }
        lost(why)
    }

    /// The runs this Mac was carrying are over: questions are taken back, the frame comes off,
    /// and an app allowed "only now" has to be asked for again.
    private func endRuns(_ slugs: [String]? = nil) {
        for (slug, s) in sessions where slugs?.contains(slug) ?? true {
            if slugs == nil { s.gate.asker.cancel() }
            s.gate.release()
            s.gate.once = preAllowed
            s.turnOver()
            lastAsked[slug] = nil
        }
    }

    private func lost(_ why: String) {
        socket = nil
        // Nobody waits any more for what was asked over that connection, and the deck's word
        // that a run is over can't arrive: this Mac takes the runs as over.
        dropped.formUnion(pending)
        endRuns()
        if case .denied = state { return }
        guard store.on, !token.isEmpty else { return }
        retries += 1
        state = .waiting(why)
        let gen = generation
        let delay = min(60.0, pow(2.0, Double(min(retries, 6))))
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, gen == self.generation else { return }
            self.reconnect()
        }
    }

    /// Every 20 s: say we're here; a deck silent for a minute is gone.
    private func beat() {
        let now = Date()
        let quiet = lastAsked.filter { now.timeIntervalSince($0.value) > Self.quietMeansOver && current[$0.key] == nil }.map(\.key)
        if !quiet.isEmpty { endRuns(quiet) }
        guard socket != nil else { return }
        if Date().timeIntervalSince(lastHeard) > 65 {
            generation += 1
            socket?.cancel(with: .goingAway, reason: nil)
            lost("the deck went quiet")
            return
        }
        send(["type": "ping"])
    }

    private func send(_ message: [String: Any]) {
        guard let socket, let data = try? JSONSerialization.data(withJSONObject: message),
              let text = String(data: data, encoding: .utf8) else { return }
        socket.send(.string(text)) { _ in }
    }

    // ── What the deck says ──

    private func handle(_ text: String) {
        guard let data = text.data(using: .utf8), let msg = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let kind = msg["type"] as? String else { return }
        switch kind {
        case "welcome":
            retries = 0
            state = .connected((msg["user"] as? String) ?? "")
        case "denied":
            // The token was removed on the deck: no retry until the Mac is connected again.
            state = .denied("Flight Deck doesn't know this Mac any more — connect it again (Settings › Flight Deck).")
            generation += 1
            socket?.cancel(with: .goingAway, reason: nil)
            socket = nil
        case "act":
            act(msg)
        case "cancel":
            // The deck stopped waiting for that request: a question it has open is taken back.
            // The request itself is dropped too: not started if it is still waiting its turn,
            // stopped before its next step if it is running.
            if let id = msg["id"] as? String, pending.contains(id) {
                dropped.insert(id)
                if let slug = current.first(where: { $0.value == id })?.key { sessions[slug]?.gate.asker.cancel() }
            }
        case "turn_over":
            if let slug = (msg["agent"] as? [String: Any])?["slug"] as? String, sessions[slug] != nil {
                endRuns([slug])
            }
        case "stop":
            // The person, from the deck. (There is no message that lets an agent again.)
            let slug = (msg["agent"] as? String) ?? ""
            if slug.isEmpty { store.stopAll() } else { store.stop(slug) }
        default:
            break
        }
    }

    private func session(for slug: String) -> HandsSession {
        if let s = sessions[slug] { return s }
        let gate = HandsGate(store: store, agent: slug, asker: makeAsker?())
        gate.once = preAllowed
        gate.alsoBrowsers = alsoBrowsers
        let s = HandsSession(gate: gate)
        sessions[slug] = s
        return s
    }

    private func dropSessions() {
        for s in sessions.values {
            s.gate.asker.cancel()
            s.gate.release()
        }
        sessions = [:]
        queues = [:]
        current = [:]
    }

    private func act(_ msg: [String: Any]) {
        guard let id = msg["id"] as? String, let action = msg["action"] as? String else { return }
        let agent = msg["agent"] as? [String: Any]
        let slug = (agent?["slug"] as? String) ?? ""
        guard !slug.isEmpty else {
            send(["type": "result", "id": id, "ok": false, "code": "bad_request", "error": "The request doesn't say which agent it is for."])
            return
        }
        if let name = agent?["name"] as? String, !name.isEmpty, store.agentNames[slug] != name {
            store.agentNames[slug] = String(name.prefix(80))
        }
        var req = (msg["args"] as? [String: Any]) ?? [:]
        req["action"] = action
        Self.fit(&req)
        let wait = (msg["wait"] as? Double) ?? 50
        // Whether a web page goes to Captain for Chrome is the deck's to say, never the agent's:
        // it rides beside the agent's arguments, not in them.
        let web = msg["web"] as? [String: Any]
        let handWeb = (web?["hand"] as? Bool) == true
        let webKept = Set(((web?["keep"] as? [Any]) ?? []).compactMap { $0 as? String }.prefix(8))
        let s = session(for: slug)
        // One request of an agent at a time, in the order they came.
        let before = queues[slug]
        pending.insert(id)
        lastAsked[slug] = Date()
        queues[slug] = Task { @MainActor [weak self] in
            await before?.value
            guard let self else { return }
            defer {
                self.pending.remove(id)
                self.dropped.remove(id)
            }
            if self.dropped.contains(id) { return }      // the deck gave up on it before its turn came
            s.gate.askTimeout = max(5, min(Self.longestAsk, wait - 8))
            s.gate.handWeb = handWeb
            s.gate.webKept = webKept
            self.current[slug] = id
            s.dropped = { [weak self] in self?.dropped.contains(id) ?? true }
            let out = await s.run(req)
            s.dropped = nil
            if self.current[slug] == id { self.current[slug] = nil }
            self.lastAsked[slug] = Date()
            if !self.dropped.contains(id) { self.send(Self.result(id, out)) }
        }
    }

    /// A request from the deck, fitted to this Mac: a picture travels in the answer
    /// (no file is written here, and no path of the agent's choosing is used).
    static func fit(_ req: inout [String: Any]) {
        if (req["action"] as? String) == "shot" {
            req["path"] = nil
            req["inline"] = true
        }
        if var steps = req["steps"] as? [[String: Any]] {
            for i in steps.indices { fit(&steps[i]) }
            req["steps"] = steps
        }
    }

    /// A session's answer as the deck's "result".
    static func result(_ id: String, _ out: [String: Any]) -> [String: Any] {
        var msg: [String: Any] = ["type": "result", "id": id, "ok": (out["ok"] as? Bool) == true]
        var data = out
        for key in ["ok", "say", "record", "image", "image_type", "code"] { data[key] = nil }
        let say = (out["say"] as? String) ?? ""
        var content = say
        // The words an agent reads, whole: what was asked for follows the first line.
        if let outline = out["outline"] as? String, !outline.isEmpty {
            content += "\n" + outline
            data["outline"] = nil
        }
        for key in ["found", "changed"] {
            if let lines = out[key] as? [String], !lines.isEmpty {
                content += "\n" + (key == "changed" ? "Changed:\n" : "") + lines.joined(separator: "\n")
                data[key] = nil
            }
        }
        if let opened = out["opened"] as? String, !opened.isEmpty {
            content += "\nOpened:\n" + opened
            data["opened"] = nil
        }
        msg["content"] = content
        if msg["ok"] as? Bool != true { msg["error"] = say.isEmpty ? "The Mac couldn't do that." : say }
        if let code = out["code"] as? String { msg["code"] = code }
        if let record = out["record"] as? String { msg["says"] = record }
        if let image = out["image"] as? String {
            msg["image"] = image
            msg["image_type"] = (out["image_type"] as? String) ?? "image/jpeg"
        }
        if JSONSerialization.isValidJSONObject(data) { msg["data"] = data }
        return msg
    }
}
