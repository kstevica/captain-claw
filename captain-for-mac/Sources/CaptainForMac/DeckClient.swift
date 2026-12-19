import Foundation

// The deck's /fd/clip API — the same one Captain for Chrome uses, with
// kind "screen" for what comes from the Mac.

struct DeckUser: Decodable, Hashable {
    let name: String
    let email: String
}

struct Agent: Decodable, Identifiable, Hashable {
    let name: String
    let slug: String
    let description: String?
    let status: String?
    var id: String { slug }
    var running: Bool { (status ?? "") == "running" }
    var asleep: Bool { (status ?? "") == "asleep" }
}

struct ScreenAction: Decodable, Identifiable, Hashable {
    let id: String
    let label: String
    let icon: String?
    let hint: String?
    let needs_text: Bool?
}

struct MeInfo: Decodable {
    struct Deck: Decodable { let name: String }
    struct Screen: Decodable {
        let folder: String
        let actions: [ScreenAction]
    }
    let user: DeckUser
    let deck: Deck
    let agents: [Agent]
    let screen: Screen?
    /// The Captain for Mac this deck hands out, against the version the app said (About.swift).
    struct MacApp: Decodable {
        let version: String?
        let notarized: Bool?
        let download: Bool?
        var own: Bool? = nil
    }
    var mac_app: MacApp? = nil
}

struct PairStart: Decodable {
    let pair_id: String
    let code: String
    let approve_path: String
    let expires_in: Int
    let interval: Int
}

struct PairPoll: Decodable {
    let status: String
    let token: String?
    let user: DeckUser?
}

struct SendResult: Decodable {
    let clip_id: String
    let folder: String
    let vfs: String
    let agent: String?
}

/// A value a recording asks for before it runs.
struct RecordingAsk: Decodable, Hashable, Identifiable {
    let id: String
    let label: String
    let was: String?
    let options: [String]?
}

/// One of the person's Mac recordings, as the deck lists it.
struct RecordingInfo: Decodable, Hashable, Identifiable {
    let id: String
    let name: String
    let about: String?
    let steps: Int
    let apps: [String]?
    let asks: [RecordingAsk]?
    let asks_during: [String]?
    let agent_decides: [String]?
    let runs: Int?
    let last_run_at: String?
}

struct RecordingList: Decodable {
    let recordings: [RecordingInfo]
}

struct SavedRecording: Decodable {
    let id: String
    let name: String
}

struct RunEvent: Decodable, Hashable {
    let kind: String
    let text: String
    let tool: String?
    /// The agent's own words on what it is doing (a deck from before that doesn't say).
    var narration: Bool? = nil
}

struct RunFile: Decodable, Hashable, Identifiable {
    let path: String
    let size: Int
    var id: String { path }
}

struct RunState: Decodable {
    let status: String
    let events: [RunEvent]
    let next: Int
    let live: String?
    let done: Bool
    let result: String?
    let error: String?
    let files: [RunFile]?
    let vfs: String?
    let folder: String?
    /// What was done on this Mac, counted by the deck's code and never by the agent (nil: an older deck,
    /// or a run this Mac had no part in).
    let mac: MacReceipt?
    /// What the person added during the run and the agent never read: theirs to send as its own message.
    var unsaid: [String]? = nil
}

/// The deck's word on a message added to a run: "now" (passed in), "soon" (when the turn begins), "over".
struct SayResult: Decodable {
    let ok: Bool
    let taken: String
}

/// The line under an answer: “On your Mac: 5 actions in Numbers, each showed a change”.
struct MacReceipt: Decodable, Equatable {
    let text: String
    let acted: Int
    let looked: Int?
    let changed: Int?
    let failed: Int?

    /// Was anything done at all?
    var nothing: Bool { acted == 0 }
}

/// The deck's voice for this Mac's owner.
struct VoiceInfo: Decodable {
    let connected: Bool
    let voices: [String]
    let voice: String
    /// This deck can turn speech into text too (nil: a deck from before that).
    let listens: Bool?
}

struct DeckError: LocalizedError {
    let message: String
    let status: Int
    var errorDescription: String? { message }
}

/// One part of a multipart body.
struct FormPart {
    let name: String
    let filename: String
    let type: String
    let data: Data
}

final class DeckClient {
    var base: String = ""
    var token: String?
    /// A deck that doesn't stream the voice (one from before that): not asked again.
    private var wholeOnly: String?

    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 60
        c.timeoutIntervalForResource = 300
        return URLSession(configuration: c)
    }()

    var connected: Bool { !base.isEmpty && (token ?? "").isEmpty == false }

    private func request(_ method: String, _ path: String, body: Data? = nil, type: String? = nil,
                         auth: Bool = true, timeout: TimeInterval = 60) async throws -> Data {
        guard let url = URL(string: base + path), !base.isEmpty else {
            throw DeckError(message: "Set the Flight Deck address in Settings first.", status: 0)
        }
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.httpMethod = method
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let type { req.setValue(type, forHTTPHeaderField: "Content-Type") }
        if auth, let token, !token.isEmpty { req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        req.httpBody = body
        let data: Data
        let resp: URLResponse
        do {
            (data, resp) = try await session.data(for: req)
        } catch {
            throw DeckError(message: "Can't reach Flight Deck at \(base) — is it running? (\(error.localizedDescription))", status: 0)
        }
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            throw DeckError(message: Self.detail(data) ?? "Flight Deck answered \(code).", status: code)
        }
        return data
    }

    static func detail(_ data: Data) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            let text = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return text.isEmpty || text.count > 300 ? nil : text
        }
        if let s = obj["detail"] as? String { return s }
        if let list = obj["detail"] as? [[String: Any]], let first = list.first, let msg = first["msg"] as? String { return msg }
        if let s = obj["message"] as? String { return s }
        return nil
    }

    private func json<T: Decodable>(_ type: T.Type, _ data: Data) throws -> T {
        do { return try JSONDecoder().decode(T.self, from: data) } catch {
            throw DeckError(message: "Flight Deck answered something this app doesn't understand — is it up to date?", status: 0)
        }
    }

    private func body(_ obj: [String: Any]) -> Data { (try? JSONSerialization.data(withJSONObject: obj)) ?? Data() }

    // ── Pairing ──

    func pairStart(label: String) async throws -> PairStart {
        let data = try await request("POST", "/fd/clip/pair", body: body(["browser": label, "kind": "desktop"]),
                                     type: "application/json", auth: false)
        return try json(PairStart.self, data)
    }

    func pairPoll(_ id: String) async throws -> PairPoll {
        let data = try await request("GET", "/fd/clip/pair/\(id)", auth: false)
        return try json(PairPoll.self, data)
    }

    func disconnect() async {
        _ = try? await request("POST", "/fd/clip/disconnect", timeout: 10)
    }

    // ── What the app needs ──

    func me() async throws -> MeInfo {
        // The app's own version goes along: the deck keeps it for Connections and answers with its own copy's.
        let v = AppInfo.version.addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(CharacterSet(charactersIn: "."))) ?? ""
        return try json(MeInfo.self, try await request("GET", "/fd/clip/me?v=\(v)", timeout: 20))
    }

    func send(meta: [String: Any], parts: [FormPart]) async throws -> SendResult {
        let boundary = "captain-\(UUID().uuidString)"
        var data = Data()
        func add(_ s: String) { data.append(Data(s.utf8)) }
        let metaJSON = (try? JSONSerialization.data(withJSONObject: meta)) ?? Data("{}".utf8)
        add("--\(boundary)\r\nContent-Disposition: form-data; name=\"meta\"; filename=\"meta.json\"\r\nContent-Type: application/json\r\n\r\n")
        data.append(metaJSON)
        add("\r\n")
        for p in parts {
            let fname = p.filename.replacingOccurrences(of: "\"", with: "'")
            add("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(p.name)\"; filename=\"\(fname)\"\r\nContent-Type: \(p.type)\r\n\r\n")
            data.append(p.data)
            add("\r\n")
        }
        add("--\(boundary)--\r\n")
        let out = try await request("POST", "/fd/clip/send", body: data, type: "multipart/form-data; boundary=\(boundary)",
                                    timeout: 180)
        return try json(SendResult.self, out)
    }

    func run(_ id: String, since: Int) async throws -> RunState {
        try json(RunState.self, try await request("GET", "/fd/clip/runs/\(id)?since=\(since)", timeout: 20))
    }

    // ── The short line Captain says aloud, in the deck's voice ──

    /// The line's sound as the deck makes it. A deck from before that sends it whole.
    func speak(_ text: String, language: String?, voice: String) async throws -> LineSound {
        let line = body(["text": text, "language": language ?? "", "voice": voice])
        if wholeOnly != base {
            if let sound = try await stream("/fd/clip/speak/stream", line) { return sound }
            wholeOnly = base
        }
        return .file(try await request("POST", "/fd/clip/speak", body: line, type: "application/json", timeout: 8))
    }

    /// nil: this deck has no such route.
    private func stream(_ path: String, _ line: Data) async throws -> LineSound? {
        guard let url = URL(string: base + path), !base.isEmpty else { throw DeckError(message: "No Flight Deck.", status: 0) }
        var req = URLRequest(url: url, timeoutInterval: 8)
        req.httpMethod = "POST"
        req.setValue("audio/pcm", forHTTPHeaderField: "Accept")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let token, !token.isEmpty { req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        req.httpBody = line
        let (bytes, resp) = try await session.bytes(for: req)
        let http = resp as? HTTPURLResponse
        let code = http?.statusCode ?? 0
        guard code == 200, http?.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("audio/pcm") == true else {
            var said = Data()
            for try await b in bytes {
                said.append(b)
                if said.count >= 4096 { break }
            }
            let why = Self.detail(said)
            if code == 405 || code == 200 || (code == 404 && (why == nil || why == "Not Found")) { return nil }
            throw DeckError(message: why ?? "Flight Deck answered \(code).", status: code)
        }
        let rate = Double(http?.value(forHTTPHeaderField: "X-Audio-Rate") ?? "") ?? 24_000
        let piece = max(2, Int(rate * 2 * 0.05))        // a twentieth of a second
        return .pcm(rate: rate, pieces: AsyncThrowingStream { c in
            let reading = Task {
                do {
                    var got = Data(capacity: piece)
                    for try await b in bytes {
                        got.append(b)
                        if got.count >= piece {
                            c.yield(got)
                            got = Data(capacity: piece)
                        }
                    }
                    if !got.isEmpty { c.yield(got) }
                    c.finish()
                } catch {
                    c.finish(throwing: error)
                }
            }
            c.onTermination = { _ in reading.cancel() }     // stopped: the deck is let go of, and makes no more
        })
    }

    func voiceInfo() async throws -> VoiceInfo {
        try json(VoiceInfo.self, try await request("GET", "/fd/clip/voice", timeout: 10))
    }

    /// A message for the run that is on: it goes into the agent's turn.
    func say(_ id: String, text: String) async throws -> SayResult {
        let body = try JSONSerialization.data(withJSONObject: ["text": text])
        return try json(SayResult.self, try await request("POST", "/fd/clip/runs/\(id)/say", body: body,
                                                          type: "application/json", timeout: 15))
    }

    func stop(_ id: String) async {
        _ = try? await request("POST", "/fd/clip/runs/\(id)/stop", timeout: 10)
    }

    func file(_ id: String, path: String) async throws -> Data {
        let q = path.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed.subtracting(CharacterSet(charactersIn: "&=+"))) ?? path
        return try await request("GET", "/fd/clip/runs/\(id)/file?path=\(q)", timeout: 120)
    }

    // ── Recordings shown on this Mac (the deck keeps them with the browser's) ──

    func recordings() async throws -> [RecordingInfo] {
        try json(RecordingList.self, try await request("GET", "/fd/clip/recordings?where=mac", timeout: 20)).recordings
    }

    /// *payload*: ``Recorder.payload`` — name, about, where, steps.
    func saveRecording(_ payload: [String: Any]) async throws -> SavedRecording {
        try json(SavedRecording.self, try await request("POST", "/fd/clip/recordings", body: body(payload),
                                                        type: "application/json", timeout: 30))
    }

    func deleteRecording(_ id: String) async throws {
        _ = try await request("POST", "/fd/clip/recordings/\(id)/delete", timeout: 20)
    }

    /// Hand a recording to an agent. *inputs*: this run's values for the steps that ask before it, by step id.
    func runRecording(_ id: String, agent: String, inputs: [String: String], note: String, label: String,
                      hands: Bool) async throws -> SendResult {
        let meta: [String: Any] = ["agent": agent, "inputs": inputs, "note": note, "browser": label, "hands": hands]
        return try json(SendResult.self, try await request("POST", "/fd/clip/recordings/\(id)/run", body: body(meta),
                                                           type: "application/json", timeout: 60))
    }

    func newTopic(_ slug: String) async throws {
        _ = try await request("POST", "/fd/clip/agents/\(slug)/new-topic", timeout: 40)
    }
}
