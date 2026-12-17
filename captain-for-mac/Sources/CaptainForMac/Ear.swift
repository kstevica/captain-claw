import AVFoundation
import Foundation
import Speech

// Who turns the person's speech into text: this Mac (Apple's recognition) or
// the Flight Deck (Soniox, with the deck's own connection: no key on the Mac).
// Voice.swift opens the microphone and hands the sound to one of them.

enum Heard {
    /// All the words so far.
    case text(String)
    /// The last words are in; nothing more comes.
    case done(String)
    /// It stopped by itself ("" when there is nothing to tell the person).
    case failed(String)
}

protocol Ear: AnyObject {
    /// Called on the main thread.
    var onHeard: ((Heard) -> Void)? { get set }
    /// From the microphone's own thread, in order.
    func add(_ sound: AVAudioPCMBuffer)
    /// The sound ended; the last words still come.
    func finish()
    /// Nothing more is wanted.
    func cancel()
}

/// Apple's speech recognition (on this Mac when the language allows and the person wants it).
final class AppleEar: Ear {
    var onHeard: ((Heard) -> Void)?
    private let recognizer: SFSpeechRecognizer
    private let request = SFSpeechAudioBufferRecognitionRequest()
    private var task: SFSpeechRecognitionTask?

    /// nil: recognition isn't available for that language now.
    init?(locale: Locale, onDevice: Bool) {
        guard let rec = SFSpeechRecognizer(locale: locale) ?? SFSpeechRecognizer(), rec.isAvailable else { return nil }
        recognizer = rec
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        if onDevice && rec.supportsOnDeviceRecognition { request.requiresOnDeviceRecognition = true }
        task = rec.recognitionTask(with: request) { [weak self] result, error in
            DispatchQueue.main.async {
                guard let self else { return }
                if let result {
                    let t = result.bestTranscription.formattedString
                    self.onHeard?(result.isFinal ? .done(t) : .text(t))
                }
                if error != nil { self.onHeard?(.failed("")) }
            }
        }
    }

    func add(_ sound: AVAudioPCMBuffer) { request.append(sound) }
    func finish() { request.endAudio() }
    func cancel() {
        onHeard = nil
        request.endAudio()
        task?.cancel()
        task = nil
    }
}

/// The Flight Deck's ear: the sound goes there as it is spoken, the words come back.
final class DeckEar: NSObject, Ear {
    struct Deck {
        let base: String
        let token: String
        /// What the person is likely to speak ("hr", "en"): a hint, other languages are heard too.
        let languages: [String]
    }

    static let rate = 16_000
    /// A tenth of a second goes in one message.
    private static let piece = rate / 10 * 2

    var onHeard: ((Heard) -> Void)?
    private let deck: Deck
    private let queue = DispatchQueue(label: "captain.ear")
    private let session = URLSession(configuration: .ephemeral)
    private var socket: URLSessionWebSocketTask?
    private var gathered = Data()
    private var ended = false
    private var ready = false
    private var over = false        // main thread only, as the two above are the queue's

    /// How long the deck may take to begin.
    static let readyWait: TimeInterval = 4

    init?(_ deck: Deck, readyWait: TimeInterval = DeckEar.readyWait) {
        guard var c = URLComponents(string: deck.base), let scheme = c.scheme?.lowercased(), !deck.token.isEmpty else { return nil }
        c.scheme = scheme == "https" ? "wss" : "ws"
        c.path = (c.path.hasSuffix("/") ? String(c.path.dropLast()) : c.path) + "/fd/clip/listen/ws"
        guard let url = c.url else { return nil }
        self.deck = deck
        super.init()
        let task = session.webSocketTask(with: url)
        socket = task
        task.resume()
        let hello: [String: Any] = ["type": "hello", "token": deck.token, "rate": Self.rate, "languages": deck.languages]
        queue.async { self.say(hello) }
        Task { [weak self] in
            while let message = try? await task.receive() {
                guard let ear = self else { return }
                if case .string(let s) = message { await MainActor.run { ear.got(s) } }
            }
            guard let ear = self else { return }
            await MainActor.run { ear.end(.failed("Flight Deck doesn't answer, or needs an update for this")) }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + readyWait) { [weak self] in
            guard let self, !self.ready else { return }
            self.end(.failed("Flight Deck took too long to answer"))
        }
    }

    deinit { session.invalidateAndCancel() }

    /// The languages to hint at: the chosen one, else this Mac's own.
    static func languages(locale: String) -> [String] {
        let from = locale.isEmpty ? [Locale.current.identifier] + Locale.preferredLanguages : [locale]
        var out: [String] = []
        for id in from {
            guard let code = Locale(identifier: id).language.languageCode?.identifier.lowercased(), !out.contains(code) else { continue }
            out.append(code)
        }
        return Array(out.prefix(4))
    }

    func add(_ sound: AVAudioPCMBuffer) {
        guard let ch = sound.int16ChannelData?[0], sound.frameLength > 0 else { return }
        let data = Data(bytes: ch, count: Int(sound.frameLength) * 2)
        queue.async {
            guard !self.ended else { return }
            self.gathered.append(data)
            while self.gathered.count >= Self.piece {
                self.socket?.send(.data(Data(self.gathered.prefix(Self.piece)))) { _ in }
                self.gathered = Data(self.gathered.dropFirst(Self.piece))
            }
        }
    }

    func finish() {
        queue.async {
            guard !self.ended else { return }
            self.ended = true
            if !self.gathered.isEmpty { self.socket?.send(.data(self.gathered)) { _ in } }
            self.gathered = Data()
            self.say(["type": "stop"])
        }
    }

    func cancel() {
        onHeard = nil
        close()
    }

    private func say(_ obj: [String: Any]) {
        guard let d = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: d, encoding: .utf8) else { return }
        socket?.send(.string(s)) { _ in }
    }

    private func got(_ raw: String) {
        guard !over, let m = try? JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any] else { return }
        let text = m["text"] as? String ?? ""
        switch m["type"] as? String {
        case "ready": ready = true
        case "text": onHeard?(.text(text))
        case "done": end(.done(text))
        case "error", "denied": end(.failed(m["error"] as? String ?? "Flight Deck stopped listening"))
        default: break
        }
    }

    private func end(_ how: Heard) {
        guard !over else { return }
        let tell = onHeard
        close()
        tell?(how)
    }

    private func close() {
        over = true
        ready = true
        queue.async {
            self.ended = true
            self.socket?.cancel(with: .normalClosure, reason: nil)
            self.socket = nil
        }
    }
}

/// Where the microphone's sound goes: to one ear, or from one that failed to the next,
/// which then gets what was said so far too.
final class Sound {
    private let lock = NSLock()
    private var ear: Ear
    private var kept: [AVAudioPCMBuffer]?
    private var frames = 0
    private var ended = false
    private var skip: TimeInterval
    private let format: AVAudioFormat?
    private var converter: AVAudioConverter?
    /// The words of a minute are kept at most, and only until the first of them came back.
    private static let keepAtMost = DeckEar.rate * 60

    /// *keep*: the sound is made what the deck takes, and kept in case the deck can't listen.
    /// *skip*: seconds at the start that are not used (Captain's own voice, dying away in the room).
    init(to ear: Ear, keep: Bool, skip: TimeInterval = 0) {
        self.ear = ear
        self.skip = skip
        kept = keep ? [] : nil
        format = keep ? AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: Double(DeckEar.rate), channels: 1, interleaved: true) : nil
    }

    func add(_ raw: AVAudioPCMBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard !ended else { return }
        if skip > 0 {
            skip -= Double(raw.frameLength) / raw.format.sampleRate
            return
        }
        guard let sound = converted(raw) else { return }
        if kept != nil {
            kept?.append(sound)
            frames += Int(sound.frameLength)
            if frames > Self.keepAtMost { kept = nil }
        }
        ear.add(sound)
    }

    private func converted(_ raw: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let format else { return raw }
        if converter?.inputFormat != raw.format { converter = AVAudioConverter(from: raw.format, to: format) }
        let room = AVAudioFrameCount(Double(raw.frameLength) * format.sampleRate / raw.format.sampleRate) + 64
        guard let converter, let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: room) else { return nil }
        var given = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return raw
        }
        return error == nil && out.frameLength > 0 ? out : nil
    }

    /// Words came: what was said needs no second listener.
    func heard() {
        lock.lock()
        kept = nil
        lock.unlock()
    }

    /// Everything said so far is still here for another ear.
    var whole: Bool {
        lock.lock()
        defer { lock.unlock() }
        return kept != nil
    }

    func pass(to next: Ear) {
        lock.lock()
        defer { lock.unlock() }
        ear.cancel()
        ear = next
        kept?.forEach { next.add($0) }
        kept = nil
        if ended { next.finish() }
    }

    func finish() {
        lock.lock()
        defer { lock.unlock() }
        guard !ended else { return }
        ended = true
        ear.finish()
    }

    func cancel() {
        lock.lock()
        defer { lock.unlock() }
        ended = true
        kept = nil
        ear.cancel()
    }
}

/// The microphone (the self-test gives sound of its own instead).
protocol Mic: AnyObject {
    func open(_ each: @escaping (AVAudioPCMBuffer) -> Void) throws
    func close()
}

final class EngineMic: Mic {
    private let engine = AVAudioEngine()
    private var tapped = false

    func open(_ each: @escaping (AVAudioPCMBuffer) -> Void) throws {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0 else { throw DeckError(message: "No microphone found.", status: 0) }
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in each(buffer) }
        tapped = true
        engine.prepare()
        do { try engine.start() } catch {
            close()
            throw DeckError(message: "The microphone didn't start: \(error.localizedDescription)", status: 0)
        }
    }

    func close() {
        if engine.isRunning { engine.stop() }
        if tapped { engine.inputNode.removeTap(onBus: 0); tapped = false }
    }
}
