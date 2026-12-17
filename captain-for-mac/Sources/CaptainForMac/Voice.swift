import AVFoundation
import Foundation
import Speech

// The task, spoken: the microphone, and who turns its sound into text
// (Ear.swift: this Mac, or the Flight Deck with Soniox). The words go into the
// task box as they come; a pause after speaking ends it.

final class VoiceInput: NSObject, ObservableObject {
    @Published var listening = false
    @Published var level: Float = 0
    @Published var text = ""
    @Published var problem: String?

    /// The words when listening ended; *bySilence* when a pause ended it.
    var onFinish: ((String, Bool) -> Void)?
    var silenceSeconds: Double = 1.8
    /// Captain itself is speaking: a pause ends nothing until it is done (the pause counts from then).
    var hold = false {
        didSet {
            guard oldValue, !hold else { return }
            started = Date()
            lastChange = Date()
        }
    }

    /// Listening broke off: the words may not be all that was said (they are never sent by themselves).
    private(set) var brokeOff = false

    // What the self-test puts something of its own in place of.
    var mic: Mic = EngineMic()
    var appleEar: (Locale, Bool) -> Ear? = { AppleEar(locale: $0, onDevice: $1) }
    var appleAllowed: () -> Bool = { VoiceInput.speechAllowed }
    var askMic: (@escaping (Bool) -> Void) -> Void = { done in AVCaptureDevice.requestAccess(for: .audio, completionHandler: done) }
    /// How long the last words may take.
    var tail: (apple: TimeInterval, deck: TimeInterval) = (0.9, 5)

    private var sound: Sound?
    private var withDeck = false
    private var locale = Locale.current
    private var onDevice = false
    private var started = Date()
    private var lastChange = Date()
    private var watch: Timer?
    private var finishing = false
    private var endedBySilence = false
    /// One number per listening session: what a finished session left to run later can't end the next one.
    private var session = 0
    /// One number per request to listen: a request still waiting on the system is dropped by stop or cancel.
    private var wanted = 0

    /// Asked to listen; the microphone isn't open yet.
    private var starting = false

    /// Listening, about to, or still collecting the last words.
    var busy: Bool { listening || finishing || starting }

    static func locales() -> [Locale] {
        SFSpeechRecognizer.supportedLocales().sorted {
            ($0.localizedString(forIdentifier: $0.identifier) ?? $0.identifier)
                < ($1.localizedString(forIdentifier: $1.identifier) ?? $1.identifier)
        }
    }

    static var speechAllowed: Bool { SFSpeechRecognizer.authorizationStatus() == .authorized }
    static var micAllowed: Bool { AVCaptureDevice.authorizationStatus(for: .audio) == .authorized }

    /// *deck*: the person chose the Flight Deck to turn speech into text; nil is this Mac's own recognition.
    /// *skip*: the first seconds aren't used (Captain was talking until now).
    func start(locale: String, onDevice: Bool, deck: DeckEar.Deck? = nil, skip: TimeInterval = 0) {
        guard !listening, !finishing else { return }
        problem = nil
        wanted += 1
        starting = true
        let mine = wanted
        let open = {
            self.askMic { ok in
                DispatchQueue.main.async {
                    if mine == self.wanted { self.starting = false }
                    guard ok else {
                        self.problem = "The microphone isn't allowed — System Settings → Privacy & Security → Microphone."
                        return
                    }
                    guard mine == self.wanted, !self.listening, !self.finishing else { return }
                    self.begin(locale: locale, onDevice: onDevice, deck: deck, skip: skip)
                }
            }
        }
        if deck != nil {
            open()          // Apple's recognition isn't asked for anything
            return
        }
        SFSpeechRecognizer.requestAuthorization { status in
            guard status == .authorized else {
                DispatchQueue.main.async {
                    if mine == self.wanted { self.starting = false }
                    self.problem = "Speech recognition isn't allowed — System Settings → Privacy & Security → Speech Recognition."
                }
                return
            }
            open()
        }
    }

    private func begin(locale id: String, onDevice: Bool, deck: DeckEar.Deck?, skip: TimeInterval) {
        session += 1
        let mine = session
        locale = id.isEmpty ? Locale.current : Locale(identifier: id)
        self.onDevice = onDevice
        text = ""
        endedBySilence = false
        brokeOff = false
        let deckEar = deck.flatMap { DeckEar($0) }
        withDeck = deckEar != nil
        guard let ear: Ear = deckEar ?? appleEar(locale, onDevice) else {
            problem = "Speech recognition isn't available for \(locale.identifier) right now."
            return
        }
        let sound = Sound(to: ear, keep: withDeck, skip: skip)
        self.sound = sound
        ear.onHeard = { [weak self] in self?.heard($0, mine) }
        do {
            try mic.open { [weak self] buffer in
                sound.add(buffer)
                self?.meter(buffer)
            }
        } catch {
            sound.cancel()
            self.sound = nil
            problem = error.localizedDescription
            return
        }
        listening = true
        started = Date()
        lastChange = Date()
        watch?.invalidate()
        let w = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in self?.check() }
        RunLoop.main.add(w, forMode: .common)
        watch = w
    }

    private func heard(_ what: Heard, _ mine: Int) {
        guard mine == session, busy else { return }
        switch what {
        case .text(let t), .done(let t):
            if t != text {
                text = t
                lastChange = Date()
                sound?.heard()
            }
            if case .done = what { complete() }
        case .failed(let why):
            guard withDeck else {
                complete()
                return
            }
            if sound?.whole == true, takeOver(mine, why) { return }
            brokeOff = true
            problem = text.isEmpty ? "Soniox didn't listen: \(why)." : "Listening broke off (\(why)). Check the words before you send them."
            complete()
        }
    }

    /// The deck can't listen: this Mac does, from the first word on.
    private func takeOver(_ mine: Int, _ why: String) -> Bool {
        guard appleAllowed(), let sound, let ear = appleEar(locale, onDevice) else { return false }
        withDeck = false
        ear.onHeard = { [weak self] in self?.heard($0, mine) }
        sound.pass(to: ear)
        problem = "This Mac's own recognition is listening instead of Soniox: \(why)."
        started = Date()
        lastChange = Date()
        if finishing { wait(4) }        // it gets all that was said at once, and needs a moment for it
        return true
    }

    private func check() {
        guard listening, !hold else { return }
        let now = Date()
        if !text.isEmpty && now.timeIntervalSince(lastChange) > silenceSeconds {
            endedBySilence = true
            stop()
        } else if text.isEmpty && now.timeIntervalSince(started) > 12 {
            stop()
        }
    }

    private func meter(_ buffer: AVAudioPCMBuffer) {
        guard let ch = buffer.floatChannelData?[0] else { return }
        let n = Int(buffer.frameLength)
        guard n > 0 else { return }
        var sum: Float = 0
        for i in stride(from: 0, to: n, by: 4) { sum += ch[i] * ch[i] }
        let rms = sqrt(sum / Float(max(1, n / 4)))
        let db = 20 * log10(max(rms, 0.000_01))
        let lvl = max(0, min(1, (db + 55) / 45))
        DispatchQueue.main.async { self.level = self.level * 0.6 + lvl * 0.4 }
    }

    /// Stop listening; the last words still come (a moment later at most).
    func stop() {
        wanted += 1
        starting = false
        guard listening else { return }
        listening = false
        finishing = true
        watch?.invalidate()
        watch = nil
        mic.close()
        sound?.finish()
        level = 0
        wait(withDeck ? tail.deck : tail.apple)
    }

    /// The held key went up. Whoever talked while holding it is done; whoever let go as Captain began to
    /// listen hasn't said anything yet: for them a pause ends it, as ever.
    func released() {
        if listening && !text.isEmpty { stop() }
    }

    private var waits = 0

    /// The last words may take this long; then what came is what was heard.
    private func wait(_ seconds: TimeInterval) {
        waits += 1
        let mine = waits
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
            guard let self, self.waits == mine, self.finishing else { return }
            if self.withDeck {
                self.heard(.failed("the last words didn't come back"), self.session)
            } else {
                self.complete()
            }
        }
    }

    /// Stop without using the words.
    func cancel() {
        wanted += 1
        starting = false
        guard listening || finishing else { return }
        discard = true
        complete()
    }

    private var discard = false

    private func complete() {
        guard finishing || listening else { return }
        defer { discard = false }
        waits += 1
        if listening { mic.close() }
        listening = false
        finishing = false
        watch?.invalidate()
        watch = nil
        sound?.cancel()
        sound = nil
        level = 0
        if !discard { onFinish?(text.trimmingCharacters(in: .whitespacesAndNewlines), endedBySilence) }
    }
}
