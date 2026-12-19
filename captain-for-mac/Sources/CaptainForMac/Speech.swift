import AVFoundation
import AppKit
import NaturalLanguage

// Hands plan H7d: a short status, spoken.
//
// While the agent works on a task the person asked by voice, Captain says
// what it is doing (the agent's own words between its steps); when the task
// ends, or waits for their answer on the Mac, one short sentence, two at most —
// not the whole answer: that stays in the panel. Esc stops the voice; so does the person speaking
// (Captain.swift listens over its own voice, OverSpeech below tells the
// person's words from Captain's own coming back through the microphone).
//
// The sound comes from the person's Flight Deck (its Soniox voice, with the
// key the deck keeps: this app holds none), played while it is still being
// made (LineSound.swift) and, where the deck has no voice or doesn't answer in
// time, from this Mac's own voice.

enum SpeakMode: String, CaseIterable, Identifiable {
    case never, voice, always
    var id: String { rawValue }
    var label: String {
        switch self {
        case .never: return "Never"
        case .voice: return "When I asked by voice"
        case .always: return "Always"
        }
    }

    /// Is this run's end (or its question) said aloud?
    func speaks(askedByVoice: Bool) -> Bool {
        switch self {
        case .never: return false
        case .voice: return askedByVoice
        case .always: return true
        }
    }
}

enum SpeakWith: String, CaseIterable, Identifiable {
    case deck, mac
    var id: String { rawValue }
    var label: String {
        switch self {
        case .deck: return "Flight Deck's, when it has one"
        case .mac: return "This Mac's"
        }
    }
}

/// What is said: plain words, one short sentence, two at most.
enum SpokenLine {
    static let limit = 110

    private static func sub(_ s: String, _ pattern: String, _ with: String, _ opts: NSRegularExpression.Options = []) -> String {
        guard let re = try? NSRegularExpression(pattern: pattern, options: opts) else { return s }
        return re.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: with)
    }

    /// The text as it would be read aloud: no markup, code, tables, links or pictures.
    static func plain(_ text: String) -> String {
        var s = text.replacingOccurrences(of: "\r\n", with: "\n")
        s = sub(s, "```[\\s\\S]*?(```|$)", " ")                         // code blocks
        s = sub(s, "^\\s*\\|.*$", " ", [.anchorsMatchLines])            // table rows
        s = sub(s, "!\\[[^\\]]*\\]\\([^)]*\\)", " ")                    // pictures
        s = sub(s, "\\[([^\\]]+)\\]\\([^)]*\\)", "$1")                  // links: their words
        s = sub(s, "</?[A-Za-z][A-Za-z0-9-]*(?:\\s[^<>\\n]*)?/?>", " ")   // tags (not "<2 s" … ">5 s")
        s = sub(s, "\\b(?:https?|vfs|file)://\\S+", " ")                // bare addresses
        s = sub(s, "^\\s{0,3}#{1,6}\\s+", "", [.anchorsMatchLines])     // headings
        s = sub(s, "^\\s*(?:[-*+•]|\\d{1,3}[.)])\\s+", "", [.anchorsMatchLines])  // list marks
        s = sub(s, "^\\s*>+\\s?", "", [.anchorsMatchLines])             // quotes
        s = sub(s, "^\\s*(?:[-*_]\\s*){3,}$", " ", [.anchorsMatchLines])  // rules
        s = sub(s, "(\\*\\*|__|~~|`)", "")
        s = sub(s, "(?<![\\w*])\\*(?=\\S)|(?<=\\S)\\*(?![\\w*])", "")   // *emphasis*
        s = sub(s, "⟦([A-Za-z]+)_(\\d+)(?::\\d+)?⟧", "$1 $2")           // a hidden name's token
        let scalars = Array(s.unicodeScalars)
        var kept = String.UnicodeScalarView()
        for (i, u) in scalars.enumerated() {
            let asPicture = i + 1 < scalars.count && scalars[i + 1].value == 0xFE0F    // ✔︎ shown as ✔️, 1 as 1️⃣
            if u.properties.isEmojiPresentation || asPicture || [0xFE0F, 0x200D, 0x20E3].contains(u.value) { continue }
            kept.append(u)
        }
        s = String(kept)
        // A heading or a list item is its own sentence.
        s = sub(s, "([^\\s.!?:;,…])[ \\t]*\\n+", "$1. ")
        return s.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    private static func sentences(_ s: String) -> [String] {
        let t = NLTokenizer(unit: .sentence)
        t.string = s
        var out: [String] = []
        t.enumerateTokens(in: s.startIndex..<s.endIndex) { r, _ in
            let part = s[r].trimmingCharacters(in: .whitespacesAndNewlines)
            if !part.isEmpty { out.append(part) }
            return true
        }
        return out
    }

    /// What is heard is for knowing how it went; the person reads the rest. No asides, and a file by its name.
    private static func brief(_ text: String) -> [String] {
        // "Here is what changed:" before a list or a table ends there.
        var s = plain(sub(text, ":([*_]*)[ \\t]*\\r?\\n", ".$1\n"))
        s = sub(s, "\\s*\\([^()]*\\)", "")
        s = sub(s, "(?<![\\w/.~])(?:~/(?:[^\\s/]+/)*|/(?:[^\\s/]+/)+)([^\\s/]*\\w[^\\s/]*)/?", "$1")
        return sentences(s).map { $0.hasSuffix(":") ? $0.dropLast() + "." : $0 }
    }

    /// Words that turn round what was said before them: "Saved — but in another folder" isn't "Saved".
    private static let turns: Set<String> = [
        "but", "except", "though", "although", "however", "yet", "only", "not", "unless", "without", "still",
        "ali", "osim", "no", "samo", "iako", "međutim", "ipak", "bez", "nego", "još",
    ]

    private static func turnsRound(_ s: some StringProtocol) -> Bool {
        let first = s.drop { !$0.isLetter }.prefix { $0.isLetter }
        return turns.contains(first.lowercased())
    }

    /// One sentence in *limit* characters: its first part where it has one that stands by itself, else as many words as fit.
    private static func cut(_ s: String, _ limit: Int) -> String {
        guard s.count > limit else { return s }
        let head = String(s.prefix(limit))
        let breaks = [" — ", " – ", "; ", ": "].compactMap { head.range(of: $0, options: .backwards) }
            .sorted { $0.lowerBound > $1.lowerBound }
        for at in breaks where head[..<at.lowerBound].count >= 12 && !turnsRound(s[at.upperBound...]) {
            return head[..<at.lowerBound] + "."
        }
        var words = head
        if let sp = words.lastIndex(of: " "), words.distance(from: words.startIndex, to: sp) > limit / 2 { words = String(words[..<sp]) }
        return words.trimmingCharacters(in: CharacterSet(charactersIn: " ,;:–—-")) + "…"
    }

    /// The beginning of *text*: one short sentence, two when both are short. A question the text ends with
    /// waits for the person, so it comes second. *whole* when that is all of it.
    static func short(_ text: String, limit: Int = limit) -> (line: String, whole: Bool) {
        let all = brief(text)
        guard let first = all.first else { return ("", true) }
        var line = cut(first, limit)
        guard all.count > 1 else { return (line, line == first) }
        let asks = all.last.flatMap { $0.hasSuffix("?") && $0.count <= 80 ? $0 : nil }
        let second = asks ?? all[1]
        if line == first, line.count + second.count + 1 <= (asks == nil ? limit : limit + 50) || turnsRound(second) {
            line += " " + (asks ?? cut(second, max(60, limit - line.count)))
            return (line, all.count == 2 && !line.hasSuffix("…"))
        }
        return (line, false)
    }

    /// The language a line is in ("en", "hr"), when it can be told.
    static func language(_ text: String) -> String? {
        guard text.count >= 12 else { return nil }
        let r = NLLanguageRecognizer()
        r.processString(text)
        guard let lang = r.dominantLanguage, lang != .undetermined,
              (r.languageHypotheses(withMaximum: 1)[lang] ?? 0) >= 0.6 else { return nil }
        return String(lang.rawValue.prefix(while: { $0 != "-" })).lowercased()
    }

    /// The line for a run that ended; nil when there is nothing to say.
    static func done(answer: String, error: String?, receipt: MacReceipt? = nil) -> String? {
        let said = short(answer)
        if !said.line.isEmpty { return said.line }
        let why = short(error ?? "", limit: 90).line
        if !why.isEmpty { return "It didn't work. " + why }
        // “Done” is said of work that was counted, or where nothing counts it.
        if error == nil, let receipt, receipt.nothing { return receipt.text + "." }
        return (error == nil) ? "Done." : nil
    }

    /// The line for what the agent says it is doing; nil when there is nothing to say aloud.
    static func step(_ text: String) -> String? {
        // The newest of it: what was found can be read, what is being done is for hearing.
        let all = brief(text)
        guard let last = all.last else { return nil }
        let both = all.joined(separator: " ")
        let line = all.count <= 2 && both.count <= 70 ? both : cut(last, 80)
        return line.contains(where: \.isLetter) ? line : nil
    }

    /// The line for a question waiting on the Mac.
    static func question(_ r: AskRequest) -> String {
        // A question said aloud invites a spoken yes: say how it is answered.
        let q = short(r.title, limit: 90).line
        return q.isEmpty ? "Captain needs your answer on the Mac." : q + " Click your answer on the Mac."
    }
}

/// The person's voice over Captain's: which of the words heard are whose.
enum BargeIn {
    /// Said alone, these end what is going on (the voice; a running task).
    static let stopWords: Set<String> = [
        "stop", "cancel", "stani", "prekini", "dosta", "halt", "stopp", "abbrechen",
        "arrete", "annule", "ferma", "basta", "annulla", "detente", "cancela",
    ]

    /// Said with these, a stop word is still nothing but "stop".
    static let fillers: Set<String> = ["ok", "okay", "please", "it", "now", "that", "this", "captain",
                                       "molim", "sad", "to", "bitte", "jetzt", "ya"]

    /// A line with figures in it (numbers, money, times, file names) is read out in words nobody can
    /// foretell — "50%" comes back as "fifty percent": there, more words are needed before they count.
    static func figures(_ line: String) -> Bool {
        line.split(whereSeparator: { $0.isWhitespace }).contains { w in
            let core = w.trimmingCharacters(in: .punctuationCharacters)
            return core.contains(where: { $0.isNumber || "%$€£@/\\_=+.".contains($0) })
        }
    }

    /// How many words in a row, none of them in the line, make the person.
    static func run(for spoken: String) -> Int { figures(spoken) ? 4 : 2 }

    /// Can a recognizer listening in *locale* ("" = this Mac's) tell this line's words from the person's?
    /// Only in the line's own language: another language's words would all come back as somebody else's.
    static func hears(_ line: String, locale: String) -> Bool {
        guard let lang = SpokenLine.language(line) else { return false }
        let loc = locale.isEmpty ? Locale.current : Locale(identifier: locale)
        return loc.language.languageCode?.identifier.lowercased() == lang
    }

    static func fold(_ w: String) -> String {
        String(w.folding(options: [.diacriticInsensitive, .caseInsensitive], locale: nil).lowercased()
            .unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })
    }

    static func words(_ s: String) -> [String] {
        s.split(whereSeparator: { $0.isWhitespace }).map { fold(String($0)) }.filter { !$0.isEmpty }
    }

    /// The same word, as a recognizer would hear it twice.
    static func same(_ a: String, _ b: String) -> Bool {
        if a == b { return true }
        guard a.count >= 4, b.count >= 4 else { return false }
        let common = zip(a, b).prefix(while: { $0 == $1 }).count
        return common >= 4 && abs(a.count - b.count) <= 3
    }

    /// For each word heard: is it one of Captain's own (in the line being said)?
    static func own(heard: [String], spoken: [String]) -> [Bool] {
        heard.map { h in spoken.contains { same(h, $0) } }
    }

    /// Where the person's words begin among those heard; nil when all of them are Captain's own.
    /// One odd word alone is taken for the line misheard; a stop word, or *run* in a row, is the person.
    static func start(heard: [String], spoken: [String], run: Int = 2) -> Int? {
        let mine = own(heard: heard, spoken: spoken)
        for i in heard.indices where !mine[i] {
            if stopWords.contains(heard[i]) { return i }
            if i + run <= heard.count, !mine[i..<(i + run)].contains(true) { return i }
        }
        return nil
    }

    /// Did the person speak, going by what was heard while *spoken* was being said?
    static func person(heard: String, spoken: String) -> Bool {
        start(heard: words(heard), spoken: words(spoken), run: run(for: spoken)) != nil
    }

    /// What the person said, without Captain's own words heard before it.
    static func theirs(heard: String, spoken: String) -> String {
        let raw = heard.split(whereSeparator: { $0.isWhitespace }).map(String.init).filter { !fold($0).isEmpty }
        guard let i = start(heard: raw.map(fold), spoken: words(spoken), run: run(for: spoken)) else { return "" }
        return raw[i...].joined(separator: " ")
    }

    private static func onlyStop(_ w: [String]) -> Bool {
        !w.isEmpty && w.count <= 3 && w.contains(where: stopWords.contains)
            && w.allSatisfy { stopWords.contains($0) || fillers.contains($0) }
    }

    /// "Stop", "stop it", "ok stop": nothing but that. "Don't stop" and "cancel that invoice" are not it.
    static func isStop(_ text: String) -> Bool { onlyStop(words(text)) }

    /// Said over Captain's voice: "stop", with at most Captain's own words (still coming in) around it.
    static func stopOver(heard: String, spoken: String) -> Bool {
        let h = words(heard), s = words(spoken)
        guard let i = start(heard: h, spoken: s, run: run(for: spoken)) else { return false }
        return onlyStop(h[i...].filter { w in !s.contains { same(w, $0) } })
    }
}

/// Listening while Captain speaks: the microphone is on only to hear the person over it.
@MainActor
final class OverSpeech {
    /// The microphone was turned on for this (not by the person).
    private(set) var listening = false
    /// Captain's line the person spoke over.
    private(set) var over: String?

    func began() {
        listening = true
        over = nil
    }

    func reset() {
        listening = false
        over = nil
    }

    /// Words heard while *saying* is being said: true when they are the person's (the voice stops).
    func heard(_ text: String, saying: String?) -> Bool {
        guard listening, over == nil, let saying, BargeIn.person(heard: text, spoken: saying) else { return false }
        over = saying
        return true
    }

    /// The voice ended: true when listening is to be dropped (nobody spoke over it).
    func ended(_ why: Speaker.End) -> Bool {
        guard listening else { return false }
        if why == .voice, over != nil { return false }
        listening = false
        over = nil
        return true
    }

    /// Listening ended with *text*: the person's own words. "" when none were theirs.
    func done(_ text: String) -> String {
        defer {
            listening = false
            over = nil
        }
        guard let over else { return "" }
        return BargeIn.theirs(heard: text, spoken: over)
    }
}

/// The voice. One line at a time; a new line takes the place of the one being said.
@MainActor
final class Speaker: NSObject, ObservableObject, AVAudioPlayerDelegate, AVSpeechSynthesizerDelegate {
    static let shared = Speaker()

    enum End: String { case finished, esc, voice, replaced, closed, failed }
    /// What a line is: what the agent is doing, how a run ended, a question waiting on the Mac, or the sample in Settings.
    enum Kind { case step, status, question, sample }

    /// The line being said (or fetched), nil when quiet.
    @Published private(set) var line: String?
    /// Whose voice said the last line: "deck" or "mac".
    @Published private(set) var through = ""
    /// Why the last line wasn't said.
    @Published private(set) var problem: String?

    /// The deck's voice: the line and its language → sound. nil: there is no deck to ask.
    var fetch: ((String, String?) async throws -> LineSound)?
    var useDeck: () -> Bool = { true }
    /// Is a question waiting on the Mac said aloud right now?
    var speaksQuestions: () -> Bool = { false }
    /// The microphone is on for the person: Captain doesn't talk into what they are saying.
    var micOn: () -> Bool = { false }
    /// The sound has begun (the line, and what it is).
    var onStart: ((String, Kind) -> Void)?
    var onEnd: ((String, End) -> Void)?
    /// Nothing is said aloud on a locked Mac: whoever is in the room isn't who asked.
    var locked: () -> Bool = { ScreenLock.locked }
    /// 0 in the self-test: everything runs, nothing is heard.
    var volume: Float = 1
    /// The deck's voice has this long to begin before the Mac's own speaks.
    var deckWait: Double = 6
    /// What the agent is doing isn't said any more: the person stopped the voice during this run.
    private(set) var hushed = false
    /// False in the self-test: an Esc pressed at the Mac meanwhile is not part of it.
    var watchesEsc = true
    /// A line whose sound never reports its end is ended this long after it should have (the self-test shortens it).
    var slack: Double = 4

    /// What was said and how it ended (the self-test reads it).
    private(set) var said: [(line: String, through: String, end: End)] = []

    private var turn = 0
    private var job: Task<Void, Never>?        // the deck's sound, coming in
    private var late: Timer?
    private var stream: StreamPlayer?
    private var player: AVAudioPlayer?
    private var next: String?                  // what the agent did meanwhile: said after this line
    private let synth = AVSpeechSynthesizer()
    private let streamSynth = AVSpeechSynthesizer()
    private var utterance: AVSpeechUtterance?
    private var monitors: [Any] = []
    private var asking: String?
    private var kind = Kind.status
    private var watchdog: Timer?

    override init() {
        super.init()
        synth.delegate = self
        // The Mac was locked mid-line: the rest isn't for whoever is left in the room.
        DistributedNotificationCenter.default().addObserver(forName: ScreenLock.lockedNote, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.stop() }
        }
    }

    var speaking: Bool { line != nil }

    func say(_ text: String, kind: Kind = .status, language: String? = nil) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, !locked(), !micOn() else { return }
        stop(.replaced)
        next = nil
        self.kind = kind
        turn += 1
        let mine = turn
        line = t
        through = ""
        problem = nil
        watchKeys()
        let lang = language ?? SpokenLine.language(t)
        guard useDeck(), let fetch else {
            speakHere(t, lang, mine)
            return
        }
        // Is it still this line, and has nothing of it been heard?
        let silent = { [weak self] in self.map { $0.turn == mine && $0.line != nil && $0.through.isEmpty } ?? false }
        let wait = Timer(timeInterval: deckWait, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard silent(), let self else { return }
                self.letGo()
                self.speakHere(t, lang, mine)
            }
        }
        RunLoop.main.add(wait, forMode: .common)
        late = wait
        job = Task { [weak self] in
            do {
                let sound = try await fetch(t, lang)
                guard let self, silent() else { return }
                switch sound {
                case .file(let data): _ = self.play(data, mine)
                case .pcm(let rate, let pieces): try await self.play(rate, pieces, mine)
                }
            } catch {}
            // Nothing playable came: this Mac's own voice says it.
            guard let self, silent() else { return }
            self.letGo()
            self.speakHere(t, lang, mine)
        }
    }

    // ── What the agent is doing ──

    /// A run begins: what the agent does is said again (the person may have quieted the last one).
    func newRun() {
        stop(.replaced)
        hushed = false
    }

    /// What the agent says it is doing. It never cuts in: while a line is being said, only the newest
    /// of these waits for its end. One that has been overtaken by the next is not worth hearing.
    func step(_ text: String) {
        guard !hushed, let t = SpokenLine.step(text), t != line else { return }
        if speaking { next = t } else { say(t, kind: .step) }
    }

    /// The person stopped the voice: also what the agent is doing from here on, until the next run.
    func hush(_ why: End = .closed) {
        hushed = true
        stop(why)
    }

    /// The question now on the Mac, when questions are said.
    func question(_ r: AskRequest) {
        guard speaksQuestions() else { return }
        let q = SpokenLine.question(r)
        asking = q
        say(q, kind: .question)
    }

    /// The question was answered or taken back: its line needn't be finished.
    func questionOver() {
        if let q = asking, line == q { stop(.closed) }
        asking = nil
    }

    func stop(_ why: End = .closed) {
        guard let was = line else { return }
        turn += 1
        next = nil
        letGo()
        if utterance != nil {
            utterance = nil
            synth.stopSpeaking(at: .immediate)
            streamSynth.stopSpeaking(at: .immediate)
            GoLive.voiceCut()
        }
        if player != nil { GoLive.voiceCut() }
        finish(was, why)
    }

    /// Stop the deck's sound: what is playing and what is still on its way.
    private func letGo() {
        late?.invalidate()
        late = nil
        job?.cancel()
        job = nil
        stream?.stop()
        stream = nil
        player?.stop()
        player = nil
    }

    /// The sound should be over in *seconds*: if nothing says so by then (and a little), the line is ended.
    private func arm(_ seconds: Double, _ mine: Int) {
        watchdog?.invalidate()
        let t = Timer(timeInterval: max(0.2, seconds + slack), repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.turn == mine, self.line != nil else { return }
                self.stop(.failed)
            }
        }
        RunLoop.main.add(t, forMode: .common)
        watchdog = t
    }

    /// When Captain's voice was last heard (nil: not yet).
    private(set) var lastHeard: Date?

    /// How much longer its sound may hang in the room, through speakers.
    var dyingAway: TimeInterval { lastHeard.map { max(0, 0.35 - Date().timeIntervalSince($0)) } ?? 0 }

    private func finish(_ was: String, _ why: End) {
        if !through.isEmpty { lastHeard = Date() }
        watchdog?.invalidate()
        watchdog = nil
        line = nil
        unwatchKeys()
        said.append((was, through, why))
        onEnd?(was, why)
        // What the agent did while this was said.
        if line == nil, let n = next, !hushed {
            next = nil
            say(n, kind: .step)
        }
    }

    // ── The deck's voice ──

    /// The sound as it comes. Returns when all of it has come (it is then still being played).
    private func play(_ rate: Double, _ pieces: AsyncThrowingStream<Data, Error>, _ mine: Int) async throws {
        guard let p = StreamPlayer(rate: rate, volume: volume) else { return }
        stream = p
        var whole = true
        p.onDone = { [weak self] in
            guard let self, self.stream === p, let was = self.line else { return }
            self.stream = nil
            self.finish(was, whole ? .finished : .failed)
        }
        // The first sound is out: from here on it is this voice's line.
        func heard() {
            guard p.started else { return }
            if through.isEmpty {
                late?.invalidate()
                late = nil
                through = "deck"
                if let line { onStart?(line, kind) }
            }
            arm(p.left, mine)
        }
        do {
            for try await piece in pieces {
                guard stream === p, turn == mine else { return }
                guard p.add(piece) else { break }
                heard()
            }
        } catch {
            // It broke off: what came is played to its end.
            if Task.isCancelled { return }
            whole = false
        }
        guard stream === p, turn == mine else { return }
        if p.finish() { heard() }
    }

    private func play(_ data: Data, _ mine: Int) -> Bool {
        guard data.count > 64, let p = try? AVAudioPlayer(data: data), p.duration > 0 else { return false }
        p.delegate = self
        p.volume = volume
        guard p.prepareToPlay(), p.play() else { return false }
        if GoLive.streaming { Self.toStream(data) }
        player = p
        late?.invalidate()
        late = nil
        through = "deck"
        arm(p.duration, mine)
        if let line { onStart?(line, kind) }
        return true
    }

    /// A whole sound file, for a stream that is on: read as samples and handed to its mix.
    private static func toStream(_ data: Data) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("captain-line-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: url) }
        guard (try? data.write(to: url)) != nil, let file = try? AVAudioFile(forReading: url), file.length > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)),
              (try? file.read(into: buf)) != nil else { return }
        GoLive.voice(buf)
    }

    nonisolated func audioPlayerDidFinishPlaying(_ p: AVAudioPlayer, successfully ok: Bool) {
        Task { @MainActor in
            guard self.player === p, let was = self.line else { return }
            self.player = nil
            self.finish(was, ok ? .finished : .failed)
        }
    }

    nonisolated func audioPlayerDecodeErrorDidOccur(_ p: AVAudioPlayer, error: Error?) {
        Task { @MainActor in
            guard self.player === p, let was = self.line else { return }
            self.player = nil
            self.finish(was, .failed)
        }
    }

    // ── This Mac's voice ──

    /// The Mac's own voice for a language ("hr"); nil when it has none. No language: the Mac's usual voice.
    static func macVoice(_ language: String?) -> AVSpeechSynthesisVoice? {
        guard let language, !language.isEmpty else { return AVSpeechSynthesisVoice(language: nil) }
        let lang = language.lowercased()
        // The person's own region of that language first, else any; the Mac picks its usual voice for it.
        var codes = Locale.preferredLanguages.filter { $0.lowercased() == lang || $0.lowercased().hasPrefix(lang + "-") }
        codes += AVSpeechSynthesisVoice.speechVoices().map(\.language)
            .filter { $0.lowercased() == lang || $0.lowercased().hasPrefix(lang + "-") }
        for code in codes {
            if let v = AVSpeechSynthesisVoice(language: code), v.language.lowercased().hasPrefix(lang) { return v }
        }
        return nil
    }

    private func speakHere(_ text: String, _ language: String?, _ mine: Int) {
        guard turn == mine, let was = line else { return }
        guard let voice = Self.macVoice(language) else {
            let name = language.flatMap { Locale.current.localizedString(forLanguageCode: $0) } ?? "this language"
            problem = "This Mac has no voice for \(name) — add one in System Settings → Accessibility → Spoken Content → System voice."
            finish(was, .failed)
            return
        }
        let u = AVSpeechUtterance(string: text)
        u.voice = voice
        u.volume = volume
        utterance = u
        through = "mac"
        synth.speak(u)
        if GoLive.streaming {
            // The same words made once more as samples, for the stream's mix.
            let again = AVSpeechUtterance(string: text)
            again.voice = voice
            again.volume = volume
            streamSynth.write(again) { buf in
                if let b = buf as? AVAudioPCMBuffer, b.frameLength > 0 { GoLive.voice(b) }
            }
        }
        arm(Double(text.count) / 8 + 6, mine)
        onStart?(was, kind)
    }

    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
        Task { @MainActor in
            guard self.utterance === u, let was = self.line else { return }
            self.utterance = nil
            self.finish(was, .finished)
        }
    }

    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) {
        Task { @MainActor in
            guard self.utterance === u, let was = self.line else { return }
            self.utterance = nil
            self.finish(was, .failed)
        }
    }

    // ── Esc ──

    private func watchKeys() {
        guard monitors.isEmpty, watchesEsc else { return }
        if let g = NSEvent.addGlobalMonitorForEvents(matching: .keyDown, handler: { [weak self] e in
            MainActor.assumeIsolated { _ = self?.key(e) }
        }) { monitors.append(g) }
        // In Captain's own windows the Esc that quiets the voice does only that (it doesn't also close the panel).
        if let l = NSEvent.addLocalMonitorForEvents(matching: .keyDown, handler: { [weak self] e in
            MainActor.assumeIsolated { self?.key(e) ?? false } ? nil : e
        }) { monitors.append(l) }
    }

    private func unwatchKeys() {
        monitors.forEach { NSEvent.removeMonitor($0) }
        monitors = []
    }

    /// A key as the monitors would pass it (the self-test feeds its own): true when it stopped the voice.
    @discardableResult
    func key(_ e: NSEvent) -> Bool {
        guard speaking, e.type == .keyDown, e.keyCode == 53, !e.isARepeat, RealInput.notOurs(e) else { return false }
        hush(.esc)
        return true
    }
}
