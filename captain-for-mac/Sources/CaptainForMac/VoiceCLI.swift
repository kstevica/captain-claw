import AVFoundation
import AppKit

// Hands plan H7d: the voice, from the command line (debug builds only).
//
//   CaptainForMac --selftest-voice [--deck URL --token T] [--verbose]
//   CaptainForMac --say "A line." [--mac] [--deck URL --token T] [--volume 0.6]
//
// The self-test makes no sound and needs no microphone: everything is said at
// volume 0, and the person's voice is given as the words a recognizer would
// have heard. It checks what is said (one or two plain sentences), whose words
// are whose when Captain's own voice comes back through the microphone, and
// the voice itself: the deck's sound, the Mac's own when the deck has none or
// is late, Esc, one line at a time. With --deck and --token the deck's voice
// is asked for real (checks/voice_check.py stands a deck up for it).
// --say is for a person's ears.

enum VoiceCLI {
    /// A moment of silence as a sound file (what a deck's voice would send, here without the voice).
    static func silence(_ seconds: Double = 0.4) -> Data {
        let rate: UInt32 = 16_000
        let n = UInt32(Double(rate) * seconds) * 2
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(Data("RIFF".utf8)); u32(36 + n); d.append(Data("WAVEfmt ".utf8))
        u32(16); u16(1); u16(1); u32(rate); u32(rate * 2); u16(2); u16(16)
        d.append(Data("data".utf8)); u32(n)
        d.append(Data(count: Int(n)))
        return d
    }

    /// Silence as a deck streams it: *pieces* of *each* seconds, *gap* seconds apart. *fails*: it breaks off there.
    /// *odd*: cut in the middle of a sample. *gone*: the one listening hung up.
    static func streamedSilence(pieces: Int, each: Double = 0.1, gap: Double = 0, fails: Bool = false, odd: Bool = false,
                                sent: @escaping (Int) -> Void = { _ in }, gone: @escaping () -> Void = {}) -> LineSound {
        struct BrokeOff: Error {}
        return .pcm(rate: 24_000, pieces: AsyncThrowingStream { c in
            let making = Task {
                let size = Int(24_000 * each) * 2
                for i in 0..<pieces {
                    if i > 0, gap > 0 { try? await Task.sleep(nanoseconds: UInt64(gap * 1_000_000_000)) }
                    if Task.isCancelled { return }
                    c.yield(Data(count: odd ? size + (i % 2 == 0 ? 1 : -1) : size))
                    sent(i + 1)
                }
                fails ? c.finish(throwing: BrokeOff()) : c.finish()
            }
            c.onTermination = { how in
                if case .cancelled = how { gone() }
                making.cancel()
            }
        })
    }

    /// A microphone with nobody at it: what is "said" is given by the test.
    final class TestMic: Mic {
        var each: ((AVAudioPCMBuffer) -> Void)?
        var opened = 0, closed = 0
        func open(_ each: @escaping (AVAudioPCMBuffer) -> Void) throws { self.each = each; opened += 1 }
        func close() { each = nil; closed += 1 }
        /// *seconds* of a quiet tone, as a Mac's microphone gives it (48 kHz, floating point).
        func say(_ seconds: Double) {
            let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
            for _ in 0..<Int((seconds * 48_000 / 1024).rounded()) {
                let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1024)!
                b.frameLength = 1024
                for i in 0..<1024 { b.floatChannelData![0][i] = 0.05 * sinf(Float(i) * 0.06) }
                each?(b)
            }
        }
    }

    /// This Mac's recognition, standing in: it keeps how much it was given.
    final class TestEar: Ear {
        var onHeard: ((Heard) -> Void)?
        var seconds = 0.0, finished = 0, cancelled = 0
        var says = "Open the report."
        func add(_ s: AVAudioPCMBuffer) { seconds += Double(s.frameLength) / s.format.sampleRate }
        func finish() {
            finished += 1
            DispatchQueue.main.async { self.onHeard?(.done(self.says)) }
        }
        func cancel() { cancelled += 1; onHeard = nil }
    }

    /// The person's words: who listens, and who does when that one can't. *deck*: a real deck's address.
    @MainActor
    static func listening(deck: DeckClient?, hears: Bool, _ check: (String, Bool, String) -> Void) async {
        let v = VoiceInput()
        let mic = TestMic()
        var apple: [TestEar] = []
        var asked = 0, allowed = true
        var ends: [(String, Bool, Bool)] = []
        v.mic = mic
        v.askMic = { asked += 1; $0(true) }
        v.appleAllowed = { allowed }
        v.appleEar = { _, _ in apple.append(TestEar()); return apple.last }
        v.onFinish = { ends.append(($0, $1, v.brokeOff)) }
        func note() -> String { "\(ends.last.map { "\($0)" } ?? "no end"), problem: \(v.problem ?? "none"), apple \(apple.map { String(format: "%.2f s", $0.seconds) })" }

        // A deck that isn't there: nothing said is lost.
        let nobody = DeckEar.Deck(base: "http://127.0.0.1:9", token: "x", languages: ["en"])
        v.start(locale: "en-US", onDevice: false, deck: nobody)
        _ = await until(2) { v.listening }
        mic.say(1)
        let took = await until(6) { apple.count == 1 }
        mic.say(0.5)
        v.stop()
        let ended = await until(3) { ends.count == 1 }
        check("a deck that can't be reached: this Mac listens instead, from the first word on, and says so",
              took && ended && ends.last?.0 == "Open the report." && ends.last?.2 == false && abs((apple.first?.seconds ?? 0) - 1.5) < 0.1
                && v.problem?.contains("instead of Soniox") == true && mic.closed == 1, note())

        // Stopped before the deck said it isn't there.
        v.start(locale: "en-US", onDevice: false, deck: nobody)
        _ = await until(2) { v.listening }
        mic.say(0.5)
        v.stop()
        let late = await until(6) { ends.count == 2 }
        check("… also when the person had finished by then", late && ends.last?.0 == "Open the report." && (apple.last?.seconds ?? 0) > 0.4, note())

        allowed = false
        v.start(locale: "en-US", onDevice: false, deck: nobody)
        _ = await until(2) { v.listening }
        mic.say(0.3)
        let told = await until(6) { ends.count == 3 }
        check("… and where this Mac may not listen either, the person is told, and nothing counts as said",
              told && ends.last?.0 == "" && ends.last?.2 == true && v.problem?.contains("Soniox didn't listen") == true && !v.busy && apple.count == 2, note())
        allowed = true

        v.start(locale: "en-US", onDevice: false, deck: nobody)
        _ = await until(2) { v.listening }
        v.cancel()
        let listeners = apple.count
        await HandsProbe.nap(0.5)
        check("dropped: nothing counts as said, and no one goes on listening or takes over",
              ends.count == 3 && !v.busy && apple.count == listeners && apple.dropFirst(2).allSatisfy { $0.cancelled == 1 } && mic.each == nil, note())

        // An ear that breaks off after some words.
        let half = TestEar(), whole = TestEar()
        let passed = Sound(to: half, keep: true)
        mic.each = { passed.add($0) }
        mic.say(0.5)
        let before = passed.whole
        passed.heard()
        check("once words came back, what was said is no longer kept", before && !passed.whole && abs(half.seconds - 0.5) < 0.05, "")
        passed.pass(to: whole)
        mic.say(0.2)
        check("the microphone's sound is made what the deck takes (16 kHz, one channel)", abs(whole.seconds - 0.2) < 0.05 && half.cancelled == 1,
              String(format: "%.2f", whole.seconds))
        mic.each = nil

        check("the languages hinted at: the chosen one, or this Mac's own, each once",
              DeckEar.languages(locale: "hr-HR") == ["hr"] && !DeckEar.languages(locale: "").isEmpty
                && Set(DeckEar.languages(locale: "")).count == DeckEar.languages(locale: "").count, DeckEar.languages(locale: "").joined(separator: ","))

        // The held key: letting go before a word was said doesn't end it.
        v.start(locale: "en-US", onDevice: false, deck: nobody)
        _ = await until(6) { apple.count == listeners + 1 }
        v.released()
        await HandsProbe.nap(0.3)
        let goesOn = v.listening
        mic.say(0.5)
        apple.last?.onHeard?(.text("Open the"))
        v.released()
        _ = await until(3) { ends.count == 4 }
        check("the held key let go before a word was said: Captain goes on listening; after one, that ends it",
              goesOn && ends.count == 4 && ends.last?.0 == "Open the report." && !v.busy, note())

        var answer: ((Bool) -> Void)?
        v.askMic = { answer = $0 }
        v.start(locale: "en-US", onDevice: false, deck: nobody)
        let meanwhile = v.busy && !v.listening
        v.cancel()
        let free = !v.busy
        answer?(true)
        await HandsProbe.nap(0.2)
        check("about to listen counts as listening (Captain says nothing into it), and a cancel still undoes it",
              meanwhile && free && !v.busy && mic.each == nil, "")
        v.askMic = { $0(true) }

        let rest = TestEar()
        let skipping = Sound(to: rest, keep: false, skip: 0.35)
        mic.each = { skipping.add($0) }
        mic.say(1)
        mic.each = nil
        check("the first moment after Captain's own voice isn't used", abs(rest.seconds - 0.65) < 0.05, String(format: "%.2f", rest.seconds))

        let cc = SoundOutput.fourCC
        check("Captain listens over its own voice only when the sound is in the person's ears: speakers, screens and the unknown are not",
              !SoundOutput.inEars(source: cc("ispk"), terminals: [0x0301]) && SoundOutput.inEars(source: cc("hdpn"), terminals: [0])
                && SoundOutput.inEars(source: nil, terminals: [cc("hdph")]) && SoundOutput.inEars(source: 0, terminals: [0x0402])
                && !SoundOutput.inEars(source: nil, terminals: [0]) && !SoundOutput.inEars(source: nil, terminals: [])
                && !SoundOutput.inEars(source: nil, terminals: [cc("hdph"), cc("spkr")]), "now: \(SoundOutput.inEars() ? "in the ears" : "speakers")")
        check("the held key listens, opening Captain with a click only where that was asked for, and Off is off",
              VoiceMode.button.listens(held: true) && !VoiceMode.button.listens(held: false) && VoiceMode.auto.listens(held: false)
                && !VoiceMode.off.listens(held: true), "")

        // The person is done before the screen has been read (checks/voice_check.py gives a token that isn't from the Keychain).
        if Captain.testToken != nil {
            let c = Captain.shared
            let sends = c.prefs.voiceAutoSend
            c.prefs.voiceAutoSend = false
            defer { c.prefs.voiceAutoSend = sends }
            let ear = TestEar()
            c.voice.mic = TestMic()
            c.voice.askMic = { $0(true) }
            c.voice.appleAllowed = { true }
            c.voice.appleEar = { _, _ in ear }
            c.phase = .capturing
            c.voice.start(locale: "en-US", onDevice: false, deck: nobody)
            _ = await until(6) { ear.onHeard != nil }
            c.voice.stop()
            _ = await until(3) { !c.voice.busy }
            let before = c.task
            c.captured(ScreenCapture())
            check("what was said before the screen had been read is in the task box once it has",
                  before.isEmpty && c.task == "Open the report." && c.phase == .compose, "\(c.phase) “\(c.task)”")
            c.close()
        }

        guard let deck, let token = deck.token else { return }
        let real = DeckEar.Deck(base: deck.base, token: token, languages: ["en"])
        let was = ends.count, heardBy = apple.count
        v.start(locale: "en-US", onDevice: false, deck: real)
        _ = await until(2) { v.listening }
        mic.say(0.6)
        if hears {
            let live = await until(5) { !v.text.isEmpty }
            let soFar = v.text
            mic.say(0.5)
            v.stop()
            let done = await until(6) { ends.count == was + 1 }
            check("the deck's words come while the person still speaks, then the final ones",
                  live && !soFar.hasSuffix(".") && done && ends.last?.0.hasSuffix(".") == true && ends.last?.2 == false && v.problem == nil && apple.count == heardBy,
                  soFar + " → " + note())

            v.silenceSeconds = 0.6
            v.start(locale: "en-US", onDevice: false, deck: real)
            _ = await until(2) { v.listening }
            mic.say(0.4)
            let pause = await until(6) { ends.count == was + 2 }
            check("a pause ends it", pause && ends.last?.1 == true && !v.busy, note())
            v.silenceSeconds = 1.8

            v.start(locale: "en-US", onDevice: false, deck: real)
            _ = await until(2) { v.listening }
            mic.say(0.4)
            _ = await until(5) { !v.text.isEmpty }
            mic.say(3.2)            // the stand-in breaks off here
            let broke = await until(6) { ends.count == was + 3 }
            check("listening that breaks off midway: the words so far stay, marked as not all, and the person is told",
                  broke && ends.last?.2 == true && ends.last?.0.isEmpty == false && v.problem?.contains("broke off") == true && apple.count == heardBy, note())
        } else {
            let took = await until(6) { apple.count == heardBy + 1 }
            v.stop()
            _ = await until(3) { ends.count == was + 1 }
            check("a deck that can't listen: this Mac does, with all that was said",
                  took && ends.last?.0 == "Open the report." && ends.last?.2 == false && abs((apple.last?.seconds ?? 0) - 0.6) < 0.1, note())
        }
    }

    static func esc(marked: Bool = false, key: CGKeyCode = 53) -> NSEvent? {
        guard let cg = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: true) else { return nil }
        if marked { cg.setIntegerValueField(.eventSourceUserData, value: Synth.mark) }
        return NSEvent(cgEvent: cg)
    }

    @MainActor
    static func until(_ seconds: Double, _ cond: () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(seconds)
        while Date() < end {
            if cond() { return true }
            await HandsProbe.nap(0.03)
        }
        return cond()
    }

    static func deckClient(_ args: [String]) -> DeckClient? {
        guard let base = HandsProbe.arg(args, "--deck"), let token = HandsProbe.arg(args, "--token") else { return nil }
        let c = DeckClient()
        c.base = base.hasSuffix("/") ? String(base.dropLast()) : base
        c.token = token
        return c
    }

    // ── --say ──

    static func say(_ args: [String]) {
        HandsProbe.tool {
            let text = HandsProbe.arg(args, "--say") ?? ""
            let sp = Speaker()
            sp.volume = Float(HandsProbe.arg(args, "--volume") ?? "") ?? 1
            let deck = deckClient(args)
            let onMac = args.contains("--mac") || deck == nil
            sp.useDeck = { !onMac }
            if let deck { sp.fetch = { t, lang in try await deck.speak(t, language: lang, voice: "") } }
            let line = SpokenLine.done(answer: text, error: nil) ?? ""
            sp.say(line)
            _ = await until(60) { !sp.speaking }
            let last = sp.said.last
            print(Probe.json(["line": line, "language": SpokenLine.language(line) ?? "", "through": last?.through ?? "",
                              "end": last?.end.rawValue ?? "", "problem": sp.problem ?? ""]))
        }
    }

    // ── --selftest-voice ──

    static func selftest(_ args: [String]) {
        HandsProbe.tool {
            var checks: [[String: Any]] = []
            let verbose = args.contains("--verbose")
            func check(_ name: String, _ ok: Bool, note: String = "") {
                var c: [String: Any] = ["check": name, "ok": ok]
                if !note.isEmpty, verbose || !ok { c["note"] = note }
                checks.append(c)
            }

            // ── What is said ──
            let marked = "## Result\n\n**Done** — saved `report.md` to [the folder](vfs://files/out).\n\n```\nrm -rf build\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nSee https://example.com/x for more ✅"
            let plain = SpokenLine.plain(marked)
            check("markup, code, tables, addresses and pictures aren't read out",
                  plain.hasPrefix("Result. Done — saved report.md to the folder.") && !plain.contains("rm -rf")
                    && !["#", "*", "`", "|", "vfs:", "http", "✅"].contains(where: plain.contains), note: plain)
            check("a list reads as sentences", SpokenLine.plain("Found:\n- one invoice\n- two receipts\n") == "Found: one invoice. two receipts.", note: SpokenLine.plain("Found:\n- one invoice\n- two receipts\n"))
            check("a hidden name's token is read as its words", SpokenLine.plain("Sent to ⟦PERSON_2⟧ at ⟦ORG_7:2⟧.") == "Sent to PERSON 2 at ORG 7.", note: SpokenLine.plain("Sent to ⟦PERSON_2⟧ at ⟦ORG_7:2⟧."))
            check("“<2 s” and “>5 s” are text, not a tag; a real tag isn't read out",
                  SpokenLine.plain("Pages with load time <2s: 14. Pages >5s: 3.") == "Pages with load time <2s: 14. Pages >5s: 3."
                    && SpokenLine.plain("<b>Done</b><br/> and <span class=\"x\">saved</span>") == "Done and saved",
                  note: SpokenLine.plain("<b>Done</b><br/> and <span class=\"x\">saved</span>"))
            check("signs shown as pictures aren't read out either", SpokenLine.plain("✔️ Saved 1️⃣ first ⚠️ check it") == "Saved first check it",
                  note: SpokenLine.plain("✔️ Saved 1️⃣ first ⚠️ check it"))
            check("snake_case and a file name keep their marks", SpokenLine.plain("Wrote my_file_name.txt and 2*3 is 6") == "Wrote my_file_name.txt and 2*3 is 6", note: SpokenLine.plain("Wrote my_file_name.txt and 2*3 is 6"))

            let long = "I renamed the three files in the folder. The first one is now called summary. The second and the third keep their dates, with the client's name in front. "
                + "I also found two duplicates and left them where they were, because their sizes differ. Tell me whether to remove them. There is one more thing worth a look in the archive folder."
            let short = SpokenLine.short(long)
            check("a long answer is said as its first sentence, two when both are short",
                  !short.whole && short.line == "I renamed the three files in the folder. The first one is now called summary.", note: short.line)
            let work = "Done — column A is copied over.\n\n**Book1 → Book2:** I selected column A in `sales-2026` (the 14-row column: header + 12 products + TOTAL), copied it, and pasted it into A1.\n\n**Verified:**\n- 14 rows"
            check("a report is said as its outcome", SpokenLine.done(answer: work, error: nil) == "Done — column A is copied over.", note: SpokenLine.done(answer: work, error: nil) ?? "")
            let onDisk = "Both files are on disk (11,402 and 8,454 bytes): `~/Documents/Work/sales.xlsx` and /Users/ana/Notes/plan.md."
            check("file names are said without their folders, asides not at all",
                  SpokenLine.done(answer: onDisk, error: nil) == "Both files are on disk: sales.xlsx and plan.md.", note: SpokenLine.done(answer: onDisk, error: nil) ?? "")
            let folder = SpokenLine.done(answer: "Here is what is in `~/Work/Plans/` (4 files):\n\n| a |\n|---|\n| 1 |\n\nAll of it is from this week.", error: nil) ?? ""
            check("a folder is said by its name, and what introduces a table ends there",
                  folder == "Here is what is in Plans. All of it is from this week.", note: folder)
            let asks = "The table is in the new document. It has six columns, every heading is bold and the totals are formulas, so they follow the numbers. Nothing is saved yet. Want me to save it, and where?"
            check("a question at the end waits for the person, so it is said",
                  SpokenLine.done(answer: asks, error: nil) == "The table is in the new document. Want me to save it, and where?", note: SpokenLine.done(answer: asks, error: nil) ?? "")
            let turned = SpokenLine.done(answer: "The workbook is saved. But it went to another folder, because the one you named is read-only and Excel wouldn't write there at all today.", error: nil) ?? ""
            let dash = SpokenLine.done(answer: "The workbook is saved — but it went to another folder, because the one you named is read-only and Excel wouldn't write there.", error: nil) ?? ""
            check("what turns the good news round isn't left out", turned.contains("But it went to another folder") && dash.contains("but it went to another folder"), note: turned + " | " + dash)
            check("a step is its newest sentence", SpokenLine.step("Book1 is the sales file, its used range is A1 to F14 and it has formulas. Let me select column A.") == "Let me select column A."
                    && SpokenLine.step("Copied. Now pasting into A1.") == "Copied. Now pasting into A1.", note: SpokenLine.step("Copied. Now pasting into A1.") ?? "")
            let brief = SpokenLine.short("Saved. Two files changed.")
            check("a short answer is said whole", brief.whole && brief.line == "Saved. Two files changed.", note: brief.line)
            let one = SpokenLine.short(String(repeating: "and then another thing happened ", count: 12))
            check("one endless sentence is cut at a word", !one.whole && one.line.count <= SpokenLine.limit + 1 && one.line.hasSuffix("…")
                    && !one.line.hasSuffix(" …"), note: one.line)
            let doneLong = SpokenLine.done(answer: long, error: nil) ?? ""
            check("nothing is added after the beginning of a long answer", doneLong == short.line, note: doneLong)
            let hr = "Preimenovao sam tri datoteke u mapi. Prva se sada zove sažetak. Druga i treća zadržale su svoje datume, s imenom klijenta ispred. "
                + "Pronašao sam i dva duplikata i ostavio ih gdje su bili, jer im se veličine razlikuju. Javi mi treba li ih ukloniti. Ima još jedna stvar u arhivi koju vrijedi pogledati."
            let doneHr = SpokenLine.done(answer: hr, error: nil) ?? ""
            check("… and after another language nothing in English is added", !doneHr.isEmpty && !doneHr.contains("Captain") && hr.hasPrefix(doneHr), note: doneHr)
            check("the language of a line is told (English, Croatian), and not guessed from a word",
                  SpokenLine.language(long) == "en" && SpokenLine.language(hr) == "hr" && SpokenLine.language("OK.") == nil,
                  note: "\(SpokenLine.language(long) ?? "nil") \(SpokenLine.language(hr) ?? "nil")")
            check("a run that failed says so, shortly", SpokenLine.done(answer: "", error: "The agent isn't running. Start it in Flight Deck.") == "It didn't work. The agent isn't running. Start it in Flight Deck.")
            check("a run with nothing to tell says “Done.”; nothing but pictures and code says “Done.” too",
                  SpokenLine.done(answer: "", error: nil) == "Done." && SpokenLine.done(answer: "```\nx\n```", error: nil) == "Done.")
            let none = MacReceipt(text: "Nothing was done on your Mac", acted: 0, looked: 0, changed: 0, failed: 0)
            let some = MacReceipt(text: "On your Mac: 1 action in Notes, it showed a change", acted: 1, looked: 0, changed: 1, failed: 0)
            check("“Done.” is never said of a run the count shows did nothing here",
                  SpokenLine.done(answer: "", error: nil, receipt: none) == "Nothing was done on your Mac."
                    && SpokenLine.done(answer: "", error: nil, receipt: some) == "Done."
                    && SpokenLine.done(answer: "It is four.", error: nil, receipt: none) == "It is four.")
            let counted = try? JSONDecoder().decode(RunState.self, from: Data(##"{"status":"done","events":[],"next":0,"done":true,"mac":{"text":"On your Mac: 2 actions","looked":1,"acted":2,"changed":2,"failed":0,"apps":["Notes"]}}"##.utf8))
            let older = try? JSONDecoder().decode(RunState.self, from: Data(##"{"status":"done","events":[],"next":0,"done":true}"##.utf8))
            check("a run's count is read from the deck, and an older deck without one still answers",
                  counted?.mac?.acted == 2 && counted?.mac?.nothing == false && older != nil && older?.mac == nil)
            // ── What the agent is doing, in the panel ──
            func ev(_ kind: String, _ text: String, _ tool: String? = nil, said: Bool? = nil) -> RunEvent { RunEvent(kind: kind, text: text, tool: tool, narration: said) }
            let justSent = ActivityLog([], agent: "Scout")
            check("a run that was just sent says so", justSent.now == "Sent — waiting for Scout" && justSent.lines.isEmpty && justSent.steps == 0)
            var told = [ev("status", "Sent to Scout"), ev("status", "Calling LLM (some-model) · 51,689 ctx tokens (32%)...")]
            check("while the model works: “Scout is thinking”, and never the model's name or its numbers",
                  ActivityLog(told, agent: "Scout").now == "Scout is thinking" && ActivityLog(told, agent: "Scout").lines.map(\.text) == ["Sent to Scout"])
            told.append(ev("status", "⚡ Calling LLM (some-model) · 51,689 ctx tokens (32%)..."))
            check("…and when its answer begins, “is writing”", ActivityLog(told, agent: "Scout").now == "Scout is writing")
            told += [ev("status", "I'm adding the sheets.", said: true), ev("activity", "Running: mac", "mac"), ev("activity", "Running: mac", "mac"),
                     ev("activity", "Searching: prices", "web_search")]
            let log = ActivityLog(told, agent: "Scout")
            check("its own words and its steps are lines, the same step twice is one", log.lines.map(\.text) == ["Sent to Scout", "I'm adding the sheets.", "Working on your Mac", "Searching: prices"]
                    && log.lines.map(\.times) == [1, 1, 2, 1] && log.steps == 3 && log.now == "Scout is on it" && log.summary == "Worked through 3 steps")
            check("words alone are no step", ActivityLog([ev("status", "I'm on it.", said: true)], agent: "Scout").summary == "No steps recorded")
            check("a long step says how long it has taken", Working.line("Scout is thinking", for: 3) == "Scout is thinking…"
                    && Working.line("Scout is thinking", for: 65) == "Scout is thinking… 1m 5s")
            let ask = AskRequest(kind: .app, agent: "Scout", title: "Let Scout use Notes?", detail: "It can read and work in its windows.",
                                 answers: [.init(id: "no", title: "Not now")], timeout: 1)
            check("a question on the Mac is said by its title, with how it is answered", SpokenLine.question(ask) == "Let Scout use Notes? Click your answer on the Mac.")

            // ── Whose words ──
            let saying = "I renamed the three files in the folder. The first one is now called summary."
            check("Captain's own line coming back through the microphone isn't the person",
                  !BargeIn.person(heard: "i renamed the three files in the folder the first one is now called summary", spoken: saying)
                    && !BargeIn.person(heard: "I renamed the three", spoken: saying) && !BargeIn.person(heard: "", spoken: saying))
            check("one word misheard in it isn't the person either", !BargeIn.person(heard: "i renamed the tree files in the folder", spoken: saying)
                    && !BargeIn.person(heard: "i renamed the three files in the holder the first one", spoken: saying))
            check("a word heard a little differently is still Captain's (renamed, renaming)", !BargeIn.person(heard: "i renaming the three filed", spoken: saying))
            check("two words in a row that aren't in the line are the person",
                  BargeIn.person(heard: "i renamed the three wait open the second", spoken: saying)
                    && BargeIn.person(heard: "not that", spoken: saying))
            check("“stop” alone is the person, in their language too",
                  BargeIn.person(heard: "i renamed the three files stop", spoken: saying) && BargeIn.person(heard: "stani", spoken: saying)
                    && BargeIn.person(heard: "Arrête", spoken: saying))
            check("“stop” that Captain itself is saying isn't the person", !BargeIn.person(heard: "the stop was added to the route", spoken: "The stop was added to the route."))
            check("the person's words are kept without Captain's before them",
                  BargeIn.theirs(heard: "I renamed the three Wait, open the second one", spoken: saying) == "Wait, open the second one"
                    && BargeIn.theirs(heard: "i renamed the three files", spoken: saying) == "",
                  note: BargeIn.theirs(heard: "I renamed the three Wait, open the second one", spoken: saying))
            check("“stop”, “ok stop”, “stop it” mean stop; a sentence with stop in it doesn't",
                  BargeIn.isStop("Stop.") && BargeIn.isStop("ok stop") && BargeIn.isStop("Stop it") && BargeIn.isStop("Prekini")
                    && !BargeIn.isStop("stop the music and play jazz") && !BargeIn.isStop("") && !BargeIn.isStop("wait"))
            check("“don't stop”, “no, don't cancel”, “cancel that invoice”, “dosta dobro” don't mean stop",
                  !BargeIn.isStop("don't stop") && !BargeIn.isStop("No, don't cancel") && !BargeIn.isStop("Cancel that invoice")
                    && !BargeIn.isStop("dosta dobro"))
            check("“stop” over Captain's voice is “stop” even with Captain's own words still coming in after it",
                  BargeIn.stopOver(heard: "i renamed the three stop files in the", spoken: saying) && BargeIn.stopOver(heard: "ok stop", spoken: saying)
                    && !BargeIn.stopOver(heard: "i renamed the three wait open the second", spoken: saying)
                    && !BargeIn.stopOver(heard: "i renamed the three files", spoken: saying))
            let figures = "Saved 50% of report.xlsx at 12:30."
            check("a line with figures in it is read out in words nobody can foretell: more words are needed there",
                  BargeIn.figures(figures) && !BargeIn.figures(saying)
                    && !BargeIn.person(heard: "saved fifty percent of report dot xlsx at twelve thirty", spoken: figures)
                    && BargeIn.person(heard: "saved fifty percent no wait not that one", spoken: figures)
                    && BargeIn.person(heard: "saved fifty stop", spoken: figures))
            check("Captain's voice is listened over only in the language the recognizer listens in",
                  BargeIn.hears(long, locale: "en-US") && !BargeIn.hears(hr, locale: "en-US") && BargeIn.hears(hr, locale: "hr-HR")
                    && !BargeIn.hears("Done.", locale: "en-US"))

            // ── Listening over Captain's voice ──
            let over = OverSpeech()
            check("nothing heard counts before Captain speaks", !over.heard("wait open the second", saying: saying) && !over.ended(.finished) && !over.listening)
            over.began()
            let quiet = over.heard("i renamed the three", saying: saying)
            let spoke = over.heard("i renamed the three wait open", saying: saying)
            check("while Captain speaks, its own words don't stop it and the person's do", over.listening && !quiet && spoke && over.over == saying)
            check("… once: more words don't stop it again", !over.heard("i renamed the three wait open the second", saying: nil)
                    && !over.heard("i renamed the three wait open the second", saying: saying))
            let keeps = !over.ended(.voice) && over.listening
            let theirs = over.done("I renamed the three wait open the second one")
            check("stopped by the person's voice, listening goes on and their words are what is kept",
                  keeps && theirs == "wait open the second one" && !over.listening && over.over == nil, note: theirs)
            over.began()
            _ = over.heard("i renamed the three", saying: saying)
            let dropped = over.ended(.finished)
            check("Captain finished and nobody spoke: listening is dropped and nothing heard is used",
                  dropped && !over.listening && over.done("i renamed the three files in the folder") == "")
            over.began()
            _ = over.heard("not that one", saying: saying)
            over.reset()
            check("dropped by the person (sent, closed): nothing of it is left for the next time", !over.listening && over.over == nil && over.done("not that one") == "")
            over.began()
            check("Esc while nobody spoke drops listening too", over.ended(.esc) && !over.listening)

            // ── When it speaks ──
            check("it speaks when the task was asked by voice, always, or never — as set",
                  SpeakMode.voice.speaks(askedByVoice: true) && !SpeakMode.voice.speaks(askedByVoice: false)
                    && SpeakMode.always.speaks(askedByVoice: false) && !SpeakMode.never.speaks(askedByVoice: true))

            // ── The voice (at volume 0) ──
            let sp = Speaker()
            sp.volume = 0
            sp.locked = { false }
            sp.watchesEsc = false
            var started: [String] = []
            var ends: [Speaker.End] = []
            var kinds: [Speaker.Kind] = []
            sp.onStart = { line, kind in
                started.append(line)
                kinds.append(kind)
            }
            sp.onEnd = { _, why in ends.append(why) }
            var asked = 0
            var deckAnswer: () async throws -> Data = { silence() }
            var streamed: (() -> LineSound)?
            sp.fetch = { _, _ in
                asked += 1
                if let streamed { return streamed() }
                return .file(try await deckAnswer())
            }
            var withDeck = true
            sp.useDeck = { withDeck }
            @MainActor func last() -> String { sp.said.last.map { "\($0.through) \($0.end.rawValue)" } ?? "nothing" }

            sp.say("Saved. Two files changed.")
            let began = await until(3) { !started.isEmpty }
            let wasSpeaking = sp.speaking
            let finished = await until(4) { !sp.speaking }
            check("the deck's sound is played, and the line ends when the sound does",
                  began && wasSpeaking && finished && asked == 1 && started == ["Saved. Two files changed."] && sp.said.last?.through == "deck"
                    && sp.said.last?.end == .finished && ends == [.finished], note: last())

            struct NoVoice: Error {}
            deckAnswer = { throw NoVoice() }
            sp.say("Done.")
            let macBegan = await until(8) { sp.through == "mac" }
            let macDone = await until(12) { !sp.speaking }
            check("the deck has no voice: this Mac's own says the line", macBegan && macDone && sp.said.last?.through == "mac" && sp.said.last?.end == .finished
                    && started.last == "Done.", note: last() + " " + (sp.problem ?? ""))

            deckAnswer = { Data("this is no sound at all, only a page that says something went wrong on the way".utf8) }
            sp.say("Done.")
            let notSound = await until(8) { sp.through == "mac" }
            _ = await until(12) { !sp.speaking }
            check("the deck answers with something that isn't sound: this Mac's own voice says the line", notSound && sp.said.last?.end == .finished, note: last())

            var lateArrived = false
            deckAnswer = {
                try await Task.sleep(nanoseconds: 1_500_000_000)
                lateArrived = true
                return silence(3)
            }
            sp.deckWait = 0.3
            let t0 = Date()
            sp.say("Done.")
            let lateMac = await until(6) { sp.through == "mac" }
            let waited = Date().timeIntervalSince(t0)
            _ = await until(12) { !sp.speaking }
            await HandsProbe.nap(1.6)
            check("the deck is late: this Mac's voice speaks instead, and the late sound is never played",
                  lateMac && waited < 3 && !sp.speaking && sp.said.last?.through == "mac", note: "\(last()) after \(String(format: "%.1f", waited)) s, late \(lateArrived)")
            sp.deckWait = 6

            let longLine = "This is a long line that goes on for quite a while so that there is time to stop it before it comes to its end, and then a little more of it, and more."
            deckAnswer = { silence(8) }
            sp.say(longLine)
            _ = await until(3) { sp.through == "deck" && !started.isEmpty && started.last == longLine }
            if let other = esc(key: 0) { sp.key(other) }
            let afterOther = sp.speaking
            if let ours = esc(marked: true) { sp.key(ours) }
            let afterOurs = sp.speaking
            let stopped = esc().map { sp.key($0) } ?? false
            check("Esc stops the voice at once — the person's Esc, not another key and not a key this app pressed",
                  afterOther && afterOurs && stopped && !sp.speaking && sp.said.last?.end == .esc, note: last())
            check("Esc with nothing being said does nothing", esc().map { !sp.key($0) } ?? false)

            deckAnswer = { throw NoVoice() }
            sp.say(longLine)
            _ = await until(8) { sp.through == "mac" && started.last == longLine }
            await HandsProbe.nap(0.3)
            let escMac = esc().map { sp.key($0) } ?? false
            await HandsProbe.nap(0.4)
            check("… this Mac's own voice too", escMac && !sp.speaking && sp.said.last?.end == .esc && sp.said.last?.through == "mac", note: last())

            deckAnswer = { silence(8) }
            let before = sp.said.count
            sp.say(longLine)
            _ = await until(3) { sp.through == "deck" }
            deckAnswer = { silence(0.3) }
            sp.say("Saved.")
            let second = await until(4) { !sp.speaking }
            check("a new line takes the place of the one being said",
                  second && sp.said.count == before + 2 && sp.said[before].end == .replaced && sp.said[before + 1].line == "Saved."
                    && sp.said[before + 1].end == .finished, note: last())

            deckAnswer = {
                try await Task.sleep(nanoseconds: 500_000_000)
                return silence(2)
            }
            let startsBefore = started.count
            sp.say("Saved.")
            await HandsProbe.nap(0.1)
            sp.stop()
            await HandsProbe.nap(1.0)
            check("stopped while the deck was still making the sound: nothing is played afterwards",
                  !sp.speaking && started.count == startsBefore && sp.said.last?.end == .closed && sp.said.last?.through == "", note: last())

            withDeck = false
            let askedBefore = asked
            sp.say("Done.")
            _ = await until(8) { sp.through == "mac" }
            _ = await until(12) { !sp.speaking }
            check("set to this Mac's voice: the deck isn't asked", asked == askedBefore && sp.said.last?.through == "mac" && sp.said.last?.end == .finished, note: last())

            sp.say("Ovo je rečenica na jeziku za koji ovaj Mac možda nema glas.", language: "zz")
            await HandsProbe.nap(0.2)
            check("no voice on this Mac for the line's language: it says nothing, and says why in the panel",
                  Speaker.macVoice("zz") == nil && !sp.speaking && sp.said.last?.end == .failed && (sp.problem ?? "").contains("no voice"), note: sp.problem ?? "")
            check("this Mac has a voice for its own language", Speaker.macVoice(nil) != nil && Speaker.macVoice("en") != nil)
            withDeck = true

            // A question on the Mac.
            deckAnswer = { silence(6) }
            var questions = false
            sp.speaksQuestions = { questions }
            let saidBefore = sp.said.count
            sp.question(ask)
            await HandsProbe.nap(0.3)
            let silent = !sp.speaking && sp.said.count == saidBefore
            questions = true
            sp.question(ask)
            let askedAloud = await until(3) { sp.through == "deck" && sp.line == SpokenLine.question(ask) }
            sp.questionOver()
            check("a question on the Mac is said only when questions are said, and stops when it is answered",
                  silent && askedAloud && !sp.speaking && sp.said.last?.end == .closed, note: last())
            deckAnswer = { silence(6) }
            sp.question(ask)
            _ = await until(3) { sp.through == "deck" }
            sp.say("Saved.")
            _ = await until(3) { sp.line == "Saved." && sp.through == "deck" }
            sp.questionOver()
            let kept = sp.speaking
            sp.stop()
            check("… and a line said since then isn't cut by that answer", kept)

            // The microphone is the person's; a sound that never reports its end.
            var mic = true
            sp.micOn = { mic }
            let saidMic = sp.said.count
            sp.say("Saved.")
            await HandsProbe.nap(0.3)
            check("Captain doesn't talk while the person's microphone is on", !sp.speaking && sp.said.count == saidMic)
            mic = false
            deckAnswer = { silence(3) }
            sp.slack = -2.5
            sp.say("Saved.")
            let cut = await until(2) { sp.said.count == saidMic + 1 && !sp.speaking }
            check("a line whose sound doesn't report its end in time is ended anyway", cut && sp.said.last?.end == .failed, note: last())
            sp.slack = 4
            deckAnswer = { silence(0.2) }
            kinds = []
            sp.say("Saved.", kind: .sample)
            _ = await until(3) { !sp.speaking && kinds.count == 1 }
            questions = true
            sp.question(ask)
            _ = await until(3) { !sp.speaking && kinds.count == 2 }
            check("what begins to sound says what it is: the end of a run, a question, the sample in Settings",
                  kinds == [.sample, .question] && Speaker.Kind.status != .question)

            var isLocked = true
            sp.locked = { isLocked }
            let saidLocked = sp.said.count
            sp.say("Saved.")
            sp.question(ask)
            await HandsProbe.nap(0.3)
            check("nothing is said aloud while the Mac is locked", !sp.speaking && sp.said.count == saidLocked)
            isLocked = false

            // ── The deck's voice while it is being made ──
            questions = false
            final class Tally: @unchecked Sendable { var sent = 0; var gone = 0 }
            let tally = Tally()
            streamed = { streamedSilence(pieces: 8, gap: 0.15, sent: { tally.sent = $0 }) }
            var startsNow = started.count
            var t1 = Date()
            sp.say("Saved. Two files changed.")
            let early = await until(3) { started.count == startsNow + 1 }
            let sentThen = tally.sent
            let streamDone = await until(6) { !sp.speaking }
            let lasted = Date().timeIntervalSince(t1)
            check("streamed sound: the voice begins while the line is still being made, and ends when all of it was played",
                  early && sentThen < 5 && streamDone && tally.sent == 8 && sp.said.last?.through == "deck" && sp.said.last?.end == .finished
                    && lasted > 1.0, note: "\(last()), began after \(sentThen) of 8 pieces, lasted \(String(format: "%.2f", lasted)) s")

            streamed = { streamedSilence(pieces: 6, each: 0.2, odd: true) }
            t1 = Date()
            sp.say("Saved.")
            _ = await until(4) { !sp.speaking }
            let quick = Date().timeIntervalSince(t1)
            check("streamed sound that comes all at once, cut mid-sample, is played for as long as it lasts",
                  sp.said.last?.end == .finished && sp.said.last?.through == "deck" && quick > 1.0 && quick < 2.6, note: "\(last()) \(String(format: "%.2f", quick)) s")

            streamed = { streamedSilence(pieces: 1, each: 0.04) }
            sp.say("Ok.")
            let tiny = await until(3) { !sp.speaking }
            check("streamed sound shorter than what is gathered first is played too", tiny && sp.said.last?.through == "deck" && sp.said.last?.end == .finished, note: last())

            streamed = { streamedSilence(pieces: 3, gap: 0.6) }
            sp.say("Saved.")
            let gaps = await until(5) { !sp.speaking }
            check("a piece that comes late is waited for, not taken for the end", gaps && sp.said.last?.end == .finished, note: last())

            tally.gone = 0
            streamed = { streamedSilence(pieces: 60, gap: 0.1, sent: { tally.sent = $0 }, gone: { tally.gone += 1 }) }
            startsNow = started.count
            sp.say(longLine)
            _ = await until(3) { started.count == startsNow + 1 }
            let escStream = esc().map { sp.key($0) } ?? false
            await HandsProbe.nap(0.3)
            let sentAtStop = tally.sent
            await HandsProbe.nap(0.5)
            check("Esc stops streamed sound at once, and the deck is let go of: no more of it is made",
                  escStream && !sp.speaking && sp.said.last?.end == .esc && tally.gone == 1 && tally.sent == sentAtStop && sentAtStop < 60,
                  note: "\(last()), \(tally.sent) sent, gone \(tally.gone)")

            streamed = { streamedSilence(pieces: 3, fails: true) }
            sp.say("Saved.")
            _ = await until(4) { !sp.speaking }
            check("streamed sound that breaks off: what came is played, the line isn't said again in another voice",
                  sp.said.last?.through == "deck" && sp.said.last?.end == .failed, note: last())

            streamed = { streamedSilence(pieces: 0, fails: true) }
            sp.say("Done.")
            let noneMac = await until(8) { sp.through == "mac" }
            _ = await until(12) { !sp.speaking }
            check("streamed sound that breaks off before it began: this Mac's own voice says the line", noneMac && sp.said.last?.end == .finished, note: last())

            sp.deckWait = 0.3
            tally.gone = 0
            streamed = { .pcm(rate: 24_000, pieces: AsyncThrowingStream { c in c.onTermination = { _ in tally.gone += 1 } }) }
            sp.say("Done.")
            let neverMac = await until(6) { sp.through == "mac" }
            _ = await until(12) { !sp.speaking }
            check("a stream that opens and sends nothing: this Mac's own voice after the wait, and the deck is let go of",
                  neverMac && tally.gone == 1 && sp.said.last?.end == .finished, note: last())
            sp.deckWait = 6

            // ── What the agent is doing, said while it works ──
            check("what the agent does is said short, as plain words; nothing but code or signs isn't said",
                  SpokenLine.step("**Opening** `Numbers` now") == "Opening Numbers now" && SpokenLine.step("```\nx\n```") == nil
                    && SpokenLine.step("— … 1.") == nil && (SpokenLine.step(long) ?? "").count <= 81)
            streamed = { streamedSilence(pieces: 8) }
            sp.newRun()
            kinds = []
            var mark = sp.said.count
            sp.step("Opening Numbers.")
            _ = await until(2) { sp.through == "deck" }
            sp.step("Reading the first sheet.")
            sp.step("Adding the totals.")
            let first1 = sp.line
            let bothSaid = await until(6) { sp.said.count == mark + 2 && !sp.speaking }
            check("a note never cuts in: it waits for the line being said, and of several only the newest is said",
                  first1 == "Opening Numbers." && bothSaid && sp.said.suffix(2).map(\.line) == ["Opening Numbers.", "Adding the totals."]
                    && sp.said.suffix(2).allSatisfy { $0.end == .finished } && kinds == [.step, .step], note: sp.said.suffix(2).map(\.line).joined(separator: " | "))

            mark = sp.said.count
            sp.step("Saving the file.")
            _ = await until(2) { sp.through == "deck" }
            sp.step("Closing Numbers.")
            sp.say("Saved. Two files changed.")
            _ = await until(6) { !sp.speaking }
            await HandsProbe.nap(0.3)
            check("how the task ended is said at once, in place of a note, and no older note comes after it",
                  sp.said.count == mark + 2 && sp.said[mark].end == .replaced && sp.said[mark + 1].line == "Saved. Two files changed."
                    && sp.said[mark + 1].end == .finished && !sp.speaking, note: sp.said.suffix(2).map(\.line).joined(separator: " | "))

            sp.newRun()
            mark = sp.said.count
            sp.step("Opening Numbers.")
            _ = await until(2) { sp.through == "deck" }
            sp.step("Reading the first sheet.")
            _ = esc().map { sp.key($0) }
            sp.step("Adding the totals.")
            await HandsProbe.nap(0.4)
            let quietNow = !sp.speaking && sp.said.count == mark + 1 && sp.hushed
            sp.say("Saved.")
            _ = await until(4) { !sp.speaking }
            let endSaid = sp.said.count == mark + 2 && sp.said.last?.line == "Saved." && sp.said.last?.end == .finished
            sp.newRun()
            sp.step("Opening Mail.")
            _ = await until(4) { !sp.speaking }
            check("Esc quiets the notes for the rest of the task; its end is still said, and the next task's notes are",
                  quietNow && endSaid && sp.said.last?.line == "Opening Mail." && sp.said.last?.end == .finished, note: sp.said.suffix(3).map(\.line).joined(separator: " | "))

            mic = true
            mark = sp.said.count
            sp.step("Opening Mail.")
            await HandsProbe.nap(0.2)
            mic = false
            isLocked = true
            sp.step("Reading Mail.")
            await HandsProbe.nap(0.2)
            isLocked = false
            check("no note is said into the person's microphone, nor on a locked Mac", sp.said.count == mark && !sp.speaking)

            let marks = try? JSONDecoder().decode([RunEvent].self, from: Data("""
                [{"kind":"status","text":"Sent to Scout"},{"kind":"status","text":"Opening Numbers.","narration":true}]
                """.utf8))
            check("the agent's own words are told from the deck's status lines", marks?.map { $0.narration == true } == [false, true])
            streamed = nil

            // ── The person's words ──
            await listening(deck: deckClient(args), hears: args.contains("--hears")) { name, ok, note in
                check(name, ok, note: note)
            }

            let fading = Speaker()
            fading.volume = 0
            fading.locked = { false }
            fading.watchesEsc = false
            fading.useDeck = { true }
            fading.fetch = { _, _ in streamedSilence(pieces: 20) }
            let unheard = fading.dyingAway
            fading.say("Saved.")
            _ = await until(3) { !fading.through.isEmpty }
            fading.stop()
            let fresh = fading.dyingAway
            await HandsProbe.nap(0.4)
            check("Captain knows how long its voice may hang in the room", unheard == 0 && fresh > 0.2 && fading.dyingAway == 0)

            // ── A real deck's voice (checks/voice_check.py) ──
            if let deck = deckClient(args) {
                let real = Speaker()
                real.volume = 0
                real.locked = { false }
                real.watchesEsc = false
                real.fetch = { t, lang in try await deck.speak(t, language: lang, voice: "") }
                let info = try? await deck.voiceInfo()
                let expect = HandsProbe.arg(args, "--expect") ?? "deck"
                check("the deck says whether this Mac's owner has a voice there", info != nil && info?.connected == (expect == "deck") && !(info?.voices.isEmpty ?? true),
                      note: "connected \(String(describing: info?.connected))")
                var realStart: Date?
                real.onStart = { _, _ in realStart = Date() }
                let t2 = Date()
                real.say("Saved. Two files changed.")
                _ = await until(10) { !real.through.isEmpty }
                _ = await until(15) { !real.speaking }
                let whole = real.said.last
                if let slow = HandsProbe.arg(args, "--made-in").flatMap(Double.init) {
                    let wait = realStart?.timeIntervalSince(t2) ?? 99
                    check("the deck's voice begins well before the line is made", wait < slow * 0.6, note: "\(String(format: "%.2f", wait)) s of \(slow)")
                    // Stopped mid-line: the deck hears of it (voice_check.py looks).
                    real.say("This one is stopped.")
                    _ = await until(5) { real.through == "deck" }
                    real.stop()
                }
                check(expect == "deck" ? "the line is said in the deck's voice" : "a deck with no voice: the line is said in this Mac's own",
                      whole?.through == expect && whole?.end == .finished,
                      note: whole.map { "\($0.through) \($0.end.rawValue)" } ?? "nothing")
            }

            let failed = checks.filter { ($0["ok"] as? Bool) != true }.compactMap { $0["check"] as? String }
            print(Probe.json(["ok": failed.isEmpty, "passed": checks.count - failed.count, "failed": failed, "checks": checks]))
            fflush(stdout)
            if !failed.isEmpty { exit(1) }
        }
    }
}
