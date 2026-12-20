import AppKit
import CoreGraphics

// Live view: while an agent's run is working a window, a picture of that window goes to Flight Deck every
// so often, over the socket this Mac already holds. There the agent's own model describes each one, apart
// from the agent's turn, and the last few descriptions are what the agent reads to choose its next move
// in a window that doesn't wait for it (a game).
//
// Off unless the person switches it on (Settings › Live view). Only the window an agent is working now is
// pictured, only while its run lasts, never while the person is using the window themself, the screen is
// locked or the agent is stopped. Nothing is saved here: a picture is sent and dropped.
//
// The deck answers each picture ("frame_ok") when it has been taken in. With "as fast as they are described"
// the next is taken then; with a pace, one goes every so often, as long as no more than a few are still
// being described. A picture in which nothing changed goes as a word, with no picture.
//
// When the agent doesn't read the descriptions, the deck stops making them: it holds the newest picture and
// answers "idle" (a moment late, so "as fast as they are described" slows down by itself). The agent's next
// read describes that picture and wakes the view.

@MainActor
final class LiveView {
    /// How often a picture goes, in seconds (0: the next as soon as the last was taken in), and how many
    /// descriptions the deck keeps.
    nonisolated static let paces: [Double] = [0, 0.5, 1, 2, 5]
    nonisolated static let keeps = [5, 10, 20]
    /// The picture's longer side: enough to tell what is where. (Exact places are read off a shot.)
    static let side: CGFloat = 960
    static let quality = 0.6
    /// Pictures the deck hasn't answered for yet, at most.
    static let waitingMost = 3
    /// A picture the deck never answered for is counted as lost after this long.
    static let answerWait = 20.0
    /// Two pictures are the same when no more than this share of their blocks differ.
    nonisolated static let sameShare = 0.002

    struct Target {
        let slug: String
        let pid: pid_t
        let win: AXUIElement
        let app: String
    }

    /// Which window to picture now (nil: none), and how a message goes out: the link's to say.
    var target: () -> Target? = { nil }
    var send: ([String: Any]) -> Bool = { _ in false }
    var wanted: () -> Bool = { false }
    /// The person's choices (Settings): the pace, and how many descriptions the deck keeps.
    var pace: () -> Double = { Prefs.shared.liveEvery }
    var keep: () -> Int = { Prefs.shared.liveKeep }
    /// A line for Settings: what is going out.
    var say: (String) -> Void = { _ in }
    /// Where it stands, for the panel that follows the run (nil: nothing is going out).
    var shows: (Progress?) -> Void = { _ in }

    /// The last picture that went, and what became of it.
    struct Progress: Equatable {
        /// Pictures sent this run, the last one's time, and when the deck said it was described (nil: not yet).
        var pictures = 0
        var sentAt: Date?
        var doneAt: Date?
        /// Why the deck let the last picture go without describing it ("busy").
        var letGo: String?
        /// How long the one before took, while this one is still out.
        var tookBefore: Double?
        /// The last look at the window in which nothing had changed (later than the last picture).
        var sameAt: Date?
        /// Why the deck ended the live view for this run.
        var off: String?

        static func ago(_ s: Double) -> String {
            let s = max(0, s)
            if s < 10 { return String(format: "%.1f s", s) }
            if s < 60 { return "\(Int(s)) s" }
            return "\(Int(s) / 60) min \(Int(s) % 60) s"
        }

        func words(now: Date) -> String {
            if let off { return "Live view. " + LiveView.offWords(off) }
            guard let sentAt else { return "Live view: taking the first picture…" }
            var out = "Live view: picture \(pictures) sent \(Self.ago(now.timeIntervalSince(sentAt))) ago"
            if let doneAt {
                let took = Self.ago(doneAt.timeIntervalSince(sentAt))
                out += letGo == "idle" ? ", held, not described: the agent isn't reading the live view (it wakes when it does)"
                    : letGo != nil ? ", not described (the deck was still on earlier ones)"
                    : ", described \(Self.ago(now.timeIntervalSince(doneAt))) ago · took \(took)"
            } else {
                out += ", being described…" + (tookBefore.map { " · the one before took \(Self.ago($0))" } ?? "")
            }
            if let sameAt, sameAt > sentAt {
                out += " · nothing changed since (looked \(Self.ago(now.timeIntervalSince(sameAt))) ago)"
            }
            return out
        }
    }

    private var progress = Progress()
    /// The number of the last picture that went (a word that nothing changed has a number too).
    private var pictureSeq = 0

    private var loop: Task<Void, Never>?
    private var seq = 0
    private var waiting: [Int: (at: Date, slug: String)] = [:]
    private var last: Middle.Dots?
    private var lastOf = ""
    /// Agents whose run the deck ended the live view for (the privacy gate, no model that sees pictures).
    private var offFor: [String: String] = [:]
    private var sent = 0
    private var took: [Double] = []

    /// Something that decides whether pictures go has changed (the switch, the deck, what is being worked).
    func poke() {
        guard loop == nil, wanted() else {
            if !wanted() { say("") }
            return
        }
        progress = Progress(pictures: sent)
        shows(progress)
        loop = Task { [weak self] in
            await self?.run()
            self?.loop = nil
            self?.say("")
            self?.shows(nil)
        }
    }

    /// The deck's answer for one picture.
    func heard(_ msg: [String: Any]) {
        guard let n = (msg["seq"] as? NSNumber)?.intValue, let was = waiting.removeValue(forKey: n) else { return }
        if let off = msg["off"] as? String, !off.isEmpty {
            offFor[was.slug] = off
            progress.off = off
        }
        if let ms = (msg["ms"] as? NSNumber)?.doubleValue {
            took.append(ms / 1000)
            if took.count > 8 { took.removeFirst() }
        }
        if n == pictureSeq, progress.sentAt != nil {
            // The last picture's answer: described (or let go) now, the time counted here, sending included.
            progress.doneAt = Date()
            progress.letGo = (msg["kept"] as? Bool) == false ? (msg["why"] as? String ?? "let go") : nil
        }
        if loop != nil { shows(progress) }
        tell(was.slug)
    }

    /// That agent's run is over: the next one starts afresh.
    func runOver(_ slug: String?) {
        if let slug { offFor[slug] = nil } else { offFor.removeAll() }
        last = nil
        lastOf = ""
        sent = 0
        progress = Progress()
        if loop != nil { shows(progress) }
    }

    nonisolated static func offWords(_ why: String) -> String {
        switch why {
        case "privacy": return "Off for this run: your privacy gate is on, so nothing a window shows is sent to a model on the side."
        case "no_pictures": return "Off for this run: no model of this agent sees pictures."
        case "no_agent": return "Off for this run: the agent isn't up."
        default: return "Off for this run: its pictures couldn't be described."
        }
    }

    private func tell(_ slug: String) {
        if let off = offFor[slug] { say(Self.offWords(off)); return }
        let typical = took.sorted().dropFirst(took.count / 2).first
        say("Sending: \(sent) " + (sent == 1 ? "picture" : "pictures") + " this run"
            + (typical.map { String(format: ", each described in about %.1f s", $0) } ?? "") + ".")
    }

    private func run() async {
        while !Task.isCancelled, wanted() {
            let pace = self.pace()
            let began = Date()
            waiting = waiting.filter { began.timeIntervalSince($0.value.at) < Self.answerWait }
            if let t = target(), offFor[t.slug] == nil, ScreenImage.allowed,
               waiting.count < (pace <= 0 ? 1 : Self.waitingMost) {
                await shoot(t, pace: pace)
            }
            if pace <= 0 {
                // The next as soon as this one was taken in (and never more than ten a second).
                while !waiting.isEmpty, wanted(), Date().timeIntervalSince(began) < Self.answerWait { await HandsCLI.nap(0.04) }
                await HandsCLI.nap(0.1)
            } else {
                await HandsCLI.nap(max(0.05, pace - Date().timeIntervalSince(began)))
            }
        }
    }

    /// Whether two pictures of one size count as the same picture.
    nonisolated static func same(_ a: Middle.Dots?, _ b: Middle.Dots) -> Bool {
        guard let a, let d = PictureChange.differ(a, b) else { return false }
        return Double(d.count) <= Double(d.on.count) * sameShare
    }

    /// One message for the deck: a picture, or the word that nothing changed.
    nonisolated static func frame(seq: Int, slug: String, app: String, window: String, pace: Double, keep: Int, jpeg: Data?) -> [String: Any] {
        var out: [String: Any] = ["type": "frame", "seq": seq, "agent": slug, "app": String(app.prefix(60)),
                                  "window": String(window.prefix(120)), "every": pace,
                                  "keep": keeps.contains(keep) ? keep : 10]
        if let jpeg {
            out["image"] = jpeg.base64EncodedString()
            out["image_type"] = "image/jpeg"
        } else {
            out["same"] = true
        }
        return out
    }

    private func shoot(_ t: Target, pace: Double) async {
        guard let frame = AX.frame(t.win), frame.width > 40, frame.height > 40 else { return }
        let title = AX.string(t.win, kAXTitleAttribute) ?? ""
        let got = await ScreenImage.captureExact(pid: t.pid, frame: frame, title: title, maxSide: Self.side)
        // Still the window to picture? (The run may have ended, or the person taken the window, meanwhile.)
        guard let image = got.image, let now = target(), now.slug == t.slug, CFEqual(now.win, t.win) else { return }
        let dots = Middle.dots(image, part: CGRect(x: 0, y: 0, width: image.width, height: image.height), by: max(1, image.width / 480))
        let of = "\(t.slug)|\(t.pid)|\(title)"
        let unchanged = of == lastOf && dots.map { Self.same(last, $0) } == true
        var jpeg: Data?
        if !unchanged {
            guard let data = ScreenImage.jpeg(image, quality: Self.quality) else { return }
            jpeg = data
        }
        seq += 1
        guard send(Self.frame(seq: seq, slug: t.slug, app: t.app, window: title, pace: pace, keep: keep(), jpeg: jpeg)) else { return }
        let at = Date()
        waiting[seq] = (at, t.slug)
        if !unchanged {
            last = dots
            lastOf = of
            sent += 1
            if let s = progress.sentAt, let d = progress.doneAt, progress.letGo == nil { progress.tookBefore = d.timeIntervalSince(s) }
            pictureSeq = seq
            progress.pictures = sent
            progress.sentAt = at
            progress.doneAt = nil
            progress.letGo = nil
            progress.sameAt = nil
        } else {
            progress.sameAt = at
        }
        shows(progress)
        tell(t.slug)
    }

    /// How a frame is made and when two pictures are one, checked without a window or a deck.
    nonisolated static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func page(_ mark: CGRect?) -> Middle.Dots {
            var d = Middle.Dots(w: 96, h: 64, px: [UInt8](repeating: 240, count: 96 * 64 * 4))
            if let mark {
                for y in Int(mark.minY)..<Int(mark.maxY) {
                    for x in Int(mark.minX)..<Int(mark.maxX) {
                        let i = (y * d.w + x) * 4
                        d.px[i] = 20; d.px[i + 1] = 20; d.px[i + 2] = 20
                    }
                }
            }
            return d
        }
        let blank = page(nil), marked = page(CGRect(x: 30, y: 20, width: 12, height: 12))
        add("two pictures with nothing changed are the same", same(blank, page(nil)))
        add("…a thing that moved makes them two", !same(blank, marked) && !same(marked, page(CGRect(x: 60, y: 20, width: 12, height: 12))))
        add("…and the first picture is never the same as nothing", !same(nil, blank))
        let with = frame(seq: 4, slug: "scout", app: "Board", window: "Level 1", pace: 0, keep: 20, jpeg: Data([0xFF, 0xD8, 0xFF, 0xD9]))
        add("a picture goes with its number, its agent, its window, the pace and how many are kept",
            (with["type"] as? String) == "frame" && (with["seq"] as? Int) == 4 && (with["agent"] as? String) == "scout"
            && (with["window"] as? String) == "Level 1" && (with["every"] as? Double) == 0 && (with["keep"] as? Int) == 20
            && (with["image"] as? String) == "/9j/2Q==" && (with["image_type"] as? String) == "image/jpeg" && with["same"] == nil)
        let without = frame(seq: 5, slug: "scout", app: "Board", window: "Level 1", pace: 1, keep: 7, jpeg: nil)
        add("a picture in which nothing changed goes as a word, with no picture", (without["same"] as? Bool) == true && without["image"] == nil)
        add("…and a number of kept ones that isn't a choice is the usual one", (without["keep"] as? Int) == 10)
        add("every pace and size on offer is one the deck knows", paces.contains(0) && paces.allSatisfy { $0 >= 0 && $0 <= 60 } && keeps == [5, 10, 20])
        add("what ended it is said in words", ["privacy", "no_pictures", "no_agent", "failed"].allSatisfy { offWords($0).hasPrefix("Off for this run") })
        // The line in the panel: when the last picture went, when it was described, how long that took.
        let t0 = Date(timeIntervalSince1970: 1_000)
        var p = Progress()
        add("before the first picture the panel says one is being taken", p.words(now: t0) == "Live view: taking the first picture…")
        p.pictures = 3; p.sentAt = t0; p.tookBefore = 1.25
        add("a picture that is out says when it went, and how long the one before took",
            p.words(now: t0.addingTimeInterval(0.8)) == "Live view: picture 3 sent 0.8 s ago, being described… · the one before took 1.2 s"
            || p.words(now: t0.addingTimeInterval(0.8)) == "Live view: picture 3 sent 0.8 s ago, being described… · the one before took 1.3 s",
            note: p.words(now: t0.addingTimeInterval(0.8)))
        p.doneAt = t0.addingTimeInterval(1.5)
        add("a described one says when it went, when it was described and how long that took",
            p.words(now: t0.addingTimeInterval(4)) == "Live view: picture 3 sent 4.0 s ago, described 2.5 s ago · took 1.5 s",
            note: p.words(now: t0.addingTimeInterval(4)))
        p.sameAt = t0.addingTimeInterval(14)
        add("…and that nothing has changed since, when the window was looked at again",
            p.words(now: t0.addingTimeInterval(15)) == "Live view: picture 3 sent 15 s ago, described 13 s ago · took 1.5 s · nothing changed since (looked 1.0 s ago)",
            note: p.words(now: t0.addingTimeInterval(15)))
        p.sameAt = nil; p.letGo = "busy"
        add("one the deck let go says so", p.words(now: t0.addingTimeInterval(2)).hasSuffix("not described (the deck was still on earlier ones)"))
        p.letGo = "idle"
        add("…and one that is held while the agent doesn't read says that, and that it wakes",
            p.words(now: t0.addingTimeInterval(2)).hasSuffix("held, not described: the agent isn't reading the live view (it wakes when it does)"))
        p.off = "privacy"
        add("…and one that was ended says why", p.words(now: t0).hasPrefix("Live view. Off for this run: your privacy gate is on"))
        add("a long time is said in minutes", Progress.ago(75) == "1 min 15 s" && Progress.ago(-1) == "0.0 s")
        return out
    }
}
