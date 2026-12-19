import AppKit
import ApplicationServices

// The wheel and the pinch: what a hand does to scroll and to zoom where the pointer is.
//
// scroll with dir and pages moves a scroll bar, which only what has one answers to. A canvas, a map, a
// timeline, a 3D view, a game scroll and zoom under the pointer and have no bar: for them the wheel is turned
// at a point, and a pinch is made there. Both are real events, as a mouse and a trackpad send them, so the
// pointer goes to the point first (seen travelling, like a click) and everything that stops a click stops
// these too: the person using the window, something lying over the point, a stopped agent.
//
// What an app makes of a wheel or a pinch is its own business; the answer says what changed in the picture.

enum Wheel {
    /// The most notches in one step: more is asked for again, after a look at what the first did.
    static let most = 50
    static let usual = 3

    /// How many notches: what was asked, a whole number from 1 to *most*; 3 when nothing was.
    static func notches(_ v: Any?) -> Int {
        guard let n = (v as? NSNumber)?.doubleValue, n.isFinite else { return usual }
        return min(max(Int(n.rounded()), 1), most)
    }

    /// One notch that way, for the wheel: up shows what is above (as on a page), left what is to the left.
    static func turn(_ dir: String) -> (dx: Int32, dy: Int32)? {
        switch dir {
        case "up": return (0, 1)
        case "down": return (0, -1)
        case "left": return (1, 0)
        case "right": return (-1, 0)
        default: return nil
        }
    }

    /// How a zoom is made. An app listens for one or the other, and which it is can't be told from outside.
    enum Way: Equatable {
        /// Two fingers on a trackpad.
        case pinch
        /// The wheel, with these keys held (none: the wheel alone, as a map or a 3D view takes it).
        case wheel(keys: String)

        var flags: CGEventFlags {
            guard case .wheel(let keys) = self else { return [] }
            switch keys {
            case "cmd": return .maskCommand
            case "ctrl": return .maskControl
            case "alt": return .maskAlternate
            case "shift": return .maskShift
            default: return []
            }
        }

        var words: String {
            switch self {
            case .pinch: return "a pinch"
            case .wheel(let keys): return keys.isEmpty ? "the wheel" : "the wheel with \(Self.names[keys] ?? keys) held"
            }
        }

        static let names = ["cmd": "⌘", "ctrl": "⌃", "alt": "⌥", "shift": "⇧"]
    }

    /// how="pinch" (also when nothing is said), "wheel", "cmd+wheel", "ctrl+wheel", "alt+wheel", "shift+wheel".
    static func way(_ v: Any?) -> Way? {
        guard let raw = v as? String else { return v == nil ? .pinch : nil }
        let s = raw.lowercased().replacingOccurrences(of: " ", with: "").replacingOccurrences(of: "-", with: "+")
        switch s {
        case "", "pinch", "trackpad", "gesture": return .pinch
        case "wheel", "scroll", "mouse": return .wheel(keys: "")
        default:
            let parts = s.split(separator: "+").map(String.init)
            guard parts.count == 2, ["wheel", "scroll"].contains(parts[1]) else { return nil }
            let key = ["cmd": "cmd", "command": "cmd", "⌘": "cmd", "ctrl": "ctrl", "control": "ctrl", "⌃": "ctrl",
                       "alt": "alt", "option": "alt", "opt": "alt", "⌥": "alt", "shift": "shift", "⇧": "shift"][parts[0]]
            return key.map { .wheel(keys: $0) }
        }
    }

    /// dir="in" makes what is shown bigger, "out" smaller.
    static func into(_ v: Any?) -> Bool? {
        switch (v as? String)?.lowercased() {
        case "in", "closer", "bigger", "+": return true
        case "out", "away", "smaller", "-": return false
        default: return nil
        }
    }

    /// A pinch of *notches* steps, as the moments it is made of: each step a fifth bigger (or smaller), in four
    /// small moves, between a beginning and an end that move nothing.
    static func pinch(notches: Int, into: Bool) -> [(by: Double, phase: Int64)] {
        let one = into ? 0.05 : -0.05
        return [(0, 1)] + Array(repeating: (one, 2), count: notches * 4) + [(0, 4)]
    }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        // (Each comparison on a line of its own: a long row of them takes the compiler minutes to type.)
        func turned(_ dir: String, _ dx: Int32, _ dy: Int32) -> Bool {
            guard let t = turn(dir) else { return false }
            return t.dx == dx && t.dy == dy
        }
        var ok = turned("up", 0, 1)
        ok = ok && turned("down", 0, -1)
        ok = ok && turned("left", 1, 0)
        ok = ok && turned("right", -1, 0)
        ok = ok && turn("top") == nil
        ok = ok && turn("in") == nil
        add("the wheel is turned a notch at a time, the way that was asked", ok)

        let counts: [Int] = [notches(nil), notches(1), notches(7.4), notches(0), notches(-4), notches(900), notches("many"), notches(Double.nan)]
        add("…three notches when no number is given, and never more than the most in one step",
            counts == [3, 1, 7, 1, 1, most, 3, 3], note: "\(counts)")

        let ways: [Way?] = [way(nil), way("pinch"), way("wheel"), way("cmd+wheel"), way("Command + Wheel"), way("ctrl-scroll"),
                            way("option+wheel"), way("sideways"), way(3), way("cmd+shift+wheel")]
        let wanted: [Way?] = [.pinch, .pinch, .wheel(keys: ""), .wheel(keys: "cmd"), .wheel(keys: "cmd"), .wheel(keys: "ctrl"),
                              .wheel(keys: "alt"), nil, nil, nil]
        add("a zoom is a pinch unless the wheel is asked for, with or without a key held", ways == wanted, note: "\(ways)")

        let cmd = Way.wheel(keys: "cmd"), bare = Way.wheel(keys: ""), alt = Way.wheel(keys: "alt")
        ok = cmd.flags == CGEventFlags.maskCommand
        ok = ok && bare.flags.isEmpty
        ok = ok && Way.pinch.flags.isEmpty
        ok = ok && alt.words == "the wheel with ⌥ held"
        ok = ok && bare.words == "the wheel"
        add("…and the keys held go with the wheel", ok)

        let p = pinch(notches: 2, into: false)
        ok = p.count == 10
        ok = ok && p[0].by == 0 && p[0].phase == 1
        ok = ok && p[9].by == 0 && p[9].phase == 4
        ok = ok && p[1..<9].allSatisfy { $0.by == -0.05 && $0.phase == 2 }
        let total: Double = pinch(notches: 3, into: true).map(\.by).reduce(0, +)
        ok = ok && abs(total - 0.6) < 1e-9
        add("a pinch begins, goes on in small moves and ends", ok, note: "\(total)")

        let said: [Bool?] = [into("in"), into("OUT"), into("up"), into(nil)]
        add("in and out are said plainly", said == [true, false, nil, nil])
        return out
    }
}

extension HandsSession {
    /// Where in the window a wheel or a pinch is made: at=[x, y] in its last picture, or (a zoom may leave it
    /// out) the middle of the window. With the window read, when it can be: what changed is told from pictures.
    private func wheelPlace(_ req: [String: Any], middleWillDo: Bool) async throws
        -> (t: Target, win: AXUIElement, p: CGPoint, frame: CGRect, read: Read?, named: String) {
        guard allowPointer else {
            throw Fail("needs_pointer", "The wheel and a pinch are made with the pointer, and the pointer isn't allowed here.")
        }
        let t = try targetApp(req)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        guard onScreen(t, win), let frame = AX.frame(win) else { throw Fail("needs_window", "The window isn't on screen: show it first.") }
        var p = CGPoint(x: frame.width / 2, y: frame.height / 2)
        var named = "the middle of the window"
        if req["at"] != nil {
            p = try picturePlace(t, win, at: req["at"], of: req["of"]).p
            let at = Self.pair(req["at"]) ?? .zero
            named = "the point (\(Int(at.x)), \(Int(at.y)))"
        } else if !middleWillDo {
            throw Fail("bad_request", "Say where: at=[x, y], a point in the last picture of the window.")
        }
        let read = ScreenImage.allowed ? try? await readWindow(t, win, patience: 2.5) : nil
        return (t, win, p, read?.frame ?? frame, read, named)
    }

    /// The wheel or a pinch at a point of the window: the pointer goes there as for a click, *send* is done,
    /// and the answer says what changed in the picture.
    private func atPoint(_ place: (t: Target, win: AXUIElement, p: CGPoint, frame: CGRect, read: Read?, named: String), verb: String,
                         say: String, log: String, _ send: @escaping @MainActor (CGPoint) async -> Void) async throws -> [String: Any] {
        let (t, win, p, frame, read, named) = place
        let pt = CGPoint(x: frame.minX + p.x, y: frame.minY + p.y)
        return try await withEffects(t, window: win, most: 0.8, picture: read, aim: p) {
            try await self.pointerClick(t, win, at: pt, what: named, verb: verb, doing: send) { hit in
                guard let own = self.windowOf(hit), !self.layered(hit) else { return false }
                return CFEqual(own, win)
            }
            return Done(say: say, way: "pointer", log: log)
        }
    }

    /// scroll at=[x, y] dir=up|down|left|right notches=n: the wheel, turned at that point.
    func wheelAt(_ req: [String: Any]) async throws -> [String: Any] {
        let dir = (req["dir"] as? String)?.lowercased() ?? "down"
        guard let turn = Wheel.turn(dir) else {
            throw Fail("bad_request", "With a point the wheel is turned there: dir can be up, down, left or right (top and bottom go without a point).")
        }
        let n = Wheel.notches(req["notches"] ?? req["pages"])
        let place = try await wheelPlace(req, middleWillDo: false)
        let what = "Turned the wheel \(n) notch\(n == 1 ? "" : "es") \(dir) at \(place.named)."
        return try await atPoint(place, verb: "scrolled", say: what, log: "Turned the wheel \(n) notch\(n == 1 ? "" : "es") \(dir) at a point of the window.") { pt in
            for _ in 0..<n {
                Synth.wheel(dy: turn.dy, dx: turn.dx, at: pt)
                await HandsCLI.nap(0.018)
            }
        }
    }

    /// zoom dir=in|out at=[x, y] notches=n how=pinch|wheel|cmd+wheel…: what is shown there gets bigger or smaller.
    func zoom(_ req: [String: Any]) async throws -> [String: Any] {
        guard let into = Wheel.into(req["dir"]) else { throw Fail("bad_request", "zoom needs dir: in (bigger) or out (smaller).") }
        guard let way = Wheel.way(req["how"] ?? req["with"]) else {
            throw Fail("bad_request", "how can be pinch (two fingers on a trackpad; what is used when nothing is said), wheel (the wheel alone), or the wheel with a key held: cmd+wheel, ctrl+wheel, alt+wheel, shift+wheel.")
        }
        let n = Wheel.notches(req["notches"])
        let place = try await wheelPlace(req, middleWillDo: true)
        let word = into ? "in" : "out"
        let what = "Zoomed \(word) at \(place.named): \(way.words), \(n) step\(n == 1 ? "" : "s")."
        var out = try await atPoint(place, verb: "zoomed", say: what, log: "Zoomed \(word) at a point of the window with \(way.words).") { pt in
            switch way {
            case .pinch:
                for moment in Wheel.pinch(notches: n, into: into) {
                    Synth.pinch(moment.by, phase: moment.phase, at: pt)
                    await HandsCLI.nap(0.016)
                }
            case .wheel:
                for _ in 0..<n {
                    Synth.wheel(dy: into ? 1 : -1, flags: way.flags, at: pt)
                    await HandsCLI.nap(0.018)
                }
                // The key that went with the wheel is let go, and seen to be: left held, it would go with
                // everything the person and the agent do next.
                for _ in 0..<3 where !way.flags.isEmpty {
                    Synth.letGo(way.flags)
                    await HandsCLI.nap(0.05)
                    if Synth.held.intersection(way.flags).isEmpty { break }
                }
            }
        }
        // An app takes a zoom one way or another, and says nothing when it is the other.
        if (out["picture_changed"] as? Bool) == false, let said = out["say"] as? String {
            var others = "how=\"pinch\" or how=\"wheel\""
            if way == .pinch { others = "how=\"wheel\" (the wheel alone, as a map or a 3D view takes it) or how=\"cmd+wheel\"" }
            if way == .wheel(keys: "") { others = "how=\"pinch\" or how=\"cmd+wheel\"" }
            out["say"] = said + " This app may zoom another way: try \(others), or its menu or keys for zooming."
        }
        return out
    }
}
