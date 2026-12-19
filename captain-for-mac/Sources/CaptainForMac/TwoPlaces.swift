import AppKit
import CoreGraphics
import Foundation

// A point read in a picture of a part of the window comes with that part, and is turned into the window's place
// from it. A model that works the window's place out itself and still names the part has its point counted
// twice: the click lands rows away, on another command. Where a point with a part is also a place inside that
// part on the window's own grid, it can mean either, so it comes with both readings (alone = the point as it
// was given). Which one is meant is told by what is there, never guessed: the same thing at both is clicked, a
// name given with the point settles it, and otherwise nothing is clicked and both are named.
extension HandsSession {
    /// What a click at a point would be on.
    struct Landing {
        /// The piece of text read there.
        var text: SeenText?
        /// The middle of the drawn button or key there.
        var middle: CGPoint?
    }

    /// What a click at *p* (points from the window's corner) would be on, in the window as *read*.
    func landing(at p: CGPoint, in read: Read) -> Landing {
        let scale = CGFloat(read.image.width) / max(read.frame.width, 1)
        let boxes = read.texts.map(\.box)
        let pick = Middle.choice(at: p, labels: boxes, in: read.image, scale: scale)
        if let found = pick.found { return Landing(text: read.texts[found.label], middle: found.middle) }
        if !pick.between, case .one(let k) = Keys.bare(at: p, texts: boxes, in: read.image, scale: scale) {
            return Landing(text: Geometry.text(at: p, in: read.texts), middle: k.middle)
        }
        return Landing(text: Geometry.text(at: p, in: read.texts), middle: nil)
    }

    /// The word of *t* that *p* is on, when its words have places of their own.
    nonisolated static func word(of t: SeenText, at p: CGPoint) -> Int? {
        t.words.firstIndex { $0.box.insetBy(dx: -3, dy: -3).contains(p) }
    }

    /// Would a click at *pa* and one at *pb* be on the same thing? The same drawn button; the same word of the
    /// same piece of text (a row of tabs is one piece, and each word of it another tab); or, with nothing drawn
    /// or read at either, places a few points apart.
    nonisolated static func sameThing(_ a: Landing, at pa: CGPoint, _ b: Landing, at pb: CGPoint) -> Bool {
        let apart = hypot(pa.x - pb.x, pa.y - pb.y)
        if let m = a.middle, let n = b.middle { return hypot(m.x - n.x, m.y - n.y) < 2 }
        if a.middle != nil || b.middle != nil { return false }
        if let s = a.text, let u = b.text {
            guard s.box == u.box else { return false }
            if s.words.count <= 1 { return true }
            if let i = word(of: s, at: pa), let j = word(of: u, at: pb) { return i == j }
            return apart <= 8
        }
        if a.text != nil || b.text != nil { return false }
        return apart <= 8
    }

    /// What is at a place, as an agent is told it.
    nonisolated static func named(_ l: Landing, at p: CGPoint) -> String {
        if let t = l.text, !t.text.isEmpty {
            if t.words.count > 1, let i = word(of: t, at: p) {
                return "“\(ElementWalker.cut(t.words[i].text, 40))” (a word of “\(ElementWalker.cut(t.text, 40))”)"
            }
            return "“\(ElementWalker.cut(t.text, 60))”"
        }
        return l.middle != nil ? "a drawn button, nothing read on it" : "nothing is read there"
    }

    /// The two readings of one point, said when they can't be told apart. *counted* and *alone* are the point as
    /// the request counts it, in the part and as it was given.
    nonisolated static func twoPlacesSay(counted: CGPoint, _ a: String, alone: CGPoint, _ b: String) -> String {
        func pt(_ p: CGPoint) -> String { "(\(Int(p.x.rounded())), \(Int(p.y.rounded())))" }
        return "The point \(pt(alone)) came with a region, and it is also a place inside that region on the window's own grid, "
            + "so it can mean two places, and they aren't the same thing. Nothing was clicked. "
            + "Counted in the pictured part it is \(pt(counted)) of the window: \(a). "
            + "Taken as a place in the window already it is \(pt(alone)): \(b). "
            + "Give the one you mean as at alone, without region. (A point read in a picture of a part is given as it is "
            + "counted in that picture, 0 to 1000 across it: region turns it into the window's place, so don't work "
            + "that out yourself as well. A point you have worked out for the window goes as at alone.)"
    }

    /// A request whose point came with both readings (at = counted in the part, alone = as given): is the one as
    /// given the one meant? Throws when what is there can't tell. *pa*, *pb*: the two places, in points.
    func meantAlone(_ req: [String: Any], counted pa: CGPoint, alone pb: CGPoint, in read: Read) throws -> (alone: Bool, note: String) {
        let a = landing(at: pa, in: read), b = landing(at: pb, in: read)
        if Self.sameThing(a, at: pa, b, at: pb) { return (false, "") }
        let at = Self.pair(req["at"]) ?? .zero, raw = Self.pair(req["alone"]) ?? .zero
        if let want = (req["expect"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !want.isEmpty {
            let w = Self.norm(want)
            let spots = read.texts.compactMap { Self.spot(of: w, in: $0) }
            if !spots.isEmpty {
                func says(_ l: Landing) -> Bool { l.text.map { Self.spot(of: w, in: $0) != nil } ?? false }
                func far(_ p: CGPoint) -> CGFloat { spots.map { hypot($0.midX - p.x, $0.midY - p.y) }.min() ?? .infinity }
                if says(a) || (!says(b) && far(pa) <= Self.expectReach) { return (false, "") }
                if says(b) || far(pb) <= Self.expectReach {
                    return (true, " (The point (\(Int(raw.x.rounded())), \(Int(raw.y.rounded()))) came with a region, but “\(ElementWalker.cut(want, 40))” "
                            + "is where that point is in the whole window, not where it is in the pictured part: it was taken as "
                            + "a place in the window. A point you have worked out for the window goes as at alone.)")
                }
                // The name is at neither: the answer for the point as counted says where it is read.
                return (false, "")
            }
        }
        throw Fail("two_places", Self.twoPlacesSay(counted: at, Self.named(a, at: pa), alone: raw, Self.named(b, at: pb)))
    }

    /// The checks of this file that need no window (run with --check-aim).
    nonisolated static func twoPlacesChecks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func word(_ s: String, _ x: CGFloat) -> SeenWord {
            SeenWord(text: s, box: CGRect(x: x, y: 100, width: 50, height: 14), range: s.startIndex..<s.endIndex)
        }
        let one = SeenText(text: "Refill", box: CGRect(x: 40, y: 40, width: 60, height: 16))
        let other = SeenText(text: "Restock", box: CGRect(x: 40, y: 90, width: 60, height: 16))
        let row = SeenText(text: "Margins Figures Captions", box: CGRect(x: 200, y: 100, width: 190, height: 14),
                           words: [word("Margins", 200), word("Figures", 270), word("Captions", 340)])
        let p1 = CGPoint(x: 50, y: 48), p2 = CGPoint(x: 90, y: 48), p3 = CGPoint(x: 50, y: 98)

        add("two points on one piece of text are the same thing",
            sameThing(Landing(text: one), at: p1, Landing(text: one), at: p2))
        add("two points on two pieces are not",
            !sameThing(Landing(text: one), at: p1, Landing(text: other), at: p3))
        add("two words of one row are two things",
            !sameThing(Landing(text: row), at: CGPoint(x: 220, y: 107), Landing(text: row), at: CGPoint(x: 360, y: 107)))
        add("…and one word of it is one",
            sameThing(Landing(text: row), at: CGPoint(x: 275, y: 107), Landing(text: row), at: CGPoint(x: 310, y: 107)))
        let mid = CGPoint(x: 70, y: 48)
        add("the same drawn button is the same thing, wherever on it",
            sameThing(Landing(text: one, middle: mid), at: p1, Landing(text: one, middle: mid), at: p2))
        add("a button and the bare window beside it are not",
            !sameThing(Landing(text: one, middle: mid), at: p1, Landing(), at: CGPoint(x: 150, y: 48)))
        add("with nothing at either, places a few points apart are one",
            sameThing(Landing(), at: CGPoint(x: 500, y: 500), Landing(), at: CGPoint(x: 504, y: 503)))
        add("…and places far apart are two",
            !sameThing(Landing(), at: CGPoint(x: 500, y: 500), Landing(), at: CGPoint(x: 560, y: 500)))
        add("a word of a row is named with its row",
            named(Landing(text: row), at: CGPoint(x: 275, y: 107)) == "“Figures” (a word of “Margins Figures Captions”)",
            note: named(Landing(text: row), at: CGPoint(x: 275, y: 107)))
        add("a place with nothing read says so", named(Landing(), at: p1) == "nothing is read there")
        let say = twoPlacesSay(counted: CGPoint(x: 365.6, y: 101.8), "“Refill”", alone: CGPoint(x: 380, y: 240), "“Restock”")
        add("both readings are said with what is at each, and how to give the one meant",
            say.contains("(366, 102) of the window: “Refill”") && say.contains("it is (380, 240): “Restock”")
                && say.contains("Nothing was clicked") && say.contains("as at alone, without region"), note: say)
        // A window that opened over the one a step was done in: what shows under it isn't a change of the first.
        let over = CGRect(x: 170, y: 110, width: 220, height: 168)
        let kept = uncovered([CGRect(x: 180, y: 120, width: 80, height: 20), CGRect(x: 20, y: 160, width: 34, height: 34),
                              CGRect(x: 150, y: 100, width: 60, height: 30)], by: over)
        add("a changed place under a window that opened over this one is left out, one beside it is kept",
            kept.count == 2 && kept.contains(CGRect(x: 20, y: 160, width: 34, height: 34)) && kept.contains(CGRect(x: 150, y: 100, width: 60, height: 30)),
            note: "\(kept)")
        return out
    }
}
