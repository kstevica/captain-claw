import AppKit
import ApplicationServices
import Foundation

// Hands plan H5: windows that share little or nothing of what they show (a
// canvas, a game, a remote desktop, a web shell with unnamed controls).
//
// The window is pictured on this Mac and its text is read here (Vision). The
// agent gets the pieces of text as things to point at ([t3] “Export”), not a
// picture to study. A press on one is checked first: the text must still be
// at that place, the window must be the thing under the point, and what the
// text says decides whether the person is asked. Then the gentlest way that
// works: the control under the text when the app names one, the pointer when
// it doesn't. The answer says what changed in the picture.
//
// A point in a picture (press at=[x, y]) is the last resort, checked the same way.

/// A piece of text an agent can point at: where it was when last read.
struct SeenRef {
    let win: AXUIElement
    let pid: pid_t
    var text: String
    /// In points, from the window's top-left corner.
    var box: CGRect
    /// Drawn greyed out when last read.
    var dim = false
}

/// The last whole picture an agent was given of a window: a point given later is a place in it.
struct Picture {
    let pixels: CGSize
    /// The window's size in points when it was taken.
    let size: CGSize
    let at: Date
}

extension HandsSession {
    static let seenCap = 200
    /// The window's own buttons: every window has them, they say nothing about what it shows.
    private static let chrome: Set<String> = ["AXCloseButton", "AXMinimizeButton", "AXZoomButton", "AXFullScreenButton", "AXToolbarButton"]
    static let noRecording = "Captain for Mac isn't allowed to record the screen (System Settings › Privacy & Security › Screen & System Audio Recording)."

    struct Read {
        /// The pieces of text, in reading order; boxes in points from the window's top-left corner.
        var texts: [SeenText]
        let frame: CGRect
        let image: CGImage
        let ms: Int
    }

    /// Does this window share too little of what it shows to be worked by its outline alone?
    func thin(_ w: ElementWalker) -> Bool {
        let own = w.elements.filter { $0.kind != .container && !Self.chrome.contains($0.subrole) }
        let named = own.filter { !$0.label.isEmpty }.count
        // A document, a terminal, a page: little is named, yet what they show is all there as text.
        let words = own.reduce(0) { $0 + $1.label.count + ($1.secure ? 0 : $1.value.count) }
        return named < 4 && words < 200 && w.webAreas == 0 && !w.hitDeadline
    }

    static let readerStarting = "The reader of pictures on this Mac is still starting (up to a minute, once after the app is installed or updated)."

    /// Picture the window and read the text in it, here on the Mac.
    func readWindow(_ t: Target, _ win: AXUIElement, mode: String = "accurate", patience: Double = 42) async throws -> Read {
        guard ScreenImage.allowed else { throw Fail("no_permission", Self.noRecording) }
        guard onScreen(t, win), let frame = AX.frame(win), frame.width > 40, frame.height > 40 else {
            throw Fail("needs_window", "The window isn't on screen, so there is nothing to picture: show it first.")
        }
        // The picture is taken once the reader is ready, so what is read is the window as it is now.
        guard await TextReader.shared.wait(patience) else { throw Fail("not_ready", Self.readerStarting + " Try again in a moment.") }
        let image = try await picture(of: win, t, frame: frame, maxSide: 2400)
        return await reading(of: image, frame: frame, mode: mode)
    }

    /// The text in a picture of a window (*frame* = the window's place when it was taken).
    func reading(of image: CGImage, frame: CGRect, mode: String = "accurate") async -> Read {
        let t0 = Date()
        let lines = await Task.detached(priority: .userInitiated) { ScreenImage.textLines(image, mode: mode) }.value
        var texts: [SeenText] = []
        for var line in lines {
            // Shares of the picture → points in the window.
            func points(_ r: CGRect) -> CGRect {
                CGRect(x: r.minX * frame.width, y: r.minY * frame.height, width: r.width * frame.width, height: r.height * frame.height)
            }
            line.box = points(line.box)
            for i in line.words.indices { line.words[i].box = points(line.words[i].box) }
            texts += Geometry.pieces(line)
        }
        // One piece per drawn key or tile, and the greyed-out ones marked.
        let read = texts
        texts = await Task.detached(priority: .userInitiated) {
            Keys.sorted(read, in: image, scale: CGFloat(image.width) / max(frame.width, 1))
        }.value
        texts = Geometry.readingOrder(texts) { $0.box }
        return Read(texts: texts, frame: frame, image: image, ms: Int(Date().timeIntervalSince(t0) * 1000))
    }

    /// Give each piece of text its ref. The same words at the same place keep the ref they had.
    func assignSeen(_ texts: [SeenText], win: AXUIElement, pid: pid_t) -> [(ref: String, text: SeenText)] {
        let key = AXKey(el: win)
        var old = seenRefs.filter { AXKey(el: $0.value.win) == key }
        var out: [(String, SeenText)] = []
        for text in texts.prefix(Self.seenCap) {
            let want = Self.norm(text.text)
            if let have = old.first(where: { Self.norm($0.value.text) == want && Self.near($0.value.box, text.box) }) {
                old[have.key] = nil
                seenRefs[have.key]?.box = text.box
                seenRefs[have.key]?.dim = text.dim
                out.append((have.key, text))
            } else {
                let ref = "t\(nextSeen)"
                nextSeen += 1
                seenRefs[ref] = SeenRef(win: win, pid: pid, text: text.text, box: text.box, dim: text.dim)
                out.append((ref, text))
            }
        }
        // What was there and isn't any more: its ref is forgotten (a press on it says "see again").
        for gone in old.keys { seenRefs[gone] = nil }
        return out
    }

    static func near(_ a: CGRect, _ b: CGRect) -> Bool {
        hypot(a.midX - b.midX, a.midY - b.midY) <= max(6, min(a.height, b.height) * 0.7)
    }

    /// One thing read off a picture, as an agent is told it: its ref, what it says, and its place as a point on the
    /// picture's grid (0 to 1000 across and down, *size* = the window's). The place tells two things that read the
    /// same apart (a key and a tile with the same letter), and is where a point given with at would have to be.
    static func seenLine(_ ref: String, _ text: SeenText, in size: CGSize) -> String {
        let what = text.text.isEmpty ? "a drawn key or tile, its sign not read" : "“\(ElementWalker.cut(text.text, 160))”"
        return "[\(ref)] \(what)" + (text.dim ? " (greyed out)" : "") + " at " + onGrid(CGPoint(x: text.box.midX, y: text.box.midY), size)
    }

    /// What a piece of text is called in an answer: its words, or its ref when its sign wasn't read.
    static func called(_ text: String, _ ref: String? = nil) -> String {
        text.isEmpty ? "the drawn key" + (ref.map { " \($0)" } ?? "") : "“\(ElementWalker.cut(text, 60))”"
    }

    /// Said with a list of things read off a picture.
    static let placeNote = "Each has its place: a point on the picture's grid, 0 to 1000 across and down."

    /// Said with a list that has greyed-out things in it.
    static let dimNote = "One marked (greyed out) is drawn faint beside others like it: it is off, and a press on it is refused."

    /// A point on the edge between two drawn buttons isn't clicked: a click there does nothing, or means the wrong one.
    static func betweenTwo(_ at: CGPoint) -> Fail {
        Fail("between", "The point (\(Int(at.x)), \(Int(at.y))) is on the edge between two drawn buttons, so which one is meant can't be told: "
             + "nothing was clicked. Press the one you mean by its ref, or give a point well inside it "
             + "(a closer picture — shot with region — shows where). For that very point, exact=true.")
    }

    /// A press on a drawn thing that is greyed out is refused: it would do nothing, and would read as done.
    static func offDrawn(_ text: String, _ ref: String? = nil) -> Fail {
        Fail("off", "\(text.isEmpty ? "That key" : "“\(ElementWalker.cut(text, 60))”")\(ref.map { " (\($0))" } ?? "") is drawn greyed out (faint beside the others like it), "
             + "so it is off: a press on it would do nothing. Choose one that isn't greyed out. "
             + "(Not off after all? Press its point with at and exact=true.)")
    }

    /// The control of the window's own outline a piece of text sits in, when there is a small one.
    private func holder(of box: CGRect, in frame: CGRect, _ w: ElementWalker) -> Element? {
        let centre = CGPoint(x: frame.minX + box.midX, y: frame.minY + box.midY)
        let limit = frame.width * frame.height * 0.25
        return w.elements.filter {
            guard $0.kind == .control, !$0.ref.isEmpty, let f = $0.frame else { return false }
            return f.contains(centre) && f.width * f.height <= limit
        }.min { ($0.frame?.width ?? 0) * ($0.frame?.height ?? 0) < ($1.frame?.width ?? 0) * ($1.frame?.height ?? 0) }
    }

    /// Is this text already a line of the outline (the same words, on a thing at that place)?
    private func inOutline(_ text: SeenText, frame: CGRect, _ w: ElementWalker) -> Bool {
        let centre = CGPoint(x: frame.minX + text.box.midX, y: frame.minY + text.box.midY)
        let want = Self.norm(text.text)
        return w.elements.contains { e in
            guard let f = e.frame, f.insetBy(dx: -4, dy: -4).contains(centre) else { return false }
            let label = Self.norm(e.label)
            let value = e.secure ? "" : Self.norm(e.value)
            if !label.isEmpty, label.contains(want) || (want.contains(label) && label.count * 10 >= want.count * 6) { return true }
            return !value.isEmpty && value.contains(want)
        }
    }

    // ── see ──

    func see(_ req: [String: Any]) async throws -> [String: Any] {
        let t = try targetApp(req)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        await bringForward(t, win)
        // The window's own outline first: the deck's pages are refused there, and a text may sit in a control it names.
        let w = try walkWindow(win)
        let read = try await readWindow(t, win)
        byPicture.insert(AXKey(el: win))
        var rows = assignSeen(read.texts, win: win, pid: t.pid)
        let total = rows.count
        if let q = (req["text"] as? String) ?? (req["find"] as? String), !q.isEmpty {
            let want = Self.norm(q)
            rows = rows.filter { Self.norm($0.text.text).contains(want) }
        }
        let lines = rows.map { row -> String in
            var line = Self.seenLine(row.ref, row.text, in: read.frame.size)
            if let h = holder(of: row.text.box, in: read.frame, w) { line += " — in " + ElementWalker.line(h) }
            return line
        }
        let title = AX.string(win, kAXTitleAttribute) ?? ""
        var say = "Read from a picture of “\(title)”: "
        if total == 0 {
            say += "no text was found in it."
        } else if rows.count == total {
            say += "\(total) pieces of text, top to bottom. Press one by its ref. " + Self.placeNote
        } else {
            say += "\(rows.count) of \(total) pieces of text match."
        }
        if read.texts.count > Self.seenCap { say += " Only the first \(Self.seenCap) are listed." }
        if rows.contains(where: { $0.text.dim }) { say += " " + Self.dimNote }
        return ["say": say, "outline": lines.joined(separator: "\n"), "count": rows.count, "read_ms": read.ms, "by_picture": true]
    }

    /// For look, in a window that shares little: what a picture of it reads, beyond the outline's own lines.
    func seenBeyond(_ t: Target, _ win: AXUIElement, _ w: ElementWalker) async -> (note: String, lines: [String]) {
        guard thin(w), onScreen(t, win) else { return ("", []) }
        guard ScreenImage.allowed else {
            return ("This window shares little of what it shows, and it can't be read from a picture: " + Self.noRecording, [])
        }
        // A look never waits long for a picture it wasn't asked for.
        guard await TextReader.shared.wait(2.5) else {
            return ("This window shares little of what it shows. " + Self.readerStarting + " After that, see reads the window's text from a picture.", [])
        }
        guard let read = try? await readWindow(t, win) else { return ("", []) }
        let rows = assignSeen(read.texts, win: win, pid: t.pid).filter { !inOutline($0.text, frame: read.frame, w) }
        // From here on an act in this window answers with what it changed in the picture.
        byPicture.insert(AXKey(el: win))
        guard !rows.isEmpty else { return ("", []) }
        return ("This window shares little of what it shows. Read from a picture of it (a [t…] ref is pressed like any other). "
                + Self.placeNote + (rows.contains { $0.text.dim } ? " " + Self.dimNote : ""),
                rows.map { Self.seenLine($0.ref, $0.text, in: read.frame.size) })
    }

    // ── Pressing what is known by picture ──

    /// Is *el* in something that lies over its window (a sheet, a popover, a drawer)?
    /// A picture of the window doesn't show those: what was read is what is under them.
    func layered(_ el: AXUIElement) -> Bool {
        var cur: AXUIElement? = el
        var hops = 0
        while let c = cur, hops < 80 {
            let role = AX.string(c, kAXRoleAttribute) ?? ""
            if role == "AXSheet" || role == "AXPopover" || role == "AXDrawer" { return true }
            if role == "AXWindow" || role == "AXApplication" { return false }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return false
    }

    /// The app's own element at a point of *win* (nil when it names nothing there): the
    /// control there, when the point is on a picture or a text inside one.
    /// Throws when what is at the point isn't in the window's picture: a sheet over it, or
    /// another window of the app that stays in front of it.
    private func element(at pt: CGPoint, _ t: Target, _ win: AXUIElement) async throws -> AXUIElement? {
        func top() -> AXUIElement? {
            var hit: AXUIElement?
            guard AXUIElementCopyElementAtPosition(t.appEl, Float(pt.x), Float(pt.y), &hit) == .success else { return nil }
            return hit
        }
        guard var hit = top() else { return nil }
        if let own = windowOf(hit), !CFEqual(own, win) {
            // Another window of the app is over that place: this one comes in front of it, within the app.
            AXUIElementPerformAction(win, kAXRaiseAction as CFString)
            await HandsCLI.nap(0.2)
            guard let again = top() else { return nil }
            hit = again
            if let own = windowOf(hit), !CFEqual(own, win) {
                throw Fail("covered", "Another window of \(t.name) stays over that place. Nothing was clicked.")
            }
        }
        if layered(hit) {
            throw Fail("covered", "A sheet or a panel of \(t.name) lies over that place, and a picture of the window doesn't show it. Nothing was clicked: look at the window, the sheet is in its outline.")
        }
        guard windowOf(hit) != nil else { return nil }
        if (AX.string(hit, kAXRoleAttribute) ?? "") == "AXWindow" { return nil }
        // A picture or a text inside a button or a link: the button is what a click presses.
        var cur = AX.element(hit, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 4 {
            let role = AX.string(c, kAXRoleAttribute) ?? ""
            if role == "AXWindow" || role == "AXWebArea" { break }
            if ElementWalker.pressy.contains(role), AX.frame(c)?.contains(pt) == true { return c }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return hit
    }

    /// The words close to a point of a read window (what a click there is judged by, and
    /// what must still be there when the person has taken their time to answer).
    private static func words(near p: CGPoint, in read: Read) -> [String] {
        read.texts.filter { $0.box.insetBy(dx: -28, dy: -28).contains(p) }.map { norm($0.text) }.sorted()
    }

    /// Click a place in *win* known by picture. *at* is in points from the window's top-left corner.
    /// *text*: the words at that place. *also*: more words the click is judged by (the whole
    /// line a name was part of; the words close to a point, which may be on a picture beside its label).
    func clickPicture(_ t: Target, _ win: AXUIElement, _ read: Read, at p: CGPoint, text: String?, also: [String] = [],
                      named: String, times: Int = 1) async throws -> [String: Any] {
        let pt = CGPoint(x: read.frame.minX + p.x, y: read.frame.minY + p.y)
        var hit = try await element(at: pt, t, win)
        var role = hit.flatMap { AX.string($0, kAXRoleAttribute) } ?? ""
        // What the click lands on decides whether the person is asked: the words at that
        // place and beside it, and what the app says of the thing there. In a field of one
        // line a click only puts the caret; in a longer text it can follow a link.
        var why: String?
        if !Self.fields.contains(role) {
            if let text, let word = Risk.hit(text) { why = "it says “\(word)”" }
            if why == nil, let word = also.lazy.compactMap({ Risk.hit($0) }).first { why = "the words there say “\(word)”" }
            if why == nil, let hit, ElementWalker.controls.contains(role) {
                why = risk(ofPressing: hit, role: role, label: AX.string(hit, kAXTitleAttribute) ?? AX.string(hit, kAXDescriptionAttribute) ?? "")
            }
            // A question the window draws itself ("Erase everything?") and a short answer to it.
            if why == nil, let text, text.split(separator: " ").count <= 3, !Risk.backsOut(text) {
                for line in read.texts where line.text.contains("?") {
                    if let word = Risk.hit(line.text, extra: Risk.dialogWords) {
                        why = "the window asks about “\(word)”"
                        break
                    }
                }
            }
        }
        try await confirm(t, win, times > 1 ? "double-click \(named)" : "click \(named)", why)
        if why != nil {
            // The person took their time: the place must still hold what they said yes to.
            let now = try await readWindow(t, win)
            let same = abs(now.frame.minX - read.frame.minX) < 2 && abs(now.frame.minY - read.frame.minY) < 2
                && abs(now.frame.width - read.frame.width) < 2 && abs(now.frame.height - read.frame.height) < 2
            guard same, Self.words(near: p, in: now) == Self.words(near: p, in: read) else {
                throw Fail("look_again", "The window changed while the person was answering, so \(named) wasn't clicked. See again.")
            }
            hit = try await element(at: pt, t, win)
            role = hit.flatMap { AX.string($0, kAXRoleAttribute) } ?? ""
        }
        if let f = text.flatMap({ _ in Geometry.text(at: p, in: read.texts)?.box }) {
            HandsOverlay.shared.flash(f.offsetBy(dx: read.frame.minX, dy: read.frame.minY))
        }
        // The record never holds what was read off the window (it may be what a field holds). What the click
        // changed is told from pictures of the window, before and after (PictureChange).
        byPicture.insert(AXKey(el: win))
        return try await withEffects(t, window: win, picture: read) {
            if times == 1, let hit, ElementWalker.controls.contains(role), !ElementWalker.texty.contains(role),
               (AX.attr(hit, kAXEnabledAttribute) as? Bool) != false, ElementWalker.actionNames(hit).contains(kAXPressAction) {
                let e = AXUIElementPerformAction(hit, kAXPressAction as CFString)
                if e == .success || e == .cannotComplete {
                    return Done(say: "Pressed \(self.desc(hit)), which is at \(named).", way: "element", log: "Pressed \(self.desc(hit)).")
                }
            }
            try await self.pointerClick(t, win, at: pt, what: named, times: times) { hit in
                guard let own = self.windowOf(hit), !self.layered(hit) else { return false }
                return CFEqual(own, win)
            }
            let said = hit.map { " It landed on \(self.desc($0))." } ?? ""
            return Done(say: "\(times > 1 ? "Double-clicked" : "Clicked") \(named) with the pointer.\(said)", way: "pointer",
                        log: text == nil ? "Clicked a point in a picture of the window." : "Clicked text read off a picture of the window.")
        }
    }

    /// Fields of one line: a click in one only puts the caret there.
    private static let fields: Set<String> = ["AXTextField", "AXSearchField", "AXComboBox"]

    /// press ref=t12: the text must still be where it was read (or at the one place it is now).
    func pressSeen(_ ref: String, times: Int = 1) async throws -> [String: Any] {
        guard let entry = seenRefs[ref] else {
            throw Fail("no_ref", "There is no \(ref). Text refs come from see (and from look, in a window that shares little).")
        }
        let t = try target(pid: entry.pid)
        guard AX.raw(entry.win, kAXRoleAttribute).0 == .success else { throw Fail("gone", "The window that had \(ref) has closed.") }
        try gate.enter(t.app, entry.win, .read)
        let read = try await readWindow(t, entry.win)
        let want = Self.norm(entry.text)
        let same = read.texts.filter { Self.norm($0.text) == want }
        guard let now = same.first(where: { Self.near($0.box, entry.box) }) ?? (same.count == 1 ? same[0] : nil) else {
            throw Fail("look_again", same.isEmpty ? "\(Self.called(entry.text)) (\(ref)) is no longer in the window. See again."
                       : "\(Self.called(entry.text)) (\(ref)) isn't where it was, and there are \(same.count) like it; it won't be guessed. See again.")
        }
        seenRefs[ref]?.box = now.box
        seenRefs[ref]?.dim = now.dim
        if now.dim { throw Self.offDrawn(now.text, ref) }
        return try await clickPicture(t, entry.win, read, at: CGPoint(x: now.box.midX, y: now.box.midY), text: now.text.isEmpty ? nil : now.text,
                                      named: Self.called(now.text, ref), times: times)
    }

    /// press find="Refill" in a window whose outline has no such thing: the text, if a picture reads it at one place.
    /// Nil when a picture has no such words either, or can't be read now.
    func pressText(_ req: [String: Any]) async throws -> [String: Any]? {
        guard ScreenImage.allowed, let q = req["find"] as? String, !q.isEmpty else { return nil }
        let t = try targetApp(req)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        guard onScreen(t, win), let read = try? await readWindow(t, win, patience: 2.5) else { return nil }
        let want = Self.norm(q)
        // A whole piece of text, else those words in a row inside a longer one (never part of a word).
        var hits: [(at: SeenText, line: SeenText)] = read.texts.filter { Self.norm($0.text) == want }.map { ($0, $0) }
        if hits.isEmpty {
            let tokens = want.split(separator: " ").map(String.init)
            for line in read.texts where !tokens.isEmpty && line.words.count >= tokens.count {
                let words = line.words.map { Self.norm($0.text) }
                for i in 0...(words.count - tokens.count) where Array(words[i..<(i + tokens.count)]) == tokens {
                    var box = line.words[i].box
                    for w in line.words[(i + 1)..<(i + tokens.count)] { box = box.union(w.box) }
                    hits.append((SeenText(text: line.words[i..<(i + tokens.count)].map(\.text).joined(separator: " "), box: box), line))
                }
            }
        }
        guard !hits.isEmpty else { return nil }
        guard hits.count == 1 else {
            throw Fail("ambiguous", "“\(q)” is at \(hits.count) places in a picture of the window. see lists them with refs; press one by its ref.")
        }
        _ = assignSeen(read.texts, win: win, pid: t.pid)
        if hits[0].line.dim { throw Self.offDrawn(hits[0].at.text) }
        // Judged by the whole line it is part of ("Order" of "Order now").
        return try await clickPicture(t, win, read, at: CGPoint(x: hits[0].at.box.midX, y: hits[0].at.box.midY), text: hits[0].at.text,
                                      also: [hits[0].line.text], named: "“\(ElementWalker.cut(hits[0].at.text, 60))”",
                                      times: (req["double"] as? Bool) == true ? 2 : 1)
    }

    /// How far from a point the thing it was said to be meant for may be, to be clicked in its place (points).
    static let expectReach: CGFloat = 90

    static func pair(_ v: Any?) -> CGPoint? {
        guard let a = v as? [Any], a.count == 2, let x = (a[0] as? NSNumber)?.doubleValue, let y = (a[1] as? NSNumber)?.doubleValue else { return nil }
        return CGPoint(x: x, y: y)
    }

    /// press at=[x, y]: a place in the last picture of the window the agent was given.
    func pressAt(_ req: [String: Any]) async throws -> [String: Any] {
        let t = try targetApp(req)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        var p = try picturePlace(t, win, at: req["at"], of: req["of"]).p
        let at = Self.pair(req["at"]) ?? .zero
        let read = try await readWindow(t, win)
        let rows = assignSeen(read.texts, win: win, pid: t.pid)
        // A point on a drawn button, or a few pixels beside it, means the button: its middle is clicked
        // (its very edge often takes no click). exact: true keeps the point as given.
        var button: SeenText?
        var bare = false
        // Why the point as it is can't be clicked (on the edge between two, on something greyed out). With the
        // name of what is meant (expect) that name may still settle it, so it is thrown after that.
        var refused: Fail?
        if (req["exact"] as? Bool) != true {
            let scale = CGFloat(read.image.width) / max(read.frame.width, 1)
            let pick = Middle.choice(at: p, labels: read.texts.map(\.box), in: read.image, scale: scale)
            if pick.between {
                refused = Self.betweenTwo(at)
            } else if let found = pick.found {
                button = read.texts[found.label]
                if button?.dim == true { refused = Self.offDrawn(button!.text) }
                if hypot(found.middle.x - p.x, found.middle.y - p.y) >= 1 { p = found.middle }
            } else {
                // A key or a tile whose words weren't read is still a button: its middle, the same way.
                switch Keys.bare(at: p, texts: read.texts.map(\.box), in: read.image, scale: scale) {
                case .between: refused = Self.betweenTwo(at)
                case .one(let k):
                    if Keys.greyed(k.look, beside: read.texts) {
                        refused = Fail("off", "What is drawn at (\(Int(at.x)), \(Int(at.y))) is greyed out (faint beside the others like it), "
                                       + "so it is off: a press on it would do nothing. Choose one that isn't greyed out. "
                                       + "(Not off after all? Press its point with exact=true.)")
                    }
                    bare = true
                    if hypot(k.middle.x - p.x, k.middle.y - p.y) >= 1 { p = k.middle }
                case .none: break
                }
            }
        }
        var near = button ?? Geometry.text(at: p, in: read.texts)
        // The point was given with what is written on the thing it is meant for. A point read off a picture is
        // often a key or two off; the name isn't. So where they disagree the name counts: the one thing of that
        // name close by is clicked instead, and with none close by nothing is.
        var moved = ""
        if let want = (req["expect"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !want.isEmpty, (req["exact"] as? Bool) != true {
            let w = Self.norm(want)
            func reads(_ t: SeenText) -> Bool {
                let n = Self.norm(t.text)
                return n == w || n.split(separator: " ").contains(Substring(w))
            }
            let here = near.flatMap { $0.text.isEmpty ? nil : $0 }
            if here.map(reads) != true {
                let those = rows.filter { reads($0.text) }
                // What is at the point was read as something else: the name is looked for a key or two around.
                // It wasn't read at all: it may be the very thing meant, so only a next-door neighbour counts.
                let reach = here == nil ? Self.expectReach / 2 : Self.expectReach
                let close = those.filter { hypot($0.text.box.midX - p.x, $0.text.box.midY - p.y) <= reach }
                let there = here.map { "is “\(ElementWalker.cut($0.text, 40))”" } ?? "nothing reads “\(ElementWalker.cut(want, 40))”"
                if close.count == 1 {
                    let it = close[0].text
                    if it.dim { throw Self.offDrawn(it.text, close[0].ref) }
                    refused = nil
                    moved = " At the point given, (\(Int(at.x)), \(Int(at.y))), \(there); “\(ElementWalker.cut(want, 40))” is right beside it (\(close[0].ref)), "
                        + "and that is what was clicked."
                    p = CGPoint(x: it.box.midX, y: it.box.midY)
                    near = it
                    button = it
                    bare = false
                } else if !those.isEmpty {
                    let places = those.prefix(4).map { Self.seenLine($0.ref, $0.text, in: read.frame.size) }.joined(separator: "; ")
                    throw Fail("not_that", here != nil
                               ? "At (\(Int(at.x)), \(Int(at.y))) \(there), so nothing was clicked. It is read here: \(places). Press it by that ref."
                               : "What is at (\(Int(at.x)), \(Int(at.y))) wasn't read, so it can't be told to be “\(ElementWalker.cut(want, 40))”, "
                                 + "which is read here: \(places). Nothing was clicked. Press it by that ref; if the point is the one "
                                 + "you mean, give it without expect.")
                } else if let here {
                    throw Fail("not_that", "At (\(Int(at.x)), \(Int(at.y))) is “\(ElementWalker.cut(here.text, 40))”, not “\(ElementWalker.cut(want, 40))”, "
                               + "and nothing in the picture reads that: nothing was clicked. A shot shows where it is; "
                               + "for the point as it is, leave expect out.")
                } else {
                    moved = " (“\(ElementWalker.cut(want, 40))” isn't read anywhere in the picture, so the point couldn't be checked against it.)"
                }
            }
        }
        if let refused { throw refused }
        var named = near.map { Self.called($0.text) } ?? "the point (\(Int(at.x)), \(Int(at.y)))"
        if let button { named = button.text.isEmpty ? "the middle of the drawn key at (\(Int(at.x)), \(Int(at.y)))" : "the middle of the button “\(ElementWalker.cut(button.text, 60))”" }
        if bare { named = "the middle of the drawn button at (\(Int(at.x)), \(Int(at.y)))" + (near.flatMap { $0.text.isEmpty ? nil : " (“\(ElementWalker.cut($0.text, 40))”)" } ?? "") }
        // A point may be on a picture that has its words beside it: those words count too.
        let around = read.texts.filter { $0.box.insetBy(dx: -28, dy: -28).contains(p) }.map(\.text)
        var out = try await clickPicture(t, win, read, at: p, text: near.flatMap { $0.text.isEmpty ? nil : $0.text }, also: around, named: named,
                                         times: (req["double"] as? Bool) == true ? 2 : 1)
        if !moved.isEmpty, let say = out["say"] as? String {
            out["say"] = say + moved
        } else if button != nil || bare, let say = out["say"] as? String {
            out["say"] = say + " (The point given, (\(Int(at.x)), \(Int(at.y))), was on or just beside that button.)"
        }
        return out
    }

    /// The drawn button a click at *p* (points from the window's corner) is meant for, told by its label in *read*.
    func middle(at p: CGPoint, in read: Read) -> Middle.Found? {
        Middle.button(at: p, labels: read.texts.map(\.box), in: read.image, scale: CGFloat(read.image.width) / max(read.frame.width, 1))
    }

    /// at=[x, y] (of = the size it was read in): a place in the last picture of *win* the agent was given.
    /// Answers in points from the window's corner, with the window's place and how many points one of the picture's pixels is.
    func picturePlace(_ t: Target, _ win: AXUIElement, at rawAt: Any?, of rawOf: Any?) throws
        -> (p: CGPoint, frame: CGRect, scale: CGFloat, scaleY: CGFloat) {
        guard let at = Self.pair(rawAt) else {
            throw Fail("bad_request", "at is a point in the last picture of the window: [x, y], counted in the size given with it (of), else in the picture's pixels.")
        }
        guard let pic = pictures[AXKey(el: win)] else {
            throw Fail("bad_request", "A point is a place in a picture of the window, and none was taken yet: take one (shot), or read the window (see) and press a text by its ref.")
        }
        guard let frame = AX.frame(win), onScreen(t, win) else { throw Fail("needs_window", "The window isn't on screen: show it first.") }
        guard abs(frame.width - pic.size.width) <= 2, abs(frame.height - pic.size.height) <= 2 else {
            pictures[AXKey(el: win)] = nil
            throw Fail("look_again", "The window changed size since that picture was taken, so the point may be something else now. Take another picture.")
        }
        guard Date().timeIntervalSince(pic.at) <= 600 else {
            pictures[AXKey(el: win)] = nil
            throw Fail("look_again", "That picture is over ten minutes old. Take another before pointing into it.")
        }
        let of = Self.pair(rawOf).map { CGSize(width: $0.x, height: $0.y) } ?? pic.pixels
        guard of.width > 0, of.height > 0, at.x >= 0, at.y >= 0, at.x <= of.width, at.y <= of.height else {
            throw Fail("bad_request", "That point is outside the picture (\(Int(of.width))×\(Int(of.height))).")
        }
        // The size a point is counted in needn't have the window's shape (a grid of 1000 by 1000): each way has its own scale.
        return (CGPoint(x: at.x / of.width * frame.width, y: at.y / of.height * frame.height), frame, frame.width / of.width, frame.height / of.height)
    }
}
