import AppKit
import ApplicationServices

// Drag, and drop. Nothing an app tells Accessibility stands for "pick this up
// and let it go over there", so both are done with the real pointer: it
// travels to the thing as the agent's (AgentPointer), the button goes down,
// the thing is carried in small steps, held a moment over the place, and let
// go. `drag` carries what is in a window (a slider's knob, a card, a file's
// icon, a window by its title bar); `drop` carries files from the Mac's disk
// into a window, as a copy, never a move.
//
// The person's mouse wins here too: moved by hand while the button is held,
// the thing is carried back to where it was and let go there.

extension HandsSession {
    /// One end of a drag.
    struct DragEnd {
        let t: Target
        let win: AXUIElement?
        let pt: CGPoint
        /// For the answer ("button “Card A”").
        let name: String
        /// For the record, which never holds what was read off a window.
        let logName: String
        /// The thing there, when it is known by ref or by name.
        var el: AXUIElement? = nil
        var role = ""
        var label = ""
        /// Screen points to one unit of the request's own measure (a picture's pixel; 1 for a thing known by ref).
        var scale: CGFloat = 1
        /// Down the picture, when it isn't the same as across (a point given on a grid of its own).
        var scaleY: CGFloat?
        /// A place reached by a distance: it may be on no window at all.
        var free = false
    }

    private static let refShape = try! NSRegularExpression(pattern: "^[et][0-9]+$")

    /// The end a request names: a point in the last picture (at), a text read off a picture (ref "t7"),
    /// or a thing in the window (ref, find).
    func dragEnd(_ req: [String: Any]) async throws -> DragEnd {
        if req["at"] != nil {
            let t = try targetApp(req)
            let win = try window(t, req)
            try gate.enter(t.app, win, .read)
            var place = try picturePlace(t, win, at: req["at"], of: req["of"])
            var at = Self.pair(req["at"]) ?? .zero
            // A point that can mean two places (TwoPlaces): what is at both tells which, or nothing is dragged.
            if req["alone"] != nil, let other = try? picturePlace(t, win, at: req["alone"], of: req["of"]),
               let read = try? await readWindow(t, win, patience: 2.5),
               try meantAlone(req, counted: place.p, alone: other.p, in: read).alone {
                place = other
                at = Self.pair(req["alone"]) ?? at
            }
            return DragEnd(t: t, win: win, pt: CGPoint(x: place.frame.minX + place.p.x, y: place.frame.minY + place.p.y),
                           name: "the point (\(Int(at.x)), \(Int(at.y)))", logName: "a point", scale: place.scale, scaleY: place.scaleY)
        }
        if let ref = req["ref"] as? String, ref.hasPrefix("t"), Int(ref.dropFirst()) != nil {
            guard let entry = seenRefs[ref] else { throw noSeen(ref) }
            let t = try target(pid: entry.pid)
            guard AX.raw(entry.win, kAXRoleAttribute).0 == .success else { throw Fail("gone", "The window that had \(ref) has closed.") }
            try gate.enter(t.app, entry.win, .read)
            let read = try await readWindow(t, entry.win)
            let want = Self.norm(entry.text)
            let same = read.texts.filter { Self.norm($0.text) == want }
            guard let now = same.first(where: { Self.near($0.box, entry.box) }) ?? (same.count == 1 ? same[0] : nil) else {
                throw Fail("look_again", "“\(ElementWalker.cut(entry.text, 60))” (\(ref)) is no longer where it was. See again.")
            }
            seenRefs[ref]?.box = now.box
            return DragEnd(t: t, win: entry.win, pt: CGPoint(x: read.frame.minX + now.box.midX, y: read.frame.minY + now.box.midY),
                           name: "“\(ElementWalker.cut(now.text, 60))”", logName: "a piece of text")
        }
        let entry = try targetElement(req).entry
        let t = try target(pid: entry.pid)
        if ElementWalker.actionNames(entry.ax).contains("AXScrollToVisible") {
            AXUIElementPerformAction(entry.ax, "AXScrollToVisible" as CFString)
            await HandsCLI.nap(0.15)
        }
        let d = desc(entry)
        guard let frame = AX.frame(entry.ax), frame.width > 2, frame.height > 2 else {
            throw Fail("cant", "\(d) has no place on screen.")
        }
        return DragEnd(t: t, win: windowOf(entry.ax), pt: CGPoint(x: frame.midX, y: frame.midY), name: d, logName: d,
                       el: entry.ax, role: entry.role, label: entry.label)
    }

    /// Where a drag ends: by=[dx, dy] from where it began, or to = a ref, a name or a point (to_app, to_window: in another window).
    private func dragTarget(_ req: [String: Any], from a: DragEnd) async throws -> DragEnd {
        if req["by"] != nil {
            guard let by = Self.pair(req["by"]), abs(by.x) + abs(by.y) >= 1 else {
                throw Fail("bad_request", "by is how far to drag: [dx, dy], right and down counted up.")
            }
            let pt = CGPoint(x: a.pt.x + by.x * a.scale, y: a.pt.y + by.y * (a.scaleY ?? a.scale))
            guard NSScreen.screens.contains(where: { Self.top($0.frame).insetBy(dx: 1, dy: 1).contains(pt) }) else {
                throw Fail("bad_request", "That far is off the screen.")
            }
            return DragEnd(t: a.t, win: a.win, pt: pt, name: "a place \(Int(by.x)), \(Int(by.y)) from there", logName: "another place", free: true)
        }
        guard let to = req["to"] else {
            throw Fail("bad_request", "Say where the drag ends: to (a ref, what the place is called, or a point [x, y] in the last picture) or by ([dx, dy]).")
        }
        var r: [String: Any] = [:]
        let other = (req["to_app"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        r["app"] = other ?? "pid:\(a.t.pid)"
        if let w = req["to_window"], !((w as? String)?.isEmpty ?? false) {
            r["window"] = w
        } else if other == nil, let win = a.win, let i = windows(a.t).firstIndex(where: { CFEqual($0, win) }) {
            r["window"] = i + 1                     // the window the drag begins in
        }
        if Self.pair(to) != nil {
            r["at"] = to
            if let of = req["to_of"] ?? req["of"] { r["of"] = of }
        } else if let s = (to as? String)?.trimmingCharacters(in: .whitespaces), !s.isEmpty {
            if Self.refShape.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil {
                r["ref"] = s
            } else {
                r["find"] = s
                if let k = req["to_kind"] { r["kind"] = k }
            }
        } else {
            throw Fail("bad_request", "to is a ref (“e14”), what the place is called (“Done”), or a point [x, y] in the last picture.")
        }
        let b = try await dragEnd(r)
        work(in: a.t.pid)                           // the app the agent works is still the one the drag began in
        return b
    }

    /// A rectangle of a screen, in points from the top-left of the main screen (as events and Accessibility count).
    static func top(_ r: CGRect) -> CGRect {
        let h = NSScreen.screens.first?.frame.height ?? r.maxY
        return CGRect(x: r.minX, y: h - r.maxY, width: r.width, height: r.height)
    }

    private func hover(_ req: [String: Any], _ usual: Double) -> Double {
        min(5, max(0.1, (req["hover"] as? NSNumber)?.doubleValue ?? usual))
    }

    /// Why letting something go at *b* needs the person's yes.
    private func dropRisk(at b: DragEnd, from other: pid_t?) -> String? {
        if let el = b.el, let why = risk(ofPressing: el, role: b.role, label: b.label) { return why }
        // Into a browser from somewhere else: a page may send what it is given.
        if other != b.t.pid, ScreenReader.browsers.contains(b.t.app.bundleIdentifier ?? "") {
            return "what is dropped on a page in \(b.t.name) may be uploaded"
        }
        return nil
    }

    // ── drag ──

    func drag(_ req: [String: Any]) async throws -> [String: Any] {
        guard allowPointer else {
            throw Fail("needs_pointer", "A drag is done with the pointer, and the pointer isn't allowed here.")
        }
        arranging = true
        defer { arranging = false }
        let a = try await dragEnd(req)
        let b = try await dragTarget(req, from: a)
        guard hypot(b.pt.x - a.pt.x, b.pt.y - a.pt.y) >= 3 else {
            throw Fail("bad_request", "The drag would end where it begins.")
        }
        guard onScreen(a.t, a.win), onScreen(b.t, b.win) else {
            throw Fail("needs_window", "A drag needs its windows on screen: show them first.")
        }
        let crosses = b.t.pid != a.t.pid || !Self.sameWindow(a.win, b.win)
        if crosses { try gate.enter(a.t.app, a.win, .act) }
        try await confirm(b.t, b.win, "drag \(a.name) to \(b.name)", dropRisk(at: b, from: a.t.pid))
        let rest = hover(req, 0.3)
        return try await withEffects(b.t, window: b.win, most: 0.8) {
            try await self.pointerDrag(a, b, hover: rest)
            return Done(say: "Dragged \(a.name) to \(b.name).", way: "pointer", log: "Dragged \(a.logName) to \(b.logName).")
        }
    }

    static func sameWindow(_ a: AXUIElement?, _ b: AXUIElement?) -> Bool {
        guard let a, let b else { return a == nil && b == nil }
        return CFEqual(a, b)
    }

    // ── drop ──

    static let maxDropFiles = 20

    /// The files a drop names, each one there and none of them one an agent never handles.
    func dropFiles(_ req: [String: Any]) throws -> [URL] {
        var names: [String] = (req["paths"] as? [Any])?.compactMap { $0 as? String } ?? []
        if let one = req["path"] as? String, !one.isEmpty { names.insert(one, at: 0) }
        names = names.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        guard !names.isEmpty else {
            throw Fail("bad_request", "Say which file to drop: path (“~/Documents/plan.pdf”), or paths for several.")
        }
        guard names.count <= Self.maxDropFiles else {
            throw Fail("bad_request", "At most \(Self.maxDropFiles) files in one drop; this names \(names.count).")
        }
        return try names.map { name in
            let url = URL(fileURLWithPath: (name as NSString).expandingTildeInPath).standardizedFileURL
            if let why = NeverList.file(url) { throw Fail("never", why) }
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw Fail("not_found", "There is no “\(name)” on this Mac.")
            }
            return url
        }
    }

    func drop(_ req: [String: Any]) async throws -> [String: Any] {
        guard allowPointer else {
            throw Fail("needs_pointer", "A file is dropped with the pointer, and the pointer isn't allowed here.")
        }
        let files = try dropFiles(req)
        var r = req
        r["path"] = nil
        r["paths"] = nil
        arranging = true
        defer { arranging = false }
        let b = try await dragEnd(r)
        guard onScreen(b.t, b.win) else { throw Fail("needs_window", "The window isn't on screen: show it first.") }
        let what = files.count == 1 ? "“\(files[0].lastPathComponent)”" : "\(files.count) files"
        try await confirm(b.t, b.win, "drop \(what) on \(b.name)", dropRisk(at: b, from: nil))
        let rest = hover(req, 0.5)
        return try await withEffects(b.t, window: b.win, most: 1.0) {
            try await self.pointerDrop(files, b, hover: rest, what: what)
            return Done(say: "Dropped \(what) on \(b.name).", way: "pointer",
                        log: "Dropped \(files.count == 1 ? "a file" : "\(files.count) files") on \(b.logName).")
        }
    }

    // ── The pointer's part ──

    private func under(_ pt: CGPoint) -> AXUIElement? {
        var hit: AXUIElement?
        guard AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(pt.x), Float(pt.y), &hit) == .success else { return nil }
        return hit
    }

    /// Is *e*'s own thing (or its window) what is at its point, and not something lying over it?
    private func holds(_ e: DragEnd) -> Bool {
        if e.free { return true }
        guard let hit = under(e.pt), AX.pid(hit) == e.t.pid else { return false }
        if let el = e.el { return isSame(hit, el) }
        if let win = e.win, let own = windowOf(hit) { return CFEqual(own, win) }
        return true
    }

    private func whatCovers(_ e: DragEnd) -> String {
        guard let hit = under(e.pt), let app = NSRunningApplication(processIdentifier: AX.pid(hit)), AX.pid(hit) != e.t.pid,
              let name = app.localizedName else { return "Something else" }
        return "A window of \(name)"
    }

    /// The app in front for the pointer's work; the answer puts back the one that was — unless the person wants
    /// the agent's window in front (Front.swift) and isn't typing: then it stays.
    private func bringFront(_ t: Target, _ win: AXUIElement?) async -> () async -> Void {
        let was = NSWorkspace.shared.frontmostApplication
        let wasFront = was?.processIdentifier == t.pid
        if !wasFront {
            AXUIElementSetAttributeValue(t.appEl, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            t.app.activate()
            let until = Date().addingTimeInterval(1.5)
            while NSWorkspace.shared.frontmostApplication?.processIdentifier != t.pid, Date() < until { await HandsCLI.nap(0.03) }
        }
        if let win { AXUIElementPerformAction(win, kAXRaiseAction as CFString) }
        await HandsCLI.nap(0.15)
        return {
            guard !wasFront, let was, !was.isTerminated, !(self.gate.store.front && !self.personBusy()) else { return }
            await HandsCLI.nap(0.15)
            AXUIElementSetAttributeValue(AXUIElementCreateApplication(was.processIdentifier), kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            was.activate()
        }
    }

    private var mayGoOn: Bool {
        !gate.store.stopped.contains(gate.agent) && !gate.paused && !(dropped?() ?? false)
    }

    /// Why a carry was broken off, as the answer to the agent.
    private func broken(_ what: String) -> Fail {
        do { try gate.general() } catch let f as Fail { return f } catch {}
        if gate.paused {
            return Fail("paused", "The person is using that window themself, so \(gate.who) is paused. \(what)")
        }
        return Fail("interrupted", "The person moved the mouse while \(gate.who) had it. \(what) Try once more when they are not using it.")
    }

    /// Button down at *a*, carried to *b*, let go. The app the drag begins in is in front for it.
    func pointerDrag(_ a: DragEnd, _ b: DragEnd, hover: Double) async throws {
        let back = await bringFront(a.t, a.win)
        guard holds(a) else {
            await back()
            throw Fail("covered", "Something else is over \(a.name) at that point; nothing was dragged.")
        }
        guard holds(b) else {
            let who = whatCovers(b)
            await back()
            throw Fail("covered", "\(who) is over \(b.name), so nothing can be dropped there; nothing was dragged. Put the two windows side by side first (show with side=left and side=right).")
        }
        let home = Synth.pointer
        let pointer = AgentPointer.shared
        let went = await pointer.travel(to: a.pt, as: gate.who,
                                        from: pointer.start(agent: gate.agent, pid: a.t.pid, window: a.win.flatMap { AX.frame($0) })) { self.mayGoOn }
        // When the person's hand is on the mouse the pointer is theirs: only the mark is taken away.
        func leave(_ fail: Fail) async -> Fail {
            let ours = went && fail.code != "interrupted"
            await pointer.back(to: ours ? home : Synth.pointer, withPointer: ours)
            await back()
            return fail
        }
        guard went, mayGoOn else { throw await leave(broken("Nothing was dragged.")) }
        do { try gate.general() } catch let f as Fail { throw await leave(f) }
        guard holds(a) else {
            throw await leave(Fail("covered", "Something else came over \(a.name); nothing was dragged."))
        }
        Synth.mouse(.leftMouseDown, at: a.pt)
        await HandsCLI.nap(0.2)
        let carried = await carry(from: a.pt, to: b.pt, hover: hover)
        guard carried else {
            // Back to where it was, and let go there: for a knob that is its old place, for a thing picked up, no drop.
            await putBack(from: Synth.pointer ?? b.pt, to: a.pt)
            Synth.mouse(.leftMouseUp, at: a.pt)
            throw await leave(broken("It was carried back to where it was and let go there; nothing was dropped."))
        }
        Synth.mouse(.leftMouseUp, at: b.pt)
        pointer.left(at: b.pt, agent: gate.agent, pid: b.t.pid, window: b.win.flatMap { AX.frame($0) })
        await HandsCLI.nap(0.1)
        await pointer.back(to: home, withPointer: true)
        await back()
    }

    /// The button is down at *from*: a first short pull (an app waits for one before it calls it a drag), the way,
    /// a moment over the place. False: the person stopped it or moved the mouse — the caller lets go.
    private func carry(from: CGPoint, to: CGPoint, hover: Double) async -> Bool {
        let pointer = AgentPointer.shared
        let len = max(1, hypot(to.x - from.x, to.y - from.y))
        var at = from
        for i in 1...4 {
            let far = min(len, CGFloat(i) * 2.5)
            let p = CGPoint(x: from.x + (to.x - from.x) / len * far, y: from.y + (to.y - from.y) / len * far)
            Synth.mouse(.leftMouseDragged, at: p, delta: CGPoint(x: p.x - at.x, y: p.y - at.y))
            at = p
            await HandsCLI.nap(0.03)
        }
        await HandsCLI.nap(0.12)
        let whole = await pointer.carry(from: at, to: to, goOn: { self.mayGoOn }) { p, d in
            Synth.mouse(.leftMouseDragged, at: p, delta: d)
        }
        guard whole else { return false }
        // The place has to notice the thing over it: it moves a hair, and waits.
        for dx in [1.0, -1.0, 0.0] {
            Synth.mouse(.leftMouseDragged, at: CGPoint(x: to.x + dx, y: to.y), delta: CGPoint(x: dx, y: 0))
            await HandsCLI.nap(0.04)
        }
        await HandsCLI.nap(hover)
        guard mayGoOn, let now = Synth.pointer, hypot(now.x - to.x, now.y - to.y) <= 28 else { return false }
        return true
    }

    private func putBack(from: CGPoint, to: CGPoint) async {
        var at = from
        for i in 1...8 {
            let t = CGFloat(i) / 8
            let p = CGPoint(x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t)
            Synth.mouse(.leftMouseDragged, at: p, delta: CGPoint(x: p.x - at.x, y: p.y - at.y))
            at = p
            await HandsCLI.nap(0.02)
        }
        await HandsCLI.nap(0.05)
    }

    /// Files from the disk, carried to *b* and let go there. The app has to take them.
    func pointerDrop(_ files: [URL], _ b: DragEnd, hover: Double, what: String) async throws {
        let back = await bringFront(b.t, b.win)
        guard holds(b) else {
            let who = whatCovers(b)
            await back()
            throw Fail("covered", "\(who) is over \(b.name) at that point; nothing was dropped.")
        }
        let home = Synth.pointer
        // The files are picked up beside the place, never on it.
        var start = home ?? CGPoint(x: b.pt.x - 160, y: b.pt.y - 120)
        if hypot(start.x - b.pt.x, start.y - b.pt.y) < 120 || under(start).map({ AX.pid($0) == b.t.pid }) == true {
            let screen = NSScreen.screens.map { Self.top($0.frame) }.first { $0.contains(b.pt) } ?? CGRect(x: 0, y: 0, width: 1200, height: 800)
            let frame = b.win.flatMap { AX.frame($0) } ?? CGRect(origin: b.pt, size: .zero)
            start = CGPoint(x: frame.minX - 60 > screen.minX + 40 ? frame.minX - 60 : min(screen.maxX - 40, frame.maxX + 60),
                            y: min(screen.maxY - 60, max(screen.minY + 60, b.pt.y)))
        }
        let pointer = AgentPointer.shared
        let source = DropSource.shared
        let went = await pointer.travel(to: start, as: gate.who,
                                        from: pointer.start(agent: gate.agent, pid: b.t.pid, window: b.win.flatMap { AX.frame($0) })) { self.mayGoOn }
        func leave(_ fail: Fail) async -> Fail {
            source.hide()
            let ours = went && fail.code != "interrupted"
            await pointer.back(to: ours ? home : Synth.pointer, withPointer: ours)
            await back()
            return fail
        }
        guard went, mayGoOn else { throw await leave(broken("Nothing was dropped.")) }
        do { try gate.general() } catch let f as Fail { throw await leave(f) }
        source.show(files, at: start)
        await HandsCLI.nap(0.12)
        Synth.mouse(.leftMouseDown, at: start)
        await HandsCLI.nap(0.2)
        guard source.began else {
            Synth.mouse(.leftMouseUp, at: start)
            throw await leave(Fail("cant", "\(what) couldn't be picked up; nothing was dropped."))
        }
        let carried = await carry(from: start, to: b.pt, hover: hover)
        source.fade()
        guard carried, holds(b) else {
            await putBack(from: Synth.pointer ?? b.pt, to: start)
            Synth.mouse(.leftMouseUp, at: start)
            _ = await source.end(within: 1.0)
            throw await leave(carried ? Fail("covered", "Something came over \(b.name); nothing was dropped.") : broken("Nothing was dropped."))
        }
        Synth.mouse(.leftMouseUp, at: b.pt)
        pointer.left(at: b.pt, agent: gate.agent, pid: b.t.pid, window: b.win.flatMap { AX.frame($0) })
        let took = await source.end(within: 2.0)
        source.hide()
        await pointer.back(to: home, withPointer: true)
        await back()
        guard let took, !took.isEmpty else {
            throw Fail("cant", "\(b.t.name) didn't take \(what) there; nothing was dropped. A file goes where the app shows it would take one: its window's content, a list, a field made for files.")
        }
    }
}

// ── The files an agent carries: this app is where the drag begins ──

/// The view a file drag begins in: a button goes down on it, and it hands the files to the system's drag.
private final class DropView: NSView, NSDraggingSource {
    var files: [URL] = [] { didSet { needsDisplay = true } }
    var began = false
    var ended: NSDragOperation?

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        guard let first = files.first else { return }
        NSWorkspace.shared.icon(forFile: first.path).draw(in: bounds.insetBy(dx: 4, dy: 4))
    }

    override func mouseDown(with event: NSEvent) {
        guard !files.isEmpty, !began else { return }
        let items = files.enumerated().map { i, url -> NSDraggingItem in
            let item = NSDraggingItem(pasteboardWriter: url as NSURL)
            let off = CGFloat(min(i, 4)) * 3
            item.setDraggingFrame(bounds.insetBy(dx: 4, dy: 4).offsetBy(dx: off, dy: -off), contents: NSWorkspace.shared.icon(forFile: url.path))
            return item
        }
        let session = beginDraggingSession(with: items, event: event, source: self)
        session.animatesToStartingPositionsOnCancelOrFail = false
        began = true
    }

    /// A copy, whatever the place offers: an agent's drop never moves the person's file away.
    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation { .copy }
    func ignoreModifierKeys(for session: NSDraggingSession) -> Bool { true }
    func draggingSession(_ session: NSDraggingSession, endedAt screenPoint: NSPoint, operation: NSDragOperation) { ended = operation }
}

@MainActor
final class DropSource {
    static let shared = DropSource()
    static let side: CGFloat = 56

    private var panel: NSPanel?
    private var view: DropView?

    var began: Bool { view?.began ?? false }

    /// The files' picture appears with its middle at *pt* (points from the top-left of the main screen).
    func show(_ files: [URL], at pt: CGPoint) {
        if panel == nil { build() }
        guard let panel, let view, let top = NSScreen.screens.first?.frame.height else { return }
        view.began = false
        view.ended = nil
        view.files = files
        panel.alphaValue = 1
        panel.setFrameOrigin(NSPoint(x: pt.x - Self.side / 2, y: top - pt.y - Self.side / 2))
        panel.orderFrontRegardless()
    }

    /// Once the files are on their way the system draws them at the pointer: the picture here goes.
    func fade() { panel?.alphaValue = 0 }

    func hide() {
        panel?.orderOut(nil)
        view?.files = []
    }

    /// What the place did with the files (nil: the system never said).
    func end(within seconds: Double) async -> NSDragOperation? {
        let until = Date().addingTimeInterval(seconds)
        while view?.ended == nil, Date() < until { await HandsCLI.nap(0.03) }
        return view?.ended
    }

    private func build() {
        let rect = NSRect(x: 0, y: 0, width: Self.side, height: Self.side)
        let p = NSPanel(contentRect: rect, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.level = .popUpMenu                        // over every window: the button has to go down on it
        p.hidesOnDeactivate = false
        p.isReleasedWhenClosed = false
        p.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
        let v = DropView(frame: rect)
        p.contentView = v
        panel = p
        view = v
    }
}
