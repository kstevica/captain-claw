import AppKit
import CoreGraphics

// The agent's pointer. When an agent has to click with the real pointer (a
// thing that takes no press, a place known only by picture), the pointer
// doesn't jump there: it travels, in a second or so, wearing a mark of its
// own — a larger pointer in Captain's colour with the agent's name — so the
// person sees who is moving it and where it is going. After the click it
// stays where the agent left it: the pointer is one, and where the agent
// last had it is where it is.
//
// Its first move in an app starts where the person has the mouse. Every move
// after that starts where the agent itself last had the pointer in that app's
// window: that is where the pointer still is, unless the person moved the
// mouse meanwhile, and then the real pointer is put there first. What the
// person sees is one hand going from one thing to the next.
//
// How fast it travels is the person's choice (Settings › Hands): slow,
// normal or fast.
//
// The person's mouse wins: if they move it while the pointer travels, the
// real pointer is left to them and only the mark goes on to the target.

/// The mark: a pointer shape and the agent's name.
private final class PointerMarkView: NSView {
    var name = "" { didSet { needsDisplay = true } }
    static let colour = NSColor(calibratedRed: 0.86, green: 0.0, blue: 0.55, alpha: 1)
    static let font = NSFont.systemFont(ofSize: 11, weight: .semibold)

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        // The pointer: the tip at the view's top-left corner, larger than the system's so it shows around it.
        let s: CGFloat = 1.75
        let pts: [(CGFloat, CGFloat)] = [(0, 0), (0, 16), (4.2, 12.4), (7, 18.6), (9.6, 17.4), (6.8, 11.4), (11.6, 11.4)]
        let arrow = NSBezierPath()
        for (i, p) in pts.enumerated() {
            let q = NSPoint(x: 1 + p.0 * s, y: 1 + p.1 * s)
            if i == 0 { arrow.move(to: q) } else { arrow.line(to: q) }
        }
        arrow.close()
        arrow.lineJoinStyle = .round
        NSColor.white.setStroke()
        arrow.lineWidth = 3
        arrow.stroke()
        Self.colour.setFill()
        arrow.fill()
        guard !name.isEmpty else { return }
        let attrs: [NSAttributedString.Key: Any] = [.font: Self.font, .foregroundColor: NSColor.white]
        let size = (name as NSString).size(withAttributes: attrs)
        let pill = NSRect(x: 22, y: 26, width: size.width + 14, height: size.height + 5)
        let back = NSBezierPath(roundedRect: pill, xRadius: pill.height / 2, yRadius: pill.height / 2)
        Self.colour.setFill()
        back.fill()
        NSColor.white.withAlphaComponent(0.9).setStroke()
        back.lineWidth = 1
        back.stroke()
        (name as NSString).draw(at: NSPoint(x: pill.minX + 7, y: pill.minY + 2), withAttributes: attrs)
    }
}

/// How fast the agent's pointer travels. Normal is the pace it always had; slow is half that speed, fast one and
/// a half times.
enum PointerSpeed: String, CaseIterable, Identifiable {
    case slow, normal, fast

    var id: String { rawValue }
    var label: String {
        switch self {
        case .slow: return "Slow"
        case .normal: return "Normal"
        case .fast: return "Fast"
        }
    }
    /// The speed, as a part of the normal one: a way takes the normal time divided by this.
    var factor: Double {
        switch self {
        case .slow: return 0.5
        case .normal: return 1
        case .fast: return 1.5
        }
    }
}

@MainActor
final class AgentPointer {
    static let shared = AgentPointer()

    /// How long the way there takes at normal speed: a short hop the least, across the screen the most.
    nonisolated static let seconds: ClosedRange<Double> = 1.0...1.6
    /// The speed the person chose (Settings › Hands).
    var speed: PointerSpeed { HandsStore.shared.pointerSpeed }
    /// A move that begins on its target (the agent presses the same thing again): there is no way to watch, only
    /// the mark to be seen there for a moment.
    var staySeconds = 0.3
    /// A pause on the target after the click, so the eye catches where it landed.
    var restSeconds = 0.2

    private var panel: NSPanel?
    private var mark: PointerMarkView?
    private(set) var showing = false
    /// The places the mark was put on its last way there (the self-test reads them).
    private(set) var lastPath: [CGPoint] = []
    /// The person moved their mouse on the last way: the real pointer was left to them.
    private(set) var lastGaveWay = false
    /// Where the last way began, when that was the agent's own last place and not the real pointer's.
    private(set) var lastBegan: CGPoint?
    /// A button is held and something is being carried (the self-test waits for this).
    private(set) var carrying = false

    // ── Where the agent left it ──

    /// Where an agent last had the pointer in an app.
    struct Spot: Equatable {
        /// On screen, in points from the top-left of the main screen (as events give them).
        var point: CGPoint
        /// That app's window then: a window moved since takes the place along.
        var window: CGRect?
        var at: Date
    }

    /// A place left longer ago than this was an earlier piece of work: the next move starts at the real pointer.
    nonisolated static let keeps: TimeInterval = 300
    private var spots: [String: Spot] = [:]

    /// The agent did something with the pointer at *pt* in the app *pid* (its window's frame, when it has one).
    func left(at pt: CGPoint, agent: String, pid: pid_t, window: CGRect?) {
        spots["\(agent)|\(pid)"] = Spot(point: pt, window: window, at: Date())
    }

    /// Where this agent's next move in that app begins, or nil: then it begins where the real pointer is.
    func start(agent: String, pid: pid_t, window: CGRect?) -> CGPoint? {
        guard let spot = spots["\(agent)|\(pid)"] else { return nil }
        return Self.place(of: spot, in: window, now: Date(), screens: NSScreen.screens.map { ScreenReader.topLeft($0.frame) })
    }

    func forgetSpots() { spots = [:] }

    /// The place *spot* is at now: carried along with a window that moved, nil when it is too old, no longer in
    /// the window (it shrank, or is another one), not known to be in it, or off every screen.
    nonisolated static func place(of spot: Spot, in window: CGRect?, now: Date, screens: [CGRect]) -> CGPoint? {
        guard now.timeIntervalSince(spot.at) <= keeps, now >= spot.at.addingTimeInterval(-1) else { return nil }
        var p = spot.point
        switch (spot.window, window) {
        case let (was?, here?):
            p = CGPoint(x: here.minX + (p.x - was.minX), y: here.minY + (p.y - was.minY))
            guard here.contains(p) else { return nil }
        case (nil, nil):
            break
        default:
            return nil
        }
        return screens.contains { $0.contains(p) } ? p : nil
    }

    func duration(from a: CGPoint, to b: CGPoint) -> Double {
        Self.duration(from: a, to: b, at: speed)
    }

    nonisolated static func duration(from a: CGPoint, to b: CGPoint, at speed: PointerSpeed) -> Double {
        let far = min(1, hypot(b.x - a.x, b.y - a.y) / 1400)
        return (seconds.lowerBound + (seconds.upperBound - seconds.lowerBound) * far) / speed.factor
    }

    /// The pointer travels to *pt* as *who*: from *start* (where this agent last had it in that app; the real
    /// pointer is put there first), else from where it is. *goOn* is asked along the way: false ends it.
    /// True: the real pointer went along and is at *pt*. False: it didn't (the person took it, or the way was ended).
    @discardableResult
    func travel(to pt: CGPoint, as who: String, from start: CGPoint? = nil, goOn: () -> Bool = { true }) async -> Bool {
        var from = Synth.pointer ?? pt
        lastPath = []
        lastGaveWay = false
        lastBegan = nil
        if let start, hypot(start.x - from.x, start.y - from.y) > 3 {
            Synth.move(to: start)
            await HandsCLI.nap(0.03)
            from = start
            lastBegan = start
        }
        show(at: from, name: who)
        let onIt = hypot(pt.x - from.x, pt.y - from.y) < 4
        let ours = await glide(from: from, to: pt, seconds: onIt ? staySeconds : duration(from: from, to: pt), record: true, goOn: goOn)
        lastGaveWay = !ours
        return ours
    }

    /// The act is over: a moment for the eye, and the mark goes. The real pointer stays where it is — where the
    /// agent left it, or in the person's hand when they took it on the way.
    func done() async {
        defer { hide() }
        guard showing else { return }
        await HandsCLI.nap(restSeconds)
    }

    /// The agent's place in that app is no longer known (it left the pointer outside the window).
    func forget(agent: String, pid: pid_t) {
        spots["\(agent)|\(pid)"] = nil
    }

    func hide() {
        panel?.orderOut(nil)
        showing = false
    }

    /// A button is held at *from* and the pointer carries what it holds to *to*. *put* moves the real pointer (the
    /// caller's own events: it knows which button). False: it was ended (*goOn*), or the person's hand moved the
    /// mouse — a held button can't be shared, so the caller lets go.
    func carry(from: CGPoint, to: CGPoint, goOn: () -> Bool, put: (CGPoint, CGPoint) -> Void) async -> Bool {
        carrying = true
        defer { carrying = false }
        let seconds = duration(from: from, to: to) * 0.8
        let steps = max(1, Int(seconds * 60))
        var last = from
        for i in 1...steps {
            guard goOn() else { return false }
            if i > 2, let now = Synth.pointer, hypot(now.x - last.x, now.y - last.y) > 28 {
                lastGaveWay = true
                return false
            }
            let t = Double(i) / Double(steps)
            let e = t * t * (3 - 2 * t)
            let p = CGPoint(x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e)
            place(p)
            lastPath.append(p)
            put(p, CGPoint(x: p.x - last.x, y: p.y - last.y))
            last = p
            await HandsCLI.nap(seconds / Double(steps))
        }
        return true
    }

    /// The arithmetic of the agent's own place, checked with no pointer moved.
    nonisolated static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool) { out.append((name, ok, "")) }
        let t0 = Date(timeIntervalSince1970: 1_000_000)
        let screens = [CGRect(x: 0, y: 0, width: 1440, height: 900), CGRect(x: 1440, y: 0, width: 1920, height: 1080)]
        let win = CGRect(x: 100, y: 80, width: 800, height: 600)
        let spot = Spot(point: CGPoint(x: 400, y: 300), window: win, at: t0)
        let bare = Spot(point: CGPoint(x: 50, y: 60), window: nil, at: t0)
        let soon = t0.addingTimeInterval(20)
        func at(_ s: Spot, _ w: CGRect?, _ now: Date) -> CGPoint? { place(of: s, in: w, now: now, screens: screens) }
        // (Each comparison on a line of its own: a long row of them takes the compiler minutes to type.)
        let same: CGPoint? = at(spot, win, soon)
        add("the agent's next move begins where it last had the pointer", same == CGPoint(x: 400, y: 300))
        let moved: CGPoint? = at(spot, win.offsetBy(dx: 1500, dy: 40), soon)
        add("a window that was moved takes that place along", moved == CGPoint(x: 1900, y: 340))
        let shrunk: CGPoint? = at(spot, CGRect(x: 100, y: 80, width: 250, height: 600), soon)
        add("a window made smaller than that place: the move begins at the real pointer", shrunk == nil)
        let old: CGPoint? = at(spot, win, t0.addingTimeInterval(keeps + 1))
        let fresh: CGPoint? = at(spot, win, t0.addingTimeInterval(keeps - 1))
        var ok = old == nil
        ok = ok && fresh != nil
        add("a place left long ago is not gone back to", ok)
        let off: CGPoint? = at(spot, win.offsetBy(dx: 5000, dy: 0), soon)
        add("a window carried off every screen: not there", off == nil)
        let kept: CGPoint? = at(bare, nil, soon)
        let other: CGPoint? = at(bare, win, soon)
        let lost: CGPoint? = at(spot, nil, soon)
        ok = kept == CGPoint(x: 50, y: 60)
        ok = ok && other == nil
        ok = ok && lost == nil
        add("a place with no window is kept as it is, and never matched to a window", ok)
        // The speed: normal is the pace it had, slow half of it, fast one and a half times.
        let a = CGPoint(x: 0, y: 0)
        let near = CGPoint(x: 10, y: 0)
        let far = CGPoint(x: 3000, y: 0)
        func took(_ to: CGPoint, _ s: PointerSpeed) -> Double { duration(from: a, to: to, at: s) }
        ok = abs(took(near, .normal) - 1.0) < 0.01
        ok = ok && abs(took(far, .normal) - 1.6) < 0.001
        add("at normal speed a way takes what it always took: a second for a hop, 1.6 across the screen", ok)
        ok = abs(took(far, .slow) - 3.2) < 0.001
        ok = ok && abs(took(far, .fast) - 1.6 / 1.5) < 0.001
        ok = ok && abs(took(near, .slow) - 2 * took(near, .normal)) < 0.001
        add("slow is half the speed (twice the time), fast one and a half times (two thirds of the time)", ok)
        ok = PointerSpeed(rawValue: "fast") == .fast
        ok = ok && PointerSpeed(rawValue: "") == nil
        ok = ok && PointerSpeed.allCases.map(\.label) == ["Slow", "Normal", "Fast"]
        add("the three speeds are kept by name", ok)
        return out
    }

    #if DEBUG
    /// The mark as a PNG, on a grey ground (a check looks at it; nothing is shown).
    static func picture(name: String) -> Data? {
        let v = PointerMarkView(frame: NSRect(x: 0, y: 0, width: 240, height: 52))
        v.name = name
        guard let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return nil }
        let img = NSImage(size: v.bounds.size)
        img.lockFocus()
        NSColor(white: 0.93, alpha: 1).setFill()
        v.bounds.fill()
        img.unlockFocus()
        v.cacheDisplay(in: v.bounds, to: rep)
        let out = NSImage(size: v.bounds.size)
        out.lockFocus()
        NSColor(white: 0.93, alpha: 1).setFill()
        v.bounds.fill()
        rep.draw(in: v.bounds)
        out.unlockFocus()
        return out.tiffRepresentation.flatMap { NSBitmapImageRep(data: $0)?.representation(using: .png, properties: [:]) }
    }
    #endif

    // ── The way ──

    private func glide(from: CGPoint, to: CGPoint, seconds: Double, record: Bool, goOn: () -> Bool) async -> Bool {
        var ours = true
        var last = from
        let steps = max(1, Int(seconds * 60))
        for i in 1...steps {
            guard goOn() else { return false }
            // Where is the real pointer? Far from where it was put: the person's hand is on the mouse, and it is theirs.
            if ours, i > 2, let now = Synth.pointer, hypot(now.x - last.x, now.y - last.y) > 28 { ours = false }
            let t = Double(i) / Double(steps)
            let e = t * t * (3 - 2 * t)                         // slow, fast, slow
            let p = CGPoint(x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e)
            place(p)
            if record { lastPath.append(p) }
            if ours {
                Synth.move(to: p)
                last = p
            }
            await HandsCLI.nap(seconds / Double(steps))
        }
        return ours
    }

    // ── The mark ──

    private func show(at pt: CGPoint, name: String) {
        if panel == nil { build() }
        mark?.name = name
        place(pt)
        panel?.orderFrontRegardless()
        showing = true
    }

    /// *pt* in screen points from the top-left of the main screen (as events give them). The mark's tip sits just
    /// beside the point, so the point itself stays the app's: what is under it can still be found and clicked.
    private func place(_ pt: CGPoint) {
        guard let panel, let top = NSScreen.screens.first?.frame.height else { return }
        let size = panel.frame.size
        panel.setFrameOrigin(NSPoint(x: pt.x + 1, y: top - (pt.y + 1) - size.height))
    }

    private func build() {
        let rect = NSRect(x: 0, y: 0, width: 240, height: 52)
        let p = NSPanel(contentRect: rect, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.ignoresMouseEvents = true                             // never in the way of a click, the agent's or the person's
        p.level = .screenSaver                                  // above every window and menu: it is seen wherever it goes
        p.hidesOnDeactivate = false
        p.isReleasedWhenClosed = false
        p.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
        let v = PointerMarkView(frame: rect)
        p.contentView = v
        panel = p
        mark = v
    }
}
