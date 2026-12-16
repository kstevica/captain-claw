import AppKit
import CoreGraphics

// The agent's pointer. When an agent has to click with the real pointer (a
// thing that takes no press, a place known only by picture), the pointer
// doesn't jump there: it travels, in a second or so, wearing a mark of its
// own — a larger pointer in Captain's colour with the agent's name — so the
// person sees who is moving it and where it is going. After the click it
// travels back to where the person had it.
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

@MainActor
final class AgentPointer {
    static let shared = AgentPointer()

    /// How long the way there takes: a short hop the least, across the screen the most.
    var seconds: ClosedRange<Double> = 1.0...1.6
    /// The way back to where the person had the pointer.
    var backSeconds = 0.4
    /// A pause on the target after the click, so the eye catches where it landed.
    var restSeconds = 0.2

    private var panel: NSPanel?
    private var mark: PointerMarkView?
    private(set) var showing = false
    /// The places the mark was put on its last way there (the self-test reads them).
    private(set) var lastPath: [CGPoint] = []
    /// The person moved their mouse on the last way: the real pointer was left to them.
    private(set) var lastGaveWay = false
    /// A button is held and something is being carried (the self-test waits for this).
    private(set) var carrying = false

    func duration(from a: CGPoint, to b: CGPoint) -> Double {
        let far = min(1, hypot(b.x - a.x, b.y - a.y) / 1400)
        return seconds.lowerBound + (seconds.upperBound - seconds.lowerBound) * far
    }

    /// The pointer travels from where it is to *pt* as *who*. *goOn* is asked along the way: false ends it.
    /// True: the real pointer went along and is at *pt*. False: it didn't (the person took it, or the way was ended).
    @discardableResult
    func travel(to pt: CGPoint, as who: String, goOn: () -> Bool = { true }) async -> Bool {
        let from = Synth.pointer ?? pt
        lastPath = []
        lastGaveWay = false
        show(at: from, name: who)
        let ours = await glide(from: from, to: pt, seconds: duration(from: from, to: pt), record: true, goOn: goOn)
        lastGaveWay = !ours
        return ours
    }

    /// Back to *home* after the click, and the mark goes. *withPointer*: the real pointer goes along.
    func back(to home: CGPoint?, withPointer: Bool) async {
        defer { hide() }
        guard let home, showing else { return }
        await HandsCLI.nap(restSeconds)
        guard withPointer, let from = Synth.pointer else {
            // The person has the pointer: only the mark is taken away.
            return
        }
        _ = await glide(from: from, to: home, seconds: backSeconds, record: false, goOn: { true })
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
