import AppKit
import ApplicationServices

// Hands plan H2: always visible. A thin frame and a label on the window an
// agent is working (<agent> is working here · Stop), a mark where it acts —
// and the watch on the person's own input: a click, a scroll or a key of
// theirs in that window pauses the agent at once; Esc twice stops it.
//
// The frame sits just above the window it is on, not above everything: a
// window that is behind stays behind.

private final class FrameView: NSView {
    var color = NSColor.controlAccentColor
    var mark: NSRect?

    override func draw(_ dirtyRect: NSRect) {
        let path = NSBezierPath(roundedRect: bounds.insetBy(dx: 2, dy: 2), xRadius: 11, yRadius: 11)
        path.lineWidth = 3
        color.withAlphaComponent(0.9).setStroke()
        path.stroke()
        if let mark {
            let m = NSBezierPath(roundedRect: mark.insetBy(dx: -3, dy: -3), xRadius: 6, yRadius: 6)
            m.lineWidth = 2
            color.setStroke()
            m.stroke()
            color.withAlphaComponent(0.12).setFill()
            m.fill()
        }
    }
}

private final class PillButton: NSButton {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

@MainActor
final class HandsOverlay: NSObject {
    static let shared = HandsOverlay()
    /// With nothing asked for this long, the frame goes (the agent is thinking, or done).
    static let idle: TimeInterval = 6

    private weak var gate: HandsGate?
    private var frame: NSPanel?
    private var frameView: FrameView?
    private var label: NSPanel?
    private var words: NSTextField?
    private var goOn: PillButton?
    private var stopButton: PillButton?
    private var timer: Timer?
    private var lastFrame: CGRect = .zero
    private var windowID: CGWindowID = 0
    private var windowLayer = 0
    private var lookedUp = Date.distantPast
    private var markUntil = Date.distantPast
    private(set) var showing = false
    /// Presses on the label that didn't come from the real mouse.
    private(set) var turnedAway = 0

    func show(_ g: HandsGate) {
        gate = g
        if timer == nil {
            timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.place() }
            }
        }
        lookedUp = .distantPast
        place()
    }

    func hide(_ g: HandsGate) {
        guard gate === g || gate == nil else { return }
        gate = nil
        timer?.invalidate()
        timer = nil
        frame?.orderOut(nil)
        label?.orderOut(nil)
        showing = false
    }

    func refresh() {
        lookedUp = .distantPast
        place()
    }

    /// A mark where the agent acts (*rect* in screen points from the top left).
    func flash(_ rect: CGRect) {
        guard let v = frameView, let f = frame, showing, let top = NSScreen.screens.first?.frame.height else { return }
        let onScreen = NSRect(x: rect.minX, y: top - rect.maxY, width: rect.width, height: rect.height)
        v.mark = f.convertFromScreen(onScreen)
        markUntil = Date().addingTimeInterval(0.6)
        v.needsDisplay = true
    }

    /// The windows on screen, front to back, without this app's own and without the
    /// system's layers (menu bar, Dock): owner, layer, frame, id.
    static func stack() -> [(pid: pid_t, layer: Int, frame: CGRect, id: CGWindowID)] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return [] }
        return list.compactMap { w in
            guard let owner = w[kCGWindowOwnerPID as String] as? Int, pid_t(owner) != getpid(), let layer = w[kCGWindowLayer as String] as? Int,
                  layer >= 0, layer < 20, let b = w[kCGWindowBounds as String] as? [String: Any],
                  let r = CGRect(dictionaryRepresentation: b as CFDictionary), let id = w[kCGWindowNumber as String] as? Int else { return nil }
            return (pid_t(owner), layer, r, CGWindowID(id))
        }
    }

    /// Is the topmost window at *pt* the window of *pid* with that frame?
    static func isTop(_ pt: CGPoint, pid: pid_t, frame f: CGRect) -> Bool {
        guard let top = stack().first(where: { $0.frame.contains(pt) }) else { return false }
        return top.pid == pid && abs(top.frame.minX - f.minX) < 3 && abs(top.frame.minY - f.minY) < 3
    }

    /// The window-server id and layer of the window of that app with that frame.
    static func windowID(pid: pid_t, frame: CGRect) -> (id: CGWindowID, layer: Int)? {
        for w in stack() where w.pid == pid {
            let r = w.frame
            if abs(r.minX - frame.minX) < 3, abs(r.minY - frame.minY) < 3, abs(r.width - frame.width) < 3, abs(r.height - frame.height) < 3 {
                return (w.id, w.layer)
            }
        }
        return nil
    }

    private func place() {
        guard let g = gate else { return }
        if let v = frameView, v.mark != nil, Date() > markUntil {
            v.mark = nil
            v.needsDisplay = true
        }
        guard let win = g.workingWindow else {
            frame?.orderOut(nil)
            label?.orderOut(nil)
            showing = false
            return
        }
        if !g.paused, Date().timeIntervalSince(g.lastUse) > Self.idle {
            g.release()
            return
        }
        AXUIElementSetMessagingTimeout(win, 0.15)
        let minimized = (AX.attr(win, kAXMinimizedAttribute) as? Bool) ?? false
        guard !minimized, let f = AX.frame(win), f.width > 40, f.height > 40,
              let top = NSScreen.screens.first?.frame.height else {
            frame?.orderOut(nil)
            label?.orderOut(nil)
            showing = false
            return
        }
        if f != lastFrame || Date().timeIntervalSince(lookedUp) > 0.5 {
            let found = Self.windowID(pid: g.workingPid, frame: f)
            windowID = found?.id ?? 0
            windowLayer = found?.layer ?? 0
            lookedUp = Date()
            lastFrame = f
        }
        guard windowID != 0 else {
            // On another Space, or its app is hidden: nothing to draw on.
            frame?.orderOut(nil)
            label?.orderOut(nil)
            showing = false
            return
        }
        build()
        guard let frame, let label, let frameView, let words, let goOn else { return }
        let color: NSColor = g.paused ? .systemOrange : .controlAccentColor
        if frameView.color != color {
            frameView.color = color
            frameView.needsDisplay = true
        }
        let text = g.paused ? "\(g.agent) is paused — you're using this window" : "\(g.agent) is working here"
        if words.stringValue != text { words.stringValue = text }
        goOn.isHidden = !g.paused
        label.contentView?.layer?.backgroundColor = color.blended(withFraction: 0.35, of: .black)?.cgColor
        label.contentView?.layoutSubtreeIfNeeded()
        let size = label.contentView?.fittingSize ?? NSSize(width: 260, height: 26)
        let ns = NSRect(x: f.minX, y: top - f.maxY, width: f.width, height: f.height)
        frame.setFrame(ns.insetBy(dx: -4, dy: -4), display: true)
        label.setFrame(NSRect(x: ns.midX - size.width / 2, y: ns.maxY - size.height - 3, width: size.width, height: size.height), display: true)
        // Just above the window it is on, in that window's own layer: never above what covers it.
        let level = NSWindow.Level(rawValue: windowLayer)
        if frame.level != level {
            frame.level = level
            label.level = level
        }
        frame.order(.above, relativeTo: Int(windowID))
        label.order(.above, relativeTo: frame.windowNumber)
        showing = true
    }

    private func panel(_ rect: NSRect) -> NSPanel {
        let p = AskWindow(contentRect: rect, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.level = .normal
        p.hidesOnDeactivate = false
        p.isReleasedWhenClosed = false
        p.collectionBehavior = [.transient, .ignoresCycle, .fullScreenAuxiliary]
        return p
    }

    private func build() {
        guard frame == nil else { return }
        let f = panel(NSRect(x: 0, y: 0, width: 200, height: 200))
        f.ignoresMouseEvents = true
        let fv = FrameView(frame: NSRect(x: 0, y: 0, width: 200, height: 200))
        fv.autoresizingMask = [.width, .height]
        f.contentView = fv
        frame = f
        frameView = fv

        let l = panel(NSRect(x: 0, y: 0, width: 260, height: 26))
        let text = NSTextField(labelWithString: "")
        text.font = .systemFont(ofSize: 11, weight: .medium)
        text.textColor = .white
        func button(_ title: String, _ action: Selector) -> PillButton {
            let b = PillButton(title: title, target: self, action: action)
            b.isBordered = false
            b.refusesFirstResponder = true
            b.attributedTitle = NSAttributedString(string: title, attributes: [
                .foregroundColor: NSColor.white, .font: NSFont.systemFont(ofSize: 11, weight: .bold),
                .underlineStyle: NSUnderlineStyle.single.rawValue,
            ])
            return b
        }
        let go = button("Go on", #selector(goOnPressed))
        let stop = button("Stop", #selector(stopPressed))
        let row = NSStackView(views: [text, go, stop])
        row.orientation = .horizontal
        row.spacing = 10
        row.edgeInsets = NSEdgeInsets(top: 4, left: 12, bottom: 4, right: 12)
        row.wantsLayer = true
        row.layer?.cornerRadius = 9
        l.contentView = row
        label = l
        words = text
        goOn = go
        stopButton = stop
    }

    @objc private func goOnPressed() {
        guard RealInput.click else {
            turnedAway += 1
            return
        }
        gate?.goOn()
    }

    @objc private func stopPressed() {
        guard RealInput.click else {
            turnedAway += 1
            return
        }
        if let g = gate { g.store.stop(g.agent) }
    }

    /// Where the label's Stop is on screen (top-left points), for the self-test.
    var stopPoint: CGPoint? {
        guard showing, let b = stopButton, let w = b.window, let top = NSScreen.screens.first?.frame.height else { return nil }
        let r = w.convertToScreen(b.convert(b.bounds, to: nil))
        return CGPoint(x: r.midX, y: top - r.midY)
    }

    /// The frame as drawn (top-left points), for the self-test.
    var frameOnScreen: CGRect? {
        guard showing, let f = frame, f.isVisible, let top = NSScreen.screens.first?.frame.height else { return nil }
        return CGRect(x: f.frame.minX, y: top - f.frame.maxY, width: f.frame.width, height: f.frame.height)
    }
}

/// The person's own mouse and keyboard, while an agent has a window in hand.
@MainActor
final class InputWatch {
    static let shared = InputWatch()

    private struct Held {
        weak var gate: HandsGate?
    }

    private var gates: [Held] = []
    private var monitor: Any?
    private var lastEsc: TimeInterval = 0

    func add(_ g: HandsGate) {
        gates.removeAll { $0.gate == nil }
        gates.append(Held(gate: g))
        guard monitor == nil else { return }
        let mask: NSEvent.EventTypeMask = [.keyDown, .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel]
        monitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] e in
            MainActor.assumeIsolated { self?.handle(e) }
        }
    }

    /// An event as the monitor would pass it (the self-test feeds its own).
    func feed(_ e: NSEvent) { handle(e) }

    private func handle(_ e: NSEvent) {
        guard RealInput.notOurs(e) else { return }
        let live = gates.compactMap(\.gate).filter { $0.workingWindow != nil }
        guard !live.isEmpty else { return }
        if e.type == .keyDown {
            let plain = e.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty
            if e.keyCode == 53, plain, !e.isARepeat {
                if e.timestamp - lastEsc < 0.7 {
                    lastEsc = 0
                    live.forEach { $0.store.stop($0.agent) }
                    return
                }
                lastEsc = e.timestamp
            } else if !e.isARepeat {
                lastEsc = 0
            }
        }
        let how = e.type == .keyDown ? "typed" : (e.type == .scrollWheel ? "scrolled" : "clicked")
        for g in live where !g.paused && touches(e, g) { g.pause(how) }
    }

    /// Is this event the person working in the window the agent has?
    private func touches(_ e: NSEvent, _ g: HandsGate) -> Bool {
        guard let win = g.workingWindow else { return false }
        AXUIElementSetMessagingTimeout(win, 0.15)
        if e.type == .keyDown {
            guard NSWorkspace.shared.frontmostApplication?.processIdentifier == g.workingPid else { return false }
            let appEl = AXUIElementCreateApplication(g.workingPid)
            AXUIElementSetMessagingTimeout(appEl, 0.15)
            guard let focused = AX.element(appEl, kAXFocusedWindowAttribute) else { return true }
            return CFEqual(focused, win)
        }
        guard let pt = e.cgEvent?.location, let f = AX.frame(win), f.contains(pt) else { return false }
        // The topmost window under the pointer (this app's own frame and label don't count).
        return HandsOverlay.isTop(pt, pid: g.workingPid, frame: f)
    }
}
