import AppKit
import Combine
import SwiftUI

// Captain for Mac: a menu-bar app. Click its icon (or the floating button),
// or hold fn for a few seconds: it reads what's on screen and opens a panel
// beside it to send that — with what you type or say — to one of your agents.

@main
enum Main {
    static func main() {
        let args = CommandLine.arguments
        // The app people install has no command line into the screen or into acting: a flag is
        // something any program on the Mac can pass, and the app's permissions would answer it.
        // Reading and acting from the command line exist in a debug build only (swift build).
        #if !DEBUG
        let devOnly = ["--probe", "--fixture", "--hands-trial", "--survey", "--outline", "--act", "--selftest-hands", "--selftest", "--demo",
                       "--hands-link", "--selftest-link", "--selftest-record", "--selftest-voice", "--say", "--selftest-away", "--selftest-ship",
                       "--middle", "--check-keys", "--check-own-window", "--check-change", "--check-apps", "--check-aim", "--stream-test", "--panel-picture", "--settings-picture",
                       "--check-agent-menu"]
        if let flag = devOnly.first(where: args.contains) {
            FileHandle.standardError.write(Data("\(flag) exists only in a debug build (swift build).\n".utf8))
            exit(2)
        }
        #endif
        if args.contains("--probe") {
            Probe.run(args)
            return
        }
        // Hands plan H0: measuring what a window gives and which ways of acting work.
        if args.contains("--fixture") { Fixture.run(args); return }
        if args.contains("--hands-trial") { HandsProbe.trial(args); return }
        if args.contains("--survey") { HandsProbe.survey(args); return }
        if args.contains("--outline") { HandsProbe.outline(args); return }
        // Hands plan H1 + H2: the acts, from the command line. Every request passes the gate
        // (Consent.swift), here as anywhere.
        if args.contains("--act") { HandsCLI.act(args); return }
        if args.contains("--selftest-hands") { HandsCLI.selftest(args); return }
        // The buttons drawn in a picture file, and where a click at a point of it would go.
        if args.contains("--middle") { Middle.cli(args); return }
        if args.contains("--check-keys") { Keys.checkCLI(); return }
        if args.contains("--panel-picture") { PanelCheck.run(args); return }
        if args.contains("--settings-picture") { SettingsCheck.run(args); return }
        if args.contains("--check-change") { PictureChange.checkCLI(); return }
        // Pointing at the exact spot: small print read, a name's own place, a part's shape, where a click went.
        if args.contains("--check-aim") { ScreenImage.aimCheckCLI(); return }
        // The agent list opened for a second: does opening it ask the deck, and is the open list filled again?
        if args.contains("--check-agent-menu") { MainActor.assumeIsolated { AgentMenuController.openCheckCLI() }; return }
        // A stream sent to an address for some seconds: a made-up picture and tone, or a window of its own.
        if args.contains("--stream-test") { StreamTest.run(args); return }
        // An app found by what a person calls it, among the places apps are installed in.
        if args.contains("--check-apps") { Installed.checkCLI(); return }
        // Is a point on one of this app's own windows, asked off the main thread (a small window in a corner).
        if args.contains("--check-own-window") { ScreenReader.checkOwnWindowCLI(); return }
        // Hands plan H3: the channel to a deck, against the fixture (checks/channel_check.py drives it).
        if args.contains("--hands-link") { HandsCLI.link(args); return }
        if args.contains("--selftest-link") { HandsCLI.linkSelftest(); return }
        // Hands plan H7a: the recorder, against the fixture.
        if args.contains("--selftest-record") { RecordCLI.selftest(args); return }
        // Hands plan H7d: the voice (a short status, spoken).
        if args.contains("--selftest-voice") { VoiceCLI.selftest(args); return }
        if args.contains("--say") { VoiceCLI.say(args); return }
        // Hands plan H7b: away mode.
        if args.contains("--selftest-away") { AwayCLI.selftest(args); return }
        // Hands plan H8: shipping (the version, who signed it, the update note).
        if args.contains("--selftest-ship") { ShipCLI.selftest(args); return }
        // What a person or a release script can ask any build: its version and who signed it.
        if args.contains("--about") { ShipCLI.about(); return }
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        app.run()
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var status: NSStatusItem?
    private var panel: PanelController?
    private var settings: NSWindow?
    private var floating: FloatingButton?
    private let hold = HoldKeyMonitor()
    private var bag: Set<AnyCancellable> = []

    func applicationDidFinishLaunching(_ note: Notification) {
        setUp()
        // At start and a few times a day: does the deck hand out a newer Captain for Mac? (About.swift)
        Task { @MainActor in await Captain.shared.checkForUpdate() }
        Timer.scheduledTimer(withTimeInterval: 6 * 3600, repeats: true) { _ in
            Task { @MainActor in await Captain.shared.checkForUpdate() }
        }
    }

    private func setUp() {
        let captain = Captain.shared
        let prefs = Prefs.shared
        let panel = PanelController(captain: captain, prefs: prefs)
        self.panel = panel
        captain.showPanel = { [weak panel] mouse in panel?.show(near: mouse) }
        captain.hidePanel = { [weak panel] in panel?.hide() }
        captain.focusPanel = { [weak panel] in panel?.focus() }
        captain.openSettings = { [weak self] in self?.showSettings() }
        // A stream shows the window an agent is working, else the app Captain's window is about.
        GoLive.shared.working = { HandsLink.shared.workingPlace }
        GoLive.shared.picked = { Captain.shared.stagePlace }
        GoLive.shared.panelNumber = { [weak panel] in
            guard let w = panel?.panel, w.isVisible else { return 0 }
            return w.windowNumber
        }

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let b = item.button {
            b.image = NSImage(systemSymbolName: "dot.viewfinder", accessibilityDescription: "Captain")
            b.image?.isTemplate = true
            b.target = self
            b.action = #selector(statusClicked(_:))
            b.sendAction(on: [.leftMouseUp, .rightMouseUp])
            b.toolTip = "Captain — click to ask about what's on screen"
        }
        status = item

        // While an agent is working this Mac, the held key is Stop.
        hold.onFire = {
            MainActor.assumeIsolated {
                if HandsStore.shared.working != nil {
                    HandsStore.shared.stopAll()
                } else {
                    Captain.shared.trigger(held: true)
                }
            }
        }
        HandsStore.shared.$working
            .receive(on: RunLoop.main)
            .sink { [weak self] w in self?.showWorking(w) }
            .store(in: &bag)
        RecordingUI.shared.onChange = { [weak self] in self?.showWorking(HandsStore.shared.working) }
        hold.onReleaseAfterFire = { MainActor.assumeIsolated { Captain.shared.keyReleased() } }
        applyHold(prefs)
        hold.start()
        prefs.$holdKey.combineLatest(prefs.$holdSeconds)
            .receive(on: RunLoop.main)
            .sink { [weak self] _, _ in DispatchQueue.main.async { self?.applyHold(Prefs.shared) } }
            .store(in: &bag)
        prefs.$floatingButton
            .receive(on: RunLoop.main)
            .sink { [weak self] on in self?.setFloating(on) }
            .store(in: &bag)

        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--demo") {
            Demo.run(out: URL(fileURLWithPath: i + 1 < args.count ? args[i + 1] : NSTemporaryDirectory()))
            return
        }
        if args.contains("--selftest-hold") {
            SelfTest.hold()
            return
        }
        if args.contains("--selftest") {
            SelfTest.run(args)
            return
        }
        if !ScreenReader.trusted { ScreenReader.askForTrust() }
        if captain.connected {
            Task { await captain.refreshMe() }
        } else {
            captain.settingsTab = "deck"
            showSettings()
        }
    }

    /// The menu-bar icon says when an agent has this Mac in hand.
    private func showWorking(_ w: HandsStore.Working?) {
        guard let b = status?.button else { return }
        if let w {
            b.image = NSImage(systemSymbolName: w.paused ? "hand.raised" : "hand.point.up.left.fill", accessibilityDescription: "An agent is working this Mac")
            let who = HandsStore.shared.label(w.agent)
            b.toolTip = w.paused ? "\(who) is paused in \(w.app) — right-click to let it go on, or to stop it"
                : "\(who) is working in \(w.app) — right-click to stop it, or press Esc twice"
        } else if RecordingUI.shared.recording {
            b.image = NSImage(systemSymbolName: "record.circle.fill", accessibilityDescription: "Recording what you do")
            b.toolTip = "Recording what you do — right-click to stop"
        } else {
            b.image = NSImage(systemSymbolName: "dot.viewfinder", accessibilityDescription: "Captain")
            b.toolTip = "Captain — click to ask about what's on screen"
        }
        b.image?.isTemplate = true
    }

    private func applyHold(_ prefs: Prefs) {
        hold.key = prefs.holdKey
        hold.seconds = prefs.holdSeconds
    }

    private func setFloating(_ on: Bool) {
        if on {
            if floating == nil { floating = FloatingButton { MainActor.assumeIsolated { Captain.shared.trigger() } } }
            floating?.show()
        } else {
            floating?.hide()
        }
    }

    @objc private func statusClicked(_ sender: NSStatusBarButton) {
        let ev = NSApp.currentEvent
        if ev?.type == .rightMouseUp || ev?.modifierFlags.contains(.control) == true {
            showMenu()
        } else {
            Captain.shared.trigger()
        }
    }

    private func showMenu() {
        let menu = NSMenu()
        let prefs = Prefs.shared
        let hands = HandsStore.shared
        if let w = hands.working {
            if w.paused {
                let go = NSMenuItem(title: "Let \(hands.label(w.agent)) go on", action: #selector(menuGoOn(_:)), keyEquivalent: "")
                go.target = self
                go.representedObject = w.agent
                menu.addItem(go)
            }
            let stop = NSMenuItem(title: "Stop \(hands.label(w.agent))", action: #selector(menuStop), keyEquivalent: "")
            stop.target = self
            menu.addItem(stop)
            menu.addItem(.separator())
        }
        for agent in hands.stopped {
            let again = NSMenuItem(title: "Let \(hands.label(agent)) work here again", action: #selector(menuLetAgain(_:)), keyEquivalent: "")
            again.target = self
            again.representedObject = agent
            menu.addItem(again)
        }
        if !hands.stopped.isEmpty { menu.addItem(.separator()) }
        let ask = NSMenuItem(title: "Ask about the screen", action: #selector(menuAsk), keyEquivalent: "")
        ask.target = self
        menu.addItem(ask)
        if prefs.holdKey != .off {
            let hint = NSMenuItem(title: String(format: "Or hold %@ for %.1f s", prefs.holdKey.short, prefs.holdSeconds),
                                  action: nil, keyEquivalent: "")
            hint.isEnabled = false
            menu.addItem(hint)
        }
        menu.addItem(.separator())
        // Show a process once, an agent does it again (hands plan H7a).
        let steps = Recorder.shared.steps.filter { $0.kind != "open" }.count
        let record = NSMenuItem(title: RecordingUI.shared.recording ? "Stop recording (\(steps) step\(steps == 1 ? "" : "s"))" : "Record what I do",
                                action: #selector(menuRecord), keyEquivalent: "")
        record.target = self
        menu.addItem(record)
        let recs = NSMenuItem(title: "Recordings…", action: #selector(menuRecordings), keyEquivalent: "")
        recs.target = self
        menu.addItem(recs)
        let stream = NSMenuItem(title: GoLive.shared.state == .off ? "Go live…" : "End the stream", action: #selector(menuGoLive), keyEquivalent: "")
        stream.target = self
        menu.addItem(stream)
        menu.addItem(.separator())
        if Updates.shared.offer {
            let update = NSMenuItem(title: "Captain for Mac \(Updates.shared.served) is ready…", action: #selector(menuAbout), keyEquivalent: "")
            update.target = self
            menu.addItem(update)
        }
        let deck = NSMenuItem(title: "Open Flight Deck", action: #selector(menuDeck), keyEquivalent: "")
        deck.target = self
        menu.addItem(deck)
        let set = NSMenuItem(title: "Settings…", action: #selector(menuSettings), keyEquivalent: ",")
        set.target = self
        menu.addItem(set)
        menu.addItem(.separator())
        menu.addItem(NSMenuItem(title: "Quit Captain", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        status?.menu = menu
        status?.button?.performClick(nil)
        status?.menu = nil
    }

    @objc private func menuStop() { HandsStore.shared.stopAll() }
    @objc private func menuGoOn(_ sender: NSMenuItem) {
        if let agent = sender.representedObject as? String { HandsLink.shared.goOn(agent) }
    }
    @objc private func menuLetAgain(_ sender: NSMenuItem) {
        if let agent = sender.representedObject as? String { HandsStore.shared.letAgain(agent) }
    }

    @objc private func menuAsk() { Captain.shared.trigger() }
    @objc private func menuDeck() { Captain.shared.openDeck() }
    @objc private func menuSettings() { showSettings() }
    @objc private func menuRecord() {
        if RecordingUI.shared.recording { RecordingUI.shared.stop() } else { RecordingUI.shared.start() }
    }

    @objc private func menuAbout() {
        Captain.shared.settingsTab = "about"
        showSettings()
    }

    @objc private func menuGoLive() {
        let live = GoLive.shared
        if live.state != .off {
            live.stop()
        } else if live.begin() {
            Captain.shared.showPanel?(nil)
        } else {
            Captain.shared.settingsTab = "live"
            showSettings()
        }
    }

    @objc private func menuRecordings() {
        Captain.shared.settingsTab = "recordings"
        showSettings()
    }

    func showSettings() {
        if settings == nil {
            let host = NSHostingController(rootView: SettingsView().environmentObject(Captain.shared).environmentObject(Prefs.shared))
            host.sizingOptions = []          // the person sizes it; a long page scrolls
            let w = NSWindow(contentViewController: host)
            w.title = "Captain Settings"
            w.styleMask = [.titled, .closable, .miniaturizable, .resizable]
            w.isReleasedWhenClosed = false
            w.contentMinSize = SettingsSize.least
            w.setContentSize(SettingsSize.usual)
            w.center()
            w.setFrameAutosaveName("CaptainSettings")
            settings = w
        }
        NSApp.activate(ignoringOtherApps: true)
        settings?.makeKeyAndOrderFront(nil)
    }
}

// ── The panel window ─────────────────────────────────────────────────

final class CaptainPanel: NSPanel {
    var onEscape: (() -> Void)?
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
    override func cancelOperation(_ sender: Any?) { onEscape?() }
}

@MainActor
final class PanelController: NSObject, NSWindowDelegate {
    let panel: CaptainPanel
    private var top: CGFloat?

    init(captain: Captain, prefs: Prefs) {
        panel = CaptainPanel(contentRect: NSRect(x: 0, y: 0, width: PanelSize.width, height: prefs.panelHeight),
                             styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView],
                             backing: .buffered, defer: false)
        super.init()
        panel.isMovableByWindowBackground = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.delegate = self
        panel.onEscape = { MainActor.assumeIsolated { Captain.shared.close() } }
        let host = NSHostingController(rootView: PanelView().environmentObject(captain).environmentObject(prefs))
        // The window is as wide as it is and as tall as the person made it: what is in it never resizes it.
        host.sizingOptions = []
        panel.contentViewController = host
        panel.setContentSize(NSSize(width: PanelSize.width, height: prefs.panelHeight))
        panel.contentView?.wantsLayer = true
        panel.contentView?.layer?.cornerRadius = 14
        panel.contentView?.layer?.masksToBounds = true
    }

    /// Beside the pointer's screen edge that's farther from it, top third.
    func show(near mouse: CGPoint?) {
        if let mouse, !panel.isVisible {
            let h = NSScreen.screens.first?.frame.height ?? 0
            let cocoa = NSPoint(x: mouse.x, y: h - mouse.y)
            let screen = NSScreen.screens.first { $0.frame.contains(cocoa) } ?? NSScreen.main ?? NSScreen.screens[0]
            let vf = screen.visibleFrame
            let w = PanelSize.width
            let x = cocoa.x > vf.midX ? vf.minX + 24 : vf.maxX - w - 24
            let topY = vf.maxY - 60
            top = topY
            // As tall as the person left it, or as this screen has room for under where it opens.
            let tall = PanelSize.kept(Prefs.shared.panelHeight, room: topY - vf.minY - 12)
            panel.setFrame(NSRect(x: x, y: topY - tall, width: w, height: tall), display: true)
        }
        panel.orderFrontRegardless()
    }

    /// The keyboard to the panel (the app it came from stays the active one).
    func focus() {
        panel.orderFrontRegardless()
        panel.makeKey()
    }

    func hide() {
        panel.orderOut(nil)
    }

    func windowDidResize(_ notification: Notification) {
        // Grow downwards: the top stays where it was put.
        guard let top else { return }
        let f = panel.frame
        if abs(f.maxY - top) > 0.5 {
            panel.setFrameOrigin(NSPoint(x: f.minX, y: top - f.height))
        }
    }

    func windowDidMove(_ notification: Notification) {
        top = panel.frame.maxY
    }
}

/// How big Captain's window is. Its width is fixed; its height is the person's: they drag the lower edge, and
/// that height is kept. Nothing in the window changes either by itself.
enum PanelSize {
    static let width: CGFloat = 460
    static let usual: Double = 560
    static let least: Double = 360

    /// A height asked for, kept to what a window can be: never under *least*, never over the *room* there is.
    static func kept(_ height: Double, room: Double) -> Double {
        let h = height.isFinite && height > 0 ? height : usual
        return max(least, min(h, max(least, room)))
    }

    /// The height after a drag of the lower edge: *down* points further down the screen make it that much taller.
    static func dragged(from height: Double, down: Double, room: Double) -> Double { kept(height + down, room: room) }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        add("Captain's window is as tall as the person made it, within what a screen has room for",
            kept(700, room: 900) == 700 && kept(700, room: 500) == 500 && kept(100, room: 900) == least && kept(0, room: 900) == usual
                && kept(.nan, room: 900) == usual && kept(700, room: 200) == least)
        add("…and dragging its lower edge down makes it taller, up shorter, by as much as the pointer went",
            dragged(from: 500, down: 120, room: 900) == 620 && dragged(from: 500, down: -80, room: 900) == 420
                && dragged(from: 500, down: -400, room: 900) == least && dragged(from: 500, down: 4000, room: 900) == 900)
        add("the box under a run is as tall as its words need, never an empty half of the window",
            TaskBox.height(for: "", size: 14) == 22.2 && TaskBox.height(for: "one\ntwo\nthree", size: 14) > 50
                && TaskBox.height(for: String(repeating: "word ", count: 30), size: 14) > 50
                && TaskBox.height(for: String(repeating: "a\n", count: 40), size: 14) == 130, note: "\(TaskBox.height(for: "", size: 14))")
        return out
    }
}

/// The lower edge of Captain's window: dragged, it changes the window's height (the top stays where it is).
struct PanelGrip: NSViewRepresentable {
    func makeNSView(context: Context) -> GripView { GripView() }
    func updateNSView(_ v: GripView, context: Context) {}

    final class GripView: NSView {
        private var startHeight: CGFloat = 0
        private var startY: CGFloat = 0
        private var top: CGFloat = 0

        override var mouseDownCanMoveWindow: Bool { false }
        override func resetCursorRects() { addCursorRect(bounds, cursor: .resizeUpDown) }
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

        override func mouseDown(with event: NSEvent) {
            guard let w = window else { return }
            startHeight = w.frame.height
            startY = NSEvent.mouseLocation.y
            top = w.frame.maxY
        }

        override func mouseDragged(with event: NSEvent) {
            guard let w = window else { return }
            let floor = (w.screen ?? NSScreen.main)?.visibleFrame.minY ?? 0
            let h = PanelSize.dragged(from: startHeight, down: startY - NSEvent.mouseLocation.y, room: top - floor - 4)
            w.setFrame(NSRect(x: w.frame.minX, y: top - h, width: w.frame.width, height: h), display: true)
        }

        override func mouseUp(with event: NSEvent) {
            guard let w = window else { return }
            Prefs.shared.panelHeight = Double(w.frame.height)
        }
    }
}

// ── The floating button ──────────────────────────────────────────────

final class FloatingButton {
    private let panel: NSPanel
    private let side: CGFloat = 44

    init(onClick: @escaping () -> Void) {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: side, height: side),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isReleasedWhenClosed = false
        let v = FloatingView(frame: NSRect(x: 0, y: 0, width: side, height: side))
        v.onClick = onClick
        v.onMoved = { origin in
            UserDefaults.standard.set(NSStringFromPoint(origin), forKey: "floatingOrigin")
        }
        panel.contentView = v
        if let s = UserDefaults.standard.string(forKey: "floatingOrigin") {
            panel.setFrameOrigin(NSPointFromString(s))
        } else if let vf = NSScreen.main?.visibleFrame {
            panel.setFrameOrigin(NSPoint(x: vf.maxX - side - 16, y: vf.midY))
        }
    }

    func show() { panel.orderFrontRegardless() }
    func hide() { panel.orderOut(nil) }
}

final class FloatingView: NSView {
    var onClick: (() -> Void)?
    var onMoved: ((NSPoint) -> Void)?
    private var downAt: NSPoint?
    private var startOrigin: NSPoint?
    private var dragged = false
    private var hovering = false

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: bounds, options: [.mouseEnteredAndExited, .activeAlways], owner: self))
    }

    override func mouseEntered(with event: NSEvent) { hovering = true; needsDisplay = true }
    override func mouseExited(with event: NSEvent) { hovering = false; needsDisplay = true }

    override func draw(_ dirtyRect: NSRect) {
        let r = bounds.insetBy(dx: 2, dy: 2)
        NSColor(calibratedRed: 0.13, green: 0.12, blue: 0.2, alpha: hovering ? 0.95 : 0.82).setFill()
        NSBezierPath(ovalIn: r).fill()
        NSColor(calibratedRed: 0.55, green: 0.45, blue: 1.0, alpha: 0.9).setStroke()
        let ring = NSBezierPath(ovalIn: r.insetBy(dx: 1, dy: 1))
        ring.lineWidth = 1.5
        ring.stroke()
        if let icon = NSApp.applicationIconImage {
            icon.draw(in: r.insetBy(dx: 7, dy: 7))
        }
    }

    override func mouseDown(with event: NSEvent) {
        downAt = NSEvent.mouseLocation
        startOrigin = window?.frame.origin
        dragged = false
    }

    override func mouseDragged(with event: NSEvent) {
        guard let downAt, let startOrigin, let window else { return }
        let now = NSEvent.mouseLocation
        let dx = now.x - downAt.x, dy = now.y - downAt.y
        if abs(dx) + abs(dy) > 3 { dragged = true }
        if dragged { window.setFrameOrigin(NSPoint(x: startOrigin.x + dx, y: startOrigin.y + dy)) }
    }

    override func mouseUp(with event: NSEvent) {
        if dragged {
            if let o = window?.frame.origin { onMoved?(o) }
        } else {
            onClick?()
        }
        downAt = nil
        dragged = false
    }
}

// ── --probe: read the screen once and print it (for checking the reader) ──

enum Probe {
    static func run(_ args: [String]) {
        let delay = args.firstIndex(of: "--probe").flatMap { i in i + 1 < args.count ? Double(args[i + 1]) : nil } ?? 2
        let shot = args.firstIndex(of: "--shot").flatMap { i in i + 1 < args.count ? ScreenshotMode(rawValue: args[i + 1]) : nil } ?? .off
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            Task { @MainActor in
                let prefs = Prefs.shared
                let wanted = args.firstIndex(of: "--app").flatMap { i in i + 1 < args.count ? args[i + 1] : nil }
                let front = wanted.map { id in NSWorkspace.shared.runningApplications.first { $0.bundleIdentifier == id } }
                    ?? NSWorkspace.shared.frontmostApplication
                var out: [String: Any] = ["trusted": ScreenReader.trusted, "screen_recording": ScreenImage.allowed]
                guard let front else {
                    print(json(out))
                    exit(0)
                }
                let mouse = Captain.mouseTopLeft()
                let reader = ScreenReader()
                let started = Date()
                var cap = reader.capture(app: front, mouse: mouse, prefs: prefs)
                out["read_ms"] = Int(Date().timeIntervalSince(started) * 1000)
                if shot != .off, let img = await ScreenImage.capture(mode: shot, pid: cap.pid, windowFrame: cap.windowFrame, pointer: mouse) {
                    out["screenshot"] = "\(img.width)x\(img.height)"
                    if args.contains("--ocr") {
                        let t0 = Date()
                        let mode = args.firstIndex(of: "--ocr").flatMap { i in i + 1 < args.count ? args[i + 1] : nil } ?? "accurate"
                        let text = ScreenImage.ocr(img, mode: mode)
                        out["ocr_mode"] = mode
                        out["ocr_ms"] = Int(Date().timeIntervalSince(t0) * 1000)
                        out["ocr_chars"] = text.count
                        out["ocr_head"] = String(text.prefix(400))
                    }
                    cap.screenshot = ScreenImage.png(img)
                }
                out["app"] = cap.appName
                out["bundle"] = cap.bundleID
                out["window"] = cap.windowTitle
                out["url"] = cap.url
                out["selection"] = String(cap.selection.prefix(400))
                out["selection_from"] = cap.selectionFrom
                out["visible_chars"] = cap.visibleText.count
                out["more_chars"] = cap.moreText.count
                out["visible_head"] = String(cap.visibleText.prefix(600))
                if let p = cap.pointer {
                    out["pointer"] = ["x": Int(p.x), "y": Int(p.y), "app": p.app, "role": p.role, "text": p.text,
                                      "near": String(p.near.prefix(300))]
                }
                out["notes"] = cap.notes
                out["timings"] = cap.timings
                out["stats"] = cap.stats
                if args.contains("--doc") {
                    print(ScreenDoc.markdown(cap, screenText: true, selection: true, pointer: true))
                }
                print(json(out))
                exit(0)
            }
        }
        app.run()
    }

    static func json(_ o: Any) -> String {
        guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys]) else { return "{}" }
        return String(data: d, encoding: .utf8) ?? "{}"
    }
}
