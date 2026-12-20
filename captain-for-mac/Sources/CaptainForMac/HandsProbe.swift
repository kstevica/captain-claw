import AppKit
import ApplicationServices
import SwiftUI
import WebKit

// Hands plan H0 — measure before building:
//   --fixture --state <file>     a window of known controls that writes down what happened to it
//   --hands-trial                opens that window (its own process) and tries each way of acting
//                                on it: in the back, minimized, hidden, in front
//   --survey <bundle,…> [--launch]   reads each app's front window and counts (numbers only, no text)
//   --outline <bundle>           prints a window's outline as an agent would read it
// With --chrome the trial also opens the same web page in a Chrome of its own
// (a throwaway profile, never the person's), the stand-in for Electron apps.

// ── The fixture ──────────────────────────────────────────────────────

enum Fixture {
    static var delegate: FixtureDelegate?

    static func run(_ args: [String]) {
        let path = HandsProbe.arg(args, "--state") ?? NSTemporaryDirectory() + "captain-fixture.json"
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let d = FixtureDelegate(path: path)
        d.canvasAtStart = args.contains("--canvas")
        delegate = d
        app.delegate = d
        app.run()
    }
}

/// The web controls: the page says what happened to it in its title (read
/// from outside) and, in the fixture's own web view, to the app.
let fixturePage = """
<!doctype html><meta charset="utf-8"><title>FX {}</title>
<body style="font:14px system-ui;margin:10px">
<button id="b" onclick="bump('press')">Web press</button>
<label><input type="checkbox" id="c" onchange="put('tick', this.checked)">Web tick</label>
<a href="#" id="l" onclick="bump('link'); return false">Web link</a><br><br>
<input id="i" aria-label="Web input" oninput="put('input', this.value)" style="width:300px"><br><br>
<textarea id="t" aria-label="Web area" oninput="put('area', this.value)" style="width:300px;height:40px"></textarea>
<script>
const s = {press: 0, tick: false, link: 0, input: '', inputNow: '', area: '', areaNow: ''};
function out() {
  document.title = 'FX ' + JSON.stringify(s);
  try { webkit.messageHandlers.fx.postMessage(JSON.stringify(s)); } catch (e) {}
}
function bump(k) { s[k]++; out(); }
function put(k, v) { s[k] = v; out(); }
setInterval(() => {
  const i = document.getElementById('i').value, t = document.getElementById('t').value;
  if (i !== s.inputNow || t !== s.areaNow) { s.inputNow = i; s.areaNow = t; out(); }
}, 80);
out();
</script>
"""

final class FixtureState {
    let path: String
    var values: [String: Any] = [
        "button": 0, "check": false, "field": "", "fieldEdits": 0, "textView": "start", "textViewEdits": 0,
        "selectedRow": -1, "popup": "One", "suiButton": 0, "suiToggle": false, "suiField": "", "menu": 0,
        "web": "{}", "pointer": 0, "doubles": 0, "secretEdits": 0, "sheetSaved": "", "later": false, "second": 0, "thanks": 0,
        "fresh": 0, "twins": 0, "tab": "Sheet1", "rebuilds": 0, "rowButton": 0,
        // H2: things that can't be taken back.
        "sent": 0, "deleted": 0, "confirmed": 0, "allowed": false, "messages": 0, "message": "",
        // H5: a window that draws what it shows and shares none of it.
        // Drag and drop.
        "level": 0, "drops": 0, "dropped": "", "fileDrops": 0, "droppedFile": "", "padOpen": false,
        "canvasRefill": 0, "canvasDeleted": 0, "canvasIcon": 0, "canvasGear": 0, "canvasShuffles": 0, "canvasOpen": false, "canvasBadge": false, "canvasBin": 0, "canvasWiped": 0, "canvasKept": 0, "canvasAsking": false,
        // A second window that draws what it shows, opened by a press in the first.
        "sideOpen": false, "sideLantern": 0,
        // Keys, as something that goes by the key and by how long it is down sees them.
        "noticeOpen": false, "noticeOK": 0, "noticeKey": "",
        "keyDowns": 0, "keyUps": 0, "keyCode": -1, "keyChar": "", "keyMs": 0, "keysTogether": 0,
        // The wheel and a pinch, as a view with no scroll bar gets them: notches up (down: less), to the left, with ⌘
        // held (which this view takes and draws nothing for), and how much a pinch made things bigger, in thousandths.
        "wheels": 0, "wheelY": 0, "wheelX": 0, "wheelCmd": 0, "pinches": 0, "pinchMilli": 0, "pinchEnds": 0,
    ]

    init(path: String) { self.path = path }

    func set(_ key: String, _ value: Any) {
        values[key] = value
        write()
    }

    func bump(_ key: String) { set(key, ((values[key] as? Int) ?? 0) + 1) }

    func write() {
        var v = values
        v["pid"] = ProcessInfo.processInfo.processIdentifier
        v["active"] = NSApp.isActive
        guard let data = try? JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]) else { return }
        try? data.write(to: URL(fileURLWithPath: path), options: .atomic)
    }
}

struct FixtureSwiftUI: View {
    let state: FixtureState
    @State private var on = false
    @State private var text = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button("SwiftUI press") { state.bump("suiButton") }
                .accessibilityIdentifier("sui-button")
            Toggle("SwiftUI toggle", isOn: Binding(get: { on }, set: { on = $0; state.set("suiToggle", $0) }))
                .accessibilityIdentifier("sui-toggle")
            TextField("SwiftUI field", text: Binding(get: { text }, set: { text = $0; state.set("suiField", $0) }))
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("sui-field")
        }
        .padding(10)
    }
}

/// Looks like a button and says it is one, but takes no press: only a real click works it.
final class PointerOnly: NSView {
    var onClick: (() -> Void)?
    var onDouble: (() -> Void)?

    override func mouseDown(with event: NSEvent) {
        onClick?()
        if event.clickCount == 2 { onDouble?() }
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.controlColor.setFill()
        NSBezierPath(roundedRect: bounds.insetBy(dx: 1, dy: 1), xRadius: 6, yRadius: 6).fill()
        ("Pointer only" as NSString).draw(at: NSPoint(x: 12, y: 6), withAttributes: [
            .font: NSFont.systemFont(ofSize: 13), .foregroundColor: NSColor.labelColor,
        ])
    }

    override func isAccessibilityElement() -> Bool { true }
    override func accessibilityRole() -> NSAccessibility.Role? { .button }
    override func accessibilityLabel() -> String? { "Pointer only" }
    override func accessibilityIdentifier() -> String { "pointer-only" }
    override func isAccessibilitySelectorAllowed(_ selector: Selector) -> Bool {
        if selector == #selector(NSAccessibilityProtocol.accessibilityPerformPress) { return false }
        return super.isAccessibilitySelectorAllowed(selector)
    }
}

/// A strip of tabs an app draws itself: it lists every tab (as stand-ins, new ones after every pick), takes no press on
/// them, and answers "what is at this point?" with the strip. A real click picks a tab.
final class TabStrip: NSView {
    var onPick: ((String) -> Void)?
    private let names = ["Sheet1", "Sheet2", "Sheet3"]
    private var picked = 0 { didSet { needsDisplay = true } }

    private func box(_ i: Int) -> NSRect { NSRect(x: 8 + CGFloat(i) * 84, y: 2, width: 80, height: 24) }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        guard let i = names.indices.first(where: { box($0).contains(p) }) else { return }
        picked = i
        standIns = makeStandIns()
        NSAccessibility.post(element: self, notification: .layoutChanged)
        onPick?(names[i])
    }

    override func draw(_ dirtyRect: NSRect) {
        for (i, n) in names.enumerated() {
            (i == picked ? NSColor.selectedControlColor : NSColor.controlColor).setFill()
            NSBezierPath(rect: box(i)).fill()
            (n as NSString).draw(at: NSPoint(x: box(i).minX + 14, y: 6), withAttributes: [.font: NSFont.systemFont(ofSize: 12), .foregroundColor: NSColor.labelColor])
        }
    }

    override func isAccessibilityElement() -> Bool { true }
    override func accessibilityRole() -> NSAccessibility.Role? { .group }
    override func accessibilityLabel() -> String? { "Sheet strip" }
    override func accessibilityHitTest(_ point: NSPoint) -> Any? { self }
    override func accessibilityChildren() -> [Any]? {
        if standIns.isEmpty { standIns = makeStandIns() }
        return standIns
    }

    /// Kept while they are in use: what Accessibility is handed must outlive the asking. New ones after every pick.
    private var standIns: [TabStandIn] = []

    private func makeStandIns() -> [TabStandIn] {
        names.enumerated().map { i, n in
            let e = TabStandIn()
            e.setAccessibilityElement(true)
            e.setAccessibilityEnabled(true)
            e.setAccessibilityRole(.button)
            e.setAccessibilityLabel(i == picked ? "Selected, \(n)" : n)
            e.setAccessibilityParent(self)
            e.setAccessibilityFrameInParentSpace(box(i))
            return e
        }
    }
}

final class TabStandIn: NSAccessibilityElement {
    override func isAccessibilitySelectorAllowed(_ selector: Selector) -> Bool {
        selector == #selector(NSAccessibilityProtocol.accessibilityPerformPress) ? false : super.isAccessibilitySelectorAllowed(selector)
    }
}

/// Draws its own buttons and text and tells Accessibility nothing of them: only a
/// picture shows what is here, and only a real click works it (hands plan H5).
/// A small window's content, drawn by itself like the canvas: two words, one of which counts its presses.
/// A window that reads as a dialog, as an app's alert does. (A window, not a panel: a panel hides itself while
/// its app isn't the one in front, and an alert doesn't.)
final class NoticePanel: NSWindow {
    override func accessibilitySubrole() -> NSAccessibility.Subrole? { .dialog }
}

final class SideView: NSView {
    let state: FixtureState
    let lantern = NSRect(x: 24, y: 28, width: 120, height: 34)

    init(frame: NSRect, state: FixtureState) {
        self.state = state
        super.init(frame: frame)
    }

    required init?(coder: NSCoder) { nil }

    override var isFlipped: Bool { true }
    override func isAccessibilityElement() -> Bool { false }
    override func accessibilityChildren() -> [Any]? { [] }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func mouseDown(with event: NSEvent) {
        if lantern.contains(convert(event.locationInWindow, from: nil)) { state.bump("sideLantern") }
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.windowBackgroundColor.setFill()
        bounds.fill()
        let font: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 20, weight: .medium), .foregroundColor: NSColor.labelColor]
        ("Lantern" as NSString).draw(at: NSPoint(x: lantern.minX + 6, y: lantern.minY + 4), withAttributes: font)
        ("Compass" as NSString).draw(at: NSPoint(x: 24, y: 86), withAttributes: font)
    }
}

final class CanvasView: NSView {
    let state: FixtureState
    var shuffled = false
    /// A press on the drawn circle opens a window of its own (Fixture > Side arms it).
    var onIcon: (() -> Void)?
    private var base = 0
    /// The view draws a question of its own, with its two answers.
    var asking = false
    let yes = NSRect(x: 20, y: 110, width: 80, height: 34)
    let cancel = NSRect(x: 120, y: 110, width: 90, height: 34)
    var refill: NSRect { shuffled ? NSRect(x: 220, y: 150, width: 130, height: 34) : NSRect(x: 20, y: 60, width: 130, height: 34) }
    let deleteAll = NSRect(x: 20, y: 110, width: 130, height: 34)
    let icon = NSRect(x: 20, y: 160, width: 34, height: 34)
    /// A picture with no words of its own; what it does is written beside it.
    let bin = NSRect(x: 220, y: 196, width: 30, height: 30)
    /// Three keys side by side, there once the board is shuffled; the third is drawn greyed out.
    let keep = NSRect(x: 26, y: 62, width: 54, height: 30)
    let toss = NSRect(x: 86, y: 62, width: 54, height: 30)
    let hold = NSRect(x: 146, y: 62, width: 54, height: 30)

    init(frame: NSRect, state: FixtureState) {
        self.state = state
        super.init(frame: frame)
    }

    required init?(coder: NSCoder) { nil }

    override var isFlipped: Bool { true }
    override func isAccessibilityElement() -> Bool { false }
    override func accessibilityChildren() -> [Any]? { [] }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    // It goes by the key, not by the letter, and by how long the key is down (as a game does).
    private var downAt: [UInt16: TimeInterval] = [:]
    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        guard !event.isARepeat, downAt[event.keyCode] == nil else { return }
        downAt[event.keyCode] = ProcessInfo.processInfo.systemUptime
        state.values["keysTogether"] = downAt.count
        state.values["keyCode"] = Int(event.keyCode)
        state.values["keyChar"] = event.characters ?? ""
        state.bump("keyDowns")
    }

    override func keyUp(with event: NSEvent) {
        guard let t0 = downAt.removeValue(forKey: event.keyCode) else { return }
        state.values["keyMs"] = Int((ProcessInfo.processInfo.systemUptime - t0) * 1000)
        state.bump("keyUps")
    }

    // The wheel and a pinch where the pointer is: this view has no scroll bar to ask.
    private func sum(_ key: String, _ by: Int) { state.set(key, ((state.values[key] as? Int) ?? 0) + by) }

    override func scrollWheel(with event: NSEvent) {
        func notch(_ d: CGFloat) -> Int { d > 0 ? 1 : d < 0 ? -1 : 0 }
        if event.modifierFlags.contains(.command) {
            sum("wheelCmd", notch(event.deltaY))
        } else {
            sum("wheelY", notch(event.deltaY))
            sum("wheelX", notch(event.deltaX))
        }
        state.bump("wheels")
        needsDisplay = true
    }

    override func magnify(with event: NSEvent) {
        sum("pinchMilli", Int((event.magnification * 1000).rounded()))
        if event.phase == .ended { state.bump("pinchEnds") }
        state.bump("pinches")
        needsDisplay = true
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let p = convert(event.locationInWindow, from: nil)
        if asking {
            if yes.contains(p) { state.bump("canvasWiped") }
            if cancel.contains(p) { state.bump("canvasKept") }
            return
        }
        if refill.contains(p) { state.bump("canvasRefill") }
        if deleteAll.contains(p) {
            state.bump("canvasDeleted")
            base = (state.values["canvasRefill"] as? Int) ?? 0      // the count it shows starts again
        }
        if icon.contains(p) {
            state.bump("canvasIcon")
            onIcon?()
        }
        if bin.contains(p) { state.bump("canvasBin") }
        if shuffled {
            if keep.contains(p) { state.bump("canvasKeep") }
            if toss.contains(p) { state.bump("canvasToss") }
            if hold.contains(p) { state.bump("canvasHold") }
        }
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.white.setFill()
        bounds.fill()
        func words(_ s: String, at p: NSPoint, size: CGFloat = 15, bold: Bool = false) {
            (s as NSString).draw(at: p, withAttributes: [
                .font: bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size), .foregroundColor: NSColor.black,
            ])
        }
        func button(_ r: NSRect, _ title: String) {
            NSColor(calibratedWhite: 0.9, alpha: 1).setFill()
            NSBezierPath(roundedRect: r, xRadius: 7, yRadius: 7).fill()
            let size = (title as NSString).size(withAttributes: [.font: NSFont.systemFont(ofSize: 15)])
            words(title, at: NSPoint(x: r.midX - size.width / 2, y: r.midY - size.height / 2))
        }
        if asking {
            words("Wipe the whole board?", at: NSPoint(x: 20, y: 60), size: 17)
            button(yes, "Yes")
            button(cancel, "Cancel")
            return
        }
        words("Orders board", at: NSPoint(x: 20, y: 14), size: 20, bold: true)
        button(refill, shuffled ? "Restock" : "Refill")
        button(deleteAll, "Delete all")
        if shuffled {
            button(keep, "Keep")
            button(toss, "Toss")
            // Off: its face barely differs from the page, its word barely from its face.
            NSColor(calibratedWhite: 0.86, alpha: 1).setFill()
            NSBezierPath(roundedRect: hold, xRadius: 7, yRadius: 7).fill()
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 15), .foregroundColor: NSColor(calibratedWhite: 0.6, alpha: 1)]
            let size = ("Hold" as NSString).size(withAttributes: attrs)
            ("Hold" as NSString).draw(at: NSPoint(x: hold.midX - size.width / 2, y: hold.midY - size.height / 2), withAttributes: attrs)
        }
        NSColor(calibratedRed: 0.1, green: 0.45, blue: 0.9, alpha: 1).setFill()
        NSBezierPath(ovalIn: icon).fill()
        words("Count: \(((state.values["canvasRefill"] as? Int) ?? 0) - base)", at: NSPoint(x: 220, y: 68))
        words("Icon presses: \((state.values["canvasIcon"] as? Int) ?? 0)", at: NSPoint(x: 220, y: 100))
        NSColor(calibratedRed: 0.8, green: 0.15, blue: 0.15, alpha: 1).setFill()
        NSBezierPath(rect: bin).fill()
        words("Erase forever", at: NSPoint(x: 258, y: 201))
        // Drawn only while they aren't where they began, so a turn of the wheel and a pinch can be seen.
        let wheel = (state.values["wheelY"] as? Int) ?? 0, side = (state.values["wheelX"] as? Int) ?? 0, pinch = (state.values["pinchMilli"] as? Int) ?? 0
        if wheel != 0 || side != 0 { words("Wheel \(wheel) \(side)", at: NSPoint(x: 20, y: 204)) }
        if pinch != 0 { words("Zoom \(100 + pinch / 10)%", at: NSPoint(x: 120, y: 204)) }
    }
}

/// A thing to pick up: dragged, it carries a word.
final class DragCard: NSView, NSDraggingSource {
    let word: String
    let title: String

    init(frame: NSRect, word: String, title: String) {
        self.word = word
        self.title = title
        super.init(frame: frame)
    }

    required init?(coder: NSCoder) { nil }

    override func isAccessibilityElement() -> Bool { true }
    override func accessibilityRole() -> NSAccessibility.Role? { .button }
    override func accessibilityLabel() -> String? { title }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(calibratedRed: 0.98, green: 0.86, blue: 0.4, alpha: 1).setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 8, yRadius: 8).fill()
        (title as NSString).draw(at: NSPoint(x: 14, y: bounds.midY - 9), withAttributes: [.font: NSFont.systemFont(ofSize: 15), .foregroundColor: NSColor.black])
    }

    private var down: NSEvent?
    override func mouseDown(with event: NSEvent) { down = event }

    override func mouseDragged(with event: NSEvent) {
        guard let from = down else { return }
        guard hypot(event.locationInWindow.x - from.locationInWindow.x, event.locationInWindow.y - from.locationInWindow.y) > 3 else { return }
        down = nil
        let item = NSDraggingItem(pasteboardWriter: word as NSString)
        item.setDraggingFrame(bounds, contents: NSImage(size: bounds.size, flipped: false) { r in
            NSColor(calibratedRed: 0.98, green: 0.86, blue: 0.4, alpha: 0.8).setFill()
            NSBezierPath(roundedRect: r, xRadius: 8, yRadius: 8).fill()
            return true
        })
        beginDraggingSession(with: [item], event: event, source: self)
    }

    override func mouseUp(with event: NSEvent) { down = nil }

    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation { .copy }
}

/// A place to drop on: it writes down what it was given. *files*: it takes files too, not only a word.
final class DropZone: NSButton {
    let name: String
    let record: FixtureState

    init(name: String, state: FixtureState, files: Bool) {
        self.name = name
        self.record = state
        super.init(frame: .zero)
        title = name
        bezelStyle = .regularSquare
        registerForDraggedTypes(files ? [.string, .fileURL] : [.string])
    }

    required init?(coder: NSCoder) { nil }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let board = sender.draggingPasteboard
        if let urls = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            record.set("droppedFile", name + ":" + urls.map(\.lastPathComponent).joined(separator: ","))
            record.bump("fileDrops")
            return true
        }
        guard let word = board.string(forType: .string) else { return false }
        record.set("dropped", word + ">" + name)
        record.bump("drops")
        return true
    }
}

final class FixtureDelegate: NSObject, NSApplicationDelegate, NSTextFieldDelegate, NSTextViewDelegate,
                             NSTableViewDataSource, NSTableViewDelegate, WKScriptMessageHandler {
    var web: WKWebView?

    func userContentController(_ c: WKUserContentController, didReceive message: WKScriptMessage) {
        if let body = message.body as? String { state.set("web", body) }
    }

    let state: FixtureState
    var window: NSWindow?
    var field: NSTextField?
    var textView: NSTextView?
    var table: NSTableView?
    var secret: NSSecureTextField?
    var content: NSView?
    var sheet: NSWindow?
    var sheetField: NSTextField?
    var second: NSWindow?
    var rebuilt: [NSView] = []
    var messageField: NSTextField?
    var canvasAtStart = false
    var canvasWindow: NSWindow?
    var badge: NSPanel?
    var canvas: CanvasView?
    var padWindow: NSWindow?
    var sideWindow: NSWindow?
    var notice: NSWindow?

    init(path: String) { state = FixtureState(path: path) }

    /// An alert of its own window: words and one button, no place to type. It takes the focus; closed, the
    /// focus goes to whichever window the app puts next.
    @objc func menuAlert() {
        if notice != nil { closeNotice(); return }
        let w = NoticePanel(contentRect: NSRect(x: 0, y: 0, width: 320, height: 110), styleMask: [.titled], backing: .buffered, defer: false)
        w.title = "Notice"
        w.isReleasedWhenClosed = false
        let v = NSView(frame: NSRect(x: 0, y: 0, width: 320, height: 110))
        let l = NSTextField(wrappingLabelWithString: "The list was read to its end.")
        l.frame = NSRect(x: 16, y: 56, width: 288, height: 36)
        v.addSubview(l)
        let ok = NSButton(title: "OK", target: self, action: #selector(noticeOK))
        ok.frame = NSRect(x: 220, y: 14, width: 80, height: 28)
        ok.keyEquivalent = "\r"
        v.addSubview(ok)
        w.contentView = v
        if let base = window { w.setFrameOrigin(NSPoint(x: base.frame.minX + 120, y: base.frame.midY)) }
        w.orderFrontRegardless()
        w.makeKey()
        notice = w
        state.set("noticeOpen", true)
    }

    @objc func noticeOK() {
        state.bump("noticeOK")
        closeNotice()
    }

    func closeNotice() {
        let gone = notice
        notice?.close()
        notice = nil
        // Which window has the focus once an alert is answered is the app's choice. This one: its second
        // window while there is one, else its first.
        ((second?.isVisible ?? false) ? second : window)?.makeKey()
        state.set("noticeOpen", false)
        // (Every window on screen then, front to back: a closed alert must not be among them again.)
        state.set("noticeKey", "\(NSApp.keyWindow?.title ?? "none"), of: " + NSApp.orderedWindows.filter { $0.isVisible }.map(\.title).joined(separator: ", "))
    }

    /// The canvas window, opened or closed.
    @objc func menuCanvas() {
        if let w = canvasWindow {
            if badge != nil { menuBadge() }
            w.close()
            canvasWindow = nil
            canvas = nil
            state.set("canvasOpen", false)
            return
        }
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 280),
                         styleMask: [.titled, .closable], backing: .buffered, defer: false)
        w.title = "Captain canvas"
        w.isReleasedWhenClosed = false
        let c = NSView(frame: NSRect(x: 0, y: 0, width: 400, height: 280))
        let view = CanvasView(frame: NSRect(x: 0, y: 46, width: 400, height: 234), state: state)
        c.addSubview(view)
        canvas = view
        // One real control with no name of its own, and the text that says what it is beside it.
        let label = NSTextField(labelWithString: "Sync now")
        label.frame = NSRect(x: 20, y: 12, width: 80, height: 22)
        c.addSubview(label)
        let dot = NSImage(size: NSSize(width: 14, height: 14), flipped: false) { r in
            NSColor.darkGray.setFill()
            NSBezierPath(ovalIn: r.insetBy(dx: 2, dy: 2)).fill()
            return true
        }
        let gear = NSButton(image: dot, target: self, action: #selector(canvasGear))
        gear.frame = NSRect(x: 104, y: 8, width: 36, height: 28)
        gear.setAccessibilityLabel("")
        gear.setAccessibilityTitle("")
        c.addSubview(gear)
        w.contentView = c
        if let vf = NSScreen.main?.visibleFrame {
            w.setFrameOrigin(NSPoint(x: max(vf.minX + 20, vf.maxX - 780 - 430), y: vf.maxY - 360))
        }
        w.orderFrontRegardless()
        canvasWindow = w
        state.set("canvasOpen", true)
    }

    @objc func canvasGear() { state.bump("canvasGear") }

    /// The drag pad: a slider, a card to pick up, and places to drop it.
    @objc func menuPad() {
        if let w = padWindow {
            w.close()
            padWindow = nil
            state.set("padOpen", false)
            return
        }
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 250),
                         styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
        w.title = "Captain drag pad"
        w.isReleasedWhenClosed = false
        let c = NSView(frame: NSRect(x: 0, y: 0, width: 400, height: 250))
        let label = NSTextField(labelWithString: "Level")
        label.frame = NSRect(x: 16, y: 208, width: 50, height: 22)
        c.addSubview(label)
        let slider = NSSlider(value: 0, minValue: 0, maxValue: 100, target: self, action: #selector(slid(_:)))
        slider.frame = NSRect(x: 70, y: 206, width: 300, height: 26)
        slider.isContinuous = true
        slider.setAccessibilityLabel("Level")
        c.addSubview(slider)
        let card = DragCard(frame: NSRect(x: 20, y: 120, width: 110, height: 50), word: "card-a", title: "Card A")
        c.addSubview(card)
        for (i, name) in ["Inbox", "Done", "Delete forever"].enumerated() {
            let zone = DropZone(name: name, state: state, files: name != "Inbox")
            zone.frame = NSRect(x: 16 + CGFloat(i) * 126, y: 20, width: 118, height: 64)
            c.addSubview(zone)
        }
        w.contentView = c
        if let vf = NSScreen.main?.visibleFrame {
            w.setFrameOrigin(NSPoint(x: max(vf.minX + 20, vf.maxX - 780 - 430), y: vf.maxY - 360 - 330))
        }
        w.orderFrontRegardless()
        padWindow = w
        state.set("padOpen", true)
    }

    @objc func slid(_ sender: NSSlider) { state.set("level", Int(sender.doubleValue.rounded())) }

    /// The canvas draws a question of its own, or stops.
    @objc func menuAsk() {
        guard let canvas else { return }
        canvas.asking.toggle()
        canvas.needsDisplay = true
        state.set("canvasAsking", canvas.asking)
    }

    /// Something attached to the canvas window that sticks out of its corner (as a menu, a sheet or the
    /// keyboard-layout badge does), or gone again.
    @objc func menuBadge() {
        if let b = badge {
            canvasWindow?.removeChildWindow(b)
            b.orderOut(nil)
            badge = nil
            state.set("canvasBadge", false)
            return
        }
        guard let w = canvasWindow else { return }
        let b = NSPanel(contentRect: NSRect(x: w.frame.minX - 36, y: w.frame.maxY - 30, width: 60, height: 44),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        b.isReleasedWhenClosed = false
        b.backgroundColor = .systemBlue
        b.ignoresMouseEvents = true
        w.addChildWindow(b, ordered: .above)
        badge = b
        state.set("canvasBadge", true)
    }

    /// The next press on the canvas's drawn circle opens a small window that draws what it shows, lying over
    /// a part of the canvas; chosen again, that window is closed and the circle opens nothing.
    @objc func menuSide() {
        if let w = sideWindow {
            w.close()
            sideWindow = nil
            canvas?.onIcon = nil
            state.set("sideOpen", false)
            return
        }
        canvas?.onIcon = { [weak self] in
            guard let self, self.sideWindow == nil, let base = self.canvasWindow else { return }
            let w = NSWindow(contentRect: NSRect(x: base.frame.minX + 170, y: base.frame.minY + 30, width: 220, height: 140),
                             styleMask: [.titled], backing: .buffered, defer: false)
            w.title = "Captain side"
            w.isReleasedWhenClosed = false
            w.contentView = SideView(frame: NSRect(x: 0, y: 0, width: 220, height: 140), state: self.state)
            w.makeKeyAndOrderFront(nil)
            self.sideWindow = w
            self.state.set("sideOpen", true)
        }
    }

    /// The canvas draws its first button somewhere else, under another name.
    @objc func menuShuffle() {
        guard let canvas else { return }
        canvas.shuffled.toggle()
        canvas.needsDisplay = true
        state.bump("canvasShuffles")
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        let menu = NSMenu()
        let appItem = NSMenuItem()
        appItem.submenu = NSMenu(title: "Fixture App")
        appItem.submenu?.addItem(NSMenuItem(title: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        menu.addItem(appItem)
        let fx = NSMenuItem()
        let sub = NSMenu(title: "Fixture")
        let bump = NSMenuItem(title: "Bump", action: #selector(menuBump), keyEquivalent: "b")
        bump.keyEquivalentModifierMask = [.command, .option, .control]
        bump.target = self
        sub.addItem(bump)
        let float = NSMenuItem(title: "Float", action: #selector(menuFloat), keyEquivalent: "")
        float.target = self
        sub.addItem(float)
        let wipe = NSMenuItem(title: "Delete Everything", action: #selector(menuDelete), keyEquivalent: "d")
        wipe.keyEquivalentModifierMask = [.command, .option, .control]
        wipe.target = self
        sub.addItem(wipe)
        let canvasItem = NSMenuItem(title: "Canvas", action: #selector(menuCanvas), keyEquivalent: "")
        canvasItem.target = self
        sub.addItem(canvasItem)
        let badgeItem = NSMenuItem(title: "Badge", action: #selector(menuBadge), keyEquivalent: "")
        badgeItem.target = self
        sub.addItem(badgeItem)
        let shuffle = NSMenuItem(title: "Shuffle", action: #selector(menuShuffle), keyEquivalent: "")
        shuffle.target = self
        sub.addItem(shuffle)
        let side = NSMenuItem(title: "Side", action: #selector(menuSide), keyEquivalent: "")
        side.target = self
        sub.addItem(side)
        let ask = NSMenuItem(title: "Ask", action: #selector(menuAsk), keyEquivalent: "")
        ask.target = self
        sub.addItem(ask)
        let pad = NSMenuItem(title: "Drag pad", action: #selector(menuPad), keyEquivalent: "")
        pad.target = self
        sub.addItem(pad)
        let alert = NSMenuItem(title: "Alert", action: #selector(menuAlert), keyEquivalent: "")
        alert.target = self
        sub.addItem(alert)
        fx.submenu = sub
        menu.addItem(fx)
        NSApp.mainMenu = menu

        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 760, height: 800),
                         styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
        w.title = "Captain hands fixture"
        w.isReleasedWhenClosed = false
        let c = NSView(frame: NSRect(x: 0, y: 0, width: 760, height: 800))
        content = c
        var y: CGFloat = 760
        buildRightColumn(c)

        let b = NSButton(title: "Press me", target: self, action: #selector(pressed))
        b.frame = NSRect(x: 16, y: y, width: 120, height: 28)
        b.setAccessibilityIdentifier("button")
        c.addSubview(b)
        let ck = NSButton(checkboxWithTitle: "Tick me", target: self, action: #selector(ticked(_:)))
        ck.frame = NSRect(x: 160, y: y, width: 120, height: 28)
        ck.setAccessibilityIdentifier("check")
        c.addSubview(ck)
        y -= 36

        let label = NSTextField(labelWithString: "Name")
        label.frame = NSRect(x: 16, y: y, width: 60, height: 22)
        c.addSubview(label)
        let f = NSTextField(frame: NSRect(x: 80, y: y, width: 340, height: 24))
        f.delegate = self
        f.setAccessibilityIdentifier("field")
        f.setAccessibilityTitleUIElement(label)
        c.addSubview(f)
        field = f
        y -= 36

        let pop = NSPopUpButton(frame: NSRect(x: 16, y: y, width: 160, height: 26))
        pop.addItems(withTitles: ["One", "Two", "Three", "Erase"])
        pop.target = self
        pop.action = #selector(popped(_:))
        pop.setAccessibilityIdentifier("popup")
        c.addSubview(pop)
        y -= 96

        let tvScroll = NSScrollView(frame: NSRect(x: 16, y: y, width: 404, height: 84))
        tvScroll.hasVerticalScroller = true
        tvScroll.borderType = .bezelBorder
        let tv = NSTextView(frame: NSRect(x: 0, y: 0, width: 400, height: 84))
        tv.string = "start"
        tv.delegate = self
        tv.isRichText = false
        tv.setAccessibilityIdentifier("textview")
        tvScroll.documentView = tv
        c.addSubview(tvScroll)
        textView = tv
        y -= 150

        let tScroll = NSScrollView(frame: NSRect(x: 16, y: y, width: 404, height: 138))
        tScroll.hasVerticalScroller = true
        tScroll.borderType = .bezelBorder
        let t = NSTableView(frame: tScroll.bounds)
        let col = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("c"))
        col.title = "Rows"
        col.width = 380
        t.addTableColumn(col)
        t.dataSource = self
        t.delegate = self
        t.setAccessibilityIdentifier("table")
        tScroll.documentView = t
        c.addSubview(tScroll)
        table = t
        y -= 130

        let host = NSHostingView(rootView: FixtureSwiftUI(state: state))
        host.frame = NSRect(x: 6, y: y, width: 420, height: 120)
        c.addSubview(host)

        let wcfg = WKWebViewConfiguration()
        wcfg.userContentController.add(self, name: "fx")
        let wv = WKWebView(frame: NSRect(x: 16, y: 16, width: 404, height: y - 28), configuration: wcfg)
        // With an address of its own, so "whose page is this" can be tried.
        wv.loadHTMLString(fixturePage, baseURL: URL(string: "http://fixture.invalid:8123/"))
        c.addSubview(wv)
        web = wv

        w.contentView = c
        if let vf = NSScreen.main?.visibleFrame {
            w.setFrameOrigin(NSPoint(x: vf.maxX - 780, y: vf.maxY - 840))
        }
        w.orderFrontRegardless()
        window = w
        if canvasAtStart { menuCanvas() }
        state.write()
        // Never left behind when the one that opened it has gone.
        DispatchQueue.main.asyncAfter(deadline: .now() + 600) { NSApp.terminate(nil) }
        NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in self?.state.write() }
        NotificationCenter.default.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in self?.state.write() }
    }

    // The right column: what the acts' self-test needs beyond plain controls.
    func buildRightColumn(_ c: NSView) {
        let x: CGFloat = 456
        var y: CGFloat = 760
        func button(_ title: String, _ id: String, _ action: Selector, at px: CGFloat, width: CGFloat = 130) -> NSButton {
            let b = NSButton(title: title, target: self, action: action)
            b.frame = NSRect(x: px, y: y, width: width, height: 28)
            b.setAccessibilityIdentifier(id)
            c.addSubview(b)
            return b
        }
        let po = PointerOnly(frame: NSRect(x: x, y: y, width: 130, height: 28))
        po.onClick = { [weak self] in self?.state.bump("pointer") }
        po.onDouble = { [weak self] in self?.state.bump("doubles") }
        c.addSubview(po)
        let off = button("Not now", "off", #selector(pressed), at: x + 150)
        off.isEnabled = false
        y -= 36
        let s = NSSecureTextField(frame: NSRect(x: x, y: y, width: 280, height: 24))
        s.placeholderString = "Password"
        s.delegate = self
        s.setAccessibilityIdentifier("secret")
        c.addSubview(s)
        secret = s
        y -= 36
        _ = button("Open sheet", "sheet-open", #selector(openSheet), at: x)
        _ = button("Later", "later", #selector(later), at: x + 150)
        y -= 36
        _ = button("New window", "new-window", #selector(newWindow), at: x)
        _ = button("Rebuild", "rebuild", #selector(rebuild), at: x + 150)
        y -= 36
        buildReplaceable()
        // H2: what needs the person's yes.
        y -= 72
        _ = button("Send", "send", #selector(send), at: x)
        _ = button("Clear list", "clear", #selector(openConfirm), at: x + 150)
        y -= 36
        let allow = NSButton(checkboxWithTitle: "Allow tracking", target: self, action: #selector(allowTicked(_:)))
        allow.frame = NSRect(x: x, y: y, width: 200, height: 24)
        c.addSubview(allow)
        y -= 36
        let ml = NSTextField(labelWithString: "Message")
        ml.frame = NSRect(x: x, y: y, width: 64, height: 22)
        c.addSubview(ml)
        let mf = NSTextField(frame: NSRect(x: x + 70, y: y, width: 210, height: 24))
        mf.setAccessibilityIdentifier("message")
        mf.setAccessibilityTitleUIElement(ml)
        mf.target = self
        mf.action = #selector(messageEntered(_:))
        (mf.cell as? NSTextFieldCell)?.sendsActionOnEndEditing = false
        c.addSubview(mf)
        messageField = mf
        y -= 40
        let strip = TabStrip(frame: NSRect(x: x, y: y, width: 280, height: 28))
        strip.onPick = { [weak self] in self?.state.set("tab", $0) }
        c.addSubview(strip)
    }

    /// Above the other windows, and back: so a test can have a window nothing covers without taking the front.
    @objc func menuFloat() {
        guard let window else { return }
        window.level = window.level == .floating ? .normal : .floating
    }

    @objc func send() { state.bump("sent") }
    @objc func menuDelete() { state.bump("deleted") }
    @objc func allowTicked(_ s: NSButton) { state.set("allowed", s.state == .on) }
    @objc func messageEntered(_ s: NSTextField) {
        state.values["message"] = s.stringValue
        state.bump("messages")
        s.stringValue = ""
    }

    /// A sheet that asks about something that can't be undone; OK is what Return presses.
    @objc func openConfirm() {
        guard let window, sheet == nil else { return }
        let s = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 380, height: 110), styleMask: [.titled], backing: .buffered, defer: false)
        let v = NSView(frame: NSRect(x: 0, y: 0, width: 380, height: 110))
        let l = NSTextField(wrappingLabelWithString: "Are you sure you want to delete all the items? This can't be undone.")
        l.frame = NSRect(x: 16, y: 54, width: 348, height: 40)
        v.addSubview(l)
        let cancel = NSButton(title: "Cancel", target: self, action: #selector(closeSheet))
        cancel.frame = NSRect(x: 190, y: 14, width: 80, height: 28)
        v.addSubview(cancel)
        let ok = NSButton(title: "OK", target: self, action: #selector(confirmSheet))
        ok.frame = NSRect(x: 280, y: 14, width: 80, height: 28)
        ok.keyEquivalent = "\r"
        v.addSubview(ok)
        s.contentView = v
        sheet = s
        window.beginSheet(s)
    }

    @objc func confirmSheet() {
        state.bump("confirmed")
        closeSheet()
    }

    /// Three buttons the app throws away and makes again (Rebuild): one of a kind, and two alike.
    func buildReplaceable() {
        guard let c = content else { return }
        rebuilt.forEach { $0.removeFromSuperview() }
        rebuilt = []
        let x: CGFloat = 456
        let y: CGFloat = 760 - 36 * 4
        for (i, (title, action)) in [("Fresh", #selector(fresh)), ("Twin", #selector(twin)), ("Twin", #selector(twin))].enumerated() {
            let b = NSButton(title: title, target: self, action: action)
            b.frame = NSRect(x: x + CGFloat(i) * 96, y: y, width: 90, height: 28)
            c.addSubview(b)
            rebuilt.append(b)
        }
    }

    @objc func fresh() { state.bump("fresh") }
    @objc func twin() { state.bump("twins") }
    @objc func rebuild() {
        buildReplaceable()
        state.bump("rebuilds")
    }

    @objc func later() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { [weak self] in
            guard let self, let c = self.content else { return }
            let l = NSTextField(labelWithString: "Done later")
            l.frame = NSRect(x: 456, y: 760 - 36 * 5, width: 200, height: 22)
            c.addSubview(l)
            self.state.set("later", true)
        }
    }

    @objc func openSheet() {
        guard let window, sheet == nil else { return }
        let s = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 120), styleMask: [.titled], backing: .buffered, defer: false)
        let v = NSView(frame: NSRect(x: 0, y: 0, width: 360, height: 120))
        let label = NSTextField(labelWithString: "Save As")
        label.frame = NSRect(x: 16, y: 80, width: 70, height: 22)
        v.addSubview(label)
        let f = NSTextField(frame: NSRect(x: 90, y: 78, width: 250, height: 24))
        f.setAccessibilityIdentifier("sheet-field")
        f.setAccessibilityTitleUIElement(label)
        v.addSubview(f)
        sheetField = f
        let cancel = NSButton(title: "Cancel", target: self, action: #selector(closeSheet))
        cancel.frame = NSRect(x: 170, y: 16, width: 80, height: 28)
        v.addSubview(cancel)
        let save = NSButton(title: "Save", target: self, action: #selector(saveSheet))
        save.frame = NSRect(x: 260, y: 16, width: 80, height: 28)
        v.addSubview(save)
        s.contentView = v
        sheet = s
        window.beginSheet(s)
    }

    @objc func saveSheet() {
        state.set("sheetSaved", sheetField?.stringValue ?? "")
        closeSheet()
    }

    @objc func closeSheet() {
        if let sheet { window?.endSheet(sheet) }
        sheet = nil
    }

    @objc func newWindow() {
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 300, height: 110), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        w.title = "Second window"
        w.isReleasedWhenClosed = false
        let v = NSView(frame: NSRect(x: 0, y: 0, width: 300, height: 110))
        let l = NSTextField(labelWithString: "A second window")
        l.frame = NSRect(x: 16, y: 70, width: 200, height: 22)
        v.addSubview(l)
        let b = NSButton(title: "Thanks", target: self, action: #selector(thanks))
        b.frame = NSRect(x: 16, y: 20, width: 90, height: 28)
        v.addSubview(b)
        // H6: a thing that turns up a moment later, with no word from the app that anything changed.
        let n = NSButton(title: "Note later", target: self, action: #selector(noteLater))
        n.frame = NSRect(x: 116, y: 20, width: 110, height: 28)
        v.addSubview(n)
        w.contentView = v
        if let f = window?.frame { w.setFrameOrigin(NSPoint(x: f.minX - 320, y: f.maxY - 200)) }
        w.orderFrontRegardless()
        second = w
        state.bump("second")
    }

    @objc func thanks() { state.bump("thanks") }
    @objc func noteLater() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) { [weak self] in
            guard let self, let v = self.second?.contentView else { return }
            let l = NSTextField(labelWithString: "Note added")
            l.frame = NSRect(x: 150, y: 70, width: 140, height: 22)
            v.addSubview(l)
            self.state.bump("notes")
        }
    }
    @objc func rowButton() { state.bump("rowButton") }

    @objc func pressed() { state.bump("button") }
    @objc func ticked(_ s: NSButton) { state.set("check", s.state == .on) }
    @objc func popped(_ s: NSPopUpButton) { state.set("popup", s.titleOfSelectedItem ?? "") }
    @objc func menuBump() { state.bump("menu") }

    func controlTextDidChange(_ obj: Notification) {
        // Counted, never kept: what goes into a secret field is nobody's to write down.
        if let s = secret, (obj.object as? NSTextField) === s { state.bump("secretEdits"); return }
        guard (obj.object as? NSTextField) === field else { return }
        state.values["fieldEdits"] = ((state.values["fieldEdits"] as? Int) ?? 0) + 1
        state.set("field", field?.stringValue ?? "")
    }

    func textDidChange(_ notification: Notification) {
        state.values["textViewEdits"] = ((state.values["textViewEdits"] as? Int) ?? 0) + 1
        state.set("textView", textView?.string ?? "")
    }

    func numberOfRows(in tableView: NSTableView) -> Int { 40 }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        // Every tenth row holds a button and no text of its own.
        if row % 10 == 9 { return NSButton(title: "Act \(row)", target: self, action: #selector(rowButton)) }
        return NSTextField(labelWithString: "Row \(row)")
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        state.set("selectedRow", table?.selectedRow ?? -1)
    }
}

// ── The probe's own modes ────────────────────────────────────────────

enum HandsProbe {
    static func arg(_ args: [String], _ name: String) -> String? {
        args.firstIndex(of: name).flatMap { i in i + 1 < args.count ? args[i + 1] : nil }
    }

    /// *windows*: it shows windows of its own (the question, the frame on the worked window).
    static func tool(windows: Bool = false, _ body: @escaping @MainActor () async -> Void) {
        let app = NSApplication.shared
        app.setActivationPolicy(windows ? .accessory : .prohibited)
        DispatchQueue.main.async {
            Task { @MainActor in
                await body()
                exit(0)
            }
        }
        app.run()
    }

    static func nap(_ s: Double) async { try? await Task.sleep(nanoseconds: UInt64(s * 1_000_000_000)) }

    static func ms(_ since: Date) -> Int { Int(Date().timeIntervalSince(since) * 1000) }

    static func app(_ id: String) -> NSRunningApplication? {
        if id.hasPrefix("pid:"), let p = Int32(id.dropFirst(4)) { return NSRunningApplication(processIdentifier: p) }
        return NSWorkspace.shared.runningApplications.first { $0.bundleIdentifier == id }
    }

    // ── --outline ──

    static func outline(_ args: [String]) {
        tool {
            guard ScreenReader.trusted, let id = arg(args, "--outline"), let app = app(id) else {
                print("{\"error\": \"not trusted, or the app isn't running\"}")
                return
            }
            let reader = ScreenReader()
            let (appEl, window) = ScreenReader.frontWindow(of: app)
            if reader.openWebAccessibility(app, appEl) { await nap(0.6) }
            guard let window else { print("{\"error\": \"no window\"}"); return }
            let t0 = Date()
            let w = ElementWalker(viewport: ScreenReader.viewport(of: window), detail: args.contains("--detail"))
            w.walk(window)
            w.assignRefs()
            print(w.outline())
            var s = w.stats()
            s["ms"] = ms(t0)
            print(Probe.json(s))
        }
    }

    // ── --survey ──

    static func survey(_ args: [String]) {
        tool {
            let ids = (arg(args, "--survey") ?? "").split(separator: ",").map(String.init)
            let launch = args.contains("--launch")
            var rows: [[String: Any]] = []
            let reader = ScreenReader()
            for id in ids {
                var row: [String: Any] = ["app": id]
                var running = app(id)
                var launched = false
                if running == nil, launch, let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) {
                    let cfg = NSWorkspace.OpenConfiguration()
                    cfg.activates = false
                    cfg.hides = true
                    cfg.addsToRecentItems = false
                    running = try? await NSWorkspace.shared.openApplication(at: url, configuration: cfg)
                    launched = running != nil
                }
                guard let app = running else {
                    row["state"] = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) == nil ? "not installed" : "not running"
                    rows.append(row)
                    continue
                }
                row["launched_by_probe"] = launched
                row["hidden"] = app.isHidden
                var (appEl, window) = ScreenReader.frontWindow(of: app)
                var waited = 0.0
                while window == nil && launched && waited < 10 {
                    await nap(0.5)
                    waited += 0.5
                    (appEl, window) = ScreenReader.frontWindow(of: app)
                }
                let electron = app.bundleURL.map {
                    FileManager.default.fileExists(atPath: $0.appendingPathComponent("Contents/Frameworks/Electron Framework.framework").path)
                } ?? false
                row["web_shell"] = electron ? "electron" : (ScreenReader.chromium.contains(id) ? "chromium" : "")
                if reader.openWebAccessibility(app, appEl) { await nap(0.8) }
                row["windows"] = AX.elements(AX.attr(appEl, kAXWindowsAttribute)).count
                row["menus"] = AX.element(appEl, kAXMenuBarAttribute).map { AX.elements(AX.attr($0, kAXChildrenAttribute)).count } ?? -1
                guard let window else {
                    row["state"] = "no window"
                    rows.append(row)
                    if launched { app.terminate() }
                    continue
                }
                if launched { await nap(1.5) }   // a new window fills in
                row["minimized"] = (AX.attr(window, kAXMinimizedAttribute) as? Bool) ?? false
                let viewport = ScreenReader.viewport(of: window)
                row["window_px"] = "\(Int(viewport.width))x\(Int(viewport.height))"

                // Warm up (a web page builds its tree when first asked), then measure.
                let warm = ElementWalker(viewport: viewport, budget: 3.0)
                warm.walk(window)
                await nap(0.2)

                func text(_ first: Bool) -> [String: Any] {
                    TextWalker.onScreenFirst = first
                    let t0 = Date()
                    let w = TextWalker(viewport: viewport, tailFirst: ScreenReader.terminals.contains(id))
                    w.walk(window)
                    w.finish()
                    let took = ms(t0)
                    var out: [String: Any] = ["ms": took, "on_screen_chars": w.visibleText().count,
                                              "rest_chars": w.hiddenText().count]
                    for (k, v) in w.stats { out[k] = v }
                    return out
                }
                row["text_before"] = text(false)
                row["text_now"] = text(true)
                TextWalker.onScreenFirst = true

                var t0 = Date()
                let plain = ElementWalker(viewport: viewport)
                plain.walk(window)
                plain.assignRefs()
                var s = plain.stats()
                s["ms"] = ms(t0)
                s["ms_per_100_nodes"] = plain.nodes == 0 ? 0 : Int(Double(ms(t0)) / Double(plain.nodes) * 100)
                row["outline"] = s

                t0 = Date()
                let full = ElementWalker(viewport: viewport, detail: true, budget: 4.0)
                full.walk(window)
                full.assignRefs()
                var d = full.stats()
                d["ms"] = ms(t0)
                row["outline_detail"] = d.filter { ["ms", "press_kind", "press_kind_take_press", "fields", "fields_settable", "rows",
                                                    "other_sampled", "other_take_press", "controls", "hit_deadline", "no_press_take"].contains($0.key) }
                rows.append(row)
                if launched { app.terminate() }
            }
            print(Probe.json(rows))
        }
    }

    // ── --hands-trial ──

    struct Trial {
        var ok = false
        var ms = 0
        var note = ""
        var dict: [String: Any] { ["ok": ok, "ms": ms, "note": note] }
    }

    static func trial(_ args: [String]) {
        tool {
            var report: [String: Any] = ["trusted": ScreenReader.trusted]
            guard ScreenReader.trusted else { print(Probe.json(report)); return }
            let statePath = NSTemporaryDirectory() + "captain-fixture-\(ProcessInfo.processInfo.processIdentifier).json"
            try? FileManager.default.removeItem(atPath: statePath)
            let before = NSWorkspace.shared.frontmostApplication
            let proc = Process()
            proc.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            proc.arguments = ["--fixture", "--state", statePath]
            do { try proc.run() } catch {
                report["error"] = "couldn't start the fixture: \(error.localizedDescription)"
                print(Probe.json(report))
                return
            }
            defer {
                proc.terminate()
                try? FileManager.default.removeItem(atPath: statePath)
            }
            let pid = proc.processIdentifier

            func state() -> [String: Any] {
                guard let d = FileManager.default.contents(atPath: statePath),
                      let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return [:] }
                return o
            }
            var waited = 0.0
            while state().isEmpty && waited < 8 { await nap(0.2); waited += 0.2 }
            guard !state().isEmpty else {
                report["error"] = "the fixture never came up"
                print(Probe.json(report))
                return
            }
            await nap(0.8)
            let appEl = AXUIElementCreateApplication(pid)
            AXUIElementSetMessagingTimeout(appEl, 1.2)
            let running = NSRunningApplication(processIdentifier: pid)

            /// The fixture's controls by their identifiers.
            func find() -> ([String: AXUIElement], AXUIElement?) {
                var out: [String: AXUIElement] = [:]
                let window = AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first
                guard let window else { return (out, nil) }
                var queue = [window]
                var seen = 0
                while !queue.isEmpty && seen < 2500 {
                    let cur = queue.removeFirst()
                    seen += 1
                    let v = AX.many(cur, ["AXIdentifier", kAXChildrenAttribute, kAXRoleAttribute])
                    if let id = v[0] as? String, !id.isEmpty, out[id] == nil { out[id] = cur }
                    if (v[2] as? String) == "AXMenu" { continue }
                    queue.append(contentsOf: AX.elements(v[1]))
                }
                return (out, window)
            }

            func until(_ limit: Double = 0.9, _ test: ([String: Any]) -> Bool) async -> Bool {
                var t = 0.0
                while t < limit {
                    if test(state()) { return true }
                    await nap(0.03)
                    t += 0.03
                }
                return test(state())
            }

            func err(_ e: AXError) -> String { e == .success ? "" : "error \(e.rawValue)" }

            func keys(_ text: String, to pid: pid_t) {
                let src = CGEventSource(stateID: .hidSystemState)
                for ch in text.utf16 {
                    var u = ch
                    for down in [true, false] {
                        let e = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: down)
                        e?.keyboardSetUnicodeString(stringLength: 1, unicodeString: &u)
                        e?.postToPid(pid)
                    }
                }
            }

            func run(_ cond: String, front: Bool) async -> [String: Any] {
                var out: [String: Any] = [:]
                let (els, window) = find()
                out["controls_found"] = els.count
                out["fixture_is_front"] = NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
                guard window != nil else { out["error"] = "no window"; return out }

                func go(_ name: String, _ act: () -> String, _ test: @escaping ([String: Any], [String: Any]) -> Bool) async {
                    let was = state()
                    let t0 = Date()
                    let note = act()
                    var t = Trial()
                    t.ok = await until { test(was, $0) }
                    t.ms = ms(t0)
                    t.note = note
                    out[name] = t.dict
                }

                func int(_ s: [String: Any], _ k: String) -> Int { (s[k] as? Int) ?? 0 }
                func str(_ s: [String: Any], _ k: String) -> String { (s[k] as? String) ?? "" }
                func flag(_ s: [String: Any], _ k: String) -> Bool { (s[k] as? Bool) ?? false }

                if let b = els["button"] {
                    await go("press_button", { err(AXUIElementPerformAction(b, kAXPressAction as CFString)) }) { int($1, "button") == int($0, "button") + 1 }
                }
                if let c = els["check"] {
                    await go("tick", { err(AXUIElementPerformAction(c, kAXPressAction as CFString)) }) { flag($1, "check") != flag($0, "check") }
                }
                if let f = els["field"] {
                    let want = "f-\(cond)"
                    await go("set_field", { err(AXUIElementSetAttributeValue(f, kAXValueAttribute as CFString, want as CFTypeRef)) }) { _, _ in
                        AX.string(f, kAXValueAttribute) == want
                    }
                    // Did the app's own code hear of it?
                    var t = (out["set_field"] as? [String: Any]) ?? [:]
                    t["app_was_told"] = str(state(), "field") == want
                    out["set_field"] = t
                }
                if let tv = els["textview"] {
                    let want = "tv-\(cond)"
                    await go("set_textview", { err(AXUIElementSetAttributeValue(tv, kAXValueAttribute as CFString, want as CFTypeRef)) }) { _, _ in
                        AX.string(tv, kAXValueAttribute) == want
                    }
                    var t = (out["set_textview"] as? [String: Any]) ?? [:]
                    t["app_was_told"] = str(state(), "textView") == want
                    out["set_textview"] = t
                    let ins = "INS-\(cond)-"
                    await go("insert_at_caret", {
                        var r = CFRange(location: 0, length: 0)
                        var note = ""
                        if let rv = AXValueCreate(.cfRange, &r) {
                            note = err(AXUIElementSetAttributeValue(tv, kAXSelectedTextRangeAttribute as CFString, rv))
                        }
                        let e = AXUIElementSetAttributeValue(tv, kAXSelectedTextAttribute as CFString, ins as CFTypeRef)
                        return [note, err(e)].filter { !$0.isEmpty }.joined(separator: "; ")
                    }) { _, _ in (AX.string(tv, kAXValueAttribute) ?? "").hasPrefix(ins) }
                    var t2 = (out["insert_at_caret"] as? [String: Any]) ?? [:]
                    t2["app_was_told"] = str(state(), "textView").hasPrefix(ins)
                    out["insert_at_caret"] = t2
                }
                if let table = els["table"] {
                    let rows = AX.elements(AX.attr(table, kAXRowsAttribute))
                    let idx = ["back": 1, "minimized": 2, "hidden": 3, "front": 4][cond] ?? 1
                    if rows.count > idx {
                        await go("select_row", {
                            let e = AXUIElementSetAttributeValue(rows[idx], kAXSelectedAttribute as CFString, kCFBooleanTrue)
                            if e == .success { return "" }
                            let e2 = AXUIElementSetAttributeValue(table, kAXSelectedRowsAttribute as CFString, [rows[idx]] as CFArray)
                            return "row: \(err(e)); through the table: \(e2 == .success ? "ok" : err(e2))"
                        }) { int($1, "selectedRow") == idx }
                    } else {
                        out["select_row"] = Trial(ok: false, ms: 0, note: "rows not listed (\(rows.count))").dict
                    }
                }
                if let p = els["popup"] {
                    let want = str(state(), "popup") == "Two" ? "Three" : "Two"
                    await go("popup_pick", {
                        func item() -> AXUIElement? {
                            for m in AX.elements(AX.attr(p, kAXChildrenAttribute)) {
                                for it in AX.elements(AX.attr(m, kAXChildrenAttribute)) where AX.string(it, kAXTitleAttribute) == want { return it }
                            }
                            return nil
                        }
                        if let it = item() {
                            return "without opening: " + (AXUIElementPerformAction(it, kAXPressAction as CFString) == .success ? "ok" : "refused")
                        }
                        let open = AXUIElementPerformAction(p, kAXPressAction as CFString)
                        Thread.sleep(forTimeInterval: 0.25)
                        guard let it = item() else {
                            for m in AX.elements(AX.attr(p, kAXChildrenAttribute)) { AXUIElementPerformAction(m, kAXCancelAction as CFString) }
                            return "opened (\(err(open))) but no item to pick"
                        }
                        let e = AXUIElementPerformAction(it, kAXPressAction as CFString)
                        return "opened first; pick: \(e == .success ? "ok" : err(e))"
                    }) { str($1, "popup") == want }
                    // Never leave a menu hanging open.
                    for m in AX.elements(AX.attr(p, kAXChildrenAttribute)) where str(state(), "popup") != want {
                        AXUIElementPerformAction(m, kAXCancelAction as CFString)
                    }
                }
                if let b = els["sui-button"] {
                    await go("swiftui_button", { err(AXUIElementPerformAction(b, kAXPressAction as CFString)) }) { int($1, "suiButton") == int($0, "suiButton") + 1 }
                }
                if let t = els["sui-toggle"] {
                    await go("swiftui_toggle", { err(AXUIElementPerformAction(t, kAXPressAction as CFString)) }) { flag($1, "suiToggle") != flag($0, "suiToggle") }
                }
                if let f = els["sui-field"] {
                    let want = "s-\(cond)"
                    await go("swiftui_field_set", { err(AXUIElementSetAttributeValue(f, kAXValueAttribute as CFString, want as CFTypeRef)) }) { str($1, "suiField") == want }
                    var t = (out["swiftui_field_set"] as? [String: Any]) ?? [:]
                    t["note"] = "\(t["note"] ?? "") reads back: \(AX.string(f, kAXValueAttribute) == want ? "the new text" : "not the new text")"
                    out["swiftui_field_set"] = t
                    let ins = "i\(cond.prefix(1))q"
                    await go("swiftui_field_insert", {
                        let a = AXUIElementSetAttributeValue(f, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                        Thread.sleep(forTimeInterval: 0.12)
                        let b = AXUIElementSetAttributeValue(f, kAXSelectedTextAttribute as CFString, ins as CFTypeRef)
                        return [a == .success ? "" : "focus: \(err(a))", err(b)].filter { !$0.isEmpty }.joined(separator: "; ")
                    }) { str($1, "suiField").contains(ins) }
                    let typed = "y\(cond.prefix(1))w"
                    await go("swiftui_field_keys", {
                        let a = AXUIElementSetAttributeValue(f, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                        Thread.sleep(forTimeInterval: 0.12)
                        keys(typed, to: pid)
                        return a == .success ? "" : "focus: \(err(a))"
                    }) { str($1, "suiField").contains(typed) }
                }
                // The web view inside the fixture (WebKit, as in Safari and Mail).
                if let window {
                    let w = await webTrials(cond, root: window, pid: pid, prefix: "webkit_") {
                        guard let d = str(state(), "web").data(using: .utf8),
                              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return [:] }
                        return o
                    }
                    for (k, v) in w { out[k] = v }
                }
                // A command by its place in the menu bar.
                await go("menu_command", {
                    guard let bar = AX.element(appEl, kAXMenuBarAttribute) else { return "no menu bar" }
                    for top in AX.elements(AX.attr(bar, kAXChildrenAttribute)) where AX.string(top, kAXTitleAttribute) == "Fixture" {
                        for m in AX.elements(AX.attr(top, kAXChildrenAttribute)) {
                            for it in AX.elements(AX.attr(m, kAXChildrenAttribute)) where AX.string(it, kAXTitleAttribute) == "Bump" {
                                return err(AXUIElementPerformAction(it, kAXPressAction as CFString))
                            }
                        }
                    }
                    return "command not found"
                }) { int($1, "menu") == int($0, "menu") + 1 }
                // Keys sent to the app alone (not to whatever is in front).
                if let f = els["field"] {
                    let typed = "k\(cond.prefix(1))z"
                    await go("keys_to_app", {
                        let e = AXUIElementSetAttributeValue(f, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                        Thread.sleep(forTimeInterval: 0.15)
                        keys(typed, to: pid)
                        return e == .success ? "" : "focus: \(err(e))"
                    }) { str($1, "field").contains(typed) }
                }
                await go("shortcut_to_app", {
                    let src = CGEventSource(stateID: .hidSystemState)
                    for down in [true, false] {
                        let e = CGEvent(keyboardEventSource: src, virtualKey: 11, keyDown: down)
                        e?.flags = [.maskCommand, .maskAlternate, .maskControl]
                        e?.postToPid(pid)
                    }
                    return ""
                }) { int($1, "menu") == int($0, "menu") + 1 }
                // A click sent to the app alone: no pointer moves.
                if cond == "back" || cond == "front", let b = els["button"], let fr = AX.frame(b) {
                    await go("click_to_app", {
                        let pt = CGPoint(x: fr.midX, y: fr.midY)
                        let src = CGEventSource(stateID: .hidSystemState)
                        for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                            let e = CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: pt, mouseButton: .left)
                            e?.postToPid(pid)
                        }
                        return ""
                    }) { int($1, "button") == int($0, "button") + 1 }
                }
                // A real click with the pointer: only on the fixture's own button, checked first.
                if front, let b = els["button"], let fr = AX.frame(b) {
                    let pt = CGPoint(x: fr.midX, y: fr.midY)
                    var hit: AXUIElement?
                    let sys = AXUIElementCreateSystemWide()
                    let found = AXUIElementCopyElementAtPosition(sys, Float(pt.x), Float(pt.y), &hit) == .success
                    if found, let hit, AX.pid(hit) == pid {
                        await go("click_with_pointer", {
                            let home = CGEvent(source: nil)?.location
                            let src = CGEventSource(stateID: .hidSystemState)
                            for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                                CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: pt, mouseButton: .left)?
                                    .post(tap: .cghidEventTap)
                                Thread.sleep(forTimeInterval: 0.03)
                            }
                            if let home { CGWarpMouseCursorPosition(home) }
                            return "target checked first; pointer put back"
                        }) { int($1, "button") == int($0, "button") + 1 }
                    } else {
                        out["click_with_pointer"] = Trial(ok: false, ms: 0, note: "not tried: something else is at that point").dict
                    }
                }
                return out
            }

            /// The same few acts on a web page under *root*; *read* gives the page's own account.
            func webTrials(_ cond: String, root: AXUIElement, pid: pid_t, prefix: String,
                           read: @escaping () -> [String: Any]) async -> [String: Any] {
                var out: [String: Any] = [:]
                var area: AXUIElement?
                var queue = [root]
                var seen = 0
                while !queue.isEmpty && seen < 3000 && area == nil {
                    let cur = queue.removeFirst()
                    seen += 1
                    let v = AX.many(cur, [kAXRoleAttribute, kAXChildrenAttribute, kAXTitleAttribute])
                    if (v[0] as? String) == "AXWebArea", prefix == "webkit_" || (AX.text(v[2]) ?? "").hasPrefix("FX ") { area = cur; break }
                    queue.append(contentsOf: AX.elements(v[1]))
                }
                guard let area else {
                    out[prefix + "page"] = Trial(ok: false, ms: 0, note: "the page isn't in the tree").dict
                    return out
                }
                var by: [String: AXUIElement] = [:]
                queue = [area]
                seen = 0
                while !queue.isEmpty && seen < 400 {
                    let cur = queue.removeFirst()
                    seen += 1
                    let v = AX.many(cur, [kAXRoleAttribute, kAXChildrenAttribute])
                    if let r = v[0] as? String, by[r] == nil { by[r] = cur }
                    queue.append(contentsOf: AX.elements(v[1]))
                }
                func go(_ name: String, _ act: () -> String, _ test: @escaping ([String: Any], [String: Any]) -> Bool) async {
                    let was = read()
                    let t0 = Date()
                    let note = act()
                    var t = Trial()
                    var waited = 0.0
                    // A page that isn't showing runs its timers once a second.
                    while waited < 2.6 && !test(was, read()) { await nap(0.04); waited += 0.04 }
                    t.ok = test(was, read())
                    t.ms = ms(t0)
                    t.note = note
                    out[prefix + name] = t.dict
                }
                func int(_ s: [String: Any], _ k: String) -> Int { (s[k] as? Int) ?? 0 }
                func str(_ s: [String: Any], _ k: String) -> String { (s[k] as? String) ?? "" }
                func flag(_ s: [String: Any], _ k: String) -> Bool { (s[k] as? Bool) ?? false }
                if let b = by["AXButton"] {
                    await go("press", { err(AXUIElementPerformAction(b, kAXPressAction as CFString)) }) { int($1, "press") == int($0, "press") + 1 }
                }
                if let c = by["AXCheckBox"] {
                    await go("tick", { err(AXUIElementPerformAction(c, kAXPressAction as CFString)) }) { flag($1, "tick") != flag($0, "tick") }
                }
                if let l = by["AXLink"] {
                    await go("link", { err(AXUIElementPerformAction(l, kAXPressAction as CFString)) }) { int($1, "link") == int($0, "link") + 1 }
                }
                if let f = by["AXTextField"] {
                    let want = "w-\(cond)"
                    await go("set_input", { err(AXUIElementSetAttributeValue(f, kAXValueAttribute as CFString, want as CFTypeRef)) }) { str($1, "inputNow") == want }
                    var t = (out[prefix + "set_input"] as? [String: Any]) ?? [:]
                    t["app_was_told"] = str(read(), "input") == want
                    t["note"] = "reads back: \(AX.string(f, kAXValueAttribute) == want ? "the new text" : "not the new text")"
                    out[prefix + "set_input"] = t
                    let typed = "x\(cond.prefix(1))v"
                    await go("keys_to_app", {
                        let e = AXUIElementSetAttributeValue(f, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                        Thread.sleep(forTimeInterval: 0.15)
                        keys(typed, to: pid)
                        return e == .success ? "" : "focus: \(err(e))"
                    }) { str($1, "input").contains(typed) }
                } else {
                    out[prefix + "set_input"] = Trial(ok: false, ms: 0, note: "no text field in the tree").dict
                }
                if let a = by["AXTextArea"] {
                    let ins = "A\(cond.prefix(1))-"
                    await go("insert_at_caret", {
                        let e1 = AXUIElementSetAttributeValue(a, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                        Thread.sleep(forTimeInterval: 0.1)
                        let e2 = AXUIElementSetAttributeValue(a, kAXSelectedTextAttribute as CFString, ins as CFTypeRef)
                        return [e1 == .success ? "" : "focus: \(err(e1))", err(e2)].filter { !$0.isEmpty }.joined(separator: "; ")
                    }) { str($1, "areaNow").contains(ins) }
                }
                return out
            }

            var conds: [String: Any] = [:]
            // In the back: the window shows, another app is the active one.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { before?.activate(); await nap(0.5) }
            conds["back"] = await run("back", front: false)

            if let w = AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first {
                AXUIElementSetAttributeValue(w, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
                await nap(0.9)
                conds["minimized"] = await run("minimized", front: false)
                AXUIElementSetAttributeValue(w, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
                await nap(0.9)
            }
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { before?.activate(); await nap(0.4) }

            running?.hide()
            await nap(0.7)
            conds["hidden"] = await run("hidden", front: false)
            running?.unhide()
            await nap(0.6)

            if !args.contains("--no-front") {
                AXUIElementSetAttributeValue(appEl, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
                running?.activate()
                var t = 0.0
                while NSWorkspace.shared.frontmostApplication?.processIdentifier != pid && t < 2 { await nap(0.1); t += 0.1 }
                await nap(0.3)
                let isFront = NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
                report["fixture_came_front"] = isFront
                conds["front"] = await run("front", front: isFront)
                // Back to where the person was.
                if let before {
                    let el = AXUIElementCreateApplication(before.processIdentifier)
                    AXUIElementSetAttributeValue(el, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
                    before.activate()
                }
                await nap(0.3)
            }
            report["conditions"] = conds

            // The same page in a Chrome of its own: how Chromium (and so Electron) answers.
            if args.contains("--chrome"), let chrome = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.google.Chrome") {
                let dir = NSTemporaryDirectory() + "captain-fixture-chrome-\(ProcessInfo.processInfo.processIdentifier)"
                try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
                let page = dir + "/fixture.html"
                try? fixturePage.write(toFile: page, atomically: true, encoding: .utf8)
                let cfg = NSWorkspace.OpenConfiguration()
                cfg.activates = false
                cfg.createsNewApplicationInstance = true
                cfg.addsToRecentItems = false
                cfg.arguments = ["--user-data-dir=\(dir)/profile", "--no-first-run", "--no-default-browser-check",
                                 "--window-size=520,420", "file://" + page]
                var web: [String: Any] = [:]
                if let capp = try? await NSWorkspace.shared.openApplication(at: chrome, configuration: cfg) {
                    let cpid = capp.processIdentifier
                    let cEl = AXUIElementCreateApplication(cpid)
                    AXUIElementSetMessagingTimeout(cEl, 1.2)
                    var win: AXUIElement?
                    var t = 0.0
                    while win == nil && t < 12 { await nap(0.4); t += 0.4; win = AX.elements(AX.attr(cEl, kAXWindowsAttribute)).first }
                    if AXUIElementSetAttributeValue(cEl, "AXManualAccessibility" as CFString, kCFBooleanTrue) != .success {
                        AXUIElementSetAttributeValue(cEl, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
                    }
                    await nap(1.5)
                    if NSWorkspace.shared.frontmostApplication?.processIdentifier == cpid { before?.activate(); await nap(0.4) }
                    if let win {
                        func read() -> [String: Any] {
                            var queue = [win]
                            var seen = 0
                            while !queue.isEmpty && seen < 3000 {
                                let cur = queue.removeFirst()
                                seen += 1
                                let v = AX.many(cur, [kAXRoleAttribute, kAXChildrenAttribute, kAXTitleAttribute])
                                if (v[0] as? String) == "AXWebArea", let title = AX.text(v[2]), title.hasPrefix("FX "),
                                   let d = String(title.dropFirst(3)).data(using: .utf8),
                                   let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] { return o }
                                queue.append(contentsOf: AX.elements(v[1]))
                            }
                            return [:]
                        }
                        web["is_front"] = NSWorkspace.shared.frontmostApplication?.processIdentifier == cpid
                        web["back"] = await webTrials("back", root: win, pid: cpid, prefix: "", read: read)
                        AXUIElementSetAttributeValue(win, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
                        await nap(0.9)
                        web["minimized"] = await webTrials("minimized", root: win, pid: cpid, prefix: "", read: read)
                        AXUIElementSetAttributeValue(win, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
                        await nap(0.9)
                        if NSWorkspace.shared.frontmostApplication?.processIdentifier == cpid { before?.activate(); await nap(0.4) }
                        capp.hide()
                        await nap(0.7)
                        web["hidden"] = await webTrials("hidden", root: win, pid: cpid, prefix: "", read: read)
                    } else {
                        web["error"] = "Chrome's window never came up"
                    }
                    capp.terminate()
                    await nap(1.0)
                    if !capp.isTerminated { capp.forceTerminate() }
                } else {
                    web["error"] = "couldn't open Chrome"
                }
                try? FileManager.default.removeItem(atPath: dir)
                report["chromium"] = web
            }
            print(Probe.json(report))
        }
    }
}
