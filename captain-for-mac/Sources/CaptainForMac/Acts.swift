import AppKit
import ApplicationServices
import Foundation

// Hands plan H1: what an agent can ask of this Mac, and the answers.
// One request is a dictionary ({"action": "press", "ref": "e12"}); the answer
// says in words what was done, which way, and what changed in the window.
// Nothing outside this process can reach it yet: only the command line
// (--act) and the self-test (--selftest-hands) drive it.
// Every request passes the gate first (Consent.swift): the person's switch,
// their answer for the app, the never list, a yes before what can't be taken back.
//
// This file: the session, the looking (apps, look, find), wait and batch,
// and how an act's effects are read. ActKinds.swift holds the acts.

/// The app's own change signals, counted while an act settles.
final class Watch {
    static let names = [
        kAXWindowCreatedNotification, kAXUIElementDestroyedNotification, kAXFocusedWindowChangedNotification,
        kAXFocusedUIElementChangedNotification, kAXValueChangedNotification, kAXTitleChangedNotification,
        kAXSheetCreatedNotification, kAXDrawerCreatedNotification, kAXMenuOpenedNotification, kAXMenuClosedNotification,
        kAXSelectedRowsChangedNotification, kAXSelectedChildrenChangedNotification, kAXSelectedTextChangedNotification,
        kAXLayoutChangedNotification, kAXCreatedNotification, kAXMainWindowChangedNotification,
        kAXWindowMiniaturizedNotification, kAXWindowDeminiaturizedNotification, kAXApplicationHiddenNotification,
        kAXApplicationShownNotification, kAXApplicationActivatedNotification, kAXRowCountChangedNotification,
        "AXLoadComplete",
    ]

    private var observer: AXObserver?
    private(set) var total = 0
    private(set) var last: Date?

    init?(pid: pid_t, appEl: AXUIElement) {
        var obs: AXObserver?
        let callback: AXObserverCallback = { _, _, _, refcon in
            guard let refcon else { return }
            let me = Unmanaged<Watch>.fromOpaque(refcon).takeUnretainedValue()
            me.total += 1
            me.last = Date()
        }
        guard AXObserverCreate(pid, callback, &obs) == .success, let obs else { return nil }
        observer = obs
        let me = Unmanaged.passUnretained(self).toOpaque()
        for n in Self.names { AXObserverAddNotification(obs, appEl, n as CFString, me) }
        CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(obs), .defaultMode)
    }

    func reset() {
        total = 0
        last = nil
    }

    deinit {
        if let observer { CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .defaultMode) }
    }
}

@MainActor
final class HandsSession {
    /// A step that can't be done, with the reason in words.
    struct Fail: Error {
        let code: String
        let say: String
        init(_ code: String, _ say: String) {
            self.code = code
            self.say = say
        }
    }

    /// A step that was done.
    struct Done {
        var say: String
        var way = ""                // "element" | "insert" | "typing" | "value" | "menu" | "keys" | "pointer"
        var unsure = false          // done as far as the app shows, not confirmed
        var extra: [String: Any] = [:]
        /// For the record, when *say* would tell what was typed.
        var log: String? = nil
    }

    struct Target {
        let app: NSRunningApplication
        let appEl: AXUIElement
        var pid: pid_t { app.processIdentifier }
        var name: String { app.localizedName ?? app.bundleIdentifier ?? "the app" }
    }

    static let maxSteps = 10
    /// Acts whose refusal or doing goes in the record.
    static let acts: Set<String> = ["press", "tick", "set_text", "type", "keys", "menu", "select", "scroll", "show", "open", "clipboard"]
    /// Refusals that are the person's rules, worth a line in the record whatever was asked.
    static let ruled: Set<String> = ["never", "not_allowed", "stopped", "switched_off", "paused", "refused", "no_answer", "alone",
                                     "secret", "unknown_page", "locked"]
    /// A refusal by the person's rules, in a few words for the deck's Activity.
    static let recordWords: [String: String] = [
        "never": "Refused: that is never an agent's.", "not_allowed": "Refused: the person doesn't let it use that app.",
        "stopped": "Refused: the person stopped it.", "switched_off": "Refused: agents can't use this Mac.",
        "paused": "Paused: the person is using the window.", "refused": "The person said no.",
        "no_answer": "The person didn't answer.", "alone": "Refused: a step that needs a yes was inside a batch.",
        "secret": "Refused: a secret is never read or typed.", "unknown_page": "Refused: the page couldn't be told.",
        "locked": "Refused: the screen is locked.", "dropped": "nobody was waiting for it any more.",
    ]
    let reader = ScreenReader()
    let refs = RefTable()
    let gate: HandsGate
    /// The clipboard (the self-test uses one of its own, never the person's).
    var board = NSPasteboard.general
    private var lastApp = ""
    /// The pointer way takes the person's pointer and front app for a moment.
    var allowPointer = true
    /// True once nobody waits for the request being run (the deck gave up, or the connection
    /// went): a batch stops before its next step, a wait stops waiting.
    var dropped: (() -> Bool)?
    static let droppedSay = "Not done: nobody was waiting for this request any more."
    private var currentPid: pid_t?
    private var watches: [pid_t: Watch] = [:]
    private var baselines: [AXKey: (lines: [String], at: Date)] = [:]
    /// Windows looked at before: only a first look waits for a web view to fill in.
    private var seen: Set<AXKey> = []
    /// H5: pieces of text read off a picture of a window, by ref (t1, t2, …).
    var seenRefs: [String: SeenRef] = [:]
    var nextSeen = 1
    /// The last whole picture given of each window: a point (press at=) is a place in it.
    var pictures: [AXKey: Picture] = [:]

    /// A picture of exactly *win*. When another window of the app has the same place and
    /// title, *win* is brought in front of it first (within the app; the app stays where it is).
    func picture(of win: AXUIElement, _ t: Target, frame: CGRect, maxSide: CGFloat) async throws -> CGImage {
        let title = AX.string(win, kAXTitleAttribute) ?? ""
        var got = await ScreenImage.captureExact(pid: t.pid, frame: frame, title: title, maxSide: maxSide)
        if got.rivals > 1 {
            AXUIElementPerformAction(win, kAXRaiseAction as CFString)
            await HandsCLI.nap(0.2)
            got = await ScreenImage.captureExact(pid: t.pid, frame: frame, title: title, maxSide: maxSide)
        }
        if got.rivals == 0 {
            throw Fail("needs_window", "That window isn't on the desktop the person is looking at, so it can't be pictured. Show it first (show, front=true).")
        }
        guard let image = got.image else { throw Fail("no_effect", "Couldn't take a picture of that window.") }
        return image
    }

    init(gate: HandsGate) {
        self.gate = gate
        // The reader of pictures is made ready ahead of the first window that needs it.
        if ScreenImage.allowed { TextReader.shared.start() }
    }

    // ── One request ──

    func run(_ req: [String: Any], inBatch: Bool = false) async -> [String: Any] {
        let t0 = Date()
        var out: [String: Any]
        let action = (req["action"] as? String) ?? ""
        do {
            guard ScreenReader.trusted else {
                throw Fail("no_permission", "Captain for Mac isn't allowed to use Accessibility yet (System Settings › Privacy & Security › Accessibility).")
            }
            try gate.general()
            lastApp = ""
            // An app the person hasn't answered for yet: ask them, then do it.
            var asked = 0
            while true {
                do {
                    out = try await dispatch(action, req, inBatch: inBatch)
                    break
                } catch let need as HandsGate.NeedAnswer {
                    asked += 1
                    guard asked <= 2 else { throw Fail("no_answer", "The person hasn't answered for \(need.name).") }
                    try await gate.settle(need)
                }
            }
            if out["ok"] == nil { out["ok"] = true }
            // What must be true after it.
            if (out["ok"] as? Bool) == true, let then = req["then"] as? [String: Any] {
                var cond = then
                if cond["timeout"] == nil { cond["timeout"] = 2.0 }
                if cond["app"] == nil, let app = req["app"] { cond["app"] = app }
                do {
                    let w = try await wait(cond)
                    out["then"] = w["say"]
                } catch let f as Fail {
                    out["ok"] = false
                    out["code"] = "then_failed"
                    out["say"] = ((out["say"] as? String) ?? "") + " But what should follow didn't: " + f.say
                }
            }
        } catch let f as Fail {
            out = ["ok": false, "code": f.code, "say": f.say]
        } catch {
            out = ["ok": false, "code": "error", "say": error.localizedDescription]
        }
        // The record: what was done, in plain words; never what was typed.
        let ok = (out["ok"] as? Bool) == true
        let code = (out["code"] as? String) ?? ""
        // The same words go back with the answer as "record": what the deck's Activity may show.
        var record: String?
        if action == "batch" {
            // A batch's own line: how far it got and why it stopped, never a step's words.
            let total = (req["steps"] as? [[String: Any]])?.count ?? 0
            let ran = (out["steps"] as? [[String: Any]]) ?? []
            if ok {
                record = "Did \(total) steps."
            } else if ran.isEmpty {
                record = Self.recordWords[code] ?? "Couldn't run the steps (\(code))."
            } else {
                let why = (ran.last?["code"] as? String) ?? ""
                record = "Stopped at step \(ran.count) of \(total)" + (why.isEmpty ? "." : ": " + (Self.recordWords[why] ?? "it couldn't be done (\(why))."))
            }
        } else {
            if ok, Self.acts.contains(action), (out["way"] as? String) != "none" {
                record = (out["log"] as? String) ?? (out["say"] as? String) ?? action
                gate.store.note(gate.agent, lastApp, record ?? "")
            } else if !ok, Self.ruled.contains(code) {
                record = Self.recordWords[code] ?? code
                gate.store.note(gate.agent, lastApp, (out["say"] as? String) ?? code, refused: true)
            } else if !ok, Self.acts.contains(action) {
                record = "Couldn't \(action.replacingOccurrences(of: "_", with: " ")) (\(code))."
                gate.store.note(gate.agent, lastApp, record ?? "", refused: true)
            }
        }
        out["log"] = nil
        out["record"] = record
        if !lastApp.isEmpty { out["in_app"] = lastApp }
        out["action"] = action
        out["ms"] = Int(Date().timeIntervalSince(t0) * 1000)
        return out
    }

    private func dispatch(_ action: String, _ req: [String: Any], inBatch: Bool) async throws -> [String: Any] {
        switch action {
        case "apps": return apps()
        case "look": return try await look(req)
        case "find": return try await find(req)
        case "see": return try await see(req)
        case "press": return try await press(req)
        case "tick": return try await tick(req)
        case "set_text": return try await setText(req)
        case "type": return try await typeText(req)
        case "keys": return try await keys(req)
        case "menu": return try await menu(req)
        case "select": return try await select(req)
        case "scroll": return try await scroll(req)
        case "show": return try await show(req)
        case "open": return try await open(req)
        case "wait": return try await wait(req)
        case "shot": return try await shot(req)
        case "clipboard": return try clipboard(req)
        case "batch":
            guard !inBatch else { throw Fail("bad_request", "A batch can't hold a batch.") }
            return try await batch(req)
        default:
            throw Fail("bad_request", "No action “\(action)”. There are: apps, look, find, see, press, tick, set_text, type, keys, menu, select, scroll, show, open, wait, shot, clipboard, batch.")
        }
    }

    // ── Which app, which window, which element ──

    static func findApp(_ id: String) -> NSRunningApplication? {
        if id.hasPrefix("pid:"), let p = Int32(id.dropFirst(4)) {
            // The system now and then says "no such app" about one that is running: ask twice.
            for attempt in 0..<3 {
                if let a = NSRunningApplication(processIdentifier: p)
                    ?? NSWorkspace.shared.runningApplications.first(where: { $0.processIdentifier == p }) { return a }
                if kill(p, 0) != 0 || attempt == 2 { return nil }
                usleep(60_000)
            }
            return nil
        }
        let running = NSWorkspace.shared.runningApplications.filter { !$0.isTerminated }
        if let a = running.first(where: { $0.bundleIdentifier == id }) { return a }
        let want = norm(id)
        let regular = running.filter { $0.activationPolicy == .regular }
        return regular.first { norm($0.localizedName ?? "") == want }
            ?? regular.first { norm($0.localizedName ?? "").hasPrefix(want) }
    }

    func target(pid: pid_t) throws -> Target {
        guard let app = Self.findApp("pid:\(pid)"), !app.isTerminated else {
            throw Fail("gone", "That app has quit.")
        }
        return try make(app)
    }

    /// Every way to an app goes through here: the gate says whether this agent may use it.
    private func make(_ app: NSRunningApplication) throws -> Target {
        lastApp = app.localizedName ?? ""
        try gate.admit(app)
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(appEl, 1.0)
        currentPid = app.processIdentifier
        return Target(app: app, appEl: appEl)
    }

    func targetApp(_ req: [String: Any]) throws -> Target {
        if let id = req["app"] as? String, !id.isEmpty {
            guard let app = Self.findApp(id) else {
                throw Fail("not_found", "No running app “\(id)”. apps lists what's open; open starts one.")
            }
            return try make(app)
        }
        if let pid = currentPid, let app = Self.findApp("pid:\(pid)"), !app.isTerminated { return try make(app) }
        if let app = NSWorkspace.shared.frontmostApplication, app.processIdentifier != getpid() { return try make(app) }
        throw Fail("not_found", "No app to work in: name one (app).")
    }

    func windows(_ t: Target) -> [AXUIElement] { AX.elements(AX.attr(t.appEl, kAXWindowsAttribute)) }

    func window(_ t: Target, _ req: [String: Any]) throws -> AXUIElement {
        let all = windows(t)
        if let n = req["window"] as? Int {
            guard n >= 1, n <= all.count else { throw Fail("not_found", "\(t.name) has \(all.count) windows; there is no window \(n).") }
            return all[n - 1]
        }
        if let s = req["window"] as? String, !s.isEmpty {
            let want = Self.norm(s)
            let titles = all.map { AX.string($0, kAXTitleAttribute) ?? "" }
            if let i = titles.firstIndex(where: { Self.norm($0) == want }) ?? titles.firstIndex(where: { Self.norm($0).contains(want) }) {
                return all[i]
            }
            let have = titles.filter { !$0.isEmpty }.prefix(8).map { "“\($0)”" }.joined(separator: ", ")
            throw Fail("not_found", "\(t.name) has no window “\(s)”." + (have.isEmpty ? "" : " It has: \(have)."))
        }
        if let w = AX.element(t.appEl, kAXFocusedWindowAttribute) ?? AX.element(t.appEl, kAXMainWindowAttribute) ?? all.first {
            return w
        }
        throw Fail("no_window", "\(t.name) has no window open.")
    }

    /// The window an element is in (a sheet counts as part of its window).
    func windowOf(_ el: AXUIElement) -> AXUIElement? {
        var cur = AX.element(el, kAXWindowAttribute)
        var hops = 0
        while let c = cur, hops < 4 {
            if AX.string(c, kAXRoleAttribute) == "AXWindow" { return c }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        cur = el
        hops = 0
        while let c = cur, hops < 80 {
            if AX.string(c, kAXRoleAttribute) == "AXWindow" { return c }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return nil
    }

    func minimized(_ win: AXUIElement?) -> Bool { win.flatMap { AX.attr($0, kAXMinimizedAttribute) as? Bool } ?? false }

    func onScreen(_ t: Target, _ win: AXUIElement?) -> Bool { !t.app.isHidden && !minimized(win) }

    /// Read a window. A window that shows the person's Flight Deck is refused: nothing of it is kept.
    func walkWindow(_ win: AXUIElement, all: Bool = false, detail: Bool = true, assign: Bool = true) throws -> ElementWalker {
        let w = ElementWalker(viewport: ScreenReader.viewport(of: win), detail: detail, all: all, budget: all ? 2.5 : 1.5,
                              maxNodes: all ? 20_000 : 7000)
        w.walk(win)
        try gate.saw(win, pages: w.pages)
        // On every walk, so an answer's "what changed" compares like with like.
        w.nameByNeighbours()
        if assign { w.assignRefs(refs) }
        return w
    }

    static func webShell(_ app: NSRunningApplication) -> Bool {
        if ScreenReader.chromium.contains(app.bundleIdentifier ?? "") { return true }
        return app.bundleURL.map {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("Contents/Frameworks/Electron Framework.framework").path)
        } ?? false
    }

    static func norm(_ s: String) -> String {
        var t = s.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil).trimmingCharacters(in: .whitespacesAndNewlines)
        while t.hasSuffix("…") || t.hasSuffix(".") { t.removeLast() }
        return t
    }

    func desc(_ e: RefTable.Entry) -> String { e.label.isEmpty ? e.word : "\(e.word) “\(ElementWalker.cut(e.label, 60))”" }

    func desc(_ el: AXUIElement) -> String {
        let v = AX.many(el, [kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute,
                             kAXTitleUIElementAttribute, kAXPlaceholderValueAttribute])
        let role = (v[0] as? String) ?? ""
        let sub = (v[1] as? String) ?? ""
        var label = AX.text(v[2]) ?? ""
        if label.isEmpty { label = AX.text(v[3]) ?? "" }
        if label.isEmpty, let t = v[4], CFGetTypeID(t) == AXUIElementGetTypeID() {
            let te = t as! AXUIElement
            label = AX.string(te, kAXValueAttribute) ?? AX.string(te, kAXTitleAttribute) ?? ""
        }
        if label.isEmpty { label = AX.text(v[5]) ?? "" }
        let word = ElementWalker.word(role: role, subrole: sub, secure: sub == "AXSecureTextField")
        return label.isEmpty ? word : "\(word) “\(ElementWalker.cut(label, 60))”"
    }

    func valueString(_ el: AXUIElement) -> String {
        let v = AX.attr(el, kAXValueAttribute)
        if let s = AX.text(v) { return s }
        if let n = v as? NSNumber { return n.stringValue }
        return ""
    }

    /// The element a ref stands for. An element the app has replaced is found
    /// again by kind, label and place, and only when exactly one thing fits.
    func resolve(_ ref: String) throws -> RefTable.Entry {
        guard let entry = refs.entries[ref] else {
            throw Fail("no_ref", "There is no \(ref). Refs come from look and find.")
        }
        if let app = Self.findApp("pid:\(entry.pid)") {
            lastApp = app.localizedName ?? ""
            try gate.admit(app)
        }
        let (err, role) = AX.raw(entry.ax, kAXRoleAttribute)
        if err == .success, (role as? String) == entry.role { return entry }
        guard let app = Self.findApp("pid:\(entry.pid)"), !app.isTerminated else {
            throw Fail("gone", "The app that had \(ref) has quit.")
        }
        let appEl = AXUIElementCreateApplication(entry.pid)
        AXUIElementSetMessagingTimeout(appEl, 1.0)
        var fits: [Element] = []
        // What's on screen first; everything only when nothing there fits.
        for everything in [false, true] where fits.isEmpty {
            for win in AX.elements(AX.attr(appEl, kAXWindowsAttribute)).prefix(6) {
                let w = try walkWindow(win, all: everything, assign: false)
                fits += w.elements.filter {
                    $0.kind == .control && $0.role == entry.role && $0.label == entry.label && $0.path == entry.path
                }
            }
        }
        if fits.count == 1 {
            refs.rebind(ref, to: fits[0])
            return refs.entries[ref] ?? entry
        }
        if fits.isEmpty { throw Fail("look_again", "\(desc(entry)) (\(ref)) is no longer there. Look again.") }
        throw Fail("look_again", "\(ref) was replaced and \(fits.count) things now fit it; it won't be guessed. Look again.")
    }

    /// The element a step means: by ref, or by what it's called (find).
    func targetElement(_ req: [String: Any]) throws -> (ref: String, entry: RefTable.Entry) {
        if let ref = req["ref"] as? String, !ref.isEmpty { return (ref, try resolve(ref)) }
        guard let q = req["find"] as? String, !q.isEmpty else {
            throw Fail("bad_request", "Say which element: ref (from look) or find (what it's called).")
        }
        let t = try targetApp(req)
        let win = try window(t, req)
        let kind = req["kind"] as? String
        try gate.enter(t.app, win, .read)
        // What's on screen first; the whole window only when that finds nothing.
        var hits = matches(try walkWindow(win), q, kind, controlsOnly: true)
        if hits.exact.isEmpty && hits.loose.isEmpty {
            let w = try walkWindow(win, all: true, detail: false, assign: false)
            let far = matches(w, q, kind, controlsOnly: false)
            hits = (far.exact.compactMap(actable), far.loose.compactMap(actable))
        }
        var pick = hits.exact.isEmpty ? hits.loose : hits.exact
        if pick.count > 1 {
            let shown = pick.filter { !$0.offScreen && $0.enabled }
            if shown.count == 1 { pick = shown }
        }
        if pick.count == 1, let entry = refs.entries[pick[0].ref] { return (pick[0].ref, entry) }
        if pick.isEmpty {
            throw Fail("not_found", "Nothing in “\(AX.string(win, kAXTitleAttribute) ?? "the window")” is called “\(q)”" + (kind.map { " (\($0))" } ?? "") + ". Look to see what is there.")
        }
        let some = pick.prefix(6).map { ElementWalker.line($0) + ($0.path.isEmpty ? "" : " in " + $0.path) }.joined(separator: "; ")
        throw Fail("ambiguous", "“\(q)” fits \(pick.count) things: \(some). Use a ref, or add kind.")
    }

    /// A match from a quick walk of everything, made into something to act on:
    /// a control gets its ref; a text is the nearest thing around it that takes a press.
    func actable(_ e: Element) -> Element? {
        var e = e
        if e.kind == .control {
            e.ref = refs.ref(for: e)
            return e
        }
        guard e.kind == .text else { return nil }
        var cur: AXUIElement? = e.ax
        var hops = 0
        while let c = cur, hops < 4 {
            if ElementWalker.actionNames(c).contains(kAXPressAction) {
                var item = Element(kind: .control, ax: c)
                item.role = AX.string(c, kAXRoleAttribute) ?? "AXGroup"
                item.label = e.label
                item.labelFrom = "contents"
                item.plain = !ElementWalker.controls.contains(item.role)
                item.frame = AX.frame(c)
                item.offScreen = e.offScreen
                item.inWeb = e.inWeb
                item.path = e.path
                item.actions = [kAXPressAction]
                item.ref = refs.ref(for: item)
                return item
            }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return nil
    }

    func matches(_ w: ElementWalker, _ query: String, _ kind: String?, controlsOnly: Bool) -> (exact: [Element], loose: [Element]) {
        let q = Self.norm(query)
        let k = kind.map(Self.norm)
        var exact: [Element] = []
        var loose: [Element] = []
        for e in w.elements {
            if controlsOnly, e.kind != .control { continue }
            if let k, !k.isEmpty {
                let word = ElementWalker.word(e)
                if word != k && !word.contains(k) { continue }
            }
            let label = Self.norm(e.label)
            if label == q {
                exact.append(e)
            } else if label.contains(q) || (!e.secure && Self.norm(e.value).contains(q)) {
                loose.append(e)
            }
        }
        return (exact, loose)
    }

    // ── apps, look, find ──

    func apps() -> [String: Any] {
        let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
        var lines: [String] = []
        var list: [[String: Any]] = []
        for app in NSWorkspace.shared.runningApplications
        where app.activationPolicy == .regular && !app.isTerminated && app.processIdentifier != getpid() {
            let name = app.localizedName ?? "?"
            // What its windows are called is told only for apps the person lets this agent use.
            guard gate.mayList(app) else {
                let bundle = app.bundleIdentifier ?? ""
                let never = gate.ownPids.contains(app.processIdentifier) || NeverList.why(bundle, name: name, terminalsOn: gate.store.terminals) != nil
                    || gate.store.answer(gate.agent, HandsGate.key(app)) == "never"
                lines.append(name + (never ? " — not for agents" : " — the person hasn't been asked yet"))
                list.append(["name": name, "bundle": bundle, "pid": Int(app.processIdentifier), "allowed": false, "never": never])
                continue
            }
            let el = AXUIElementCreateApplication(app.processIdentifier)
            AXUIElementSetMessagingTimeout(el, 0.25)
            let titles = AX.elements(AX.attr(el, kAXWindowsAttribute)).prefix(6).map { AX.string($0, kAXTitleAttribute) ?? "" }
            var state: [String] = []
            if app.processIdentifier == front { state.append("in front") }
            if app.isHidden { state.append("hidden") }
            var line = name + (state.isEmpty ? "" : " (" + state.joined(separator: ", ") + ")")
            let shown = titles.filter { !$0.isEmpty }
            line += titles.isEmpty ? " — no windows" : " — " + (shown.isEmpty ? "\(titles.count) untitled" : shown.map { "“\(ElementWalker.cut($0, 60))”" }.joined(separator: ", "))
            lines.append(line)
            list.append(["name": name, "bundle": app.bundleIdentifier ?? "", "pid": Int(app.processIdentifier),
                         "front": app.processIdentifier == front, "hidden": app.isHidden, "windows": Array(titles), "allowed": true])
        }
        return ["say": lines.joined(separator: "\n"), "apps": list]
    }

    func windowState(_ t: Target, _ win: AXUIElement) -> String {
        if t.app.isHidden { return "hidden" }
        if minimized(win) { return "minimized" }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid {
            if let f = AX.element(t.appEl, kAXFocusedWindowAttribute), !CFEqual(f, win) { return "behind another window" }
            return "in front"
        }
        return "behind another app"
    }

    func look(_ req: [String: Any]) async throws -> [String: Any] {
        // One part of a window, opened: everything inside a list or a group.
        if let ref = req["ref"] as? String, !ref.isEmpty {
            let entry = try resolve(ref)
            let t = try target(pid: entry.pid)
            let win = windowOf(entry.ax)
            try gate.enter(t.app, win, .read)
            let w = ElementWalker(viewport: win.map(ScreenReader.viewport(of:)) ?? .infinite, detail: true, all: true,
                                  budget: 2.5, maxNodes: 20_000)
            w.walk(entry.ax)
            try gate.saw(win ?? entry.ax, pages: w.pages)
            w.assignRefs(refs)
            var out: [String: Any] = ["say": "Inside \(desc(entry)): \(w.elements.count) lines.", "outline": w.outline()]
            if w.hitDeadline { out["cut"] = "Stopped early: it is very large." }
            return out
        }
        let t = try targetApp(req)
        if reader.openWebAccessibility(t.app, t.appEl) { await HandsCLI.nap(0.6) }
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        let all = (req["all"] as? Bool) ?? false
        var w = try walkWindow(win, all: all)
        // A web page builds its tree when first asked: a thin answer gets a second question.
        var tries = 0
        let first = seen.insert(AXKey(el: win)).inserted
        while tries < 3, (Self.webShell(t.app) && w.nodes < 40) || (first && w.hollow > 0 && tries == 0) {
            await HandsCLI.nap(0.35)
            w = try walkWindow(win, all: all)
            tries += 1
        }
        var lines = w.lines()
        baselines[AXKey(el: win)] = (Self.bare(lines), Date())
        let title = AX.string(win, kAXTitleAttribute) ?? ""
        var head = "\(t.name) — window “\(title)” (\(windowState(t, win)))"
        let others = windows(t).filter { !CFEqual($0, win) }.compactMap { AX.string($0, kAXTitleAttribute) }.filter { !$0.isEmpty }
        if !others.isEmpty { head += "\nOther windows: " + others.prefix(6).map { "“\($0)”" }.joined(separator: ", ") }
        if w.deferred > 0 { head += "\n\(w.deferred) parts or rows are off screen: find reads them, scroll brings them in." }
        if w.hitDeadline { head += "\nStopped early: the window is very large." }
        let controls = w.elements.filter { $0.kind == .control }.count
        // A window that shares little of what it shows: what a picture of it reads comes with the look.
        let beyond = await seenBeyond(t, win, w)
        if !beyond.note.isEmpty { lines.append(beyond.note) }
        lines += beyond.lines
        return ["say": head, "outline": lines.joined(separator: "\n"), "controls": controls, "off_screen": w.deferred,
                "seen": beyond.lines.count]
    }

    func find(_ req: [String: Any]) async throws -> [String: Any] {
        guard let q = (req["text"] as? String) ?? (req["find"] as? String), !q.isEmpty else {
            throw Fail("bad_request", "find needs text: what to look for.")
        }
        let t = try targetApp(req)
        if reader.openWebAccessibility(t.app, t.appEl) { await HandsCLI.nap(0.6) }
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        // A quick walk of everything (a list of a thousand rows is all read), then only
        // the matches are asked what they take.
        let w = try walkWindow(win, all: true, detail: false, assign: false)
        let hits = matches(w, q, req["kind"] as? String, controlsOnly: false)
        let limit = min(max((req["limit"] as? Int) ?? 25, 1), 100)
        let found = (hits.exact + hits.loose).sorted { ($0.kind == .control ? 0 : 1) < ($1.kind == .control ? 0 : 1) }
        let lines = found.prefix(limit).map { e -> String in
            let shown = actable(e) ?? e
            return ElementWalker.line(shown) + (shown.path.isEmpty ? "" : "  — in " + shown.path)
        }
        var say = found.isEmpty ? "Nothing in “\(AX.string(win, kAXTitleAttribute) ?? "")” matches “\(q)”."
            : "\(found.count) found" + (found.count > limit ? ", the first \(limit) shown." : ".")
        if w.hitDeadline { say += " The window is very large: not all of it was read." }
        return ["say": say, "found": Array(lines), "count": found.count]
    }

    // ── What an act changed ──

    struct Snap {
        var windows: [AXKey] = []
        var titles: [AXKey: String] = [:]
        var focused: AXKey?
        var focusedWindow: AXKey?
        var hidden = false
        var active = false
    }

    func snap(_ t: Target) -> Snap {
        var s = Snap()
        for w in windows(t) {
            let k = AXKey(el: w)
            s.windows.append(k)
            s.titles[k] = AX.string(w, kAXTitleAttribute) ?? ""
        }
        s.focused = AX.element(t.appEl, kAXFocusedUIElementAttribute).map(AXKey.init)
        s.focusedWindow = AX.element(t.appEl, kAXFocusedWindowAttribute).map(AXKey.init)
        s.hidden = t.app.isHidden
        s.active = t.app.isActive
        return s
    }

    private func watch(_ t: Target) -> Watch? {
        if let w = watches[t.pid] { return w }
        let w = Watch(pid: t.pid, appEl: t.appEl)
        watches[t.pid] = w
        return w
    }

    /// Outline lines without refs and indent: the same thing reads the same from one walk to the next.
    static func bare(_ lines: [String]) -> [String] {
        lines.map { line in
            var s = line.trimmingCharacters(in: .whitespaces)
            if s.hasPrefix("[e"), let close = s.firstIndex(of: "]") {
                s = String(s[s.index(after: close)...]).trimmingCharacters(in: .whitespaces)
            }
            return s
        }
    }

    /// Lines that are new (+) and lines that went (−), in outline order.
    static func diff(_ before: [String], _ after: [String], shown: [String]) -> [String] {
        var have: [String: Int] = [:]
        for l in before { have[l, default: 0] += 1 }
        var added: [String] = []
        var left = have
        for (i, l) in after.enumerated() {
            if let n = left[l], n > 0 { left[l] = n - 1 } else { added.append("+ " + shown[i].trimmingCharacters(in: .whitespaces)) }
        }
        var now: [String: Int] = [:]
        for l in after { now[l, default: 0] += 1 }
        var gone: [String] = []
        for l in before {
            if let n = now[l], n > 0 { now[l] = n - 1 } else { gone.append("− " + l) }
        }
        return gone + added
    }

    /// Run an act and answer with what it changed: the app's own signals say
    /// when it has settled, then the window is read again and compared.
    func withEffects(_ t: Target, window: AXUIElement?, target: RefTable.Entry? = nil, quiet: Double = 0.2, most: Double = 0.45,
                     reportValue: Bool = true, use: HandsGate.Use = .act,
                     _ body: @MainActor () async throws -> Done) async throws -> [String: Any] {
        // The gate: not the deck's pages, not while the person is using the window. The frame goes on it.
        try gate.enter(t.app, window, use)
        if let target, let f = AX.frame(target.ax) { HandsOverlay.shared.flash(f) }
        let watcher = watch(t)
        var beforeLines: [String]? = nil
        if let window {
            let key = AXKey(el: window)
            if let b = baselines[key], Date().timeIntervalSince(b.at) < 2 {
                beforeLines = b.lines
            } else {
                beforeLines = Self.bare(try walkWindow(window).lines())
            }
        }
        let before = snap(t)
        let valueBefore = target.flatMap { $0.secure ? nil : valueString($0.ax) }
        watcher?.reset()

        let done = try await body()

        let t0 = Date()
        while true {
            let el = Date().timeIntervalSince(t0)
            if el >= most { break }
            if let w = watcher {
                if w.total == 0, el >= quiet { break }
                if let last = w.last, Date().timeIntervalSince(last) >= 0.09 { break }
            } else if el >= quiet {
                break
            }
            await HandsCLI.nap(0.02)
        }

        let after = snap(t)
        var say = [done.say]
        var out = done.extra
        out["log"] = done.log ?? done.say
        if !done.way.isEmpty { out["way"] = done.way }
        if done.unsure { out["unsure"] = true }

        let opened = after.windows.filter { !before.windows.contains($0) }
        let closed = before.windows.filter { !after.windows.contains($0) }
        for k in closed.prefix(3) { say.append("The window “\(before.titles[k] ?? "")” closed.") }
        for k in opened.prefix(3) { say.append("A window “\(after.titles[k] ?? "")” opened.") }
        if let first = opened.first, let w = try? walkWindow(first.el) {
            let lines = w.lines(maxChars: 3000)
            baselines[first] = (Self.bare(lines), Date())
            out["opened"] = lines.joined(separator: "\n")
        }
        if let f = after.focused, f != before.focused, target.map({ !CFEqual($0.ax, f.el) }) ?? true {
            say.append("Focus is now on \(desc(f.el)).")
        }
        if after.hidden != before.hidden { say.append(after.hidden ? "\(t.name) is hidden now." : "\(t.name) is showing again.") }
        if after.active, !before.active { say.append("\(t.name) came to the front.") }

        var changed: [String] = []
        if let window, let beforeLines {
            let key = AXKey(el: window)
            if closed.contains(key) || AX.raw(window, kAXRoleAttribute).0 != .success {
                baselines[key] = nil
            } else if let lines = try? walkWindow(window).lines() {
                let bare = Self.bare(lines)
                baselines[key] = (bare, Date())
                changed = Self.diff(beforeLines, bare, shown: lines)
            } else {
                // It was done; what the window shows now isn't an agent's to read.
                baselines[key] = nil
                say.append("The window now shows the person's Flight Deck, which an agent never reads.")
            }
        }
        if let target {
            if AX.raw(target.ax, kAXRoleAttribute).0 != .success {
                say.append("It is gone now.")
            } else if reportValue, let valueBefore {
                let now = valueString(target.ax)
                if now != valueBefore {
                    if ["AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle"].contains(target.role) {
                        say.append(now == "1" ? "It is on now." : "It is not on now.")
                    } else if now.count <= 80 {
                        say.append("It now reads “\(now.replacingOccurrences(of: "\n", with: " ⏎ "))”.")
                    } else {
                        say.append("It now holds \(now.count) characters.")
                    }
                }
            }
        }
        if !changed.isEmpty {
            if changed.count > 30 {
                out["changed"] = Array(changed.prefix(30))
                say.append("\(changed.count) lines of the window changed (the first 30 are listed): look again for the rest.")
            } else {
                out["changed"] = changed
            }
        } else if say.count == 1, !done.unsure, done.extra["quiet"] == nil {
            say.append("Nothing else changed that the app reported.")
        }
        out["quiet"] = nil
        out["say"] = say.joined(separator: " ")
        return out
    }

    // ── wait ──

    /// Is it so right now? With the words for either answer.
    private func holds(_ cond: [String: Any], _ t: Target) -> (Bool, String) {
        if let title = cond["window"] as? String, cond["text"] == nil, cond["ref"] == nil {
            let want = Self.norm(title)
            let has = windows(t).contains { Self.norm(AX.string($0, kAXTitleAttribute) ?? "").contains(want) }
            return (has, "a window “\(title)”")
        }
        if let ref = cond["ref"] as? String {
            guard let entry = refs.entries[ref] else { return (false, ref) }
            let alive = AX.raw(entry.ax, kAXRoleAttribute).0 == .success
            if alive, let want = cond["value"] as? String {
                return (Self.norm(valueString(entry.ax)).contains(Self.norm(want)), "\(desc(entry)) reading “\(want)”")
            }
            return (alive, desc(entry))
        }
        if let text = cond["text"] as? String {
            guard let win = try? window(t, cond), let w = try? walkWindow(win, detail: false, assign: false) else {
                return (false, "“\(text)”")
            }
            let q = Self.norm(text)
            let has = w.elements.contains { Self.norm($0.label).contains(q) || (!$0.secure && Self.norm($0.value).contains(q)) }
            return (has, "“\(text)”")
        }
        return (false, "")
    }

    func wait(_ req: [String: Any]) async throws -> [String: Any] {
        let cond = (req["for"] as? [String: Any]) ?? req
        guard cond["window"] != nil || cond["text"] != nil || cond["ref"] != nil else {
            throw Fail("bad_request", "wait needs what to wait for: window (a title), text (anything in the window), or ref; gone: true waits for it to go.")
        }
        var c = cond
        if c["app"] == nil, let app = req["app"] { c["app"] = app }
        let t = try targetApp(c)
        try gate.enter(t.app, try? window(t, c), .read)
        let gone = (c["gone"] as? Bool) ?? (req["gone"] as? Bool) ?? false
        let limit = min(max((c["timeout"] as? Double) ?? (req["timeout"] as? Double) ?? Double((c["timeout"] as? Int) ?? (req["timeout"] as? Int) ?? 5), 0.1), 30)
        let watcher = watch(t)
        let t0 = Date()
        var what = ""
        while true {
            let (is_, words) = holds(c, t)
            what = words
            if is_ != gone {
                let took = Date().timeIntervalSince(t0)
                let waited = took < 0.05 ? "Already" : String(format: "After %.1f s", took)
                return ["say": gone ? "\(waited): \(what) is gone." : "\(waited): \(what) is there."]
            }
            if Date().timeIntervalSince(t0) >= limit { break }
            if dropped?() == true { throw Fail("dropped", Self.droppedSay) }
            // Until the app says something changed, or a quarter of a second (a web page doesn't always say).
            watcher?.reset()
            let tick = Date()
            while Date().timeIntervalSince(tick) < 0.25, (watcher?.total ?? 0) == 0 { await HandsCLI.nap(0.03) }
        }
        throw Fail("timeout", gone ? String(format: "After %.1f s %@ is still there.", limit, what)
                   : String(format: "After %.1f s there is still no %@.", limit, what))
    }

    // ── batch ──

    func batch(_ req: [String: Any]) async throws -> [String: Any] {
        guard let steps = req["steps"] as? [[String: Any]], !steps.isEmpty else {
            throw Fail("bad_request", "batch needs steps: a list of actions.")
        }
        guard steps.count <= Self.maxSteps else {
            throw Fail("bad_request", "A batch holds at most \(Self.maxSteps) steps; this one has \(steps.count).")
        }
        var results: [[String: Any]] = []
        var ok = true
        // A step that needs the person's yes is never inside a batch.
        gate.inBatch = true
        defer { gate.inBatch = false }
        for var step in steps {
            if dropped?() == true {
                results.append(["ok": false, "code": "dropped", "say": Self.droppedSay])
                ok = false
                break
            }
            // The batch's app and window are every step's, unless a step names its own app.
            let own = step["app"] != nil
            if !own, let app = req["app"] { step["app"] = app }
            if !own, step["window"] == nil, let window = req["window"] { step["window"] = window }
            let r = await run(step, inBatch: true)
            results.append(r)
            if (r["ok"] as? Bool) != true {
                ok = false
                break
            }
        }
        var say = ok ? "All \(steps.count) steps done." : "Stopped at step \(results.count) of \(steps.count): \((results.last?["say"] as? String) ?? "")"
        if ok, let last = results.last?["say"] as? String { say += " Last: " + last }
        var out: [String: Any] = ["ok": ok, "say": say, "steps": results, "done": ok ? results.count : results.count - 1]
        // Why it stopped is the batch's own reason too (a stop by the person reads as one).
        if !ok, let why = results.last?["code"] as? String { out["code"] = why }
        return out
    }
}
