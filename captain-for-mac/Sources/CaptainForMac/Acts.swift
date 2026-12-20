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
    /// Every signal since the watch began. Never set back: "has the app said anything since then?"
    private(set) var ever = 0
    private(set) var last: Date?

    init?(pid: pid_t, appEl: AXUIElement) {
        var obs: AXObserver?
        let callback: AXObserverCallback = { _, _, _, refcon in
            guard let refcon else { return }
            let me = Unmanaged<Watch>.fromOpaque(refcon).takeUnretainedValue()
            me.total += 1
            me.ever += 1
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
        /// "use_browser": the address of the page the window shows, and whose window it is (a bundle id).
        let url: String
        let bundle: String
        init(_ code: String, _ say: String, url: String = "", bundle: String = "") {
            self.code = code
            self.say = say
            self.url = url
            self.bundle = bundle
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
    /// Requests that change nothing.
    static let reads: Set<String> = ["apps", "look", "find", "see", "wait", "shot"]
    /// Acts whose refusal or doing goes in the record.
    static let acts: Set<String> = ["press", "tick", "set_text", "type", "keys", "menu", "select", "scroll", "zoom", "show", "open", "clipboard",
                                    "drag", "drop", "get_file", "put_file"]
    /// Refusals that are the person's rules, worth a line in the record whatever was asked.
    static let ruled: Set<String> = ["never", "not_allowed", "stopped", "switched_off", "paused", "refused", "no_answer", "alone",
                                     "secret", "unknown_page", "locked", "away_off", "asked"]
    /// A refusal by the person's rules, in a few words for the deck's Activity.
    static let recordWords: [String: String] = [
        "never": "Refused: that is never an agent's.", "not_allowed": "Refused: the person doesn't let it use that app.",
        "stopped": "Refused: the person stopped it.", "switched_off": "Refused: agents can't use this Mac.",
        "paused": "Paused: the person is using the window.", "refused": "The person said no.",
        "use_browser": "that window is a web page, which goes to Captain for Chrome.",
        "no_answer": "The person didn't answer.", "alone": "Refused: a step that needs a yes was inside a batch.",
        "secret": "Refused: a secret is never read or typed.", "unknown_page": "Refused: the page couldn't be told.",
        "away_off": "Refused: the task didn't start at the Mac, and away mode is off.",
        "asked": "The person was asked, here and through Flight Deck, and hasn't answered yet.",
        "locked": "Refused: the screen is locked.", "dropped": "nobody was waiting for it any more.",
    ]
    let reader = ScreenReader()
    let refs = RefTable()
    let gate: HandsGate
    /// The clipboard (the self-test uses one of its own, never the person's).
    var board = NSPasteboard.general
    private var lastApp = ""
    private var lastBundle = ""
    /// The pointer way takes the person's pointer and front app for a moment.
    var allowPointer = true
    /// Is the person typing just now? (Front.swift; the self-test answers for them.)
    var personBusy: () -> Bool = HandsSession.personIsBusy
    /// A drag or a drop is under way: it puts its windows in order itself.
    var arranging = false
    /// True once nobody waits for the request being run (the deck gave up, or the connection
    /// went): a batch stops before its next step, a wait stops waiting.
    var dropped: (() -> Bool)?
    static let droppedSay = "Not done: nobody was waiting for this request any more."
    private var currentPid: pid_t?
    /// The most installed apps `apps` names in one answer.
    static let installedCap = 150
    private var watches: [pid_t: Watch] = [:]
    private var baselines: [AXKey: (lines: [String], at: Date)] = [:]
    /// H6: the last reading of a window, used again while its app has said nothing since.
    struct Kept {
        let walker: ElementWalker
        let all: Bool
        let detail: Bool
        let at: Date
        let ever: Int
    }
    private var kept: [AXKey: [Kept]] = [:]
    /// Windows whose last reading held no page. Any other window is read after every step,
    /// batch or not: whose page it shows is checked on each reading.
    private var pageless: Set<AXKey> = []
    /// How long a reading is used again when the app has signalled nothing.
    static let keptFor = 6.0
    /// Readings used again instead of reading the window (a request's cost).
    var reused = 0
    /// H6: what the agent has been told of each window: its last look, brought up to date by
    /// what each act answered. A later look answers with the difference.
    struct Told {
        var lines: [String]
        var fullAt: Date
        var at: Date
        let all: Bool
    }
    private var told: [AXKey: Told] = [:]
    /// A whole outline given this long ago is taken as still known to the agent.
    static let toldFor = 240.0
    /// While a batch runs: each window its steps touched, as it read before the first of them.
    private var batchBefore: [AXKey: [String]]? = nil
    private var batchOrder: [AXKey] = []
    /// Windows looked at before: only a first look waits for a web view to fill in.
    private var seen: Set<AXKey> = []
    /// H5: pieces of text read off a picture of a window, by ref (t1, t2, …).
    var seenRefs: [String: SeenRef] = [:]
    var nextSeen = 1
    /// The last whole picture given of each window: a point (press at=) is a place in it.
    var pictures: [AXKey: Picture] = [:]
    /// The windows an agent works from their picture: an act in one answers with what it changed in the picture.
    var byPicture: Set<AXKey> = []
    /// Windows whose agent was told that keys can be held (ActKinds, keys).
    var toldHold: Set<AXKey> = []
    /// The window that had the focus when text or keys last went to each app: where the agent has been typing.
    var typedIn: [pid_t: AXUIElement] = [:]
    /// An app's menu commands by their ⌘ shortcut, as last read (ActKinds, keys).
    struct MenuCommand {
        let el: AXUIElement
        let path: String
    }
    var menuKeys: [pid_t: (bar: String, at: Date, items: [String: MenuCommand])] = [:]
    /// What each window read as when it last looked as it does (Seen): a window that hasn't changed isn't read again.
    var keptReads: [AXKey: KeptRead] = [:]
    /// What a request cost: how many times a window was read, and how long that took.
    var walks = 0
    var walkMs = 0.0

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
        if !inBatch {
            // Away mode: a question asked for another request of this agent's is over once it goes on to change something.
            (gate.asker as? AwayAsker)?.step(agent: gate.agent, req, acts: !Self.reads.contains(action))
            walks = 0
            walkMs = 0
            reused = 0
        }
        do {
            guard ScreenReader.trusted else {
                throw Fail("no_permission", "Captain for Mac isn't allowed to use Accessibility yet (System Settings › Privacy & Security › Accessibility).")
            }
            try gate.general()
            lastApp = ""
            lastBundle = ""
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
            let after = (req["then"] as? [String: Any]) ?? (req["then"] as? String).flatMap { $0.isEmpty ? nil : ["text": $0] }
            if (out["ok"] as? Bool) == true, let then = after {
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
            if !f.url.isEmpty { out["url"] = f.url }
            if !f.bundle.isEmpty { out["bundle"] = f.bundle }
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
            } else if !ok, code == "use_browser" {
                // Not a failure and no rule of the person's: the page is worked through Captain for Chrome
                // (or here after all, when the deck finds it in no browser of the extension's).
                record = nil
            } else if !ok, Self.acts.contains(action) {
                record = "Couldn't \(action.replacingOccurrences(of: "_", with: " ")) (\(code))."
                gate.store.note(gate.agent, lastApp, record ?? "", refused: true)
            }
        }
        out["log"] = nil
        out["record"] = record
        if !lastApp.isEmpty { out["in_app"] = lastApp }
        if !lastBundle.isEmpty { out["in_bundle"] = lastBundle }       // which app it was, for the notes the agent has on it
        out["action"] = action
        out["ms"] = Int(Date().timeIntervalSince(t0) * 1000)
        if !inBatch { out["cost"] = ["walks": walks, "walk_ms": Int(walkMs), "reused": reused] }
        return out
    }

    private func dispatch(_ action: String, _ req: [String: Any], inBatch: Bool) async throws -> [String: Any] {
        switch action {
        case "apps": return apps(req)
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
        case "zoom": return try await zoom(req)
        case "show": return try await show(req)
        case "open": return try await open(req)
        case "wait": return try await wait(req)
        case "shot": return try await shot(req)
        case "clipboard": return try clipboard(req)
        case "drag": return try await drag(req)
        case "drop": return try await drop(req)
        case "get_file": return try await getFile(req)
        case "put_file": return try putFile(req)
        case "batch":
            guard !inBatch else { throw Fail("bad_request", "A batch can't hold a batch.") }
            return try await batch(req)
        default:
            throw Fail("bad_request", "No action “\(action)”. There are: apps, look, find, see, press, tick, set_text, type, keys, menu, select, scroll, zoom, show, open, drag, drop, get_file, put_file, wait, shot, clipboard, batch.")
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

    /// The app a step with no app named works in.
    func work(in pid: pid_t) { currentPid = pid }

    /// Every way to an app goes through here: the gate says whether this agent may use it.
    private func make(_ app: NSRunningApplication) throws -> Target {
        lastApp = app.localizedName ?? ""
        lastBundle = app.bundleIdentifier ?? ""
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

    /// In a batch, before a step that types without saying where: did a step since text last went out close the
    /// window that had the focus, and is the focus now somewhere the typing would go wrong? Where the agent last
    /// typed in this app is where it means to go on; when that isn't known, any app with more than one window
    /// left is in doubt. Nil: go on.
    func strayFocus(_ pid: pid_t, since was: (el: AXUIElement, name: String, step: Int)) async -> String? {
        let appEl = AXUIElementCreateApplication(pid)
        func windows() -> [AXUIElement] { AX.elements(AX.attr(appEl, kAXWindowsAttribute)) }
        var focus = AX.element(appEl, kAXFocusedWindowAttribute)
        // Still there and still in focus: nothing closed.
        if let focus, CFEqual(focus, was.el), windows().contains(where: { CFEqual($0, was.el) }) { return nil }
        // A window on its way out keeps the focus for a moment: where the focus settles is what counts.
        var waited = 0.0
        while waited < 0.3, focus.map({ CFEqual($0, was.el) }) ?? true {
            await HandsCLI.nap(0.05)
            waited += 0.05
            focus = AX.element(appEl, kAXFocusedWindowAttribute)
        }
        guard let now = focus, !CFEqual(now, was.el) else { return nil }
        let all = windows()
        // Gone: it no longer has the focus and is no window of the app any more. (A window that opened over one
        // still there is where the typing was meant to go. Some apps leave a sheet or a dialog out of their
        // list of windows while it is up, which is why the focus is asked first.)
        guard AX.raw(was.el, kAXRoleAttribute).0 != .success || !all.contains(where: { CFEqual($0, was.el) }) else { return nil }
        var place = desc(now)
        if let focused = AX.element(appEl, kAXFocusedUIElementAttribute), !CFEqual(focused, now) { place += " (\(desc(focused)))" }
        let began = "Step \(was.step) closed \(was.name), which had the focus, and the focus is now in \(place)"
        let rest = "Nothing more was sent: the next step types without saying where, and would have typed there unseen. "
            + "To type there, send the remaining steps again as they are; to type somewhere else, name the window (window=…) or press in it first."
        if let last = typedIn[pid], all.contains(where: { CFEqual($0, last) }) {
            if CFEqual(last, now) { return nil }
            return "\(began), not in \(desc(last)) where you last typed. \(rest)"
        }
        guard all.filter({ !minimized($0) }).count >= 2 else { return nil }
        return "\(began); the app has other windows too. \(rest)"
    }

    /// Read a window. A window that shows the person's Flight Deck is refused: nothing of it is kept.
    func walkWindow(_ win: AXUIElement, all: Bool = false, detail: Bool = true, assign: Bool = true) throws -> ElementWalker {
        let t0 = Date()
        defer {
            walks += 1
            walkMs += Date().timeIntervalSince(t0) * 1000
        }
        // The app's signals are counted from before the reading: one that comes during it makes it old.
        var pid: pid_t = 0
        AXUIElementGetPid(win, &pid)
        let ever = pid > 0 ? watch(pid: pid)?.ever : nil
        let w = ElementWalker(viewport: ScreenReader.viewport(of: win), detail: detail, all: all, budget: all ? 2.5 : 1.5,
                              maxNodes: all ? 20_000 : 7000)
        w.walk(win)
        let key = AXKey(el: win)
        do {
            try gate.saw(win, pages: w.pages)
        } catch {
            kept[key] = nil
            throw error
        }
        // On every walk, so an answer's "what changed" compares like with like.
        w.nameByNeighbours()
        if assign { w.assignRefs(refs) }
        // Kept for the next step, unless it holds a page (a page doesn't always say it changed,
        // and whose page it is gets checked on every reading) or wasn't read to the end.
        var mine = (kept[key] ?? []).filter { $0.all != all || $0.detail != detail }
        let plain = w.webAreas == 0 && w.pages.isEmpty
        // (A reading with the extra questions is the window's outline: kept only with its refs.)
        if let ever, plain, !w.hitDeadline, w.hollow == 0, assign || !detail {
            mine.append(Kept(walker: w, all: all, detail: detail, at: Date(), ever: ever))
        }
        kept[key] = mine.isEmpty ? nil : mine
        if plain { pageless.insert(key) } else { pageless.remove(key) }
        if pageless.count > 64 { pageless = [key] }
        if kept.count > 24 { kept = kept.filter { Date().timeIntervalSince($0.value.first?.at ?? .distantPast) < 60 } }
        return w
    }

    /// The last reading of *win* of this kind, when the app has signalled nothing since and it is recent.
    /// (A window that changes without saying so is read again by anything that finds nothing in this.)
    func keptWalk(_ win: AXUIElement, all: Bool = false, detail: Bool = true) -> ElementWalker? {
        let key = AXKey(el: win)
        guard let k = kept[key]?.first(where: { $0.all == all && $0.detail == detail }) else { return nil }
        var pid: pid_t = 0
        AXUIElementGetPid(win, &pid)
        guard let now = watches[pid]?.ever, now == k.ever, Date().timeIntervalSince(k.at) < Self.keptFor else {
            kept[key] = kept[key]?.filter { !($0.all == all && $0.detail == detail) }
            return nil
        }
        reused += 1
        return k.walker
    }

    /// Nothing read of this window is used again (an act was just done in it).
    func forgetKept(_ win: AXUIElement?) {
        if let win { kept[AXKey(el: win)] = nil }
    }

    /// The agent's turn is over: what it was told of the windows is taken as forgotten,
    /// so the next turn's first look gives a whole outline.
    func turnOver() {
        told = [:]
        kept = [:]
        pageless = []
    }

    static func webShell(_ app: NSRunningApplication) -> Bool {
        if ScreenReader.chromium.contains(app.bundleIdentifier ?? "") { return true }
        return app.bundleURL.map {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("Contents/Frameworks/Electron Framework.framework").path)
        } ?? false
    }

    nonisolated static func norm(_ s: String) -> String {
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
            lastBundle = app.bundleIdentifier ?? ""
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
                let w: ElementWalker
                do {
                    w = try walkWindow(win, all: everything, assign: false)
                } catch let f as Fail where f.code == "use_browser" {
                    // A web page in one of the app's windows, which may not be the one the ref was in:
                    // nothing of it is searched. A ref that was in it reads as gone, and a look says why.
                    continue
                }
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
        if let ref = req["ref"] as? String, !ref.isEmpty {
            let entry = try resolve(ref)
            // The window's own gate before anything of the element is read or focused: a ref can be
            // older than what its window shows now.
            if let t = try? target(pid: entry.pid) { try gate.enter(t.app, windowOf(entry.ax), .read) }
            return (ref, entry)
        }
        guard let q = req["find"] as? String, !q.isEmpty else {
            throw Fail("bad_request", "Say which element: ref (from look) or find (what it's called).")
        }
        let t = try targetApp(req)
        let win = try window(t, req)
        let kind = req["kind"] as? String
        try gate.enter(t.app, win, .read)
        // The reading kept from the step before, when the app has said nothing since and exactly
        // one thing in it fits and is still there. Anything else is settled by reading the window.
        if let k = keptWalk(win) {
            let had = matches(k, q, kind, controlsOnly: true)
            var one = had.exact.isEmpty ? had.loose : had.exact
            if one.count > 1 {
                let shown = one.filter { !$0.offScreen && $0.enabled }
                if shown.count == 1 { one = shown }
            }
            if one.count == 1, let entry = refs.entries[one[0].ref], AX.raw(entry.ax, kAXRoleAttribute).0 == .success {
                return (one[0].ref, entry)
            }
            reused -= 1
        }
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

    /// What is open; with all=true also what is installed and not open (find = a part of a name, to narrow it).
    func apps(_ req: [String: Any] = [:]) -> [String: Any] {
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
        var out: [String: Any] = ["apps": list]
        if (req["all"] as? Bool) ?? false {
            let open = Set(list.compactMap { ($0["name"] as? String).map(Self.norm) })
            let want = Self.norm((req["find"] as? String) ?? "")
            let rest = Installed.all().filter { !$0.system && !open.contains(Self.norm($0.name)) && (want.isEmpty || Self.norm($0.name).contains(want)) }
            let names = rest.prefix(Self.installedCap).map(\.name)
            lines.append("")
            lines.append(names.isEmpty ? "Installed and not open: none" + (want.isEmpty ? "." : " whose name has “\(want)”.")
                         : "Installed and not open (open starts one by its name): " + names.joined(separator: ", ")
                           + (rest.count > names.count ? " — and \(rest.count - names.count) more: narrow it with find='a part of the name'." : "."))
            out["installed"] = Array(names)
        }
        out["say"] = lines.joined(separator: "\n")
        return out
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
            await bringForward(t, win)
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
        gate.looked.insert(t.app.processIdentifier)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        await bringForward(t, win)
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
        let key = AXKey(el: win)
        let bare = Self.bare(lines)
        baselines[key] = (bare, Date())
        let title = AX.string(win, kAXTitleAttribute) ?? ""
        var head = "\(t.name) — window “\(title)” (\(windowState(t, win)))"
        // A window the agent was given whole a moment ago: only what is different now.
        let whole = (req["full"] as? Bool) ?? false
        // (Not a window read by picture: what it shows isn't in these lines. And not one whose
        // lines came in another order: the outline is given again.)
        if !whole, let was = told[key], was.all == all, Date().timeIntervalSince(was.fullAt) < Self.toldFor,
           lines.count >= Self.shortFrom, !w.hitDeadline, !thin(w), let changed = Self.delta(was.lines, lines) {
            if changed.count * 3 <= max(lines.count, was.lines.count) {
                let ago = Self.ago(Date().timeIntervalSince(was.at))
                told[key]?.lines = lines
                told[key]?.at = Date()
                var out: [String: Any] = ["controls": w.elements.filter { $0.kind == .control }.count, "off_screen": w.deferred,
                                          "seen": 0, "same": changed.isEmpty]
                if changed.isEmpty {
                    out["say"] = head + "\nNothing in it has changed since you last read it (\(ago)): the outline and the refs you have still hold. (full=true lists the whole window again.)"
                } else {
                    out["say"] = head + "\n\(changed.count) \(changed.count == 1 ? "line has" : "lines have") changed since you last read it (\(ago)); the rest, and its refs, are as they were. (full=true lists the whole window again.)"
                    out["changed"] = changed
                }
                return out
            }
        }
        told[key] = Told(lines: lines, fullAt: Date(), at: Date(), all: all)
        if told.count > 24 { told = told.filter { Date().timeIntervalSince($0.value.at) < Self.toldFor } }
        let others = windows(t).filter { !CFEqual($0, win) }.compactMap { AX.string($0, kAXTitleAttribute) }.filter { !$0.isEmpty }
        if !others.isEmpty { head += "\nOther windows: " + others.prefix(6).map { "“\($0)”" }.joined(separator: ", ") }
        if w.deferred > 0 { head += "\n\(w.deferred) parts or rows are off screen: find reads them, scroll brings them in." }
        if w.hitDeadline { head += "\nStopped early: the window is very large." }
        let controls = w.elements.filter { $0.kind == .control }.count
        // A window that shares little of what it shows: what a picture of it reads comes with the look.
        let beyond = await seenBeyond(t, win, w)
        if !beyond.note.isEmpty { lines.append(beyond.note) }
        lines += beyond.lines
        var out: [String: Any] = ["say": head, "outline": lines.joined(separator: "\n"), "controls": controls, "off_screen": w.deferred,
                                  "seen": beyond.lines.count]
        if byPicture.contains(AXKey(el: win)) { out["by_picture"] = true }
        return out
    }

    /// An outline shorter than this is always given whole: the difference would save nothing.
    static let shortFrom = 12

    /// What is different between two outlines as they were shown (refs and depth count: a thing the
    /// app made anew, or moved to another group, is a changed line). Nil when the lines that stayed
    /// came in another order: that isn't told in a few lines.
    static func delta(_ before: [String], _ after: [String]) -> [String]? {
        var have: [String: Int] = [:]
        for l in before { have[l, default: 0] += 1 }
        var added: [String] = []
        var stayedAfter: [String] = []
        for l in after {
            if let n = have[l], n > 0 {
                have[l] = n - 1
                stayedAfter.append(l)
            } else {
                added.append("+ " + l.trimmingCharacters(in: .whitespaces))
            }
        }
        var now: [String: Int] = [:]
        for l in after { now[l, default: 0] += 1 }
        var gone: [String] = []
        var stayedBefore: [String] = []
        for l in before {
            if let n = now[l], n > 0 {
                now[l] = n - 1
                stayedBefore.append(l)
            } else {
                gone.append("− " + l.trimmingCharacters(in: .whitespaces))
            }
        }
        guard stayedBefore == stayedAfter else { return nil }
        return gone + added
    }

    static func ago(_ s: TimeInterval) -> String {
        s < 90 ? "\(max(1, Int(s))) s ago" : "\(Int(s / 60)) min ago"
    }

    func find(_ req: [String: Any]) async throws -> [String: Any] {
        guard let q = (req["text"] as? String) ?? (req["find"] as? String), !q.isEmpty else {
            throw Fail("bad_request", "find needs text: what to look for.")
        }
        let t = try targetApp(req)
        if reader.openWebAccessibility(t.app, t.appEl) { await HandsCLI.nap(0.6) }
        gate.looked.insert(t.app.processIdentifier)
        let win = try window(t, req)
        try gate.enter(t.app, win, .read)
        await bringForward(t, win)
        // A quick walk of everything (a list of a thousand rows is all read), then only
        // the matches are asked what they take.
        var w: ElementWalker
        var hits: (exact: [Element], loose: [Element])
        if let k = keptWalk(win, all: true, detail: false) {
            w = k
            hits = matches(w, q, req["kind"] as? String, controlsOnly: false)
            // "Nothing" is never said from memory, and neither is a thing that has gone.
            let some = (hits.exact + hits.loose).prefix(25)
            if some.isEmpty || some.contains(where: { AX.raw($0.ax, kAXRoleAttribute).0 != .success }) {
                reused -= 1
                w = try walkWindow(win, all: true, detail: false, assign: false)
                hits = matches(w, q, req["kind"] as? String, controlsOnly: false)
            }
        } else {
            w = try walkWindow(win, all: true, detail: false, assign: false)
            hits = matches(w, q, req["kind"] as? String, controlsOnly: false)
        }
        let limit = min(max((req["limit"] as? Int) ?? 25, 1), 100)
        let found = (hits.exact + hits.loose).sorted { ($0.kind == .control ? 0 : 1) < ($1.kind == .control ? 0 : 1) }
        let lines = found.prefix(limit).map { e -> String in
            let shown = actable(e) ?? e
            return ElementWalker.line(shown) + (shown.path.isEmpty ? "" : "  — in " + shown.path)
        }
        var say = found.isEmpty ? "Nothing in “\(AX.string(win, kAXTitleAttribute) ?? "")” matches “\(q)”."
            : "\(found.count) found" + (found.count > limit ? ", the first \(limit) shown." : ".")
        if w.hitDeadline { say += " The window is very large: not all of it was read." }
        // An app that draws its window itself names next to nothing in its outline: "nothing" there says little.
        // What a picture of the window reads is looked through as well (as press with a name does).
        if found.isEmpty, let seen = await findInPicture(q, t, win, limit: limit) { return seen }
        return ["say": say, "found": Array(lines), "count": found.count]
    }

    /// find, in what a picture of the window reads: the pieces that say *q*, each with its ref and place, and
    /// those words inside a longer piece with their own place. Nil when no picture can be read now, or none says it.
    func findInPicture(_ q: String, _ t: Target, _ win: AXUIElement, limit: Int) async -> [String: Any]? {
        guard ScreenImage.allowed, onScreen(t, win), let read = try? await readWindow(t, win, patience: 2.5) else { return nil }
        let want = Self.norm(q)
        guard !want.isEmpty else { return nil }
        let rows = assignSeen(read.texts, win: win, pid: t.pid)
        var lines: [String] = []
        var inside = false
        for r in rows {
            if let s = Self.spot(of: want, in: r.text), s != r.text.box {
                inside = true
                lines.append("“\(ElementWalker.cut(q, 60))” at " + Self.onGrid(CGPoint(x: s.midX, y: s.midY), read.frame.size)
                             + " (words of [\(r.ref)] “\(ElementWalker.cut(r.text.text, 60))”)")
            } else if Self.norm(r.text.text).contains(want) {
                lines.append(Self.seenLine(r.ref, r.text, in: read.frame.size))
            }
        }
        guard !lines.isEmpty else { return nil }
        byPicture.insert(AXKey(el: win))
        let n = lines.count
        var say = "Nothing in the outline of “\(AX.string(win, kAXTitleAttribute) ?? "")” matches “\(q)”, but a picture of the window "
            + "reads it at \(n) place\(n == 1 ? "" : "s")" + (n > limit ? ", the first \(limit) shown" : "") + ". " + Self.placeNote
            + " Press a piece by its ref."
        if inside { say += " Words of a longer piece have no ref of their own: press them at their point, with expect." }
        return ["say": say, "found": Array(lines.prefix(limit)), "count": n, "by_picture": true]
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

    private func watch(_ t: Target) -> Watch? { watch(pid: t.pid) }

    private func watch(pid: pid_t) -> Watch? {
        if let w = watches[pid] { return w }
        // Watches of apps that have quit are let go.
        if watches.count > 16 {
            watches = watches.filter { NSRunningApplication(processIdentifier: $0.key)?.isTerminated == false }
        }
        let appEl = AXUIElementCreateApplication(pid)
        let w = Watch(pid: pid, appEl: appEl)
        watches[pid] = w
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

    /// Why a window that was just worked isn't read back, in the agent's words.
    static func notRead(_ error: Error) -> String {
        (error as? Fail)?.code == "use_browser"
            ? "The window now shows a web page, which isn't read here: look at it to go on."
            : "The window now shows the person's Flight Deck, which an agent never reads."
    }

    /// Run an act and answer with what it changed: the app's own signals say
    /// when it has settled, then the window is read again and compared.
    func withEffects(_ t: Target, window: AXUIElement?, target: RefTable.Entry? = nil, quiet: Double = 0.2, most: Double = 0.45,
                     reportValue: Bool = true, use: HandsGate.Use = .act, picture read: Read? = nil, aim: CGPoint? = nil,
                     _ body: @MainActor () async throws -> Done) async throws -> [String: Any] {
        // The gate: not the deck's pages, not while the person is using the window. The frame goes on it.
        try gate.enter(t.app, window, use)
        await bringForward(t, window)
        if let target, let f = AX.frame(target.ax) { HandsOverlay.shared.flash(f) }
        let watcher = watch(t)
        var beforeLines: [String]? = nil
        let batching = batchBefore != nil
        if let window {
            let key = AXKey(el: window)
            if batching, batchBefore?[key] != nil {
                // Read before an earlier step of this batch: the batch answers with the whole difference.
            } else {
                let lines: [String]
                if let b = baselines[key], Date().timeIntervalSince(b.at) < 2 {
                    lines = b.lines
                } else if let k = keptWalk(window) {
                    lines = Self.bare(k.lines())
                } else {
                    lines = Self.bare(try walkWindow(window).lines())
                }
                if batching {
                    batchBefore?[key] = lines
                    batchOrder.append(key)
                } else {
                    beforeLines = lines
                }
            }
        }
        let before = snap(t)
        let valueBefore = target.flatMap { $0.secure ? nil : valueString($0.ax) }
        // A window worked from its picture: pictured right before the act, to tell what the act changes in it.
        var watched: Watched?
        if let window, read != nil || byPicture.contains(AXKey(el: window)) { watched = await watchPicture(t, window, read: read) }
        watcher?.reset()

        let done: Done
        do {
            done = try await body()
        } catch {
            kept = [:]
            throw error
        }
        // Nothing read before this is used again.
        kept = [:]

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

        var after = snap(t)
        // An app busy with what the step started answers nothing for a moment, and its windows read as gone. A
        // window has closed when the app says it is no more, not when the app says nothing.
        var silent = false
        func unanswered() -> Bool {
            !t.app.isTerminated && before.windows.contains { k in
                !after.windows.contains(k) && { let e = AX.raw(k.el, kAXRoleAttribute).0; return e != .success && e != .invalidUIElement }()
            }
        }
        if unanswered() {
            let s0 = Date()
            while unanswered(), Date().timeIntervalSince(s0) < 2.5 {
                await HandsCLI.nap(0.25)
                after = snap(t)
            }
            silent = unanswered()
        }
        var say = [done.say]
        var out = done.extra
        out["log"] = done.log ?? done.say
        if !done.way.isEmpty { out["way"] = done.way }
        if done.unsure { out["unsure"] = true }

        let opened = after.windows.filter { !before.windows.contains($0) }
        // (A window still there, though the app left it out of its list for a moment, hasn't closed either.)
        let closed = silent ? [] : before.windows.filter { !after.windows.contains($0) && AX.raw($0.el, kAXRoleAttribute).0 != .success }
        if silent {
            say.append("\(t.name) isn't answering right now (it may be busy with what the step started), so whether its windows are still there can't be told yet: wait a moment, then look.")
        }
        for k in closed.prefix(3) { say.append("The window “\(before.titles[k] ?? "")” closed.") }
        for k in opened.prefix(3) { say.append("A window “\(after.titles[k] ?? "")” opened.") }
        // The window that opened, where it lies over the one the step was done in (points from that one's corner).
        var over: (frame: CGRect, title: String)?
        if let first = opened.first, let w = try? walkWindow(first.el) {
            var lines = w.lines(maxChars: 3000)
            baselines[first] = (Self.bare(lines), Date())
            // A window opened from one that is worked from its picture is as likely drawn by the app itself. It
            // is read from its own picture at once: its places are on its own grid, and a place of it counted
            // in the first window's picture (where it may show, lying over it) would be another place in it.
            if watched != nil, let window, ScreenImage.allowed, onScreen(t, first.el),
               let r = try? await readWindow(t, first.el, patience: 2.5), !r.texts.isEmpty {
                let rows = assignSeen(r.texts, win: first.el, pid: t.pid)
                byPicture.insert(first)
                let title = after.titles[first] ?? ""
                lines.append("Read from a picture of “\(title)”" + (rows.count > Self.maxOpened ? " (the first \(Self.maxOpened) of \(rows.count) pieces)" : "")
                             + ". It has its own picture and its own grid: a place below is counted in it, not in the window the step was done in.")
                lines += Self.seenLines(Array(rows.prefix(Self.maxOpened)), in: r.frame.size)
                if let base = AX.frame(window) { over = (r.frame.offsetBy(dx: -base.minX, dy: -base.minY), title) }
            }
            out["opened"] = lines.joined(separator: "\n")
        }
        if let f = after.focused, f != before.focused, target.map({ !CFEqual($0.ax, f.el) }) ?? true {
            say.append("Focus is now on \(desc(f.el)).")
        }
        if after.hidden != before.hidden { say.append(after.hidden ? "\(t.name) is hidden now." : "\(t.name) is showing again.") }
        if after.active, !before.active { say.append("\(t.name) came to the front.") }

        var changed: [String] = []
        if let window, batching {
            // The batch reads the window once, when its steps are over. A window that may hold a
            // page is read all the same: whose page it shows now is checked before the next step.
            let key = AXKey(el: window)
            baselines[key] = nil
            if !pageless.contains(key), AX.raw(window, kAXRoleAttribute).0 == .success {
                do { _ = try walkWindow(window) } catch {
                    told[key] = nil
                    say.append(Self.notRead(error))
                }
            }
        } else if let window, let beforeLines {
            let key = AXKey(el: window)
            if closed.contains(key) || AX.raw(window, kAXRoleAttribute).0 != .success {
                baselines[key] = nil
                told[key] = nil
            } else {
                do {
                    let lines = try walkWindow(window).lines()
                    let bare = Self.bare(lines)
                    baselines[key] = (bare, Date())
                    changed = Self.diff(beforeLines, bare, shown: lines)
                    heard(key, before: beforeLines, after: lines, all: changed.count <= Self.maxChanged)
                } catch {
                    // It was done; what the window shows now isn't an agent's to read.
                    baselines[key] = nil
                    told[key] = nil
                    say.append(Self.notRead(error))
                }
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
        if let watched, let window, let seen = await pictureAfter(watched, t, window, aim: aim, under: over) {
            say.append(seen.say)
            changed += seen.lines
            out["by_picture"] = true
            out["picture_changed"] = seen.changed
            if let image = seen.image, let jpeg = ScreenImage.jpeg(image) {
                out["image"] = jpeg.base64EncodedString()
                out["image_type"] = "image/jpeg"
                if let box = seen.box, let frame = AX.frame(window) { out["image_box"] = Self.gridBox(box, frame.size) }
                if seen.aim { out["image_kind"] = "aim" }
            }
        }
        if !changed.isEmpty {
            if changed.count > Self.maxChanged {
                out["changed"] = Array(changed.prefix(Self.maxChanged))
                say.append("\(changed.count) lines of the window changed (the first \(Self.maxChanged) are listed): look again for the rest.")
            } else {
                out["changed"] = changed
            }
        } else if say.count == 1, !done.unsure, done.extra["quiet"] == nil, !batching {
            // Compared and found the same: said so plainly, so the agent doesn't spend a round on a look.
            say.append(window != nil && beforeLines != nil
                       ? "The window's outline is the same as before it, so a look now would show nothing new."
                       : "Nothing else changed that the app reported.")
        }
        out["quiet"] = nil
        out["say"] = say.joined(separator: " ")
        return out
    }

    static let maxChanged = 30
    /// How many pieces of a window that just opened are listed with the step that opened it.
    static let maxOpened = 40

    /// A path's kinds of place without their names: “window “Budget sheet” › sheet” → “window › sheet”.
    static func kinds(inPath path: String) -> String {
        var out = ""
        var quoted = 0
        for ch in path {
            if ch == "“" { quoted += 1 } else if ch == "”" { quoted = max(0, quoted - 1) } else if quoted == 0 { out.append(ch) }
        }
        return out
    }

    /// The agent has now been told how *key* reads (an act's answer listed every difference),
    /// or not all of it (*all* false: its next look compares with what it knew before).
    private func heard(_ key: AXKey, before: [String], after shown: [String], all: Bool) {
        guard all, let was = told[key], !was.all, Self.bare(was.lines) == before else { return }
        told[key]?.lines = shown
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
            let kind = (cond["kind"] as? String).map(Self.norm) ?? ""
            let place = (cond["in"] as? String).map(Self.norm) ?? ""
            let has = w.elements.contains { e in
                guard Self.norm(e.label).contains(q) || (!e.secure && Self.norm(e.value).contains(q)) else { return false }
                if !kind.isEmpty, !ElementWalker.word(e).contains(kind) { return false }
                if !place.isEmpty, !Self.norm(Self.kinds(inPath: e.path)).contains(place) { return false }
                return true
            }
            return (has, (kind.isEmpty ? "" : "a \(kind) ") + "“\(text)”" + (place.isEmpty ? "" : " in a \(place)"))
        }
        return (false, "")
    }

    /// How long a wait that names nothing pauses: the seconds given, five at most. Nil when none are given.
    static func pause(_ v: Any?) -> Double? {
        guard let s = (v as? NSNumber)?.doubleValue ?? (v as? String).flatMap(Double.init), s > 0 else { return nil }
        return min(max(s, 0.1), 5)
    }

    func wait(_ req: [String: Any]) async throws -> [String: Any] {
        let cond = (req["for"] as? [String: Any]) ?? req
        guard cond["window"] != nil || cond["text"] != nil || cond["ref"] != nil else {
            // Only a time: a short pause, for what moves by itself (a game's animation, a picture still drawing).
            if let s = Self.pause(req["timeout"] ?? req["seconds"]) {
                await HandsCLI.nap(s)
                return ["say": String(format: "Paused %.1f s.", s)]
            }
            throw Fail("bad_request", "wait needs what to wait for: window (a title), text (anything in the window), or ref; gone: true waits for it to go. With only a timeout it is a pause of that many seconds (5 at most).")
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
            var (is_, words) = holds(c, t)
            what = words
            // In a window worked from its picture the words are in the picture, not in the outline.
            if !is_, let text = c["text"] as? String, c["kind"] == nil, c["in"] == nil, let win = try? window(t, c),
               byPicture.contains(AXKey(el: win)), let read = try? await readWindow(t, win, patience: 2.5) {
                is_ = Self.reads(text, in: read.texts)
            }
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

    /// Do these words stand in what was read off a picture? Along one line, also across keys or tiles that each
    /// hold a letter of them.
    static func reads(_ text: String, in texts: [SeenText]) -> Bool {
        let want = norm(text)
        guard !want.isEmpty else { return false }
        let tight = want.replacingOccurrences(of: " ", with: "")
        for row in Geometry.rows(texts, box: { $0.box }) {
            let words = row.map { norm($0.text) }.filter { !$0.isEmpty }
            if words.joined(separator: " ").contains(want) || words.joined().contains(tight) { return true }
        }
        return false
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
        // The window that had the focus before the steps since text last went out. When one of them closed it,
        // where the focus went next is the app's choice, and a step that types without saying where would type
        // there unseen.
        var before: (el: AXUIElement, name: String, step: Int)?
        // A step that needs the person's yes is never inside a batch.
        gate.inBatch = true
        batchBefore = [:]
        batchOrder = []
        defer {
            gate.inBatch = false
            batchBefore = nil
            batchOrder = []
        }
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
            let action = (step["action"] as? String) ?? ""
            let types = action == "type" || action == "keys"
            let pid = (step["app"] as? String).flatMap { Self.findApp($0)?.processIdentifier } ?? currentPid
            let appEl = pid.map { AXUIElementCreateApplication($0) }
            let had = appEl.flatMap { AX.element($0, kAXFocusedWindowAttribute) }
            if types, step["ref"] == nil, step["find"] == nil, step["window"] == nil, let before, let pid,
               let stray = await strayFocus(pid, since: before) {
                results.append(["ok": false, "code": "focus_moved", "say": stray])
                ok = false
                break
            }
            var r = await run(step, inBatch: true)
            if (r["ok"] as? Bool) == true {
                if types {
                    before = nil
                } else if before == nil, let had {
                    before = (had, desc(had), results.count + 1)
                }
            }
            if (r["code"] as? String) == "asked" {
                if results.isEmpty {
                    r["say"] = ((r["say"] as? String) ?? "") + " (This step is the first of a batch: send the whole batch again, unchanged.)"
                } else {
                    // Steps before it are done: a kept answer would be for a batch that must not be sent again.
                    (gate.asker as? AwayAsker)?.desk.drop(agent: gate.agent, why: "moved_on")
                    r["say"] = HandsGate.askedInBatch(done: results.count)
                }
            }
            results.append(r)
            if (r["ok"] as? Bool) != true {
                ok = false
                break
            }
        }
        // Of the pictures the steps came with (what each changed in a window worked from its picture), the last
        // one travels with the batch's answer.
        var shown: [String: Any] = [:]
        var byPicture = false
        for i in results.indices {
            if let image = results[i]["image"] {
                let aim = (results[i]["image_kind"] as? String) == "aim"
                // What a step changed outranks the close-up of a click that changed nothing.
                if !aim || shown["image"] == nil || shown["image_kind"] != nil {
                    shown = ["image": image, "image_type": results[i]["image_type"] ?? "image/jpeg", "image_step": i + 1]
                    if let box = results[i]["image_box"] { shown["image_box"] = box }
                    if aim { shown["image_kind"] = "aim" }
                }
            }
            if results[i]["by_picture"] != nil { byPicture = true }
            for key in ["image", "image_type", "image_box", "image_kind"] { results[i][key] = nil }
        }
        // A step whose close-up doesn't travel doesn't say it is attached.
        for i in results.indices where (shown["image_kind"] as? String) != "aim" || (shown["image_step"] as? Int) != i + 1 {
            if let say = results[i]["say"] as? String, say.contains(Self.aimNote) { results[i]["say"] = say.replacingOccurrences(of: Self.aimNote, with: "") }
        }
        if byPicture { shown["by_picture"] = true }
        var say = ok ? "All \(steps.count) steps done." : "Stopped at step \(results.count) of \(steps.count): \((results.last?["say"] as? String) ?? "")"
        var out: [String: Any] = ["ok": ok, "steps": results, "done": ok ? results.count : results.count - 1]
        for (k, v) in shown { out[k] = v }
        // What the steps changed, all told: each window they worked is read once and
        // compared with how it read before the first of them.
        var changed: [String] = []
        var cut = false
        var read = 0
        var unread = 0
        for key in batchOrder {
            guard let before = batchBefore?[key] else { continue }
            guard AX.raw(key.el, kAXRoleAttribute).0 == .success else {
                baselines[key] = nil
                told[key] = nil
                unread += 1
                continue
            }
            // This reading passes the gate like any other: after a stop, a lock, the switch going
            // off or nobody waiting any more, nothing is read.
            var pid: pid_t = 0
            AXUIElementGetPid(key.el, &pid)
            guard dropped?() != true, let t = try? target(pid: pid), (try? gate.general()) != nil,
                  (try? gate.enter(t.app, key.el, .read)) != nil else {
                baselines[key] = nil
                unread += 1
                continue
            }
            let lines: [String]
            do {
                lines = try walkWindow(key.el).lines()
            } catch {
                baselines[key] = nil
                told[key] = nil
                unread += 1
                say += " " + Self.notRead(error).replacingOccurrences(of: "The window now", with: "A window now")
                continue
            }
            read += 1
            let bare = Self.bare(lines)
            baselines[key] = (bare, Date())
            var mine = Self.diff(before, bare, shown: lines)
            heard(key, before: before, after: lines, all: mine.count <= Self.maxChanged)
            if mine.count > Self.maxChanged {
                mine = Array(mine.prefix(Self.maxChanged))
                cut = true
            }
            if batchOrder.count > 1, !mine.isEmpty { changed.append("In “\(AX.string(key.el, kAXTitleAttribute) ?? "")”:") }
            changed += mine
        }
        if !changed.isEmpty {
            out["changed"] = changed
            if cut { say += " More lines changed than are listed: look again for the rest." }
        } else if read > 0, unread == 0 {
            say += " The window reads the same as before the steps."
        }
        out["say"] = say
        // Why it stopped is the batch's own reason too (a stop by the person reads as one).
        if !ok, let why = results.last?["code"] as? String { out["code"] = why }
        if !ok, let page = results.last?["url"] as? String { out["url"] = page }
        if !ok, let whose = results.last?["bundle"] as? String { out["bundle"] = whose }
        return out
    }
}
