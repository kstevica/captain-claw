import AppKit
import ApplicationServices

// Hands plan H7a: Mac recordings — show a process once, an agent does it again.
//
// While the person records, this notes what they do in their apps as steps an
// agent can follow later with the `mac` tool: an app brought up, a press on a
// button, a tick, what a field read when they left it, a choice in a pop-up, a
// menu command, a shortcut. Each step names what it was done to the way the
// window's outline names it (its kind, its name, what it sits in), so the agent
// finds it again by name, not by place.
//
// What it never keeps:
//   · keystrokes — a field is read once, when the person leaves it;
//   · what is typed into a secret field — only that something was. A field counts
//     as secret when the system says so, when it was secret at any moment of
//     this recording (one that shows its text after "show password" still is),
//     or when its name says so (password, PIN, code…);
//   · what an app that runs commands shows (a terminal's window is its whole
//     screen, not a field): typing there becomes a step for the person to write;
//   · anything in an app no agent may use (password managers, the system's own
//     prompts, this app): those steps are left out and counted;
//   · anything at all until the person presses Record, or after Stop.
// Nothing leaves the Mac while recording: the steps go to the deck only when
// the person has looked them over and pressed Save (RecordingsView.swift).

/// One step of a recording, as the person sees it and as the deck takes it.
struct RecStep: Identifiable, Equatable {
    var id: String
    var kind: String             // open | press | type | select | tick | menu | key | do
    var app = ""
    var bundle = ""
    var window = ""
    var role = ""                // "button", "text field": the outline's word for it
    var name = ""
    var inside = ""              // what it sits in: "sheet", "toolbar"
    var near = ""                // no name of its own: the text beside it
    var value = ""
    var secret = false
    var options: [String] = []
    var checked = false
    var double = false
    var key = ""                 // "cmd+shift+s", "return"
    var path = ""                // "File › Export as PDF…"
    var text = ""                // a step in the person's own words
    var note = ""                // their instruction for the step
    var ask = ""                 // "" (the same every time) | before | during | agent
    var hint = ""                // what happened there, when the recorder couldn't name it (shown to the person only)
    var fill = false             // a step in words the person still has to write

    /// Its value can differ from one run to the next.
    var takesValue: Bool { (kind == "type" && !secret) || kind == "select" }

    var target: String {
        if !name.isEmpty { return role.isEmpty ? "“\(name)”" : "the \(role) “\(name)”" }
        if !near.isEmpty { return "the \(role.isEmpty ? "thing" : role) beside “\(near)”" }
        return role.isEmpty ? "the thing there" : "the \(role)"
    }

    /// What was done, in the words the agent will be given.
    var sentence: String {
        switch kind {
        case "do": return text.isEmpty ? hint : text
        case "open": return "Open \(app)"
        case "menu": return "Choose the menu command \(path)"
        case "press": return "\(double ? "Double-click" : "Press") \(target)"
        case "tick": return "\(checked ? "Tick" : "Untick") \(target)"
        case "key": return "Press \(key)" + (role.isEmpty && name.isEmpty ? "" : " in \(target)")
        case "type":
            if secret { return "A secret was typed into \(target) (not recorded)" }
            return value.isEmpty ? "Clear \(target)" : "Put “\(value)” into \(target)"
        case "select": return "Choose “\(value)” in \(target)"
        default: return ""
        }
    }

    var place: String {
        guard kind != "do", kind != "open", !app.isEmpty else { return "" }
        return app + (window.isEmpty || window == app ? "" : " — \(window)") + (inside.isEmpty ? "" : " (\(inside))")
    }

    /// As the deck takes it (flight_deck/mac_recordings.py).
    var payload: [String: Any] {
        var o: [String: Any] = ["id": id, "kind": kind]
        if kind == "do" {
            o["text"] = text
            return o
        }
        o["app"] = app
        if !bundle.isEmpty { o["bundle"] = bundle }
        if !window.isEmpty { o["window"] = window }
        if !note.isEmpty { o["note"] = note }
        var t: [String: String] = [:]
        if !role.isEmpty { t["role"] = role }
        if !name.isEmpty { t["name"] = name }
        if !inside.isEmpty { t["in"] = inside }
        if !near.isEmpty { t["near"] = near }
        if !t.isEmpty { o["target"] = t }
        switch kind {
        case "menu": o["path"] = path
        case "key": o["key"] = key
        case "press": if double { o["double"] = true }
        case "tick": o["checked"] = checked
        case "type":
            if secret { o["secret"] = true } else {
                o["value"] = value
                if !ask.isEmpty { o["ask"] = ask }
            }
        case "select":
            o["value"] = value
            if !options.isEmpty { o["options"] = options }
            if !ask.isEmpty { o["ask"] = ask }
        default: break
        }
        return o
    }
}

/// An app's menus, as it reports them: the item under the pointer, a menu closing.
final class MenuWatch {
    private var observer: AXObserver?
    var onEvent: ((String, AXUIElement) -> Void)?

    init?(pid: pid_t) {
        var obs: AXObserver?
        let callback: AXObserverCallback = { _, el, name, refcon in
            guard let refcon else { return }
            Unmanaged<MenuWatch>.fromOpaque(refcon).takeUnretainedValue().onEvent?(name as String, el)
        }
        guard AXObserverCreate(pid, callback, &obs) == .success, let obs else { return nil }
        observer = obs
        let appEl = AXUIElementCreateApplication(pid)
        let me = Unmanaged.passUnretained(self).toOpaque()
        for n in [kAXMenuItemSelectedNotification, kAXMenuClosedNotification] {
            AXObserverAddNotification(obs, appEl, n as CFString, me)
        }
        CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(obs), .commonModes)
    }

    deinit {
        if let observer { CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .commonModes) }
    }
}

@MainActor
final class Recorder: ObservableObject {
    static let shared = Recorder()

    @Published private(set) var on = false
    @Published private(set) var steps: [RecStep] = []
    /// App → how many things done there were left out (apps no agent may use).
    @Published private(set) var left: [String: Int] = [:]
    @Published private(set) var startedAt = Date()
    /// The recording holds as many steps as it may: what was done after that isn't in it.
    @Published private(set) var full = false

    /// Whether the person lets agents into terminals (a recording of what no agent may do is no use).
    var terminalsOn: () -> Bool = { HandsStore.shared.terminals }
    /// The longest text a field's step carries; a longer one becomes a step for the person to write.
    static let maxValue = 2000
    static let maxSteps = 300

    private struct Where {
        var app = ""
        var bundle = ""
        var window = ""
    }

    private struct Target {
        var role = ""
        var name = ""
        var inside = ""
        var near = ""
    }

    /// The field the person is in: read when they leave it.
    private struct Field {
        let el: AXUIElement
        var before: String?          // nil: not known (they were already typing when it was noticed)
        var typed = false
        var seen: String?            // what it read a moment after the last key (it may be gone by the time they leave)
        let secure: Bool
        var length: Int?             // a secret field: how many characters it held (never which)
        var clicked = false          // they clicked into it (a secret field's keys aren't seen by anyone else)
        let at: Where
        let target: Target
    }

    /// A pop-up they opened: what it reads afterwards says what they chose.
    private struct Popup {
        let el: AXUIElement
        let before: String
        var chosen: String?
        let at: Where
        let target: Target
    }

    /// The menu item under the pointer.
    private struct Hot {
        let el: AXUIElement
        let frame: CGRect?
        var closedAt: Date?
    }

    private var monitor: Any?
    private var activation: NSObjectProtocol?
    private var watches: [pid_t: MenuWatch] = [:]
    private var field: Field?
    private var popup: Popup?
    private var hot: Hot?
    private var lastPress: (key: AXKey, at: Date, index: Int)?
    private var loose: (app: Where, count: Int)?
    private var lastApp = ""
    private var counter = 0
    /// Fields that were secret at some moment of this recording, by element and by name.
    private var secretEls: [AXUIElement] = []
    private var secretNames: Set<String> = []
    private let own = ProcessInfo.processInfo.processIdentifier

    // ── Record, stop ──

    /// *listen*: follow the person's mouse and keyboard (the self-test feeds its own instead).
    func start(listen: Bool = true) {
        guard !on else { return }
        steps = []
        left = [:]
        full = false
        secretEls = []
        secretNames = []
        lastSkipped = ""
        notAField = nil
        field = nil
        popup = nil
        hot = nil
        lastPress = nil
        loose = nil
        lastApp = ""
        counter = 0
        startedAt = Date()
        on = true
        guard listen else { return }
        let mask: NSEvent.EventTypeMask = [.leftMouseDown, .leftMouseUp, .keyDown]
        monitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] e in
            MainActor.assumeIsolated { self?.handle(e) }
        }
        activation = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { [weak self] n in
            let pid = (n.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication)?.processIdentifier
            MainActor.assumeIsolated { if let pid { self?.switched(to: pid) } }
        }
        if let front = NSWorkspace.shared.frontmostApplication { watch(front.processIdentifier) }
    }

    /// Another app came to the front (a click, Cmd+Tab, the Dock): what the person was in the
    /// middle of in the app before it is noted now, not credited to this one.
    func switched(to pid: pid_t) {
        guard on else { return }
        if let f = field, AX.pid(f.el) != pid { settle() }
        if let p = popup, AX.pid(p.el) != pid { settle() }
        if loose != nil { settle() }
        watch(pid)
    }

    /// Stop, with what the person was in the middle of (a field, a pop-up) noted first.
    @discardableResult
    func stop() -> [RecStep] {
        guard on else { return steps }
        settle()
        on = false
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        if let activation { NSWorkspace.shared.notificationCenter.removeObserver(activation) }
        activation = nil
        watches = [:]
        field = nil
        popup = nil
        hot = nil
        return steps
    }

    func discard() {
        stop()
        steps = []
        left = [:]
        full = false
        secretEls = []
        secretNames = []
    }

    /// The recording as the deck takes it.
    static func payload(name: String, about: String, steps: [RecStep]) -> [String: Any] {
        // A step the recorder couldn't name and the person didn't write is left out: its hint
        // (which quotes an app's window) is for their eyes, never the agent's.
        ["name": name, "about": about, "where": "mac",
         "steps": steps.filter { !($0.kind == "do" && $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }.map(\.payload)]
    }

    // ── What the person does ──

    /// An event as the monitor passes it (the self-test feeds its own).
    func feed(_ e: NSEvent) { handle(e) }

    private func handle(_ e: NSEvent) {
        guard on, RealInput.notOurs(e) else { return }
        switch e.type {
        case .leftMouseDown:
            if let pt = e.cgEvent?.location { clicked(at: pt, count: e.clickCount) }
        case .leftMouseUp:
            if let pt = e.cgEvent?.location { released(at: pt) }
        case .keyDown:
            if !e.isARepeat { keyed(code: e.keyCode, flags: e.modifierFlags, chars: e.charactersIgnoringModifiers ?? "") }
        default: break
        }
    }

    /// The mouse went down at a point of the screen (top-left origin).
    func clicked(at pt: CGPoint, count: Int = 1) {
        guard on else { return }
        let wide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(wide, 0.4)
        var hit: AXUIElement?
        guard AXUIElementCopyElementAtPosition(wide, Float(pt.x), Float(pt.y), &hit) == .success, let hit else { return }
        acted(on: hit, count: count, at: pt)
    }

    /// The mouse came up: over a menu item, that item is what was chosen.
    func released(at pt: CGPoint) {
        guard on, let h = hot else { return }
        if let closed = h.closedAt, Date().timeIntervalSince(closed) > 0.6 {
            hot = nil
            return
        }
        guard h.frame?.contains(pt) == true else { return }
        hot = nil
        chose(item: h.el)
    }

    /// A press of the mouse on *raw* (or on the control it is part of).
    func acted(on raw: AXUIElement, count: Int = 1, at pt: CGPoint? = nil) {
        guard on else { return }
        let pid = AX.pid(raw)
        guard pid != own, pid > 0, let app = NSRunningApplication(processIdentifier: pid) else { return }
        AXUIElementSetMessagingTimeout(raw, 0.4)
        let role = AX.string(raw, kAXRoleAttribute) ?? ""
        // Menus are followed by what their app reports (the item under the pointer when the mouse comes up).
        if ["AXMenuItem", "AXMenuBarItem", "AXMenu", "AXMenuBar"].contains(role) { return }
        let bundle = app.bundleIdentifier ?? ""
        if bundle == "com.apple.dock" {
            settle()
            return                       // the app it brings up is noted with the first step in it
        }
        if skips(bundle: bundle, name: app.localizedName ?? "an app") {
            settle()
            return
        }
        // The same thing clicked again at once: a double-click of the step just noted.
        if count >= 2, let last = lastPress, Date().timeIntervalSince(last.at) < 0.9, last.index < steps.count,
           steps[last.index].kind == "press", sameControl(last.key.el, raw, pt) {
            steps[last.index].double = true
            return
        }
        let (at, found) = describe(raw, app: app, point: pt)
        guard let found else {
            // Nothing there has a name (a canvas, a picture of a window): the person says it in words.
            settle()
            add(RecStep(id: nextID(), kind: "do", app: at.app,
                        hint: "You clicked in \(at.app)\(at.window.isEmpty ? "" : ", window “\(ElementWalker.cut(at.window, 60))”,") where nothing has a name.",
                        fill: true))
            return
        }
        let el = found.el
        let t = found.target
        // A click into the field they are already in is part of typing there.
        if let f = field, CFEqual(f.el, el) { return }
        settle()
        if ElementWalker.texty.contains(found.role) {
            // A terminal's window is its whole screen, prompt and output: it is never read as a field.
            if NeverList.terminals.contains(bundle) { return }
            field = Field(el: el, before: found.secure ? "" : found.value, secure: found.secure,
                          length: found.secure ? Self.length(el) : nil, clicked: true, at: at, target: t)
            return
        }
        switch found.role {
        case "AXPopUpButton":
            popup = Popup(el: el, before: found.value, at: at, target: t)
        case "AXCheckBox", "AXSwitch", "AXToggle":
            // The mouse is down, the box turns when it comes up: what it will read, checked a moment later.
            let was = Self.isOn(found.value)
            let index = add(step("tick", at, t) { $0.checked = !was })
            Task { @MainActor [weak self] in
                await HandsCLI.nap(0.5)
                guard let self, let index, index < self.steps.count, self.steps[index].kind == "tick",
                      let now = AX.attr(el, kAXValueAttribute) else { return }
                self.steps[index].checked = Self.isOn(Self.text(now))
            }
        case "AXSlider", "AXIncrementor", "AXStepper":
            add(RecStep(id: nextID(), kind: "do", app: at.app,
                        hint: "You moved \(RecStep(id: "", kind: "press", role: t.role, name: t.name, near: t.near).target) in \(at.app): say what to set it to.",
                        fill: true))
        default:
            if let index = add(step("press", at, t)) { lastPress = (AXKey(el: raw), Date(), index) }
        }
    }

    /// A menu item was chosen (the pointer came up over it, or Return while it was the one lit).
    func chose(item el: AXUIElement) {
        guard on else { return }
        let pid = AX.pid(el)
        guard pid != own, pid > 0, let app = NSRunningApplication(processIdentifier: pid) else { return }
        AXUIElementSetMessagingTimeout(el, 0.4)
        guard (AX.string(el, kAXRoleAttribute) ?? "") == "AXMenuItem" else { return }
        // A menu inside a menu: opening it chooses nothing.
        if !AX.elements(AX.attr(el, kAXChildrenAttribute)).isEmpty { return }
        if (AX.attr(el, kAXEnabledAttribute) as? Bool) == false { return }
        let title = AX.string(el, kAXTitleAttribute) ?? ""
        guard !title.isEmpty else { return }
        let bundle = app.bundleIdentifier ?? ""
        if skips(bundle: bundle, name: app.localizedName ?? "an app") {
            settle()
            return
        }
        // Up from the item: the menus it is in, and what they hang from.
        var titles = [title]
        var owner: AXUIElement?
        var barred = false
        var cur = AX.element(el, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 12 {
            let r = AX.string(c, kAXRoleAttribute) ?? ""
            if r == "AXMenuBar" { barred = true; break }
            if r == "AXMenuItem" || r == "AXMenuBarItem" {
                titles.insert(AX.string(c, kAXTitleAttribute) ?? "", at: 0)
            } else if r != "AXMenu" {
                owner = c
                break
            }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        // A pop-up's own menu: the choice is the step.
        if let owner, (AX.string(owner, kAXRoleAttribute) ?? "") == "AXPopUpButton" {
            if let p = popup, CFEqual(p.el, owner) {
                popup?.chosen = title
                return                   // noted when what the pop-up reads has settled
            }
            settle()
            let (at, found) = describe(owner, app: app, point: nil)
            guard let found, found.value != title else { return }
            add(step("select", at, found.target) {
                $0.value = title
                $0.options = Self.options(of: owner)
            })
            return
        }
        if popup != nil, owner == nil, !barred {
            // Its menu doesn't say what it hangs from: taken as the open pop-up's.
            popup?.chosen = title
            return
        }
        settle()
        let at = place(app)
        if barred {
            let path = titles.filter { !$0.isEmpty }.joined(separator: " › ")
            add(step("menu", at, Target()) { $0.path = path })
        } else {
            add(step("press", at, Target(role: "menu item", name: title, inside: "menu")))
        }
    }

    /// A key went down. *app*: whose it is (the app in front, unless the test says).
    func keyed(code: UInt16, flags: NSEvent.ModifierFlags, chars: String, app given: NSRunningApplication? = nil) {
        guard on else { return }
        // Inside an open menu the keys steer the menu.
        if let h = hot, h.closedAt == nil {
            if code == 36 || code == 76 || code == 49 {
                hot = nil
                chose(item: h.el)
                return
            }
            if code == 53 { hot = nil }
            return
        }
        // Whose key it is: the app that holds the keyboard (a search panel over another app has it
        // without being in front), else the one in front.
        guard let app = given ?? focusOwner() ?? NSWorkspace.shared.frontmostApplication else { return }
        if app.processIdentifier == own {
            if field != nil || popup != nil || loose != nil { settle() }
            return
        }
        let bundle = app.bundleIdentifier ?? ""
        // The field noted is in another app than the one typed into now: it is done with.
        if let f = field, AX.pid(f.el) != app.processIdentifier { settle() }
        if NeverList.why(bundle, name: app.localizedName ?? "", terminalsOn: terminalsOn()) != nil {
            // Typing in an app no agent may use: one thing left out, not one per key.
            if field != nil || popup != nil || loose != nil { settle() }
            if lastSkipped != bundle {
                lastSkipped = bundle
                left[app.localizedName ?? "an app", default: 0] += 1
            }
            return
        }
        lastSkipped = ""
        let mods = flags.intersection([.command, .control, .option, .shift])
        let name = Self.keyName(code, chars)
        if NeverList.terminals.contains(bundle), !mods.contains(.command) {
            // An app that runs commands: every key there is part of a command (Ctrl+C and Return too).
            settleField()
            settlePopup()
            let at = (loose?.app.bundle == bundle ? loose?.app : nil) ?? place(app)
            loose = (at, (loose?.count ?? 0) + 1)
            return
        }
        if mods.contains(.command) || mods.contains(.control) {
            guard let name, !(mods == [.command] && name == "tab") else { return }
            // Cut, copy, paste, undo and select-all inside a field are part of what it ends up reading —
            // and so is every shortcut that edits or moves about in the text.
            if field == nil, mods == [.command], ["v", "x", "z", "a", "c"].contains(name) { adoptFocused(app) }
            if let f = field {
                let edit = Self.editing(mods, name, rich: (AX.string(f.el, kAXRoleAttribute) ?? "") == "AXTextArea")
                if edit.yes {
                    if edit.changes { touchField() }
                    return
                }
            }
            settle()
            var s = ""
            if mods.contains(.control) { s += "ctrl+" }
            if mods.contains(.option) { s += "alt+" }
            if mods.contains(.shift) { s += "shift+" }
            if mods.contains(.command) { s += "cmd+" }
            add(step("key", place(app), Target()) { $0.key = s + name })
            return
        }
        switch code {
        case 36, 76:                     // Return, Enter
            if field == nil { adoptFocused(app) }
            let f = field
            settle()
            add(step("key", f?.at ?? place(app), f?.target ?? Target()) { $0.key = "return" })
        case 53:                         // Esc
            settle()
            add(step("key", place(app), Target()) { $0.key = "esc" })
        case 48:                         // Tab: on to the next field
            settle()
        case 123, 124, 125, 126, 115, 116, 119, 121:
            break                        // moving about: nothing to note
        case 122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111:
            settle()
            if let name { add(step("key", place(app), Target()) { $0.key = name }) }
        default:
            if field == nil { adoptFocused(app) }
            if field != nil {
                touchField()
            } else if loose == nil, code == 51 || code == 117 || code == 49 {
                // Delete or Space on something that isn't a field (a row, a file): a step of its own.
                settle()
                add(step("key", place(app), Target()) { $0.key = code == 49 ? "space" : "delete" })
            } else {
                // Typing with no field to read (a space between two words is part of it).
                let at = (loose?.app.bundle == bundle ? loose?.app : nil) ?? place(app)
                loose = (at, (loose?.count ?? 0) + 1)
            }
        }
    }

    // ── Kept for the next step ──

    private var lastSkipped = ""
    private var notAField: (el: AXUIElement, at: Date)?

    /// An app no agent may use: what is done there is left out, and counted.
    func skips(bundle: String, name: String) -> Bool {
        guard NeverList.why(bundle, name: name, terminalsOn: terminalsOn()) != nil else {
            lastSkipped = ""
            return false
        }
        left[name, default: 0] += 1
        lastSkipped = bundle
        return true
    }

    /// What the person was in the middle of becomes a step, before the next one.
    private func settle() {
        settleField()
        settlePopup()
        if let l = loose {
            loose = nil
            add(RecStep(id: nextID(), kind: "do", app: l.app.app,
                        hint: NeverList.terminals.contains(l.app.bundle)
                            ? "You typed in \(l.app.app), an app that runs commands: what its window shows isn't read while recording. Say what to run."
                            : "You typed on the keyboard in \(l.app.app), outside a field: say what to type.",
                        fill: true))
        }
    }

    private func settleField() {
        guard let f = field else { return }
        field = nil
        AXUIElementSetMessagingTimeout(f.el, 0.3)
        // Secret when it was noticed, or secret now (a field can be switched to hide its text).
        if f.secure || (AX.string(f.el, kAXSubroleAttribute) ?? "") == "AXSecureTextField" {
            // The system keeps a secret field's keys from everyone else, so "something was typed" is
            // told by how much it holds — or, where even that isn't said, by their having clicked into it.
            let now = Self.length(f.el)
            let changed = (f.length != nil && now != nil) ? f.length != now : (f.clicked && f.secure)
            if f.typed || changed { add(step("type", f.at, f.target) { $0.secret = true }) }
            return
        }
        let now = AX.attr(f.el, kAXValueAttribute).map(Self.text) ?? f.seen
        guard let now else {
            if f.typed {
                add(RecStep(id: nextID(), kind: "do", app: f.at.app,
                            hint: "You typed into \(RecStep(id: "", kind: "press", role: f.target.role, name: f.target.name, near: f.target.near).target), and it was gone before it could be read: say what to type.",
                            fill: true))
            }
            return
        }
        let changed = f.before.map { $0 != now } ?? f.typed
        guard changed else { return }
        if now.count > Self.maxValue {
            add(RecStep(id: nextID(), kind: "do", app: f.at.app,
                        hint: "You wrote a long text into \(RecStep(id: "", kind: "press", role: f.target.role, name: f.target.name, near: f.target.near).target): say what to write.",
                        fill: true))
            return
        }
        add(step("type", f.at, f.target) { $0.value = now })
    }

    private func settlePopup() {
        guard let p = popup else { return }
        popup = nil
        AXUIElementSetMessagingTimeout(p.el, 0.3)
        let now = AX.attr(p.el, kAXValueAttribute).map(Self.text)
        let value = (now != nil && now != p.before) ? now! : (p.chosen ?? "")
        guard !value.isEmpty, value != p.before else { return }
        add(step("select", p.at, p.target) {
            $0.value = value
            $0.options = Self.options(of: p.el)
        })
    }

    /// A key in the field: it is read a moment later, in case it is gone when they leave it.
    private func touchField() {
        guard let f = field else { return }
        field?.typed = true
        guard !f.secure else { return }
        let el = f.el
        Task { @MainActor [weak self] in
            await HandsCLI.nap(0.09)
            guard let self, let cur = self.field, CFEqual(cur.el, el),
                  let v = AX.attr(el, kAXValueAttribute).map(Self.text) else { return }
            self.field?.seen = v
        }
    }

    /// The person is typing with nothing noted as their field: the app's focused thing, if it is one.
    private func adoptFocused(_ app: NSRunningApplication) {
        if NeverList.terminals.contains(app.bundleIdentifier ?? "") { return }
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(appEl, 0.3)
        guard let el = AX.element(appEl, kAXFocusedUIElementAttribute),
              ElementWalker.texty.contains(AX.string(el, kAXRoleAttribute) ?? "") else { return }
        // A field that couldn't be named a moment ago isn't asked about again on every key.
        if let no = notAField, CFEqual(no.el, el), Date().timeIntervalSince(no.at) < 5 { return }
        let (at, found) = describe(el, app: app, point: nil)
        guard let found, ElementWalker.texty.contains(found.role) else {
            notAField = (el, Date())
            return
        }
        settlePopup()
        // What it read before they began isn't known: a key may already be in it.
        field = Field(el: found.el, before: nil, secure: found.secure,
                      length: found.secure ? Self.length(found.el) : nil, at: at, target: found.target)
    }

    /// The app whose thing has the keyboard right now.
    private func focusOwner() -> NSRunningApplication? {
        let wide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(wide, 0.2)
        guard let el = AX.element(wide, kAXFocusedUIElementAttribute) else { return nil }
        let pid = AX.pid(el)
        return pid > 0 ? NSRunningApplication(processIdentifier: pid) : nil
    }

    private func watch(_ pid: pid_t) {
        guard on, pid != own, watches[pid] == nil else { return }
        if watches.count > 16 { watches = [:] }
        guard let w = MenuWatch(pid: pid) else { return }
        w.onEvent = { [weak self] name, el in
            MainActor.assumeIsolated {
                guard let self, self.on else { return }
                if name == kAXMenuItemSelectedNotification as String {
                    AXUIElementSetMessagingTimeout(el, 0.2)
                    self.hot = Hot(el: el, frame: AX.frame(el), closedAt: nil)
                } else if self.hot != nil {
                    self.hot?.closedAt = Date()
                }
            }
        }
        watches[pid] = w
    }

    // ── A step ──

    private func nextID() -> String {
        counter += 1
        return "s\(counter)"
    }

    private func step(_ kind: String, _ at: Where, _ t: Target, _ more: (inout RecStep) -> Void = { _ in }) -> RecStep {
        var s = RecStep(id: nextID(), kind: kind, app: at.app, bundle: at.bundle, window: at.window,
                        role: t.role, name: t.name, inside: t.inside, near: t.near)
        more(&s)
        return s
    }

    /// Adds the step — after "open <app>" when it is the first one in another app. Its index.
    @discardableResult
    private func add(_ s: RecStep) -> Int? {
        guard steps.count < Self.maxSteps else {
            full = true
            return nil
        }
        if s.kind != "do", !s.app.isEmpty, s.app != lastApp {
            lastApp = s.app
            steps.append(RecStep(id: nextID(), kind: "open", app: s.app, bundle: s.bundle))
        }
        steps.append(s)
        return steps.count - 1
    }

    private func place(_ app: NSRunningApplication) -> Where {
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(appEl, 0.3)
        let win = AX.element(appEl, kAXFocusedWindowAttribute)
        return Where(app: app.localizedName ?? "an app", bundle: app.bundleIdentifier ?? "",
                     window: win.flatMap { AX.string($0, kAXTitleAttribute) } ?? "")
    }

    private struct Found {
        let el: AXUIElement
        let role: String             // the app's own word for its kind (AXButton)
        let value: String
        let secure: Bool
        let target: Target
    }

    /// Where *raw* is and what it is, named as the window's outline names it: the control at
    /// that place (the button a picture or a text is part of), or nil when nothing there has a name.
    private func describe(_ raw: AXUIElement, app: NSRunningApplication, point: CGPoint?) -> (Where, Found?) {
        var at = Where(app: app.localizedName ?? "an app", bundle: app.bundleIdentifier ?? "")
        guard let win = Self.windowOf(raw) else {
            // Not in a window (the desktop, a menu-bar extra): by its own words.
            return (at, Self.plain(raw))
        }
        AXUIElementSetMessagingTimeout(win, 0.4)
        at.window = AX.string(win, kAXTitleAttribute) ?? ""
        let w = ElementWalker(viewport: ScreenReader.viewport(of: win), detail: true, budget: 1.0)
        w.walk(win)
        w.nameByNeighbours()
        // Every secret field this window shows now is remembered: shown in the clear later, it is still one.
        for e in w.elements where e.secure {
            if !secretEls.contains(where: { CFEqual($0, e.ax) }), secretEls.count < 200 { secretEls.append(e.ax) }
            for n in [e.label, e.beside] where !n.isEmpty { secretNames.insert(Self.secretKey(at.bundle, n)) }
        }
        var cur: AXUIElement? = raw
        var hops = 0
        while let c = cur, hops < 7 {
            if (AX.string(c, kAXRoleAttribute) ?? "") == "AXWindow" { break }
            if let e = w.elements.first(where: { $0.kind == .control && CFEqual($0.ax, c) }) {
                var name = e.label
                var near = e.label.isEmpty ? e.beside : ""
                // A pop-up that is named by what it shows right now has no name that lasts: the text beside it says which.
                if e.role == "AXPopUpButton", !name.isEmpty, name == e.value {
                    let texts = w.elements.compactMap { x -> (text: String, box: CGRect)? in
                        guard x.kind == .text, !x.offScreen, !x.label.isEmpty, let f = x.frame else { return nil }
                        return (x.label, f)
                    }
                    name = ""
                    near = e.frame.flatMap { Geometry.nearestLabel(for: $0, among: texts) } ?? ""
                }
                let t = Target(role: ElementWalker.word(e), name: ElementWalker.cut(name, 160),
                               inside: ElementWalker.cut(e.path, 160), near: ElementWalker.cut(near, 160))
                // Only a field can be secret (a box "Remember password" is a box).
                let secret = ElementWalker.texty.contains(e.role) && (e.secure || secretEls.contains(where: { CFEqual($0, c) })
                    || [e.label, e.beside].contains(where: { !$0.isEmpty && (secretNames.contains(Self.secretKey(at.bundle, $0)) || Self.soundsSecret($0)) }))
                return (at, Found(el: c, role: e.role, value: secret ? "" : e.value, secure: secret, target: t))
            }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        // Not a control in the outline: a text or a picture with words of its own still says what was clicked.
        if let e = w.elements.first(where: { CFEqual($0.ax, raw) }), !e.label.isEmpty, e.kind == .text {
            let t = Target(role: ElementWalker.word(e), name: ElementWalker.cut(e.label, 160), inside: ElementWalker.cut(e.path, 160))
            return (at, Found(el: raw, role: e.role, value: e.value, secure: false, target: t))
        }
        return (at, nil)
    }

    private static func plain(_ el: AXUIElement) -> Found? {
        let v = AX.many(el, [kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute])
        let role = (v[0] as? String) ?? ""
        let sub = (v[1] as? String) ?? ""
        var label = AX.text(v[2]) ?? ""
        if label.isEmpty { label = AX.text(v[3]) ?? "" }
        guard !label.isEmpty else { return nil }
        let t = Target(role: ElementWalker.word(role: role, subrole: sub), name: ElementWalker.cut(label, 160))
        return Found(el: el, role: role, value: "",
                     secure: sub == "AXSecureTextField" || (ElementWalker.texty.contains(role) && soundsSecret(label)), target: t)
    }

    /// Is *b* the thing the step for *a* was about (the same element, or the same place)?
    private func sameControl(_ a: AXUIElement, _ b: AXUIElement, _ pt: CGPoint?) -> Bool {
        if CFEqual(a, b) { return true }
        guard let pt, let f = AX.frame(a) else { return false }
        return f.contains(pt)
    }

    // ── Small things ──

    static func windowOf(_ el: AXUIElement) -> AXUIElement? {
        if (AX.string(el, kAXRoleAttribute) ?? "") == "AXWindow" { return el }
        if let w = AX.element(el, kAXWindowAttribute), (AX.string(w, kAXRoleAttribute) ?? "") == "AXWindow" { return w }
        var cur = AX.element(el, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 80 {
            if (AX.string(c, kAXRoleAttribute) ?? "") == "AXWindow" { return c }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return nil
    }

    static func text(_ v: AnyObject) -> String {
        if let s = AX.text(v) { return s }
        if let n = v as? NSNumber { return n.stringValue }
        return ""
    }

    /// How many characters a field holds (a secret field answers with dots, or not at all).
    static func length(_ el: AXUIElement) -> Int? {
        AXUIElementSetMessagingTimeout(el, 0.3)
        return AX.attr(el, kAXValueAttribute).map { text($0).count }
    }

    private static func secretKey(_ bundle: String, _ name: String) -> String { bundle + "\n" + name.lowercased() }

    /// Does a field's name say that what goes in it is a secret?
    static func soundsSecret(_ name: String) -> Bool {
        let low = name.lowercased()
        for phrase in ["mot de passe", "security code", "verification code", "api key", "access key", "secret key", "one-time", "recovery code"]
        where low.contains(phrase) { return true }
        let words = Set(low.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        return !words.isDisjoint(with: ["password", "passcode", "passphrase", "passwort", "kennwort", "lozinka", "zaporka", "geslo",
                                        "contraseña", "senha", "secret", "pin", "cvv", "cvc", "otp", "token", "2fa"])
    }

    /// A shortcut that works on the text of the field the person is in (and whether it changes it):
    /// part of what the field ends up reading, not a step. *rich*: a text area, where Cmd+B is bold.
    static func editing(_ mods: NSEvent.ModifierFlags, _ name: String, rich: Bool) -> (yes: Bool, changes: Bool) {
        if mods.contains(.command), !mods.contains(.control) {
            if ["left", "right", "up", "down", "home", "end"].contains(name) { return (true, false) }
            if mods.contains(.option) { return (false, false) }
            if mods == [.command], ["a", "c"].contains(name) { return (true, false) }
            if ["v", "x", "z", "delete"].contains(name) { return (true, true) }
            if rich, mods == [.command], ["b", "i", "u"].contains(name) { return (true, true) }
            return (false, false)
        }
        if mods.contains(.control), !mods.contains(.command), !mods.contains(.option) {
            if ["a", "e", "f", "b", "n", "p", "left", "right"].contains(name) { return (true, false) }
            if ["k", "d", "h", "t", "y", "w", "o", "delete"].contains(name) { return (true, true) }
        }
        return (false, false)
    }

    static func isOn(_ value: String) -> Bool { !(value.isEmpty || value == "0" || value.lowercased() == "false" || value.lowercased() == "off") }

    /// What a pop-up offers (its menu's items), when the app says.
    static func options(of popup: AXUIElement) -> [String] {
        var out: [String] = []
        for menu in AX.elements(AX.attr(popup, kAXChildrenAttribute)) {
            for item in AX.elements(AX.attr(menu, kAXChildrenAttribute)) {
                let t = AX.string(item, kAXTitleAttribute) ?? ""
                if !t.isEmpty, !out.contains(t) { out.append(t) }
                if out.count >= 60 { return out }
            }
        }
        return out
    }

    /// A key by the name a shortcut is written with ("s", "return", "f5"), or nil for one that has none.
    static func keyName(_ code: UInt16, _ chars: String) -> String? {
        switch code {
        case 36, 76: return "return"
        case 53: return "esc"
        case 48: return "tab"
        case 49: return "space"
        case 51: return "delete"
        case 117: return "delete"
        case 123: return "left"
        case 124: return "right"
        case 125: return "down"
        case 126: return "up"
        case 115: return "home"
        case 119: return "end"
        case 116: return "pageup"
        case 121: return "pagedown"
        case 122: return "f1"
        case 120: return "f2"
        case 99: return "f3"
        case 118: return "f4"
        case 96: return "f5"
        case 97: return "f6"
        case 98: return "f7"
        case 100: return "f8"
        case 101: return "f9"
        case 109: return "f10"
        case 103: return "f11"
        case 111: return "f12"
        default:
            guard let c = chars.lowercased().unicodeScalars.first, chars.unicodeScalars.count == 1,
                  c.isASCII, c.value > 32, c.value < 127 else { return nil }
            return String(Character(c))
        }
    }
}
