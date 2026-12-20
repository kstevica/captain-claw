import AppKit
import ApplicationServices
import Foundation

// The acts. Each tries the gentlest way that works and says which it used
// (hands plan, design §2; the order follows what H0 measured):
//   1. ask the element (no pointer, no front window);
//   2. a menu command or a shortcut, sent to that app alone;
//   3. the pointer, with the target checked first and the pointer put back;
//   4. a picture (Seen.swift): the text read off it, or a point in it.
// Text has a ladder of its own: insert at the caret → typing sent to that
// app → set the value (which can show text the app never got, so it is last
// and says so).

extension HandsSession {
    private static let pressWords: [String: String] = [
        "press": kAXPressAction, "open": "AXOpen", "show menu": kAXShowMenuAction, "menu": kAXShowMenuAction,
        "confirm": kAXConfirmAction, "cancel": kAXCancelAction, "pick": kAXPickAction, "raise": kAXRaiseAction,
        "increment": kAXIncrementAction, "decrement": kAXDecrementAction,
    ]

    private func isOff(_ el: AXUIElement) -> Bool {
        guard (AX.attr(el, kAXEnabledAttribute) as? Bool) == false else { return false }
        let role = (AX.attr(el, kAXRoleAttribute) as? String) ?? ""
        return ElementWalker.isOff(role: role, enabled: false, focused: (AX.attr(el, kAXFocusedAttribute) as? Bool) ?? false,
                                   hasText: !((AX.attr(el, kAXValueAttribute) as? String) ?? "").isEmpty)
    }

    func poll(_ limit: Double, _ test: @MainActor () -> Bool) async -> Bool {
        let t0 = Date()
        while Date().timeIntervalSince(t0) < limit {
            if test() { return true }
            await HandsCLI.nap(0.025)
        }
        return test()
    }

    // ── press ──

    func press(_ req: [String: Any]) async throws -> [String: Any] {
        // Known by picture only: a piece of text read off it, or a point in it.
        // double: a double-click with the pointer (on a word of a text it selects the word).
        let times = (req["double"] as? Bool) == true ? 2 : 1
        if let ref = req["ref"] as? String, ref.hasPrefix("t"), Int(ref.dropFirst()) != nil { return try await pressSeen(ref, times: times) }
        if req["at"] != nil { return try await pressAt(req) }
        let entry: RefTable.Entry
        do {
            entry = try targetElement(req).entry
        } catch let f as Fail where f.code == "not_found" && req["ref"] == nil {
            // Nothing in the window's outline is called that: a picture of it may read those words.
            if let done = try await pressText(req) { return done }
            throw f
        }
        let t = try target(pid: entry.pid)
        let win = windowOf(entry.ax)
        let d = desc(entry)
        if isOff(entry.ax) { throw Fail("off", "\(d) is off (greyed out).") }
        let actions = ElementWalker.actionNames(entry.ax)
        var wanted: String? = nil
        if let how = (req["how"] as? String)?.lowercased(), how != "press" {
            guard var name = Self.pressWords[how] else {
                throw Fail("bad_request", "how can be: " + Self.pressWords.keys.sorted().joined(separator: ", ") + ".")
            }
            // "Open" said of a button that holds a menu is its menu.
            if how == "open", !actions.contains(name), actions.contains(kAXShowMenuAction) { name = kAXShowMenuAction }
            guard actions.contains(name) else {
                let takes = actions.map { $0.hasPrefix("AX") ? String($0.dropFirst(2)) : $0 }.joined(separator: ", ")
                throw Fail("cant", "\(d) doesn't take “\(how)”." + (takes.isEmpty ? "" : " It takes: \(takes)."))
            }
            wanted = name
        }
        try await confirm(t, win, times > 1 ? "double-click \(d)" : "press \(d)", risk(ofPressing: entry))
        return try await withEffects(t, window: win, target: entry) {
            if times > 1 {
                try await self.pointerClick(t, entry, win, times: times)
                return Done(say: "Double-clicked \(d) with the pointer.", way: "pointer")
            }
            if let name = wanted ?? (actions.contains(kAXPressAction) ? kAXPressAction : nil) {
                let e = AXUIElementPerformAction(entry.ax, name as CFString)
                let verb = name == kAXPressAction ? "Pressed" : "Did “\(name.dropFirst(2))” on"
                if e == .success { return Done(say: "\(verb) \(d).", way: "element") }
                // A press that opens something modal answers late: it was pressed all the same.
                if e == .cannotComplete { return Done(say: "\(verb) \(d); the app was slow to answer.", way: "element") }
            }
            if entry.role == "AXRow" {
                try self.selectRow(entry)
                return Done(say: "Selected \(d).", way: "element")
            }
            try await self.pointerClick(t, entry, win)
            return Done(say: "Clicked \(d) with the pointer (it takes no press).", way: "pointer")
        }
    }

    /// Ladder step 3: a real click. Needs the app in front; what's at the
    /// point is checked before, the pointer and the front app are put back after.
    func pointerClick(_ t: Target, _ entry: RefTable.Entry, _ win: AXUIElement?, times: Int = 1) async throws {
        let d = desc(entry)
        guard allowPointer else {
            throw Fail("needs_pointer", "\(d) takes no press: only a click with the pointer works it, and the pointer isn't allowed here.")
        }
        guard onScreen(t, win) else {
            throw Fail("needs_window", "\(d) takes no press and its window isn't on screen: show the window first.")
        }
        if ElementWalker.actionNames(entry.ax).contains("AXScrollToVisible") {
            AXUIElementPerformAction(entry.ax, "AXScrollToVisible" as CFString)
            await HandsCLI.nap(0.15)
        }
        guard let frame = AX.frame(entry.ax), frame.width > 2, frame.height > 2 else {
            throw Fail("cant", "\(d) has no place on screen to click.")
        }
        try await pointerClick(t, win, at: CGPoint(x: frame.midX, y: frame.midY), what: d, times: times) {
            self.reaches($0, entry.ax, at: CGPoint(x: frame.midX, y: frame.midY), win)
        }
    }

    /// Is the real pointer where it was taken to (within a few points)?
    static func pointerIs(at pt: CGPoint) -> Bool {
        guard let p = Synth.pointer else { return false }
        return abs(p.x - pt.x) <= 6 && abs(p.y - pt.y) <= 6
    }

    /// A real click at a point of the screen, in *t*'s window. *isTarget* says whether
    /// the thing found at that point, once the app is in front, is what was meant.
    /// With *doing*, that is done at the point in the click's place (the wheel turned there, a pinch): the way
    /// there is the same, and so is everything that stops it. *verb* is the word for it in what is said.
    func pointerClick(_ t: Target, _ win: AXUIElement?, at pt: CGPoint, what d: String, times: Int = 1, verb: String = "clicked",
                      doing: (@MainActor (CGPoint) async -> Void)? = nil, isTarget: @MainActor (AXUIElement) -> Bool) async throws {
        guard allowPointer else {
            throw Fail("needs_pointer", doing == nil ? "Only a click with the pointer reaches \(d), and the pointer isn't allowed here."
                       : "That is done with the pointer at \(d), and the pointer isn't allowed here.")
        }
        guard onScreen(t, win) else {
            throw Fail("needs_window", doing == nil ? "Only a click reaches \(d) and its window isn't on screen: show the window first."
                       : "The window isn't on screen: show it first.")
        }
        let was = NSWorkspace.shared.frontmostApplication
        let wasFront = was?.processIdentifier == t.pid
        if !wasFront {
            AXUIElementSetAttributeValue(t.appEl, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            t.app.activate()
            _ = await poll(1.5) { NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid }
        }
        if let win { AXUIElementPerformAction(win, kAXRaiseAction as CFString) }
        await HandsCLI.nap(0.15)
        func back() async {
            guard !wasFront, let was, !was.isTerminated else { return }
            await HandsCLI.nap(0.15)
            let el = AXUIElementCreateApplication(was.processIdentifier)
            AXUIElementSetAttributeValue(el, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            was.activate()
        }
        // Is the thing at that point the target, and not a sheet or another window over it?
        func inWay() async -> String? {
            let put = await Self.letThrough(at: pt)
            defer { put() }
            return self.inTheWay(at: pt, t, win, isTarget)
        }
        func covered(_ what: String) -> Fail {
            Fail("covered", "\(what.prefix(1).uppercased() + what.dropFirst()) is over \(d), so nothing was \(verb). "
                 + (doing == nil ? "Pressing it again" : "Doing it again") + " would end the same: move that out of the way, or do it with keys or the menu.")
        }
        if let what = await inWay() {
            await back()
            throw covered(what)
        }
        // The pointer is seen travelling there as this agent's (AgentPointer), not jumping.
        let pointer = AgentPointer.shared
        // …from where this agent last had it in this app, when it had it there: one hand going on, not one that
        // comes from the person's mouse each time.
        let frame = win.flatMap { AX.frame($0) }
        let went = await pointer.travel(to: pt, as: gate.who, from: pointer.start(agent: gate.agent, pid: t.pid, window: frame)) {
            !self.gate.store.stopped.contains(self.gate.agent) && !self.gate.paused
        }
        // It stays where it went, whatever comes of the act: that is the agent's place in this app now.
        if went { pointer.left(at: pt, agent: gate.agent, pid: t.pid, window: frame) }
        func leave(_ fail: Fail) async -> Fail {
            await pointer.done()
            await back()
            return fail
        }
        // A second has passed: the person may have stopped the agent or taken the window, and the window may have changed.
        do { try gate.general() } catch let f as Fail { throw await leave(f) }
        if gate.paused {
            throw await leave(Fail("paused", "The person is using that window themself, so \(gate.who) is paused. Nothing was \(verb)."))
        }
        let put = await Self.letThrough(at: pt)
        defer { put() }
        if let what = inTheWay(at: pt, t, win, isTarget) { throw await leave(covered(what)) }
        // A click says where it lands; the wheel and a pinch land where the real pointer is. When the person took
        // the pointer on the way it is somewhere else, and the wheel would turn under their hand.
        if doing != nil, !went || !Self.pointerIs(at: pt) {
            throw await leave(Fail("interrupted", "The person moved the mouse while \(gate.who) had it, so nothing was \(verb). Try once more when they are not using it."))
        }
        // …and they go with the keys held at that moment: with ⌘ or ⌥ down the wheel does another thing. The
        // person's keys are theirs to let go: a moment is given for that, and then nothing is sent.
        if doing != nil {
            let free = await poll(1.5) { Synth.held.isEmpty }
            if !free {
                throw await leave(Fail("interrupted", "The person is holding a key (⌘, ⌃, ⌥ or ⇧), and with it held that would do another thing, so nothing was \(verb). Try once more when they are not using the keyboard."))
            }
        }
        // Where the person has the pointer now, when they took it on the way: a click sent to another place takes
        // the pointer there, and it is put back in their hand.
        let theirs = went ? nil : Synth.pointer
        if let doing { await doing(pt) } else { Synth.click(at: pt, times: times) }
        pointer.left(at: pt, agent: gate.agent, pid: t.pid, window: frame)
        await HandsCLI.nap(0.05)
        put()
        if let theirs { CGWarpMouseCursorPosition(theirs) }
        await pointer.done()
        await back()
    }

    /// *hit* is the target, or something inside it.
    func isSame(_ hit: AXUIElement, _ target: AXUIElement) -> Bool {
        var cur: AXUIElement? = hit
        var hops = 0
        while let c = cur, hops < 12 {
            if CFEqual(c, target) { return true }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        // Some toolkits hand back a twin of the element: the same kind in the same box.
        if let a = AX.frame(hit), let b = AX.frame(target), AX.string(hit, kAXRoleAttribute) == AX.string(target, kAXRoleAttribute) {
            return abs(a.minX - b.minX) < 2 && abs(a.minY - b.minY) < 2 && abs(a.width - b.width) < 2 && abs(a.height - b.height) < 2
        }
        return false
    }

    // ── tick ──

    func tick(_ req: [String: Any]) async throws -> [String: Any] {
        let (_, entry) = try targetElement(req)
        let t = try target(pid: entry.pid)
        let d = desc(entry)
        guard ["AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle"].contains(entry.role) else {
            throw Fail("cant", "\(d) isn't something to tick.")
        }
        if isOff(entry.ax) { throw Fail("off", "\(d) is off (greyed out).") }
        let want = (req["on"] as? Bool) ?? true
        func isOn() -> Bool { valueString(entry.ax) == "1" }
        if isOn() == want { return ["say": "\(d) is already \(want ? "on" : "not on").", "way": "none"] }
        let win = windowOf(entry.ax)
        try await confirm(t, win, "turn \(d) \(want ? "on" : "off")", Risk.hit(entry.label).map { "it says “\($0)”" })
        return try await withEffects(t, window: win, target: entry, quiet: 0.06, most: 0.3, reportValue: false) {
            var way = "element"
            if ElementWalker.actionNames(entry.ax).contains(kAXPressAction) {
                AXUIElementPerformAction(entry.ax, kAXPressAction as CFString)
            } else {
                try await self.pointerClick(t, entry, win)
                way = "pointer"
            }
            guard await self.poll(1.2, { isOn() == want }) else {
                throw Fail("no_effect", "Pressed \(d), but it still reads \(want ? "not on" : "on").")
            }
            return Done(say: "\(d) is \(want ? "on" : "not on") now.", way: way, extra: ["quiet": true])
        }
    }

    // ── text ──

    private func setRange(_ el: AXUIElement, _ location: Int, _ length: Int) -> Bool {
        guard let v = AX.cfValue(CFRange(location: location, length: length)) else { return false }
        return AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, v) == .success
    }

    /// Keys go to the app's key window and to what has focus there: make the
    /// field that, and say whether it worked.
    private func focusForKeys(_ t: Target, _ el: AXUIElement, _ win: AXUIElement?) async -> Bool {
        if let win, let fw = AX.element(t.appEl, kAXFocusedWindowAttribute), !CFEqual(fw, win) {
            AXUIElementSetAttributeValue(win, kAXMainAttribute as CFString, kCFBooleanTrue)
            await HandsCLI.nap(0.1)
            if let now = AX.element(t.appEl, kAXFocusedWindowAttribute), !CFEqual(now, win) { return false }
        }
        AXUIElementSetAttributeValue(el, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        return await poll(0.3) {
            if (AX.attr(el, kAXFocusedAttribute) as? Bool) == true { return true }
            if let f = AX.element(t.appEl, kAXFocusedUIElementAttribute) { return CFEqual(f, el) }
            return false
        }
    }

    private func refuseSecret(_ el: AXUIElement, _ d: String) throws {
        if AX.string(el, kAXSubroleAttribute) == "AXSecureTextField" {
            throw Fail("secret", "\(d) is a secret field: an agent never types into one. Ask the person to fill it, then go on.")
        }
    }

    func setText(_ req: [String: Any]) async throws -> [String: Any] {
        guard let text = req["text"] as? String else { throw Fail("bad_request", "set_text needs text.") }
        let mode = (req["mode"] as? String) ?? "replace"
        guard ["replace", "append", "insert"].contains(mode) else {
            throw Fail("bad_request", "mode can be replace (the default), append or insert (at the caret).")
        }
        let (_, entry) = try targetElement(req)
        let d = desc(entry)
        if entry.secure { throw Fail("secret", "\(d) is a secret field: an agent never types into one. Ask the person to fill it, then go on.") }
        try refuseSecret(entry.ax, d)
        guard ElementWalker.texty.contains(entry.role) else { throw Fail("cant", "\(d) isn't a text field.") }
        if isOff(entry.ax) { throw Fail("off", "\(d) is off (greyed out).") }
        let t = try target(pid: entry.pid)
        let win = windowOf(entry.ax)
        let shown = onScreen(t, win)
        let el = entry.ax
        // A web page takes text only by typing, and typing needs the window on screen (H0).
        if !shown, entry.inWeb {
            throw Fail("needs_window", "\(d) is in a web page, and a page takes text only while its window is on screen. Show the window (show), then try again.")
        }
        // A page takes text as typing, and a line break typed is a Return pressed.
        if entry.inWeb, text.contains("\n") {
            try await confirm(t, win, "type text with a line break into \(d)", returnRisk(t, win, el), use: .keys)
        }
        return try await withEffects(t, window: win, target: entry, quiet: 0.06, most: 0.3, reportValue: false,
                                     use: entry.inWeb ? .keys : .act) {
            let before = self.valueString(el)
            let want: String? = mode == "replace" ? text : (mode == "append" ? before + text : nil)
            @MainActor func reached() -> Bool {
                let now = self.valueString(el)
                if let want { return now == want }
                return now != before && now.contains(text)
            }
            let wrote = text.isEmpty ? "Cleared \(d)." : "Wrote \(text.count) characters into \(d)."
            if let want, before == want { return Done(say: "\(d) already reads that.", way: "none", extra: ["quiet": true]) }
            var tried: [String] = []

            // 1. Insert at the caret: goes through the app's own editing, so the app is told.
            // The focus is never moved in a window that isn't on screen: doing that
            // has brought an app down (H1: a framework's clean-up threw as the focus left a field).
            if shown {
                AXUIElementSetAttributeValue(el, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                await HandsCLI.nap(0.06)
            }
            let length = (before as NSString).length
            var placed = true
            if mode == "replace" { placed = self.setRange(el, 0, length) } else if mode == "append" { placed = self.setRange(el, length, 0) }
            if placed, AXUIElementSetAttributeValue(el, kAXSelectedTextAttribute as CFString, text as CFTypeRef) == .success,
               await self.poll(0.3, reached) {
                return Done(say: wrote, way: "insert", extra: ["quiet": true])
            }
            tried.append("inserting at the caret")

            // 2. Typing, sent to this app alone. The window has to be on screen (it needn't be in front).
            if shown, await self.focusForKeys(t, el, win) {
                let now = (self.valueString(el) as NSString).length
                if mode == "replace" {
                    if entry.inWeb || !self.setRange(el, 0, now) {
                        if let all = Synth.parse("cmd+a") { Synth.key(all, to: t.pid) }
                        await HandsCLI.nap(0.05)
                    }
                    if text.isEmpty, let del = Synth.parse("delete") { Synth.key(del, to: t.pid) }
                } else if mode == "append" {
                    if entry.inWeb || !self.setRange(el, now, 0) {
                        if let end = Synth.parse("cmd+down") { Synth.key(end, to: t.pid) }
                        await HandsCLI.nap(0.05)
                    }
                }
                await Synth.typePaced(text, to: t.pid) { self.dropped?() != true && !self.gate.paused }
                if await self.poll(0.6, reached) {
                    return Done(say: wrote, way: "typing", extra: ["quiet": true])
                }
                tried.append("typing sent to \(t.name)")
            }

            // 3. Set the value. Some toolkits show the new text and never tell the app.
            if let want, AXUIElementSetAttributeValue(el, kAXValueAttribute as CFString, want as CFTypeRef) == .success,
               await self.poll(0.3, reached) {
                return Done(say: wrote + " The field shows it, but this way the app may not have been told: check before relying on it.",
                            way: "value", unsure: true)
            }
            tried.append("setting its value")
            if !shown {
                throw Fail("needs_window", "Couldn't put text into \(d) while its window isn't on screen. Show the window (show), then try again.")
            }
            throw Fail("no_effect", "Couldn't put text into \(d): tried \(tried.joined(separator: ", ")).")
        }
    }

    /// Typing into whatever has focus in the app (or into *ref* / *find*, focused first).
    func typeText(_ req: [String: Any]) async throws -> [String: Any] {
        guard let text = req["text"] as? String, !text.isEmpty else { throw Fail("bad_request", "type needs text.") }
        if let tab = text.firstIndex(of: "\t"), text[tab...].contains(where: \.isNewline) {
            throw Fail("bad_request", "A Tab and then a Return in one text can't be judged in advance (the Tab moves the focus): send them as two steps.")
        }
        var t: Target
        var win: AXUIElement?
        var entry: RefTable.Entry? = nil
        if req["ref"] != nil || req["find"] != nil {
            let e = try targetElement(req).entry
            entry = e
            t = try target(pid: e.pid)
            win = windowOf(e.ax)
            if e.secure { throw Fail("secret", "\(desc(e)) is a secret field: an agent never types into one. Ask the person to fill it, then go on.") }
            try refuseSecret(e.ax, desc(e))
        } else {
            t = try targetApp(req)
            win = try? window(t, req)
        }
        guard onScreen(t, win) else {
            throw Fail("needs_window", "Typing reaches \(t.name) only while its window is on screen. Show the window (show), then try again.")
        }
        if let entry, !(await focusForKeys(t, entry.ax, win)) {
            throw Fail("no_focus", "\(desc(entry)) didn't take the focus, so nothing was typed.")
        }
        guard var focused = AX.element(t.appEl, kAXFocusedUIElementAttribute) else {
            throw Fail("no_focus", "Nothing in \(t.name) has the focus, so there is nowhere to type. Press or focus a field first.")
        }
        // No field was named and an alert with no field has the focus: keys there could only press its buttons.
        // (An alert on its way out still has the focus for a moment: it is read again before anything is refused.)
        if entry == nil, nowhereToType(focused) != nil {
            await HandsCLI.nap(0.25)
            if let again = AX.element(t.appEl, kAXFocusedUIElementAttribute) { focused = again }
            if let nowhere = nowhereToType(focused) { throw Fail("no_place", nowhere) }
            // The window the typing goes to is the one that has the focus now, not the alert that left.
            win = try? window(t, req)
        }
        let d = desc(focused)
        try refuseSecret(focused, d)
        let into = entry ?? RefTable.Entry(ax: focused, pid: t.pid, role: AX.string(focused, kAXRoleAttribute) ?? "", subrole: "",
                                           label: "", path: "", word: d, secure: false, inWeb: false)
        if text.contains("\n") {
            try await confirm(t, win ?? windowOf(focused), "type text that presses Return in \(d)", returnRisk(t, win ?? windowOf(focused), focused), use: .keys)
        }
        return try await withEffects(t, window: win ?? windowOf(focused), target: into, reportValue: false, use: .keys) {
            let before = self.valueString(focused)
            self.typedIn[t.pid] = AX.element(t.appEl, kAXFocusedWindowAttribute)
            let sent = await Synth.typePaced(text, to: t.pid) { self.dropped?() != true && !self.gate.paused }
            if sent < text.count {
                // The person's Stop, their own hand on the window, or the deck taking the request back.
                try self.gate.general()
                if self.dropped?() == true { throw Fail("dropped", Self.droppedSay) }
                throw Fail("paused", "Typing stopped after \(sent) of \(text.count) characters: the person is using that window themself.")
            }
            let changed = await self.poll(0.5) { self.valueString(focused) != before }
            return Done(say: "Typed \(text.count) characters into \(d)." + (changed ? "" : " Its text didn't change, as far as the app shows."),
                        way: "typing", unsure: !changed, extra: ["quiet": true])
        }
    }

    // ── keys, menu ──

    func keys(_ req: [String: Any]) async throws -> [String: Any] {
        var list: [String] = []
        if let s = req["keys"] as? String { list = s.split(separator: " ").map(String.init) }
        if let a = req["keys"] as? [String] { list = a }
        guard !list.isEmpty, list.count <= 30 else { throw Fail("bad_request", "keys needs one to 30 keys: \"cmd+s\", or [\"down\", \"down\", \"return\"].") }
        var combos: [Synth.Combo] = []
        for k in list {
            guard let c = Synth.parse(k) else { throw Fail("bad_request", "“\(k)” isn't a key. Like: cmd+shift+s, return, tab, esc, down, pagedown, a.") }
            combos.append(c)
        }
        let t = try targetApp(req)
        let win = try? window(t, req)
        let focused = AX.element(t.appEl, kAXFocusedUIElementAttribute)
        if let focused, combos.contains(where: \.printable) { try refuseSecret(focused, desc(focused)) }
        let plain = combos.contains { $0.flags.isDisjoint(with: [.maskCommand, .maskControl]) }
        if plain, !onScreen(t, win) {
            throw Fail("needs_window", "Plain keys reach \(t.name) only while its window is on screen (a ⌘ shortcut works either way). Show the window (show), then try again.")
        }
        // In a browser a shortcut can change the page; what the next keys would land on is checked first.
        let shortcutFirst = combos.dropLast().contains { !$0.flags.isDisjoint(with: [.maskCommand, .maskControl]) }
        if shortcutFirst, ScreenReader.browsers.contains(t.app.bundleIdentifier ?? "") {
            throw Fail("bad_request", "In a browser a shortcut goes on its own: where the keys after it would land has to be checked first.")
        }
        // What Return or Space would press is read before any key goes out. After a key that moves
        // the focus or opens something (a shortcut, Tab, an arrow, Esc) it can't be read in advance.
        var moved = false
        for c in combos {
            let presses = c.text == nil && ["return", "enter", "space"].contains(c.key) && c.flags.isDisjoint(with: [.maskCommand, .maskControl])
            if presses, moved {
                throw Fail("bad_request", "Return or Space after a shortcut, Tab or an arrow goes in its own step: what it would press has to be read first.")
            }
            if c.text == nil, !presses { moved = true }
        }
        let sent = combos.map(\.words).joined(separator: " ")
        // hold: the keys go down together and stay down that long (what moves only while a key is down).
        var hold: Double?
        if let given = req["hold"], !(given is NSNull) {
            guard let h = (given as? NSNumber)?.doubleValue ?? (given as? String).flatMap({ Double($0.trimmingCharacters(in: .whitespaces)) }),
                  h > 0, h <= Self.maxHold else {
                throw Fail("bad_request", "hold is how many seconds the keys stay down, up to \(Int(Self.maxHold)). For longer, hold again.")
            }
            guard combos.count <= Self.maxHeld else {
                throw Fail("bad_request", "With hold the keys go down together: at most \(Self.maxHeld) of them. Keys one after another go without hold.")
            }
            if let none = combos.first(where: { !$0.keyed }) {
                throw Fail("bad_request", "“\(none.words)” has no key of its own on this keyboard, so it can't be held.")
            }
            hold = h
        }
        try await confirm(t, win, "send \(combos.contains { $0.text != nil } ? "keys" : sent)", risk(ofKeys: combos, t, win, focused), use: .keys)
        // The record never holds what was typed.
        let typed = combos.filter(\.printable).count
        let log = typed == 0 ? "Sent \(sent) to \(t.name)." : "Sent \(combos.count) keys to \(t.name)."
        let pid = t.pid
        var out = try await withEffects(t, window: win, use: .keys) {
            self.typedIn[pid] = AX.element(t.appEl, kAXFocusedWindowAttribute)
            if let hold {
                // Let go whatever happens (a stop, an error): a key left down keeps acting.
                var down: [Synth.Combo] = []
                defer { for c in down.reversed() { Synth.event(c, down: false)?.postToPid(pid) } }
                for c in combos {
                    Synth.event(c, down: true)?.postToPid(pid)
                    down.append(c)
                    await HandsCLI.nap(0.02)
                }
                let t0 = Date()
                // The person's Stop, their own hand on the window, or the deck taking the request back: the keys
                // come up now, not when their time is over.
                var early = false
                while Date().timeIntervalSince(t0) < hold, !Task.isCancelled {
                    if self.dropped?() == true || self.gate.paused || (try? self.gate.general()) == nil {
                        early = true
                        break
                    }
                    await HandsCLI.nap(0.04)
                }
                if early {
                    for c in down.reversed() { Synth.event(c, down: false)?.postToPid(pid) }
                    down = []
                    try self.gate.general()
                    if self.dropped?() == true { throw Fail("dropped", Self.droppedSay) }
                    throw Fail("paused", "The keys were let go after \(String(format: "%.1f", Date().timeIntervalSince(t0))) s: the person is using that window themself.")
                }
                let held = String(format: "%.1f", Date().timeIntervalSince(t0))
                return Done(say: "Held \(combos.map(\.words).joined(separator: " + ")) down for \(held) s in \(t.name).", way: "keys",
                            log: typed == 0 ? "Held \(sent) down for \(held) s in \(t.name)." : "Held \(combos.count) keys down for \(held) s in \(t.name).")
            }
            var viaMenu: [String] = []
            for c in combos {
                if let item = self.menuItem(for: c, t), self.pressMenu(item.el, pid) {
                    // The app's own command for that shortcut: nothing can take it for a letter typed.
                    viaMenu.append("\(c.words) is “\(item.path)”")
                } else if c.keyed {
                    // Down, a quick finger's time, up: a press with no time in it is no press to a game.
                    Synth.event(c, down: true)?.postToPid(pid)
                    await HandsCLI.nap(Synth.tapFor)
                    Synth.event(c, down: false)?.postToPid(pid)
                } else {
                    Synth.key(c, to: pid)
                }
                await HandsCLI.nap(0.03)
            }
            let menus = viaMenu.isEmpty ? "" : " Chosen from the app's menu: \(viaMenu.joined(separator: ", "))."
            return Done(say: "Sent \(sent) to \(t.name)." + menus, way: "keys", log: log)
        }
        // In a window worked from its picture (a game, a canvas) a tap often isn't what is wanted: said once.
        if hold == nil, plain, (out["by_picture"] as? Bool) == true, let win, !toldHold.contains(AXKey(el: win)), let say = out["say"] as? String {
            toldHold.insert(AXKey(el: win))
            out["say"] = say + " (Each key was tapped. Where something moves only while a key is down, as in a game, send keys with "
                + "hold=seconds: they stay down that long, together.)"
        }
        return out
    }

    /// The longest keys are held in one step (seconds), and the most keys held together.
    static let maxHold = 10.0
    static let maxHeld = 4

    private func menuTitle(_ el: AXUIElement) -> String { AX.string(el, kAXTitleAttribute) ?? "" }

    /// A shortcut as the menu bar's items have it: which of ⇧ ⌥ ⌃ go with ⌘ (1, 2, 4), and the character.
    static func shortcutKey(_ mods: Int, _ ch: String) -> String { "\(mods & 7)|\(ch.uppercased())" }

    /// The same for a key combination, when it is ⌘ with a letter or a digit (what a menu's shortcut is).
    static func shortcutKey(_ c: Synth.Combo) -> String? {
        guard c.flags.contains(.maskCommand), c.key.count == 1, let ch = c.key.first, ch.isLetter || ch.isNumber else { return nil }
        var mods = 0
        if c.flags.contains(.maskShift) { mods |= 1 }
        if c.flags.contains(.maskAlternate) { mods |= 2 }
        if c.flags.contains(.maskControl) { mods |= 4 }
        return shortcutKey(mods, c.key)
    }

    /// The commands in the app's menu bar that have a ⌘ shortcut, by shortcut. Read once for a menu bar and kept
    /// a short while (an app can swap its whole menu bar: the names of its menus say which one this is).
    func menuShortcuts(_ t: Target) -> [String: MenuCommand] {
        guard let bar = AX.element(t.appEl, kAXMenuBarAttribute) else { return [:] }
        let tops = AX.elements(AX.attr(bar, kAXChildrenAttribute))
        let names = tops.map { menuTitle($0) }
        let which = names.joined(separator: "|")
        if let kept = menuKeys[t.pid], kept.bar == which, Date().timeIntervalSince(kept.at) < 20 { return kept.items }
        var items: [String: MenuCommand] = [:]
        var seen = 0
        let began = Date()
        func walk(_ menu: AXUIElement, _ path: [String], _ depth: Int) {
            for item in AX.elements(AX.attr(menu, kAXChildrenAttribute)) {
                guard seen < 900, Date().timeIntervalSince(began) < 0.8 else { return }
                seen += 1
                let v = AX.many(item, [kAXTitleAttribute, "AXMenuItemCmdChar", "AXMenuItemCmdModifiers", kAXChildrenAttribute])
                guard let title = v[0] as? String, !title.isEmpty else { continue }
                if let ch = v[1] as? String, ch.count == 1 {
                    let mods = (v[2] as? Int) ?? 0
                    // (8: no ⌘ in it; 16: with fn.)
                    guard mods & 8 == 0, mods & 16 == 0 else { continue }
                    let key = Self.shortcutKey(mods, ch)
                    if items[key] == nil { items[key] = MenuCommand(el: item, path: (path + [title]).joined(separator: " › ")) }
                } else if depth < 2, let sub = AX.elements(v[3]).first {
                    walk(sub, path + [title], depth + 1)
                }
            }
        }
        for (top, name) in zip(tops, names) where !name.isEmpty && name != "Apple" {
            if let menu = AX.elements(AX.attr(top, kAXChildrenAttribute)).first { walk(menu, [name], 1) }
        }
        menuKeys[t.pid] = (which, Date(), items)
        return items
    }

    /// The menu command a ⌘ shortcut stands for, when the app's menu bar has one and it is on. A shortcut sent
    /// as a key relies on the app reading the ⌘ that goes with it; one that doesn't types the letter. A command
    /// chosen from the menu can't be mistaken. (Off, or not in the menu: the key goes out as before.)
    func menuItem(for c: Synth.Combo, _ t: Target) -> MenuCommand? {
        guard let key = Self.shortcutKey(c), let found = menuShortcuts(t)[key], !isOff(found.el) else { return nil }
        return found
    }

    /// Chooses a menu command. False when the app no longer has it (the list is read anew next time).
    func pressMenu(_ el: AXUIElement, _ pid: pid_t) -> Bool {
        let e = AXUIElementPerformAction(el, kAXPressAction as CFString)
        if e == .success || e == .cannotComplete { return true }
        menuKeys[pid] = nil
        return false
    }

    private func menuShortcut(_ el: AXUIElement) -> String {
        guard let ch = AX.string(el, "AXMenuItemCmdChar"), !ch.isEmpty else { return "" }
        let mods = (AX.attr(el, "AXMenuItemCmdModifiers") as? Int) ?? 0
        var s = ""
        if mods & 16 != 0 { s += "fn " }
        if mods & 4 != 0 { s += "⌃" }
        if mods & 2 != 0 { s += "⌥" }
        if mods & 1 != 0 { s += "⇧" }
        if mods & 8 == 0 { s += "⌘" }
        return s + ch
    }

    /// A command by its place in the menu bar: "File > Export as PDF…".
    func menu(_ req: [String: Any]) async throws -> [String: Any] {
        let t = try targetApp(req)
        var parts: [String] = []
        if let a = req["path"] as? [String] { parts = a }
        if let s = req["path"] as? String {
            parts = s.replacingOccurrences(of: "›", with: ">").split(separator: ">").map { $0.trimmingCharacters(in: .whitespaces) }
        }
        guard let bar = AX.element(t.appEl, kAXMenuBarAttribute) else { throw Fail("cant", "\(t.name) has no menu bar.") }
        var level = AX.elements(AX.attr(bar, kAXChildrenAttribute))
        var item: AXUIElement?
        var walked: [String] = []
        func listing(_ items: [AXUIElement]) -> String {
            items.compactMap { el -> String? in
                let title = menuTitle(el)
                guard !title.isEmpty, title != "Apple" else { return nil }
                let key = menuShortcut(el)
                let off = (AX.attr(el, kAXEnabledAttribute) as? Bool) == false
                return title + (key.isEmpty ? "" : " (\(key))") + (off ? " [off]" : "")
            }.prefix(60).joined(separator: ", ")
        }
        for name in parts {
            let want = Self.norm(name)
            guard let m = level.first(where: { Self.norm(menuTitle($0)) == want }) else {
                let at = walked.isEmpty ? "\(t.name)'s menu bar" : "“\(walked.joined(separator: " › "))”"
                throw Fail("not_found", "\(at) has no “\(name)”. It has: \(listing(level)).")
            }
            item = m
            walked.append(menuTitle(m))
            let sub = AX.elements(AX.attr(m, kAXChildrenAttribute)).first
            level = sub.map { AX.elements(AX.attr($0, kAXChildrenAttribute)) } ?? []
        }
        // A menu, not a command: say what's in it.
        guard let item, level.isEmpty else {
            try gate.enter(t.app, try? window(t, req), .read)
            let at = walked.isEmpty ? "\(t.name)'s menus" : "“\(walked.joined(separator: " › "))” has"
            return ["say": "\(at): \(listing(level)).", "way": "none"]
        }
        let path = walked.joined(separator: " › ")
        if isOff(item) { throw Fail("off", "“\(path)” is off (greyed out) right now.") }
        let win = try? window(t, req)
        try await confirm(t, win, "choose “\(path)” from the menu", Risk.hit(walked.last ?? "").map { "the command says “\($0)”" })
        return try await withEffects(t, window: win) {
            let e = AXUIElementPerformAction(item, kAXPressAction as CFString)
            guard e == .success || e == .cannotComplete else {
                throw Fail("no_effect", "\(t.name) refused “\(path)”.")
            }
            return Done(say: "Chose “\(path)” from \(t.name)'s menu.", way: "menu")
        }
    }

    // ── select ──

    func selectRow(_ entry: RefTable.Entry) throws {
        if AXUIElementSetAttributeValue(entry.ax, kAXSelectedAttribute as CFString, kCFBooleanTrue) == .success { return }
        var cur = AX.element(entry.ax, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 6 {
            if ElementWalker.rowed.contains(AX.string(c, kAXRoleAttribute) ?? "") {
                if AXUIElementSetAttributeValue(c, kAXSelectedRowsAttribute as CFString, [entry.ax] as CFArray) == .success { return }
                break
            }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        throw Fail("no_effect", "\(desc(entry)) can't be selected this way.")
    }

    func select(_ req: [String: Any]) async throws -> [String: Any] {
        let (_, entry) = try targetElement(req)
        let t = try target(pid: entry.pid)
        let win = windowOf(entry.ax)
        let d = desc(entry)
        if isOff(entry.ax) { throw Fail("off", "\(d) is off (greyed out).") }
        if let option = req["option"] as? String {
            guard ["AXPopUpButton", "AXMenuButton", "AXComboBox"].contains(entry.role) else {
                throw Fail("cant", "\(d) has no options to choose from.")
            }
            try await confirm(t, win, "choose “\(option)” in \(d)", Risk.hit(option).map { "the option says “\($0)”" })
            return try await withEffects(t, window: win, target: entry, quiet: 0.06, most: 0.3, reportValue: false) {
                try await self.pick(entry, option, d)
            }
        }
        if entry.role == "AXRow" {
            return try await withEffects(t, window: win, target: entry, quiet: 0.06, most: 0.3, reportValue: false) {
                try self.selectRow(entry)
                _ = await self.poll(0.4) { (AX.attr(entry.ax, kAXSelectedAttribute) as? Bool) == true }
                return Done(say: "Selected \(d).", way: "element", extra: ["quiet": true])
            }
        }
        if entry.role == "AXRadioButton" || entry.role == "AXTab" {
            if valueString(entry.ax) == "1" { return ["say": "\(d) is already selected.", "way": "none"] }
            return try await press(req)
        }
        throw Fail("cant", "\(d) isn't a row, a tab or a pop-up. Use press.")
    }

    /// A pop-up's option. Its menu has to open for that, so it shows for a moment.
    private func pick(_ entry: RefTable.Entry, _ option: String, _ d: String) async throws -> Done {
        let want = Self.norm(option)
        func items() -> [AXUIElement] {
            AX.elements(AX.attr(entry.ax, kAXChildrenAttribute)).flatMap { AX.elements(AX.attr($0, kAXChildrenAttribute)) }
        }
        func match(_ list: [AXUIElement]) -> AXUIElement? {
            list.first { Self.norm(menuTitle($0)) == want } ?? {
                let loose = list.filter { Self.norm(menuTitle($0)).contains(want) }
                return loose.count == 1 ? loose[0] : nil
            }()
        }
        func closeMenu() {
            for m in AX.elements(AX.attr(entry.ax, kAXChildrenAttribute)) { AXUIElementPerformAction(m, kAXCancelAction as CFString) }
        }
        if Self.norm(valueString(entry.ax)) == want { return Done(say: "\(d) already says “\(option)”.", way: "none", extra: ["quiet": true]) }
        var opened = false
        if items().isEmpty {
            AXUIElementPerformAction(entry.ax, kAXPressAction as CFString)
            opened = true
            _ = await poll(0.8) { !items().isEmpty }
        }
        let list = items()
        guard let it = match(list) else {
            if opened { closeMenu() }
            let have = list.map(menuTitle).filter { !$0.isEmpty }.prefix(40).map { "“\($0)”" }.joined(separator: ", ")
            throw Fail("not_found", "\(d) has no option “\(option)”." + (have.isEmpty ? "" : " It has: \(have)."))
        }
        let chosen = menuTitle(it)
        let e = AXUIElementPerformAction(it, kAXPressAction as CFString)
        let took = await poll(0.8) { Self.norm(self.valueString(entry.ax)) == Self.norm(chosen) }
        if !took {
            closeMenu()
            if e != .success && e != .cannotComplete { throw Fail("no_effect", "\(d) didn't take “\(chosen)”.") }
        }
        return Done(say: "Chose “\(chosen)” in \(d)." + (took ? "" : " It doesn't show it yet."), way: "element", unsure: !took,
                    extra: ["quiet": true])
    }

    // ── scroll ──

    private func scrollArea(above el: AXUIElement) -> AXUIElement? {
        var cur: AXUIElement? = el
        var hops = 0
        while let c = cur, hops < 40 {
            if AX.string(c, kAXRoleAttribute) == "AXScrollArea" { return c }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return nil
    }

    private func biggestScrollArea(in win: AXUIElement) -> AXUIElement? {
        var best: (AXUIElement, CGFloat)?
        var queue = [win]
        var seen = 0
        while !queue.isEmpty, seen < 1500 {
            let cur = queue.removeFirst()
            seen += 1
            let v = AX.many(cur, [kAXRoleAttribute, kAXChildrenAttribute])
            if (v[0] as? String) == "AXScrollArea", let f = AX.frame(cur), AX.element(cur, kAXVerticalScrollBarAttribute) != nil {
                if best == nil || f.width * f.height > best!.1 { best = (cur, f.width * f.height) }
                continue
            }
            queue.append(contentsOf: AX.elements(v[1]))
        }
        return best?.0
    }

    /// The thing that scrolls inside a scroll area.
    private func document(of area: AXUIElement) -> AXUIElement? {
        AX.elements(AX.attr(area, kAXContentsAttribute)).first
            ?? AX.elements(AX.attr(area, kAXChildrenAttribute)).first { AX.string($0, kAXRoleAttribute) != "AXScrollBar" }
    }

    func scroll(_ req: [String: Any]) async throws -> [String: Any] {
        // With a point: the wheel is turned there, as a hand on the mouse would (Wheel.swift).
        if req["at"] != nil { return try await wheelAt(req) }
        let dir = (req["dir"] as? String)?.lowercased()
        var entry: RefTable.Entry? = nil
        if req["ref"] != nil || req["find"] != nil { entry = try targetElement(req).entry }
        let t = try entry.map { try target(pid: $0.pid) } ?? targetApp(req)
        let win = try entry.flatMap { windowOf($0.ax) } ?? window(t, req)

        // Bring one thing into view.
        if dir == nil {
            guard let entry else { throw Fail("bad_request", "scroll needs a ref or find (bring that into view), or dir: up, down, left, right, top, bottom.") }
            let d = desc(entry)
            return try await withEffects(t, window: win) {
                if ElementWalker.actionNames(entry.ax).contains("AXScrollToVisible"),
                   AXUIElementPerformAction(entry.ax, "AXScrollToVisible" as CFString) == .success {
                    return Done(say: "Scrolled to \(d).", way: "element")
                }
                guard let area = self.scrollArea(above: entry.ax), let areaFrame = AX.frame(area), let doc = self.document(of: area),
                      let docFrame = AX.frame(doc), let el = AX.frame(entry.ax) else {
                    throw Fail("cant", "\(d) isn't in something that scrolls.")
                }
                var moved = false
                if let bar = AX.element(area, kAXVerticalScrollBarAttribute), docFrame.height > areaFrame.height + 1 {
                    let v = (el.midY - docFrame.minY - areaFrame.height / 2) / (docFrame.height - areaFrame.height)
                    moved = AXUIElementSetAttributeValue(bar, kAXValueAttribute as CFString, NSNumber(value: Double(min(max(v, 0), 1)))) == .success
                }
                if let bar = AX.element(area, kAXHorizontalScrollBarAttribute), docFrame.width > areaFrame.width + 1,
                   el.maxX < areaFrame.minX || el.minX > areaFrame.maxX {
                    let v = (el.midX - docFrame.minX - areaFrame.width / 2) / (docFrame.width - areaFrame.width)
                    moved = AXUIElementSetAttributeValue(bar, kAXValueAttribute as CFString, NSNumber(value: Double(min(max(v, 0), 1)))) == .success || moved
                }
                guard moved else { throw Fail("no_effect", "Couldn't scroll to \(d).") }
                let seen = await self.poll(0.5) { AX.frame(entry.ax).map { $0.intersects(areaFrame) } ?? false }
                return Done(say: "Scrolled to \(d)." + (seen ? "" : " It may not be in view yet."), way: "element", unsure: !seen)
            }
        }

        guard let dir, ["up", "down", "left", "right", "top", "bottom"].contains(dir) else {
            throw Fail("bad_request", "dir can be up, down, left, right, top or bottom.")
        }
        let pages = min(max((req["pages"] as? Double) ?? Double((req["pages"] as? Int) ?? 1), 0.1), 50)
        let area = entry.flatMap { scrollArea(above: $0.ax) } ?? biggestScrollArea(in: win)
        return try await withEffects(t, window: win) {
            let sideways = dir == "left" || dir == "right"
            if let area, let bar = AX.element(area, sideways ? kAXHorizontalScrollBarAttribute : kAXVerticalScrollBarAttribute),
               let was = AX.attr(bar, kAXValueAttribute) as? NSNumber {
                var step = 0.25
                if let a = AX.frame(area), let doc = self.document(of: area), let df = AX.frame(doc) {
                    let (seen, whole) = sideways ? (a.width, df.width) : (a.height, df.height)
                    if whole > seen + 1 { step = Double(seen / (whole - seen)) * 0.9 }
                }
                var v = was.doubleValue
                switch dir {
                case "top": v = 0
                case "bottom": v = 1
                case "up", "left": v -= step * pages
                default: v += step * pages
                }
                v = min(max(v, 0), 1)
                if abs(v - was.doubleValue) < 0.0005 {
                    return Done(say: "Already at the \(dir == "up" || dir == "top" ? "top" : dir == "down" || dir == "bottom" ? "bottom" : dir) edge.", way: "none")
                }
                if AXUIElementSetAttributeValue(bar, kAXValueAttribute as CFString, NSNumber(value: v)) == .success {
                    return Done(say: "Scrolled \(dir).", way: "element")
                }
            }
            // A web page shows no scroll bar to ask: page keys, to this app alone.
            guard self.onScreen(t, win) else { throw Fail("needs_window", "This can only be scrolled with keys, and its window isn't on screen. Show the window first.") }
            let key = ["up": "pageup", "down": "pagedown", "top": "cmd+up", "bottom": "cmd+down"][dir]
            guard let key, let combo = Synth.parse(key) else { throw Fail("cant", "Nothing here scrolls \(dir).") }
            for _ in 0..<max(1, Int(pages.rounded())) {
                Synth.key(combo, to: t.pid)
                await HandsCLI.nap(0.04)
            }
            return Done(say: "Scrolled \(dir) with keys sent to \(t.name).", way: "keys")
        }
    }

    // ── show, open ──

    /// Bring a window back on screen (not to the front, unless asked).
    func show(_ req: [String: Any]) async throws -> [String: Any] {
        let t = try targetApp(req)
        let front = (req["front"] as? Bool) ?? false
        var did: [String] = []
        try gate.enter(t.app, try? window(t, req), .act)
        if t.app.isHidden {
            t.app.unhide()
            _ = await poll(1.0) { !t.app.isHidden }
            did.append("unhidden")
        }
        let win = try window(t, req)
        if minimized(win) {
            AXUIElementSetAttributeValue(win, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
            _ = await poll(1.2) { !self.minimized(win) }
            await HandsCLI.nap(0.3)
            did.append("out of the Dock")
        }
        if front {
            AXUIElementSetAttributeValue(t.appEl, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            t.app.activate()
            AXUIElementPerformAction(win, kAXRaiseAction as CFString)
            _ = await poll(1.5) { NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid }
            did.append("in front")
        }
        if let side = (req["side"] as? String)?.lowercased(), !side.isEmpty {
            did.append(try await place(win, side))
        }
        if !front, await bringForward(t, win) { did.append("in front") }
        let title = AX.string(win, kAXTitleAttribute) ?? ""
        let state = windowState(t, win)
        return ["say": did.isEmpty ? "\(t.name)'s window “\(title)” is already on screen (\(state))."
                : "\(t.name)'s window “\(title)” is on screen now (\(state)).", "way": "element"]
    }

    /// The window on one half of its screen, or all of it: two windows side by side are what a drag between them needs.
    private func place(_ win: AXUIElement, _ side: String) async throws -> String {
        guard ["left", "right", "full"].contains(side) else {
            throw Fail("bad_request", "side can be: left, right (that half of the screen) or full.")
        }
        let now = AX.frame(win) ?? .zero
        let screens = NSScreen.screens.map { Self.top($0.visibleFrame) }
        guard let screen = screens.first(where: { $0.contains(CGPoint(x: now.midX, y: now.midY)) }) ?? screens.first else {
            throw Fail("cant", "There is no screen to put it on.")
        }
        var want = screen
        if side != "full" {
            want.size.width = (screen.width / 2).rounded(.down)
            if side == "right" { want.origin.x = screen.maxX - want.width }
        }
        func set(_ attr: String, _ type: AXValueType, _ value: UnsafeRawPointer) {
            if let v = AXValueCreate(type, value) { AXUIElementSetAttributeValue(win, attr as CFString, v) }
        }
        var origin = want.origin
        var size = want.size
        set(kAXPositionAttribute, .cgPoint, &origin)
        set(kAXSizeAttribute, .cgSize, &size)
        set(kAXPositionAttribute, .cgPoint, &origin)          // a window that was too wide to fit moves only once it is narrower
        await HandsCLI.nap(0.25)
        let words = side == "full" ? "filling the screen" : "on the \(side) half of the screen"
        guard let got = AX.frame(win), abs(got.minX - want.minX) < 12, abs(got.minY - want.minY) < 12 else {
            throw Fail("cant", "That window can't be moved.")
        }
        return abs(got.width - want.width) < 12 && abs(got.height - want.height) < 12 ? words : words + " (it keeps its own size)"
    }

    /// May this agent use the app at *url*? Asked before the app is started.
    private func admit(at url: URL?, _ fallback: String) throws {
        guard let url else { return }
        let bundle = Bundle(url: url)?.bundleIdentifier ?? ""
        let name = FileManager.default.displayName(atPath: url.path).replacingOccurrences(of: ".app", with: "")
        if let running = NSWorkspace.shared.runningApplications.first(where: { $0.bundleURL?.standardizedFileURL == url.standardizedFileURL }) {
            try gate.admit(running)
            return
        }
        try gate.admit(bundle: bundle, key: bundle.isEmpty ? url.appendingPathComponent("Contents/MacOS").path : bundle,
                       name: name.isEmpty ? fallback : name)
    }

    /// An app from where apps are installed (not one that just arrived in Downloads).
    private static func standardApp(_ url: URL) -> Bool {
        let path = url.standardizedFileURL.path
        return ["/Applications/", "/System/Applications/", "/System/Library/CoreServices/"].contains { path.hasPrefix($0) }
    }

    /// The one installed app *name* stands for (its bundle id, its name, or enough of its name): Installed.swift.
    private static func appURL(_ name: String) -> URL? {
        if let u = NSWorkspace.shared.urlForApplication(withBundleIdentifier: name) { return u }
        if case .one(let app) = Installed.find(name, in: Installed.all()) { return app.url }
        return nil
    }

    /// The app to start for *name*, or why none is: several fit (which), or nothing does (and what is near).
    private static func appToStart(_ name: String) throws -> URL {
        if let u = NSWorkspace.shared.urlForApplication(withBundleIdentifier: name) { return u }
        let apps = Installed.all()
        switch Installed.find(name, in: apps) {
        case .one(let app):
            return app.url
        case .several(let some):
            throw Fail("ambiguous", "Several apps on this Mac fit “\(name)”: " + some.map { "“\($0.name)”" }.joined(separator: ", ")
                       + ". Name the one you mean.")
        case .none:
            let near = Installed.near(name, in: apps)
            throw Fail("not_found", "No app “\(name)” on this Mac."
                       + (near.isEmpty ? "" : " Near it: " + near.map { "“\($0)”" }.joined(separator: ", ") + ".")
                       + " apps with all=true lists what is installed.")
        }
    }

    /// Start an app, or open a file or an address. Brought to the front when asked, or when the person wants to
    /// see what agents work in (Front.swift) and isn't typing just now.
    func open(_ req: [String: Any]) async throws -> [String: Any] {
        let cfg = NSWorkspace.OpenConfiguration()
        let asked = (req["front"] as? Bool) ?? false
        let front = asked || (gate.store.front && !personBusy())
        cfg.activates = front
        let where_ = front ? "in front" : "not in front"
        if let address = req["url"] as? String {
            guard let url = URL(string: address), ["http", "https"].contains(url.scheme?.lowercased() ?? "") else {
                throw Fail("bad_request", "open takes a web address that starts with http:// or https://.")
            }
            if gate.showsDeck(address) {
                throw Fail("never", "That address is the person's Flight Deck. An agent never opens or works the deck's own pages.")
            }
            try admit(at: NSWorkspace.shared.urlForApplication(toOpen: url), "the browser")
            do { _ = try await NSWorkspace.shared.open(url, configuration: cfg) } catch {
                throw Fail("no_effect", "Couldn't open that address: \(error.localizedDescription)")
            }
            return ["say": "Opened the address in the default browser (\(where_)).", "way": "element"]
        }
        if let path = req["path"] as? String {
            let full = (path as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: full) else { throw Fail("not_found", "There is no file at \(path).") }
            let file = URL(fileURLWithPath: full)
            let with = (req["with"] as? String).flatMap(Self.appURL)
            let isApp = file.pathExtension.lowercased() == "app"
            try admit(at: isApp ? file : (with ?? NSWorkspace.shared.urlForApplication(toOpen: file)), isApp ? file.lastPathComponent : "the app that opens it")
            // Opening some files runs them.
            var isDir: ObjCBool = false
            FileManager.default.fileExists(atPath: full, isDirectory: &isDir)
            let runs = Risk.runnable.contains(file.pathExtension.lowercased())
                || (!isDir.boolValue && file.pathExtension.isEmpty && FileManager.default.isExecutableFile(atPath: full))
            if runs, !(isApp && Self.standardApp(file)) {
                if gate.inBatch { throw Fail("alone", "Opening \(file.lastPathComponent) runs it: that needs the person's yes, and such a step is never inside a batch.") }
                if gate.remote != nil {
                    throw Fail("never", "Opening \(file.lastPathComponent) runs it: for a task that didn't start at the Mac that is never done.")
                }
                // Asked at the Mac only, like an app that runs commands.
                try await gate.yes("open \(file.lastPathComponent)", why: "opening that kind of file runs it", in: "Finder",
                                   window: full, onlyHere: true)
            }
            do {
                if let with = req["with"] as? String {
                    guard let appURL = Self.appURL(with) else { throw Fail("not_found", "No app “\(with)” on this Mac.") }
                    _ = try await NSWorkspace.shared.open([file], withApplicationAt: appURL, configuration: cfg)
                } else {
                    _ = try await NSWorkspace.shared.open(file, configuration: cfg)
                }
            } catch let f as Fail { throw f } catch {
                throw Fail("no_effect", "Couldn't open \(file.lastPathComponent): \(error.localizedDescription)")
            }
            return ["say": "Opened \(file.lastPathComponent) (\(where_)).", "way": "element"]
        }
        guard let name = req["app"] as? String, !name.isEmpty else {
            throw Fail("bad_request", "open needs app (a name), path (a file) or url (an address).")
        }
        if let running = Self.findApp(name) {
            let t = try target(pid: running.processIdentifier)
            if asked || (front && !windows(t).isEmpty) { return try await show(["app": "pid:\(running.processIdentifier)", "front": true]) }
            return ["say": "\(running.localizedName ?? name) is already open. Steps that name no app go to it from here on.", "way": "none"]
        }
        let url = try Self.appToStart(name)
        try admit(at: url, name)
        do {
            let app = try await NSWorkspace.shared.openApplication(at: url, configuration: cfg)
            let t = try target(pid: app.processIdentifier)
            // A game takes its time to its first window.
            _ = await poll(12) { !self.windows(t).isEmpty }
            let n = windows(t).count
            return ["say": "Started \(t.name) (\(where_))" + (n == 0 ? "; it has no window yet: wait for one." : ".")
                    + " Steps that name no app go to it from here on.", "way": "element"]
        } catch let f as Fail { throw f } catch {
            throw Fail("no_effect", "Couldn't open \(name): \(error.localizedDescription)")
        }
    }

    // ── shot, clipboard ──

    /// Is a thing at *path* in something that lies over its window (a sheet, a popover, a drawer)?
    static func liesOver(_ path: String) -> Bool {
        path.components(separatedBy: " › ").contains { part in
            ["sheet", "popover", "drawer"].contains(String(part.prefix { $0.isLetter }))
        }
    }

    /// [left, top, right, bottom] in a picture's pixels, or in whatever size *pixels* names (or [x, y, width, height], when the last two aren't past
    /// the first two) as a part of the window, in points from its corner. Nil when nothing of it is in the window.
    static func regionInWindow(_ r: [Double], pixels: CGSize, window: CGSize) -> CGRect? {
        guard r.count == 4, pixels.width > 0, pixels.height > 0, r.allSatisfy({ $0.isFinite }) else { return nil }
        let corners = r[2] > r[0] && r[3] > r[1]
        let w = corners ? r[2] - r[0] : r[2]
        let h = corners ? r[3] - r[1] : r[3]
        guard w > 0, h > 0 else { return nil }
        let kx = window.width / pixels.width
        let ky = window.height / pixels.height
        let got = CGRect(x: r[0] * kx, y: r[1] * ky, width: w * kx, height: h * ky)
            .intersection(CGRect(origin: .zero, size: window))
        return got.isNull || got.width < 8 || got.height < 8 ? nil : got
    }

    /// A picture of the window, with what's needed to turn a point in it into a point on screen.
    /// marks: the refs of the things on screen are drawn on it. ref: only that thing, with a little around it.
    func shot(_ req: [String: Any]) async throws -> [String: Any] {
        var only: RefTable.Entry?
        if let ref = req["ref"] as? String, !ref.isEmpty { only = try resolve(ref) }
        let region = only == nil ? (req["region"] as? [Any])?.compactMap({ ($0 as? NSNumber)?.doubleValue }) : nil
        let t = try only.map { try target(pid: $0.pid) } ?? targetApp(req)
        guard let win = try only.flatMap({ windowOf($0.ax) }) ?? window(t, req) as AXUIElement? else {
            throw Fail("no_window", "\(t.name) has no window open.")
        }
        try gate.enter(t.app, win, .read)
        await bringForward(t, win)
        guard ScreenImage.allowed else { throw Fail("no_permission", Self.noRecording) }
        guard onScreen(t, win), let frame = AX.frame(win) else { throw Fail("needs_window", "The window isn't on screen: there is nothing to picture.") }
        let side = CGFloat(min(max((req["max_side"] as? Int) ?? 1600, 400), 2400))
        let marks = (req["marks"] as? Bool) == true
        // A crop or marks are made from the window at its full size, then fitted.
        // region: a part of the last whole picture, in its pixels, taken again at full size.
        var part: CGRect?
        var counted = CGSize.zero
        var grown = false
        if let region {
            guard region.count == 4 else {
                throw Fail("bad_request", "region is [left, top, right, bottom] in the pixels of the last picture of the window.")
            }
            guard let pic = pictures[AXKey(el: win)], abs(frame.width - pic.size.width) <= 2, abs(frame.height - pic.size.height) <= 2 else {
                throw Fail("look_again", "A region is a part of the last picture of the window, and there is none of the window as it is now: take a whole picture first.")
            }
            // of: the size the region is counted in, when it isn't the picture's own pixels (a grid of 1000 by 1000).
            counted = Self.pair(req["of"]).map { CGSize(width: $0.x, height: $0.y) } ?? pic.pixels
            part = Self.regionInWindow(region, pixels: counted, window: frame.size)
            guard let asked = part else {
                throw Fail("bad_request", "That region is outside the picture (\(Int(counted.width))×\(Int(counted.height))) or too small: [left, top, right, bottom].")
            }
            // A strip across the window (a row of tabs, a toolbar) is a shape many models read badly: with grow it
            // is pictured with more of the window around it, and the answer says which part that is.
            if (req["grow"] as? Bool) == true {
                let shaped = Self.shaped(asked, in: frame.size)
                grown = shaped != asked
                part = shaped
            }
        }
        let whole = only == nil && !marks && part == nil
        // A part is cut from the window at all the detail the screen has.
        var image = try await picture(of: win, t, frame: frame, maxSide: whole ? side : (part != nil && !marks ? 4000 : 2400))
        var scale = Double(image.width) / Double(max(frame.width, 1))
        let had = scale
        var place: [String: Any] = ["x": Double(frame.minX), "y": Double(frame.minY), "width": Double(frame.width), "height": Double(frame.height)]
        var said = "A picture of “\(AX.string(win, kAXTitleAttribute) ?? "")”"
        var marked = 0
        if marks {
            // The window's own things, each with its ref on it: a model that sees says the ref, not a point.
            let w = try walkWindow(win)
            let boxes = w.elements.compactMap { e -> (ref: String, box: CGRect)? in
                // A sheet or a popover is not in the window's picture: its things get no mark.
                guard e.kind == .control, !e.ref.isEmpty, !e.offScreen, !Self.liesOver(e.path),
                      let f = e.frame, f.width > 3, f.height > 3,
                      frame.insetBy(dx: -2, dy: -2).contains(f), f.width * f.height < frame.width * frame.height * 0.6 else { return nil }
                return (e.ref, CGRect(x: (f.minX - frame.minX) * scale, y: (f.minY - frame.minY) * scale, width: f.width * scale, height: f.height * scale))
            }
            if let drawn = ScreenImage.marked(image, marks: Array(boxes.prefix(150)), scale: CGFloat(scale)) {
                image = drawn
                marked = min(boxes.count, 150)
            }
        }
        if let only {
            guard let f = AX.frame(only.ax), f.width > 1, f.height > 1 else { throw Fail("cant", "\(desc(only)) has no place on screen to picture.") }
            let around = f.insetBy(dx: -14, dy: -14).intersection(frame)
            let crop = CGRect(x: (around.minX - frame.minX) * scale, y: (around.minY - frame.minY) * scale,
                              width: around.width * scale, height: around.height * scale).integral
            guard crop.width >= 2, crop.height >= 2, let cut = image.cropping(to: crop) else {
                throw Fail("needs_window", "\(desc(only)) isn't on screen: scroll it into view first.")
            }
            image = cut
            place = ["x": Double(around.minX), "y": Double(around.minY), "width": Double(around.width), "height": Double(around.height)]
            said = "A picture of \(desc(only))"
        }
        if let part {
            let crop = CGRect(x: part.minX * scale, y: part.minY * scale, width: part.width * scale, height: part.height * scale).integral
            guard crop.width >= 2, crop.height >= 2, let cut = image.cropping(to: crop) else {
                throw Fail("no_effect", "Couldn't take a picture of that part of the window.")
            }
            image = cut
            place = ["x": Double(frame.minX + part.minX), "y": Double(frame.minY + part.minY), "width": Double(part.width), "height": Double(part.height)]
            said = "A picture of a part of “\(AX.string(win, kAXTitleAttribute) ?? "")”"
        }
        // Fitted to the size asked for (a whole picture came at that size already). A part is fitted by how much
        // it holds, so that a wide one keeps its detail.
        let fit = part != nil ? Self.fit(part: CGSize(width: image.width, height: image.height), side: side)
                              : side / CGFloat(max(image.width, image.height, 1))
        if !whole, fit < 1 {
            let k = fit
            let w = max(1, Int(CGFloat(image.width) * k))
            let h = max(1, Int(CGFloat(image.height) * k))
            if let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                   bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                ctx.interpolationQuality = .high
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
                if let small = ctx.makeImage() {
                    image = small
                    scale *= Double(k)
                }
            }
        }
        said += ": \(image.width)×\(image.height) pixels."
        if marked > 0 { said += " \(marked) things in it carry their ref: act on one by that ref." }
        if part != nil { said += " A point (press at) is still a place in the whole picture, not in this one." }
        if grown { said += " The part named was a thin strip, which reads badly, so more of the window around it is in the picture." }
        // A part nearly as large as the window is no sharper than the whole picture was (said only where a smaller
        // part would be: a small window is pictured at all the detail there is either way).
        if part != nil, scale < min(Double(side / max(frame.width, frame.height, 1)), had) * 1.2, had > scale * 1.05 {
            said += " This part is nearly as large as the window, so it is hardly sharper than the whole picture: for small things, name a smaller part."
        }
        if only == nil, part == nil {
            // A point given later (press at=) is a place in this picture.
            pictures[AXKey(el: win)] = Picture(pixels: CGSize(width: image.width, height: image.height), size: frame.size, at: Date())
        }
        var out: [String: Any] = ["say": said, "pixels": [image.width, image.height], "window": place,
                                  "pixels_per_point": (scale * 1000).rounded() / 1000]
        if marks { out["marked"] = marked }
        // The part pictured, in what the region was counted in: where a point read in this picture is in the whole one.
        if let part, counted.width > 0, counted.height > 0 {
            let kx = Double(counted.width / max(frame.width, 1)), ky = Double(counted.height / max(frame.height, 1))
            func r(_ v: Double) -> Double { (v * 10).rounded() / 10 }
            out["region"] = [r(Double(part.minX) * kx), r(Double(part.minY) * ky), r(Double(part.maxX) * kx), r(Double(part.maxY) * ky)]
        }
        // For an agent on the deck the picture travels in the answer; nothing is written on this Mac.
        if (req["inline"] as? Bool) == true {
            guard let jpeg = ScreenImage.jpeg(image) else { throw Fail("no_effect", "Couldn't take a picture of that window.") }
            out["image"] = jpeg.base64EncodedString()
            out["image_type"] = "image/jpeg"
            return out
        }
        guard let png = ScreenImage.png(image) else { throw Fail("no_effect", "Couldn't take a picture of that window.") }
        let path = (req["path"] as? String).map { ($0 as NSString).expandingTildeInPath }
            ?? NSTemporaryDirectory() + "captain-shot-\(Int(Date().timeIntervalSince1970 * 1000)).png"
        do { try png.write(to: URL(fileURLWithPath: path)) } catch {
            throw Fail("no_effect", "Couldn't save the picture: \(error.localizedDescription)")
        }
        out["path"] = path
        return out
    }

    func clipboard(_ req: [String: Any]) throws -> [String: Any] {
        if let text = req["text"] as? String {
            board.clearContents()
            guard board.setString(text, forType: .string) else { throw Fail("no_effect", "Couldn't put that on the clipboard.") }
            return ["say": "Put \(text.count) characters on the clipboard.", "way": "element"]
        }
        // What a password manager put there is marked as not to be read.
        let marks = (board.types ?? []).map(\.rawValue)
        if marks.contains(where: { $0 == "org.nspasteboard.ConcealedType" || $0.hasPrefix("com.agilebits.onepassword") }) {
            throw Fail("secret", "What is on the clipboard is marked as a secret: an agent never reads it.")
        }
        let text = board.string(forType: .string) ?? ""
        if text.isEmpty { return ["say": "The clipboard holds no text.", "text": ""] }
        let cap = 20_000
        return ["say": "The clipboard holds \(text.count) characters" + (text.count > cap ? " (the first \(cap) given)." : "."),
                "text": String(text.prefix(cap))]
    }
}
