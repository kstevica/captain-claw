import AppKit
import ApplicationServices
import Foundation

// What an act lands on, read before it is done: is it something that can't be
// taken back? (Risk.swift holds the words.) When it is, the person is asked
// first — and such a step is never inside a batch.

extension HandsSession {
    /// Ask the person when *why* says the act can't be taken back.
    func confirm(_ t: Target, _ win: AXUIElement?, _ what: String, _ why: String?, use: HandsGate.Use = .act) async throws {
        guard let why else { return }
        // First the rules that need no question: not the deck's pages, not while the person has the window.
        try gate.enter(t.app, win, use)
        await bringForward(t, win)            // what they are asked about is what they see
        try await gate.yes(what, why: why, in: t.name, bundle: t.app.bundleIdentifier ?? "",
                           window: win.flatMap { AX.string($0, kAXTitleAttribute) } ?? "",
                           longer: gate.longer(why, t.app, win, name: t.name))
    }

    /// The sheet, alert or dialog an element is in.
    private func dialog(around el: AXUIElement) -> AXUIElement? {
        var cur: AXUIElement? = el
        var hops = 0
        while let c = cur, hops < 16 {
            let v = AX.many(c, [kAXRoleAttribute, kAXSubroleAttribute])
            let role = (v[0] as? String) ?? ""
            let sub = (v[1] as? String) ?? ""
            if role == "AXSheet" || ["AXDialog", "AXSystemDialog", "AXApplicationDialog", "AXApplicationAlertDialog", "AXApplicationAlert"].contains(sub) {
                return c
            }
            if role == "AXWindow" || role == "AXWebArea" { return nil }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return nil
    }

    /// Typing with no field named, while the focus is on an alert, a dialog or a sheet that has no field: what
    /// to say instead of typing. Keys there can only press its buttons, and the text meant for a field is lost.
    /// Nil: there is somewhere to type (or it can't be told).
    func nowhereToType(_ focused: AXUIElement) -> String? {
        let role = AX.string(focused, kAXRoleAttribute) ?? ""
        if ElementWalker.texty.contains(role) { return nil }
        let win = role == "AXWindow" ? focused : windowOf(focused)
        guard let box = dialog(around: focused) ?? win.flatMap({ (AX.attr($0, kAXModalAttribute) as? Bool) == true ? $0 : nil }) else { return nil }
        // One that is no longer on screen isn't there to answer, whatever its app still says of the focus.
        var pid: pid_t = 0
        if AXUIElementGetPid(box, &pid) == .success, let frame = AX.frame(box), HandsOverlay.windowID(pid: pid, frame: frame) == nil { return nil }
        var buttons: [String] = []
        var queue = [box]
        var seen = 0
        while !queue.isEmpty {
            // Too much in it to be sure: it is typed into, as before.
            guard seen < 250 else { return nil }
            let cur = queue.removeFirst()
            seen += 1
            let v = AX.many(cur, [kAXRoleAttribute, kAXTitleAttribute, kAXChildrenAttribute])
            let r = (v[0] as? String) ?? ""
            if ElementWalker.texty.contains(r) || r == "AXWebArea" { return nil }
            if r == "AXButton", let title = v[1] as? String, !title.isEmpty { buttons.append(title) }
            queue += AX.elements(v[2])
        }
        guard !buttons.isEmpty else { return nil }
        let says = ElementWalker.cut(words(in: box), 160)
        return "The focus is on \(desc(box)), which has no place to type" + (says.isEmpty ? "" : " (it says: “\(says)”)")
            + ". Nothing was typed: keys there could only press its buttons. Answer it first — "
            + buttons.prefix(4).map { "“\($0)”" }.joined(separator: ", ") + " — then type."
    }

    private func words(in root: AXUIElement) -> String {
        var out: [String] = []
        var queue = [root]
        var seen = 0
        while !queue.isEmpty, seen < 250 {
            let cur = queue.removeFirst()
            seen += 1
            let v = AX.many(cur, [kAXRoleAttribute, kAXValueAttribute, kAXTitleAttribute, kAXChildrenAttribute])
            if (v[0] as? String) == "AXStaticText", let s = AX.text(v[1]) ?? AX.text(v[2]) { out.append(s) }
            queue.append(contentsOf: AX.elements(v[3]))
        }
        return out.joined(separator: " ")
    }

    private func isInWeb(_ el: AXUIElement) -> Bool {
        var cur = AX.element(el, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 40 {
            if AX.string(c, kAXRoleAttribute) == "AXWebArea" { return true }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return false
    }

    /// Why pressing this needs the person's yes (nil: it doesn't).
    func risk(ofPressing el: AXUIElement, role: String, label: String) -> String? {
        if ElementWalker.texty.contains(role) { return nil }       // pressing a field only puts the caret in it
        let now = desc(el)
        let help = AX.string(el, kAXHelpAttribute) ?? ""
        for text in [label, now, help] {
            if let w = Risk.hit(text) { return "it says “\(w)”" }
        }
        if role == "AXButton", !Risk.backsOut(label), let d = dialog(around: el),
           let w = Risk.hit(words(in: d), extra: Risk.dialogWords) {
            return "the dialog it answers speaks of “\(w)”"
        }
        return nil
    }

    func risk(ofPressing entry: RefTable.Entry) -> String? {
        risk(ofPressing: entry.ax, role: entry.role, label: entry.label)
    }

    /// The menu command a shortcut stands for in this app right now.
    func command(for c: Synth.Combo, in t: Target) -> String? {
        guard c.text == nil, !c.key.isEmpty, let bar = AX.element(t.appEl, kAXMenuBarAttribute) else { return nil }
        var want = 0
        if c.flags.contains(.maskShift) { want |= 1 }
        if c.flags.contains(.maskAlternate) { want |= 2 }
        if c.flags.contains(.maskControl) { want |= 4 }
        if !c.flags.contains(.maskCommand) { want |= 8 }
        let deadline = Date().addingTimeInterval(0.5)
        var seen = 0
        func search(_ items: [AXUIElement], _ depth: Int) -> String? {
            for item in items {
                seen += 1
                if seen > 1500 || Date() > deadline { return nil }
                let v = AX.many(item, [kAXTitleAttribute, "AXMenuItemCmdChar", "AXMenuItemCmdModifiers", "AXMenuItemCmdVirtualKey", kAXChildrenAttribute])
                let ch = ((v[1] as? String) ?? "").lowercased()
                let mods = ((v[2] as? Int) ?? 0) & 15
                if mods == want {
                    if !ch.isEmpty, ch == c.key { return (v[0] as? String) ?? "" }
                    if ch.isEmpty, let vk = v[3] as? Int, c.key.count > 1, vk == Int(c.code) { return (v[0] as? String) ?? "" }
                }
                if depth < 3, let sub = AX.elements(v[4]).first {
                    if let hit = search(AX.elements(AX.attr(sub, kAXChildrenAttribute)), depth + 1) { return hit }
                }
            }
            return nil
        }
        return search(AX.elements(AX.attr(bar, kAXChildrenAttribute)), 0)
    }

    /// Why a Return sent here needs the person's yes: it presses a button that
    /// can't be taken back, or it sends what is in the box.
    func returnRisk(_ t: Target, _ win: AXUIElement?, _ focused: AXUIElement?) -> String? {
        let fv = focused.map { AX.many($0, [kAXRoleAttribute, kAXSubroleAttribute]) }
        let role = (fv?[0] as? String) ?? ""
        let sub = (fv?[1] as? String) ?? ""
        let web = focused.map(isInWeb) ?? false
        // In a native text view Return is a new line.
        let newLine = role == "AXTextArea" && !web && !Risk.chatApps.contains(t.app.bundleIdentifier ?? "")
        if !newLine, let win, let b = AX.element(win, kAXDefaultButtonAttribute) ?? focused.flatMap({ dialog(around: $0) }).flatMap({ AX.element($0, kAXDefaultButtonAttribute) }) {
            let label = AX.string(b, kAXTitleAttribute) ?? ""
            if let why = risk(ofPressing: b, role: "AXButton", label: label) { return "Return presses \(desc(b)), and " + why }
        }
        guard ElementWalker.texty.contains(role), sub != "AXSearchField", !newLine else { return nil }
        if Risk.chatApps.contains(t.app.bundleIdentifier ?? "") { return "Return sends what is in the box in \(t.name)" }
        guard let win, let w = try? walkWindow(win, detail: false, assign: false) else { return nil }
        if let send = w.elements.first(where: { $0.kind == .control && $0.enabled && ["AXButton", "AXLink"].contains($0.role) && Risk.sends($0.label) }) {
            return "Return in that box may do what \(ElementWalker.word(send)) “\(ElementWalker.cut(send.label, 40))” does"
        }
        return nil
    }

    /// Why sending these keys needs the person's yes.
    func risk(ofKeys combos: [Synth.Combo], _ t: Target, _ win: AXUIElement?, _ focused: AXUIElement?) -> String? {
        let role = focused.flatMap { AX.string($0, kAXRoleAttribute) } ?? ""
        for c in combos where c.text == nil {
            let shortcut = !c.flags.isDisjoint(with: [.maskCommand, .maskControl])
            let isReturn = c.key == "return" || c.key == "enter"
            if shortcut {
                if let title = command(for: c, in: t), !title.isEmpty {
                    if let w = Risk.hit(title) { return "\(c.words) is “\(title)” in \(t.name) (“\(w)”)" }
                    continue
                }
                if c.flags.contains(.maskCommand), ["delete", "backspace", "forwarddelete"].contains(c.key) {
                    return "\(c.words) deletes in most apps"
                }
                if c.flags.contains(.maskCommand), isReturn, ElementWalker.texty.contains(role) {
                    return "\(c.words) sends what is in the box in most apps"
                }
            } else if isReturn {
                if let why = returnRisk(t, win, focused) { return why }
            } else if c.key == "space", let focused, ["AXButton", "AXCheckBox", "AXMenuButton", "AXLink"].contains(role) {
                if let why = risk(ofPressing: focused, role: role, label: "") { return "Space presses \(desc(focused)), and " + why }
            }
        }
        return nil
    }
}
