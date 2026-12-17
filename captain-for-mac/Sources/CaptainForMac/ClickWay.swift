import AppKit
import ApplicationServices

// Before a real click: does it reach what was meant?
//
// The screen says what is at a point (which app, and the app says which of
// its controls). Most apps answer with the very control the outline listed.
// Some don't: a strip of tabs an app draws itself is listed tab by tab, while
// "what is at this point?" is answered with the strip, or with a fresh stand-in
// for the tab. Nothing is in the way there, so that isn't a reason to refuse.
// What is a reason: another app's window, another window of the same app, a
// sheet, another control. Then the answer names it, so the agent can act on it.

extension HandsSession {
    /// The same thing under another reference: the same kind, in the same box.
    static func twins(_ a: AXUIElement, _ b: AXUIElement) -> Bool {
        if CFEqual(a, b) { return true }
        guard let fa = AX.frame(a), let fb = AX.frame(b), AX.string(a, kAXRoleAttribute) == AX.string(b, kAXRoleAttribute) else { return false }
        return abs(fa.minX - fb.minX) < 2 && abs(fa.minY - fb.minY) < 2 && abs(fa.width - fb.width) < 2 && abs(fa.height - fb.height) < 2
    }

    private static func name(_ el: AXUIElement) -> String {
        AX.string(el, kAXTitleAttribute).flatMap { $0.isEmpty ? nil : $0 } ?? AX.string(el, kAXDescriptionAttribute) ?? ""
    }

    /// Is *el* part of a web page? A page says exactly what is at a point, so its word is taken as it is.
    private func inPage(_ el: AXUIElement) -> Bool {
        var cur: AXUIElement? = el
        var hops = 0
        while let c = cur, hops < 80 {
            let role = AX.string(c, kAXRoleAttribute) ?? ""
            if role == "AXWebArea" { return true }
            if role == "AXWindow" || role == "AXApplication" { return false }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        return false
    }

    /// The app's answer for that place is *hit*; *target* was meant. Is the way to it clear all the same?
    func reaches(_ hit: AXUIElement, _ target: AXUIElement, at pt: CGPoint, _ win: AXUIElement?) -> Bool {
        if isSame(hit, target) { return true }
        if inPage(target) || inPage(hit) { return false }
        if layered(hit) != layered(target) { return false }
        // A note that shows up under a resting pointer takes no clicks.
        if AX.string(hit, kAXRoleAttribute) == "AXHelpTag" { return true }
        if let win, let own = windowOf(hit), !Self.twins(own, win) { return false }
        // What the target sits in: the app just doesn't say it any finer.
        var cur = AX.element(target, kAXParentAttribute)
        var hops = 0
        while let c = cur, hops < 40 {
            if Self.twins(c, hit) { return true }
            cur = AX.element(c, kAXParentAttribute)
            hops += 1
        }
        // The control itself, with a box that differs a little.
        let called = Self.name(target)
        if !called.isEmpty, Self.name(hit) == called, AX.string(hit, kAXRoleAttribute) == AX.string(target, kAXRoleAttribute),
           AX.frame(hit)?.contains(pt) == true { return true }
        // Anything else that can be clicked is in the way; a mere area of the same window isn't.
        return !ElementWalker.controls.contains(AX.string(hit, kAXRoleAttribute) ?? "")
    }

    /// What is in the way of a click at *pt*, in words; nil when the way is clear.
    /// *ok* judges the app's own element at that point.
    func inTheWay(at pt: CGPoint, _ t: Target, _ win: AXUIElement?, _ ok: @MainActor (AXUIElement) -> Bool) -> String? {
        func at(_ root: AXUIElement) -> AXUIElement? {
            var el: AXUIElement?
            return AXUIElementCopyElementAtPosition(root, Float(pt.x), Float(pt.y), &el) == .success ? el : nil
        }
        var hit = at(AXUIElementCreateSystemWide())
        if hit == nil || AX.pid(hit!) != t.pid {
            // Part of an app's window can belong to a helper of its own, and some apps name nothing at all there:
            // whose window is on top is then asked of the system.
            guard let win, let f = AX.frame(win), HandsOverlay.isTop(pt, pid: t.pid, frame: f), hit.map({ AX.pid($0) != getpid() }) ?? true else {
                guard let hit else { return "something that has no name" }
                let who = NSRunningApplication(processIdentifier: AX.pid(hit))?.localizedName ?? "another app"
                return "a window of \(who)"
            }
            hit = at(t.appEl)
            guard let own = hit, AX.pid(own) == t.pid else { return nil }
        }
        guard let hit else { return nil }
        if ok(hit) { return nil }
        if layered(hit) { return "a sheet or a panel of \(t.name)" }
        if let win, let own = windowOf(hit), !Self.twins(own, win) { return "another window of \(t.name)" }
        return desc(hit)
    }

    /// This app's own panel and label float over the window being worked; a click meant for what is under them goes
    /// through. Returns what puts them back. A question waiting for the person is never let through.
    static func letThrough(at pt: CGPoint) async -> () -> Void {
        guard let top = NSScreen.screens.first?.frame.height else { return {} }
        let p = NSPoint(x: pt.x, y: top - pt.y)
        let mine = NSApp.windows.filter {
            $0 is NSPanel && $0.isVisible && !$0.ignoresMouseEvents && $0.level.rawValue < NSWindow.Level.statusBar.rawValue && $0.frame.contains(p)
        }
        guard !mine.isEmpty else { return {} }
        mine.forEach { $0.ignoresMouseEvents = true }
        await HandsCLI.nap(0.08)
        return { mine.forEach { $0.ignoresMouseEvents = false } }
    }
}
