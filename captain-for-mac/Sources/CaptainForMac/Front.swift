import AppKit
import ApplicationServices
import Foundation

// The window an agent works in comes to the front, so the person sees what is
// being done (Settings › Hands, on unless they turn it off). Off: an agent
// works windows where they are, behind others or not, and an app comes forward
// only for a click with the pointer.
//
// Coming to the front takes the keyboard along: what the person types next
// would land in the agent's window. So it never happens in the middle of
// their typing or while they hold a mouse button: a step waits a moment for a
// pause, and when there is none the window stays where it is and the next
// step tries again.

extension HandsSession {
    /// The person has typed within this time: they are typing.
    static let typingFor = 1.2
    /// How long a step waits for a pause in it.
    static let waitForPause = 1.5

    /// Is the person typing, or holding a mouse button, right now? (Counted at the keyboard
    /// and the mouse themselves: what an agent types doesn't count.)
    static func personIsBusy() -> Bool {
        CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: .keyDown) < typingFor || NSEvent.pressedMouseButtons != 0
    }

    /// Does *win* lie in front already? A sheet or a popover of it that has the focus counts: raising
    /// the window under it could close it.
    private func liesInFront(_ t: Target, _ win: AXUIElement?) -> Bool {
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid, !t.app.isHidden, !minimized(win) else { return false }
        guard let win, let focused = AX.element(t.appEl, kAXFocusedWindowAttribute) else { return true }
        return CFEqual(focused, win) || (AX.string(focused, kAXRoleAttribute) ?? "") != "AXWindow"
    }

    /// Bring the window a step works in to the front, when the person wants that. True: it was brought there now.
    @discardableResult
    func bringForward(_ t: Target, _ win: AXUIElement?) async -> Bool {
        // A drag and a drop arrange their two windows themselves (Drag.swift).
        guard gate.store.front, !arranging, !gate.paused, !liesInFront(t, win) else { return false }
        // Not into the person's typing, and not under another agent's pointer on its way to a click.
        let until = Date().addingTimeInterval(Self.waitForPause)
        while personBusy() || AgentPointer.shared.showing {
            guard Date() < until else { return false }
            await HandsCLI.nap(0.1)
        }
        // The wait may have ended in a stop, or in the person taking the window.
        guard (try? gate.general()) != nil, !gate.paused, !(dropped?() ?? false) else { return false }
        if t.app.isHidden {
            t.app.unhide()
            _ = await poll(1.0) { !t.app.isHidden }
        }
        if let win, minimized(win) {
            AXUIElementSetAttributeValue(win, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
            _ = await poll(1.2) { !self.minimized(win) }
            await HandsCLI.nap(0.3)
        }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != t.pid {
            AXUIElementSetAttributeValue(t.appEl, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            t.app.activate()
            _ = await poll(1.0) { NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid }
        }
        // A window that has closed is left where its app put it: many apps only put a closed window away,
        // and raising it would bring it back on screen.
        if let win, !closed(t, win) { AXUIElementPerformAction(win, kAXRaiseAction as CFString) }
        await HandsCLI.nap(0.1)
        return NSWorkspace.shared.frontmostApplication?.processIdentifier == t.pid
    }

    /// No window of the app any more, and nowhere on screen. (An app can leave a window out of its list for
    /// a moment, and a sheet is never in it: what is on screen hasn't closed.)
    func closed(_ t: Target, _ win: AXUIElement) -> Bool {
        if windows(t).contains(where: { CFEqual($0, win) }) { return false }
        guard let frame = AX.frame(win) else { return true }
        return HandsOverlay.windowID(pid: t.pid, frame: frame) == nil
    }
}
