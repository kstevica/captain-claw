import AppKit
import Carbon.HIToolbox
import CoreGraphics

// Keys and clicks the app makes itself. Keys go to one app only (whatever
// is in front keeps the person's keyboard); a click needs the real pointer.
// Every event carries a mark, so the app can tell its own input from the
// person's.

enum Synth {
    /// "CAPT": on every event made here.
    static let mark: Int64 = 0x4341_5054
    private static let source = CGEventSource(stateID: .hidSystemState)

    static let named: [String: CGKeyCode] = [
        "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51, "esc": 53, "escape": 53,
        "left": 123, "right": 124, "down": 125, "up": 126, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
        "forwarddelete": 117, "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
        "f9": 101, "f10": 109, "f11": 103, "f12": 111,
    ]
    private static let ansi: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13,
        "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25,
        "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38,
        "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "`": 50,
    ]

    /// Which key makes which character on the keyboard layout in use (a
    /// shortcut is the key, not the letter: Z and Y trade places on some).
    static let layout: [String: CGKeyCode] = {
        var out = keys(shift: false)
        for (k, v) in ansi where out[k] == nil { out[k] = v }
        return out
    }()

    /// The characters that need ⇧ on this layout ("+", "?", "!"…).
    static let shifted: [String: CGKeyCode] = keys(shift: true)

    private static func keys(shift: Bool) -> [String: CGKeyCode] {
        var out: [String: CGKeyCode] = [:]
        guard let src = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let ptr = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData) else { return out }
        let data = Unmanaged<CFData>.fromOpaque(ptr).takeUnretainedValue() as Data
        data.withUnsafeBytes { raw in
            guard let kb = raw.bindMemory(to: UCKeyboardLayout.self).baseAddress else { return }
            for code in 0..<52 {
                var dead: UInt32 = 0
                var len = 0
                var chars = [UniChar](repeating: 0, count: 4)
                let st = UCKeyTranslate(kb, UInt16(code), UInt16(kUCKeyActionDisplay), shift ? UInt32(shiftKey >> 8) & 0xFF : 0,
                                        UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysBit), &dead, 4, &len, &chars)
                if st == noErr, len == 1 {
                    let s = String(utf16CodeUnits: chars, count: 1)
                    let key = shift ? s : s.lowercased()
                    if out[key] == nil { out[key] = CGKeyCode(code) }
                }
            }
        }
        return out
    }

    struct Combo {
        var code: CGKeyCode
        var flags: CGEventFlags
        /// A plain character (no ⌘ or ⌃): it would be typed into a field.
        var printable: Bool
        var words: String
        /// A character on its own: sent as that character, whatever key makes it.
        var text: String? = nil
        /// The key by name ("return", "s"), without its modifiers.
        var key = ""
        /// It has a key of its own on this keyboard. A character that has none ("é" on a US layout) can only be
        /// typed as text: nothing that reads which key is down (a game) sees it, and it can't be held.
        var keyed = true
    }

    /// How long a key that is tapped stays down, in seconds: a quick finger's press. Down and up with no time
    /// between them is a key that was never down to anything that reads the keyboard once a frame.
    static let tapFor = 0.045

    /// "cmd+shift+s", "return", "pagedown", "a".
    static func parse(_ combo: String) -> Combo? {
        // A character on its own ("+", "A", "é") is typed as it is. It goes out as the key that makes it, where
        // this keyboard has one: sent as text alone it carried the code of another key (the first one, A), and a
        // game that goes by the key took a D for an A.
        if combo.count == 1, named[combo.lowercased()] == nil {
            if combo == combo.lowercased(), let code = layout[combo] {
                return Combo(code: code, flags: [], printable: true, words: combo, text: combo, key: combo)
            }
            if let code = shifted[combo] {
                return Combo(code: code, flags: .maskShift, printable: true, words: combo, text: combo, key: combo.lowercased())
            }
            return Combo(code: 0, flags: [], printable: true, words: combo, text: combo, keyed: false)
        }
        var parts = combo.lowercased().split(separator: "+", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        // "cmd++": the last key is the plus itself.
        if combo.hasSuffix("++"), parts.count >= 3 { parts = Array(parts.dropLast(2)) + ["+"] }
        guard let key = parts.last, !key.isEmpty else { return nil }
        var flags: CGEventFlags = []
        var words: [String] = []
        for m in parts.dropLast() {
            switch m {
            case "cmd", "command", "⌘": flags.insert(.maskCommand); words.append("⌘")
            case "shift", "⇧": flags.insert(.maskShift); words.append("⇧")
            case "opt", "option", "alt", "⌥": flags.insert(.maskAlternate); words.append("⌥")
            case "ctrl", "control", "⌃": flags.insert(.maskControl); words.append("⌃")
            case "fn": flags.insert(.maskSecondaryFn)
            default: return nil
            }
        }
        let name = words.joined() + (key.count == 1 ? key.uppercased() : key)
        if let code = named[key] {
            return Combo(code: code, flags: flags, printable: key == "space" && flags.isDisjoint(with: [.maskCommand, .maskControl]),
                         words: name, key: key)
        }
        guard key.count == 1 else { return nil }
        if let code = layout[key] {
            return Combo(code: code, flags: flags, printable: flags.isDisjoint(with: [.maskCommand, .maskControl]), words: name, key: key)
        }
        guard let code = shifted[key] else { return nil }
        return Combo(code: code, flags: flags.union(.maskShift), printable: flags.isDisjoint(with: [.maskCommand, .maskControl]), words: name, key: key)
    }

    /// ⌘ and one key, as this app's own (marked): one half of the press.
    static func commandEvent(_ code: CGKeyCode, down: Bool) -> CGEvent? {
        guard let e = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down) else { return nil }
        e.flags = .maskCommand
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        return e
    }

    /// ⌘ and one key to the app in front, for what Captain does there itself (⌘C to read the person's
    /// selection, ⌘V to paste an answer back). Without the mark the watch for the person's own input
    /// took it for their typing and paused an agent that had that window.
    static func command(_ code: CGKeyCode) {
        for down in [true, false] { commandEvent(code, down: down)?.post(tap: .cghidEventTap) }
    }

    /// One half of a key press, as this app's own (marked). A character goes with its text as well as its key:
    /// a field takes the text, whatever the key; what reads keys takes the key.
    static func event(_ combo: Combo, down: Bool) -> CGEvent? {
        guard let e = CGEvent(keyboardEventSource: source, virtualKey: combo.code, keyDown: down) else { return nil }
        e.flags = combo.flags      // (a modifier the person holds must not turn a letter into a shortcut)
        if let text = combo.text {
            var units = Array(text.utf16)
            e.keyboardSetUnicodeString(stringLength: units.count, unicodeString: &units)
        }
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        return e
    }

    /// A key pressed and let go at once, to one app.
    static func key(_ combo: Combo, to pid: pid_t) {
        if let text = combo.text, !combo.keyed {
            type(text, to: pid)
            return
        }
        for down in [true, false] { event(combo, down: down)?.postToPid(pid) }
    }

    /// How a key is made, checked without sending one.
    static func keyChecks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func code(_ e: CGEvent?) -> Int { Int(e?.getIntegerValueField(.keyboardEventKeycode) ?? -1) }
        func text(_ e: CGEvent?) -> String {
            var n = 0
            var units = [UniChar](repeating: 0, count: 8)
            e?.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &n, unicodeString: &units)
            return String(utf16CodeUnits: units, count: n)
        }
        let d = parse("d"), a = parse("a")
        add("a letter on its own goes out as its own key", d?.keyed == true && d?.code == layout["d"] && d?.code != a?.code && d?.text == "d",
            note: "\(String(describing: d?.code)) \(String(describing: a?.code))")
        let ev = d.flatMap { event($0, down: true) }
        add("…and its event carries that key and the letter", code(ev) == Int(layout["d"] ?? 999) && text(ev) == "d"
            && ev?.getIntegerValueField(.eventSourceUserData) == mark, note: "\(code(ev)) “\(text(ev))”")
        let up = parse("D")
        add("a capital is the same key with ⇧", up?.keyed == true && up?.code == d?.code && up?.flags.contains(.maskShift) == true && up?.text == "D")
        let plus = parse("+")
        add("a character that needs ⇧ on this keyboard goes with it",
            plus?.keyed == false || layout["+"] != nil || plus?.flags.contains(.maskShift) == true, note: "\(String(describing: plus?.code))")
        let none = parse("\u{4E2D}")
        add("a character no key makes is still typed as text, and is not a key to hold", none?.keyed == false && none?.text == "\u{4E2D}")
        let right = parse("right")
        add("a named key is a key, with no text of its own", right?.keyed == true && right?.text == nil && right?.code == 124)
        add("a tap lasts as long as a quick finger's press", tapFor >= 0.03 && tapFor <= 0.08)
        add("a line of text is typed a key at a time, a quick typist's pace", perTick(1) == 1 && perTick(120) == 1 && keyEvery >= 0.005 && keyEvery <= 0.02,
            note: "\(Int(keyEvery * 1000)) ms a key")
        let long = 9000
        let took = Double(long) / Double(perTick(long)) * keyEvery
        add("a long text is sped up: it never takes longer than a few seconds", perTick(long) > 1 && took <= typingAtMost + keyEvery,
            note: "\(long) characters, \(perTick(long)) between waits, \(String(format: "%.1f", took)) s")
        return out
    }

    /// One character as a key press to one app. A line break is Return, a tab is Tab.
    private static func send(_ ch: Character, to pid: pid_t) {
        if ch == "\n" || ch == "\r\n" {
            key(Combo(code: 36, flags: [], printable: true, words: "return", key: "return"), to: pid)
        } else if ch == "\t" {
            key(Combo(code: 48, flags: [], printable: true, words: "tab", key: "tab"), to: pid)
        } else {
            var units = Array(String(ch).utf16)
            for down in [true, false] {
                guard let e = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down) else { continue }
                e.flags = []      // a modifier the person holds must not turn a letter into a shortcut
                e.keyboardSetUnicodeString(stringLength: units.count, unicodeString: &units)
                e.setIntegerValueField(.eventSourceUserData, value: mark)
                e.postToPid(pid)
            }
        }
    }

    /// A character or two as key presses, at once (a key that has no key of its own). Text goes with `typePaced`.
    static func type(_ text: String, to pid: pid_t) {
        for ch in text { send(ch, to: pid) }
    }

    /// Text goes out as a quick typist's keys, one every few milliseconds, never all at once: what answers each
    /// key (a list of completions, a check of the line, a field that reformats) has done so before the next
    /// arrives, so a Return or a space isn't taken by something that was still opening. A long text is sped up
    /// so that it never takes longer than `typingAtMost`.
    static let keyEvery = 0.008
    /// After a line break: the app does the most then.
    static let lineBreath = 0.04
    static let typingAtMost = 6.0

    /// How many characters go out between two waits of `keyEvery`, for a text that long.
    static func perTick(_ count: Int) -> Int {
        max(1, Int((Double(count) * keyEvery / typingAtMost).rounded(.up)))
    }

    /// Text as key presses to one app, paced. *goOn* is asked between keys (a stop, the person's own hand):
    /// when it says no, the rest isn't typed. Answers how many characters went out.
    @MainActor
    @discardableResult
    static func typePaced(_ text: String, to pid: pid_t, goOn: () -> Bool = { true }) async -> Int {
        let per = perTick(text.count)
        var n = 0
        for ch in text {
            if n > 0, n % per == 0 {
                guard goOn(), !Task.isCancelled else { return n }
                try? await Task.sleep(nanoseconds: UInt64(keyEvery * 1_000_000_000))
            }
            send(ch, to: pid)
            n += 1
            if per == 1, ch.isNewline { try? await Task.sleep(nanoseconds: UInt64(lineBreath * 1_000_000_000)) }
        }
        return n
    }

    /// A real click (the pointer moves there). The caller checks what's at
    /// that point first and puts the pointer back after.
    /// *times* 2 is a double-click: the second press says it is the second (that is what selects a word).
    static func click(at pt: CGPoint, times: Int = 1) {
        for n in 1...max(1, min(times, 3)) {
            for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                guard let e = CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: pt, mouseButton: .left) else { continue }
                e.setIntegerValueField(.mouseEventClickState, value: Int64(n))
                e.setIntegerValueField(.eventSourceUserData, value: mark)
                e.post(tap: .cghidEventTap)
                usleep(30_000)
            }
        }
    }

    /// The pointer is put at *pt* (no button). Marked as this app's own, like its clicks.
    static func move(to pt: CGPoint) {
        guard let e = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) else { return }
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        e.post(tap: .cghidEventTap)
    }

    /// One event of the left button at *pt*: down, dragged (with how far it moved), up. A drag is made of these.
    static func mouse(_ type: CGEventType, at pt: CGPoint, delta: CGPoint = .zero) {
        guard let e = CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: pt, mouseButton: .left) else { return }
        e.setIntegerValueField(.mouseEventClickState, value: 1)
        if delta != .zero {
            e.setIntegerValueField(.mouseEventDeltaX, value: Int64(delta.x.rounded()))
            e.setIntegerValueField(.mouseEventDeltaY, value: Int64(delta.y.rounded()))
        }
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        e.post(tap: .cghidEventTap)
    }

    /// One turn of the wheel where the pointer is (*pt*): *dy* notches up (down when less than 0), *dx* to the
    /// left. *flags*: the keys held with it (⌘ with the wheel is how many apps zoom). Marked as this app's own.
    static func wheel(dy: Int32, dx: Int32 = 0, flags: CGEventFlags = [], at pt: CGPoint) {
        guard let e = CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 2, wheel1: dy, wheel2: dx, wheel3: 0) else { return }
        e.location = pt
        // Always said, also when none: left to itself the event takes the keys held at that moment, and a wheel
        // turned with ⌘ held is another thing altogether (a zoom, in many apps). The caller has seen that the
        // person holds none (`held`), and lets go of the ones it sent (`letGo`).
        e.flags = flags
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        e.post(tap: .cghidEventTap)
    }

    /// The keys beside the letters that the Mac counts as held right now: by the person, or left behind.
    static var held: CGEventFlags {
        CGEventSource.flagsState(.hidSystemState).intersection([.maskCommand, .maskControl, .maskAlternate, .maskShift])
    }

    /// The keys a wheel was turned with are let go. An event sent with a key in its flags leaves that key held
    /// as far as the Mac knows (every click and key after it would count as made with it) until its release is
    /// sent too: the wheel alone never says so.
    static func letGo(_ flags: CGEventFlags) {
        let keys: [(flag: CGEventFlags, code: CGKeyCode)] = [(.maskCommand, 55), (.maskControl, 59), (.maskAlternate, 58), (.maskShift, 56)]
        for key in keys where flags.contains(key.flag) {
            guard let e = CGEvent(keyboardEventSource: source, virtualKey: key.code, keyDown: false) else { continue }
            e.type = .flagsChanged
            e.flags = []
            e.setIntegerValueField(.eventSourceUserData, value: mark)
            e.post(tap: .cghidEventTap)
        }
    }

    /// A moment of a pinch on a trackpad where the pointer is: *by* is how much bigger what is shown gets (0.05 =
    /// a twentieth; less than 0: smaller). *phase*: 1 it begins, 2 it goes on, 4 it ends. There is no public
    /// way to make one: this is the event a trackpad's own pinch arrives as (a gesture, of the zoom kind).
    static func pinch(_ by: Double, phase: Int64, at pt: CGPoint) {
        guard let e = CGEvent(source: source), let gesture = CGEventType(rawValue: 29),
              let kind = CGEventField(rawValue: 110), let amount = CGEventField(rawValue: 113), let stage = CGEventField(rawValue: 132) else { return }
        e.type = gesture
        e.location = pt
        e.flags = []                        // as with the wheel: none of the keys held at that moment
        e.setIntegerValueField(kind, value: 8)
        e.setDoubleValueField(amount, value: by)
        e.setIntegerValueField(stage, value: phase)
        e.setIntegerValueField(.eventSourceUserData, value: mark)
        e.post(tap: .cghidEventTap)
    }

    static var pointer: CGPoint? { CGEvent(source: nil)?.location }
}
