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
    }

    /// "cmd+shift+s", "return", "pagedown", "a".
    static func parse(_ combo: String) -> Combo? {
        // A character on its own ("+", "A", "é") is typed as it is.
        if combo.count == 1, named[combo.lowercased()] == nil {
            return Combo(code: 0, flags: [], printable: true, words: combo, text: combo)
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

    static func key(_ combo: Combo, to pid: pid_t) {
        if let text = combo.text {
            type(text, to: pid)
            return
        }
        for down in [true, false] {
            guard let e = CGEvent(keyboardEventSource: source, virtualKey: combo.code, keyDown: down) else { continue }
            e.flags = combo.flags
            e.setIntegerValueField(.eventSourceUserData, value: mark)
            e.postToPid(pid)
        }
    }

    /// Text as key presses to one app. A line break is Return, a tab is Tab.
    static func type(_ text: String, to pid: pid_t) {
        var n = 0
        for ch in text {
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
            n += 1
            // An app reads its keys one run-loop turn at a time; a long text must not outrun it.
            if n % 24 == 0 { usleep(3000) }
        }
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

    static var pointer: CGPoint? { CGEvent(source: nil)?.location }
}
