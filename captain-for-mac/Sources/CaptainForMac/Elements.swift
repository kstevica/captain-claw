import AppKit
import ApplicationServices
import Foundation

// A window as an outline of things an agent can point at: each control with
// a short ref ("e12"), its role, label, value and state, what's on screen
// first. Hands plan H0: this is the measuring version (the probe prints it
// and counts what it found); the acts that use the refs come next.

struct Element {
    enum Kind { case control, container, text }

    var kind: Kind
    var ref = ""                 // controls only
    var role = ""
    var subrole = ""
    var label = ""
    var labelFrom = ""           // "own" | "title-element" | "contents" | "placeholder" | "help" | "kind" | ""
    var value = ""
    var frame: CGRect?
    var depth = 0                // in the outline, not in the app's own tree
    var enabled = true
    var focused = false
    var selected = false
    var secure = false
    var actions: [String] = []   // with detail only
    var settable: Bool?          // with detail only: its value can be set
    var note = ""                // "42 rows, 9 on screen"
    var ax: AXUIElement
}

final class ElementWalker {
    /// Things a person acts on.
    static let controls: Set<String> = [
        "AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXTextField", "AXTextArea",
        "AXComboBox", "AXSearchField", "AXSlider", "AXLink", "AXRow", "AXDisclosureTriangle", "AXIncrementor",
        "AXColorWell", "AXMenuItem", "AXMenuBarItem", "AXDateField", "AXTimeField", "AXStepper", "AXSwitch",
        "AXToggle", "AXTab",
    ]
    /// Controls whose own text is their label: what's inside them isn't listed again.
    static let leaves: Set<String> = [
        "AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXLink", "AXDisclosureTriangle",
        "AXMenuItem", "AXMenuBarItem", "AXSwitch", "AXToggle", "AXTab", "AXComboBox",
    ]
    static let texty: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"]
    /// The window's own buttons say what they are by their kind alone.
    static let windowButtons = ["AXCloseButton": "Close", "AXMinimizeButton": "Minimize", "AXZoomButton": "Zoom",
                                "AXFullScreenButton": "Full screen", "AXToolbarButton": "Toolbar"]
    /// Shown in the outline as a place things sit in (a plain group only when it has a name).
    static let containers: Set<String> = [
        "AXSheet", "AXToolbar", "AXTabGroup", "AXTable", "AXOutline", "AXList", "AXWebArea", "AXBrowser", "AXGrid",
        "AXDrawer", "AXPopover", "AXMenu",
    ]
    static let named: Set<String> = ["AXGroup", "AXScrollArea", "AXRadioGroup", "AXSplitGroup", "AXLayoutArea"]
    static let rowed: Set<String> = ["AXTable", "AXOutline", "AXList", "AXBrowser", "AXGrid"]
    static let skip: Set<String> = [
        "AXScrollBar", "AXValueIndicator", "AXSplitter", "AXGrowArea", "AXBusyIndicator", "AXProgressIndicator",
        "AXRuler", "AXRulerMarker", "AXMenuBar", "AXColumn",
    ]
    private static let names = [
        kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute,
        kAXChildrenAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXEnabledAttribute, kAXFocusedAttribute,
        kAXSelectedAttribute, kAXPlaceholderValueAttribute, kAXHelpAttribute, kAXTitleUIElementAttribute,
    ]

    let viewport: CGRect
    /// The extra questions per control: which actions it takes, whether its value can be set.
    let detail: Bool
    private(set) var elements: [Element] = []
    private(set) var nodes = 0
    private(set) var deferred = 0          // off-screen parts left for later (find reads them)
    private(set) var hitDeadline = false
    private(set) var webAreas = 0
    private(set) var otherPressable = 0    // groups, pictures and texts that take a press (sampled)
    private(set) var otherSampled = 0
    private(set) var tables: [(total: Int, shown: Int)] = []
    private var nextRef = 1
    private let deadline: Date
    private let maxNodes: Int
    private let maxElements = 2500
    private let sampleOthers = 150

    init(viewport: CGRect, detail: Bool = false, budget: TimeInterval = 1.5, maxNodes: Int = 7000) {
        self.viewport = viewport
        self.detail = detail
        self.maxNodes = maxNodes
        deadline = Date().addingTimeInterval(budget)
    }

    private var spent: Bool {
        if nodes >= maxNodes || elements.count >= maxElements { return true }
        if Date() >= deadline { hitDeadline = true; return true }
        return false
    }

    /// *sink*: the control above that takes the texts inside it as its label.
    func walk(_ el: AXUIElement, depth: Int = 0, sink: Int? = nil, sinkIsLeaf: Bool = false, axDepth: Int = 0) {
        guard axDepth < 120, !spent else { return }
        nodes += 1
        let v = AX.many(el, Self.names)
        let role = (v[0] as? String) ?? ""
        if Self.skip.contains(role) { return }
        var frame: CGRect? = nil
        if let p = AX.point(v[6]), let s = AX.size(v[7]) { frame = CGRect(origin: p, size: s) }
        // A part of the window that isn't on screen: not now.
        if axDepth > 0, let f = frame, f.width > 1, f.height > 1, !f.intersects(viewport.insetBy(dx: -2, dy: -2)) {
            deferred += 1
            return
        }
        let subrole = (v[1] as? String) ?? ""
        let secure = subrole == "AXSecureTextField"
        let title = clean(AX.text(v[2]))
        let desc = clean(AX.text(v[3]))
        let rawValue = secure ? "" : valueText(v[4])
        var children = AX.elements(v[5])

        // Text: into the control it sits in, else a line of its own.
        if role == "AXStaticText" {
            let t = clean(rawValue.isEmpty ? (title.isEmpty ? desc : title) : rawValue)
            guard !t.isEmpty else { return }
            if let sink {
                if elements[sink].labelFrom.isEmpty || elements[sink].labelFrom == "contents" {
                    let have = elements[sink].label
                    if have.count < 240 && !have.contains(t) {
                        elements[sink].label = have.isEmpty ? t : have + " — " + t
                        elements[sink].labelFrom = "contents"
                    }
                }
                if sinkIsLeaf { return }
                if elements[sink].role == "AXRow" { return }
            }
            var e = Element(kind: .text, ax: el)
            e.role = role
            e.label = t
            e.frame = frame
            e.depth = depth
            elements.append(e)
            samplePress(el)
            return
        }
        if role == "AXImage" {
            if let sink, elements[sink].label.isEmpty, !(title + desc).isEmpty {
                elements[sink].label = title.isEmpty ? desc : title
                elements[sink].labelFrom = "contents"
            }
            samplePress(el)
            return
        }
        if role == "AXWebArea" { webAreas += 1 }

        let isControl = Self.controls.contains(role)
        let isContainer = Self.containers.contains(role) || role == "AXWindow"
            || (Self.named.contains(role) && !(title + desc).isEmpty)
        var mine: Int? = nil
        if isControl || isContainer {
            var e = Element(kind: isControl ? .control : .container, ax: el)
            e.role = role
            e.subrole = subrole
            e.frame = frame
            e.depth = depth
            e.secure = secure
            e.enabled = (v[8] as? Bool) ?? true
            e.focused = (v[9] as? Bool) ?? false
            e.selected = (v[10] as? Bool) ?? false
            if !title.isEmpty {
                e.label = title; e.labelFrom = "own"
            } else if !desc.isEmpty {
                e.label = desc; e.labelFrom = "own"
            } else if isControl, let t = v[13], CFGetTypeID(t) == AXUIElementGetTypeID() {
                let te = t as! AXUIElement
                let s = clean(AX.string(te, kAXValueAttribute) ?? AX.string(te, kAXTitleAttribute))
                if !s.isEmpty { e.label = s; e.labelFrom = "title-element" }
            }
            if e.label.isEmpty, role == "AXButton", let name = Self.windowButtons[subrole] {
                e.label = name; e.labelFrom = "kind"
            }
            if e.label.isEmpty, isControl {
                let ph = clean(AX.text(v[11]))
                let help = clean(AX.text(v[12]))
                if !ph.isEmpty { e.label = ph; e.labelFrom = "placeholder" } else if !help.isEmpty { e.label = help; e.labelFrom = "help" }
            }
            if isControl {
                if Self.texty.contains(role) || role == "AXSlider" || role == "AXPopUpButton" || role == "AXCheckBox"
                    || role == "AXRadioButton" || role == "AXSwitch" || role == "AXToggle" {
                    e.value = rawValue
                }
                e.ref = "e\(nextRef)"
                nextRef += 1
                if detail {
                    e.actions = Self.actionNames(el)
                    if Self.texty.contains(role) || role == "AXSlider" {
                        e.settable = Self.isSettable(el, kAXValueAttribute)
                    }
                }
            }
            elements.append(e)
            mine = elements.count - 1
        } else if role == "AXGroup" || role == "AXGenericElement" || role == "AXUnknown" || role == "AXCell" {
            if sink == nil { samplePress(el) }
        }

        // A long list: the rows on screen, and how many there are in all.
        if Self.rowed.contains(role) {
            let extra = AX.many(el, [kAXVisibleRowsAttribute, kAXVisibleChildrenAttribute, kAXHeaderAttribute])
            let shown = AX.elements(extra[0]).isEmpty ? AX.elements(extra[1]) : AX.elements(extra[0])
            var total: CFIndex = 0
            let countOf = role == "AXList" || role == "AXGrid" ? kAXChildrenAttribute : kAXRowsAttribute
            AXUIElementGetAttributeValueCount(el, countOf as CFString, &total)
            if !shown.isEmpty {
                var list = shown
                if let h = extra[2], CFGetTypeID(h) == AXUIElementGetTypeID() { list.insert(h as! AXUIElement, at: 0) }
                children = list
                tables.append((Int(total), shown.count))
                if let mine, total > shown.count {
                    elements[mine].note = "\(total) rows, \(shown.count) on screen"
                    deferred += Int(total) - shown.count
                }
            } else if total > 0 {
                tables.append((Int(total), -1))
            }
        }

        let leaf = Self.leaves.contains(role)
        let nextSink: Int?
        let nextLeaf: Bool
        if isControl, let mine, leaf || role == "AXRow" {
            nextSink = mine
            nextLeaf = leaf
        } else {
            nextSink = sink
            nextLeaf = sinkIsLeaf
        }
        // Inside a button or a link there is nothing more to point at.
        if leaf && isControl && children.count > 12 { children = Array(children.prefix(12)) }
        let childDepth = mine == nil ? depth : depth + 1
        for c in children {
            walk(c, depth: childDepth, sink: nextSink, sinkIsLeaf: nextLeaf, axDepth: axDepth + 1)
            if spent { return }
        }
    }

    private func samplePress(_ el: AXUIElement) {
        guard detail, otherSampled < sampleOthers else { return }
        otherSampled += 1
        if Self.actionNames(el).contains(kAXPressAction) { otherPressable += 1 }
    }

    private func valueText(_ v: AnyObject?) -> String {
        if let s = AX.text(v) { return s }
        if let n = v as? NSNumber { return n.stringValue }
        return ""
    }

    private func clean(_ s: String?) -> String {
        guard let s, !s.isEmpty else { return "" }
        return s.replacingOccurrences(of: "\u{00A0}", with: " ").replacingOccurrences(of: "\u{FFFC}", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func actionNames(_ el: AXUIElement) -> [String] {
        var out: CFArray?
        guard AXUIElementCopyActionNames(el, &out) == .success, let arr = out as? [String] else { return [] }
        return arr
    }

    static func isSettable(_ el: AXUIElement, _ name: String) -> Bool {
        var b: DarwinBoolean = false
        return AXUIElementIsAttributeSettable(el, name as CFString, &b) == .success && b.boolValue
    }

    // ── The outline, as an agent reads it ──

    static func word(_ e: Element) -> String {
        switch e.role {
        case "AXRadioButton" where e.subrole == "AXTabButton": return "tab"
        case "AXCheckBox" where e.subrole == "AXSwitch": return "switch"
        case "AXTextField" where e.secure: return "secret field"
        case "AXRow": return "row"
        case "AXTable": return "table"
        case "AXOutline": return "outline"
        case "AXList": return "list"
        case "AXToolbar": return "toolbar"
        case "AXSheet": return "sheet"
        case "AXTabGroup": return "tabs"
        case "AXScrollArea": return "area"
        case "AXGroup", "AXRadioGroup", "AXSplitGroup", "AXLayoutArea": return "group"
        case "AXPopUpButton": return "pop-up"
        case "AXMenuButton": return "menu button"
        case "AXComboBox": return "combo box"
        case "AXSlider": return "slider"
        case "AXWindow": return "window"
        default:
            let n = ScreenReader.roleName(e.role)
            return n.isEmpty ? "group" : n
        }
    }

    func outline(maxChars: Int = 60_000) -> String {
        var out: [String] = []
        var size = 0
        for e in elements {
            var line = String(repeating: " ", count: min(e.depth, 14))
            switch e.kind {
            case .text:
                line += "“" + Self.cut(e.label, 160) + "”"
            case .container:
                line += Self.word(e)
                if !e.label.isEmpty { line += " “" + Self.cut(e.label, 80) + "”" }
                if !e.note.isEmpty { line += " — " + e.note }
            case .control:
                line += "[\(e.ref)] " + Self.word(e)
                if !e.label.isEmpty { line += " “" + Self.cut(e.label, 100) + "”" }
                var states: [String] = []
                if e.focused { states.append("focused") }
                if e.selected { states.append("selected") }
                if !e.enabled { states.append("off") }
                if e.role == "AXCheckBox" || e.role == "AXRadioButton" || e.role == "AXSwitch" || e.role == "AXToggle" {
                    if e.value == "1" { states.append("on") } else if e.value == "0" && e.subrole != "AXTabButton" { states.append("not on") }
                } else if !e.value.isEmpty {
                    if e.value.count > 80 {
                        line += " — \(e.value.count) characters"
                    } else {
                        line += " = “" + e.value.replacingOccurrences(of: "\n", with: " ⏎ ") + "”"
                    }
                }
                if !states.isEmpty { line += " (" + states.joined(separator: ", ") + ")" }
            }
            size += line.count + 1
            if size > maxChars { out.append("…"); break }
            out.append(line)
        }
        return out.joined(separator: "\n")
    }

    static func cut(_ s: String, _ n: Int) -> String {
        let one = s.replacingOccurrences(of: "\n", with: " ")
        return one.count > n ? String(one.prefix(n)) + "…" : one
    }

    // ── What the probe counts ──

    func stats() -> [String: Any] {
        let ctl = elements.filter { $0.kind == .control }
        let labelled = ctl.filter { !$0.label.isEmpty || (Self.texty.contains($0.role) && !$0.value.isEmpty) }
        var from: [String: Int] = [:]
        for e in ctl where !e.labelFrom.isEmpty { from[e.labelFrom, default: 0] += 1 }
        var bare: [String: Int] = [:]
        for e in ctl where e.label.isEmpty && !(Self.texty.contains(e.role) && !e.value.isEmpty) {
            bare[Self.word(e), default: 0] += 1
        }
        var byRole: [String: Int] = [:]
        for e in ctl { byRole[Self.word(e), default: 0] += 1 }
        var out: [String: Any] = [
            "nodes": nodes,
            "controls": ctl.count,
            "labelled": labelled.count,
            "labelled_pct": ctl.isEmpty ? 0 : Int((Double(labelled.count) / Double(ctl.count) * 100).rounded()),
            "label_from": from,
            "unlabelled_by_kind": bare,
            "controls_by_kind": byRole,
            "text_lines": elements.filter { $0.kind == .text }.count,
            "off_screen_parts": deferred,
            "hit_deadline": hitDeadline,
            "web_areas": webAreas,
            "long_lists": tables.map { ["rows": $0.total, "on_screen": $0.shown] },
            "secret_fields": ctl.filter(\.secure).count,
            "outline_chars": outline().count,
        ]
        if detail {
            let pressy = ctl.filter { ["AXButton", "AXCheckBox", "AXRadioButton", "AXLink", "AXMenuButton", "AXPopUpButton",
                                       "AXDisclosureTriangle", "AXMenuItem"].contains($0.role) }
            let takesPress = pressy.filter { $0.actions.contains(kAXPressAction) }
            let fields = ctl.filter { $0.settable != nil }
            let rows = ctl.filter { $0.role == "AXRow" }
            // The ones that don't take a press: what they take instead, by kind.
            var instead: [String: Int] = [:]
            for e in pressy where !e.actions.contains(kAXPressAction) {
                let acts = e.actions.map { $0.hasPrefix("AX") ? String($0.dropFirst(2)) : "custom" }
                let key = Self.word(e) + ": " + (acts.isEmpty ? "nothing" : Array(Set(acts)).sorted().joined(separator: "+"))
                instead[key, default: 0] += 1
            }
            out["no_press_take"] = instead
            out["press_kind"] = pressy.count
            out["press_kind_take_press"] = takesPress.count
            out["fields"] = fields.count
            out["fields_settable"] = fields.filter { $0.settable == true }.count
            out["rows"] = rows.count
            out["other_sampled"] = otherSampled
            out["other_take_press"] = otherPressable
        }
        return out
    }
}

extension ScreenReader {
    /// The app's front window (the one it says is focused, else its main one, else the first).
    static func frontWindow(of app: NSRunningApplication, timeout: Float = 0.4) -> (AXUIElement, AXUIElement?) {
        let appEl = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(appEl, timeout)
        let window = AX.element(appEl, kAXFocusedWindowAttribute) ?? AX.element(appEl, kAXMainWindowAttribute)
            ?? AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first
        return (appEl, window)
    }

    /// What's on screen of *window*: its frame cut to the screens.
    static func viewport(of window: AXUIElement) -> CGRect {
        let screenRect = NSScreen.screens.reduce(CGRect.null) { $0.union(topLeft($1.frame)) }
        let v = (AX.frame(window) ?? screenRect).intersection(screenRect)
        return v.isNull || v.isEmpty ? screenRect : v
    }
}
