import AppKit
import ApplicationServices
import Foundation

// A window as an outline of things an agent can point at: each control with
// a short ref ("e12"), its role, label, value and state, what's on screen
// first. The acts (Acts.swift) take those refs.

struct Element {
    enum Kind { case control, container, text }

    var kind: Kind
    var ref = ""                 // controls only
    var role = ""
    var subrole = ""
    var label = ""
    var labelFrom = ""           // "own" | "title-element" | "contents" | "inside" | "placeholder" | "help" | "kind" | ""
    var value = ""
    var frame: CGRect?
    var depth = 0                // in the outline, not in the app's own tree
    var enabled = true
    var focused = false
    var selected = false
    var secure = false
    var offScreen = false        // only a walk of everything lists these
    var inWeb = false            // inside a web page
    var plain = false            // a group, text or picture that takes a press
    var foldsText = false        // the texts inside it are its label, not lines of their own
    var path = ""                // where it sits: "window “X” › toolbar"
    var actions: [String] = []   // with detail only
    var detailAsked = false      // its actions were asked for
    var settable: Bool?          // with detail only: its value can be set
    var note = ""                // "42 rows, 9 on screen"
    var beside = ""              // a control with no name: the text next to it (a hint, never its label)
    var ax: AXUIElement
}

/// An element as a dictionary key: the same thing on screen, however it was reached.
struct AXKey: Hashable {
    let el: AXUIElement
    static func == (a: AXKey, b: AXKey) -> Bool { CFEqual(a.el, b.el) }
    func hash(into h: inout Hasher) { h.combine(CFHash(el)) }
}

/// Refs that last: an element keeps its ref from one look to the next for as
/// long as the app keeps the element.
final class RefTable {
    struct Entry {
        var ax: AXUIElement
        var pid: pid_t
        var role: String
        var subrole: String
        var label: String
        var path: String
        var word: String
        var secure: Bool
        var inWeb: Bool
    }

    private var byEl: [AXKey: String] = [:]
    private(set) var entries: [String: Entry] = [:]
    private var next = 1

    func ref(for e: Element) -> String {
        let key = AXKey(el: e.ax)
        let ref: String
        if let have = byEl[key] {
            ref = have
        } else {
            ref = "e\(next)"
            next += 1
            byEl[key] = ref
            if byEl.count > 30_000 { prune() }
        }
        entries[ref] = entry(e)
        return ref
    }

    /// The ref's element was replaced by the app: point the ref at the new one.
    func rebind(_ ref: String, to e: Element) {
        if let old = entries[ref] { byEl[AXKey(el: old.ax)] = nil }
        byEl[AXKey(el: e.ax)] = ref
        entries[ref] = entry(e)
    }

    private func entry(_ e: Element) -> Entry {
        Entry(ax: e.ax, pid: AX.pid(e.ax), role: e.role, subrole: e.subrole, label: e.label, path: e.path,
              word: ElementWalker.word(e), secure: e.secure, inWeb: e.inWeb)
    }

    private func prune() {
        let floor = next - 20_000
        for (ref, entry) in entries {
            if let n = Int(ref.dropFirst()), n < floor {
                entries[ref] = nil
                byEl[AXKey(el: entry.ax)] = nil
            }
        }
    }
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

    /// Is it greyed out? What an app says isn't always so: a word processor reports the page the person
    /// types in as not enabled. Text that has the focus, or that holds something, is worked like any other;
    /// every step on such a page was refused as "off", and the outline called it greyed out.
    static func isOff(role: String, enabled: Bool, focused: Bool, hasText: Bool) -> Bool {
        if enabled { return false }
        return !(texty.contains(role) && (focused || hasText))
    }
    /// Kinds that are pressed (when they say they take a press).
    static let pressy: Set<String> = ["AXButton", "AXCheckBox", "AXRadioButton", "AXLink", "AXMenuButton", "AXPopUpButton",
                                      "AXDisclosureTriangle", "AXMenuItem"]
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
    /// Not controls by kind, yet in web shells many of them take a press.
    static let plainKinds: Set<String> = ["AXGroup", "AXGenericElement", "AXUnknown", "AXCell"]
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
    /// The extra questions: which actions each control takes, whether its
    /// value can be set, which plain elements take a press.
    let detail: Bool
    /// Everything, not only what's on screen (find reads the window this way).
    let all: Bool
    private(set) var elements: [Element] = []
    private(set) var nodes = 0
    private(set) var deferred = 0          // off-screen parts left for later (find reads them)
    private(set) var hitDeadline = false
    private(set) var webAreas = 0
    /// The pages met on the way (the gate checks whose pages they are).
    private(set) var pages: [AXUIElement] = []
    private(set) var hollow = 0            // big parts with nothing inside yet (a web view not built)
    private(set) var otherPressable = 0    // groups, pictures and texts that take a press
    private(set) var otherSampled = 0
    private(set) var tables: [(total: Int, shown: Int)] = []
    private var nextRef = 1
    private let deadline: Date
    private let maxNodes: Int
    private let maxElements: Int
    private let askOthers: Int
    private let maxRows = 2000

    init(viewport: CGRect, detail: Bool = false, all: Bool = false, budget: TimeInterval = 1.5, maxNodes: Int = 7000,
         askOthers: Int = 2500) {
        self.viewport = viewport
        self.detail = detail
        self.all = all
        self.maxNodes = maxNodes
        self.maxElements = all ? 6000 : 2500
        self.askOthers = askOthers
        deadline = Date().addingTimeInterval(budget)
    }

    private var spent: Bool {
        if nodes >= maxNodes || elements.count >= maxElements { return true }
        if Date() >= deadline { hitDeadline = true; return true }
        return false
    }

    /// *sink*: the control above that takes the texts inside it as its label.
    func walk(_ el: AXUIElement, depth: Int = 0, sink: Int? = nil, sinkIsLeaf: Bool = false, axDepth: Int = 0,
              path: String = "", inWeb: Bool = false) {
        guard axDepth < 120, !spent else { return }
        nodes += 1
        let v = AX.many(el, Self.names)
        let role = (v[0] as? String) ?? ""
        if Self.skip.contains(role) { return }
        var frame: CGRect? = nil
        if let p = AX.point(v[6]), let s = AX.size(v[7]) { frame = CGRect(origin: p, size: s) }
        // A part of the window that isn't on screen: not now.
        var off = false
        if axDepth > 0, let f = frame, f.width > 1, f.height > 1, !f.intersects(viewport.insetBy(dx: -2, dy: -2)) {
            if !all {
                deferred += 1
                return
            }
            off = true
        }
        let subrole = (v[1] as? String) ?? ""
        let secure = subrole == "AXSecureTextField"
        let title = clean(AX.text(v[2]))
        let desc = clean(AX.text(v[3]))
        let rawValue = secure ? "" : valueText(v[4])
        var children = AX.elements(v[5])
        let folding = sink.map { elements[$0].foldsText } ?? false

        // Text: into the control it sits in, else a line of its own.
        if role == "AXStaticText" {
            let t = clean(rawValue.isEmpty ? (title.isEmpty ? desc : title) : rawValue)
            guard !t.isEmpty else { return }
            if let sink {
                fold(t, into: sink)
                if sinkIsLeaf || folding { return }
            }
            var e = Element(kind: .text, ax: el)
            e.role = role
            e.label = t
            e.frame = frame
            e.depth = depth
            e.offScreen = off
            e.inWeb = inWeb
            e.path = path
            if takesPress(el) {
                e.kind = .control
                e.plain = true
                e.labelFrom = "own"
                e.actions = [kAXPressAction]
            }
            elements.append(e)
            return
        }
        if role == "AXImage" {
            if let sink, elements[sink].label.isEmpty, !(title + desc).isEmpty {
                elements[sink].label = title.isEmpty ? desc : title
                elements[sink].labelFrom = "contents"
            }
            if sink == nil, takesPress(el) {
                var e = Element(kind: .control, ax: el)
                e.role = role
                e.label = title.isEmpty ? desc : title
                e.labelFrom = e.label.isEmpty ? "" : "own"
                e.frame = frame
                e.depth = depth
                e.offScreen = off
                e.inWeb = inWeb
                e.plain = true
                e.path = path
                e.actions = [kAXPressAction]
                elements.append(e)
            }
            return
        }
        // A cell of a list that only shows text is the row's text, not a field to fill.
        if detail, !secure, Self.texty.contains(role), let sink, elements[sink].role == "AXRow",
           !Self.isSettable(el, kAXValueAttribute) {
            let t = clean(rawValue)
            if !t.isEmpty { fold(t, into: sink) }
            return
        }
        if role == "AXWebArea" {
            webAreas += 1
            if pages.count < 8 { pages.append(el) }
        }
        if children.isEmpty, let f = frame, f.width >= 120, f.height >= 80,
           role == "AXGroup" || role == "AXScrollArea" || role == "AXWebArea" || role == "AXUnknown" { hollow += 1 }

        let isControl = Self.controls.contains(role)
        // A plain group that takes a press: a card, a tile, a row made by hand.
        var plainPress = false
        if !isControl, Self.plainKinds.contains(role), !sinkIsLeaf { plainPress = takesPress(el) }
        let isContainer = !plainPress && (Self.containers.contains(role) || role == "AXWindow"
            || (Self.named.contains(role) && !(title + desc).isEmpty))
        var mine: Int? = nil
        if isControl || isContainer || plainPress {
            var e = Element(kind: isContainer ? .container : .control, ax: el)
            e.role = role
            e.subrole = subrole
            e.frame = frame
            e.depth = depth
            e.secure = secure
            e.offScreen = off
            e.inWeb = inWeb
            e.plain = plainPress
            e.foldsText = plainPress || role == "AXRow"
            e.path = path
            e.enabled = !Self.isOff(role: role, enabled: (v[8] as? Bool) ?? true, focused: (v[9] as? Bool) ?? false,
                                    hasText: !((v[4] as? String) ?? "").isEmpty)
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
            if plainPress {
                e.actions = [kAXPressAction]
            } else if isControl {
                if Self.texty.contains(role) || role == "AXSlider" || role == "AXPopUpButton" || role == "AXCheckBox"
                    || role == "AXRadioButton" || role == "AXSwitch" || role == "AXToggle" {
                    e.value = rawValue
                }
                if detail {
                    e.detailAsked = true
                    e.actions = Self.actionNames(el)
                    if Self.texty.contains(role) || role == "AXSlider" {
                        e.settable = Self.isSettable(el, kAXValueAttribute)
                    }
                }
            }
            elements.append(e)
            mine = elements.count - 1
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
                if all {
                    let every = AX.elements(AX.attr(el, countOf))
                    if !every.isEmpty { list = Array(every.prefix(maxRows)) }
                }
                if let h = extra[2], CFGetTypeID(h) == AXUIElementGetTypeID() { list.insert(h as! AXUIElement, at: 0) }
                children = list
                tables.append((Int(total), shown.count))
                if let mine, total > shown.count {
                    elements[mine].note = "\(total) rows, \(shown.count) on screen"
                    if !all { deferred += Int(total) - shown.count }
                }
            } else if total > 0 {
                tables.append((Int(total), -1))
            }
        }

        let leaf = Self.leaves.contains(role)
        let nextSink: Int?
        let nextLeaf: Bool
        if let mine, elements[mine].kind == .control, leaf || elements[mine].foldsText {
            nextSink = mine
            nextLeaf = leaf
        } else {
            nextSink = sink
            nextLeaf = sinkIsLeaf
        }
        // Inside a button or a link there is nothing more to point at.
        if leaf && isControl && children.count > 12 { children = Array(children.prefix(12)) }
        let childDepth = mine == nil ? depth : depth + 1
        var childPath = path
        if isContainer, let mine {
            let e = elements[mine]
            let seg = Self.word(e) + (e.label.isEmpty ? "" : " “" + Self.cut(e.label, 40) + "”")
            let parts = (path.isEmpty ? [] : path.components(separatedBy: " › ")) + [seg]
            childPath = parts.suffix(4).joined(separator: " › ")
        }
        let web = inWeb || role == "AXWebArea"
        for c in children {
            walk(c, depth: childDepth, sink: nextSink, sinkIsLeaf: nextLeaf, axDepth: axDepth + 1, path: childPath, inWeb: web)
            if spent { break }
        }
        // A row of buttons and fields has no text of its own: named by what's in it.
        if let mine, elements[mine].label.isEmpty, elements[mine].foldsText, mine + 1 < elements.count {
            var parts: [String] = []
            for e in elements[(mine + 1)...] {
                let s = e.label.isEmpty ? (e.secure ? "" : e.value) : e.label
                if !s.isEmpty, !parts.contains(s) { parts.append(Self.cut(s, 60)) }
                if parts.count == 3 { break }
            }
            if !parts.isEmpty {
                elements[mine].label = Self.cut(parts.joined(separator: " — "), 120)
                elements[mine].labelFrom = "inside"
            }
        }
    }

    private func fold(_ t: String, into sink: Int) {
        guard elements[sink].labelFrom.isEmpty || elements[sink].labelFrom == "contents" else { return }
        let have = elements[sink].label
        if have.count < 240 && !have.contains(t) {
            elements[sink].label = have.isEmpty ? t : have + " — " + t
            elements[sink].labelFrom = "contents"
        }
    }

    /// A control with no name of its own gets a hint: the text on its row to the
    /// left, else right above it. Only said in the outline: find and the yes-first
    /// rules go by a thing's own words.
    func nameByNeighbours() {
        let texts = elements.compactMap { e -> (text: String, box: CGRect)? in
            guard e.kind == .text, !e.offScreen, !e.label.isEmpty, let f = e.frame else { return nil }
            return (e.label, f)
        }
        guard !texts.isEmpty else { return }
        for i in elements.indices where elements[i].kind == .control && elements[i].label.isEmpty && !elements[i].offScreen {
            guard let f = elements[i].frame else { continue }
            if let near = Geometry.nearestLabel(for: f, among: texts) { elements[i].beside = near }
        }
    }

    /// Give every control its ref (after the walk: labels are final by then).
    func assignRefs(_ table: RefTable? = nil) {
        for i in elements.indices where elements[i].kind == .control {
            if let table {
                elements[i].ref = table.ref(for: elements[i])
            } else {
                elements[i].ref = "e\(nextRef)"
                nextRef += 1
            }
        }
    }

    /// Does this element, not a control by its kind, take a press?
    private func takesPress(_ el: AXUIElement) -> Bool {
        guard detail, otherSampled < askOthers else { return false }
        otherSampled += 1
        let yes = Self.actionNames(el).contains(kAXPressAction)
        if yes { otherPressable += 1 }
        return yes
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
        if e.plain {
            switch e.role {
            case "AXStaticText": return "text"
            case "AXImage": return "picture"
            default: return "item"
            }
        }
        return word(role: e.role, subrole: e.subrole, secure: e.secure)
    }

    static func word(role: String, subrole: String = "", secure: Bool = false) -> String {
        switch role {
        case "AXRadioButton" where subrole == "AXTabButton": return "tab"
        case "AXCheckBox" where subrole == "AXSwitch": return "switch"
        case "AXTextField" where secure: return "secret field"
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
        case "AXWebArea": return "page"
        default:
            let n = ScreenReader.roleName(role)
            return n.isEmpty ? "group" : n
        }
    }

    /// One element as the outline shows it (without the indent).
    static func line(_ e: Element) -> String {
        var line = ""
        switch e.kind {
        case .text:
            line += "“" + cut(e.label, 160) + "”"
        case .container:
            line += word(e)
            if !e.label.isEmpty { line += " “" + cut(e.label, 80) + "”" }
            if !e.note.isEmpty { line += " — " + e.note }
        case .control:
            line += "[\(e.ref)] " + word(e)
            if !e.label.isEmpty { line += " “" + cut(e.label, 100) + "”" }
            var states: [String] = []
            if e.label.isEmpty, !e.beside.isEmpty { states.append("no name; beside “" + cut(e.beside, 40) + "”") }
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
            // It says it is a button, yet takes no press: only the pointer works it.
            if e.enabled, e.detailAsked, !e.plain, pressy.contains(e.role), !e.actions.contains(kAXPressAction) {
                states.append("needs the pointer")
            }
            if e.offScreen { states.append("off screen") }
            if !states.isEmpty { line += " (" + states.joined(separator: ", ") + ")" }
        }
        return line
    }

    func lines(maxChars: Int = 60_000) -> [String] {
        var out: [String] = []
        var size = 0
        for e in elements {
            let line = String(repeating: " ", count: min(e.depth, 14)) + Self.line(e)
            size += line.count + 1
            if size > maxChars { out.append("…"); break }
            out.append(line)
        }
        return out
    }

    func outline(maxChars: Int = 60_000) -> String { lines(maxChars: maxChars).joined(separator: "\n") }

    static func cut(_ s: String, _ n: Int) -> String {
        let one = s.replacingOccurrences(of: "\n", with: " ")
        return one.count > n ? String(one.prefix(n)) + "…" : one
    }

    // ── What the probe counts ──

    func stats() -> [String: Any] {
        let ctl = elements.filter { $0.kind == .control && !$0.plain }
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
            let pressy = ctl.filter { Self.pressy.contains($0.role) }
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
