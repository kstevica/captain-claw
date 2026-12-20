import AppKit
import SwiftUI

// The list of agents to choose from, in Captain's window and in Settings.
//
// It is asked for again each time the list is opened: an agent started,
// put to sleep or turned off on the deck since Captain last asked shows as
// it is now, and a new one is there. What is known is shown at once, and the
// open list is redrawn when the deck answers.
//
// The agents come in three groups — the ones that are up, the ones asleep
// (the deck wakes one for a request), and the ones turned off — each by
// name. The list is an AppKit menu built by hand, because a SwiftUI Menu
// says nothing when it opens.

/// What an agent's state means for choosing it.
enum AgentState: Int, CaseIterable {
    case active, asleep, off

    var title: String {
        switch self {
        case .active: return "Active"
        case .asleep: return "Asleep"
        case .off: return "Turned off"
        }
    }

    /// The symbol beside each agent of that group.
    var symbol: String {
        switch self {
        case .active: return "circle.fill"
        case .asleep: return "moon.fill"
        case .off: return "power"
        }
    }

    var colour: NSColor {
        switch self {
        case .active: return .systemGreen
        case .asleep: return .systemOrange
        case .off: return .secondaryLabelColor
        }
    }
}

extension Agent {
    /// Up, asleep, or anything else the deck says (stopped, failed, not started): turned off.
    var state: AgentState { running ? .active : asleep ? .asleep : .off }
}

enum AgentList {
    /// One line of the list.
    enum Row: Equatable {
        case header(String)
        case agent(slug: String, name: String, state: AgentState, chosen: Bool)
        /// Words that can't be chosen ("Asking Flight Deck…", why the list couldn't be read).
        case note(String)
        case retry
    }

    static let asking = "Asking Flight Deck…"

    struct Group: Identifiable {
        let state: AgentState
        let agents: [Agent]
        var id: Int { state.rawValue }
    }

    /// The agents by state, each group by name; a group nobody is in is left out.
    static func groups(_ agents: [Agent]) -> [Group] {
        AgentState.allCases.compactMap { state in
            let own = agents.filter { $0.state == state }
                .sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
            return own.isEmpty ? nil : Group(state: state, agents: own)
        }
    }

    /// The whole list as it is shown: the groups, then what is going on (*asking* the deck, or why that failed).
    static func rows(_ agents: [Agent], chosen: String, asking: Bool, error: String?) -> [Row] {
        var out: [Row] = []
        for group in groups(agents) {
            out.append(.header(group.state.title))
            out += group.agents.map { .agent(slug: $0.slug, name: $0.name, state: group.state, chosen: $0.slug == chosen) }
        }
        if asking {
            out.append(.note(Self.asking))
        } else if let error, !error.isEmpty {
            out.append(.note(error))
            out.append(.retry)
        } else if agents.isEmpty {
            out.append(.note("No agents"))
            out.append(.retry)
        }
        return out
    }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func agent(_ name: String, _ status: String?) -> Agent {
            Agent(name: name, slug: name.lowercased(), description: nil, status: status)
        }
        let all = [agent("Zed", "running"), agent("mira", "stopped"), agent("Bo", "asleep"), agent("Ada", "running"),
                   agent("Cy", nil), agent("Dee", "error")]
        let got = groups(all)
        // (Each comparison on a line of its own: a long row of them takes the compiler minutes to type.)
        var ok = got.count == 3
        ok = ok && got.map(\.state) == [.active, .asleep, .off]
        add("the agents come in three groups: active, asleep, turned off", ok)
        let names = got.map { $0.agents.map(\.name) }
        ok = names.first == ["Ada", "Zed"]
        ok = ok && names.last == ["Cy", "Dee", "mira"]
        add("each group is by name, whatever the case, and any state that is neither up nor asleep is turned off", ok,
            note: names.map { $0.joined(separator: " ") }.joined(separator: " | "))
        let two = groups([agent("Bo", "asleep"), agent("Ada", "asleep")])
        ok = two.count == 1
        ok = ok && two.first?.state == .asleep
        add("a group nobody is in is left out", ok)
        let shown = rows(all, chosen: "bo", asking: true, error: nil)
        ok = shown.first == .header("Active")
        ok = ok && shown.contains(.agent(slug: "bo", name: "Bo", state: .asleep, chosen: true))
        ok = ok && shown.contains(.agent(slug: "ada", name: "Ada", state: .active, chosen: false))
        ok = ok && shown.last == .note(asking)
        add("what is known is shown while the deck is asked, with the chosen agent marked", ok)
        let settled = rows(all, chosen: "bo", asking: false, error: nil)
        ok = !settled.contains(.note(asking))
        ok = ok && !settled.contains(.retry)
        ok = ok && settled.count == 9
        add("when the deck has answered, the list is the groups and nothing else", ok, note: "\(settled.count) lines")
        let failed = rows(all, chosen: "bo", asking: false, error: "The deck didn't answer.")
        ok = failed.suffix(2) == [.note("The deck didn't answer."), .retry]
        ok = ok && failed.count == 11
        add("a deck that didn't answer: the list stays as it was known, and says so with a way to try again", ok)
        let none = rows([], chosen: "", asking: false, error: nil)
        ok = none == [.note("No agents"), .retry]
        ok = ok && rows([], chosen: "", asking: true, error: nil) == [.note(asking)]
        add("no agents: said in words, and while asking only that is said", ok)
        return out
    }
}

/// The menu itself: built from `AgentList.rows`, asked for again when it opens, redrawn when the answer comes.
@MainActor
final class AgentMenuController: NSObject, NSMenuDelegate {
    static let shared = AgentMenuController()

    let menu = NSMenu()
    /// The list as it is known now; *asking* says the deck hasn't answered yet.
    var rowsNow: (_ asking: Bool) -> [AgentList.Row] = { _ in [] }
    /// Reads the list again from the deck. Nil: there is no deck to ask.
    var ask: (() async -> Void)?
    var choose: (String) -> Void = { _ in }
    private var open = false
    private var asking = false
    /// How often the open menu was filled (the check counts it).
    private(set) var fillsWhileOpen = 0

    override init() {
        super.init()
        menu.delegate = self
        menu.autoenablesItems = false
    }

    /// Shows the list under *view* (the button that opens it). Returns when it is closed.
    func show(under view: NSView, captain: Captain, prefs: Prefs) {
        rowsNow = { [weak captain, weak prefs] asking in
            guard let captain, let prefs else { return [] }
            return AgentList.rows(captain.me?.agents ?? [], chosen: prefs.agentSlug, asking: asking,
                                  error: captain.connected ? captain.meError : "Not connected to a Flight Deck.")
        }
        ask = captain.connected ? { [weak captain] in await captain?.refreshMe() } : nil
        choose = { [weak captain, weak prefs] slug in
            prefs?.agentSlug = slug
            captain?.objectWillChange.send()
        }
        menu.font = NSFont.systemFont(ofSize: CGFloat(prefs.textSize))
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: view.isFlipped ? view.bounds.maxY + 4 : -4), in: view)
    }

    /// Opening it is what asks the deck: what is known is shown at once, and the open list is filled again with
    /// the answer.
    func menuWillOpen(_ menu: NSMenu) {
        open = true
        fillsWhileOpen = 0
        refresh()
    }

    func menuDidClose(_ menu: NSMenu) {
        open = false
    }

    private func refresh() {
        guard let ask else {
            asking = false
            rebuild()
            return
        }
        asking = true
        rebuild()
        Task { @MainActor in
            await ask()
            self.asking = false
            if self.open { self.rebuild() }
        }
    }

    private func rebuild() {
        Self.fill(menu, rowsNow(asking), target: self)
        if open { fillsWhileOpen += 1 }
    }

    /// The rows as menu items: a header for each group, each agent with its state's symbol and a tick on the chosen
    /// one, words that can't be chosen, and the way to try again.
    static func fill(_ menu: NSMenu, _ rows: [AgentList.Row], target: AgentMenuController?) {
        menu.removeAllItems()
        for row in rows {
            switch row {
            case .header(let title):
                menu.addItem(.sectionHeader(title: title))
            case let .agent(slug, name, state, chosen):
                let item = NSMenuItem(title: name, action: #selector(pick(_:)), keyEquivalent: "")
                item.target = target
                item.representedObject = slug
                item.state = chosen ? .on : .off
                let symbol = NSImage(systemSymbolName: state.symbol, accessibilityDescription: state.title)
                item.image = symbol?.withSymbolConfiguration(.init(pointSize: 9, weight: .semibold).applying(.init(paletteColors: [state.colour])))
                item.toolTip = state.title
                menu.addItem(item)
            case .note(let text):
                if menu.numberOfItems > 0 { menu.addItem(.separator()) }
                let item = NSMenuItem(title: text, action: nil, keyEquivalent: "")
                item.isEnabled = false
                menu.addItem(item)
            case .retry:
                let item = NSMenuItem(title: "Try again", action: #selector(again(_:)), keyEquivalent: "")
                item.target = target
                menu.addItem(item)
            }
        }
    }

    /// The menu as AppKit has it, built with nothing shown.
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        let menu = NSMenu()
        menu.autoenablesItems = false
        let rows: [AgentList.Row] = [
            .header("Active"), .agent(slug: "ada", name: "Ada", state: .active, chosen: false),
            .header("Asleep"), .agent(slug: "bo", name: "Bo", state: .asleep, chosen: true),
            .header("Turned off"), .agent(slug: "cy", name: "Cy", state: .off, chosen: false),
            .note(AgentList.asking),
        ]
        fill(menu, rows, target: nil)
        let items = menu.items
        var ok = items.count == 8
        ok = ok && items.filter(\.isSectionHeader).map(\.title) == ["Active", "Asleep", "Turned off"]
        add("the menu has a header for each group", ok, note: "\(items.count) items")
        let agents = items.filter { $0.representedObject is String }
        ok = agents.map(\.title) == ["Ada", "Bo", "Cy"]
        ok = ok && agents.map(\.state) == [.off, .on, .off]
        ok = ok && agents.allSatisfy { $0.image != nil && $0.isEnabled }
        add("each agent can be chosen, has its state's symbol, and the chosen one is ticked", ok)
        ok = items.last?.title == AgentList.asking
        ok = ok && items.last?.isEnabled == false
        ok = ok && items[items.count - 2].isSeparatorItem
        add("that the deck is being asked is said under the list, and can't be chosen", ok)
        fill(menu, [.note("No agents"), .retry], target: nil)
        ok = menu.items.map(\.title) == ["No agents", "Try again"]
        ok = ok && menu.items.last?.action != nil
        add("the list is filled anew each time, and an empty one offers to try again", ok)
        return out
    }

    @objc private func pick(_ item: NSMenuItem) {
        guard let slug = item.representedObject as? String else { return }
        choose(slug)
    }

    @objc private func again(_ item: NSMenuItem) {
        guard let ask else { return }
        Task { @MainActor in await ask() }
    }

    /// The list opened for a second on this screen, with a deck that is made up: does opening it ask, and is the
    /// open list filled again with the answer? (`--check-agent-menu`, debug build; nothing is clicked.)
    static func openCheckCLI() {
        final class Deck: @unchecked Sendable { var agents: [Agent] = []; var asked = 0; var seenFirst: [String] = []; var seenOpen: [String] = [] }
        func agent(_ name: String, _ status: String) -> Agent {
            Agent(name: name, slug: name.lowercased(), description: nil, status: status)
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let deck = Deck()
        deck.agents = [agent("Ada", "running")]
        let c = AgentMenuController()
        c.rowsNow = { asking in AgentList.rows(deck.agents, chosen: "ada", asking: asking, error: nil) }
        c.ask = {
            try? await Task.sleep(nanoseconds: 300_000_000)
            deck.asked += 1
            deck.agents = [agent("Ada", "asleep"), agent("Bo", "running"), agent("Cy", "stopped")]
        }
        let early = Timer(timeInterval: 0.1, repeats: false) { _ in
            MainActor.assumeIsolated { deck.seenFirst = c.menu.items.map(\.title) }
        }
        let late = Timer(timeInterval: 1.2, repeats: false) { _ in
            MainActor.assumeIsolated {
                deck.seenOpen = c.menu.items.map(\.title)
                c.menu.cancelTracking()
            }
        }
        RunLoop.main.add(early, forMode: .common)
        RunLoop.main.add(late, forMode: .common)
        let began = Date()
        let at = NSScreen.main.map { NSPoint(x: $0.frame.midX, y: $0.frame.midY) } ?? .zero
        c.menu.popUp(positioning: nil, at: at, in: nil)
        let took = Date().timeIntervalSince(began)

        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        add("the list was open for about a second, then closed by the check", took > 0.9 && took < 5, note: String(format: "%.2f s", took))
        add("opened, it shows what is known at once and says the deck is being asked",
            deck.seenFirst == ["Active", "Ada", "", AgentList.asking], note: deck.seenFirst.joined(separator: " / "))
        add("opening it asks the deck, once", deck.asked == 1, note: "asked \(deck.asked)×")
        add("the open list is filled again with the answer: new agents are there, each under its state",
            deck.seenOpen == ["Active", "Bo", "Asleep", "Ada", "Turned off", "Cy"], note: deck.seenOpen.joined(separator: " / "))
        add("it was filled twice while open: as known, then as answered", c.fillsWhileOpen == 2, note: "\(c.fillsWhileOpen)×")
        let failed = out.filter { !$0.ok }
        let report: [String: Any] = ["ok": failed.isEmpty, "passed": out.count - failed.count,
                                     "checks": out.map { ["check": $0.name, "ok": $0.ok, "note": $0.note] }]
        if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]) {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
        exit(failed.isEmpty ? 0 : 1)
    }
}

/// A place in the window the menu is hung under.
private struct MenuAnchor: NSViewRepresentable {
    final class Holder { weak var view: NSView? }
    let holder: Holder

    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        holder.view = v
        return v
    }

    func updateNSView(_ nsView: NSView, context: Context) { holder.view = nsView }
}

/// The agent a request goes to, and the list to choose another from.
struct AgentMenu: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs
    @State private var anchor = MenuAnchor.Holder()

    private var dot: Color {
        switch captain.agent?.state {
        case .active: return .green
        case .asleep: return .orange
        default: return Color.secondary.opacity(0.6)
        }
    }

    var body: some View {
        Button {
            guard let view = anchor.view else { return }
            AgentMenuController.shared.show(under: view, captain: captain, prefs: prefs)
        } label: {
            HStack(spacing: 5) {
                Circle().fill(dot).frame(width: 7, height: 7)
                Text(captain.agent?.name ?? (captain.loadingMe ? "Loading…" : "Pick an agent"))
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(MenuAnchor(holder: anchor))
        .fixedSize()
        .help("Which agent gets it. The list is read again from Flight Deck each time you open it.")
        .accessibilityLabel("Agent: \(captain.agent?.name ?? "none")")
    }
}
