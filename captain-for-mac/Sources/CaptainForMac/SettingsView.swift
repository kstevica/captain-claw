import AVFoundation
import Combine
import ServiceManagement
import Speech
import SwiftUI

enum Permissions {
    enum Pane: String {
        case accessibility = "Privacy_Accessibility"
        case screen = "Privacy_ScreenCapture"
        case microphone = "Privacy_Microphone"
        case speech = "Privacy_SpeechRecognition"
    }

    static func open(_ pane: Pane) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane.rawValue)") {
            NSWorkspace.shared.open(url)
        }
    }
}

// ── The pages ────────────────────────────────────────────────────────
//
// Settings is a list of pages down the side and one page beside it. A page says in a line what it is for;
// every switch says in a line what it does; the long explanation of a section is folded away under "How
// this works". The first page, Overview, says how things stand and leads to the page that changes each.

enum SettingsPage: String, CaseIterable, Identifiable {
    case overview, deck, permissions, general, trigger, capture, voice, hands, turbo, liveView, away, record, recordings, live, about
    var id: String { rawValue }

    var title: String {
        switch self {
        case .overview: return "Overview"
        case .deck: return "Flight Deck"
        case .permissions: return "Permissions"
        case .general: return "General"
        case .trigger: return "Trigger"
        case .capture: return "What it reads"
        case .voice: return "Voice"
        case .hands: return "Hands"
        case .turbo: return "Turbo"
        case .liveView: return "Live view"
        case .away: return "Away mode"
        case .record: return "Apps and record"
        case .recordings: return "Recordings"
        case .live: return "Go live"
        case .about: return "About"
        }
    }

    var icon: String {
        switch self {
        case .overview: return "square.grid.2x2"
        case .deck: return "antenna.radiowaves.left.and.right"
        case .permissions: return "lock.shield"
        case .general: return "gearshape"
        case .trigger: return "keyboard"
        case .capture: return "text.viewfinder"
        case .voice: return "mic"
        case .hands: return "hand.point.up.left"
        case .turbo: return "bolt"
        case .liveView: return "eye"
        case .away: return "figure.walk"
        case .record: return "list.bullet.rectangle"
        case .recordings: return "record.circle"
        case .live: return "dot.radiowaves.left.and.right"
        case .about: return "info.circle"
        }
    }

    /// What the page is for, in a line under its title.
    var summary: String {
        switch self {
        case .overview: return "How things stand, and where to change each."
        case .deck: return "The Flight Deck this Mac talks to, and the agent your requests go to."
        case .permissions: return "What macOS lets Captain do."
        case .general: return "Text size, and opening Captain when you log in."
        case .trigger: return "How you open Captain: a held key, or a button."
        case .capture: return "What Captain takes from the screen along with your request."
        case .voice: return "Saying a task, hearing how it went, and which speech recognition listens."
        case .hands: return "Whether your agents may read and work the apps on this Mac, and what they may do without asking."
        case .turbo: return "Short requests done in seconds."
        case .liveView: return "For windows that don't wait, like a game: the agent follows the window as it changes."
        case .away: return "Whether a task from your phone or a schedule may use this Mac."
        case .record: return "What you answered for longer than one task, and what agents did here lately."
        case .recordings: return "Show a thing once in your apps; an agent does it again."
        case .live: return "Send the window an agent is working to a streaming service."
        case .about: return "This copy of Captain, and its updates."
        }
    }

    /// What is on the page, for the search: the words a person would look for.
    var words: String {
        switch self {
        case .overview: return "status ready set up summary"
        case .deck: return "connect connection disconnect address server pair pairing code token agent send to"
        case .permissions: return "accessibility screen recording microphone speech recognition allow privacy restart tcc"
        case .general: return "text size font small large larger bigger read look appearance login start open at login launch"
        case .trigger: return "hold key fn globe right command option shift control seconds floating button menu bar ring shortcut"
        case .capture: return "window text pointer ocr selection copy clipboard screenshot picture context chip"
        case .voice: return "microphone dictation talk speak say read aloud voice soniox language locale stt tts headphones interrupt listen"
        case .hands: return "agents use this mac terminal scripting any app without asking send delete pay install confirm yolo front window files folder pass pointer mouse cursor speed slow normal fast"
        case .turbo: return "quick fast short requests jev pictures check progress speed"
        case .liveView: return "pictures pace every second game descriptions follow watch fast speed"
        case .away: return "away phone schedule cron hours display awake lock remote"
        case .record: return "always never forget answers apps log recent history record stopped"
        case .recordings: return "record recording replay steps show once macro"
        case .live: return "stream twitch youtube facebook rtmp rtmps stream key address size 720p 1080p quality bitrate overlay corner sound microphone broadcast"
        case .about: return "version update download signature signed notarized developer id build"
        }
    }

    struct Group: Identifiable {
        let name: String
        let pages: [SettingsPage]
        var id: String { name + (pages.first?.rawValue ?? "") }
    }

    static let groups: [Group] = [
        Group(name: "", pages: [.overview]),
        Group(name: "Set up", pages: [.deck, .permissions, .general]),
        Group(name: "Asking Captain", pages: [.trigger, .capture, .voice]),
        Group(name: "Agents on this Mac", pages: [.hands, .turbo, .liveView, .away, .record]),
        Group(name: "More", pages: [.recordings, .live, .about]),
    ]

    /// The page a name stands for: the names other parts of the app open Settings at.
    static func named(_ tag: String) -> SettingsPage { SettingsPage(rawValue: tag) ?? .overview }

    /// The pages a search finds, the ones named by it first: every word typed has to be in the page's title,
    /// its line or its words.
    static func found(_ query: String) -> [SettingsPage] {
        let wanted = query.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let order = groups.flatMap(\.pages)
        guard !wanted.isEmpty else { return order }
        func hay(_ p: SettingsPage) -> String { (p.title + " " + p.summary + " " + p.words).lowercased() }
        let hits = order.filter { p in wanted.allSatisfy { hay(p).contains($0) } }
        let byTitle = hits.filter { p in wanted.allSatisfy { p.title.lowercased().contains($0) } }
        return byTitle + hits.filter { !byTitle.contains($0) }
    }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        let listed = groups.flatMap(\.pages)
        add("every page of Settings is in the list once", listed.count == allCases.count && Set(listed) == Set(allCases), note: "\(listed.count)")
        let old = ["deck", "trigger", "capture", "voice", "permissions", "hands", "recordings", "live", "about"]
        add("the names the app opens Settings at are still pages", old.allSatisfy { SettingsPage(rawValue: $0) != nil } && named("nothing") == .overview)
        // The names other texts send a person to ("Settings › Hands").
        let said = ["Flight Deck", "Trigger", "What it reads", "Voice", "Permissions", "Hands", "Turbo", "Live view", "Away mode", "Recordings", "Go live", "About"]
        add("…and the pages other texts name are called that", said.allSatisfy { name in allCases.contains { $0.title == name } })
        add("a search finds a page by what is on it", found("turbo").first == .turbo && found("stream key").first == .live
            && found("accessibility").first == .permissions && found("game").first == .liveView && found("facebook") == [.live] && found("login") == [.general])
        add("…the page named by it first", found("voice").first == .voice && found("hands").first == .hands)
        add("…every word typed has to be there, and nothing typed is every page", found("stream turbo").isEmpty && found("  ") == listed && found("zzz").isEmpty)
        add("every page says what it is for", allCases.allSatisfy { !$0.summary.isEmpty && !$0.icon.isEmpty })
        add("…and a search for larger text finds where it is set", found("bigger text") == [.general] && found("font").first == .general)
        return out
    }
}

enum SettingsSize {
    static let usual = NSSize(width: 900, height: 680)
    static let least = NSSize(width: 760, height: 480)
    /// The list of pages is as wide as its longest name needs at the text's size.
    static func side(base: Double) -> CGFloat { max(216, CGFloat(base) * 17) }
}

/// The sizes of text in Settings. They follow the person's text size (General › Text size), and read a
/// little larger than Captain's window does: a page of settings is read, not glanced at.
enum SettingsText {
    enum Role: CaseIterable { case title, header, body, callout, note, group }

    static func size(_ role: Role, base: Double) -> CGFloat {
        let b = CGFloat(min(18, max(11, base)))
        switch role {
        case .title: return b + 8
        case .header: return b + 2.5
        case .body: return b + 1.5
        case .callout: return b + 1
        case .note: return b
        case .group: return b - 1.5
        }
    }

    static func font(_ role: Role, base: Double) -> Font {
        switch role {
        case .title, .header, .group: return .system(size: size(role, base: base), weight: .semibold)
        default: return .system(size: size(role, base: base))
        }
    }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        let sizes = [12.0, 13.0, 15.0, 17.0]
        add("no text in Settings is smaller than 11 points, at any text size",
            sizes.allSatisfy { base in Role.allCases.allSatisfy { size($0, base: base) >= (($0 == .group) ? 10.5 : 11) } })
        add("…a note under a switch is as large as the text size chosen", sizes.allSatisfy { size(.note, base: $0) == CGFloat($0) })
        add("…a larger text size makes every kind of text larger",
            Role.allCases.allSatisfy { r in zip(sizes, sizes.dropFirst()).allSatisfy { size(r, base: $0) < size(r, base: $1) } })
        add("…and a size outside what can be chosen is brought back in", size(.body, base: 40) == size(.body, base: 18) && size(.body, base: 2) == size(.body, base: 11))
        add("…the list of pages widens with it", side(13) < side(17) && side(12) >= 216)
        return out
    }

    private static func side(_ base: Double) -> CGFloat { SettingsSize.side(base: base) }
}

private struct SettingsTextBase: EnvironmentKey { static let defaultValue: Double = 13 }

extension EnvironmentValues {
    var settingsTextBase: Double {
        get { self[SettingsTextBase.self] }
        set { self[SettingsTextBase.self] = newValue }
    }
}

private struct SettingsFont: ViewModifier {
    @Environment(\.settingsTextBase) private var base
    let role: SettingsText.Role
    func body(content: Content) -> some View { content.font(SettingsText.font(role, base: base)) }
}

extension View {
    /// Text of one kind in Settings, at the person's text size.
    func settingsFont(_ role: SettingsText.Role) -> some View { modifier(SettingsFont(role: role)) }
}

struct SettingsView: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs
    @ObservedObject private var hands = HandsStore.shared
    @State private var query = ""

    private var page: SettingsPage { SettingsPage.named(captain.settingsTab) }

    var body: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: SettingsSize.side(base: prefs.textSize))
            Divider()
            VStack(alignment: .leading, spacing: 0) {
                PageHeader(page: page)
                Divider()
                content(page).frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(minWidth: SettingsSize.least.width, idealWidth: SettingsSize.usual.width,
               minHeight: SettingsSize.least.height, idealHeight: SettingsSize.usual.height)
        .environment(\.settingsTextBase, prefs.textSize)
        .font(SettingsText.font(.body, base: prefs.textSize))
        .controlSize(prefs.textSize >= 15 ? .large : .regular)
    }

    @ViewBuilder private func content(_ page: SettingsPage) -> some View {
        switch page {
        case .overview: OverviewPage()
        case .deck: ConnectionTab()
        case .permissions: PermissionsTab()
        case .general: GeneralPage()
        case .trigger: TriggerTab()
        case .capture: CaptureTab()
        case .voice: VoiceTab()
        case .hands: HandsTab()
        case .turbo: TurboPage()
        case .liveView: LiveViewPage()
        case .away: AwayPage()
        case .record: HandsRecordPage()
        case .recordings: RecordingsTab()
        case .live: GoLiveTab()
        case .about: AboutTab()
        }
    }

    /// Does the page want the person's eye (something not set up, or not allowed)?
    private func wantsEye(_ p: SettingsPage) -> Bool {
        switch p {
        case .deck: return !captain.connected
        case .permissions: return !ScreenReader.trusted || !ScreenImage.allowed
        default: return false
        }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("Search settings", text: $query)
                    .textFieldStyle(.plain)
                    .onSubmit {
                        if let first = SettingsPage.found(query).first, !query.trimmingCharacters(in: .whitespaces).isEmpty {
                            captain.settingsTab = first.rawValue
                        }
                    }
                if !query.isEmpty {
                    Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                        .buttonStyle(.plain).foregroundStyle(.secondary)
                        .accessibilityLabel("Clear the search")
                }
            }
            .padding(.horizontal, 8).padding(.vertical, 6)
            .background(RoundedRectangle(cornerRadius: 7).fill(Color.primary.opacity(0.07)))
            .padding(10)
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    if query.trimmingCharacters(in: .whitespaces).isEmpty {
                        ForEach(SettingsPage.groups) { group in
                            if !group.name.isEmpty {
                                Text(group.name.uppercased())
                                    .settingsFont(.group).foregroundStyle(.secondary)
                                    .padding(.top, 12).padding(.leading, 8).padding(.bottom, 2)
                            }
                            ForEach(group.pages) { row($0) }
                        }
                    } else {
                        let hits = SettingsPage.found(query)
                        if hits.isEmpty {
                            Text("Nothing in Settings is called that.")
                                .settingsFont(.callout).foregroundStyle(.secondary).padding(8)
                        }
                        ForEach(hits) { row($0, line: true) }
                    }
                }
                .padding(.horizontal, 8).padding(.bottom, 10)
            }
        }
        .background(Color.primary.opacity(0.035))
    }

    private func row(_ p: SettingsPage, line: Bool = false) -> some View {
        let chosen = p == page
        return Button {
            captain.settingsTab = p.rawValue
        } label: {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: p.icon).frame(width: 18).foregroundStyle(chosen ? accent : Color.secondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(p.title).fontWeight(chosen ? .semibold : .regular)
                    if line {
                        Text(p.summary).settingsFont(.note).foregroundStyle(.secondary).lineLimit(2)
                    }
                }
                Spacer(minLength: 4)
                if wantsEye(p) {
                    Circle().fill(Color.orange).frame(width: 7, height: 7).accessibilityLabel("Needs you")
                }
            }
            .padding(.vertical, 5).padding(.horizontal, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 6).fill(chosen ? accent.opacity(0.16) : Color.clear))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

/// A page's name and what it is for.
struct PageHeader: View {
    let page: SettingsPage

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: page.icon)
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(.white)
                .frame(width: 34, height: 34)
                .background(RoundedRectangle(cornerRadius: 8).fill(accent))
            VStack(alignment: .leading, spacing: 2) {
                Text(page.title).settingsFont(.title)
                Text(page.summary).settingsFont(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 20).padding(.vertical, 14)
    }
}

/// A switch, and under it a line that says what it does.
struct SettingToggle: View {
    let title: String
    var note: String? = nil
    @Binding var isOn: Bool

    init(_ title: String, note: String? = nil, isOn: Binding<Bool>) {
        self.title = title
        self.note = note
        self._isOn = isOn
    }

    var body: some View {
        Toggle(isOn: $isOn) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                if let note {
                    Text(note).settingsFont(.note).foregroundStyle(.secondary)
                        .multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

/// A section's name.
struct SettingHeader: View {
    let title: String

    init(_ title: String) { self.title = title }

    var body: some View {
        Text(title).settingsFont(.header).foregroundStyle(.primary)
    }
}

/// A line under a control: what it does, in small print.
struct SettingNote: View {
    let text: String
    var tone: Color = .secondary

    init(_ text: String, tone: Color = .secondary) {
        self.text = text
        self.tone = tone
    }

    var body: some View {
        Text(text).settingsFont(.note).foregroundStyle(tone)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The long explanation of a section, folded away until it is asked for.
struct MoreAbout: View {
    /// Every explanation begins open (the picture check looks at them all).
    static var beginOpen = false

    let text: String
    var label = "How this works"
    @State private var open = MoreAbout.beginOpen

    init(_ text: String, label: String = "How this works") {
        self.text = text
        self.label = label
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Button {
                open.toggle()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: open ? "chevron.down" : "chevron.right").settingsFont(.group)
                    Text(label).settingsFont(.note)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(accent)
            if open {
                Text(text).settingsFont(.note).foregroundStyle(.secondary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// ── Overview ─────────────────────────────────────────────────────────

struct OverviewPage: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var link = HandsLink.shared
    @ObservedObject private var live = GoLive.shared
    @State private var tick = 0
    private let timer = Timer.publish(every: 2, on: .main, in: .common).autoconnect()

    enum Mark { case good, attention, off }

    private var missing: [String] {
        var out: [String] = []
        if !ScreenReader.trusted { out.append("Accessibility") }
        if !ScreenImage.allowed { out.append("Screen Recording") }
        if !VoiceInput.micAllowed { out.append("Microphone") }
        if !VoiceInput.speechAllowed { out.append("Speech Recognition") }
        return out
    }

    private var deckLine: String {
        guard captain.connected else { return "Not connected. Captain needs your Flight Deck to send anything." }
        guard let me = captain.me else { return "Connected." }
        return "Connected as \(me.user.name.isEmpty ? me.user.email : me.user.name) to \(me.deck.name)."
    }

    private var agentLine: String {
        guard let agents = captain.me?.agents, !agents.isEmpty else { return "No agent yet." }
        let name = agents.first { $0.slug == prefs.agentSlug }?.name ?? agents[0].name
        return "Your requests go to \(name)."
    }

    private var permissionLine: String {
        let m = missing
        if m.isEmpty { return "All four are allowed." }
        return "Not allowed yet: " + m.joined(separator: ", ") + "."
    }

    private var handsLine: String {
        guard store.on else { return "Off. No agent reads or works anything on this Mac." }
        var words = ["On"]
        words.append(store.anyApp ? "any app without asking" : "asks you app by app")
        if store.noAsk { words.append("no question before steps that can't be taken back") }
        return words.joined(separator: " · ") + "."
    }

    private var turboLine: String {
        prefs.turbo ? "On. Short requests are done the quick way" + (prefs.turboJev ? ", checked with Jev." : ".") : "Off."
    }

    private var liveViewLine: String {
        guard prefs.liveView else { return "Off." }
        let pace = prefs.liveEvery
        return "On. A picture " + (pace <= 0 ? "as fast as they are described" : pace == 1 ? "every second" : "every \(pace.formatted()) s")
            + " while an agent works a window."
    }

    private var awayLine: String {
        guard store.away else { return "Off. A task from your phone or a schedule doesn't touch this Mac." }
        if let until = store.awayUntil, until < Date.distantFuture {
            return "On until \(until.formatted(date: .omitted, time: .shortened))."
        }
        return "On until you turn it off."
    }

    private var triggerLine: String {
        var words: [String] = []
        if prefs.holdKey != .off { words.append("Hold \(prefs.holdKey.label) for \(String(format: "%.1f", prefs.holdSeconds)) s") }
        if prefs.floatingButton { words.append("the floating button") }
        words.append("the icon in the menu bar")
        return words.joined(separator: " · ") + "."
    }

    private var voiceLine: String {
        "Listens: \(prefs.voiceMode.label) · Speaks: \(prefs.speakMode.label)"
    }

    private var liveLine: String {
        live.state == .off ? "Off. Goes to \(prefs.streamService.label) when you start it." : live.status
    }

    var body: some View {
        Form {
            Section {
                line(.deck, deckLine, captain.connected ? .good : .attention, button: captain.connected ? "Open" : "Connect…")
                if captain.connected {
                    line(.deck, agentLine, .good, title: "Agent", icon: "person.crop.circle", button: "Change")
                }
                line(.permissions, permissionLine,
                     missing.isEmpty ? .good : (!ScreenReader.trusted || !ScreenImage.allowed ? .attention : .off),
                     button: missing.isEmpty ? "Open" : "Review")
            } header: {
                SettingHeader("Ready to use")
            }
            .id(tick)
            Section {
                line(.trigger, triggerLine, .good)
                line(.voice, voiceLine, prefs.voiceMode == .off && prefs.speakMode == .never ? .off : .good)
            } header: {
                SettingHeader("Asking Captain")
            }
            Section {
                line(.hands, handsLine, !store.on ? .off : (store.noAsk ? .attention : .good))
                if store.on {
                    line(.turbo, turboLine, prefs.turbo ? .good : .off)
                    line(.liveView, liveViewLine, prefs.liveView ? .good : .off)
                    line(.away, awayLine, store.away ? .attention : .off)
                }
            } header: {
                SettingHeader("Agents on this Mac")
            }
            Section {
                line(.live, liveLine, live.state == .off ? .off : .attention)
                line(.about, AppInfo.versionLine, .good, title: "This copy", icon: "info.circle")
            } header: {
                SettingHeader("More")
            }
        }
        .formStyle(.grouped)
        .onReceive(timer) { _ in tick += 1 }
        .task { if captain.connected && captain.me == nil { await captain.refreshMe() } }
    }

    private func line(_ page: SettingsPage, _ words: String, _ mark: Mark, title: String? = nil, icon: String? = nil,
                      button: String = "Open") -> some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: icon ?? page.icon).frame(width: 22).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(title ?? page.title)
                Text(words).settingsFont(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            Image(systemName: mark == .good ? "checkmark.circle.fill" : mark == .attention ? "exclamationmark.circle.fill" : "circle")
                .foregroundStyle(mark == .good ? Color.green : mark == .attention ? Color.orange : Color.secondary.opacity(0.6))
                .accessibilityLabel(mark == .good ? "Fine" : mark == .attention ? "Have a look" : "Off")
            Button(button) { captain.settingsTab = page.rawValue }
        }
    }
}

struct GeneralPage: View {
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                Picker("Text size", selection: $prefs.textSize) {
                    Text("Small").tag(12.0)
                    Text("Medium").tag(13.0)
                    Text("Large").tag(15.0)
                    Text("Larger").tag(17.0)
                }
                SettingNote("For Captain's window and for these settings.")
            } header: {
                SettingHeader("Look")
            }
            Section {
                LaunchAtLogin()
            } header: {
                SettingHeader("Starting")
            }
        }
        .formStyle(.grouped)
    }
}

struct ConnectionTab: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                TextField("Flight Deck address", text: $prefs.deckURL, prompt: Text("http://localhost:25080"))
                    .textFieldStyle(.roundedBorder)
                if captain.connected {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.seal.fill").foregroundStyle(.green)
                        VStack(alignment: .leading, spacing: 2) {
                            if let me = captain.me {
                                Text("Connected as \(me.user.name.isEmpty ? me.user.email : me.user.name) to \(me.deck.name)")
                                Text("\(me.agents.count) agent\(me.agents.count == 1 ? "" : "s") · captures go to \(me.screen?.folder ?? "screen-clips")")
                                    .settingsFont(.note).foregroundStyle(.secondary)
                            } else if let err = captain.meError {
                                Text(err).foregroundStyle(.orange)
                            } else {
                                Text("Connected")
                            }
                        }
                        Spacer()
                        Button("Disconnect") { captain.disconnect() }
                    }
                } else if let p = captain.pairing {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Approve this code in Flight Deck (a browser window opened):")
                        Text(p.code)
                            .font(.system(size: 26, weight: .semibold, design: .monospaced))
                            .tracking(4)
                            .foregroundStyle(accent)
                            .textSelection(.enabled)
                        HStack {
                            ProgressView().controlSize(.small)
                            Text("Waiting for the approval…").foregroundStyle(.secondary)
                            Spacer()
                            Button("Open it again") {
                                if let url = URL(string: prefs.deckBase + p.approve_path) { NSWorkspace.shared.open(url) }
                            }
                            Button("Cancel") { captain.cancelPairing() }
                        }
                    }
                } else {
                    HStack {
                        Text("Not connected").foregroundStyle(.secondary)
                        Spacer()
                        Button("Connect") { captain.connect() }
                            .buttonStyle(.borderedProminent).tint(accent)
                            .disabled(prefs.deckBase.isEmpty)
                    }
                }
                if !captain.pairState.isEmpty && captain.pairing == nil {
                    Text(captain.pairState).settingsFont(.note).foregroundStyle(.orange)
                }
            } header: {
                SettingHeader("Your Flight Deck")
            } footer: {
                SettingNote("Captain asks the deck for a connection; you approve it there, signed in. The app gets a token of its own — remove it any time in Flight Deck → Connections → Browser.")
            }
            if captain.connected, let agents = captain.me?.agents, !agents.isEmpty {
                Section {
                    Picker("Agent", selection: $prefs.agentSlug) {
                        ForEach(AgentList.groups(agents)) { group in
                            Section(group.state.title) {
                                ForEach(group.agents) { a in Text(a.name).tag(a.slug) }
                            }
                        }
                    }
                    SettingNote("Read again from Flight Deck each time this page opens. You can also choose another one in Captain's window, for one request.")
                } header: {
                    SettingHeader("Your requests go to")
                }
            }
        }
        .formStyle(.grouped)
        .task { if captain.connected { await captain.refreshMe() } }
    }
}

struct LaunchAtLogin: View {
    @State private var on = SMAppService.mainApp.status == .enabled
    @State private var problem: String?

    var body: some View {
        VStack(alignment: .leading) {
            SettingToggle("Open Captain when I log in", note: "It waits in the menu bar until you call it.", isOn: Binding(get: { on }, set: { want in
                do {
                    if want { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
                    on = want
                    problem = nil
                } catch {
                    problem = error.localizedDescription
                }
            }))
            if let problem { Text(problem).settingsFont(.note).foregroundStyle(.orange) }
        }
    }
}

struct TriggerTab: View {
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                Picker("Hold this key", selection: $prefs.holdKey) {
                    ForEach(HoldKey.allCases) { k in Text(k.label).tag(k) }
                }
                if prefs.holdKey != .off {
                    HStack {
                        Text("For")
                        Slider(value: $prefs.holdSeconds, in: 0.5...5, step: 0.5)
                        Text(String(format: "%.1f s", prefs.holdSeconds)).monospacedDigit().frame(width: 44, alignment: .trailing)
                    }
                }
            } header: {
                SettingHeader("Hold a key")
            } footer: {
                VStack(alignment: .leading, spacing: 6) {
                    SettingNote("Hold the key alone: a ring by the pointer fills, then Captain opens. Any other key cancels it.")
                    if prefs.holdKey == .fn {
                        MoreAbout("Shortcuts with fn keep working, since any other key cancels the hold. If the 🌐 key also opens emoji or dictation, set System Settings → Keyboard → “Press 🌐 key to” → Do Nothing.", label: "If fn does something else too")
                    }
                }
            }
            Section {
                SettingToggle("Show a floating Captain button",
                              note: "Click it, or the Captain icon in the menu bar, to ask about what's on screen. Drag it anywhere.",
                              isOn: $prefs.floatingButton)
            } header: {
                SettingHeader("Or click a button")
            }
            Section {
                SettingNote("While Captain is open, keep holding the key and talk: letting go ends it (set Voice → Listen when Captain opens).")
            } header: {
                SettingHeader("Hold to talk")
            }
        }
        .formStyle(.grouped)
    }
}

struct CaptureTab: View {
    @EnvironmentObject var prefs: Prefs

    var body: some View {
        Form {
            Section {
                SettingToggle("The window's text", note: "What the front window says, as far as the app shares it.", isOn: $prefs.includeScreenText)
                SettingToggle("What's under the pointer", note: "The thing you point at when you call Captain.", isOn: $prefs.includePointer)
                SettingToggle("Read the picture when an app doesn't share its text",
                              note: "Text is read off a picture of the window (OCR). Needs Screen Recording.", isOn: $prefs.ocrFallback)
            } header: {
                SettingHeader("Read")
            } footer: {
                SettingNote("The selection always goes first — it's what you mean; the rest is context. Each piece shows as a chip you can switch off before sending.")
            }
            Section {
                SettingToggle("Copy the selection when the app doesn't share it",
                              note: "Presses ⌘C for you and puts your clipboard back as it was.", isOn: $prefs.copyFallback)
            } header: {
                SettingHeader("Selection")
            }
            Section {
                Picker("Screenshot", selection: $prefs.screenshotMode) {
                    ForEach(ScreenshotMode.allCases) { m in Text(m.label).tag(m) }
                }
                SettingNote("The agent sees the picture too. Needs Screen Recording (Permissions).")
            } header: {
                SettingHeader("Screenshot")
            }
        }
        .formStyle(.grouped)
    }
}

struct VoiceTab: View {
    @EnvironmentObject var prefs: Prefs
    @ObservedObject private var speaker = Speaker.shared
    @State private var deckVoice: VoiceInfo?
    private let locales = VoiceInput.locales()

    private var deckNote: String {
        guard prefs.speakWith == .deck else { return "This Mac's own voice makes the sound; nothing leaves the Mac for it." }
        guard let info = deckVoice else { return "Flight Deck's voice needs Soniox connected there; without it this Mac's own voice speaks." }
        return info.connected
            ? "Flight Deck makes the sound with your Soniox connection: the line that is spoken goes to Soniox."
            : "Your Flight Deck has no Soniox connection (Connections → Soniox), so this Mac's own voice speaks."
    }

    private var earNote: String {
        guard prefs.hearWith == .deck else {
            return "Apple's speech recognition. Not every language works offline; with “Only on this Mac” off, Apple may process the audio."
        }
        let usual = "What you say goes to Soniox through your Flight Deck, with its Soniox connection, while you speak; the language is a hint, others are understood too. If Soniox can't listen, this Mac's own recognition does."
        guard let info = deckVoice else { return usual }
        if info.listens != true { return "Your Flight Deck needs an update before it can do this; until then this Mac's own recognition listens." }
        if !info.connected { return "Your Flight Deck has no Soniox connection (Connections → Soniox), so this Mac's own recognition listens." }
        return usual
    }

    var body: some View {
        Form {
            Section {
                Picker("Microphone", selection: $prefs.voiceMode) {
                    ForEach(VoiceMode.allCases) { m in Text(m.label).tag(m) }
                }
                SettingToggle("Send when I stop talking", note: "Otherwise your words wait in the task box for you to send.", isOn: $prefs.voiceAutoSend)
                    .disabled(prefs.voiceMode == .off)
            } header: {
                SettingHeader("Say the task")
            } footer: {
                MoreAbout("Hold the key until the ring is full, then talk: let go right away, or keep holding while you talk. Your words go into the task box as you speak; a pause ends it, and so does letting go after you said something. With “Send when I stop talking”, that also sends it.")
            }
            Section {
                Picker("Speak", selection: $prefs.speakMode) {
                    ForEach(SpeakMode.allCases) { m in Text(m.label).tag(m) }
                }
                SettingToggle("Also say what the agent is doing", note: "Its short notes while it works, not only how it ended.", isOn: $prefs.speakSteps)
                    .disabled(prefs.speakMode == .never)
                Picker("Voice", selection: $prefs.speakWith) {
                    ForEach(SpeakWith.allCases) { w in Text(w.label).tag(w) }
                }
                .disabled(prefs.speakMode == .never)
                if prefs.speakWith == .deck, let info = deckVoice, info.connected {
                    Picker("Flight Deck's voice", selection: $prefs.speakVoice) {
                        Text("The usual one (\(info.voice))").tag("")
                        ForEach(info.voices, id: \.self) { v in Text(v).tag(v) }
                    }
                    .disabled(prefs.speakMode == .never)
                }
                SettingToggle("Stop talking when I speak", note: "With headphones on. Through speakers Captain would hear itself, so there it stays off.", isOn: $prefs.speakInterrupt)
                    .disabled(prefs.speakMode == .never || prefs.voiceMode == .off)
                HStack {
                    Button(speaker.speaking ? "Stop" : "Try it") {
                        speaker.speaking ? speaker.stop() : speaker.say("This is how Captain sounds when a task is done.", kind: .sample)
                    }
                    if speaker.speaking || !speaker.through.isEmpty {
                        Text(speaker.through == "deck" ? "Flight Deck's voice" : (speaker.through == "mac" ? "This Mac's voice" : "…"))
                            .settingsFont(.note).foregroundStyle(.secondary)
                    }
                }
                if let problem = speaker.problem {
                    Text(problem).settingsFont(.note).foregroundStyle(.orange)
                }
            } header: {
                SettingHeader("Hear how it went")
            } footer: {
                VStack(alignment: .leading, spacing: 6) {
                    SettingNote("One short sentence when a task ends or waits for you, two at most; the whole answer stays in Captain's window. Esc stops the voice. " + deckNote)
                    MoreAbout("With “Also say what the agent is doing”, you hear its short notes while it works. Esc stops the voice, for the rest of that task's notes too. With “Stop talking when I speak” and headphones on, the microphone listens while Captain tells how a task ended (when your dictation language is the answer's), and what you say then is put in the message box for you to send; through speakers it would hear Captain itself, so there it stays off: hold the key or click the mic to speak up. A question on the Mac is answered with a click, never by voice.")
                }
            }
            Section {
                Picker("Speech to text", selection: $prefs.hearWith) {
                    ForEach(HearWith.allCases) { h in Text(h.label).tag(h) }
                }
                Picker("Language", selection: $prefs.voiceLocale) {
                    Text("This Mac's (\(Locale.current.identifier))").tag("")
                    ForEach(locales, id: \.identifier) { l in
                        Text(Locale.current.localizedString(forIdentifier: l.identifier) ?? l.identifier).tag(l.identifier)
                    }
                }
                Toggle(prefs.hearWith == .deck ? "If this Mac has to listen instead: no audio leaves it" : "Only on this Mac (no audio leaves it)",
                       isOn: $prefs.onDeviceSpeech)
                SettingNote(earNote)
            } header: {
                SettingHeader("Speech to text")
            }
        }
        .formStyle(.grouped)
        .disabled(false)
        .task { deckVoice = try? await Captain.shared.deck.voiceInfo() }
    }
}

struct PermissionsTab: View {
    @State private var tick = 0
    private let timer = Timer.publish(every: 1.5, on: .main, in: .common).autoconnect()

    var body: some View {
        Form {
            Section {
                row("Accessibility", "Read the screen's text, the selection and the held key.",
                    ScreenReader.trusted, ask: { ScreenReader.askForTrust() }, pane: .accessibility)
                row("Screen Recording", "Screenshots, and reading text off the screen (OCR).",
                    ScreenImage.allowed, ask: { ScreenImage.askForPermission() }, pane: .screen)
                row("Microphone", "Saying the task.", VoiceInput.micAllowed,
                    ask: { AVCaptureDevice.requestAccess(for: .audio) { _ in } }, pane: .microphone)
                row("Speech Recognition", "Turning what you say into text on this Mac (with Soniox: only when it can't listen).", VoiceInput.speechAllowed,
                    ask: { SFSpeechRecognizer.requestAuthorization { _ in } }, pane: .speech)
            } footer: {
                SettingNote("“Allow…” asks macOS and opens the right page of System Settings; switch Captain on there. "
                            + (AppSignature.current.keepsPermissions
                               ? "An update keeps what you allowed."
                               : "This build isn't signed with a Developer ID, so a new build of the app asks again."))
            }
            .id(tick)
            Section {
                SettingNote("Screen Recording takes effect after Captain restarts.")
                Button("Restart Captain") {
                    let path = Bundle.main.bundlePath
                    let task = Process()
                    task.launchPath = "/bin/sh"
                    task.arguments = ["-c", "sleep 0.6; open \"\(path)\""]
                    try? task.run()
                    NSApp.terminate(nil)
                }
            }
        }
        .formStyle(.grouped)
        .onReceive(timer) { _ in tick += 1 }
    }

    private func row(_ name: String, _ why: String, _ ok: Bool, ask: @escaping () -> Void, pane: Permissions.Pane) -> some View {
        HStack(alignment: .top) {
            Image(systemName: ok ? "checkmark.circle.fill" : "circle.dashed")
                .foregroundStyle(ok ? .green : .orange)
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                Text(why).settingsFont(.note).foregroundStyle(.secondary)
            }
            Spacer()
            if !ok {
                Button("Allow…") {
                    ask()
                    Permissions.open(pane)
                }
            }
        }
    }
}

// ── Hands: may agents use this Mac ───────────────────────────────────

struct HandsTab: View {
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var link = HandsLink.shared

    private var linkColor: Color {
        switch link.state {
        case .connected: return .green
        case .connecting, .waiting: return .orange
        case .denied: return .red
        case .off, .noDeck: return .gray
        }
    }

    private func chooseFilesFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = store.filesURL.deletingLastPathComponent()
        panel.prompt = "Use this folder"
        panel.message = "Files from your agents are saved here, and an agent may take what is in this folder without asking."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if let why = HandsStore.badFilesFolder(url) {
            let alert = NSAlert()
            alert.messageText = "That folder can't be used"
            alert.informativeText = why
            alert.runModal()
            return
        }
        store.filesFolder = (url.path as NSString).abbreviatingWithTildeInPath
    }

    var body: some View {
        Form {
            Section {
                SettingToggle("Agents can use this Mac",
                              note: "Your own agents read and work the apps here: click, type, open. Off: none of them can, and this Mac isn't on your Flight Deck's list.",
                              isOn: $store.on)
                HStack(spacing: 6) {
                    Circle().fill(linkColor).frame(width: 8, height: 8)
                    Text(link.state.words).settingsFont(.callout).foregroundStyle(.secondary)
                }
            } footer: {
                MoreAbout("Off: no agent reads or works anything here, and this Mac isn't on your Flight Deck's list for agents. On: your own agents can, app by app — the first time one wants an app, this Mac asks you (unless you let them use any app without asking). Anything that can't be taken back (send, delete, pay, install…) needs your yes: for that one step, for 30 minutes, or always. Unless you switch that question off. Password managers, System Settings, the system's own prompts, Captain's windows and your Flight Deck are never theirs. Esc twice stops an agent.")
            }
            if let w = store.working {
                Section {
                    HStack {
                        Text("\(store.label(w.agent)) \(w.paused ? "is paused in" : "is working in") \(w.app)")
                        Spacer()
                        if w.paused { Button("Go on") { HandsLink.shared.goOn(w.agent) } }
                        Button("Stop") { store.stop(w.agent) }
                    }
                } header: {
                    SettingHeader("Now")
                }
            }
            if !store.stopped.isEmpty {
                Section {
                    ForEach(store.stopped, id: \.self) { agent in
                        HStack {
                            Text(store.label(agent))
                            Spacer()
                            Button("Let it again") { store.letAgain(agent) }
                        }
                    }
                } header: {
                    SettingHeader("Stopped")
                }
            }
            Section {
                SettingToggle("Any app, without asking for each",
                              note: "Off: the first time an agent wants an app, this Mac asks you.", isOn: $store.anyApp)
                if store.on, store.anyApp {
                    SettingNote("Your agents use any app without the “let it use this app?” question. Still asked: anything that can't be taken back (unless you switch that off below). Still asked, app by app: apps that run commands, and any task that didn't start at this Mac (away mode). An app you answered Never for stays never.", tone: .orange)
                }
                SettingToggle("Terminal and scripting apps too",
                              note: "Apps that run commands. They are asked for app by app, whatever the switch above says.", isOn: $store.terminals)
            } header: {
                SettingHeader("Which apps")
            }
            .disabled(!store.on)
            Section {
                SettingToggle("Don't ask before steps that can't be taken back",
                              note: "Send, delete, pay, install. Off: each of those needs your yes, once, for 30 minutes or always.",
                              isOn: Binding(get: { store.noAsk }, set: { want in
                    if want {
                        // Said twice: this is the switch that takes the last question away.
                        let alert = NSAlert()
                        alert.alertStyle = .critical
                        alert.messageText = "Let your agents send, delete, pay and install without asking?"
                        alert.informativeText = "With this on, an agent presses anything in the apps it may use — Send, Delete, Buy, Install, OK in a warning — without asking you first. What it did without asking is written in the record (Settings › Apps and record). You can stop an agent with Esc twice.\n\nStill asked: a task that didn't start at this Mac (away mode), and opening a file that runs. Password managers, System Settings and the system's own prompts stay off limits."
                        alert.addButton(withTitle: "Keep asking")
                        alert.addButton(withTitle: "Don't ask")
                        guard alert.runModal() == .alertSecondButtonReturn else { return }
                    }
                    store.noAsk = want
                }))
                if store.on, store.noAsk {
                    SettingNote("Your agents send, delete, pay and install without asking you first. Still asked: a task that didn't start at this Mac (away mode), opening a file that runs, and taking a file from outside the folder for files. The record says what went without a question.", tone: .red)
                }
            } header: {
                SettingHeader("Questions")
            }
            .disabled(!store.on)
            Section {
                SettingToggle("Bring the window an agent works in to the front",
                              note: store.front
                                ? "You see what it is doing. It waits while you are typing. To go on working in another window meanwhile, switch this off."
                                : "Agents work windows where they are, also behind others. An app comes to the front only for a click with the pointer, and goes back after it.",
                              isOn: $store.front)
                Picker("Pointer speed", selection: $store.pointerSpeed) {
                    ForEach(PointerSpeed.allCases) { s in Text(s.label).tag(s) }
                }
                .pickerStyle(.segmented)
                SettingNote("How fast an agent moves the pointer to what it clicks or drags. Normal takes 1 to 1.6 seconds a move; slow is half that speed, fast one and a half times. The pointer stays where the agent left it.")
            } header: {
                SettingHeader("While it works")
            }
            .disabled(!store.on)
            Section {
                SettingToggle("Agents can pass files",
                              note: "An agent sends a file to this Mac, or takes one from the folder below.", isOn: $store.files)
                if store.on, store.files {
                    HStack(spacing: 8) {
                        Text((store.filesURL.path as NSString).abbreviatingWithTildeInPath)
                            .settingsFont(.callout).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Choose…") { chooseFilesFolder() }
                        Button("Show") {
                            try? FileManager.default.createDirectory(at: store.filesURL, withIntermediateDirectories: true)
                            NSWorkspace.shared.open(store.filesURL)
                        }
                    }
                }
            } header: {
                SettingHeader("Files")
            } footer: {
                if store.on, store.files {
                    MoreAbout("Files your agents send to this Mac are saved in this folder, and an agent may take what is in it without asking. For a file anywhere else you are asked, also when other questions are switched off; a longer yes is for one folder, and never for hidden files. Keys, sign-ins and what apps keep in the Library are never passed. A file can be 8 MB at most.", label: "What can be passed")
                }
            }
            .disabled(!store.on)
        }
        .formStyle(.grouped)
    }
}

/// Turbo: short requests done the quick way.
struct TurboPage: View {
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var prefs = Prefs.shared

    var body: some View {
        Form {
            if !store.on {
                Section {
                    HandsOffNote()
                }
            }
            Section {
                SettingToggle("Do short requests the quick way",
                              note: "What you ask in a few words (“click Sheet3”, “fill this in and save”) is done in seconds. Anything bigger goes to the agent as before.",
                              isOn: $prefs.turbo)
                SettingToggle("Check progress with Jev",
                              note: "Jev says whether the request is done and on track. Needs a Jev key in your Flight Deck; without one your agent's model checks.",
                              isOn: $prefs.turboJev)
                    .disabled(!prefs.turbo)
                Picker("Pictures for Jev", selection: $prefs.turboPictures) {
                    ForEach(TurboPictures.allCases) { Text($0.label).tag($0) }
                }
                .disabled(!prefs.turbo || !prefs.turboJev)
                if store.on, prefs.turbo, prefs.turboJev, prefs.turboPictures != .off {
                    SettingNote(prefs.turboPictures == .send
                         ? "After the steps, a picture of the window they were done in goes to Jev (TypeSafe's service, outside your Flight Deck) with the check. A picture shows everything in the window, also what you didn't ask about. Jev's reading of pictures is still a preview. Needs Screen Recording allowed for Captain."
                         : "After the steps, your agent's model looks at a picture of the window and Jev gets its description, never the picture. A few seconds slower. The agent needs a model that sees pictures, and Captain needs Screen Recording allowed.",
                         tone: .orange)
                }
            } footer: {
                MoreAbout("On: what you ask in a few words (“click Sheet3”, “fill this in and save”) is done in seconds. Your agent's model plans the steps from the window alone, without its long conversation, and its closing sentence is checked against what really ran. Anything bigger (writing, files, the web, a judgement) goes to the agent as before, and so does everything while your privacy gate is on. The questions this Mac asks you stay the same, and Esc twice still stops it. Jev is told your request and what the steps answered, and says whether it is done and on track; it needs a Jev key in your Flight Deck. Without one, your agent's model does that check.")
            }
            .disabled(!store.on)
        }
        .formStyle(.grouped)
    }
}

/// The live view: pictures of the window an agent is working, for windows that don't wait.
struct LiveViewPage: View {
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var prefs = Prefs.shared
    @ObservedObject private var link = HandsLink.shared

    var body: some View {
        Form {
            if !store.on {
                Section {
                    HandsOffNote()
                }
            }
            Section {
                SettingToggle("Send pictures of the window an agent is working",
                              note: "For windows that don't wait, like a game. The agent chooses its next move from descriptions of the last few pictures.",
                              isOn: $prefs.liveView)
                Picker("A picture", selection: $prefs.liveEvery) {
                    ForEach(LiveView.paces, id: \.self) { pace in
                        Text(pace <= 0 ? "As fast as they are described" : pace == 1 ? "Every second" : "Every \(pace.formatted()) s").tag(pace)
                    }
                }
                .disabled(!prefs.liveView)
                Picker("The agent goes by the last", selection: $prefs.liveKeep) {
                    ForEach(LiveView.keeps, id: \.self) { Text("\($0) pictures").tag($0) }
                }
                .disabled(!prefs.liveView)
                if store.on, prefs.liveView {
                    SettingNote(!link.deckLive && link.state.isConnected ? "Your Flight Deck doesn't take a live view yet: it needs an update."
                                : link.liveWords.isEmpty ? "Nothing is going out now: pictures go only while an agent is working a window here." : link.liveWords,
                                tone: link.liveWords.hasPrefix("Sending") ? .orange : .secondary)
                }
            } footer: {
                MoreAbout("For windows that don't wait, like a game. While an agent's run is working a window here, a picture of that window goes to your Flight Deck every so often. Your agent's model describes each one, apart from the agent's turn, and the agent chooses its next move from the last few descriptions instead of asking for a picture and waiting. Every picture is a call to the agent's model, so a faster pace costs more; a picture in which nothing changed costs nothing. Only the window being worked is pictured, never while you use it yourself, and no picture is kept. Needs Screen Recording allowed for Captain and a model that sees pictures; off while your privacy gate is on.", label: "How this works, and what it costs")
            }
            .disabled(!store.on)
        }
        .formStyle(.grouped)
    }
}

/// Said at the top of a page whose switches do nothing while agents can't use this Mac.
struct HandsOffNote: View {
    @EnvironmentObject var captain: Captain

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "hand.raised").foregroundStyle(.orange)
            Text("Agents can't use this Mac now, so nothing on this page does anything yet.")
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            Button("Open Hands") { captain.settingsTab = SettingsPage.hands.rawValue }
        }
    }
}

struct AwayPage: View {
    @ObservedObject private var store = HandsStore.shared
    @ObservedObject private var link = HandsLink.shared

    var body: some View {
        Form {
            if !store.on {
                Section {
                    HandsOffNote()
                }
            }
            Section {
                SettingToggle("Away mode",
                              note: "On: a task you send from your phone, or one on a schedule, can use this Mac, and its questions also go to your phone.",
                              isOn: Binding(get: { store.away }, set: { store.setAway($0) }))
                Picker("Stays on for", selection: $store.awayHours) {
                    Text("1 hour").tag(1.0)
                    Text("4 hours").tag(4.0)
                    Text("8 hours").tag(8.0)
                    Text("24 hours").tag(24.0)
                    Text("Until I turn it off").tag(0.0)
                }
                .disabled(store.away)
                SettingToggle("Keep the display awake while it is on",
                              note: "A locked Mac can't be worked. This keeps it from locking by itself, and leaves it open to anyone who walks up to it.",
                              isOn: $store.awayKeepAwake)
                if case .connected = link.state, !link.deckAway {
                    Text("Your Flight Deck is older and doesn't know away mode yet: until it is updated, questions stay on this Mac and a task from your phone isn't told apart from one you start here.")
                        .settingsFont(.callout).foregroundStyle(.orange)
                }
                if store.away, let until = store.awayUntil, until < Date.distantFuture {
                    Text("On until \(until.formatted(date: .omitted, time: .shortened)).").settingsFont(.callout).foregroundStyle(.secondary)
                }
            } footer: {
                MoreAbout("Off: a task you send from your phone, or one that runs on a schedule, doesn't touch this Mac, and questions are asked only here. On: such a task can use this Mac, and each question also goes to your phone through Flight Deck — from there you can say “Only now” or “Not now” for an app, and “Allow this once” or “Don't” for something that can't be taken back, and allow either for the next 30 minutes or always. “Never” is still said here. Apps that run commands are never used for a task that didn't start at the Mac. It can only be turned on here, and turns itself off after the time you chose. A locked Mac can't be worked: keeping the display awake keeps it from locking by itself — and leaves it open to anyone who walks up to it.")
            }
            .disabled(!store.on)
        }
        .formStyle(.grouped)
    }
}

/// What you answered for each app, and what agents did here lately.
struct HandsRecordPage: View {
    @ObservedObject private var store = HandsStore.shared

    private struct Row: Identifiable {
        let agent: String
        let app: String
        let answer: String
        var id: String { agent + "\n" + app }
    }

    private var rows: [Row] {
        store.answers.keys.sorted().flatMap { agent in
            (store.answers[agent] ?? [:]).keys.sorted().map { Row(agent: agent, app: $0, answer: store.answers[agent]?[$0] ?? "") }
        }
    }

    /// Longer answers that still hold.
    private var longer: [LastingYes] {
        store.lasting.filter { store.holds($0) }.sorted { $0.id < $1.id }
    }

    var body: some View {
        Form {
            Section {
                if rows.isEmpty, longer.isEmpty {
                    Text("No agent has asked for an app yet.").foregroundStyle(.secondary)
                }
                ForEach(rows, id: \.id) { row in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.names[row.app] ?? row.app)
                            Text(store.label(row.agent)).settingsFont(.note).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(row.answer == "always" ? "Always" : "Never")
                            .foregroundStyle(row.answer == "always" ? Color.green : Color.orange)
                        Button("Forget") { store.set(row.agent, row.app, name: "", nil) }
                    }
                }
                ForEach(longer) { y in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(y.app)
                            Text("\(store.label(y.agent)) · \(y.words)").settingsFont(.note).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(HandsGate.howLong(y.until).capitalized).foregroundStyle(Color.green)
                        Button("Forget") { store.forget(y) }
                    }
                }
            } header: {
                SettingHeader("Your answers")
            } footer: {
                SettingNote("“Forget” takes an answer back: the next time that agent wants the app, or to do that, this Mac asks you again. Stopping an agent ends what you allowed it for 30 minutes.")
            }
            Section {
                if store.log.isEmpty {
                    Text("Nothing yet.").foregroundStyle(.secondary)
                }
                ForEach(store.log.suffix(12).reversed()) { line in
                    HStack(alignment: .top) {
                        Text(line.at, style: .time).settingsFont(.note).foregroundStyle(.secondary)
                        Text((line.agent.isEmpty ? "" : store.label(line.agent) + ": ") + line.words)
                            .settingsFont(.note)
                            .foregroundStyle(line.refused ? Color.orange : Color.primary)
                    }
                }
            } header: {
                SettingHeader("Recent")
            }
        }
        .formStyle(.grouped)
    }
}
