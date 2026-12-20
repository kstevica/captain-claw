import AppKit
import SwiftUI

// Hands plan H7a: what the person sees of a recording.
//
//   · while recording: a small strip at the top of the screen with the step
//     count, the last step in words, and Stop;
//   · after Stop: the steps to look over — remove one, add an instruction to
//     one, write a step in their own words, say where a value that differs
//     each time comes from — then a name, and Save. Nothing has left the Mac
//     until Save;
//   · Settings › Recordings: the recordings kept on the deck, each with Run
//     (which agent, the values it asks for, what is different this time).

@MainActor
final class RecordingUI: NSObject, NSWindowDelegate {
    static let shared = RecordingUI()

    private var strip: NSPanel?
    private var review: NSWindow?
    /// Told when a recording begins or ends (the menu-bar icon shows it).
    var onChange: (() -> Void)?

    var recording: Bool { Recorder.shared.on }

    func start() {
        guard !Recorder.shared.on else { return }
        guard ScreenReader.trusted else {
            ScreenReader.askForTrust()
            return
        }
        if let open = review {
            // What was recorded last is still waiting to be saved or discarded: that first.
            NSApp.activate(ignoringOtherApps: true)
            open.makeKeyAndOrderFront(nil)
            return
        }
        Recorder.shared.start()
        showStrip()
        onChange?()
    }

    func stop() {
        guard Recorder.shared.on else { return }
        let steps = Recorder.shared.stop()
        strip?.orderOut(nil)
        onChange?()
        showReview(steps, left: Recorder.shared.left, full: Recorder.shared.full)
    }

    private func showStrip() {
        if strip == nil {
            let p = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 420, height: 40),
                            styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView], backing: .buffered, defer: false)
            p.level = .statusBar
            p.isMovableByWindowBackground = true
            p.hidesOnDeactivate = false
            p.isReleasedWhenClosed = false
            p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            p.backgroundColor = .clear
            p.isOpaque = false
            p.hasShadow = true
            let host = NSHostingController(rootView: RecordStrip { [weak self] in self?.stop() })
            host.sizingOptions = [.preferredContentSize]
            p.contentViewController = host
            p.contentView?.wantsLayer = true
            p.contentView?.layer?.cornerRadius = 12
            p.contentView?.layer?.masksToBounds = true
            strip = p
        }
        if let screen = NSScreen.main, let p = strip {
            let vf = screen.visibleFrame
            p.setFrameOrigin(NSPoint(x: vf.midX - p.frame.width / 2, y: vf.maxY - p.frame.height - 8))
        }
        strip?.orderFrontRegardless()
    }

    private func showReview(_ steps: [RecStep], left: [String: Int], full: Bool) {
        let model = ReviewModel(steps: steps, left: left, full: full)
        model.onDone = { [weak self] saved in
            let mine = self?.review
            self?.review = nil
            mine?.close()
            // Only what this review held is dropped: never a recording begun since.
            if !Recorder.shared.on { Recorder.shared.discard() }
            if saved {
                Captain.shared.settingsTab = "recordings"
                Captain.shared.openSettings?()
            }
        }
        let host = NSHostingController(rootView: ReviewView(model: model).environmentObject(Captain.shared))
        let w = NSWindow(contentViewController: host)
        w.title = "New recording"
        w.styleMask = [.titled, .closable, .resizable]
        w.isReleasedWhenClosed = false
        w.setContentSize(NSSize(width: 620, height: 600))
        w.center()
        w.delegate = self
        review = w
        NSApp.activate(ignoringOtherApps: true)
        w.makeKeyAndOrderFront(nil)
    }

    func windowWillClose(_ notification: Notification) {
        // Closed without saving: what was recorded is dropped, never sent.
        if (notification.object as? NSWindow) === review {
            review = nil
            if !Recorder.shared.on { Recorder.shared.discard() }
        }
    }
}

// ── While recording ──────────────────────────────────────────────────

struct RecordStrip: View {
    @ObservedObject private var rec = Recorder.shared
    let stop: () -> Void

    private var shown: Int { rec.steps.filter { $0.kind != "open" }.count }

    var body: some View {
        HStack(spacing: 10) {
            Circle().fill(Color.red).frame(width: 10, height: 10)
            VStack(alignment: .leading, spacing: 1) {
                Text(rec.full ? "Recording is full (\(Recorder.maxSteps) steps) — press Stop"
                     : shown == 0 ? "Recording — do it as you usually do" : "Recording — \(shown) step\(shown == 1 ? "" : "s")")
                    .font(.system(size: 12, weight: .semibold))
                Text(rec.full ? "What you do now isn't noted any more."
                     : rec.steps.last?.sentence ?? "Passwords are never recorded. Nothing leaves this Mac until you save.")
                    .font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1).truncationMode(.tail)
            }
            Spacer(minLength: 8)
            Button("Stop", action: stop).keyboardShortcut(.none)
        }
        .padding(.horizontal, 12).padding(.vertical, 7)
        .frame(width: 420)
        .background(VisualEffect().ignoresSafeArea())
    }
}

// ── Looking the steps over ───────────────────────────────────────────

@MainActor
final class ReviewModel: ObservableObject {
    @Published var steps: [RecStep]
    @Published var name = ""
    @Published var about = ""
    @Published var noteOpen: Set<String> = []
    @Published var saving = false
    @Published var error: String?
    let left: [String: Int]
    let full: Bool
    var onDone: ((Bool) -> Void)?
    private var added = 0

    init(steps: [RecStep], left: [String: Int], full: Bool = false) {
        self.steps = steps
        self.left = left
        self.full = full
    }

    /// Steps still to be written by the person (the recorder couldn't say them): left out unless they are.
    var unwritten: Int { steps.filter { $0.fill && $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.count }

    var canSave: Bool {
        !name.trimmingCharacters(in: .whitespaces).isEmpty && !saving
            && steps.contains { !($0.kind == "do" && $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }
    }

    func remove(_ id: String) { steps.removeAll { $0.id == id } }

    func move(_ id: String, by d: Int) {
        guard let i = steps.firstIndex(where: { $0.id == id }), steps.indices.contains(i + d) else { return }
        steps.swapAt(i, i + d)
    }

    func addWords(after id: String? = nil) {
        added += 1
        let s = RecStep(id: "w\(added)", kind: "do")
        if let id, let i = steps.firstIndex(where: { $0.id == id }) {
            steps.insert(s, at: i + 1)
        } else {
            steps.append(s)
        }
    }

    func save(with deck: DeckClient) {
        guard canSave else { return }
        saving = true
        error = nil
        let body = Recorder.payload(name: name.trimmingCharacters(in: .whitespaces), about: about, steps: steps)
        Task {
            do {
                _ = try await deck.saveRecording(body)
                saving = false
                onDone?(true)
            } catch {
                saving = false
                self.error = error.localizedDescription
            }
        }
    }
}

struct ReviewView: View {
    @ObservedObject var model: ReviewModel
    @EnvironmentObject var captain: Captain

    private var leftOut: String {
        model.left.sorted { $0.key < $1.key }
            .map { "\($0.value) thing\($0.value == 1 ? "" : "s") you did in \($0.key)" }.joined(separator: ", ")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if model.steps.isEmpty {
                Text("Nothing was recorded.").font(.headline)
                Text("Captain notes presses, ticks, what a field reads when you leave it, pop-up choices, menu commands and shortcuts, in apps that tell the Mac what they show.")
                    .foregroundStyle(.secondary)
                if !model.left.isEmpty {
                    Text("Not recorded: \(leftOut). Agents never use \(model.left.count == 1 ? "that app" : "those apps").")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                HStack { Spacer(); Button("Close") { model.onDone?(false) } }
            } else {
                TextField("Name — what this is, as you'd ask for it (“Monthly invoice”)", text: $model.name)
                    .textFieldStyle(.roundedBorder)
                TextField("About it: when to use it, what to watch for (optional)", text: $model.about, axis: .vertical)
                    .lineLimit(1...3).textFieldStyle(.roundedBorder)
                if model.unwritten > 0 {
                    Label("\(model.unwritten) step\(model.unwritten == 1 ? "" : "s") couldn't be named: say in your own words what to do there. Left empty, \(model.unwritten == 1 ? "it isn't" : "they aren't") saved.",
                          systemImage: "pencil.line").font(.callout).foregroundStyle(.orange)
                }
                if model.full {
                    Label("The recording was full at \(Recorder.maxSteps) steps: what you did after that isn't in it.",
                          systemImage: "exclamationmark.triangle").font(.callout).foregroundStyle(.orange)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(model.steps.enumerated()), id: \.element.id) { n, step in
                            StepRow(n: n + 1, step: binding(step.id), model: model)
                        }
                        Button {
                            model.addWords()
                        } label: {
                            Label("Add a step in your own words", systemImage: "plus")
                        }
                        .buttonStyle(.borderless).padding(.top, 4)
                    }
                    .padding(.vertical, 2)
                }
                .frame(minHeight: 220)
                if !model.left.isEmpty {
                    Text("Not recorded: \(leftOut). Agents never use \(model.left.count == 1 ? "that app" : "those apps").")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let e = model.error { Text(e).font(.callout).foregroundStyle(.red) }
                Divider()
                HStack {
                    Text(captain.connected
                         ? "Nothing has left this Mac. Save sends these steps to your Flight Deck."
                         : "Connect Captain to your Flight Deck to save (Settings › Flight Deck).")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Discard") { model.onDone?(false) }
                    Button(model.saving ? "Saving…" : "Save recording") { model.save(with: captain.deck) }
                        .keyboardShortcut(.defaultAction)
                        .disabled(!model.canSave || !captain.connected)
                }
            }
        }
        .padding(16)
        .frame(minWidth: 560, minHeight: 420)
    }

    private func binding(_ id: String) -> Binding<RecStep> {
        Binding(
            get: { model.steps.first { $0.id == id } ?? RecStep(id: id, kind: "do") },
            set: { new in if let i = model.steps.firstIndex(where: { $0.id == id }) { model.steps[i] = new } }
        )
    }
}

struct StepRow: View {
    let n: Int
    @Binding var step: RecStep
    @ObservedObject var model: ReviewModel

    private var noteShown: Bool { !step.note.isEmpty || model.noteOpen.contains(step.id) }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Text("\(n).").monospacedDigit().foregroundStyle(.secondary).frame(width: 26, alignment: .trailing)
            VStack(alignment: .leading, spacing: 4) {
                if step.kind == "do" {
                    if !step.hint.isEmpty {
                        Text(step.hint).font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                    }
                    TextField("What to do here, in your own words", text: $step.text, axis: .vertical)
                        .lineLimit(1...4).textFieldStyle(.roundedBorder)
                } else {
                    Text(step.sentence).fixedSize(horizontal: false, vertical: true)
                    if !step.place.isEmpty {
                        Text(step.place).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                    }
                    if step.kind == "type" && step.secret {
                        Text("When this runs the agent stops here and asks you to type it. Keys pressed in a secret field aren't seen by anyone: if you pressed Return there, add that as a step in your own words.")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    if step.takesValue {
                        Picker("", selection: $step.ask) {
                            Text("The same every time").tag("")
                            Text("Ask me before it starts").tag("before")
                            Text("Ask me at this step").tag("during")
                            Text("The agent decides").tag("agent")
                        }
                        .labelsHidden().pickerStyle(.menu).frame(maxWidth: 220, alignment: .leading)
                    }
                    if noteShown {
                        TextField("Your instruction for this step (what you mean beyond what you pressed)", text: $step.note, axis: .vertical)
                            .lineLimit(1...3).textFieldStyle(.roundedBorder).font(.callout)
                    }
                }
            }
            Spacer(minLength: 4)
            HStack(spacing: 2) {
                if step.kind != "do" && step.kind != "open" && !noteShown {
                    icon("text.bubble", "Add an instruction") { model.noteOpen.insert(step.id) }
                }
                icon("arrow.up", "Earlier") { model.move(step.id, by: -1) }
                icon("arrow.down", "Later") { model.move(step.id, by: 1) }
                icon("trash", "Remove this step") { model.remove(step.id) }
            }
        }
        .padding(.vertical, 3)
    }

    private func icon(_ name: String, _ help: String, _ action: @escaping () -> Void) -> some View {
        Button(action: action) { Image(systemName: name) }
            .buttonStyle(.borderless).help(help).accessibilityLabel(help)
    }
}

// ── Settings › Recordings ────────────────────────────────────────────

struct RecordingsTab: View {
    @EnvironmentObject var captain: Captain
    @ObservedObject private var rec = Recorder.shared
    @State private var items: [RecordingInfo] = []
    @State private var loading = false
    @State private var error: String?
    @State private var running: RecordingInfo?
    @State private var removing: RecordingInfo?

    var body: some View {
        Form {
            Section {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Show it once, an agent does it again").settingsFont(.header)
                        Text(rec.on ? "Recording now — press Stop in the strip at the top of the screen."
                             : "Press Record, do the thing in your apps, press Stop. You look the steps over before anything is saved.")
                            .settingsFont(.callout).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button(rec.on ? "Stop" : "Record") {
                        if rec.on { RecordingUI.shared.stop() } else { RecordingUI.shared.start() }
                    }
                }
            } footer: {
                MoreAbout("Noted: presses, ticks, what a field reads when you leave it, pop-up choices, menu commands, shortcuts — each by the name of the thing, not its place. Never noted: your keystrokes, anything typed into a password field, anything in a password manager, System Settings or the system's own prompts. A recording gives an agent no more than it has: when it runs, every step still asks what this Mac asks (the app, and a yes before what can't be taken back).", label: "What is noted, and what never is")
            }
            Section {
                if !captain.connected {
                    Text("Connect Captain to your Flight Deck to keep and run recordings.").foregroundStyle(.secondary)
                } else if loading && items.isEmpty {
                    Text("Loading…").foregroundStyle(.secondary)
                } else if items.isEmpty {
                    Text("None yet.").foregroundStyle(.secondary)
                }
                ForEach(items) { r in
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(r.name)
                            Text(detail(r)).settingsFont(.note).foregroundStyle(.secondary).lineLimit(2)
                        }
                        Spacer()
                        Button("Run…") { running = r }
                        Button("Delete") { removing = r }
                    }
                }
                if let error { Text(error).settingsFont(.callout).foregroundStyle(.red) }
            } header: {
                SettingHeader("Your recordings")
            }
        }
        .formStyle(.grouped)
        .task { await load() }
        .sheet(item: $running) { r in
            RunSheet(rec: r) { running = nil }.environmentObject(captain)
        }
        .confirmationDialog("Delete “\(removing?.name ?? "")”?", isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } })) {
            Button("Delete", role: .destructive) {
                if let r = removing { Task { await delete(r) } }
            }
            Button("Keep", role: .cancel) { removing = nil }
        } message: {
            Text("The recording and its runs' history are removed from your Flight Deck. What its runs made stays in screen-clips.")
        }
    }

    private func detail(_ r: RecordingInfo) -> String {
        var parts = ["\(r.steps) step\(r.steps == 1 ? "" : "s")"]
        if let apps = r.apps, !apps.isEmpty { parts.append(apps.prefix(4).joined(separator: ", ")) }
        if let n = r.runs, n > 0 { parts.append("ran \(n) time\(n == 1 ? "" : "s")") }
        if let a = r.about, !a.isEmpty { parts.append(a) }
        return parts.joined(separator: " · ")
    }

    private func load() async {
        guard captain.connected else { return }
        loading = true
        defer { loading = false }
        do {
            items = try await captain.deck.recordings()
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func delete(_ r: RecordingInfo) async {
        removing = nil
        do {
            try await captain.deck.deleteRecording(r.id)
            await load()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

/// Who does it, with which values, and what is different this time.
struct RunSheet: View {
    let rec: RecordingInfo
    let close: () -> Void
    @EnvironmentObject var captain: Captain
    @ObservedObject private var hands = HandsStore.shared
    @State private var slug = ""
    @State private var values: [String: String] = [:]
    @State private var note = ""
    @State private var busy = false
    @State private var error: String?
    @State private var asked = false

    private var agents: [Agent] { captain.me?.agents ?? [] }
    private var asks: [RecordingAsk] { rec.asks ?? [] }
    private var ready: Bool {
        !slug.isEmpty && !busy && asks.allSatisfy { !(values[$0.id] ?? "").trimmingCharacters(in: .whitespaces).isEmpty }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Run “\(rec.name)”").font(.headline)
            if agents.isEmpty {
                Text(!asked || captain.loadingMe ? "Still loading your agents…"
                     : captain.meError ?? "You have no agents yet: make one in Flight Deck, then run this.")
                    .foregroundStyle(.secondary)
            } else {
                Picker("Agent", selection: $slug) {
                    ForEach(AgentList.groups(agents)) { group in
                        Section(group.state.title) {
                            ForEach(group.agents) { a in Text(a.name).tag(a.slug) }
                        }
                    }
                }
            }
            ForEach(asks) { a in
                if let options = a.options, options.count >= 2 {
                    Picker(a.label, selection: Binding(get: { values[a.id] ?? "" }, set: { values[a.id] = $0 })) {
                        Text("Choose…").tag("")
                        ForEach(options, id: \.self) { Text($0).tag($0) }
                    }
                } else {
                    TextField(a.label, text: Binding(get: { values[a.id] ?? "" }, set: { values[a.id] = $0 }),
                              prompt: Text((a.was ?? "").isEmpty ? a.label : "When recorded: \(a.was ?? "")"))
                        .textFieldStyle(.roundedBorder)
                }
            }
            TextField("What's different this time (optional)", text: $note, axis: .vertical)
                .lineLimit(1...3).textFieldStyle(.roundedBorder)
            if let during = rec.asks_during, !during.isEmpty {
                Text("It will ask you on the way for: \(during.joined(separator: ", ")).").font(.caption).foregroundStyle(.secondary)
            }
            if !hands.on {
                Label("Agents can't use this Mac right now (Settings › Hands). The agent will say so and stop.", systemImage: "hand.raised")
                    .font(.caption).foregroundStyle(.orange)
            }
            if let error { Text(error).font(.callout).foregroundStyle(.red) }
            HStack {
                Spacer()
                Button("Cancel", action: close).keyboardShortcut(.cancelAction)
                Button(busy ? "Starting…" : "Run") { run() }.keyboardShortcut(.defaultAction).disabled(!ready)
            }
        }
        .padding(18)
        .frame(width: 440)
        .onAppear {
            if slug.isEmpty { slug = captain.agent?.slug ?? "" }
            Task {
                if agents.isEmpty { await captain.refreshMe() }
                asked = true
            }
        }
        .onChange(of: captain.me?.agents.count ?? 0) { _ in
            if slug.isEmpty { slug = captain.agent?.slug ?? "" }
        }
    }

    private func run() {
        busy = true
        error = nil
        Task {
            do {
                try await captain.runRecording(rec, agent: slug, inputs: values, note: note)
                busy = false
                close()
            } catch {
                busy = false
                self.error = error.localizedDescription
            }
        }
    }
}
