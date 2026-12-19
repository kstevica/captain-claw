import SwiftUI

// What the agent is doing, in the panel: the same story the web chat tells.
// The deck sends a run's events as they come (the agent's own words, its
// steps, "Calling LLM (…)" each time the model starts to think); this makes
// lines of them, and the one line for now: “Scout is thinking…”.

struct ActivityLog: Equatable {
    struct Line: Equatable, Identifiable {
        /// The agent's words, a step of its, a note of the deck's, and what the person added meanwhile.
        enum Kind: Equatable { case words, step, note, said }
        let id: Int
        let kind: Kind
        var text: String
        /// The same step several times in a row is one line.
        var times = 1
    }

    var lines: [Line] = []
    /// What is happening now, without the dots: “Scout is thinking”.
    var now: String
    /// Tool calls: what the agent only wrote is never counted as a step.
    var steps = 0

    private static let tools: [String: String] = [
        "mac": "Working on your Mac", "web_search": "Searching the web", "web_fetch": "Reading a web page", "web_get": "Reading a web page",
        "read": "Reading a file", "write": "Writing a file", "edit": "Editing a file", "vfs": "Looking through your files",
        "image_vision": "Looking at the picture", "image_ocr": "Reading text in a picture", "ocr_image": "Reading text in a picture",
        "pdf_extract": "Reading a PDF", "docx_extract": "Reading a document", "xlsx_extract": "Reading a spreadsheet",
        "xlsx": "Building a spreadsheet", "docx": "Writing a document", "browser": "Browsing the web", "shell": "Running a command",
        "ask_user": "Waiting for your answer", "insights": "Checking its notes", "datastore": "Checking its tables",
    ]

    /// “Calling LLM (model) · 51,689 ctx tokens…”: the model was asked. With ⚡ in front its answer has begun.
    private static func model(_ text: String) -> (is: Bool, writing: Bool) {
        let writing = text.unicodeScalars.first?.value == 0x26A1
        let bare = text.drop { !$0.isLetter }
        return (bare.hasPrefix("Calling LLM"), writing)
    }

    init(_ events: [RunEvent], agent: String) {
        let who = agent.isEmpty ? "Captain" : agent
        now = "Sent — waiting for \(who)"
        for (i, e) in events.enumerated() {
            let text = e.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if e.kind == "said" {
                if !text.isEmpty { lines.append(Line(id: i, kind: .said, text: text)) }
                continue
            }
            let model = Self.model(text)
            if model.is {
                now = model.writing ? "\(who) is writing" : "\(who) is thinking"
                continue
            }
            if text.lowercased().hasPrefix("thinking") { now = "\(who) is thinking"; continue }
            if e.kind == "activity" {
                let tool = e.tool ?? ""
                // “Running: mac” says no more than the tool's name.
                let plain = text.isEmpty || text == "Running: \(tool)" || text == "Using \(tool)"
                let said = plain ? (Self.tools[tool] ?? "Using \(tool.replacingOccurrences(of: "_", with: " "))") : text
                steps += 1
                now = "\(who) is on it"
                if let last = lines.last, last.kind == .step, last.text == said {
                    lines[lines.count - 1].times += 1
                } else {
                    lines.append(Line(id: i, kind: .step, text: said))
                }
            } else if e.narration == true {
                lines.append(Line(id: i, kind: .words, text: text))
                now = "\(who) is on it"
            } else if !text.isEmpty {
                lines.append(Line(id: i, kind: .note, text: text))
                if text.hasPrefix("Sent to") { now = "\(who) is thinking" }
                if text.hasPrefix("Stopping") { now = "Stopping" }
            }
        }
    }

    /// “Worked through 4 steps”, for the folded line once it is over.
    var summary: String { steps == 0 ? "No steps recorded" : "Worked through \(steps) step\(steps == 1 ? "" : "s")" }

    /// A run as text, for the clipboard: what was asked, every line as it came with how far into the run it was
    /// (minutes:seconds), then the answer. Nothing is shortened and nothing is folded: also each time the model
    /// was asked, which the window only shows as “is thinking”.
    static func text(asked: String, events: [RunEvent], times: [Date], startedAt: Date, agent: String, about: String,
                     answer: String, receipt: String?, error: String?, running: Bool, now: Date = Date()) -> String {
        let who = agent.isEmpty ? "Captain" : agent
        func at(_ i: Int) -> String {
            guard i < times.count else { return "     " }
            let s = max(0, Int(times[i].timeIntervalSince(startedAt)))
            return String(format: "%2d:%02d", s / 60, s % 60)
        }
        /// A line of several lines keeps them, under its first.
        func laid(_ text: String) -> String { text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\n", with: "\n       ") }
        let day = DateFormatter()
        day.locale = Locale(identifier: "en_US_POSIX")
        day.dateFormat = "yyyy-MM-dd HH:mm:ss"
        var out = ["Captain for Mac: log of a run", "Agent: \(who)"]
        if !about.isEmpty { out.append("About: \(about)") }
        out.append("Started: \(day.string(from: startedAt))")
        if running {
            out.append("Still running after \(Working.time(now.timeIntervalSince(startedAt)))")
        } else if let last = times.last {
            out.append("Last line after \(Working.time(last.timeIntervalSince(startedAt)))")
        }
        out.append("")
        out.append("Asked: \(laid(asked.trimmingCharacters(in: .whitespacesAndNewlines)))")
        out.append("")
        for (i, e) in events.enumerated() {
            let text = e.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let line: String
            if e.kind == "said" {
                guard !text.isEmpty else { continue }
                line = "You added: \(text)"
            } else if e.kind == "activity" {
                let tool = e.tool ?? ""
                let plain = text.isEmpty || text == "Running: \(tool)" || text == "Using \(tool)"
                let label = tools[tool] ?? "Using \(tool.replacingOccurrences(of: "_", with: " "))"
                line = plain ? (tool.isEmpty ? label : "\(label) (\(tool))") : text
            } else if e.narration == true {
                line = "\(who): \(text)"
            } else {
                guard !text.isEmpty else { continue }
                line = text
            }
            out.append("\(at(i))  \(laid(line))")
        }
        if events.isEmpty { out.append("(no lines came)") }
        out.append("")
        let said = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        out.append(said.isEmpty ? (running ? "No answer yet." : "No answer.") : (running ? "Answer so far:\n" : "Answer:\n") + said)
        if let receipt, !receipt.isEmpty { out.append("\nOn this Mac, by Captain's count: \(receipt)") }
        if let error, !error.isEmpty { out.append("\nProblem: \(error)") }
        return out.joined(separator: "\n") + "\n"
    }

    /// What the person adds while the agent works, as the panel shows it and as the deck says what became of it.
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func ev(_ kind: String, _ text: String, _ tool: String? = nil) -> RunEvent { RunEvent(kind: kind, text: text, tool: tool) }
        // The log of a run, as it goes to the clipboard.
        let t0 = Date(timeIntervalSince1970: 1_800_000_000)
        var words = ev("status", "Pressing the first one.\nThen the next.")
        words.narration = true
        let run = [ev("status", "Sent to Scout"), ev("status", "Calling LLM (m) · 1,200 ctx tokens…"), ev("activity", "Running: mac", "mac"),
                   ev("activity", "Running: mac", "mac"), words, ev("said", "And make it bold"), ev("activity", "Pressed “OK”", "mac")]
        let when = [0, 2, 31, 65, 66, 70, 3725].map { t0.addingTimeInterval($0) }
        let copied = text(asked: " Make it red\n", events: run, times: when, startedAt: t0, agent: "Scout", about: "Notes — List",
                          answer: "Done.\nIt is red.", receipt: "2 steps done", error: nil, running: false)
        let rows = copied.components(separatedBy: "\n")
        add("the log of a run is every line as it came, with how far into the run it was",
            rows.contains(" 0:00  Sent to Scout") && rows.contains(" 0:02  Calling LLM (m) · 1,200 ctx tokens…")
                && rows.filter { $0.hasSuffix("Working on your Mac (mac)") } == [" 0:31  Working on your Mac (mac)", " 1:05  Working on your Mac (mac)"]
                && rows.contains(" 1:10  You added: And make it bold") && rows.contains("62:05  Pressed “OK”"), note: copied)
        add("…with what was asked, the agent's own words whole, the answer and Captain's count",
            rows.contains("Asked: Make it red") && rows.contains(" 1:06  Scout: Pressing the first one.") && rows.contains("       Then the next.")
                && copied.contains("Answer:\nDone.\nIt is red.\n") && copied.contains("On this Mac, by Captain's count: 2 steps done")
                && rows.contains("Agent: Scout") && rows.contains("About: Notes — List") && rows.contains("Last line after 62m 5s"))
        let early = text(asked: "Make it red", events: Array(run.prefix(1)), times: [], startedAt: t0, agent: "", about: "", answer: "",
                         receipt: nil, error: "The deck didn't answer", running: true, now: t0.addingTimeInterval(9))
        add("…and a run still going, or one that failed, says so",
            early.contains("Still running after 9s") && early.contains("No answer yet.") && early.contains("Problem: The deck didn't answer")
                && early.contains("       Sent to Scout") && early.contains("Agent: Captain") && !early.contains("About:"), note: early)
        let log = ActivityLog([ev("status", "Sent to Scout"), ev("activity", "Running: mac", "mac"), ev("said", "And make it bold"),
                               ev("said", "Calling LLM is what I wrote"), ev("activity", "Running: mac", "mac")], agent: "Scout")
        add("what the person added while the agent works is a line of its own, between the steps",
            log.lines.map(\.kind) == [.note, .step, .said, .said, .step] && log.lines[2].text == "And make it bold" && log.steps == 2,
            note: "\(log.lines.map(\.text))")
        add("…whatever its words are, and it is never taken for what the agent is doing", log.lines[3].text == "Calling LLM is what I wrote" && log.now == "Scout is on it")
        let back = try? JSONDecoder().decode(RunState.self, from: Data(##"{"status":"done","events":[{"kind":"said","text":"In blue"}],"next":1,"done":true,"unsaid":["In blue"]}"##.utf8))
        let older = try? JSONDecoder().decode(RunState.self, from: Data(##"{"status":"done","events":[],"next":0,"done":true}"##.utf8))
        add("a run's end says what was added and never read; a deck from before says nothing of it",
            back?.unsaid == ["In blue"] && back?.events.first?.kind == "said" && older != nil && older?.unsaid == nil)
        let now = try? JSONDecoder().decode(SayResult.self, from: Data(##"{"ok":true,"taken":"now"}"##.utf8))
        let over = try? JSONDecoder().decode(SayResult.self, from: Data(##"{"ok":false,"taken":"over"}"##.utf8))
        add("the deck's word on an added message is read", now?.taken == "now" && now?.ok == true && over?.taken == "over" && over?.ok == false)
        return out
    }
}

struct ActivityLines: View {
    let lines: [ActivityLog.Line]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(lines) { l in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: l.kind == .words ? "text.bubble" : l.kind == .step ? "circle.fill"
                          : l.kind == .said ? "arrow.turn.down.right" : "minus")
                        .font(.system(size: l.kind == .step ? 4 : 9))
                        .offset(y: l.kind == .step ? -3 : 0)
                        .frame(width: 12)
                        .foregroundStyle(.tertiary)
                    Text(l.kind == .said ? "You added: \(l.text)" : l.times > 1 ? "\(l.text) ×\(l.times)" : l.text)
                        .font(.callout)
                        .italic(l.kind == .words)
                        .foregroundStyle(l.kind == .words || l.kind == .said ? .primary : .secondary)
                        .lineLimit(l.kind == .words || l.kind == .said ? 4 : 2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .textSelection(.enabled)
    }
}

/// While the agent works: its last lines, and what it is doing now.
struct Working: View {
    let events: [RunEvent]
    let agent: String
    let startedAt: Date
    /// When the last event came: how long the step of now has taken.
    let lastAt: Date
    let now: Date
    /// Earlier lines go under one press, so the panel stays small.
    static let shown = 6
    @State private var all = false

    var body: some View {
        let log = ActivityLog(events, agent: agent)
        VStack(alignment: .leading, spacing: 8) {
            if log.lines.count > Self.shown {
                Button(all ? "Show fewer" : "\(log.lines.count - Self.shown) earlier") { all.toggle() }
                    .buttonStyle(.borderless).font(.caption)
            }
            ActivityLines(lines: all ? log.lines : Array(log.lines.suffix(Self.shown)))
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(Self.line(log.now, for: now.timeIntervalSince(lastAt)))
                    .lineLimit(1).truncationMode(.tail).foregroundStyle(.secondary)
                Spacer()
                Text(Self.time(now.timeIntervalSince(startedAt))).font(.caption.monospacedDigit()).foregroundStyle(.tertiary)
            }
        }
    }

    /// A long step says how long it has taken: “Scout is thinking… 42s”.
    static func line(_ what: String, for seconds: TimeInterval) -> String {
        seconds < 8 ? "\(what)…" : "\(what)… \(time(seconds))"
    }

    static func time(_ seconds: TimeInterval) -> String {
        let s = max(0, Int(seconds))
        return s < 60 ? "\(s)s" : "\(s / 60)m \(s % 60)s"
    }
}

/// When it is over: one line, with the rest under it.
struct ActivityFold: View {
    let events: [RunEvent]
    let agent: String
    @State private var open = false

    var body: some View {
        let log = ActivityLog(events, agent: agent)
        if log.lines.contains(where: { $0.kind != .note }) {
            VStack(alignment: .leading, spacing: 6) {
                Button { open.toggle() } label: {
                    HStack(spacing: 4) {
                        Text(log.summary)
                        Text(open ? "· Hide" : "· See what happened")
                        Image(systemName: open ? "chevron.up" : "chevron.down").font(.system(size: 8))
                    }
                    .font(.caption).foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                if open { ActivityLines(lines: log.lines) }
            }
        }
    }
}
