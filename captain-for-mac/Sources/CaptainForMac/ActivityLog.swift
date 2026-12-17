import SwiftUI

// What the agent is doing, in the panel: the same story the web chat tells.
// The deck sends a run's events as they come (the agent's own words, its
// steps, "Calling LLM (…)" each time the model starts to think); this makes
// lines of them, and the one line for now: “Scout is thinking…”.

struct ActivityLog: Equatable {
    struct Line: Equatable, Identifiable {
        enum Kind: Equatable { case words, step, note }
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
}

struct ActivityLines: View {
    let lines: [ActivityLog.Line]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(lines) { l in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: l.kind == .words ? "text.bubble" : l.kind == .step ? "circle.fill" : "minus")
                        .font(.system(size: l.kind == .step ? 4 : 9))
                        .offset(y: l.kind == .step ? -3 : 0)
                        .frame(width: 12)
                        .foregroundStyle(.tertiary)
                    Text(l.times > 1 ? "\(l.text) ×\(l.times)" : l.text)
                        .font(.callout)
                        .italic(l.kind == .words)
                        .foregroundStyle(l.kind == .words ? .primary : .secondary)
                        .lineLimit(l.kind == .words ? 4 : 2)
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
