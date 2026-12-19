import AppKit
import SwiftUI

// A check of Captain's window off the screen (debug builds only): the window is given a size, filled with
// little and with a lot, and has to be that size still; a picture of each state is written to look at.
//
//   CaptainForMac --panel-picture <folder>

@MainActor
enum PanelCheck {
    static func run(_ args: [String]) {
        guard let i = args.firstIndex(of: "--panel-picture"), i + 1 < args.count else {
            FileHandle.standardError.write(Data("--panel-picture <folder>\n".utf8))
            exit(2)
        }
        let folder = URL(fileURLWithPath: args[i + 1])
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let captain = Captain.shared
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: PanelSize.width, height: PanelSize.usual),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        window.backgroundColor = .windowBackgroundColor
        let host = NSHostingController(rootView: PanelView().environmentObject(captain).environmentObject(Prefs.shared))
        host.sizingOptions = []
        window.contentViewController = host

        func spin(_ seconds: TimeInterval) {
            let until = Date().addingTimeInterval(seconds)
            while Date() < until { RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.02)) }
        }
        var failed: [[String: String]] = []
        var passed = 0
        func check(_ name: String, _ ok: Bool, _ note: String = "") {
            if ok { passed += 1 } else { failed.append(["check": name, "note": note]) }
        }
        /// The window at *height*, in the state *set* leaves it in: is it still that size once it has been laid out?
        func state(_ name: String, height: CGFloat, _ set: () -> Void) {
            window.setContentSize(NSSize(width: PanelSize.width, height: height))
            set()
            spin(0.6)
            let size = window.frame.size
            check("\(name): the window is the size it was given", size.width == PanelSize.width && size.height == height, "\(size)")
            guard let view = window.contentView, let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
            view.cacheDisplay(in: view.bounds, to: rep)
            if let png = rep.representation(using: .png, properties: [:]) {
                try? png.write(to: folder.appendingPathComponent("\(name).png"))
            }
        }
        func ev(_ kind: String, _ text: String, _ tool: String? = nil, words: Bool = false) -> RunEvent {
            var e = RunEvent(kind: kind, text: text, tool: tool)
            if words { e.narration = true }
            return e
        }
        let many: [RunEvent] = [ev("status", "Sent to Scout")] + (1...14).flatMap { n in
            [ev("status", "Calling LLM (m) · 1,200 ctx tokens…"), ev("status", "Step \(n): pressing the next one and looking at what it did.", words: true),
             ev("activity", "Pressed the point (\(n * 10), \(n * 20))", "mac")]
        }
        let long = (1...30).map { "Line \($0) of the answer, which is long enough to need scrolling in a window that keeps its height." }.joined(separator: "\n\n")

        state("compose", height: PanelSize.usual) { captain.phase = .compose }
        state("compose-short", height: PanelSize.least) { captain.phase = .compose }
        state("compose-tall", height: 820) { captain.phase = .compose }
        state("running", height: PanelSize.usual) {
            captain.asked = "Do the thing in this window"
            captain.events = many
            captain.eventTimes = many.indices.map { Date().addingTimeInterval(Double($0) * 7 - 400) }
            captain.startedAt = Date().addingTimeInterval(-400)
            captain.phase = .running
        }
        state("finished-long", height: PanelSize.usual) {
            captain.answer = long
            captain.phase = .finished
        }
        state("finished-short-window", height: PanelSize.least) {}
        state("finished-little", height: 700) {
            captain.events = Array(many.prefix(3))
            captain.answer = "Done."
        }
        // The log as it would be copied, from this state (nothing goes to the clipboard here).
        let log = ActivityLog.text(asked: captain.asked, events: many, times: captain.eventTimes, startedAt: captain.startedAt, agent: "",
                                   about: "", answer: long, receipt: nil, error: nil, running: false)
        try? log.write(to: folder.appendingPathComponent("log.txt"), atomically: true, encoding: .utf8)
        check("the copied log has every line of the run", log.components(separatedBy: "\n").filter { $0.contains("  Pressed the point") }.count == 14
                && log.contains("Line 30 of the answer"))
        check("a run has a log to copy; a window with no run has none", captain.hasLog && { captain.phase = .compose; return !captain.hasLog }())
        let report: [String: Any] = ["ok": failed.isEmpty, "passed": passed, "failed": failed, "folder": folder.path]
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
        exit(failed.isEmpty ? 0 : 1)
    }
}
