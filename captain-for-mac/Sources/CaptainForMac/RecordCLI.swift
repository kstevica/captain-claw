import AppKit
import ApplicationServices

// Hands plan H7a: the recorder's self-test (debug builds only).
//
//   CaptainForMac --selftest-record [--out recording.json] [--verbose]
//
// Opens the test window in a process of its own, does things in it the way a
// person's hand would change it, tells the recorder what the mouse and the
// keyboard did, and checks the steps it noted — and that each thing it named
// is found again by that name by the hands. --out writes a short, clean
// recording of the test window as the deck takes it (checks/record_check.py
// gives it to a real agent to do again).

enum RecordCLI {
    static func selftest(_ args: [String]) {
        HandsProbe.tool(windows: true) {
            var checks: [[String: Any]] = []
            let verbose = args.contains("--verbose")
            func check(_ name: String, _ ok: Bool, note: String = "") {
                var c: [String: Any] = ["check": name, "ok": ok]
                if !note.isEmpty, verbose || !ok { c["note"] = note }
                checks.append(c)
            }
            func finish(_ error: String? = nil) {
                let failed = checks.filter { ($0["ok"] as? Bool) != true }.compactMap { $0["check"] as? String }
                var report: [String: Any] = ["ok": error == nil && failed.isEmpty, "passed": checks.count - failed.count,
                                             "failed": failed, "checks": checks]
                if let error { report["error"] = error }
                print(Probe.json(report))
                fflush(stdout)
            }
            guard ScreenReader.trusted else { finish("Accessibility isn't allowed for this binary"); exit(2) }
            guard !ScreenLock.locked else { finish("the screen is locked: unlock it and run this again"); exit(2) }

            let statePath = NSTemporaryDirectory() + "captain-fixture-\(ProcessInfo.processInfo.processIdentifier).json"
            try? FileManager.default.removeItem(atPath: statePath)
            let wasFront = NSWorkspace.shared.frontmostApplication
            let proc = Process()
            proc.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            proc.arguments = ["--fixture", "--state", statePath]
            do { try proc.run() } catch { finish("couldn't start the fixture"); exit(2) }
            func cleanUp() {
                proc.terminate()
                try? FileManager.default.removeItem(atPath: statePath)
            }
            let pid = proc.processIdentifier
            func state() -> [String: Any] {
                guard let d = FileManager.default.contents(atPath: statePath),
                      let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return [:] }
                return o
            }
            var t = 0.0
            while state().isEmpty, t < 8 { await HandsCLI.nap(0.05); t += 0.05 }
            guard !state().isEmpty else { cleanUp(); finish("the fixture never came up"); exit(2) }
            await HandsCLI.nap(0.9)
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await HandsCLI.nap(0.5) }
            guard let fixture = NSRunningApplication(processIdentifier: pid) else { cleanUp(); finish("the fixture is gone"); exit(2) }
            let appName = fixture.localizedName ?? ""

            // The hands, to change the test window as a person's hand would (nothing of the person's is kept or asked).
            let store = HandsStore(defaults: nil)
            store.on = true
            store.front = false          // the test window stays behind: the person may be working
            let asker = ScriptAsker()
            let gate = HandsGate(store: store, agent: "Test agent", asker: asker, decks: ["http://deck.invalid:25080"])
            gate.once.insert(HandsGate.key(fixture))
            let s = HandsSession(gate: gate)
            func act(_ d: [String: Any]) async -> [String: Any] {
                var d = d
                if d["app"] == nil { d["app"] = "pid:\(pid)" }
                return await s.run(d)
            }
            func ok(_ r: [String: Any]) -> Bool { (r["ok"] as? Bool) == true }

            let appEl = AXUIElementCreateApplication(pid)
            func window() -> AXUIElement? {
                AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first { (AX.string($0, kAXTitleAttribute) ?? "") == "Captain hands fixture" }
            }
            /// A control of the test window, by its name and the app's word for its kind.
            func el(_ label: String, _ role: String) -> AXUIElement? {
                guard let win = window() else { return nil }
                let w = ElementWalker(viewport: ScreenReader.viewport(of: win), detail: true, all: true, budget: 2.5, maxNodes: 20_000)
                w.walk(win)
                return w.elements.first { $0.role == role && $0.label == label }?.ax
            }
            func menuItem(_ path: [String]) -> AXUIElement? {
                guard let bar = AX.element(appEl, kAXMenuBarAttribute) else { return nil }
                var level = AX.elements(AX.attr(bar, kAXChildrenAttribute))
                var item: AXUIElement?
                for name in path {
                    guard let m = level.first(where: { (AX.string($0, kAXTitleAttribute) ?? "") == name }) else { return nil }
                    item = m
                    level = AX.elements(AX.attr(m, kAXChildrenAttribute)).first.map { AX.elements(AX.attr($0, kAXChildrenAttribute)) } ?? []
                }
                return item
            }
            func popupItem(_ title: String) -> AXUIElement? {
                guard let pop = popup() else { return nil }
                return AX.elements(AX.attr(pop, kAXChildrenAttribute)).flatMap { AX.elements(AX.attr($0, kAXChildrenAttribute)) }
                    .first { (AX.string($0, kAXTitleAttribute) ?? "") == title }
            }
            func popup() -> AXUIElement? {
                guard let win = window() else { return nil }
                let w = ElementWalker(viewport: ScreenReader.viewport(of: win), detail: true, all: true, budget: 2.5, maxNodes: 20_000)
                w.walk(win)
                return w.elements.first { $0.role == "AXPopUpButton" }?.ax
            }
            func set(_ e: AXUIElement, _ text: String) {
                AXUIElementSetAttributeValue(e, kAXValueAttribute as CFString, text as CFString)
            }
            /// The pop-up set as a hand would set it (the hands find it by what it shows now).
            func choose(_ option: String) async -> [String: Any] {
                let now = popup().flatMap { AX.string($0, kAXValueAttribute) } ?? "One"
                if now == option { return ["ok": true] }
                return await act(["action": "select", "find": now, "kind": "pop-up", "option": option])
            }
            let plainKey: (UInt16, String) = (0, "a")

            guard let button = el("Press me", "AXButton"), let tick = el("Tick me", "AXCheckBox"),
                  let name = el("Name", "AXTextField"), let secret = el("Password", "AXTextField"), let pop = popup() else {
                cleanUp(); finish("the test window doesn't show its controls"); exit(2)
            }

            let rec = Recorder()
            rec.terminalsOn = { false }

            // ── Not recording: nothing is noted ──
            rec.acted(on: button)
            rec.keyed(code: 11, flags: [.command], chars: "b", app: fixture)
            check("nothing is noted before Record", rec.steps.isEmpty && !rec.on)

            // ── A press, named as the outline names it ──
            rec.start(listen: false)
            check("Record: it is on, with no steps yet", rec.on && rec.steps.isEmpty)
            rec.acted(on: button)
            var st = rec.steps
            check("the first step in an app is preceded by bringing the app up",
                  st.count == 2 && st[0].kind == "open" && st[0].app == appName, note: st.map(\.sentence).joined(separator: " | "))
            check("a press names the button, its app and its window",
                  st.last?.kind == "press" && st.last?.role == "button" && st.last?.name == "Press me"
                    && st.last?.window == "Captain hands fixture" && st.last?.app == appName, note: st.last?.sentence ?? "")
            rec.acted(on: button, count: 2)
            st = rec.steps
            check("clicked again at once: the same step, a double-click", st.count == 2 && st.last?.double == true)
            rec.acted(on: AXUIElementCreateApplication(ProcessInfo.processInfo.processIdentifier))
            check("this app's own windows are never recorded", rec.steps.count == 2)

            // ── A tick: what the box reads after the click ──
            rec.acted(on: tick)
            _ = await act(["action": "tick", "find": "Tick me", "on": true])
            await HandsCLI.nap(0.8)
            st = rec.steps
            check("a tick says which way the box went", st.last?.kind == "tick" && st.last?.checked == true && st.last?.name == "Tick me",
                  note: st.last?.sentence ?? "")
            rec.acted(on: tick)
            _ = await act(["action": "tick", "find": "Tick me", "on": false])
            await HandsCLI.nap(0.8)
            check("and unticking is its own step", rec.steps.last?.kind == "tick" && rec.steps.last?.checked == false)

            // ── A field: read once, when the person leaves it ──
            var n = rec.steps.count
            rec.acted(on: name)
            check("a click into a field is no step yet", rec.steps.count == n)
            set(name, "Mira")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            check("typing is no step either: keys are not kept", rec.steps.count == n)
            rec.acted(on: button)
            st = rec.steps
            check("leaving the field notes what it reads, before the next step",
                  st.count == n + 2 && st[n].kind == "type" && st[n].value == "Mira" && st[n].name == "Name" && st[n].role == "text field"
                    && st[n + 1].kind == "press", note: st.suffix(2).map(\.sentence).joined(separator: " | "))
            n = rec.steps.count
            rec.acted(on: name)
            rec.acted(on: button)
            check("a field left as it was is no step", rec.steps.count == n + 1 && rec.steps.last?.kind == "press")

            // ── A secret field: that something was typed, never what ──
            n = rec.steps.count
            rec.acted(on: secret)
            set(secret, "hunter2")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            rec.acted(on: button)
            st = rec.steps
            let secretStep = st.count > n ? st[n] : nil
            check("a secret field: only that something was typed",
                  secretStep?.kind == "type" && secretStep?.secret == true && secretStep?.value == "" && secretStep?.role == "secret field",
                  note: secretStep?.sentence ?? "")
            n = rec.steps.count
            rec.acted(on: secret)
            rec.acted(on: button)
            check("a secret field only clicked into is no step", rec.steps.count == n + 1)

            // ── A pop-up: what it reads afterwards ──
            _ = await choose("One")
            n = rec.steps.count
            rec.acted(on: pop)
            check("opening a pop-up is no step yet", rec.steps.count == n)
            var r = await choose("Two")
            rec.acted(on: button)
            st = rec.steps
            check("a choice in a pop-up is noted with what it offers",
                  ok(r) && st.count == n + 2 && st[n].kind == "select" && st[n].value == "Two" && st[n].options.contains("Three")
                    && st[n].name.isEmpty && st[n].role == "pop-up",
                  note: st.suffix(2).map(\.sentence).joined(separator: " | "))
            n = rec.steps.count
            rec.acted(on: pop)
            rec.acted(on: button)
            check("a pop-up opened and left as it was is no step", rec.steps.count == n + 1)
            if let three = popupItem("Three") {
                n = rec.steps.count
                rec.chose(item: three)
                check("an item chosen in a pop-up's own menu is that pop-up's choice",
                      rec.steps.count == n + 1 && rec.steps.last?.kind == "select" && rec.steps.last?.value == "Three")
            } else {
                check("an item chosen in a pop-up's own menu is that pop-up's choice", true, note: "skipped: the pop-up lists no items while closed")
            }

            // ── A menu command, a shortcut ──
            if let bump = menuItem(["Fixture", "Bump"]) {
                rec.chose(item: bump)
                check("a menu command is noted by its place in the menu bar",
                      rec.steps.last?.kind == "menu" && rec.steps.last?.path == "Fixture › Bump", note: rec.steps.last?.sentence ?? "")
            } else {
                check("a menu command is noted by its place in the menu bar", false, note: "the test window's menu wasn't found")
            }
            if let top = menuItem(["Fixture"]) {
                n = rec.steps.count
                rec.chose(item: top)
                check("opening a menu chooses nothing", rec.steps.count == n)
            }
            rec.keyed(code: 11, flags: [.command], chars: "b", app: fixture)
            check("a shortcut is a step", rec.steps.last?.kind == "key" && rec.steps.last?.key == "cmd+b")
            rec.keyed(code: 1, flags: [.command, .shift], chars: "s", app: fixture)
            check("with its modifiers", rec.steps.last?.key == "shift+cmd+s")
            n = rec.steps.count
            rec.keyed(code: 48, flags: [.command], chars: "\t", app: fixture)
            check("switching apps with the keyboard is not one", rec.steps.count == n)

            // ── Return in a field; paste into a field ──
            n = rec.steps.count
            rec.acted(on: name)
            set(name, "Zora")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            rec.keyed(code: 36, flags: [], chars: "\r", app: fixture)
            st = rec.steps
            check("Return in a field: the field's text, then Return in that field",
                  st.count == n + 2 && st[n].kind == "type" && st[n].value == "Zora" && st[n + 1].kind == "key"
                    && st[n + 1].key == "return" && st[n + 1].name == "Name", note: st.suffix(2).map(\.sentence).joined(separator: " | "))
            n = rec.steps.count
            rec.acted(on: name)
            rec.keyed(code: 9, flags: [.command], chars: "v", app: fixture)
            set(name, "Pasted words")
            rec.acted(on: button)
            st = rec.steps
            check("a paste into a field is what the field ends up reading, not a shortcut",
                  st.count == n + 2 && st[n].kind == "type" && st[n].value == "Pasted words", note: st.suffix(2).map(\.sentence).joined(separator: " | "))

            // ── A secret field's keys are seen by nobody: how much it holds says something was typed ──
            n = rec.steps.count
            rec.acted(on: secret)
            set(secret, "a-longer-secret")
            rec.acted(on: button)
            st = rec.steps
            check("a secret field changed with no key seen is still noted, without its value",
                  st.count == n + 2 && st[n].kind == "type" && st[n].secret && st[n].value == "",
                  note: st.suffix(2).map(\.sentence).joined(separator: " | "))
            check("a field's name can say it is secret",
                  Recorder.soundsSecret("Password") && Recorder.soundsSecret("Card PIN") && Recorder.soundsSecret("API key")
                    && !Recorder.soundsSecret("Shipping address") && !Recorder.soundsSecret("Opinion") && !Recorder.soundsSecret("Name"))

            // ── Shortcuts that edit the text are part of what the field ends up reading ──
            n = rec.steps.count
            rec.acted(on: name)
            set(name, "draft")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            rec.keyed(code: 51, flags: [.command], chars: "\u{7f}", app: fixture)          // delete the line
            set(name, "final")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            rec.keyed(code: 123, flags: [.command, .shift], chars: "", app: fixture)       // select to the line's start
            rec.keyed(code: 6, flags: [.command, .shift], chars: "z", app: fixture)        // redo
            rec.acted(on: button)
            st = rec.steps
            check("deleting a line, selecting and redo inside a field are not steps: the field is read once",
                  st.count == n + 2 && st[n].kind == "type" && st[n].value == "final" && st[n + 1].kind == "press",
                  note: st.suffix(max(0, st.count - n)).map(\.sentence).joined(separator: " | "))
            check("a shortcut that isn't about the text is still a step",
                  !Recorder.editing([.command], "s", rich: false).yes && !Recorder.editing([.command], "b", rich: false).yes
                    && Recorder.editing([.command], "b", rich: true).changes && Recorder.editing([.control], "k", rich: false).changes
                    && !Recorder.editing([.command, .option], "v", rich: false).yes)

            // ── The keyboard goes to another app: the field is done with, never credited to that app ──
            if let other = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.finder").first {
                n = rec.steps.count
                rec.acted(on: name)
                set(name, "Before the switch")
                rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
                rec.switched(to: other.processIdentifier)
                st = rec.steps
                check("another app coming to the front notes the field they left",
                      st.count == n + 1 && st[n].kind == "type" && st[n].value == "Before the switch" && st[n].app == appName)
                rec.acted(on: name)
                set(name, "Again")
                rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
                rec.keyed(code: 123, flags: [], chars: "", app: other)                     // an arrow key, in the other app
                st = rec.steps
                check("a key in another app closes the field, and isn't that field's",
                      st.count == n + 2 && st[n + 1].kind == "type" && st[n + 1].value == "Again" && st[n + 1].app == appName,
                      note: st.suffix(max(0, st.count - n)).map(\.sentence).joined(separator: " | "))
            }

            // ── Apps no agent may use ──
            n = rec.steps.count
            if let sys = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.loginwindow").first {
                // Through the same doors a real click and a real key come in by.
                let before = rec.left.values.reduce(0, +)
                rec.acted(on: AXUIElementCreateApplication(sys.processIdentifier))
                check("a click in the system's own prompt is left out, and counted",
                      rec.steps.count == n && rec.left.values.reduce(0, +) == before + 1)
                rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: sys)
                rec.keyed(code: 1, flags: [.command], chars: "s", app: sys)
                rec.keyed(code: 36, flags: [], chars: "\r", app: sys)
                check("keys there too, shortcuts and Return included — one thing left out, not one per key",
                      rec.steps.count == n && rec.left.values.reduce(0, +) == before + 1)
            }
            check("a password manager is left out, and counted",
                  rec.skips(bundle: "com.apple.Passwords", name: "Passwords") && rec.left["Passwords"] == 1 && rec.steps.count == n)
            check("a terminal too, while the person keeps terminals off for agents", rec.skips(bundle: "com.apple.Terminal", name: "Terminal"))
            rec.terminalsOn = { true }
            check("and not when they have them on", !rec.skips(bundle: "com.apple.Terminal", name: "Terminal"))
            rec.terminalsOn = { false }

            // ── The monitor's own path: a real click event, and one this app made ──
            _ = await act(["action": "menu", "path": "Fixture > Float"])
            await HandsCLI.nap(0.5)
            func stamp(_ cg: CGEvent, marked: Bool) -> NSEvent? {
                cg.timestamp = CGEventTimestamp(ProcessInfo.processInfo.systemUptime * 1_000_000_000)
                if marked { cg.setIntegerValueField(.eventSourceUserData, value: Synth.mark) }
                return NSEvent(cgEvent: cg)
            }
            func click(_ pt: CGPoint, marked: Bool = false) -> NSEvent? {
                CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left).flatMap { stamp($0, marked: marked) }
            }
            if let win = window(), let wf = AX.frame(win), let bf = AX.frame(button),
               HandsOverlay.isTop(CGPoint(x: bf.midX, y: bf.midY), pid: pid, frame: wf) {
                let pt = CGPoint(x: bf.midX, y: bf.midY)
                await HandsCLI.nap(1.0)                    // not a double-click of the step before
                n = rec.steps.count
                click(pt, marked: true).map(rec.feed)
                check("a click this app made itself is not the person's", rec.steps.count == n)
                click(pt).map(rec.feed)
                check("a click at a place is the thing at that place",
                      rec.steps.count == n + 1 && rec.steps.last?.kind == "press" && rec.steps.last?.name == "Press me",
                      note: rec.steps.last?.sentence ?? "")
            } else {
                check("a click at a place is the thing at that place", true, note: "skipped: another window covers the test window")
            }
            _ = await act(["action": "menu", "path": "Fixture > Float"])

            // ── Stop: what the person was in the middle of is noted; then nothing more ──
            rec.acted(on: name)
            set(name, "Last words")
            rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
            let all = rec.stop()
            check("Stop notes the field they were still in", all.last?.kind == "type" && all.last?.value == "Last words" && !rec.on)
            n = rec.steps.count
            rec.acted(on: button)
            rec.keyed(code: 11, flags: [.command], chars: "b", app: fixture)
            check("after Stop nothing is noted", rec.steps.count == n)
            check("one “open” for the one app", all.filter { $0.kind == "open" }.count == 1 && all.first?.kind == "open")
            check("every step has an id of its own", Set(all.map(\.id)).count == all.count)

            // ── As the deck takes it ──
            let whole = Recorder.payload(name: "Self-test", about: "", steps: all)
            let json = (try? JSONSerialization.data(withJSONObject: whole, options: [.sortedKeys])).flatMap { String(data: $0, encoding: .utf8) } ?? ""
            check("the recording says it is the Mac's", (whole["where"] as? String) == "mac" && ((whole["steps"] as? [[String: Any]]) ?? []).count == all.count)
            check("what was typed into the secret field is nowhere in it",
                  !json.isEmpty && !json.contains("hunter2") && !json.contains("a-longer-secret"))
            let halfDone = Recorder.payload(name: "x", about: "", steps: [
                RecStep(id: "a", kind: "do", hint: "You clicked in an app, window “A private title”, where nothing has a name.", fill: true),
                RecStep(id: "b", kind: "do", text: "Check the total"),
            ])
            let halfJSON = (try? JSONSerialization.data(withJSONObject: halfDone)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
            check("a step the person didn't write isn't sent, nor the recorder's note on it",
                  ((halfDone["steps"] as? [[String: Any]]) ?? []).count == 1 && !halfJSON.contains("private title"))
            let secretPayload = all.first { $0.secret }?.payload ?? [:]
            check("a secret step carries no value at all", secretPayload["secret"] as? Bool == true && secretPayload["value"] == nil)

            // ── What it named, the hands find again by that name ──
            var missing: [String] = []
            for step in all where ["press", "tick", "type", "select"].contains(step.kind) && !step.name.isEmpty {
                r = await act(["action": "find", "text": step.name, "kind": step.role])
                if !ok(r) || ((r["count"] as? Int) ?? 0) < 1 { missing.append("\(step.role) “\(step.name)”") }
            }
            check("every thing a step names is found again by that name and kind", missing.isEmpty, note: Set(missing).joined(separator: ", "))

            // ── A short, clean recording of the test window (for a real agent to do again) ──
            if let out = HandsProbe.arg(args, "--out") {
                _ = await choose("One")
                _ = await act(["action": "tick", "find": "Tick me", "on": false])
                set(name, "")
                rec.start(listen: false)
                rec.acted(on: button)
                rec.acted(on: tick)
                _ = await act(["action": "tick", "find": "Tick me", "on": true])
                await HandsCLI.nap(0.8)
                rec.acted(on: name)
                set(name, "Blue heron")
                rec.keyed(code: plainKey.0, flags: [], chars: plainKey.1, app: fixture)
                rec.acted(on: pop)
                _ = await choose("Two")
                if let bump = menuItem(["Fixture", "Bump"]) { rec.chose(item: bump) }
                // Last, a press the Mac asks the person about when an agent makes it ("Send"). Only noted
                // here, not pressed: whoever does the recording again has to get past that question.
                if let send = el("Send", "AXButton") { rec.acted(on: send) }
                let clean = rec.stop()
                let kinds = clean.map(\.kind)
                check("the clean recording: open, press, tick, field, pop-up, menu, and a press the Mac asks about",
                      kinds == ["open", "press", "tick", "type", "select", "menu", "press"] && clean.last?.name == "Send",
                      note: clean.map(\.sentence).joined(separator: " | "))
                let body = Recorder.payload(name: "Fill in the test window",
                                            about: "Recorded by the self-test in Captain for Mac's own test window.", steps: clean)
                let data = (try? JSONSerialization.data(withJSONObject: body, options: [.prettyPrinted, .sortedKeys])) ?? Data()
                check("written out", (try? data.write(to: URL(fileURLWithPath: out))) != nil)
            }

            cleanUp()
            finish()
        }
    }
}
