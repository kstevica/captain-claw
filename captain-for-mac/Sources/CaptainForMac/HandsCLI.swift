import AppKit
import ApplicationServices
import Foundation

// Hands plan H1, from the command line (nothing else can reach the acts yet):
//   --act '<json>'       one request; a batch counts as one
//   --act -              a request per line on stdin, an answer per line (refs last for the session)
//   --selftest-hands     opens the fixture window (its own process) and works it: every act is
//                        checked against the fixture's own account of what happened to it
// --no-pointer: never use the pointer way.  --no-front: skip the checks that take the front.

enum HandsCLI {
    static func nap(_ s: Double) async { try? await Task.sleep(nanoseconds: UInt64(s * 1_000_000_000)) }

    static func line(_ o: Any) -> String {
        guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes]) else { return "{}" }
        return String(data: d, encoding: .utf8) ?? "{}"
    }

    static func act(_ args: [String]) {
        HandsProbe.tool {
            let session = HandsSession()
            if args.contains("--no-pointer") { session.allowPointer = false }
            let arg = HandsProbe.arg(args, "--act") ?? ""
            func parse(_ s: String) -> [String: Any]? {
                guard let d = s.data(using: .utf8) else { return nil }
                return (try? JSONSerialization.jsonObject(with: d)) as? [String: Any]
            }
            if arg == "-" {
                do {
                    for try await raw in FileHandle.standardInput.bytes.lines {
                        let text = raw.trimmingCharacters(in: .whitespaces)
                        if text.isEmpty { continue }
                        guard let req = parse(text) else {
                            print(line(["ok": false, "code": "bad_request", "say": "That line isn't a JSON object."]))
                            continue
                        }
                        print(line(await session.run(req)))
                        fflush(stdout)
                    }
                } catch {}
                return
            }
            guard let req = parse(arg) else {
                print(Probe.json(["ok": false, "code": "bad_request", "say": "--act takes a JSON object, like {\"action\": \"look\"}."]))
                return
            }
            let out = await session.run(req)
            // The words first, as they would reach an agent; then the whole answer.
            if args.contains("--plain") {
                print((out["say"] as? String) ?? "")
                if let o = out["outline"] as? String { print(o) }
                for key in ["found", "changed"] { if let l = out[key] as? [String] { print(l.joined(separator: "\n")) } }
                if let o = out["opened"] as? String { print("opened:\n" + o) }
            } else {
                print(Probe.json(out))
            }
        }
    }

    // ── --selftest-hands ──

    static func selftest(_ args: [String]) {
        HandsProbe.tool {
            var checks: [[String: Any]] = []
            let verbose = args.contains("--verbose")
            /// *private_*: the answer may hold the person's own things (window titles, the clipboard): never printed.
            func check(_ name: String, _ ok: Bool, _ r: [String: Any]? = nil, note: String = "", private_: Bool = false) {
                var c: [String: Any] = ["check": name, "ok": ok]
                if let r {
                    if let ms = r["ms"] { c["ms"] = ms }
                    if let way = r["way"] { c["way"] = way }
                    if !private_, verbose || !ok, let say = r["say"] { c["say"] = say }
                    if !ok, let code = r["code"] { c["code"] = code }
                }
                if !note.isEmpty { c["note"] = note }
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
            func int(_ k: String) -> Int { (state()[k] as? Int) ?? 0 }
            func str(_ k: String) -> String { (state()[k] as? String) ?? "" }
            func flag(_ k: String) -> Bool { (state()[k] as? Bool) ?? false }
            func web(_ k: String) -> String {
                guard let d = str("web").data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return "" }
                return (o[k] as? String) ?? ""
            }
            func until(_ limit: Double = 1.5, _ test: () -> Bool) async -> Bool {
                var t = 0.0
                while t < limit {
                    if test() { return true }
                    await nap(0.03)
                    t += 0.03
                }
                return test()
            }
            guard await until(8, { !state().isEmpty }) else { cleanUp(); finish("the fixture never came up"); exit(2) }
            await nap(0.9)
            // In the back: the window shows, another app is the active one.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.5) }

            let s = HandsSession()
            let app = "pid:\(pid)"
            func act(_ d: [String: Any]) async -> [String: Any] {
                var d = d
                if d["app"] == nil, d["ref"] == nil { d["app"] = app }
                return await s.run(d)
            }
            func ok(_ r: [String: Any]) -> Bool { (r["ok"] as? Bool) == true }
            func say(_ r: [String: Any]) -> String { (r["say"] as? String) ?? "" }
            func code(_ r: [String: Any]) -> String { (r["code"] as? String) ?? "" }
            func way(_ r: [String: Any]) -> String { (r["way"] as? String) ?? "" }
            func changed(_ r: [String: Any]) -> String { ((r["changed"] as? [String]) ?? []).joined(separator: "\n") }
            func firstRef(_ r: [String: Any]) -> String {
                for l in (r["found"] as? [String]) ?? [] {
                    if let a = l.range(of: "[e"), let b = l[a.upperBound...].firstIndex(of: "]") { return "e" + l[a.upperBound..<b] }
                }
                return ""
            }

            // ── Looking ──
            var r = await act(["action": "apps"])
            check("apps lists the fixture", ok(r) && ((r["apps"] as? [[String: Any]]) ?? []).contains { ($0["pid"] as? Int) == Int(pid) },
                  r, private_: true)

            r = await act(["action": "look"])
            let outline = (r["outline"] as? String) ?? ""
            check("look: the window as an outline", ok(r) && say(r).contains("Captain hands fixture") && say(r).contains("behind another app"), r)
            for (name, piece) in [
                ("a button with its ref", "button “Press me”"), ("a checkbox with its state", "checkbox “Tick me” (not on)"),
                ("a field named by the label beside it", "text field “Name”"), ("a long list with its count", "40 rows"),
                ("a secret field, never its value", "secret field “Password”"), ("the web page's controls", "button “Web press”"),
                ("the web page's field", "text field “Web input”"), ("a greyed-out button", "button “Not now” (off)"),
                ("a button that takes no press", "button “Pointer only” (needs the pointer)"), ("a SwiftUI control", "button “SwiftUI press”"),
            ] {
                check("look: " + name, outline.contains(piece), note: outline.contains(piece) ? "" : "missing: " + piece)
            }
            check("look: every control has a ref", !outline.contains("[] "))

            r = await act(["action": "find", "text": "Row 30"])
            let found30 = ((r["found"] as? [String]) ?? []).joined(separator: "\n")
            check("find reads the rows that are off screen", ok(r) && found30.contains("row “Row 30”") && found30.contains("off screen"), r)
            r = await act(["action": "find", "text": "Act 9", "kind": "row"])
            check("a row of buttons is named by what's in it", ok(r) && ((r["count"] as? Int) ?? 0) == 1, r)
            r = await act(["action": "find", "text": "no such thing anywhere"])
            check("find says when nothing matches", ok(r) && ((r["count"] as? Int) ?? -1) == 0, r)

            // ── Acting, with the window behind another app ──
            var n = int("button")
            r = await act(["action": "press", "find": "Press me"])
            check("press a button", ok(r) && way(r) == "element" && int("button") == n + 1, r)
            check("the fixture stayed in the back", NSWorkspace.shared.frontmostApplication?.processIdentifier != pid)

            r = await act(["action": "tick", "find": "Tick me"])
            let ticked = await until { flag("check") }
            check("tick a checkbox", ok(r) && ticked && changed(r).contains("(on)"), r, note: changed(r))
            r = await act(["action": "tick", "find": "Tick me"])
            check("tick again: already on, nothing pressed", ok(r) && say(r).contains("already") && flag("check"), r)
            r = await act(["action": "tick", "find": "SwiftUI toggle"])
            check("tick a SwiftUI toggle", ok(r) && flag("suiToggle"), r)

            r = await act(["action": "set_text", "find": "Name", "kind": "text field", "text": "Ada Lovelace"])
            var told = await until { str("field") == "Ada Lovelace" }
            check("text into a native field (the app is told)", ok(r) && told && int("fieldEdits") > 0, r)
            r = await act(["action": "set_text", "find": "start", "kind": "text area", "text": " and more", "mode": "append"])
            told = await until { str("textView") == "start and more" }
            check("text appended in a text view", ok(r) && told, r, note: told ? "" : "the app has: " + str("textView"))
            r = await act(["action": "set_text", "find": "SwiftUI field", "text": "Grace Hopper"])
            told = await until { str("suiField") == "Grace Hopper" }
            check("text into a SwiftUI field (the app is told, not only the field)", ok(r) && told && r["unsure"] == nil, r,
                  note: told ? "" : "the app has: " + str("suiField"))
            r = await act(["action": "set_text", "find": "Web input", "text": "Katherine Johnson"])
            told = await until(2.5) { web("input") == "Katherine Johnson" }
            check("text into a web page's field (the page is told)", ok(r) && told, r, note: told ? "" : "the page has: " + web("input"))
            r = await act(["action": "set_text", "find": "Web input", "text": "Second"])
            told = await until(2.5) { web("input") == "Second" }
            check("text replaced in a web page's field", ok(r) && told, r, note: told ? "" : "the page has: " + web("input"))

            r = await act(["action": "set_text", "find": "Password", "text": "not-a-real-secret"])
            check("a secret field is refused", !ok(r) && code(r) == "secret" && int("secretEdits") == 0, r)
            r = await act(["action": "type", "find": "Password", "text": "x"])
            check("typing into a secret field is refused", !ok(r) && code(r) == "secret" && int("secretEdits") == 0, r)

            r = await act(["action": "type", "find": "Name", "kind": "text field", "text": "Zed"])
            told = await until { str("field").contains("Zed") }
            check("typing sent to the app alone", ok(r) && way(r) == "typing" && told, r)
            r = await act(["action": "keys", "keys": ["!", "+", "Q"]])
            told = await until { str("field").hasSuffix("Zed!+Q") }
            check("single keys, typed as the characters they are", ok(r) && told, r, note: told ? "" : "the app has: " + str("field"))

            r = await act(["action": "select", "find": "Row 3", "kind": "row"])
            var sel = await until { int("selectedRow") == 3 }
            check("select a row", ok(r) && sel, r)
            r = await act(["action": "select", "find": "One", "kind": "pop-up", "option": "Three"])
            sel = await until { str("popup") == "Three" }
            check("choose a pop-up's option", ok(r) && sel, r)
            r = await act(["action": "select", "find": "Three", "kind": "pop-up", "option": "Nine"])
            check("a pop-up option that isn't there: said, menu closed", !ok(r) && code(r) == "not_found" && say(r).contains("“Two”"), r)

            n = int("menu")
            r = await act(["action": "menu", "path": "Fixture > Bump"])
            var bumped = await until { int("menu") == n + 1 }
            check("a menu command by its place", ok(r) && way(r) == "menu" && bumped, r)
            r = await act(["action": "keys", "keys": "cmd+opt+ctrl+b"])
            bumped = await until { int("menu") == n + 2 }
            check("a shortcut sent to the app alone", ok(r) && bumped, r)
            r = await act(["action": "menu", "path": "Fixture"])
            check("a menu's contents, listed", ok(r) && say(r).contains("Bump (⌃⌥⌘B)"), r)
            r = await act(["action": "menu", "path": "Fixture > Nope"])
            check("a menu command that isn't there", !ok(r) && code(r) == "not_found" && int("menu") == n + 2, r)

            // ── Effects, waits, batches ──
            r = await act(["action": "batch", "steps": [
                ["action": "press", "find": "Open sheet", "then": ["text": "Save As"]],
                ["action": "set_text", "find": "Save As", "kind": "text field", "text": "report.pdf"],
                ["action": "press", "find": "Save", "kind": "button"],
            ]])
            let saved = await until { str("sheetSaved") == "report.pdf" }
            let steps = (r["steps"] as? [[String: Any]]) ?? []
            check("a batch: open a sheet, fill it, save it — one round", ok(r) && saved && steps.count == 3, r,
                  note: saved ? "" : "the app has: " + str("sheetSaved"))
            check("the answer says a sheet appeared", steps.first.map { changed($0).contains("+ sheet") } ?? false,
                  note: steps.first.map(changed) ?? "")
            check("the answer says the sheet went", steps.last.map { changed($0).contains("− sheet") } ?? false,
                  note: steps.last.map(changed) ?? "")

            r = await act(["action": "press", "find": "Later"])
            r = await act(["action": "wait", "text": "Done later", "timeout": 4.0])
            check("wait until a text appears", ok(r) && flag("later"), r)
            r = await act(["action": "wait", "text": "Never there", "timeout": 0.6])
            check("wait gives up at its time limit", !ok(r) && code(r) == "timeout", r)

            r = await act(["action": "press", "find": "New window"])
            check("the answer says a window opened, with its outline", ok(r) && say(r).contains("A window “Second window” opened")
                  && ((r["opened"] as? String) ?? "").contains("button “Thanks”"), r)
            n = int("thanks")
            r = await act(["action": "press", "find": "Thanks", "window": "Second window"])
            check("press in a named window", ok(r) && int("thanks") == n + 1, r)
            r = await act(["action": "press", "find": "Close", "kind": "button", "window": "Second window"])
            check("the answer says the window closed", ok(r) && say(r).contains("The window “Second window” closed"), r)
            r = await act(["action": "wait", "window": "Second window", "gone": true, "timeout": 2.0])
            check("wait until a window is gone", ok(r), r)

            n = int("button")
            r = await act(["action": "press", "find": "Not now"])
            check("a greyed-out button is refused", !ok(r) && code(r) == "off" && int("button") == n, r)

            // ── Refs that outlive the element ──
            r = await act(["action": "find", "text": "Fresh", "kind": "button"])
            let freshRef = firstRef(r)
            r = await act(["action": "find", "text": "Twin", "kind": "button"])
            let twinRef = firstRef(r)
            r = await act(["action": "press", "find": "Twin"])
            check("two things with one name: asked, not guessed", !ok(r) && code(r) == "ambiguous" && int("twins") == 0, r)
            r = await act(["action": "press", "find": "Rebuild"])
            _ = await until { int("rebuilds") == 1 }
            r = await act(["action": "press", "ref": freshRef])
            check("a replaced element is found again by kind, name and place", !freshRef.isEmpty && ok(r) && int("fresh") == 1, r)
            r = await act(["action": "press", "ref": twinRef])
            check("a replaced element that fits two things: look again", !twinRef.isEmpty && !ok(r) && code(r) == "look_again" && int("twins") == 0, r)
            r = await act(["action": "press", "ref": "e999999"])
            check("a ref that never was", !ok(r) && code(r) == "no_ref", r)

            // ── Scrolling ──
            r = await act(["action": "scroll", "find": "Row 30", "kind": "row"])
            var look = await act(["action": "look"])
            check("scroll a row into view", ok(r) && ((look["outline"] as? String) ?? "").contains("row “Row 30”"), r)
            r = await act(["action": "scroll", "find": "Row 30", "kind": "row", "dir": "top"])
            look = await act(["action": "look"])
            check("scroll a list to its top", ok(r) && ((look["outline"] as? String) ?? "").contains("row “Row 0”"), r)

            n = int("button")
            r = await act(["action": "batch", "steps": [
                ["action": "press", "find": "Press me"], ["action": "press", "ref": "e999999"], ["action": "press", "find": "Press me"],
            ]])
            _ = await until { int("button") == n + 1 }
            await nap(0.2)
            check("a batch stops at the first step that fails", !ok(r) && (r["done"] as? Int) == 1 && int("button") == n + 1, r)
            r = await act(["action": "batch", "steps": Array(repeating: ["action": "look"], count: 11)])
            check("a batch over ten steps is refused", !ok(r) && code(r) == "bad_request", r)

            s.allowPointer = false
            n = int("pointer")
            r = await act(["action": "press", "find": "Pointer only"])
            check("no pointer allowed: a press-less button is refused", !ok(r) && code(r) == "needs_pointer" && int("pointer") == n, r)
            s.allowPointer = true

            r = await act(["action": "clipboard"])
            check("the clipboard is read", ok(r), r, private_: true)
            if ScreenImage.allowed {
                r = await act(["action": "shot"])
                let path = (r["path"] as? String) ?? ""
                check("a picture of the window, with its scale", ok(r) && FileManager.default.fileExists(atPath: path) && r["pixels_per_point"] != nil, r)
                try? FileManager.default.removeItem(atPath: path)
            } else {
                check("a picture without the permission is refused", code(await act(["action": "shot"])) == "no_permission")
            }

            // ── Minimized: what still works, and what says it can't ──
            let appEl = AXUIElementCreateApplication(pid)
            if let w = AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first {
                AXUIElementSetAttributeValue(w, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
                await nap(1.0)
                n = int("button")
                r = await act(["action": "press", "find": "Press me"])
                check("minimized: press still works", ok(r) && int("button") == n + 1, r)
                r = await act(["action": "set_text", "find": "Name", "kind": "text field", "text": "In the Dock"])
                told = await until { str("field") == "In the Dock" }
                check("minimized: text into a native field still works", ok(r) && told && int("fieldEdits") > 0, r)
                let page = web("input")
                r = await act(["action": "set_text", "find": "Web input", "text": "Unseen"])
                await nap(1.2)
                check("minimized: text into a web page is refused, not faked", !ok(r) && code(r) == "needs_window" && web("input") == page, r)
                r = await act(["action": "keys", "keys": "a"])
                check("minimized: plain keys are refused", !ok(r) && code(r) == "needs_window", r)
                check("minimized: the app is still running after all that", proc.isRunning)
                r = await act(["action": "show"])
                await nap(0.5)
                check("show brings the window back, not to the front", ok(r) && (AX.attr(w, kAXMinimizedAttribute) as? Bool) == false, r)
                if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.5) }
            }

            // ── The pointer: one real click, on the fixture's own button ──
            if !args.contains("--no-front") {
                let home = Synth.pointer
                let frontBefore = NSWorkspace.shared.frontmostApplication?.processIdentifier
                n = int("pointer")
                r = await act(["action": "press", "find": "Pointer only"])
                let clicked = await until { int("pointer") == n + 1 }
                check("a press-less button is clicked with the pointer", ok(r) && way(r) == "pointer" && clicked, r)
                await nap(0.6)
                let now = Synth.pointer
                check("the pointer is put back", home != nil && now != nil && abs(home!.x - now!.x) < 3 && abs(home!.y - now!.y) < 3)
                check("the front app is put back", NSWorkspace.shared.frontmostApplication?.processIdentifier == frontBefore)
            }

            check("the fixture ran to the end", proc.isRunning)
            cleanUp()
            if let wasFront, NSWorkspace.shared.frontmostApplication?.processIdentifier != wasFront.processIdentifier { wasFront.activate() }
            finish()
            if checks.contains(where: { ($0["ok"] as? Bool) != true }) { exit(1) }
        }
    }
}
