import AppKit
import ApplicationServices
import Foundation

// Hands plan H1, from the command line (nothing else can reach the acts yet):
//   --act '<json>'       one request; a batch counts as one
//   --act -              a request per line on stdin, an answer per line (refs last for the session)
//   --selftest-hands     opens the fixture window (its own process) and works it: every act is
//                        checked against the fixture's own account of what happened to it
// --no-pointer: never use the pointer way.  --no-front: skip the checks that take the front.
// Every request passes the gate (Consent.swift). --on, --allow, --agent: see act() below.

enum HandsCLI {
    static func nap(_ s: Double) async { try? await Task.sleep(nanoseconds: UInt64(s * 1_000_000_000)) }

    static func line(_ o: Any) -> String {
        guard let d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes]) else { return "{}" }
        return String(data: d, encoding: .utf8) ?? "{}"
    }

    static func act(_ args: [String]) {
        HandsProbe.tool(windows: true) {
            // The gate is the real one: the person's switch, their answers, the never list, the questions.
            // --on: act as switched on, keeping nothing (for a developer's own runs).
            // --allow a,b: those apps count as answered "only now".
            let store = args.contains("--on") ? HandsStore(defaults: nil) : HandsStore.shared
            if args.contains("--on") { store.on = true }
            let gate = HandsGate(store: store, agent: HandsProbe.arg(args, "--agent") ?? "Test agent")
            if let allow = HandsProbe.arg(args, "--allow") { gate.once = Set(allow.split(separator: ",").map(String.init)) }
            let session = HandsSession(gate: gate)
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

    // ── --hands-link ──
    //
    // The channel (Hands.swift) against a deck, for a check that drives it from the deck's side:
    //   -deckURL <address>  and  CAPTAIN_FOR_MAC_TOKEN  say which deck and this Mac's token for it;
    //   --answers yes,no,…  what a stand-in answers to the questions, in order (then: no answer);
    //   --off               the switch starts off (a line "on" / "off" on stdin flips it);
    //   --as-browser        the fixture counts as a browser (its window shows a web page);
    //   --files <folder>    the folder files are passed through (never the person's own: a temporary one when not named).
    // It opens the fixture window, counts it as answered "only now", keeps nothing, and prints a line of
    // JSON per event. The person's own switch, answers and clipboard are neither read nor changed.

    static func link(_ args: [String]) {
        HandsProbe.tool(windows: true) {
            guard ScreenReader.trusted else { print(line(["event": "error", "say": "Accessibility isn't allowed for this binary"])); exit(2) }
            guard let token = Captain.testToken, !Prefs.shared.deckBase.isEmpty else {
                print(line(["event": "error", "say": "needs -deckURL and CAPTAIN_FOR_MAC_TOKEN"])); exit(2)
            }
            let statePath = NSTemporaryDirectory() + "captain-fixture-\(ProcessInfo.processInfo.processIdentifier).json"
            try? FileManager.default.removeItem(atPath: statePath)
            let proc = Process()
            proc.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            // --canvas: the fixture also opens its window that shares nothing of what it shows.
            proc.arguments = ["--fixture", "--state", statePath] + (args.contains("--canvas") ? ["--canvas"] : [])
            do { try proc.run() } catch { print(line(["event": "error", "say": "couldn't start the fixture"])); exit(2) }
            signal(SIGTERM, SIG_IGN)
            let quit = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
            quit.setEventHandler {
                proc.terminate()
                try? FileManager.default.removeItem(atPath: statePath)
                exit(0)
            }
            quit.resume()
            let store = HandsStore(defaults: nil)
            store.front = false          // the test window stays behind: the person may be working
            // Never the person's own folder for files: one the check names, or one of this run's own.
            store.filesFolder = HandsProbe.arg(args, "--files") ?? NSTemporaryDirectory() + "captain-link-files-\(getpid())"
            let asker = ScriptAsker()
            asker.next = (HandsProbe.arg(args, "--answers") ?? "").split(separator: ",").map { $0 == "none" ? nil : String($0) }
            let link = HandsLink(store: store)
            link.keepsAwake = false
            // --live <seconds>: the live view is on, at that pace (nothing of the person's settings is read or kept).
            if let pace = HandsProbe.arg(args, "--live").flatMap(Double.init) {
                link.liveAlways = true
                link.live.pace = { pace }
                link.live.keep = { 5 }
            }
            // --nobody: nobody is at the Mac — its questions run out unanswered (away mode's checks).
            let nobody = WaitAsker()
            let atMac: Asker = args.contains("--nobody") ? nobody : asker
            link.makeAsker = { atMac }
            var fixtureApp: NSRunningApplication?
            for _ in 0..<50 where fixtureApp == nil {
                fixtureApp = NSRunningApplication(processIdentifier: proc.processIdentifier)
                await nap(0.1)
            }
            guard let fixtureApp else { print(line(["event": "error", "say": "the fixture didn't start"])); exit(2) }
            // --ask-app: the fixture has to be asked for, like any app.
            if !args.contains("--ask-app") { link.preAllowed = [HandsGate.key(fixtureApp)] }
            if args.contains("--as-browser") { link.alsoBrowsers = [fixtureApp.processIdentifier] }
            link.configure(base: Prefs.shared.deckBase, token: token)
            store.on = !args.contains("--off")
            if args.contains("--away") { store.setAway(true) }
            print(line(["event": "started", "fixture": "pid:\(proc.processIdentifier)", "state": statePath]))
            fflush(stdout)
            var last = ""
            Task { @MainActor in
                while true {
                    let up = Updates.shared
                    let now = link.state.words + " | asked \(asker.asked.count + nobody.asked.count) | stopped \(store.stopped.joined(separator: ",")) | away \(store.away) | \(store.log.count) | \(up.served) \(up.state.rawValue) \(up.offer)"
                    if now != last {
                        last = now
                        print(line(["event": "state", "link": link.state.words, "asked": (asker.asked + nobody.asked).map(\.title), "away": store.away,
                                    "update": ["mine": up.mine, "served": up.served, "state": up.state.rawValue, "offer": up.offer, "line": up.line] as [String: Any],
                                    "stopped": store.stopped, "record": store.log.map(\.words)]))
                        fflush(stdout)
                    }
                    await nap(0.1)
                }
            }
            do {
                for try await raw in FileHandle.standardInput.bytes.lines {
                    switch raw.trimmingCharacters(in: .whitespaces) {
                    case "on": store.on = true
                    case "off": store.on = false
                    case "let": store.stopped = []
                    case "away": store.setAway(true)
                    case "back": store.setAway(false)
                    case "later": Updates.shared.later = Updates.shared.served
                    case let word where word.hasPrefix("click:"): nobody.click(String(word.dropFirst(6)))
                    case "quit":
                        proc.terminate()
                        try? FileManager.default.removeItem(atPath: statePath)
                        return
                    default: break
                    }
                }
            } catch {}
            proc.terminate()
            try? FileManager.default.removeItem(atPath: statePath)
        }
    }

    // ── --selftest-link ──
    //
    // How a request from the deck is fitted to this Mac and how an answer is packed for the deck
    // (Hands.swift), and the refusals that need no window. Reads nothing on screen: it runs on a
    // locked Mac too, without Accessibility.

    static func linkSelftest() {
        HandsProbe.tool {
            var checks: [[String: Any]] = []
            func check(_ name: String, _ ok: Bool, note: String = "") {
                var c: [String: Any] = ["check": name, "ok": ok]
                if !note.isEmpty { c["note"] = note }
                checks.append(c)
            }
            // A request, fitted.
            var shot: [String: Any] = ["action": "shot", "app": "Notes", "path": "/Users/someone/Desktop/x.png"]
            HandsLink.fit(&shot)
            check("a picture is asked to travel in the answer, and the agent's path is dropped", shot["path"] == nil && (shot["inline"] as? Bool) == true)
            var batch: [String: Any] = ["action": "batch", "steps": [["action": "look"], ["action": "shot", "path": "/tmp/y.png"]]]
            HandsLink.fit(&batch)
            let steps = (batch["steps"] as? [[String: Any]]) ?? []
            check("the same inside a batch", steps.count == 2 && steps[1]["path"] == nil && (steps[1]["inline"] as? Bool) == true && steps[0]["inline"] == nil)
            var press: [String: Any] = ["action": "press", "app": "Notes", "find": "Done"]
            HandsLink.fit(&press)
            check("any other request goes as it came", press.count == 3 && (press["find"] as? String) == "Done")

            // An answer, packed.
            var r = HandsLink.result("ma_1", ["ok": true, "say": "Notes — window “Shopping”", "outline": "[1] button “Done”\n[2] text field “Title”",
                                              "controls": 2, "off_screen": 0, "action": "look", "ms": 41])
            check("a look: the first line and the outline are what the agent reads",
                  (r["content"] as? String) == "Notes — window “Shopping”\n[1] button “Done”\n[2] text field “Title”" && (r["ok"] as? Bool) == true
                      && (r["id"] as? String) == "ma_1" && (r["type"] as? String) == "result")
            let data = (r["data"] as? [String: Any]) ?? [:]
            check("the rest rides beside it, without repeating the outline", (data["controls"] as? Int) == 2 && data["outline"] == nil && data["say"] == nil
                  && r["error"] == nil && r["says"] == nil)
            r = HandsLink.result("ma_2", ["ok": true, "say": "2 match “Done”.", "found": ["[1] button “Done”", "[7] menu item “Done”"], "action": "find"])
            check("a find: the matches follow the first line", (r["content"] as? String) == "2 match “Done”.\n[1] button “Done”\n[7] menu item “Done”")
            r = HandsLink.result("ma_3", ["ok": true, "say": "Pressed button “Done”.", "way": "element", "changed": ["[3] text “Saved”"],
                                          "record": "Pressed button “Done”.", "in_app": "Notes", "action": "press"])
            check("an act: what changed follows, and the record's words go for the person's pages",
                  (r["content"] as? String) == "Pressed button “Done”.\nChanged:\n[3] text “Saved”" && (r["says"] as? String) == "Pressed button “Done”."
                      && ((r["data"] as? [String: Any])?["way"] as? String) == "element")
            r = HandsLink.result("ma_4", ["ok": true, "say": "Typed “the plan for March” into text field “Title”.", "way": "insert",
                                          "record": "Typed 18 characters into text field “Title”.", "action": "type"])
            check("typing: the person's pages get the count, never the text", (r["says"] as? String) == "Typed 18 characters into text field “Title”."
                  && !((r["says"] as? String) ?? "").contains("March"))
            r = HandsLink.result("ma_5", ["ok": false, "code": "refused", "say": "The person said no: Scout may not press button “Send” in Mail.",
                                          "record": "The person said no.", "action": "press"])
            check("a refusal: the reason is the error, with its code", (r["ok"] as? Bool) == false && (r["code"] as? String) == "refused"
                  && (r["error"] as? String) == "The person said no: Scout may not press button “Send” in Mail." && (r["says"] as? String) == "The person said no.")
            r = HandsLink.result("ma_6", ["ok": true, "say": "A picture of “Shopping”: 800×600 pixels.", "image": "QUJD", "image_type": "image/jpeg",
                                          "pixels": [800, 600], "action": "shot"])
            check("a picture rides in the answer, not in its data", (r["image"] as? String) == "QUJD" && (r["image_type"] as? String) == "image/jpeg"
                  && (r["data"] as? [String: Any])?["image"] == nil)
            let packed = (try? JSONSerialization.data(withJSONObject: r)) != nil
            check("an answer is plain data", packed)

            // The gate, where no window is needed.
            let store = HandsStore(defaults: nil)
            let asker = ScriptAsker()
            let gate = HandsGate(store: store, agent: "scout", asker: asker)
            store.agentNames["scout"] = "Scout"
            let s = HandsSession(gate: gate)
            var out = await s.run(["action": "apps"])
            check("off: nothing, whoever asks", (out["code"] as? String) == "switched_off" || (out["code"] as? String) == "no_permission")
            store.on = true
            store.stop("scout")
            out = await s.run(["action": "apps"])
            check("stopped by the agent's id, named by its name", ScreenReader.trusted ? ((out["code"] as? String) == "stopped" && ((out["say"] as? String) ?? "").contains("Scout")) : true,
                  note: ScreenReader.trusted ? "" : "skipped: Accessibility isn't allowed")
            store.letAgain("scout")
            if ScreenLock.locked, ScreenReader.trusted {
                out = await s.run(["action": "look", "app": "Finder"])
                check("the screen is locked: refused, and nobody is asked", (out["code"] as? String) == "locked" && asker.asked.isEmpty
                      && (out["record"] as? String) == "Refused: the screen is locked.")
            }
            // A batch's own line for the person's pages.
            store.on = false
            out = await s.run(["action": "batch", "steps": [["action": "type", "text": "h u n t e r 2"], ["action": "press", "find": "Send"]]])
            let line = (out["record"] as? String) ?? ""
            check("a batch that isn't let in has a record without its steps' words", ScreenReader.trusted
                  ? (line == "Refused: agents can't use this Mac." && !line.contains("hunter") && (out["code"] as? String) == "switched_off")
                  : !line.contains("hunter"))
            if !ScreenLock.locked, ScreenReader.trusted {
                store.on = true
                s.dropped = { true }
                out = await s.run(["action": "batch", "steps": [["action": "apps"], ["action": "apps"]]])
                s.dropped = nil
                check("a batch nobody waits for any more stops before its next step",
                      (out["code"] as? String) == "dropped" && (out["record"] as? String) == "Stopped at step 1 of 2: nobody was waiting for it any more.")
                store.on = false
            }
            check("the link says in words where it stands", HandsLink.State.off.words.contains("No agent") && HandsLink.State.connected("Ana").words.contains("Ana"))
            let failed = checks.filter { ($0["ok"] as? Bool) != true }.compactMap { $0["check"] as? String }
            print(Probe.json(["ok": failed.isEmpty, "passed": checks.count - failed.count, "failed": failed, "checks": checks]))
            exit(failed.isEmpty ? 0 : 1)
        }
    }

    // ── --selftest-hands ──

    static func selftest(_ args: [String]) {
        HandsProbe.tool(windows: true) { await Selftest(args).run() }
    }

    /// The self-test: what its sections share (the fixture, the store, the gate, the session, the stand-in for the
    /// person), and a method for each section, run in order.
    /// A section is a function of its own for the compiler's sake: the cost of an async function grows far faster than
    /// its number of `await`s. As one function (580 of them) this took over 40 GB and did not finish. Keep a section to
    /// some sixty at most.
    @MainActor
    private final class Selftest {
        typealias Fail = HandsSession.Fail

        let args: [String]
        let verbose: Bool
        var checks: [[String: Any]] = []

        // The fixture, in a process of its own; it keeps its account of what happened to it in a file.
        let proc = Process()
        let statePath = NSTemporaryDirectory() + "captain-fixture-\(ProcessInfo.processInfo.processIdentifier).json"
        let wasFront = NSWorkspace.shared.frontmostApplication
        var fixtureKey = ""
        var pid: pid_t { proc.processIdentifier }
        var app: String { "pid:\(pid)" }

        // Nothing of the person's own answers is read or changed: the store keeps nothing,
        // and the questions go to a stand-in that answers as the test says.
        let store = HandsStore(defaults: nil)
        let asker = ScriptAsker()
        // Made when start() comes to them, the fixture being up: a gate watches the person's input from then on.
        lazy var gate = HandsGate(store: store, agent: "Test agent", asker: asker, decks: ["http://deck.invalid:25080"])
        lazy var s = HandsSession(gate: gate)
        // A clipboard of the test's own: the person's is neither read nor changed.
        lazy var pb = NSPasteboard(name: NSPasteboard.Name("captain-selftest-\(getpid())"))

        init(_ args: [String]) {
            self.args = args
            verbose = args.contains("--verbose")
        }

        func run() async {
            await start()
            await firstLook()
            await looking()
            await acting()
            await effects()
            await refs()
            await scrolling()
            await theSwitch()
            await appByApp()
            await anyApp()
            await asksNothing()
            await files()
            await never()
            await deckPages()
            await yesFirst()
            let frame = await frameOnWindow()
            await ownInput(frame)
            await stopping()
            await toTheFront()
            await minimized()
            if !args.contains("--no-front") {
                let home = await pointer()
                await tabStrip()
                await dragAndDrop(home)
                await questionWindow(home)
            }
            if ScreenImage.allowed, !args.contains("--no-front") {
                let (refill, wipe) = await canvasText()
                let asked = await canvasPresses(refill, wipe)
                let picture = await canvasPoints()
                await canvasKeys(picture)
                await canvasFinds(picture)
                await canvasHeldKeys(picture)
                await canvasWheel()
                await liveView(picture)
                await stoppedWhileHeld()
                await canvasBadge(picture)
                await canvasQuestions(picture, asked)
                await underSheet()
            } else {
                check("the picture checks were skipped: no Screen Recording for this binary, or --no-front", true, note: "skipped")
            }
            await fewerRounds()
            await typingPlaces()
            await webPages()
            await theRecord()
        }

        // ── What the sections share ──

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

        func cleanUp() {
            proc.terminate()
            try? FileManager.default.removeItem(atPath: statePath)
        }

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

        // What the person was asked.
        func asks() -> Int { asker.asked.count }
        func lastTitle() -> String { asker.asked.last?.title ?? "" }
        func lastDetail() -> String { asker.asked.last?.detail ?? "" }

        func admitted(_ g: HandsGate, _ bundle: String) -> String {
            do { try g.admit(bundle: bundle, key: bundle, name: "it") } catch let f as Fail { return f.code } catch is HandsGate.NeedAnswer { return "ask" } catch {}
            return "in"
        }

        func eref(_ piece: String, in lines: String) -> String {
            for l in lines.components(separatedBy: "\n") where l.contains(piece) {
                if let a = l.range(of: "[e"), let b = l[a.upperBound...].firstIndex(of: "]") { return "e" + l[a.upperBound..<b] }
            }
            return ""
        }

        /// The fixture comes up, behind the window the person has in front; without it there is nothing to check.
        func start() async {
            guard ScreenReader.trusted else { finish("Accessibility isn't allowed for this binary"); exit(2) }
            guard !ScreenLock.locked else { finish("the screen is locked: a locked Mac shows its windows to nobody. Unlock it and run this again"); exit(2) }

            try? FileManager.default.removeItem(atPath: statePath)
            proc.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            proc.arguments = ["--fixture", "--state", statePath]
            do { try proc.run() } catch { finish("couldn't start the fixture"); exit(2) }
            guard await until(8, { !state().isEmpty }) else { cleanUp(); finish("the fixture never came up"); exit(2) }
            await nap(0.9)
            // In the back: the window shows, another app is the active one.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.5) }

            store.on = true
            store.front = false          // the test window stays behind: the person may be working
            let fixtureApp = HandsSession.findApp("pid:\(pid)")
            fixtureKey = fixtureApp.map(HandsGate.key) ?? ""
            gate.once.insert(fixtureKey)
            pb.clearContents()
            pb.setString("plain words", forType: .string)
            s.board = pb
        }

        // ── First of all: a browser window nobody has read yet ──

        func firstLook() async {
            // A page often can't be told before its window was read once. That first reading is not
            // given out either when the deck says web pages go to Captain for Chrome.
            do {
                let firstGate = HandsGate(store: store, agent: "First look", asker: asker, decks: ["http://deck.invalid:25080"])
                firstGate.once.insert(fixtureKey)
                firstGate.handWeb = true
                firstGate.alsoBrowsers = [pid]
                let first = HandsSession(gate: firstGate)
                let fr = await first.run(["action": "look", "app": app, "full": true])
                check("a first look at a browser window whose page wasn't known yet: handed over, nothing of the window given out",
                      !ok(fr) && code(fr) == "use_browser" && (fr["url"] as? String) == "http://fixture.invalid:8123/"
                      && fr["outline"] == nil, fr)
                let ff = await first.run(["action": "find", "app": app, "text": "Web press"])
                check("nor by a search", !ok(ff) && code(ff) == "use_browser" && ff["found"] == nil, ff)
                firstGate.release()
            }
        }

        // ── Looking ──

        func looking() async {
            var r = await act(["action": "apps"])
            check("apps lists the fixture", ok(r) && ((r["apps"] as? [[String: Any]]) ?? []).contains { ($0["pid"] as? Int) == Int(pid) },
                  r, private_: true)

            r = await act(["action": "look"])
            let outline = (r["outline"] as? String) ?? ""
            check("look: the window as an outline", ok(r) && say(r).contains("Captain hands fixture") && say(r).contains("behind another app"), r)
            // Which app it was goes back with the answer: the agent's notes on an app (its playbook) are found by it.
            let workedName = (r["in_app"] as? String) ?? ""
            let worked = NSWorkspace.shared.runningApplications.first { $0.localizedName == workedName && !workedName.isEmpty }
            check("the answer says which app was worked, with the app's id when it has one",
                  worked != nil && (r["in_bundle"] as? String) == worked?.bundleIdentifier, note: workedName + " " + ((r["in_bundle"] as? String) ?? "(no id)"))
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
        }

        // ── Acting, with the window behind another app ──

        func acting() async {
            var r: [String: Any]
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
        }

        // ── Effects, waits, batches ──

        func effects() async {
            var r: [String: Any], n: Int
            r = await act(["action": "batch", "steps": [
                ["action": "press", "find": "Open sheet", "then": ["text": "Save As"]],
                ["action": "set_text", "find": "Save As", "kind": "text field", "text": "report.pdf"],
                ["action": "press", "find": "Save", "kind": "button"],
            ]])
            let saved = await until { str("sheetSaved") == "report.pdf" }
            let steps = (r["steps"] as? [[String: Any]]) ?? []
            check("a batch: open a sheet, fill it, save it — one round", ok(r) && saved && steps.count == 3, r,
                  note: saved ? "" : "the app has: " + str("sheetSaved"))
            // H6: a batch answers once, with the whole difference; a sheet that came and went isn't in it.
            check("a batch says what is different after all its steps, not after each",
                  !changed(r).contains("sheet") && steps.allSatisfy { $0["changed"] == nil }, r, note: changed(r))
            r = await act(["action": "batch", "steps": [
                ["action": "press", "find": "Open sheet", "then": "Save As"],
                ["action": "press", "find": "No such button anywhere"],
            ]])
            check("a batch stopped half-way says what is different so far: the sheet is there",
                  !ok(r) && code(r) == "not_found" && changed(r).contains("+ sheet"), r, note: changed(r))
            check("what must follow a step can be plain words", (((r["steps"] as? [[String: Any]])?.first?["then"] as? String) ?? "").contains("Save As"), r)
            r = await act(["action": "wait", "text": "Save As", "kind": "text field", "in": "sheet", "timeout": 1.0])
            check("…or a kind of thing in a place: a text field in a sheet", ok(r), r)
            r = await act(["action": "wait", "text": "Save As", "kind": "checkbox", "timeout": 0.4])
            check("…and it fails when the thing there is of another kind", !ok(r) && code(r) == "timeout", r)
            _ = await act(["action": "press", "find": "Cancel", "kind": "button"])
            await nap(0.4)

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
            r = await act(["action": "batch", "window": "Second window", "steps": [["action": "press", "find": "Thanks"]]])
            _ = await until { int("thanks") == n + 2 }
            check("a batch's window is every step's", ok(r) && int("thanks") == n + 2, r)
            r = await act(["action": "press", "find": "Close", "kind": "button", "window": "Second window"])
            check("the answer says the window closed", ok(r) && say(r).contains("The window “Second window” closed"), r)
            r = await act(["action": "wait", "window": "Second window", "gone": true, "timeout": 2.0])
            check("wait until a window is gone", ok(r), r)

            n = int("button")
            r = await act(["action": "press", "find": "Not now"])
            check("a greyed-out button is refused", !ok(r) && code(r) == "off" && int("button") == n, r)
            // What an app calls not enabled isn't always greyed out: a word processor says it of its page.
            let offIs = ElementWalker.isOff
            check("a page that holds text is worked, whatever the app says of it", !offIs("AXTextArea", false, false, true))
            check("so is a text field that has the focus", !offIs("AXTextField", false, true, false))
            check("an empty text field out of focus is still greyed out", offIs("AXTextField", false, false, false))
            check("a button the app calls off is off, text or not", offIs("AXButton", false, true, true) && !offIs("AXButton", true, false, false))
            // A wait that names nothing to wait for is a short pause.
            check("a wait with only a time is a pause of that long, five seconds at most",
                  HandsSession.pause(3) == 3 && HandsSession.pause(60) == 5 && HandsSession.pause(1.5) == 1.5 && HandsSession.pause("2") == 2)
            check("…and with no time there is nothing to pause for", HandsSession.pause(nil) == nil && HandsSession.pause(0) == nil && HandsSession.pause("soon") == nil)
            // A drawn button is told by its label: a click on it, or just beside it, goes to its middle.
            func drawn(_ w: Int, _ h: Int, scale: CGFloat = 1, _ draw: (CGContext) -> Void) -> CGImage? {
                guard let ctx = CGContext(data: nil, width: Int(CGFloat(w) * scale), height: Int(CGFloat(h) * scale), bitsPerComponent: 8, bytesPerRow: 0,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
                // Counted from the top-left corner, as a window's picture is.
                ctx.translateBy(x: 0, y: CGFloat(h) * scale)
                ctx.scaleBy(x: scale, y: -scale)
                draw(ctx)
                return ctx.makeImage()
            }
            func fill(_ c: CGContext, _ r: CGRect, _ rgb: (CGFloat, CGFloat, CGFloat)) {
                c.setFillColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1)
                c.fill(r)
            }
            // Letters, as bars: half of the label's box is ink.
            func letters(_ c: CGContext, _ r: CGRect, _ rgb: (CGFloat, CGFloat, CGFloat) = (1, 1, 1)) {
                var x = r.minX + 2
                while x + 5 <= r.maxX - 2 {
                    fill(c, CGRect(x: x, y: r.minY + 3, width: 5, height: r.height - 6), rgb)
                    x += 10
                }
            }
            let felt: (CGFloat, CGFloat, CGFloat) = (0.2, 0.45, 0.35), dark: (CGFloat, CGFloat, CGFloat) = (0.12, 0.15, 0.16)
            let play = CGRect(x: 470, y: 706, width: 140, height: 72), playLabel = CGRect(x: 490, y: 728, width: 100, height: 26)
            let cash = CGRect(x: 488, y: 370, width: 396, height: 61), cashLabel = CGRect(x: 536, y: 376, width: 300, height: 50)
            let card = CGRect(x: 500, y: 560, width: 80, height: 138)
            let menu = CGRect(x: 60, y: 64, width: 160, height: 100)
            let rows = [CGRect(x: 80, y: 76, width: 70, height: 16), CGRect(x: 80, y: 106, width: 90, height: 16), CGRect(x: 80, y: 136, width: 60, height: 16)]
            let line = CGRect(x: 700, y: 100, width: 120, height: 18)
            func board(_ scale: CGFloat) -> CGImage? {
                drawn(1000, 900, scale: scale) { c in
                    fill(c, CGRect(x: 0, y: 0, width: 1000, height: 900), felt)
                    fill(c, CGRect(x: 380, y: 350, width: 600, height: 250), dark)
                    fill(c, cash, (0.9, 0.57, 0.2)); letters(c, cashLabel)
                    fill(c, play, (0.2, 0.5, 0.95)); letters(c, playLabel)
                    fill(c, card, (0.97, 0.97, 0.97))
                    fill(c, menu, dark); for r in rows { letters(c, r) }
                    letters(c, line)
                }
            }
            let labels = [playLabel, cashLabel] + rows + [line]
            if let one = board(1), let two = board(2) {
                func mid(_ x: CGFloat, _ y: CGFloat, in image: CGImage = one, scale: CGFloat = 1) -> Middle.Found? {
                    Middle.button(at: CGPoint(x: x, y: y), labels: labels, in: image, scale: scale)
                }
                func near(_ f: Middle.Found?, _ r: CGRect) -> Bool {
                    guard let f else { return false }
                    return abs(f.middle.x - r.midX) <= 2 && abs(f.middle.y - r.midY) <= 2
                }
                check("a point on a drawn button's edge is its middle", near(mid(473, 708), play) && mid(473, 708)?.label == 0)
                check("…and so is a point a few pixels beside it, on the backdrop", near(mid(620, 740), play) && near(mid(640, 362), cash))
                check("large words that nearly fill their button: still its middle", near(mid(500, 372), cash) && mid(500, 372)?.label == 1)
                check("the same in a picture of two pixels a point", near(mid(473, 708, in: two, scale: 2), play) && near(mid(640, 362, in: two, scale: 2), cash))
                check("a point on another thing next to the button stays where it is", mid(540, 696) == nil)
                check("a point far from every button stays where it is", mid(300, 500) == nil && mid(640, 740) == nil)
                check("words on a panel with other things (a drawn menu) are no button", mid(100, 114) == nil && mid(200, 128) == nil)
                check("nor is a line on the backdrop", mid(760, 109) == nil)
            } else {
                check("a picture to find buttons in could be drawn", false)
            }
            // A row of drawn keys is a piece per key, the ones that are off read as greyed out, a key whose letter
            // wasn't read is still a button, and a point between two is neither (Keys.checks: no window needed).
            for c in Keys.checks() { check(c.name, c.ok, note: c.note) }
            for c in PictureChange.checks() { check(c.name, c.ok, note: c.note) }
            // A window pictured out of its display: its frame counted from the display's corner.
            let second = CGRect(x: 1920, y: -200, width: 2560, height: 1440)
            check("a window on a second display is counted from that display's corner",
                  ScreenImage.part(CGRect(x: 2000, y: 100, width: 800, height: 600), of: second) == CGRect(x: 80, y: 300, width: 800, height: 600))
            check("a window partly off its display isn't cut out of it",
                  ScreenImage.part(CGRect(x: 4000, y: 100, width: 800, height: 600), of: second) == nil
                  && ScreenImage.part(CGRect(x: 100, y: 100, width: 800, height: 600), of: second) == nil)
            // A part of a picture, in the window's points: the picture may be smaller than the window.
            let part = HandsSession.regionInWindow
            let px = CGSize(width: 1280, height: 800), pts = CGSize(width: 1920, height: 1200)
            check("a region of a picture is that part of the window", part([128, 80, 640, 400], px, pts) == CGRect(x: 192, y: 120, width: 768, height: 480))
            check("given as a corner and a size it is the same part", part([128, 80, 512, 60], px, pts) == CGRect(x: 192, y: 120, width: 768, height: 90))
            check("what of it is outside the picture is left out", part([1000, 700, 1600, 900], px, pts) == CGRect(x: 1500, y: 1050, width: 420, height: 150))
            check("a region counted on a grid of 1000 by 1000 is that share of the window",
                  part([250, 100, 750, 600], CGSize(width: 1000, height: 1000), pts) == CGRect(x: 480, y: 120, width: 960, height: 600))
            check("a region outside the picture, or one of nothing, is none", part([1400, 0, 1500, 50], px, pts) == nil && part([10, 10, 12, 11], px, pts) == nil)
        }

        // ── Refs that outlive the element ──

        func refs() async {
            var r: [String: Any]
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
        }

        // ── Scrolling ──

        func scrolling() async {
            var r: [String: Any], n: Int
            r = await act(["action": "scroll", "find": "Row 30", "kind": "row"])
            var look = await act(["action": "look", "full": true])
            check("scroll a row into view", ok(r) && ((look["outline"] as? String) ?? "").contains("row “Row 30”"), r)
            r = await act(["action": "scroll", "find": "Row 30", "kind": "row", "dir": "top"])
            look = await act(["action": "look", "full": true])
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
            check("the clipboard is read", ok(r) && (r["text"] as? String) == "plain words", r)
            if ScreenImage.allowed {
                r = await act(["action": "shot"])
                let path = (r["path"] as? String) ?? ""
                check("a picture of the window, with its scale", ok(r) && FileManager.default.fileExists(atPath: path) && r["pixels_per_point"] != nil, r)
                try? FileManager.default.removeItem(atPath: path)
            } else {
                check("a picture without the permission is refused", code(await act(["action": "shot"])) == "no_permission")
            }
        }

        // ════ H2: the person stays in charge ════

        // ── The switch ──

        func theSwitch() async {
            var r: [String: Any]
            check("none of the plain acts above asked the person anything", asker.asked.isEmpty, note: lastTitle())
            store.on = false
            let n = int("button")
            r = await act(["action": "look"])
            check("switched off: looking is refused", !ok(r) && code(r) == "switched_off" && r["outline"] == nil, r)
            r = await act(["action": "press", "find": "Press me"])
            check("switched off: acting is refused", !ok(r) && code(r) == "switched_off" && int("button") == n, r)
            r = await act(["action": "apps"])
            check("switched off: not even the list of apps", !ok(r) && code(r) == "switched_off" && r["apps"] == nil)
            store.on = true
        }

        // ── App by app ──

        func appByApp() async {
            var r: [String: Any]
            gate.once.remove(fixtureKey)
            var before = asks()
            r = await act(["action": "apps"])
            let listed = ((r["apps"] as? [[String: Any]]) ?? []).first { ($0["pid"] as? Int) == Int(pid) }
            check("an app not answered for is listed by name only, without its windows",
                  ok(r) && listed != nil && listed?["windows"] == nil && (listed?["allowed"] as? Bool) == false && asks() == before)
            asker.next = [nil]
            r = await act(["action": "look"])
            check("an app not answered for: the person is asked",
                  asks() == before + 1 && asker.asked.last?.kind == .app && lastTitle().contains("Let Test agent use"), note: lastTitle())
            check("no answer: nothing is read", !ok(r) && code(r) == "no_answer" && r["outline"] == nil, r)
            asker.next = ["never"]
            let n = int("button")
            r = await act(["action": "press", "find": "Press me"])
            check("answered Never: refused, and kept",
                  !ok(r) && code(r) == "not_allowed" && int("button") == n && store.answer("Test agent", fixtureKey) == "never", r)
            before = asks()
            r = await act(["action": "look"])
            check("answered Never: not asked again", !ok(r) && code(r) == "not_allowed" && asks() == before, r)
            store.set("Test agent", fixtureKey, name: "", nil)
            asker.next = ["once"]
            r = await act(["action": "look"])
            before = asks()
            let again = await act(["action": "press", "find": "Press me"])
            check("answered Only now: allowed, not asked twice, not kept", ok(r) && ok(again) && asks() == before && store.answers.isEmpty, r)
            gate.once.remove(fixtureKey)
            asker.next = ["always"]
            r = await act(["action": "look"])
            check("answered Always: allowed and kept", ok(r) && store.answer("Test agent", fixtureKey) == "always", r)
            let otherAsker = ScriptAsker()
            let other = HandsSession(gate: HandsGate(store: store, agent: "Other agent", asker: otherAsker, decks: []))
            r = await other.run(["action": "look", "app": app])
            check("one agent's Always isn't another agent's", !ok(r) && code(r) == "no_answer" && otherAsker.asked.count == 1, r)
            other.gate.release()
        }

        // ── Any app, without asking for each ──

        func anyApp() async {
            var r: [String: Any]
            store.anyApp = true
            let freeAsker = ScriptAsker()
            let free = HandsSession(gate: HandsGate(store: store, agent: "Free agent", asker: freeAsker, decks: []))
            let logBefore = store.log.count
            r = await free.run(["action": "look", "app": app])
            let r2 = await free.run(["action": "look", "app": app])
            check("any app on: an app nobody answered for is used without the question, nothing is kept, and the record says so once",
                  ok(r) && ok(r2) && freeAsker.asked.isEmpty && store.answer("Free agent", fixtureKey) == nil
                    && store.log.dropFirst(logBefore).filter { $0.words.contains("without asking") }.count == 1, r)
            check("any app on: an app that runs commands is still asked for",
                  admitted(free.gate, "com.apple.Terminal") == "ask" && admitted(free.gate, "com.apple.ScriptEditor2") == "ask"
                    && admitted(free.gate, "com.example.notes") == "in")
            check("any app on: what is never an agent's is still never",
                  admitted(free.gate, "com.1password.1password") == "never" && admitted(free.gate, "com.apple.systempreferences") == "never"
                    && admitted(free.gate, "com.captainclaw.formac") == "never")
            store.set("Free agent", "com.example.mail", name: "Mail", "never")
            check("any app on: an app answered Never stays never", admitted(free.gate, "com.example.mail") == "not_allowed")
            store.set("Free agent", "com.example.mail", name: "", nil)
            free.gate.remote = "Telegram"
            check("any app on: a task that didn't start at the Mac is still asked app by app", admitted(free.gate, "com.example.other") == "ask")
            free.gate.remote = nil
            let n0 = int("sent")
            freeAsker.next = ["no"]
            r = await free.run(["action": "press", "find": "Send", "kind": "button", "app": app])
            check("any app on: a step that can't be taken back still needs a yes",
                  !ok(r) && code(r) == "refused" && freeAsker.asked.count == 1 && freeAsker.asked.last?.kind == .yes && int("sent") == n0, r)
            store.anyApp = false
            check("any app off again: an app nobody answered for is asked for", admitted(free.gate, "com.example.other") == "ask")
            free.gate.release()
        }

        // ── Don't ask before steps that can't be taken back ──

        func asksNothing() async {
            var r: [String: Any]
            let boldAsker = ScriptAsker()
            let bold = HandsSession(gate: HandsGate(store: store, agent: "Bold agent", asker: boldAsker, decks: []))
            bold.gate.once.insert(fixtureKey)
            store.noAsk = true
            var sentBefore = int("sent")
            var logFrom = store.log.count
            r = await bold.run(["action": "press", "find": "Send", "kind": "button", "app": app])
            check("asking off: a step that can't be taken back is done without the question, and the record says what went unasked",
                  ok(r) && boldAsker.asked.isEmpty && int("sent") == sentBefore + 1
                    && store.log.dropFirst(logFrom).contains { $0.words.contains("Not asked") && $0.words.contains("Send") }, r)
            sentBefore = int("sent")
            r = await bold.run(["action": "batch", "app": app, "steps": [["action": "look"], ["action": "press", "find": "Send", "kind": "button"]]])
            check("asking off: such a step also runs inside a batch", ok(r) && boldAsker.asked.isEmpty && int("sent") == sentBefore + 1, r)
            @MainActor func asksFirst(_ g: HandsGate, onlyHere: Bool) async -> Bool {
                let before = boldAsker.asked.count
                boldAsker.next = ["no"]
                do { try await g.yes("erase it", why: "it says “Erase”", in: "Fixture", onlyHere: onlyHere) } catch { return boldAsker.asked.count == before + 1 }
                return false
            }
            let fileAsks = await asksFirst(bold.gate, onlyHere: true)
            check("asking off: what is asked at the Mac only (opening a file that runs) is still asked", fileAsks)
            bold.gate.remote = "Telegram"
            let awayAsks = await asksFirst(bold.gate, onlyHere: false)
            bold.gate.remote = nil
            check("asking off: a task that didn't start at the Mac is still asked", awayAsks)
            check("asking off: what is never an agent's is still never, and an app nobody answered for is still asked for",
                  admitted(bold.gate, "com.1password.1password") == "never" && admitted(bold.gate, "com.apple.systempreferences") == "never"
                    && admitted(bold.gate, "com.example.other") == "ask")
            store.noAsk = false
            sentBefore = int("sent")
            logFrom = boldAsker.asked.count
            boldAsker.next = ["no"]
            r = await bold.run(["action": "press", "find": "Send", "kind": "button", "app": app])
            check("asking on again: the question is back, and a no is a no",
                  !ok(r) && code(r) == "refused" && boldAsker.asked.count == logFrom + 1 && int("sent") == sentBefore, r)
            bold.gate.release()
            store.set("Test agent", fixtureKey, name: "", nil)
            gate.once.insert(fixtureKey)
        }

        // ── Files, both ways ──

        func files() async {
            var r: [String: Any]
            do {
                let fm = FileManager.default
                let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("captain-files-\(getpid())", isDirectory: true)
                let outside = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("captain-outside-\(getpid())", isDirectory: true)
                try? fm.createDirectory(at: outside, withIntermediateDirectories: true)
                store.filesFolder = dir.path
                let fAsker = ScriptAsker()
                let fs = HandsSession(gate: HandsGate(store: store, agent: "File agent", asker: fAsker, decks: []))
                let body = Data("quarterly numbers".utf8)
                func b64(_ r: [String: Any]) -> Data? { (r["file"] as? String).flatMap { Data(base64Encoded: $0) } }

                r = await fs.run(["action": "put_file", "name": "../../.report:final.txt", "_file": body.base64EncodedString()])
                let first = dir.appendingPathComponent("reportfinal.txt")
                check("put_file: saved in the folder for files, under a name that can't leave it or hide",
                      ok(r) && (try? Data(contentsOf: first)) == body && (r["path"] as? String) == first.path
                        && ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []) == ["reportfinal.txt"], r)
                let mode = ((try? fm.attributesOfItem(atPath: first.path))?[.posixPermissions] as? NSNumber)?.intValue ?? 0o777
                check("the saved file is marked as downloaded, and can't run by itself",
                      getxattr(first.path, "com.apple.quarantine", nil, 0, 0, 0) > 0 && mode & 0o111 == 0, note: "mode \(String(mode, radix: 8))")
                r = await fs.run(["action": "put_file", "name": "reportfinal.txt", "_file": Data("other".utf8).base64EncodedString()])
                check("a file that is there is never written over: the new one gets a name of its own",
                      ok(r) && (try? Data(contentsOf: first)) == body
                        && (try? Data(contentsOf: dir.appendingPathComponent("reportfinal 2.txt"))) == Data("other".utf8), r)
                r = await fs.run(["action": "put_file", "name": "x.txt"])
                check("put_file with no file is refused in words", !ok(r) && code(r) == "bad_request", r)

                r = await fs.run(["action": "get_file", "path": "reportfinal.txt"])
                check("get_file: a file in the folder for files is given without a question",
                      ok(r) && b64(r) == body && (r["file_name"] as? String) == "reportfinal.txt" && fAsker.asked.isEmpty, r)
                let onLink = HandsLink.result("id-1", r)
                check("the file travels beside the answer's words, not in its data",
                      (onLink["file"] as? String) == body.base64EncodedString() && (onLink["file_name"] as? String) == "reportfinal.txt"
                        && ((onLink["data"] as? [String: Any])?["file"]) == nil)
                r = await fs.run(["action": "get_file"])
                check("get_file with no path lists what the folder holds", ok(r) && say(r).contains("reportfinal.txt") && say(r).contains("reportfinal 2.txt") && r["file"] == nil, r)

                // Anywhere else: the person is asked.
                let plan = outside.appendingPathComponent("plan.txt")
                try? Data("the plan".utf8).write(to: plan)
                fAsker.next = ["no"]
                r = await fs.run(["action": "get_file", "path": plan.path])
                check("a file outside the folder: asked first, and a no means nothing leaves",
                      !ok(r) && code(r) == "refused" && fAsker.asked.count == 1 && fAsker.asked.last?.kind == .yes && r["file"] == nil
                        && (fAsker.asked.last?.title ?? "").contains("plan.txt"), r)
                fAsker.next = ["yes"]
                r = await fs.run(["action": "get_file", "path": plan.path])
                check("with a yes the agent gets its copy", ok(r) && b64(r) == Data("the plan".utf8) && fAsker.asked.count == 2, r)
                store.noAsk = true
                fAsker.next = ["no"]
                r = await fs.run(["action": "get_file", "path": plan.path])
                check("asking switched off: a file from outside the folder is still asked for", !ok(r) && code(r) == "refused" && fAsker.asked.count == 3, r)
                store.noAsk = false
                // For longer: that folder's own files, and no others.
                let inner = outside.appendingPathComponent("inner", isDirectory: true)
                try? fm.createDirectory(at: inner, withIntermediateDirectories: true)
                for f in [outside.appendingPathComponent("notes.txt"), outside.appendingPathComponent(".history"), inner.appendingPathComponent("deep.txt")] {
                    try? Data("x".utf8).write(to: f)
                }
                try? fm.createSymbolicLink(at: outside.appendingPathComponent("link.txt"), withDestinationURL: inner.appendingPathComponent("deep.txt"))
                fAsker.next = ["always"]
                r = await fs.run(["action": "get_file", "path": plan.path])
                let next = await fs.run(["action": "get_file", "path": outside.appendingPathComponent("notes.txt").path])
                check("always, for a folder: its other files are given without a question", ok(r) && ok(next) && b64(next) == Data("x".utf8) && fAsker.asked.count == 4, next)
                for f in [".history", "inner/deep.txt", "link.txt"] {
                    let before = fAsker.asked.count
                    fAsker.next = ["no"]
                    r = await fs.run(["action": "get_file", "path": outside.appendingPathComponent(f).path])
                    check("… but a hidden file, one in a folder inside it, and a link to one are still asked for (\(f))", !ok(r) && code(r) == "refused" && fAsker.asked.count == before + 1, r)
                }
                for y in store.lasting where y.agent == "File agent" { store.forget(y) }
                let soFar = fAsker.asked.count
                fAsker.next = ["no"]
                r = await fs.run(["action": "get_file", "path": "../captain-outside-\(getpid())/plan.txt"])
                check("a path that climbs out of the folder is a file outside it: asked", !ok(r) && code(r) == "refused" && fAsker.asked.count == soFar + 1, r)
                let asks = fAsker.asked.count
                for never in ["~/.ssh/id_ed25519", "~/Library/Keychains/login.keychain-db", "~/work/.env", "/etc/hosts"] {
                    r = await fs.run(["action": "get_file", "path": never])
                    check("a key, a sign-in or a system file is never passed, and nobody is asked (\((never as NSString).lastPathComponent))",
                          !ok(r) && code(r) == "never" && fAsker.asked.count == asks, r)
                }
                r = await fs.run(["action": "get_file", "path": outside.path])
                check("a folder outside the folder for files is not listed", !ok(r) && code(r) == "bad_request", r)
                r = await fs.run(["action": "get_file", "path": "nothing-here.txt"])
                check("a file that isn't there: said in words", !ok(r) && code(r) == "not_found", r)

                let big = Data(count: HandsSession.maxFileBytes + 1)
                try? big.write(to: dir.appendingPathComponent("big.bin"))
                r = await fs.run(["action": "get_file", "path": "big.bin"])
                check("a file over the size that can be passed is refused with its size", !ok(r) && code(r) == "too_big" && r["file"] == nil, r)
                r = await fs.run(["action": "put_file", "name": "big2.bin", "_file": big.base64EncodedString()])
                check("…and the same the other way", !ok(r) && code(r) == "too_big" && !fm.fileExists(atPath: dir.appendingPathComponent("big2.bin").path), r)
                r = await fs.run(["action": "batch", "steps": [["action": "get_file", "path": "reportfinal.txt"]]])
                check("a file is never passed inside a batch", !ok(r) && r["file"] == nil, r)

                store.files = false
                r = await fs.run(["action": "get_file", "path": "reportfinal.txt"])
                let off1 = !ok(r) && code(r) == "switched_off" && r["file"] == nil
                r = await fs.run(["action": "put_file", "name": "late.txt", "_file": body.base64EncodedString()])
                check("files switched off: nothing is given and nothing is saved",
                      off1 && !ok(r) && code(r) == "switched_off" && !fm.fileExists(atPath: dir.appendingPathComponent("late.txt").path), r)
                store.files = true
                let home = fm.homeDirectoryForCurrentUser
                check("the folder for files can't be the home folder, anything above it, or the Library",
                      HandsStore.badFilesFolder(home) != nil && HandsStore.badFilesFolder(URL(fileURLWithPath: "/")) != nil
                        && HandsStore.badFilesFolder(home.appendingPathComponent("Library/Application Support")) != nil
                        && HandsStore.badFilesFolder(home.appendingPathComponent("Downloads/Captain")) == nil && HandsStore.badFilesFolder(dir) == nil)
                store.filesFolder = home.path
                r = await fs.run(["action": "get_file", "path": "Documents/anything.txt"])
                check("a folder for files that was set to the home folder gives nothing", !ok(r) && code(r) == "switched_off", r)
                store.filesFolder = HandsStore.usualFilesFolder
                check("the record says which file left and which arrived",
                      store.log.contains { $0.agent == "File agent" && $0.words.contains("Gave it a copy of “plan.txt”") }
                        && store.log.contains { $0.agent == "File agent" && $0.words.contains("Saved “reportfinal.txt”") })
                fs.gate.release()
                try? fm.removeItem(at: dir)
                try? fm.removeItem(at: outside)
            }
        }

        // ── Never, whatever the answers ──

        func never() async {
            var r: [String: Any]
            @MainActor func refusedAsNever(_ bundle: String) -> Bool {
                do { try gate.admit(bundle: bundle, key: bundle, name: "it") } catch let f as Fail { return f.code == "never" } catch {}
                return false
            }
            for (what, bundle) in [
                ("a password manager", "com.1password.1password"), ("Keychain Access", "com.apple.keychainaccess"),
                ("Passwords", "com.apple.Passwords"), ("the system's password prompt", "com.apple.SecurityAgent"),
                ("the system's permission prompts", "com.apple.UserNotificationCenter"), ("System Settings", "com.apple.systempreferences"),
                ("Captain for Mac itself", "com.captainclaw.formac"), ("the app that shows the Flight Deck", "com.captainclaw.desktop"),
            ] {
                let plain = refusedAsNever(bundle)
                store.set("Test agent", bundle, name: what, "always")
                let evenWithAlways = refusedAsNever(bundle)
                store.set("Test agent", bundle, name: what, nil)
                check("never, whatever the answer: " + what, plain && evenWithAlways)
            }
            check("terminal and scripting apps: on until the person turns them off", store.terminals)
            check("the question for an app that runs commands says so, and promises no yes before each step",
                  HandsGate.appDetail("Terminal", key: "com.apple.Terminal").contains("runs commands")
                      && !HandsGate.appDetail("Terminal", key: "com.apple.Terminal").contains("still needs your yes")
                      && HandsGate.appDetail("Mail", key: "com.apple.mail").contains("still needs your yes"))
            store.terminals = false
            check("terminals turned off: a terminal is never an agent's", refusedAsNever("com.apple.Terminal"))
            store.terminals = true
            var askedLikeAny = false
            do { try gate.admit(bundle: "com.apple.Terminal", key: "com.apple.Terminal", name: "Terminal") } catch is HandsGate.NeedAnswer { askedLikeAny = true } catch {}
            store.terminals = false
            check("terminals on: asked for like any app", askedLikeAny)
            var ordinary = false
            do { try gate.admit(bundle: "com.apple.mail", key: "com.apple.mail", name: "Mail") } catch is HandsGate.NeedAnswer { ordinary = true } catch {}
            check("an ordinary app isn't on the never list: the person is asked", ordinary)
            gate.ownPids.insert(pid)
            let before = asks()
            r = await act(["action": "look"])
            check("this app's own windows: refused, nobody asked", !ok(r) && code(r) == "never" && asks() == before, r)
            gate.ownPids.remove(pid)
            r = await act(["action": "open", "app": "com.apple.keychainaccess"])
            check("an app on the never list isn't even started", !ok(r) && code(r) == "never", r)
        }

        // ── The person's Flight Deck ──

        func deckPages() async {
            var r: [String: Any]
            r = await act(["action": "open", "url": "http://deck.invalid:25080/console"])
            check("the deck's address is never opened", !ok(r) && code(r) == "never", r)
            gate.decks = ["http://fixture.invalid:8123"]      // the fixture's own page stands in for the deck's
            let n = int("button")
            r = await act(["action": "look"])
            check("a window showing the deck: not read", !ok(r) && code(r) == "never" && r["outline"] == nil, r)
            r = await act(["action": "find", "text": "Web press"])
            check("a window showing the deck: not searched", !ok(r) && code(r) == "never" && r["found"] == nil, r)
            r = await act(["action": "press", "find": "Press me"])
            check("a window showing the deck: nothing pressed", !ok(r) && code(r) == "never" && int("button") == n, r)
            r = await act(["action": "keys", "keys": "a"])
            check("a window showing the deck: no keys", !ok(r) && code(r) == "never", r)
            gate.decks = ["http://deck.invalid:25080"]
            r = await act(["action": "look", "full": true])
            check("the same window with another page: read as before", ok(r) && r["outline"] != nil, r)
        }

        // ── A yes before what can't be taken back ──

        func yesFirst() async {
            var r: [String: Any], n: Int, before: Int
            n = int("sent")
            before = asks()
            asker.next = ["no"]
            r = await act(["action": "press", "find": "Send", "kind": "button"])
            check("press “Send”: the person is asked first",
                  asks() == before + 1 && asker.asked.last?.kind == .yes && lastTitle().contains("press button “Send”"), note: lastTitle())
            check("answered no: not pressed", !ok(r) && code(r) == "refused" && int("sent") == n, r)
            asker.next = [nil]
            r = await act(["action": "press", "find": "Send", "kind": "button"])
            check("no answer: not pressed", !ok(r) && code(r) == "no_answer" && int("sent") == n, r)
            asker.next = ["yes"]
            r = await act(["action": "press", "find": "Send", "kind": "button"])
            var did = await until { int("sent") == n + 1 }
            check("answered yes: pressed, once", ok(r) && did, r)
            before = asks()
            let m = int("button")
            r = await act(["action": "batch", "steps": [
                ["action": "press", "find": "Press me"], ["action": "press", "find": "Send", "kind": "button"], ["action": "press", "find": "Press me"],
            ]])
            await nap(0.3)
            let stoppedAt = ((r["steps"] as? [[String: Any]]) ?? []).last
            check("inside a batch such a step is refused, and nobody is asked",
                  !ok(r) && asks() == before && stoppedAt.map(code) == "alone" && int("sent") == n + 1 && int("button") == m + 1, r)

            n = int("deleted")
            asker.next = ["no"]
            r = await act(["action": "menu", "path": "Fixture > Delete Everything"])
            check("a menu command that deletes: asked, and not chosen on a no", !ok(r) && code(r) == "refused" && int("deleted") == n, r)
            asker.next = ["no"]
            r = await act(["action": "keys", "keys": "cmd+opt+ctrl+d"])
            check("its shortcut: read as the command it stands for, and asked",
                  !ok(r) && code(r) == "refused" && int("deleted") == n && lastDetail().contains("Delete Everything"), r, note: lastDetail())
            asker.next = ["yes"]
            r = await act(["action": "keys", "keys": "cmd+opt+ctrl+d"])
            did = await until { int("deleted") == n + 1 }
            check("the shortcut after a yes", ok(r) && did, r)
            before = asks()
            let bumps = int("menu")
            r = await act(["action": "keys", "keys": "cmd+opt+ctrl+b"])
            did = await until { int("menu") == bumps + 1 }
            check("a harmless shortcut isn't asked about", ok(r) && did && asks() == before, r)

            asker.next = ["no"]
            r = await act(["action": "tick", "find": "Allow tracking"])
            check("ticking “Allow …”: asked, and left alone on a no", !ok(r) && code(r) == "refused" && !flag("allowed"), r)
            let popBefore = str("popup")
            asker.next = ["no"]
            r = await act(["action": "select", "find": popBefore, "kind": "pop-up", "option": "Erase"])
            check("a pop-up option that erases: asked, and not chosen on a no", !ok(r) && code(r) == "refused" && str("popup") == popBefore, r)

            before = asks()
            r = await act(["action": "press", "find": "Clear list"])
            check("opening a dialog isn't asked about", ok(r) && asks() == before, r)
            n = int("confirmed")
            asker.next = ["no"]
            r = await act(["action": "press", "find": "OK", "kind": "button"])
            check("“OK” in a dialog that speaks of deleting: asked",
                  !ok(r) && code(r) == "refused" && int("confirmed") == n && lastDetail().contains("dialog"), r, note: lastDetail())
            asker.next = ["no"]
            r = await act(["action": "keys", "keys": "return"])
            check("Return, which would press that “OK”: asked", !ok(r) && code(r) == "refused" && int("confirmed") == n, r, note: lastDetail())
            before = asks()
            r = await act(["action": "press", "find": "Cancel", "kind": "button"])
            check("backing out of the dialog isn't asked about", ok(r) && asks() == before && int("confirmed") == n, r)
            _ = await act(["action": "press", "find": "Clear list"])
            asker.next = ["yes"]
            r = await act(["action": "press", "find": "OK", "kind": "button"])
            did = await until { int("confirmed") == n + 1 }
            check("“OK” after a yes", ok(r) && did, r)

            before = asks()
            r = await act(["action": "type", "find": "Message", "kind": "text field", "text": "hello"])
            check("typing beside a “Send” button isn't asked about", ok(r) && asks() == before, r)
            n = int("messages")
            asker.next = ["no"]
            r = await act(["action": "type", "find": "Message", "kind": "text field", "text": " there\n"])
            await nap(0.3)
            check("…but text that presses Return there is: asked, nothing typed on a no", !ok(r) && code(r) == "refused" && int("messages") == n, r,
                  note: lastDetail())
            asker.next = ["yes"]
            r = await act(["action": "type", "find": "Message", "kind": "text field", "text": "!\n"])
            did = await until { int("messages") == n + 1 }
            check("Return after a yes", ok(r) && did, r)

            before = asks()
            n = int("deleted")
            r = await act(["action": "keys", "keys": ["tab", "return"]])
            check("Return after Tab in one step: refused, it can't be judged in advance", !ok(r) && code(r) == "bad_request" && asks() == before, r)
            r = await act(["action": "keys", "keys": ["cmd+opt+ctrl+b", "space"]])
            check("Space after a shortcut in one step: refused", !ok(r) && code(r) == "bad_request" && asks() == before, r)
            r = await act(["action": "type", "find": "Message", "kind": "text field", "text": "a\tb\n"])
            check("typed text with a Tab and then a Return: refused", !ok(r) && code(r) == "bad_request" && asks() == before, r)

            // A file that runs when opened.
            let dir = NSTemporaryDirectory() + "captain-h2-\(getpid())/"
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            let marker = dir + "ran"
            let script = dir + "run-me.command"
            try? "#!/bin/sh\ntouch '\(marker)'\n".write(toFile: script, atomically: true, encoding: .utf8)
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script)
            let handler = NSWorkspace.shared.urlForApplication(toOpen: URL(fileURLWithPath: script)).flatMap { Bundle(url: $0)?.bundleIdentifier } ?? ""
            asker.next = []
            r = await act(["action": "open", "path": script])
            check("a script file isn't opened: the app that runs it isn't an agent's", !ok(r) && ["never", "no_answer"].contains(code(r)), r)
            store.terminals = true
            gate.once.insert(handler)
            asker.next = ["no"]
            r = await act(["action": "open", "path": script])
            check("with that app allowed, opening a file that runs still needs a yes",
                  !ok(r) && code(r) == "refused" && lastTitle().contains("open run-me.command"), r, note: lastTitle())
            store.terminals = false
            gate.once.remove(handler)
            await nap(0.4)
            check("the script never ran", !FileManager.default.fileExists(atPath: marker))
            try? FileManager.default.removeItem(atPath: dir)

            // A secret on the clipboard (a clipboard of the test's own).
            pb.clearContents()
            pb.setString("not-a-real-secret", forType: .string)
            pb.setString("", forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
            r = await act(["action": "clipboard"])
            check("a clipboard marked as secret isn't read", !ok(r) && code(r) == "secret" && r["text"] == nil, r)
        }

        // ── The frame on the window ──

        /// Where the fixture's window is, for what comes after.
        func frameOnWindow() async -> CGRect? {
            let fxEl = AXUIElementCreateApplication(pid)
            let fxWin = AX.elements(AX.attr(fxEl, kAXWindowsAttribute)).first { AX.string($0, kAXTitleAttribute) == "Captain hands fixture" }
            let fxFrame = fxWin.flatMap(AX.frame)
            _ = await act(["action": "press", "find": "Press me"])
            await nap(0.3)
            let drawn = HandsOverlay.shared.frameOnScreen
            check("a frame is on the window being worked",
                  drawn != nil && fxFrame != nil && abs(drawn!.midX - fxFrame!.midX) < 6 && abs(drawn!.width - fxFrame!.width) < 14,
                  note: "frame \(drawn.map { "\(Int($0.width))×\(Int($0.height))" } ?? "none")")
            check("the app says who is working, and where", store.working?.agent == "Test agent" && store.working?.paused == false)
            return fxFrame
        }

        // ── The person's own input (a made-up event with no mark of ours stands in for their hand) ──

        func stamp(_ cg: CGEvent, marked: Bool) -> NSEvent? {
            cg.timestamp = CGEventTimestamp(ProcessInfo.processInfo.systemUptime * 1_000_000_000)
            if marked { cg.setIntegerValueField(.eventSourceUserData, value: Synth.mark) }
            return NSEvent(cgEvent: cg)
        }

        func click(_ pt: CGPoint, marked: Bool = false) -> NSEvent? {
            CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left).flatMap { stamp($0, marked: marked) }
        }

        func key(_ codeOf: CGKeyCode, marked: Bool = false) -> NSEvent? {
            CGEvent(keyboardEventSource: nil, virtualKey: codeOf, keyDown: true).flatMap { stamp($0, marked: marked) }
        }

        func ownInput(_ fxFrame: CGRect?) async {
            var r: [String: Any], n: Int
            if let f = fxFrame {
                @MainActor func onTop(_ pt: CGPoint) -> Bool { HandsOverlay.isTop(pt, pid: pid, frame: f) }
                // Above the other windows for a moment (its app stays in the back), so nothing covers it.
                _ = await act(["action": "menu", "path": "Fixture > Float"])
                await nap(0.4)
                _ = await act(["action": "look"])
                await nap(0.3)
                let floating = HandsOverlay.shared.frameOnScreen
                check("the frame follows a window that floats above the others", floating != nil && abs(floating!.midX - f.midX) < 6)
                // Is the way to a thing clear? Asked only: no pointer moves here.
                do {
                    @MainActor func refOf(_ text: String) async -> AXUIElement? {
                        let r = await act(["action": "find", "text": text])
                        return s.refs.entries[firstRef(r)]?.ax
                    }
                    let ft = try? s.target(pid: pid)
                    if let ft, let tab3 = await refOf("Sheet3"), let tab2 = await refOf("Sheet2"), let press = await refOf("Press me"),
                       let web = await refOf("Web press"), let a = AX.frame(tab3), let b = AX.frame(press), let wb = AX.frame(web) {
                        let win = s.windowOf(press)
                        @MainActor func way(_ f: CGRect, _ el: AXUIElement) -> String? {
                            let pt = CGPoint(x: f.midX, y: f.midY)
                            return s.inTheWay(at: pt, ft, win) { s.reaches($0, el, at: pt, win) }
                        }
                        var raw: AXUIElement?
                        AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(a.midX), Float(a.midY), &raw)
                        check("the test strip answers with itself, not with the tab", raw != nil && !s.isSame(raw!, tab3), note: raw.map { s.desc($0) } ?? "nothing")
                        check("a tab of a strip that names only itself: the way is clear", way(a, tab3) == nil && way(AX.frame(tab2) ?? a, tab2) == nil, note: way(a, tab3) ?? "")
                        check("a plain button and a page's button: the way is clear", way(b, press) == nil && way(wb, web) == nil, note: (way(b, press) ?? "") + (way(wb, web) ?? ""))
                        let wrong = way(b, tab3) ?? ""
                        check("another button where a tab was meant is in the way, and is named", wrong.contains("Press me"), note: wrong)
                        check("in a page nothing but the thing itself will do", way(CGRect(x: wb.maxX + 60, y: wb.midY, width: 4, height: 4), web) != nil)
                    } else {
                        var missing: [String] = []
                        for what in ["Sheet3", "Sheet2", "Press me", "Web press"] where await refOf(what) == nil { missing.append(what) }
                        let strip = await act(["action": "find", "text": "Sheet"])
                        check("the things to ask about are found", false, note: "missing: \(missing), target \(ft != nil); " + ((strip["found"] as? [String]) ?? []).joined(separator: " / "))
                    }
                }
                // A point of the fixture's window that no other window covers.
                var spots: [CGPoint] = []
                for dy in stride(from: CGFloat(12), to: f.height, by: 60) {
                    for dx in stride(from: CGFloat(20), to: f.width, by: 60) { spots.append(CGPoint(x: f.minX + dx, y: f.minY + dy)) }
                }
                if let inside = spots.first(where: onTop) {
                    click(CGPoint(x: f.maxX + 5000, y: f.minY + 12)).map(InputWatch.shared.feed)
                    check("a click somewhere else doesn't pause the agent", !gate.paused)
                    click(inside, marked: true).map(InputWatch.shared.feed)
                    check("the app's own click doesn't pause it either", !gate.paused)
                    click(inside).map(InputWatch.shared.feed)
                    check("the person's click in the window pauses the agent at once", gate.paused && store.working?.paused == true)
                    n = int("button")
                    r = await act(["action": "press", "find": "Press me"])
                    check("paused: nothing is pressed", !ok(r) && code(r) == "paused" && int("button") == n, r)
                    r = await act(["action": "batch", "steps": [["action": "press", "find": "Press me"]]])
                    check("paused: a batch stops too", !ok(r) && int("button") == n, r)
                    r = await act(["action": "look"])
                    check("paused: it can still look", ok(r), r)
                    gate.goOn()
                    r = await act(["action": "press", "find": "Press me"])
                    check("told to go on: it acts again", ok(r) && int("button") == n + 1, r)
                    // The app's own ⌘C (reading the person's selection) and ⌘V are marked as its own.
                    let own = Synth.commandEvent(8, down: true).flatMap { NSEvent(cgEvent: $0) }
                    check("the app's own ⌘C carries its mark", own.map { !RealInput.notOurs($0) } == true)
                    own.map(InputWatch.shared.feed)
                    check("the app's own ⌘C doesn't pause the agent", !gate.paused)
                    // A pause outlives the run that set it; the person's next request to that agent ends it.
                    click(inside).map(InputWatch.shared.feed)
                    check("paused again by the person's click", gate.paused)
                    gate.goOn(asked: true)
                    r = await act(["action": "press", "find": "Press me"])
                    check("a new request from the person is their go-on: it acts again", !gate.paused && ok(r) && int("button") == n + 2, r)
                    check("the record says why it went on", store.log.last(where: { $0.words.contains("goes on") }) != nil)
                } else {
                    check("the pause checks were skipped: another window covers the fixture", true, note: "skipped")
                }
                _ = await act(["action": "menu", "path": "Fixture > Float"])
                await nap(0.2)
            }
        }

        // ── Stop ──

        func stopping() async {
            var r: [String: Any]
            _ = await act(["action": "look"])
            key(53).map(InputWatch.shared.feed)
            await nap(0.9)
            key(53).map(InputWatch.shared.feed)
            check("Esc, and Esc again much later: not a stop", !store.stopped.contains("Test agent"))
            await nap(0.9)
            key(53, marked: true).map(InputWatch.shared.feed)
            key(53, marked: true).map(InputWatch.shared.feed)
            check("Esc twice made by the app itself: not a stop", !store.stopped.contains("Test agent"))
            await nap(0.9)
            _ = await act(["action": "look"])
            key(53).map(InputWatch.shared.feed)
            key(53).map(InputWatch.shared.feed)
            await nap(0.2)
            check("Esc twice stops the agent", store.stopped.contains("Test agent"))
            check("stopped: the frame is gone", HandsOverlay.shared.frameOnScreen == nil && store.working == nil)
            let n = int("button")
            r = await act(["action": "press", "find": "Press me"])
            check("stopped: nothing is done", !ok(r) && code(r) == "stopped" && int("button") == n, r)
            r = await act(["action": "look"])
            check("stopped: nothing is read", !ok(r) && code(r) == "stopped" && r["outline"] == nil, r)
            let fresh = HandsSession(gate: HandsGate(store: store, agent: "Test agent", asker: asker, decks: []))
            fresh.gate.once.insert(fixtureKey)
            r = await fresh.run(["action": "look", "app": app])
            check("stopped holds for a new session of the same agent", !ok(r) && code(r) == "stopped", r)
            fresh.gate.release()
            store.letAgain("Test agent")
            r = await act(["action": "press", "find": "Press me"])
            check("only the person lets it again: then it works", ok(r) && int("button") == n + 1, r,
                  note: gate.paused ? "paused: the person \(gate.pausedBy); front app is the fixture: \(NSWorkspace.shared.frontmostApplication?.processIdentifier == pid)" : "")
        }

        // ── The window an agent works in comes to the front (on unless the person turns it off) ──

        func toTheFront() async {
            var r: [String: Any]
            if !args.contains("--no-front") {
                func isFront() -> Bool { NSWorkspace.shared.frontmostApplication?.processIdentifier == pid }
                func sendBack() async {
                    if let wasFront, isFront() { wasFront.activate() }
                    _ = await until(2) { !isFront() }
                    await nap(0.2)
                }
                let kept = UserDefaults(suiteName: "captain-front-selftest-\(getpid())")
                let one = HandsStore(defaults: kept)
                let byDefault = one.front
                one.front = false
                check("bringing the window to the front is on until the person turns it off, and their choice is kept",
                      byDefault && !HandsStore(defaults: kept).front)
                kept?.removePersistentDomain(forName: "captain-front-selftest-\(getpid())")

                await sendBack()
                store.front = true
                s.personBusy = { false }
                check("(the test window is behind another app)", !isFront())
                let n = int("button")
                r = await act(["action": "press", "find": "Press me"])
                check("to the front: a step brings the window it works in there, and it stays", ok(r) && int("button") == n + 1 && isFront(), r)
                r = await act(["action": "press", "find": "Press me"])
                check("to the front: the next step leaves it there", ok(r) && int("button") == n + 2 && isFront(), r)

                await sendBack()
                r = await act(["action": "look", "full": true])
                check("to the front: reading a window brings it there too, and the answer says so", ok(r) && isFront() && say(r).contains("(in front)"), r)

                await sendBack()
                s.personBusy = { true }
                let t0 = Date()
                r = await act(["action": "press", "find": "Press me"])
                check("to the front: not while the person is typing — the step is done where the window is",
                      ok(r) && int("button") == n + 3 && !isFront() && Date().timeIntervalSince(t0) < 4, r)
                let pause = Date().addingTimeInterval(0.6)
                s.personBusy = { Date() < pause }
                r = await act(["action": "press", "find": "Press me"])
                check("to the front: it waits for a pause in their typing, then comes", ok(r) && int("button") == n + 4 && isFront(), r)
                s.personBusy = { false }

                if let w = AX.elements(AX.attr(AXUIElementCreateApplication(pid), kAXWindowsAttribute)).first {
                    await sendBack()
                    AXUIElementSetAttributeValue(w, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
                    await nap(1.0)
                    r = await act(["action": "press", "find": "Press me"])
                    check("to the front: out of the Dock too", ok(r) && int("button") == n + 5 && isFront()
                          && (AX.attr(w, kAXMinimizedAttribute) as? Bool) == false, r)
                }

                await sendBack()
                let clicks = int("pointer")
                r = await act(["action": "press", "find": "Pointer only"])
                check("to the front: after a click with the pointer the window stays there", ok(r) && int("pointer") == clicks + 1 && isFront(), r)

                // Paused: the person has the window, and what an agent reads brings nothing forward.
                await sendBack()
                gate.pause("clicked")
                _ = await act(["action": "look"])
                check("to the front: not while the agent is paused", !isFront())
                gate.goOn()

                store.front = false
                await sendBack()
                r = await act(["action": "press", "find": "Press me"])
                check("switched off: the window is worked where it is", ok(r) && !isFront(), r)
            }
        }

        // ── Minimized: what still works, and what says it can't ──

        func minimized() async {
            var r: [String: Any]
            let appEl = AXUIElementCreateApplication(pid)
            if let w = AX.elements(AX.attr(appEl, kAXWindowsAttribute)).first {
                // The field that has the focus when the window goes to the Dock.
                _ = await act(["action": "set_text", "find": "Name", "kind": "text field", "text": "On screen"])
                AXUIElementSetAttributeValue(w, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
                await nap(1.0)
                let n = int("button")
                r = await act(["action": "press", "find": "Press me"])
                check("minimized: press still works", ok(r) && int("button") == n + 1, r)
                await nap(0.3)
                check("minimized: no frame is left hanging on the screen", HandsOverlay.shared.frameOnScreen == nil)
                r = await act(["action": "set_text", "find": "Name", "kind": "text field", "text": "In the Dock"])
                let told = await until { str("field") == "In the Dock" }
                check("minimized: text into the field that had the focus still works (the app is told)", ok(r) && told && int("fieldEdits") > 0, r)
                r = await act(["action": "set_text", "find": "Message", "kind": "text field", "text": "Unconfirmed"])
                check("minimized: text into another field is flagged as not confirmed", ok(r) && (r["unsure"] as? Bool) == true && way(r) == "value", r)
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
        }

        // ── The pointer: one real click, on the fixture's own button ──

        /// Where the person's mouse was before it.
        func pointer() async -> CGPoint? {
            var r: [String: Any], n: Int
            // The person's mouse is somewhere else than the last thing pressed (the pointer stays where an agent
            // leaves it, and the steps above left it on the fixture).
            if let was = Synth.pointer {
                Synth.move(to: CGPoint(x: was.x + (was.x > 500 ? -260 : 260), y: was.y + (was.y > 400 ? -180 : 180)))
                await nap(0.15)
            }
            let home = Synth.pointer
            let frontBefore = NSWorkspace.shared.frontmostApplication?.processIdentifier
            n = int("pointer")
            // A first move in the app: it begins at the person's mouse (what was pressed with the pointer above is forgotten).
            AgentPointer.shared.forgetSpots()
            // While it runs: is the agent's mark up, and where is the real pointer?
            var markSeen = false
            var seen: [CGPoint] = []
            let watch = Task { @MainActor in
                while !Task.isCancelled {
                    if AgentPointer.shared.showing {
                        markSeen = true
                        if let p = Synth.pointer { seen.append(p) }
                    }
                    await nap(0.04)
                }
            }
            let t0 = Date()
            r = await act(["action": "press", "find": "Pointer only"])
            let took = Date().timeIntervalSince(t0)
            watch.cancel()
            let clicked = await until { int("pointer") == n + 1 }
            check("a press-less button is clicked with the pointer", ok(r) && way(r) == "pointer" && clicked, r)
            let path = AgentPointer.shared.lastPath
            let hop = zip(path, path.dropFirst()).map { hypot($1.x - $0.x, $1.y - $0.y) }.max() ?? 0
            let far = (home != nil && path.last != nil) ? hypot(path.last!.x - home!.x, path.last!.y - home!.y) : 0
            let places = Set(seen.map { "\(Int($0.x / 4)),\(Int($0.y / 4))" }).count
            check("the pointer travels there in a second or more, it doesn't jump",
                  took >= 1.0 && path.count >= 40 && hop <= max(40, far / 8) && (AgentPointer.shared.lastGaveWay || far < 40 || places >= 6),
                  note: "took \(String(format: "%.2f", took)) s, \(path.count) places, longest hop \(Int(hop)) of \(Int(far)) pt, the real pointer seen at \(places)"
                    + (AgentPointer.shared.lastGaveWay ? " — the mouse was moved by hand on the way" : ""))
            check("on the way it wears the agent's mark, and the mark goes when it is back", markSeen && !AgentPointer.shared.showing)
            #if DEBUG
            if let to = ProcessInfo.processInfo.environment["CAPTAIN_POINTER_SHOT"], let png = AgentPointer.picture(name: "Scout") {
                try? png.write(to: URL(fileURLWithPath: to))
            }
            #endif
            await nap(0.2)
            let now = Synth.pointer
            let landed = path.last
            check("the pointer stays where the agent left it: it is not carried back to where the person had it",
                  AgentPointer.shared.lastGaveWay || (landed != nil && now != nil && hypot(landed!.x - now!.x, landed!.y - now!.y) < 4),
                  note: "left at \(landed.map { "\(Int($0.x)),\(Int($0.y))" } ?? "?"), is at \(now.map { "\(Int($0.x)),\(Int($0.y))" } ?? "?")")
            // The person moves the mouse away before the agent's next move.
            if let home { Synth.move(to: home); await nap(0.15) }
            check("the front app is put back", NSWorkspace.shared.frontmostApplication?.processIdentifier == frontBefore)
            // A double-click: two presses of the button, the second one said to be the second.
            n = int("pointer")
            let doubles = int("doubles")
            let t1 = Date()
            r = await act(["action": "press", "find": "Pointer only", "double": true])
            let took2 = Date().timeIntervalSince(t1)
            let twice = await until { int("pointer") == n + 2 && int("doubles") == doubles + 1 }
            check("a double-click is two clicks with the pointer, the second as the second", ok(r) && way(r) == "pointer" && twice, r,
                  note: "clicks \(int("pointer") - n), doubles \(int("doubles") - doubles)")
            // The second move in an app begins where the agent last had the pointer there, not where the person
            // has the mouse now: the real pointer is put there, and the way is a short one.
            let began = AgentPointer.shared.lastBegan
            let path2 = AgentPointer.shared.lastPath
            let near = { (a: CGPoint?, b: CGPoint?) -> Bool in a != nil && b != nil && hypot(a!.x - b!.x, a!.y - b!.y) < 12 }
            let homeIsThere = near(home, path.last)
            check("the agent's second move begins where its first one ended, not at the person's mouse",
                  homeIsThere || (near(began, path.last) && near(path2.first, path.last)),
                  note: "first ended at \(path.last.map { "\(Int($0.x)),\(Int($0.y))" } ?? "?"), second began at "
                    + "\(began.map { "\(Int($0.x)),\(Int($0.y))" } ?? "the real pointer"), the person's mouse was at "
                    + "\(home.map { "\(Int($0.x)),\(Int($0.y))" } ?? "?")")
            check("a move that begins on its target is not a second of standing still",
                  homeIsThere || AgentPointer.shared.lastGaveWay || took2 < took - 0.4,
                  note: "the first press took \(String(format: "%.2f", took)) s, the second \(String(format: "%.2f", took2)) s")
            await nap(0.2)
            let after2 = Synth.pointer
            check("…and the pointer stays there after it",
                  AgentPointer.shared.lastGaveWay || near(after2, path.last))
            // The speed is the person's: at fast, the same way from the same place takes less time.
            if let home, !homeIsThere {
                let chosen = HandsStore.shared.pointerSpeed
                HandsStore.shared.pointerSpeed = .fast
                AgentPointer.shared.forgetSpots()
                Synth.move(to: home)
                await nap(0.15)
                let t2 = Date()
                r = await act(["action": "press", "find": "Pointer only"])
                let tookFast = Date().timeIntervalSince(t2)
                HandsStore.shared.pointerSpeed = chosen
                check("at fast speed the same way takes less time", ok(r) && (AgentPointer.shared.lastGaveWay || tookFast < took - 0.2),
                      note: "normal \(String(format: "%.2f", took)) s, fast \(String(format: "%.2f", tookFast)) s")
            }

            // The person's mouse wins: moved by hand on the way, the real pointer is left where they put it.
            if let home {
                let theirs = CGPoint(x: home.x + (home.x > 500 ? -260 : 260), y: home.y + (home.y > 400 ? -180 : 180))
                // A whole way, from the person's mouse: the hand has time to take it.
                AgentPointer.shared.forgetSpots()
                Synth.move(to: home)
                await nap(0.15)
                n = int("pointer")
                let hand = Task { @MainActor in
                    _ = await until(2) { AgentPointer.shared.showing }
                    await nap(0.25)
                    // As the mouse itself would: no mark of this app's on it, and not one event but a run of them.
                    for _ in 0..<5 {
                        CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: theirs, mouseButton: .left)?.post(tap: .cghidEventTap)
                        await nap(0.012)
                    }
                }
                r = await act(["action": "press", "find": "Pointer only"])
                _ = await hand.value
                let clicked2 = await until { int("pointer") == n + 1 }
                await nap(0.2)
                let end = Synth.pointer
                check("the mouse moved by hand on the way: the click still lands, and the pointer is left where the person put it",
                      ok(r) && clicked2 && AgentPointer.shared.lastGaveWay && !AgentPointer.shared.showing
                        && end != nil && abs(end!.x - theirs.x) < 6 && abs(end!.y - theirs.y) < 6, r,
                      note: "put at \(Int(theirs.x)),\(Int(theirs.y)); ended at \(end.map { "\(Int($0.x)),\(Int($0.y))" } ?? "?")")
                Synth.move(to: home)
                await nap(0.1)
            }
            return home
        }

        // ── A strip of tabs the app draws itself: listed tab by tab, but "what is here?" is answered with the strip ──

        func tabStrip() async {
            var r: [String: Any]
            r = await act(["action": "press", "find": "Sheet3"])
            let tabbed = await until { str("tab") == "Sheet3" }
            check("a tab of a strip that only names itself at a point is clicked", ok(r) && way(r) == "pointer" && tabbed, r, note: "tab: " + str("tab"))
            check("…and the answer says it is selected now", changed(r).contains("Selected, Sheet3"), note: changed(r))
            r = await act(["action": "find", "text": "Sheet2"])
            let tabRef = firstRef(r)
            r = await act(["action": "press", "ref": tabRef])
            let tabbed2 = await until { str("tab") == "Sheet2" }
            check("…by its ref too", ok(r) && tabbed2, r)

            // This app's own panel floats over the place: the click goes through it, and it takes clicks again after.
            r = await act(["action": "find", "text": "Sheet3"])
            let place = s.refs.entries[firstRef(r)].flatMap { AX.frame($0.ax) }
            check("the tabs are still found after two picks", place != nil, r)
            if let f = place, let high = NSScreen.screens.first?.frame.height {
                func cover(_ own: Bool) -> NSPanel {
                    let p = NSPanel(contentRect: NSRect(x: f.minX - 180, y: high - f.maxY - 10, width: 280, height: f.height + 20),
                                    styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
                    p.level = own ? .floating : .statusBar
                    p.isReleasedWhenClosed = false
                    p.backgroundColor = .systemGray
                    p.orderFrontRegardless()
                    return p
                }
                var over = cover(true)
                await nap(0.3)
                r = await act(["action": "press", "find": "Sheet1"])
                let under = await until { str("tab") == "Sheet1" }
                check("this app's own panel over the place: the click goes through it", ok(r) && under, r)
                check("…and the panel takes clicks again", !over.ignoresMouseEvents)
                over.orderOut(nil)
                over = cover(false)
                await nap(0.3)
                r = await act(["action": "press", "find": "Sheet3"])
                await nap(0.2)
                check("a question waiting for the person is never clicked through, and the answer says what is in the way",
                      !ok(r) && code(r) == "covered" && str("tab") == "Sheet1" && say(r).contains("window of"), r)
                over.orderOut(nil)
                await nap(0.2)
            }
        }

        // ── Drag, and drop: the pad's slider, its card and the places to drop on ──

        func dragAndDrop(_ home: CGPoint?) async {
            var r: [String: Any], n: Int
            let pad = "Captain drag pad"
            r = await act(["action": "menu", "path": "Fixture > Drag pad"])
            let padUp = await until(3) { flag("padOpen") }
            await nap(0.6)
            check("the drag pad opens", ok(r) && padUp, r)
            // The pointer is where the thing was let go: it is not carried back.
            @MainActor func stayed() -> Bool {
                guard let end = AgentPointer.shared.lastPath.last, let now = Synth.pointer else { return false }
                return AgentPointer.shared.lastGaveWay || hypot(end.x - now.x, end.y - now.y) < 6
            }

            r = await act(["action": "drag", "find": "Level", "window": pad, "by": [90, 0]])
            let slid = await until { (70...97).contains(int("level")) }
            check("drag by a distance: a slider's knob is carried", ok(r) && way(r) == "pointer" && slid, r, note: "level \(int("level"))")
            await nap(0.2)
            check("after a drag the pointer stays where the thing was let go and the mark is gone", stayed() && !AgentPointer.shared.showing)
            check("a drag is seen: the pointer travels with the button held, it doesn't jump",
                  AgentPointer.shared.lastPath.count >= 30, note: "\(AgentPointer.shared.lastPath.count) places")

            n = int("drops")
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Done"])
            var landed = await until { str("dropped") == "card-a>Done" && int("drops") == n + 1 }
            check("drag a thing onto another: it is dropped there", ok(r) && landed && say(r).contains("Card A") && say(r).contains("Done"), r,
                  note: "the pad has: " + str("dropped"))

            // A place whose name says it can't be taken back: the person is asked first.
            n = int("drops")
            var asks = asker.asked.count
            asker.next = ["no"]
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Delete forever"])
            await nap(0.3)
            check("a drop on a place that says “Delete”: asked first, and a no means nothing is dragged",
                  !ok(r) && code(r) == "refused" && asker.asked.count == asks + 1 && asker.asked.last?.kind == .yes && int("drops") == n, r)
            asker.next = ["yes"]
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Delete forever"])
            landed = await until { str("dropped") == "card-a>Delete forever" }
            check("with a yes it is dropped there", ok(r) && landed, r)
            r = await act(["action": "batch", "window": pad, "steps": [["action": "drag", "find": "Card A", "to": "Delete forever"]]])
            check("such a drag is never inside a batch", !ok(r) && int("drops") == n + 1, r)

            r = await act(["action": "batch", "window": pad, "steps": [["action": "drag", "find": "Card A", "to": "Inbox"]]])
            landed = await until { str("dropped") == "card-a>Inbox" }
            check("a plain drag runs inside a batch", ok(r) && landed, r)

            // With "bring the window to the front" on, the drag leaves its window there.
            store.front = true
            s.personBusy = { false }
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.5) }
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Done"])
            landed = await until { str("dropped") == "card-a>Done" }
            check("to the front: after a drag the window stays there", ok(r) && landed
                  && NSWorkspace.shared.frontmostApplication?.processIdentifier == pid, r)
            store.front = false
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.5) }
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Inbox"])

            // By points in a picture of the window.
            r = await act(["action": "shot", "window": pad])
            let padWin = AX.elements(AX.attr(AXUIElementCreateApplication(pid), kAXWindowsAttribute)).first { AX.string($0, kAXTitleAttribute) == pad }
            if let f = padWin.flatMap({ AX.frame($0) }) {
                let bar = f.height - 250
                r = await act(["action": "drag", "window": pad, "at": [75, bar + 105], "to": [201, bar + 198], "of": [f.width, f.height]])
                landed = await until { str("dropped") == "card-a>Done" }
                check("drag from a point to a point in the window's picture", ok(r) && landed, r, note: "the pad has: " + str("dropped"))
            } else {
                check("drag from a point to a point in the window's picture", false, note: "the pad's window wasn't found")
            }
            r = await act(["action": "drag", "find": "Card A", "window": pad])
            check("a drag with no end is refused in words", !ok(r) && code(r) == "bad_request", r)

            // Into another window: the card's word lands in the text view of the main window, when nothing covers it.
            let before = str("textView")
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "start", "to_kind": "text area", "to_window": "Captain hands fixture"])
            let crossed = await until(2) { str("textView") != before && str("textView").contains("card-a") }
            check("drag into another window", (ok(r) && crossed) || code(r) == "covered", r,
                  note: code(r) == "covered" ? "the pad lies over the text view on this screen: refused as covered" : "")

            // Files from the disk.
            let file = NSTemporaryDirectory() + "captain-drop-\(getpid()).txt"
            try? "dropped by the self-test".write(toFile: file, atomically: true, encoding: .utf8)
            let fileName = (file as NSString).lastPathComponent
            n = int("fileDrops")
            r = await act(["action": "drop", "path": file, "find": "Done", "window": pad])
            landed = await until(2) { int("fileDrops") == n + 1 && str("droppedFile") == "Done:" + fileName }
            check("drop a file from the disk on a place in a window", ok(r) && way(r) == "pointer" && landed, r, note: "the pad has: " + str("droppedFile"))
            check("the record of a drop doesn't name the file", !((r["log"] as? String) ?? "").contains(fileName))
            await nap(0.2)
            check("after a drop the pointer stays where the files were let go and the mark is gone", stayed() && !AgentPointer.shared.showing)
            n = int("fileDrops")
            r = await act(["action": "drop", "path": file, "find": "Inbox", "window": pad])
            await nap(0.3)
            check("a place that takes no files: the agent is told, nothing is dropped", !ok(r) && code(r) == "cant" && int("fileDrops") == n, r)
            for never in ["~/.ssh/id_ed25519", "~/Library/Application Support/Google/Chrome/Default/Cookies", NSHomeDirectory(), "~/Documents/server.pem", "~/Documents/server.key", "~/work/.env"] {
                r = await act(["action": "drop", "path": never, "find": "Done", "window": pad])
                check("a key, a sign-in or the whole home folder is never dropped (\((never as NSString).lastPathComponent))",
                      !ok(r) && code(r) == "never" && int("fileDrops") == n, r)
            }
            let homeURL = FileManager.default.homeDirectoryForCurrentUser
            check("the person's documents may be dropped, in their cloud drive too",
                  NeverList.file(homeURL.appendingPathComponent("Documents/plan.pdf")) == nil
                    && NeverList.file(homeURL.appendingPathComponent("Library/Mobile Documents/com~apple~CloudDocs/plan.pdf")) == nil
                    && NeverList.file(URL(fileURLWithPath: file)) == nil)
            r = await act(["action": "drop", "path": "/no/such/file.txt", "find": "Done", "window": pad])
            check("a file that isn't there: said in words", !ok(r) && code(r) == "not_found", r)
            try? FileManager.default.removeItem(atPath: file)

            // The person's mouse wins: moved by hand while the button is held, the thing goes back and nothing is dropped.
            if let home {
                let theirs = CGPoint(x: home.x + (home.x > 500 ? -260 : 260), y: home.y + (home.y > 400 ? -180 : 180))
                n = int("drops")
                let hand = Task { @MainActor in
                    _ = await until(5) { AgentPointer.shared.carrying }
                    await nap(0.12)
                    for _ in 0..<5 {
                        CGEvent(mouseEventSource: nil, mouseType: .leftMouseDragged, mouseCursorPosition: theirs, mouseButton: .left)?.post(tap: .cghidEventTap)
                        await nap(0.012)
                    }
                }
                r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Done"])
                _ = await hand.value
                await nap(0.3)
                check("the mouse moved by hand during a drag: the thing is put back, nothing is dropped, and the agent is told",
                      !ok(r) && code(r) == "interrupted" && int("drops") == n && !AgentPointer.shared.showing, r)
                Synth.move(to: home)
                await nap(0.1)
            }
            // Stopped while it carries.
            n = int("drops")
            let stopper = Task { @MainActor in
                _ = await until(5) { AgentPointer.shared.carrying }
                await nap(0.1)
                store.stop("Test agent")
            }
            r = await act(["action": "drag", "find": "Card A", "window": pad, "to": "Done"])
            _ = await stopper.value
            await nap(0.3)
            check("stopped during a drag: nothing is dropped", !ok(r) && code(r) == "stopped" && int("drops") == n, r)
            store.stopped.removeAll { $0 == "Test agent" }
            if let home { Synth.move(to: home); await nap(0.1) }

            // Side by side.
            r = await act(["action": "show", "window": pad, "side": "left"])
            let placed = AX.elements(AX.attr(AXUIElementCreateApplication(pid), kAXWindowsAttribute)).first { AX.string($0, kAXTitleAttribute) == pad }.flatMap { AX.frame($0) }
            let screen = NSScreen.screens.map { HandsSession.top($0.visibleFrame) }.first { s in placed.map { s.intersects($0) } ?? false }
            check("show side=left: the window takes the left half of its screen",
                  ok(r) && placed != nil && screen != nil && abs(placed!.minX - screen!.minX) < 12 && abs(placed!.width - screen!.width / 2) < 12, r,
                  note: placed.map { "at \(Int($0.minX)), \(Int($0.width)) wide" } ?? "")
            r = await act(["action": "show", "window": pad, "side": "sideways"])
            check("a side that isn't one is refused in words", !ok(r) && code(r) == "bad_request", r)
            r = await act(["action": "menu", "path": "Fixture > Drag pad"])
            _ = await until(2) { !flag("padOpen") }
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { wasFront?.activate(); await nap(0.4) }
        }

        // ── The question window, and the label's Stop: only the person's own mouse answers them ──

        func questionWindow(_ home: CGPoint?) async {
            // The real question window: only the real mouse answers it.
            func madeUpClick(at pt: CGPoint) {
                for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                    CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
                    usleep(30_000)
                }
            }
            let real = PanelAsker()
            let asking = Task { @MainActor in
                await real.ask(AskRequest(kind: .yes, agent: "Test agent", title: "Test agent wants to press button “Send” in the fixture",
                                          detail: "This is a self-test. It closes by itself in a few seconds; there is nothing to answer.",
                                          answers: [.init(id: "no", title: "Don't"), .init(id: "yes", title: "Allow this once")], timeout: 3))
            }
            await nap(0.5)
            real.buttons["yes"]?.performClick(nil)
            await nap(0.15)
            let afterPress = real.turnedAway
            let spot = real.point(of: "yes")
            if let spot {
                Synth.click(at: spot)
                await nap(0.3)
                madeUpClick(at: spot)
                await nap(0.3)
            }
            if let home { CGWarpMouseCursorPosition(home) }
            let afterClicks = real.turnedAway
            let answer = await asking.value
            check("the question window: a press asked of its button does nothing", afterPress == 1)
            check("the question window: clicks made by a program do nothing", spot != nil && afterClicks == 3, note: "turned away \(afterClicks)")
            check("unanswered, the question closes with no yes", answer == nil)

            // The label's Stop, clicked by a program: not a stop. (The window floats for it, so the label is in reach.)
            _ = await act(["action": "menu", "path": "Fixture > Float"])
            await nap(0.3)
            _ = await act(["action": "press", "find": "Press me"])
            await nap(0.4)
            if let stop = HandsOverlay.shared.stopPoint {
                let was = HandsOverlay.shared.turnedAway
                madeUpClick(at: stop)
                await nap(0.3)
                if let home { CGWarpMouseCursorPosition(home) }
                let reached = HandsOverlay.shared.turnedAway == was + 1
                check("the label's Stop clicked by a program: turned away, not a stop", reached && !store.stopped.contains("Test agent"),
                      note: reached ? "" : "the click didn't reach the label")
            } else {
                check("the label's Stop check was skipped: no label on screen", true, note: "skipped")
            }
            _ = await act(["action": "menu", "path": "Fixture > Float"])
        }

        // ════ H5: a window that shares little of what it shows ════

        /// A picture of the canvas window, and where points of it are.
        struct CanvasPicture {
            let px: [Int]                   // its size
            let ppp: Double                 // pixels per point
            let place: [String: Any]        // the window's frame on the screen
            let bar: Double                 // the height of the title bar, in points
            let ix: Double                  // the drawn circle's middle, in the picture
            let iy: Double
        }

        func cact(_ d: [String: Any]) async -> [String: Any] {
            var d = d
            d["window"] = "Captain canvas"
            return await act(d)
        }

        /// The ref a piece of text got: "[t12] “Refill”" → "t12".
        func tref(_ text: String, in lines: String) -> String {
            for l in lines.components(separatedBy: "\n") where l.contains("“\(text)”") {
                if let a = l.range(of: "[t"), let b = l[a.upperBound...].firstIndex(of: "]") { return "t" + l[a.upperBound..<b] }
            }
            return ""
        }

        /// Its text, read off a picture of it. The refs of “Refill” and “Delete all”.
        func canvasText() async -> (refill: String, wipe: String) {
            var r: [String: Any]
            // A new build's first text read takes the system over half a minute, once: these checks start after it.
            let readerReady = await TextReader.shared.wait(90)
            check("the reader of pictures is ready", readerReady)
            _ = await act(["action": "menu", "path": "Fixture > Canvas"])
            _ = await until(3) { flag("canvasOpen") }
            await nap(0.7)
            r = await cact(["action": "look"])
            let co = (r["outline"] as? String) ?? ""
            check("look at a window that shares little: its text comes from a picture of it",
                  ok(r) && co.contains("shares little") && !tref("Refill", in: co).isEmpty && !tref("Delete all", in: co).isEmpty, r,
                  note: "\((r["ms"] as? Int) ?? 0) ms")
            check("a control with no name says what it is beside", co.contains("button (no name; beside “Sync now”)"))
            check("text the outline has already isn't listed again", tref("Sync now", in: co).isEmpty)
            r = await cact(["action": "see"])
            let seen = (r["outline"] as? String) ?? ""
            let refill = tref("Refill", in: seen)
            let wipe = tref("Delete all", in: seen)
            check("see: the text in a picture of the window, each piece with a ref", ok(r) && !refill.isEmpty && !wipe.isEmpty && !tref("Count: 0", in: seen).isEmpty,
                  r, note: "read in \((r["read_ms"] as? Int) ?? 0) ms")
            check("the same text keeps its ref from one read to the next", refill == tref("Refill", in: co))
            r = await cact(["action": "see", "text": "count"])
            check("see with text: only what matches", ok(r) && (r["count"] as? Int) == 1, r)
            r = await act(["action": "look"])
            check("a window with an outline of its own isn't read from a picture", ok(r) && (r["seen"] as? Int) == 0)
            return (refill, wipe)
        }

        /// Text known only by picture, pressed. How often the person had been asked before the last yes.
        func canvasPresses(_ refill: String, _ wipe: String) async -> Int {
            var r: [String: Any], n: Int
            // A press on text known only by picture: checked, clicked, and the picture read again.
            let front5 = NSWorkspace.shared.frontmostApplication?.processIdentifier
            n = int("canvasRefill")
            r = await act(["action": "press", "ref": refill])
            var hit5 = await until { int("canvasRefill") == n + 1 }
            check("text read off a picture is clicked", ok(r) && way(r) == "pointer" && hit5, r)
            check("the answer says what changed in the picture", changed(r).contains("“Count: 0”") && changed(r).contains("“Count: 1”"), note: changed(r))
            let lastRecord = store.log.last?.words ?? ""
            check("the record says a text was clicked, never which", lastRecord.contains("Clicked text") && !lastRecord.contains("Refill"), note: lastRecord)
            await nap(0.6)
            let now5 = Synth.pointer
            let end5 = AgentPointer.shared.lastPath.last
            check("after it the pointer stays where it clicked, and the front app is put back",
                  (AgentPointer.shared.lastGaveWay || (end5 != nil && now5 != nil && hypot(end5!.x - now5!.x, end5!.y - now5!.y) < 4))
                      && NSWorkspace.shared.frontmostApplication?.processIdentifier == front5)
            n = int("canvasRefill")
            r = await cact(["action": "press", "find": "Refill"])
            hit5 = await until { int("canvasRefill") == n + 1 }
            check("press by name: the outline has no such thing, the picture does", ok(r) && hit5, r)
            r = await cact(["action": "press", "find": "No such words here"])
            check("…and when the picture has none either, it says so", !ok(r) && code(r) == "not_found", r)
            n = int("canvasRefill")
            r = await cact(["action": "press", "find": "fill"])
            check("…part of a word is not that word", !ok(r) && code(r) == "not_found" && int("canvasRefill") == n, r)

            // What the text says decides whether the person is asked.
            var asked5 = asks()
            asker.next = ["no"]
            n = int("canvasDeleted")
            r = await act(["action": "press", "ref": wipe])
            check("text that says “delete” needs a yes: the person says no, nothing is clicked",
                  !ok(r) && code(r) == "refused" && int("canvasDeleted") == n && asks() == asked5 + 1 && lastTitle().contains("Delete all"), r, note: lastTitle())
            asked5 = asks()
            r = await act(["action": "batch", "steps": [["action": "press", "ref": wipe]]])
            check("…inside a batch it is refused, and nobody is asked", !ok(r) && code(r) == "alone" && asks() == asked5 && int("canvasDeleted") == n, r)
            asker.next = ["yes"]
            r = await act(["action": "press", "ref": wipe])
            hit5 = await until { int("canvasDeleted") == n + 1 }
            check("…with a yes it is clicked, once", ok(r) && hit5 && int("canvasDeleted") == n + 1, r)

            // The text went somewhere else under another name: the old ref is not a place to click.
            let shuffles = int("canvasShuffles")
            _ = await act(["action": "menu", "path": "Fixture > Shuffle"])
            _ = await until { int("canvasShuffles") == shuffles + 1 }
            await nap(0.4)
            n = int("canvasRefill")
            r = await act(["action": "press", "ref": refill])
            check("text that is no longer there isn't clicked: see again", !ok(r) && code(r) == "look_again" && int("canvasRefill") == n, r)
            r = await cact(["action": "press", "find": "Restock"])
            hit5 = await until { int("canvasRefill") == n + 1 }
            check("…what stands there now is found by its own words", ok(r) && hit5, r)
            s.allowPointer = false
            n = int("canvasRefill")
            r = await cact(["action": "press", "find": "Restock"])
            check("no pointer allowed: a click on a picture is refused", !ok(r) && code(r) == "needs_pointer" && int("canvasRefill") == n, r)
            s.allowPointer = true
            return asked5
        }

        /// Points in a picture of it, and parts of it.
        func canvasPoints() async -> CanvasPicture {
            var r: [String: Any], n: Int, hit5: Bool
            // A point in a picture: the last resort, checked the same way.
            // In a window nothing was read or pictured of, a point is a place in nothing: refused.
            let unread = HandsSession(gate: gate)
            unread.board = pb
            r = await unread.run(["action": "press", "app": app, "window": "Captain canvas", "at": [500, 500], "of": [1000, 1000]])
            check("a point in a window nothing was read or pictured of is refused", !ok(r) && code(r) == "bad_request" && say(r).contains("none was taken yet"), r)
            // Once the window was read (its texts were told with their places on the grid), a point is a place in
            // that reading's picture: no picture has to be taken first.
            r = await unread.run(["action": "see", "app": app, "window": "Captain canvas"])
            r = await unread.run(["action": "press", "app": app, "window": "Captain canvas", "at": [975, 975], "of": [1000, 1000], "exact": true])
            check("after a reading of the window a point is a place in what was read: no picture has to be taken first",
                  ok(r) && say(r).contains("the point ("), r)
            r = await cact(["action": "shot"])
            let shotPath = (r["path"] as? String) ?? ""
            let px = (r["pixels"] as? [Int]) ?? [0, 0]
            let ppp = (r["pixels_per_point"] as? Double) ?? 0
            let place = (r["window"] as? [String: Any]) ?? [:]
            let winH = (place["height"] as? Double) ?? 0
            check("a picture of it, with its size and scale", ok(r) && px[0] > 100 && ppp > 0 && winH > 280, r)
            try? FileManager.default.removeItem(atPath: shotPath)
            // The drawn circle has no words and no name: its middle, counted from the window's top-left corner.
            let bar = winH - 280
            let ix = 37.0 * ppp
            let iy = (bar + 177.0) * ppp
            n = int("canvasIcon")
            r = await cact(["action": "press", "at": [ix, iy]])
            hit5 = await until { int("canvasIcon") == n + 1 }
            check("a point in the picture is clicked", ok(r) && way(r) == "pointer" && hit5 && say(r).contains("the point ("), r)
            check("…and the answer says what changed", changed(r).contains("Icon presses: 1"), note: changed(r))
            n = int("canvasIcon")
            r = await cact(["action": "press", "at": [ix / Double(px[0]) * 1000, iy / Double(px[1]) * 1000], "of": [1000, 1000]])
            hit5 = await until { int("canvasIcon") == n + 1 }
            check("a point given in another picture size (of) lands on the same place", ok(r) && hit5, r)
            r = await cact(["action": "press", "at": [Double(px[0]) + 50, 10]])
            check("a point outside the picture is refused", !ok(r) && code(r) == "bad_request", r)
            // A part of the picture, named on a grid of 1000 by 1000 (of): that share of the window, whatever the picture's size.
            r = await cact(["action": "shot", "region": [500, 250, 1000, 750], "of": [1000, 1000]])
            let partPlace = (r["window"] as? [String: Any]) ?? [:]
            let winW = (place["width"] as? Double) ?? 0
            check("a region on a grid of 1000 is that share of the window",
                  ok(r) && winW > 0 && abs(((partPlace["width"] as? Double) ?? 0) - winW / 2) <= 2
                  && abs(((partPlace["height"] as? Double) ?? 0) - winH / 2) <= 2
                  && abs(((partPlace["x"] as? Double) ?? 0) - (((place["x"] as? Double) ?? 0) + winW / 2)) <= 2, r)
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
            r = await cact(["action": "shot", "region": [500, 250, 1200, 750], "of": [1000, 1000]])
            check("…and what of it is past the grid's edge is left out", ok(r) && abs(((((r["window"] as? [String: Any]) ?? [:])["width"] as? Double) ?? 0) - winW / 2) <= 2, r)
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
            // A thin strip across the window: pictured as asked, unless more around it may be added (grow); the
            // answer names the part it pictured, in what the region was counted in.
            r = await cact(["action": "shot", "region": [0, 0, 1000, 60], "of": [1000, 1000]])
            let thin = (r["region"] as? [Double]) ?? []
            let thinPx = (r["pixels"] as? [Int]) ?? [0, 0]
            check("a thin strip is pictured as it was asked for, and the answer names the part pictured",
                  ok(r) && thin.count == 4 && abs(thin[3] - 60) < 1 && abs(thin[2] - 1000) < 1 && !say(r).contains("thin strip"), r, note: "\(thin) \(thinPx)")
            check("a part of the window is never pictured with less detail than the whole picture had, and a small window's part isn't called blurry",
                  thinPx[0] >= px[0] && !say(r).contains("hardly sharper"), note: "\(thinPx[0]) pixels across, the whole had \(px[0])")
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
            r = await cact(["action": "shot", "region": [0, 0, 1000, 60], "of": [1000, 1000], "grow": true])
            let grown = (r["region"] as? [Double]) ?? []
            let grownPx = (r["pixels"] as? [Int]) ?? [0, 1]
            check("…with grow, more of the window around it is in the picture, at most four times as wide as high, and the answer says which part",
                  ok(r) && grown.count == 4 && grown[3] > 200 && abs(grown[2] - 1000) < 1 && grown[0] == 0 && grown[1] == 0
                  && Double(grownPx[0]) / Double(max(grownPx[1], 1)) <= 4.05 && say(r).contains("thin strip"), r, note: "\(grown) \(grownPx)")
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
            // A name that is some of the words of a longer piece: pressed at those words, not at the piece's middle.
            // (“Orders board” is one line: the point is on “Orders”, what is meant is “board”.)
            r = await cact(["action": "press", "at": [40.0 * ppp, (bar + 26) * ppp], "expect": "board"])
            check("a point on other words of the piece that says the name: the name's own words are clicked, and the answer says so",
                  ok(r) && say(r).contains("its own words are what was clicked"), r)
            r = await cact(["action": "press", "at": [300.0 * ppp, (bar + 255) * ppp], "expect": "board"])
            check("…far from it nothing is clicked, and the answer gives the place of those words in the longer piece",
                  !ok(r) && code(r) == "not_that" && say(r).contains("(words of [t") && say(r).contains("“board” at ["), r)
            // A drawn button with its label: a point just above its edge means the button, and its middle is clicked.
            // (The board is shuffled here: the button is “Restock”, at 220, 150, 130 wide and 34 high.)
            let bx = (220.0 + 24) * ppp, by = (bar + 150 - 5) * ppp
            n = int("canvasRefill")
            r = await cact(["action": "press", "at": [bx, by], "exact": true])
            await nap(0.4)
            check("exact: the very point is clicked, beside the button", ok(r) && int("canvasRefill") == n && say(r).contains("the point ("), r)
            check("…and a click that did nothing says so from the pictures: nothing in the picture changed",
                  say(r).contains("Nothing in the picture of the window changed") && (r["picture_changed"] as? Bool) == false, r)
            check("…and comes with a close-up of where the click went, the spot ringed",
                  (r["image_kind"] as? String) == "aim" && ((r["image"] as? String)?.isEmpty == false) && (r["image_box"] as? [Int])?.count == 4
                  && say(r).contains("A close-up of where the click went"), r)
            r = await cact(["action": "press", "at": [bx, by]])
            hit5 = await until { int("canvasRefill") == n + 1 }
            check("a point just beside a drawn button clicks the button's middle, and says so",
                  ok(r) && hit5 && say(r).contains("the middle of the button “Restock”") && say(r).contains("just beside"), r)
            return CanvasPicture(px: px, ppp: ppp, place: place, bar: bar, ix: ix, iy: iy)
        }

        /// Its drawn keys, side by side.
        func canvasKeys(_ picture: CanvasPicture) async {
            let ppp = picture.ppp, bar = picture.bar
            var r: [String: Any], n: Int
            // Three drawn keys side by side (the shuffled board has them: “Keep” at 26, 62, “Toss” at 86, “Hold”
            // at 146, each 54 wide and 30 high; “Hold” is drawn greyed out). Each is a piece of its own.
            r = await cact(["action": "see"])
            let keysSeen = (r["outline"] as? String) ?? ""
            let tossRef = tref("Toss", in: keysSeen), holdRef = tref("Hold", in: keysSeen)
            check("keys drawn side by side are each a piece of text with its own ref",
                  ok(r) && !tref("Keep", in: keysSeen).isEmpty && !tossRef.isEmpty && !keysSeen.contains("Keep Toss"), r, note: keysSeen)
            check("the one drawn greyed out reads as greyed out, the others don't",
                  keysSeen.components(separatedBy: "\n").contains { $0.contains("“Hold”") && $0.contains("(greyed out)") }
                  && !keysSeen.components(separatedBy: "\n").contains { $0.contains("“Toss”") && $0.contains("greyed") } && say(r).contains("greyed out"), r)
            n = int("canvasToss")
            let keepN = int("canvasKeep")
            r = await cact(["action": "press", "ref": tossRef])
            var hitKey = await until { int("canvasToss") == n + 1 }
            check("a press on one key's ref clicks that key, not its neighbour", ok(r) && hitKey && int("canvasKeep") == keepN, r)
            check("each thing read off a picture is listed with its place on the picture's grid",
                  keysSeen.components(separatedBy: "\n").contains { $0.contains("“Toss”") && $0.contains(" at [") }, note: keysSeen)
            // (A press on “Toss” draws nothing new; one on “Restock” changes the count the board shows.)
            n = int("canvasRefill")
            r = await cact(["action": "press", "find": "Restock"])
            _ = await until { int("canvasRefill") == n + 1 }
            check("an act in a window worked from its picture comes with a picture of the part it changed",
                  (r["by_picture"] as? Bool) == true && (r["picture_changed"] as? Bool) == true && r["image_kind"] == nil
                  && ((r["image"] as? String)?.isEmpty == false) && (r["image_box"] as? [Int])?.count == 4 && say(r).contains("The picture of the window changed"), r)
            // A point given with what it is meant for: the name counts where the point is a key off.
            n = int("canvasToss")
            var keepWas = int("canvasKeep")
            r = await cact(["action": "press", "at": [(26.0 + 27) * ppp, (bar + 62 + 15) * ppp], "expect": "Toss"])
            hitKey = await until { int("canvasToss") == n + 1 }
            check("a point on one key given as meant for its neighbour clicks the neighbour, and says so",
                  ok(r) && hitKey && int("canvasKeep") == keepWas && say(r).contains("right beside it"), r)
            keepWas = int("canvasKeep")
            r = await cact(["action": "press", "at": [(26.0 + 27) * ppp, (bar + 62 + 15) * ppp], "expect": "Launch"])
            await nap(0.4)
            check("…meant for something the picture doesn't show: nothing is clicked", !ok(r) && code(r) == "not_that" && int("canvasKeep") == keepWas, r)
            r = await cact(["action": "press", "at": [(26.0 + 27) * ppp, (bar + 62 + 15) * ppp], "expect": "Keep"])
            hitKey = await until { int("canvasKeep") == keepWas + 1 }
            check("…meant for the key it is on: that key is clicked", ok(r) && hitKey, r)
            n = int("canvasHold")
            r = await cact(["action": "press", "ref": holdRef])
            await nap(0.4)
            check("a press on the greyed-out key's ref is refused: it is off", !ok(r) && code(r) == "off" && int("canvasHold") == n, r)
            let hx = (146.0 + 8) * ppp, hy = (bar + 62 + 6) * ppp
            r = await cact(["action": "press", "at": [hx, hy]])
            await nap(0.4)
            check("…and so is a point on it", !ok(r) && code(r) == "off" && int("canvasHold") == n, r)
            r = await cact(["action": "press", "at": [hx, hy], "exact": true])
            hitKey = await until { int("canvasHold") == n + 1 }
            check("…unless the very point is asked for (exact)", ok(r) && hitKey, r)
            n = int("canvasToss")
            keepWas = int("canvasKeep")
            r = await cact(["action": "press", "at": [(80.0 + 3) * ppp, (bar + 62 + 15) * ppp]])
            await nap(0.4)
            check("a point on the edge between two keys clicks neither, and says why",
                  !ok(r) && code(r) == "between" && int("canvasToss") == n && int("canvasKeep") == keepWas, r)
            r = await cact(["action": "press", "at": [(86.0 + 4) * ppp, (bar + 62 + 4) * ppp]])
            hitKey = await until { int("canvasToss") == n + 1 }
            check("a point in a key's corner clicks the key's middle", ok(r) && hitKey && say(r).contains("the middle of the button “Toss”"), r)
            // A point that came with a part of the window and is a place inside that part as it was given, too
            // (alone): what is at the two places tells which one is meant, and nothing is guessed.
            let keepAt: [Double] = [(26.0 + 27) * ppp, (bar + 62 + 15) * ppp], tossAt: [Double] = [(86.0 + 27) * ppp, (bar + 62 + 15) * ppp]
            n = int("canvasToss")
            keepWas = int("canvasKeep")
            r = await cact(["action": "press", "at": keepAt, "alone": tossAt])
            await nap(0.4)
            check("a point that can mean two places with different things at them clicks neither, and names both",
                  !ok(r) && code(r) == "two_places" && say(r).contains("“Keep”") && say(r).contains("“Toss”")
                  && int("canvasToss") == n && int("canvasKeep") == keepWas, r)
            r = await cact(["action": "press", "at": keepAt, "alone": tossAt, "expect": "Toss"])
            hitKey = await until { int("canvasToss") == n + 1 }
            check("…the name of what is meant settles it: the place that says it is clicked, and the answer says which was taken",
                  ok(r) && hitKey && int("canvasKeep") == keepWas && say(r).contains("taken as a place in the window"), r)
            n = int("canvasToss")
            r = await cact(["action": "press", "at": keepAt, "alone": tossAt, "expect": "Keep"])
            hitKey = await until { int("canvasKeep") == keepWas + 1 }
            check("…named for the place as it was counted, that one is clicked", ok(r) && hitKey && int("canvasToss") == n && !say(r).contains("taken as a place"), r)
            n = int("canvasRefill")
            r = await cact(["action": "press", "at": [(220.0 + 30) * ppp, (bar + 150 + 17) * ppp], "alone": [(220.0 + 100) * ppp, (bar + 150 + 17) * ppp]])
            hitKey = await until { int("canvasRefill") == n + 1 }
            check("…and two places on the same button are one thing: it is clicked", ok(r) && hitKey, r)
        }

        /// Searched, and a window of its own that a step in it opens.
        func canvasFinds(_ picture: CanvasPicture) async {
            let ix = picture.ix, iy = picture.iy
            var r: [String: Any], n: Int
            // find, in a window whose outline names next to nothing: what a picture of it reads counts too.
            r = await cact(["action": "find", "text": "Restock"])
            let foundSeen = ((r["found"] as? [String]) ?? []).joined(separator: "\n")
            check("find looks through what a picture of the window reads when its outline has no such thing",
                  ok(r) && (r["by_picture"] as? Bool) == true && foundSeen.contains("“Restock”") && foundSeen.contains(" at [")
                  && !tref("Restock", in: foundSeen).isEmpty && say(r).contains("a picture of the window reads it"), r)
            r = await cact(["action": "find", "text": "board"])
            check("…words inside a longer piece come with their own place",
                  ok(r) && (((r["found"] as? [String]) ?? []).first ?? "").contains("“board” at [") && say(r).contains("with expect"), r)
            r = await cact(["action": "find", "text": "no such words anywhere"])
            check("…and what no picture reads either is still nothing", ok(r) && (r["count"] as? Int) == 0 && say(r).contains("Nothing in"), r)
            // A step opens a window of its own that draws what it shows: it is read at once, on its own grid,
            // and what of it shows over the first window isn't told as a change of the first.
            _ = await act(["action": "menu", "path": "Fixture > Side"])
            await nap(0.3)
            n = int("canvasIcon")
            r = await cact(["action": "press", "at": [ix, iy]])
            let sideUp = await until(3) { flag("sideOpen") }
            let openedSeen = (r["opened"] as? String) ?? ""
            let lanternLine = openedSeen.components(separatedBy: "\n").first { $0.contains("“Lantern”") } ?? ""
            check("a window opened by a step in a window worked from its picture is read from its own picture, on its own grid",
                  ok(r) && sideUp && say(r).contains("“Captain side” opened") && openedSeen.contains("its own grid")
                  && lanternLine.contains(" at [") && openedSeen.contains("“Compass”"), r, note: openedSeen)
            check("…and its words aren't told as a change of the first window", !changed(r).contains("Lantern") && !changed(r).contains("Compass"), note: changed(r) + " | " + say(r))
            // The place the answer gave for “Lantern”, as a point in the new window: no picture has to be taken first.
            var lanternAt: [Double] = []
            if let a = lanternLine.range(of: " at ["), let b = lanternLine.range(of: "]", range: a.upperBound..<lanternLine.endIndex) {
                lanternAt = lanternLine[a.upperBound..<b.lowerBound].split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            }
            n = int("sideLantern")
            r = await act(["action": "press", "window": "Captain side", "at": lanternAt, "of": [1000, 1000], "expect": "Lantern"])
            let hitKey = await until { int("sideLantern") == n + 1 }
            check("…a place it was told at is a point in the new window", lanternAt.count == 2 && ok(r) && hitKey, r)
            _ = await act(["action": "menu", "path": "Fixture > Side"])
            _ = await until(3) { !flag("sideOpen") }
            await nap(0.3)
        }

        func canvasHeldKeys(_ picture: CanvasPicture) async {
            let ppp = picture.ppp, bar = picture.bar
            var r: [String: Any], n: Int
            // Keys in a window that goes by the key and by how long it is down (a game): a letter goes out as its
            // own key, a tap has time in it, and hold keeps keys down together.
            _ = await cact(["action": "press", "at": [(220.0 + 65) * ppp, (bar + 150 + 17) * ppp]])
            await nap(0.4)
            let dKey = Int(Synth.layout["d"] ?? 999)
            n = int("keyUps")
            r = await cact(["action": "keys", "keys": "d"])
            var keyed = await until { int("keyUps") == n + 1 }
            check("a letter sent to a window that goes by the key is that key, down long enough to be seen",
                  ok(r) && keyed && int("keyCode") == dKey && str("keyChar") == "d" && int("keyMs") >= 25, r,
                  note: "code \(int("keyCode")) “\(str("keyChar"))” \(int("keyMs")) ms")
            check("…and the answer says once that keys can be held", say(r).contains("hold=seconds"), r)
            n = int("keyUps")
            r = await cact(["action": "keys", "keys": "right right right"])
            keyed = await until { int("keyUps") == n + 3 }
            check("…keys one after another are each a press of their own, and the hint isn't said twice",
                  ok(r) && keyed && int("keyCode") == 124 && int("keyMs") >= 25 && !say(r).contains("hold=seconds"), r,
                  note: "ups \(int("keyUps") - n) \(int("keyMs")) ms")
            n = int("keyUps")
            r = await cact(["action": "keys", "keys": "d", "hold": 0.8])
            keyed = await until(3) { int("keyUps") == n + 1 }
            check("keys with hold stay down that long", ok(r) && keyed && int("keyCode") == dKey && (700...1500).contains(int("keyMs"))
                  && say(r).contains("Held d down for"), r, note: "\(int("keyMs")) ms")
            n = int("keyUps")
            r = await cact(["action": "keys", "keys": "right d", "hold": 0.5])
            keyed = await until(3) { int("keyUps") == n + 2 }
            check("…several go down together and all come up", ok(r) && keyed && int("keysTogether") == 2 && (400...1200).contains(int("keyMs")),
                  r, note: "together \(int("keysTogether")) \(int("keyMs")) ms")
            n = int("keyDowns")
            r = await cact(["action": "keys", "keys": "d", "hold": 99])
            check("a hold longer than the most is refused, and nothing is sent", !ok(r) && code(r) == "bad_request" && int("keyDowns") == n, r)
            r = await cact(["action": "keys", "keys": "a s d f g", "hold": 0.3])
            check("…and so is a hold of more keys than a hand holds", !ok(r) && code(r) == "bad_request" && int("keyDowns") == n, r)
        }

        func canvasWheel() async {
            var r: [String: Any], n: Int
            // The wheel and a pinch at a point of a window with no scroll bar: real ones, where the pointer is.
            _ = await cact(["action": "shot"])
            let mid: [Double] = [500, 600]
            n = int("wheels")
            r = await cact(["action": "scroll", "at": mid, "of": [1000, 1000], "dir": "down", "notches": 3])
            var turned = await until(3) { int("wheels") == n + 3 }
            check("the wheel turned at a point reaches what is under it, a notch at a time",
                  ok(r) && turned && int("wheelY") == -3 && int("wheelX") == 0 && say(r).contains("Turned the wheel 3 notches down"), r,
                  note: "wheels \(int("wheels") - n) y \(int("wheelY")) x \(int("wheelX"))")
            check("…and the answer says what it changed in the picture", (r["picture_changed"] as? Bool) == true, r)
            n = int("wheels")
            r = await cact(["action": "scroll", "at": mid, "of": [1000, 1000], "dir": "left"])
            turned = await until(3) { int("wheels") == n + 3 }
            check("…sideways too, three notches when no number is given", ok(r) && turned && int("wheelX") == 3 && int("wheelY") == -3, r,
                  note: "x \(int("wheelX")) y \(int("wheelY"))")
            _ = await cact(["action": "scroll", "at": mid, "of": [1000, 1000], "dir": "right", "notches": 3])
            r = await cact(["action": "scroll", "at": mid, "of": [1000, 1000], "dir": "up", "notches": 3])
            turned = await until(3) { int("wheelY") == 0 && int("wheelX") == 0 }
            check("…and back the other way", ok(r) && turned, r, note: "x \(int("wheelX")) y \(int("wheelY"))")
            n = int("wheels")
            r = await cact(["action": "scroll", "at": mid, "of": [1000, 1000], "dir": "top"])
            check("with a point there is no top or bottom: nothing is turned", !ok(r) && code(r) == "bad_request" && int("wheels") == n, r)
            r = await cact(["action": "zoom", "at": mid, "of": [1000, 1000], "notches": 2])
            check("a zoom says which way", !ok(r) && code(r) == "bad_request" && int("wheels") == n && int("pinches") == 0, r)
            r = await cact(["action": "zoom", "at": mid, "of": [1000, 1000], "dir": "in", "notches": 2])
            var pinched = await until(3) { int("pinchEnds") == 1 }
            check("a pinch made at a point reaches what is under it, and makes it that much bigger",
                  ok(r) && pinched && (350...450).contains(int("pinchMilli")) && say(r).contains("Zoomed in") && say(r).contains("a pinch"), r,
                  note: "pinches \(int("pinches")) milli \(int("pinchMilli")) ends \(int("pinchEnds"))")
            check("…and what it changed is told", (r["picture_changed"] as? Bool) == true && !say(r).contains("another way"), r)
            r = await cact(["action": "zoom", "dir": "out", "notches": 2])
            pinched = await until(3) { int("pinchEnds") == 2 }
            check("…out again, in the middle of the window when no point is given",
                  ok(r) && pinched && abs(int("pinchMilli")) <= 2 && say(r).contains("the middle of the window"), r, note: "milli \(int("pinchMilli"))")
            n = int("wheels")
            r = await cact(["action": "zoom", "at": mid, "of": [1000, 1000], "dir": "in", "how": "cmd+wheel", "notches": 2])
            turned = await until(3) { int("wheels") == n + 2 }
            check("a zoom by the wheel with ⌘ held is that, the key with it",
                  ok(r) && turned && int("wheelCmd") == 2 && int("wheelY") == 0 && say(r).contains("the wheel with ⌘ held"), r,
                  note: "cmd \(int("wheelCmd")) y \(int("wheelY"))")
            check("…and the key is let go after it: nothing is left held for what comes next", Synth.held.isEmpty,
                  note: "held \(String(Synth.held.rawValue, radix: 16))")
            check("…and where it changes nothing that can be seen, the other ways are named",
                  (r["picture_changed"] as? Bool) == false && say(r).contains("another way") && say(r).contains("how=\"pinch\""), r)
            r = await cact(["action": "zoom", "at": mid, "of": [1000, 1000], "dir": "in", "how": "sideways"])
            check("a way of zooming there isn't is refused in words", !ok(r) && code(r) == "bad_request" && say(r).contains("pinch"), r)
            let noPointer = HandsSession(gate: gate)
            noPointer.allowPointer = false
            n = int("wheels")
            r = await noPointer.run(["action": "scroll", "app": app, "window": "Captain canvas", "at": mid, "of": [1000, 1000], "dir": "down"])
            check("no pointer allowed: the wheel isn't turned", !ok(r) && code(r) == "needs_pointer" && int("wheels") == n, r)
        }

        func liveView(_ picture: CanvasPicture) async {
            let ppp = picture.ppp, bar = picture.bar
            // Live view: pictures of the window being worked go out at the pace chosen; one in which nothing
            // changed goes as a word; with "as fast as they are taken in" the next waits for the answer.
            _ = await cact(["action": "see"])
            let lv = LiveView()
            var frames: [[String: Any]] = []
            var answers = true, lvOn = true, lvPace = 0.3
            lv.pace = { lvPace }
            lv.keep = { 20 }
            lv.wanted = { lvOn }
            lv.target = { [gate] in gate.workingWindow.map { LiveView.Target(slug: "Test agent", pid: gate.workingPid, win: $0, app: "Fixture") } }
            var shown: [LiveView.Progress?] = []
            lv.shows = { shown.append($0) }
            lv.send = { m in
                frames.append(m)
                if answers, let q = m["seq"] as? Int { DispatchQueue.main.async { lv.heard(["seq": q, "kept": true, "ms": 400]) } }
                return true
            }
            func pictured(_ m: [String: Any]) -> NSBitmapImageRep? {
                (m["image"] as? String).flatMap { Data(base64Encoded: $0) }.flatMap { NSBitmapImageRep(data: $0) }
            }
            lv.poke()
            var some = await until(5) { frames.count >= 3 }
            let firstPic = frames.first.flatMap(pictured)
            check("live view: a picture of the window being worked goes out, no larger than it needs to be",
                  some && firstPic != nil && max(firstPic?.pixelsWide ?? 0, firstPic?.pixelsHigh ?? 0) <= Int(LiveView.side)
                  && (frames.first?["agent"] as? String) == "Test agent" && (frames.first?["window"] as? String) == "Captain canvas"
                  && (frames.first?["keep"] as? Int) == 20 && (frames.first?["every"] as? Double) == 0.3,
                  note: "\(frames.count) frames, first \(firstPic?.pixelsWide ?? 0)x\(firstPic?.pixelsHigh ?? 0)")
            check("…and one in which nothing changed goes as a word, with no picture",
                  frames.dropFirst().prefix(2).allSatisfy { ($0["same"] as? Bool) == true && $0["image"] == nil },
                  note: "\(frames.dropFirst().prefix(2).map { $0["same"] ?? "picture" })")
            // The line in the panel: when the last picture went, when it was described, that nothing changed since.
            let out1 = shown.compactMap { $0 }.first { $0.sentAt != nil }
            let done1 = shown.compactMap { $0 }.first { $0.doneAt != nil }
            let quiet = shown.compactMap { $0 }.last
            check("…the panel is told when the picture went, when it was described, and that nothing changed since",
                  (shown.first ?? nil)?.sentAt == nil && out1?.pictures == 1 && out1?.doneAt == nil && done1?.pictures == 1
                  && (done1.flatMap { d in d.sentAt.map { d.doneAt!.timeIntervalSince($0) } } ?? -1) >= 0
                  && quiet?.pictures == 1 && quiet?.sameAt != nil && quiet?.words(now: Date()).contains("nothing changed since") == true,
                  note: quiet?.words(now: Date()) ?? "nothing shown")
            var from = frames.count
            _ = await cact(["action": "press", "at": [(220.0 + 65) * ppp, (bar + 150 + 17) * ppp]])
            some = await until(4) { frames.dropFirst(from).contains { $0["image"] != nil } }
            check("…what a step changed goes out as a picture again", some, note: "\(frames.count - from) frames after the step")
            // As fast as they are taken in: nothing more goes while one is unanswered.
            answers = false
            lvPace = 0
            await nap(0.8)
            from = frames.count
            await nap(1.2)
            let heldBack = frames.count - from
            if let q = frames.last?["seq"] as? Int { lv.heard(["seq": q, "kept": true]) }
            let nextCame = await until(3) { frames.count > from + heldBack }
            check("…with no pace, the next waits until the last was taken in", heldBack <= 1 && nextCame, note: "\(heldBack) while unanswered")
            lvOn = false
            await nap(0.6)
            from = frames.count
            await nap(0.8)
            check("…and nothing goes out once it isn't wanted", frames.count == from && shown.last == .some(nil),
                  note: "\(frames.count - from) more")
        }

        func stoppedWhileHeld() async {
            // Stop while keys are held: they come up now, not when their time is over.
            let n = int("keyUps")
            let downs = int("keyDowns")
            let stopHeld = Task { @MainActor in
                _ = await until(3) { int("keyDowns") > downs }
                await nap(0.4)
                store.stop("Test agent")
            }
            let heldFrom = Date()
            let r = await cact(["action": "keys", "keys": "d", "hold": 6])
            _ = await stopHeld.value
            let cameUp = await until(2) { int("keyUps") == n + 1 }
            check("stopped while keys are held: they are let go at once", !ok(r) && code(r) == "stopped" && cameUp
                  && Date().timeIntervalSince(heldFrom) < 3 && int("keyMs") < 2500, r, note: "\(int("keyMs")) ms down")
            store.stopped.removeAll { $0 == "Test agent" }
            await nap(0.2)
        }

        func canvasBadge(_ picture: CanvasPicture) async {
            let ppp = picture.ppp, ix = picture.ix, iy = picture.iy
            var r: [String: Any]
            // Something attached to the window sticks out of its corner (a menu, a sheet, the keyboard-layout
            // badge): the picture is still the window alone, as large as its frame, so a point read off it is
            // that point in the window.
            func dots(_ path: String) -> (w: Int, h: Int, px: [UInt8])? {
                guard let img = NSImage(contentsOfFile: path)?.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
                var buf = [UInt8](repeating: 0, count: img.width * img.height * 4)
                guard let ctx = CGContext(data: &buf, width: img.width, height: img.height, bitsPerComponent: 8, bytesPerRow: img.width * 4,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
                ctx.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
                return (img.width, img.height, buf)
            }
            r = await cact(["action": "shot"])
            let barePath = (r["path"] as? String) ?? ""
            let bare = dots(barePath)
            try? FileManager.default.removeItem(atPath: barePath)
            _ = await act(["action": "menu", "path": "Fixture > Badge"])
            let badged = await until(3) { flag("canvasBadge") }
            await nap(0.5)
            r = await cact(["action": "shot"])
            let withPath = (r["path"] as? String) ?? ""
            let with = dots(withPath)
            try? FileManager.default.removeItem(atPath: withPath)
            var differ = 0
            var counted = 0
            if let a = bare, let b = with, a.w == b.w, a.h == b.h {
                // Not the corner the badge lies over.
                let cornerX = Int(40 * ppp), cornerY = Int(50 * ppp)
                for y in stride(from: 0, to: a.h, by: 2) {
                    for x in stride(from: 0, to: a.w, by: 2) where !(x < cornerX && y < cornerY) {
                        counted += 1
                        let i = (y * a.w + x) * 4
                        if (0..<4).contains(where: { abs(Int(a.px[i + $0]) - Int(b.px[i + $0])) > 48 }) { differ += 1 }
                    }
                }
            }
            check("something attached that sticks out of the window: its picture is still the window alone, in place",
                  badged && counted > 1000 && differ * 200 < counted, r, note: "\(differ) of \(counted) places differ")
            let n = int("canvasIcon")
            r = await cact(["action": "press", "at": [ix, iy]])
            let hit5 = await until { int("canvasIcon") == n + 1 }
            check("…and a point in that picture is clicked where it is", ok(r) && hit5, r)
            _ = await act(["action": "menu", "path": "Fixture > Badge"])
            _ = await until(3) { !flag("canvasBadge") }
            r = await cact(["action": "shot"])
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
        }

        /// What the words beside a point, a line's other words and a question it draws make of a press.
        func canvasQuestions(_ picture: CanvasPicture, _ asked5: Int) async {
            let px = picture.px, ppp = picture.ppp, place = picture.place, bar = picture.bar
            var r: [String: Any], n: Int
            // A drawn bin with no words on it; what it does is written beside it.
            let askedBin = asks()
            asker.next = ["no"]
            n = int("canvasBin")
            r = await cact(["action": "press", "at": [235.0 * ppp, (bar + 211.0) * ppp]])
            check("a point on a picture whose words beside it say “erase”: the person is asked, says no, nothing is clicked",
                  !ok(r) && code(r) == "refused" && asks() == askedBin + 1 && int("canvasBin") == n, r, note: lastTitle())
            // A point that is on something the app names: pressed the gentle way, no pointer.
            r = await cact(["action": "look"])
            let gear = eref("beside “Sync now”", in: (r["outline"] as? String) ?? "")
            if let entry = s.refs.entries[gear], let gf = AX.frame(entry.ax), let wx = place["x"] as? Double, let wy = place["y"] as? Double {
                n = int("canvasGear")
                let before = Synth.pointer
                r = await cact(["action": "press", "at": [(Double(gf.midX) - wx) * ppp, (Double(gf.midY) - wy) * ppp]])
                let hit5 = await until { int("canvasGear") == n + 1 }
                let after = Synth.pointer
                check("a point on a thing the app names is pressed the gentle way", ok(r) && way(r) == "element" && hit5
                      && before != nil && after != nil && abs(before!.x - after!.x) < 3, r)
            } else {
                check("a point on a thing the app names is pressed the gentle way", false, note: "the unnamed button wasn't found")
            }
            // A crop of one thing, and a picture with the refs drawn on it.
            r = await act(["action": "shot", "ref": gear])
            let cropPath = (r["path"] as? String) ?? ""
            let cpx = (r["pixels"] as? [Int]) ?? [0, 0]
            check("a picture of one thing alone is small", ok(r) && cpx[0] > 8 && cpx[0] < px[0] / 2 && say(r).contains("button"), r)
            try? FileManager.default.removeItem(atPath: cropPath)
            r = await cact(["action": "shot", "marks": true])
            let marksPath = (r["path"] as? String) ?? ""
            var readBack = ""
            if let img = NSImage(contentsOfFile: marksPath)?.cgImage(forProposedRect: nil, context: nil, hints: nil) {
                readBack = ScreenImage.textLines(img).map(\.text).joined(separator: " ")
            }
            check("a picture with the refs drawn on it: the unnamed button's ref can be read off it",
                  ok(r) && ((r["marked"] as? Int) ?? 0) >= 1 && readBack.contains(gear), r, note: readBack.contains(gear) ? "" : "read: \(readBack.prefix(120))")
            try? FileManager.default.removeItem(atPath: marksPath)
            // One word of a line is judged by the whole line.
            var askedMore = asks()
            asker.next = ["no"]
            n = int("canvasDeleted")
            r = await cact(["action": "press", "find": "all"])
            check("one word of “Delete all” is judged by the whole line: asked, and not clicked on a no",
                  !ok(r) && code(r) == "refused" && asks() == askedMore + 1 && int("canvasDeleted") == n, r)
            // A question the window draws itself, and a short answer to it.
            _ = await act(["action": "menu", "path": "Fixture > Ask"])
            _ = await until { flag("canvasAsking") }
            await nap(0.4)
            askedMore = asks()
            asker.next = ["no"]
            r = await cact(["action": "press", "find": "Yes"])
            check("“Yes” to a drawn question about wiping: the person is asked, says no, nothing is clicked",
                  !ok(r) && code(r) == "refused" && asks() == askedMore + 1 && int("canvasWiped") == 0, r, note: lastTitle())
            r = await cact(["action": "press", "find": "Cancel"])
            let kept = await until { int("canvasKept") == 1 }
            check("…“Cancel” backs out of it: clicked, nobody asked", ok(r) && kept && asks() == askedMore + 1 && int("canvasWiped") == 0, r)
            _ = await act(["action": "menu", "path": "Fixture > Ask"])
            _ = await until { !flag("canvasAsking") }
            check("the picture work asked the person four times: delete, erase, one word of delete, the drawn question", asks() == asked5 + 4)
            _ = await act(["action": "menu", "path": "Fixture > Canvas"])
            _ = await until { !flag("canvasOpen") }
        }

        func underSheet() async {
            var r: [String: Any]
            // A sheet lies over its window and isn't in the window's picture: a point under it is not clicked.
            r = await act(["action": "shot", "window": "Captain hands fixture"])
            let mpx = (r["pixels_per_point"] as? Double) ?? 0
            let mplace = (r["window"] as? [String: Any]) ?? [:]
            try? FileManager.default.removeItem(atPath: (r["path"] as? String) ?? "")
            r = await act(["action": "press", "find": "Open sheet", "then": ["text": "Save As"]])
            r = await act(["action": "look"])
            let cancel = eref("button “Cancel”", in: (r["outline"] as? String) ?? "")
            if let entry = s.refs.entries[cancel], let cf = AX.frame(entry.ax), let wx = mplace["x"] as? Double, let wy = mplace["y"] as? Double {
                r = await act(["action": "press", "window": "Captain hands fixture",
                               "at": [(Double(cf.midX) - wx) * mpx, (Double(cf.midY) - wy) * mpx]])
                await nap(0.3)
                let still = await act(["action": "find", "text": "Save As"])
                check("a point under a sheet isn't clicked: the window's picture doesn't show the sheet",
                      !ok(r) && code(r) == "covered" && ok(still), r)
            } else {
                check("a point under a sheet isn't clicked: the window's picture doesn't show the sheet", false, note: "the sheet's button wasn't found")
            }
            _ = await act(["action": "press", "find": "Cancel", "kind": "button"])
            await nap(0.4)
        }

        // ════ H6: fewer rounds, smaller answers ════

        func fewerRounds() async {
            var r: [String: Any], n: Int
            do {
                let main = "Captain hands fixture"
                func cost(_ r: [String: Any], _ k: String) -> Int { ((r["cost"] as? [String: Any])?[k] as? Int) ?? -1 }
                r = await act(["action": "look", "window": main, "full": true])
                let whole = (r["outline"] as? String) ?? ""
                r = await act(["action": "look", "window": main])
                check("a second look at a window that hasn't changed says so in a line, and sends no outline",
                      ok(r) && r["outline"] == nil && (r["same"] as? Bool) == true && say(r).contains("full=true"), r)
                r = await act(["action": "set_text", "window": main, "find": "Name", "text": "Mira"])
                let toldByAct = changed(r).contains("Name")
                r = await act(["action": "look", "window": main])
                check("what an act answered counts as told: the look after it has nothing new",
                      toldByAct && ok(r) && (r["same"] as? Bool) == true, r, note: changed(r))
                // The window changes by itself (a label turns up a moment after a press).
                _ = await act(["action": "press", "window": main, "find": "Later"])
                await nap(1.3)
                r = await act(["action": "look", "window": main])
                check("what changed without an act is listed, and the rest is left out",
                      ok(r) && r["outline"] == nil && changed(r).contains("Done later") && ((r["changed"] as? [String]) ?? []).count <= 3, r,
                      note: changed(r))
                r = await act(["action": "look", "window": main, "all": true])
                check("a look that asks for more than the last one gives the window whole", ok(r) && r["outline"] != nil, r)
                r = await act(["action": "look", "window": main, "full": true])
                check("full=true gives the window whole", ok(r) && ((r["outline"] as? String) ?? "").count >= whole.count / 2, r)
                s.turnOver()
                r = await act(["action": "look", "window": main])
                check("after the agent's turn is over, its next look gives the window whole", ok(r) && r["outline"] != nil, r)

                // A window that holds a page is read after every step of a batch all the same:
                // whose page it shows is checked before the next step.
                let o = (r["outline"] as? String) ?? ""
                let pressRef = eref("button “Press me”", in: o), tickRef = eref("checkbox “Tick me”", in: o)
                n = int("button")
                r = await act(["action": "batch", "steps": [
                    ["action": "press", "ref": pressRef], ["action": "tick", "ref": tickRef, "on": false],
                    ["action": "press", "ref": pressRef], ["action": "tick", "ref": tickRef, "on": true],
                ]])
                check("a batch in a window that holds a page: read after every step, one answer",
                      ok(r) && int("button") == n + 2 && cost(r, "walks") >= 4
                      && ((r["steps"] as? [[String: Any]]) ?? []).allSatisfy { $0["changed"] == nil }, r, note: "walks \(cost(r, "walks"))")

                // Nobody waits any more after the first step: nothing is read for an answer nobody gets.
                var asks = 0
                s.dropped = { asks += 1; return asks > 1 }
                r = await act(["action": "batch", "window": main, "steps": [
                    ["action": "set_text", "find": "Name", "text": "Zora"], ["action": "press", "ref": pressRef],
                ]])
                s.dropped = nil
                check("a batch that stopped because nobody waits: the window isn't read again",
                      !ok(r) && code(r) == "dropped" && str("field") == "Zora" && r["changed"] == nil && cost(r, "walks") <= 2, r,
                      note: "walks \(cost(r, "walks"))")

                // A window with no page in it: the batch reads it once, for its answer.
                _ = await act(["action": "press", "window": main, "find": "New window"])
                _ = await until { int("second") >= 2 }
                r = await act(["action": "look", "window": "Second window", "full": true])
                let thanksRef = eref("button “Thanks”", in: (r["outline"] as? String) ?? "")
                n = int("thanks")
                r = await act(["action": "batch", "steps": [
                    ["action": "press", "ref": thanksRef], ["action": "press", "ref": thanksRef], ["action": "press", "ref": thanksRef],
                ]])
                check("three steps by ref in a window with no page: it is read once, for the batch's answer",
                      ok(r) && int("thanks") == n + 3 && cost(r, "walks") == 1, r, note: "walks \(cost(r, "walks"))")
                // A ref whose element the app made anew is found again, and the answer's changes stay true.
                r = await act(["action": "look", "window": main, "full": true])
                let freshAgain = eref("button “Fresh”", in: (r["outline"] as? String) ?? "")
                _ = await act(["action": "press", "window": main, "find": "Rebuild"])
                await nap(2.2)
                r = await act(["action": "press", "ref": freshAgain])
                check("a ref found again: the answer doesn't call the whole window changed",
                      ok(r) && ((r["changed"] as? [String]) ?? []).count <= 6, r, note: changed(r))

                // A reading is used again while the app has said nothing since.
                n = int("thanks")
                r = await act(["action": "press", "find": "Thanks", "window": "Second window"])
                await nap(2.3)
                r = await act(["action": "press", "find": "Thanks", "window": "Second window"])
                check("a step by name soon after another: the reading before is used again",
                      ok(r) && int("thanks") == n + 2 && cost(r, "reused") >= 1 && cost(r, "walks") <= 2, r,
                      note: "walks \(cost(r, "walks")), used again \(cost(r, "reused"))")
                r = await act(["action": "find", "text": "Thanks", "window": "Second window"])
                r = await act(["action": "find", "text": "Thanks", "window": "Second window"])
                check("the same search again: nothing is read", ok(r) && (r["count"] as? Int) == 1 && cost(r, "walks") == 0, r,
                      note: "walks \(cost(r, "walks"))")
                // …and never trusted to say something isn't there: a thing that turned up unannounced is found.
                _ = await act(["action": "press", "find": "Note later", "window": "Second window"])
                r = await act(["action": "find", "text": "Thanks", "window": "Second window"])
                _ = await until(2.0) { int("notes") >= 1 }
                r = await act(["action": "find", "text": "Note added", "window": "Second window"])
                check("a thing that turned up without the app saying so is found all the same", ok(r) && (r["count"] as? Int) == 1, r)
                r = await act(["action": "press", "find": "Close", "kind": "button", "window": "Second window"])
                await nap(0.3)
            }
        }

        // ── Typing lands where it was meant: a shortcut from the menu, an alert, a focus that jumped ──

        func typingPlaces() async {
            do {
                let home = "Captain hands fixture"
                _ = await act(["action": "show"])
                // A ⌘ shortcut the app's menu has is chosen from the menu: no app can take it for a letter typed.
                let bumps = int("menu")
                var tr = await act(["action": "keys", "keys": "ctrl+alt+cmd+b"])
                let bumped = await until { int("menu") == bumps + 1 }
                await nap(0.3)
                check("a shortcut the app's menu has is chosen from the menu, once, and the answer says which command",
                      ok(tr) && bumped && int("menu") == bumps + 1 && say(tr).contains("Fixture › Bump"), tr)
                tr = await act(["action": "keys", "keys": "cmd+shift+9"])
                check("a shortcut no menu command has goes out as keys, as before", ok(tr) && !say(tr).contains("menu:"), tr)

                // An alert of its own, with the focus and nowhere to type.
                let nameWas = str("field")
                let oks = int("noticeOK")
                _ = await act(["action": "menu", "path": "Fixture > Alert"])
                _ = await until(2) { flag("noticeOpen") }
                await nap(0.4)
                tr = await act(["action": "type", "text": "Vesna"])
                check("text isn't typed into an alert that has no place for it: the answer says what it says and what answers it",
                      !ok(tr) && code(tr) == "no_place" && say(tr).contains("“OK”") && say(tr).contains("read to its end")
                          && str("field") == nameWas && flag("noticeOpen") && int("noticeOK") == oks, tr)
                // A point with no window named goes to the alert, which no picture was taken of.
                _ = await act(["action": "shot", "window": home])
                tr = await act(["action": "press", "at": [500, 500], "of": [1000, 1000]])
                check("a point that would go to a window with no picture says which window that is, and which one the picture is of",
                      !ok(tr) && say(tr).contains("none was taken yet of") && say(tr).contains("Notice") && say(tr).contains("The picture you have is of")
                          && flag("noticeOpen"), tr)
                tr = await act(["action": "press", "find": "OK", "kind": "button"])
                _ = await until(2) { !flag("noticeOpen") }
                check("the alert is answered by its button", ok(tr) && int("noticeOK") == oks + 1, tr)

                // A sheet with words and buttons only is no place to type either.
                let sure = int("confirmed")
                _ = await act(["action": "press", "window": home, "find": "Clear list"])
                await nap(0.6)
                tr = await act(["action": "type", "text": "Vesna"])
                check("…nor into a sheet that has none", !ok(tr) && code(tr) == "no_place" && str("field") == nameWas && int("confirmed") == sure, tr)
                _ = await act(["action": "press", "find": "Cancel", "kind": "button"])
                await nap(0.6)

                // The agent types in one window; an alert comes up over another; the step that answers it leaves
                // the focus in that other window, and the next step would type there.
                _ = await act(["action": "type", "find": "Name", "kind": "text field", "window": home, "text": "Vesna"])
                let opened = int("second")
                _ = await act(["action": "press", "window": home, "find": "New window"])
                _ = await until(2) { int("second") == opened + 1 }
                _ = await act(["action": "menu", "path": "Fixture > Alert"])
                _ = await until(2) { flag("noticeOpen") }
                await nap(0.4)
                let nameThen = str("field")
                tr = await act(["action": "batch", "steps": [
                    ["action": "press", "find": "OK", "kind": "button"], ["action": "type", "text": "Odin"],
                ]])
                await nap(0.4)
                check("a batch stops before typing when a step closed the window that had the focus and the focus fell somewhere else than where it last typed",
                      !ok(tr) && code(tr) == "focus_moved" && !flag("noticeOpen") && str("field") == nameThen
                          && say(tr).contains("Second window") && say(tr).contains("where you last typed"), tr,
                      note: "the field: \(str("field").count) characters, was \(nameThen.count); after the alert, the key window: \(str("noticeKey"))")
                _ = await act(["action": "press", "find": "Close", "kind": "button", "window": "Second window"])
                await nap(0.4)

                // …and goes on when the focus came back to where it was typing.
                _ = await act(["action": "type", "find": "Name", "kind": "text field", "window": home, "text": "Vesna"])
                _ = await act(["action": "menu", "path": "Fixture > Alert"])
                _ = await until(2) { flag("noticeOpen") }
                await nap(0.4)
                let nameNow = str("field")
                tr = await act(["action": "batch", "steps": [
                    ["action": "press", "find": "OK", "kind": "button"], ["action": "type", "text": "Odin"],
                ]])
                let landed = await until(2) { str("field") == nameNow + "Odin" }
                check("…and goes on when the focus came back to the window it was typing in",
                      ok(tr) && landed && !flag("noticeOpen") && !str("noticeKey").contains("Notice"), tr,
                      note: "the field: \(str("field").count) characters, was \(nameNow.count); after the alert, the key window: \(str("noticeKey"))")
                if flag("noticeOpen") { _ = await act(["action": "menu", "path": "Fixture > Alert"]) }

                // Text is typed a key at a time: a line takes the time its keys take, and all of it arrives in order.
                _ = await act(["action": "set_text", "find": "Name", "kind": "text field", "window": home, "text": ""])
                let line = String(repeating: "Vesna Odin ", count: 10)
                let began = Date()
                tr = await act(["action": "type", "find": "Name", "kind": "text field", "window": home, "text": line])
                let whole = await until(2) { str("field") == line }
                let took = Date().timeIntervalSince(began)
                check("a line is typed a key at a time, and arrives whole and in order", ok(tr) && whole && took >= Double(line.count) * Synth.keyEvery * 0.9, tr,
                      note: "\(line.count) characters in \(String(format: "%.2f", took)) s")
                _ = await act(["action": "set_text", "find": "Name", "kind": "text field", "window": home, "text": ""])
            }
        }

        // ── A web page in a browser window goes to Captain for Chrome, when the deck says it is there ──

        func webPages() async {
            var r: [String: Any]
            _ = await act(["action": "show"])
            let pageURL = "http://fixture.invalid:8123/"
            let askedBefore = asker.asked.count
            let notedBefore = store.log.count
            let oldRef = firstRef(await act(["action": "find", "text": "Tick me"]))
            gate.handWeb = true
            r = await act(["action": "look", "full": true])
            check("the deck's word alone hands nothing over: the window must be a browser's", ok(r) && r["outline"] != nil, r)
            gate.alsoBrowsers = [proc.processIdentifier]
            let n = int("button")
            // A ref from before: whether the box is on is not said either way, and nothing is focused.
            var byRef: [[String: Any]] = []
            for on in [true, false] { byRef.append(await act(["action": "tick", "ref": oldRef, "on": on])) }
            byRef.append(await act(["action": "type", "ref": oldRef, "text": "x"]))
            check("a ref from before the hand-over tells nothing more of the window",
                  !oldRef.isEmpty && byRef.allSatisfy { !ok($0) && code($0) == "use_browser" }, byRef.last ?? [:])
            r = await act(["action": "look"])
            check("a browser window with a web page: not read here, and the answer names the page",
                  !ok(r) && code(r) == "use_browser" && (r["url"] as? String) == pageURL && r["outline"] == nil, r)
            r = await act(["action": "find", "text": "Web press"])
            check("nor searched", !ok(r) && code(r) == "use_browser" && r["found"] == nil, r)
            r = await act(["action": "press", "find": "Press me"])
            check("nor worked", !ok(r) && code(r) == "use_browser" && int("button") == n, r)
            r = await act(["action": "keys", "keys": "a"])
            check("nor sent keys", !ok(r) && code(r) == "use_browser", r)
            r = await act(["action": "shot"])
            check("nor pictured", !ok(r) && code(r) == "use_browser" && r["image"] == nil && r["path"] == nil, r)
            r = await act(["action": "batch", "steps": [["action": "press", "find": "Press me"], ["action": "press", "find": "Press me"]]])
            check("a batch stops at its first step there, with the page's address",
                  !ok(r) && code(r) == "use_browser" && (r["url"] as? String) == pageURL && (r["done"] as? Int) == 0 && int("button") == n, r)
            check("handing a page over asks the person nothing and is no refusal of theirs in the record",
                  asker.asked.count == askedBefore && store.log.count == notedBefore)
            gate.decks = ["http://fixture.invalid:8123"]
            r = await act(["action": "look"])
            check("the deck's own page is refused as the deck's, not handed over", !ok(r) && code(r) == "never" && r["url"] == nil, r)
            gate.decks = ["http://deck.invalid:25080"]
            gate.webKept = [pageURL]
            r = await act(["action": "press", "find": "Press me"])
            check("a page the deck found in no browser of Captain for Chrome's is worked here after all", ok(r) && int("button") == n + 1, r)
            gate.webKept = ["http://fixture.invalid:8123/other"]
            r = await act(["action": "look"])
            check("kept by its whole address: another page is still handed over", !ok(r) && code(r) == "use_browser", r)
            gate.webKept = []
            gate.handWeb = false
            r = await act(["action": "look", "full": true])
            check("without the deck's word a browser window is read here as before", ok(r) && r["outline"] != nil, r)
            gate.alsoBrowsers = []
            // A browser's window whose page can't be told yet (nothing has looked at that browser):
            // nothing of it is pictured or worked before a look. The deck's word has no part in this.
            if ScreenImage.allowed, !args.contains("--no-front") {
                if !flag("canvasOpen") {
                    _ = await act(["action": "menu", "path": "Fixture > Canvas"])
                    _ = await until(3) { flag("canvasOpen") }
                    await nap(0.7)
                }
                let newGate = HandsGate(store: store, agent: "New here", asker: asker, decks: ["http://deck.invalid:25080"])
                newGate.once.insert(fixtureKey)
                newGate.alsoBrowsers = [pid]
                let fresh = HandsSession(gate: newGate)
                var fr = await fresh.run(["action": "shot", "app": app, "window": "Captain canvas"])
                check("a browser window nobody has looked at yet isn't pictured: look first",
                      !ok(fr) && code(fr) == "unknown_page" && fr["image"] == nil && fr["path"] == nil, fr)
                fr = await fresh.run(["action": "see", "app": app, "window": "Captain canvas"])
                check("nor read off a picture", !ok(fr) && code(fr) == "unknown_page", fr)
                fr = await fresh.run(["action": "look", "app": app, "window": "Captain canvas"])
                let looked = ok(fr)
                fr = await fresh.run(["action": "shot", "app": app, "window": "Captain canvas"])
                check("after a look it is", looked && ok(fr), fr)
                newGate.release()
            }
            check("a file's, an extension's or a browser's own page is no web page",
                  HandsGate.isWeb("https://example.com/a") && HandsGate.isWeb("HTTP://example.com") && !HandsGate.isWeb("file:///a.html")
                  && !HandsGate.isWeb("chrome://newtab/") && !HandsGate.isWeb("chrome-extension://abc/panel.html") && !HandsGate.isWeb("about:blank")
                  && !HandsGate.isWeb(""))
        }

        // ── The record ──

        func theRecord() async {
            let record = store.log.map(\.words).joined(separator: "\n")
            check("the record says what was done and what was refused, in words",
                  record.contains("Pressed button “Press me”") && record.contains("The person said no") && record.contains("Stopped by the person"))
            let typed = ["Ada Lovelace", "Grace Hopper", "Katherine Johnson", "report.pdf", "Zed", "In the Dock", "hello", "not-a-real-secret", "plain words", "Mira", "Zora", "Vesna", "Odin"]
            let leaked = typed.filter { record.contains($0) }
            check("the record never holds what was typed", leaked.isEmpty, note: leaked.joined(separator: ", "))
            gate.release()
            await nap(0.15)
            check("when the agent is done the frame goes", HandsOverlay.shared.frameOnScreen == nil && store.working == nil)
            pb.releaseGlobally()

            check("the fixture ran to the end", proc.isRunning)
            cleanUp()
            if let wasFront, NSWorkspace.shared.frontmostApplication?.processIdentifier != wasFront.processIdentifier { wasFront.activate() }
            finish()
            if checks.contains(where: { ($0["ok"] as? Bool) != true }) { exit(1) }
        }
    }
}

/// Stands in for the person in the self-test: answers as told, and keeps what was asked.
@MainActor
final class ScriptAsker: Asker {
    var next: [String?] = []
    private(set) var asked: [AskRequest] = []

    func ask(_ r: AskRequest) async -> String? {
        asked.append(r)
        return next.isEmpty ? nil : next.removeFirst()
    }

    func cancel() {}
}
