import AppKit
import Foundation

// Hands plan H7b: away mode, from the command line (debug builds only).
//
//   CaptainForMac --selftest-away [--verbose]
//
// No window is worked, nothing is clicked or typed and nothing is sent anywhere:
// the person at the Mac is a stand-in that answers when told to (or never), the
// deck is a list that keeps what would have been sent, and the clock is turned
// by hand. It checks what an answer from away can be, that the first answer
// counts, that a late answer is kept and used once, that a question about an app
// that runs commands stays at the Mac, and that a task that didn't start at the
// Mac needs the switch.

/// The person at the Mac, for the checks: answers when told to, or not at all.
@MainActor
final class WaitAsker: Asker {
    private(set) var asked: [AskRequest] = []
    private(set) var cancelled = 0
    private var waiting: CheckedContinuation<String?, Never>?
    /// Answer by itself after this long ("" : never — the question runs out).
    var auto: (answer: String, after: Double)?

    func ask(_ r: AskRequest) async -> String? {
        asked.append(r)
        let n = asked.count
        return await withCheckedContinuation { (c: CheckedContinuation<String?, Never>) in
            MainActor.assumeIsolated {
                waiting = c
                let wait = auto?.after ?? r.timeout
                let answer = auto?.answer
                DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in
                    MainActor.assumeIsolated {
                        guard let self, self.asked.count == n else { return }
                        self.settle(answer)
                    }
                }
            }
        }
    }

    func click(_ answer: String) { settle(answer) }

    func cancel() {
        cancelled += 1
        settle(nil)
    }

    private func settle(_ answer: String?) {
        guard let c = waiting else { return }
        waiting = nil
        c.resume(returning: answer)
    }
}

enum AwayCLI {
    static func selftest(_ args: [String]) {
        HandsProbe.tool {
            var checks: [[String: Any]] = []
            let verbose = args.contains("--verbose")
            func check(_ name: String, _ ok: Bool, note: String = "") {
                var c: [String: Any] = ["check": name, "ok": ok]
                if !note.isEmpty, verbose || !ok { c["note"] = note }
                checks.append(c)
            }
            func app(_ agent: String = "scout", _ name: String = "Mail") -> AskRequest {
                AskRequest(kind: .app, agent: agent, title: "Let Scout use \(name)?", detail: "It could read what is there.",
                           answers: [.init(id: "never", title: "Never"), .init(id: "once", title: "Only now"), .init(id: "always", title: "Always")], timeout: 0.25)
            }
            func yes(_ what: String = "press Send") -> AskRequest {
                AskRequest(kind: .yes, agent: "scout", title: "Scout wants to \(what) in Mail", detail: "It may not be something you can take back.",
                           answers: [.init(id: "no", title: "Don't"), .init(id: "yes", title: "Allow this once")], timeout: 0.25)
            }
            func code(_ body: () async throws -> Void) async -> String {
                do { try await body(); return "" } catch let f as HandsSession.Fail { return f.code } catch is HandsGate.NeedAnswer { return "need_answer" } catch { return "other" }
            }

            // ── The switch ──
            let store = HandsStore(defaults: nil)
            check("away mode is off until the person turns it on", !store.away && store.awayUntil == nil)
            store.setAway(true)
            check("it can't be turned on while agents can't use this Mac at all", !store.away && store.awayUntil == nil)
            store.on = true
            store.awayHours = 1
            store.setAway(true)
            let left = store.awayUntil?.timeIntervalSinceNow ?? 0
            check("on, it stays on for the time the person chose", store.away && left > 3500 && left < 3700, note: "\(left)")
            store.awayUntil = Date().addingTimeInterval(-1)
            check("past that time it is off, and says so once", !store.away && store.awayTick() && !store.awayTick() && store.awayUntil == nil
                    && store.log.last?.words == "Away mode turned itself off: its time is over.")
            store.awayHours = 0
            store.setAway(true)
            check("“until I turn it off” has no end", store.away && store.awayUntil == .distantFuture && !store.awayTick())
            store.setAway(false)
            check("off is off", !store.away && store.awayUntil == nil)
            let kept = UserDefaults(suiteName: "captain-away-selftest-\(getpid())")
            let first = HandsStore(defaults: kept)
            first.on = true
            first.awayHours = 4
            first.setAway(true)
            let again = HandsStore(defaults: kept)
            check("the switch and its end are kept across a restart", again.away && again.awayHours == 4
                    && abs((again.awayUntil?.timeIntervalSince1970 ?? 0) - (first.awayUntil?.timeIntervalSince1970 ?? 1)) < 1)
            kept?.removePersistentDomain(forName: "captain-away-selftest-\(getpid())")

            // ── What can be answered from away ──
            check("an app: only now, or not now", AwayDesk.answers(.app).map(\.id) == ["not_now", "once"])
            check("something that can't be taken back: once, or don't", AwayDesk.answers(.yes).map(\.id) == ["no", "yes"])
            check("a question that says what a longer yes covers: for 30 minutes or always as well, never “Never”",
                  AwayDesk.answers(.app, longer: true).map(\.id) == ["not_now", "once", "half_hour", "always"]
                    && AwayDesk.answers(.yes, longer: true).map(\.id) == ["no", "yes", "half_hour", "always"])

            // ── The questions that went out ──
            var sent: [[String: Any]] = []
            var clock = Date()
            let desk = AwayDesk()
            var acks = false              // the stand-in deck says "it is with the person" for each question
            desk.send = { m in
                sent.append(m)
                if acks, (m["type"] as? String) == "ask", let id = m["id"] as? String { desk.isOut(id: id) }
            }
            desk.now = { clock }
            func kinds() -> [String] { sent.compactMap { $0["type"] as? String } }
            let q = app()
            let key = "scout\napp\ncom.apple.mail"
            desk.open(q, key: key, mark: "m1")
            let ask = sent.first ?? [:]
            let id = (ask["id"] as? String) ?? ""
            check("a question goes out with its words and the answers it can have from away",
                  (ask["type"] as? String) == "ask" && (ask["kind"] as? String) == "app" && (ask["agent"] as? String) == "scout"
                    && (ask["title"] as? String) == q.title && ((ask["answers"] as? [[String: String]]) ?? []).compactMap { $0["id"] } == ["not_now", "once"]
                    && (ask["keep"] as? Int) == 600 && id.hasPrefix("q_"), note: Probe.json(ask))
            desk.open(q, key: key, mark: "m1")
            check("asked again while it is open, it doesn't go out twice", sent.count == 1)
            check("“Always” from away isn't an answer to a question that doesn't offer it", ask["covers"] == nil && !desk.answered(id: id, answer: "always", via: "Telegram") && desk.asks[key]?.answer == nil)
            check("neither is “Never”, nor a made-up one, nor an answer to a question nobody asked",
                  !desk.answered(id: id, answer: "never", via: "") && !desk.answered(id: id, answer: "yes", via: "") && !desk.answered(id: "q_other", answer: "once", via: ""))
            check("an answer nobody is waiting for is kept", desk.answered(id: id, answer: "once", via: "Telegram") && desk.asks[key]?.answer == "once")
            check("a question answered once isn't answered again", !desk.answered(id: id, answer: "not_now", via: "Telegram") && desk.asks[key]?.answer == "once")
            let got = desk.take(key)
            check("the kept answer is used once, and the deck hears it is over", got?.answer == "once" && got?.via == "Telegram" && desk.take(key) == nil
                    && (sent.last?["type"] as? String) == "ask_over" && (sent.last?["why"] as? String) == "used" && (sent.last?["id"] as? String) == id)
            sent = []
            desk.open(q, key: key, mark: "m1")
            let id2 = (sent.first?["id"] as? String) ?? ""
            check("asked anew, it is a new question", id2 != id && id2.hasPrefix("q_"))
            clock = clock.addingTimeInterval(601)
            desk.sweep()
            check("ten minutes after it was asked a question is over, and an answer to it counts for nothing",
                  desk.asks.isEmpty && (sent.last?["why"] as? String) == "expired" && !desk.answered(id: id2, answer: "once", via: ""))
            sent = []
            desk.open(app("scout"), key: "scout\napp\ncom.apple.mail", mark: "m1")
            desk.open(app("mole", "Notes"), key: "mole\napp\ncom.apple.Notes", mark: "m9")
            desk.drop(agent: "scout")
            check("stopping an agent takes back its questions, not another's", desk.asks.count == 1 && desk.asks.values.first?.agent == "mole"
                    && sent.filter { ($0["why"] as? String) == "stopped" }.count == 1)
            desk.drop(why: "away_off")
            check("away mode off takes back all of them", desk.asks.isEmpty)
            sent = []
            desk.open(app("scout"), key: "scout\napp\ncom.apple.mail", mark: "m1")
            desk.open(yes(), key: "scout\nyes\nm2\nw\nt", mark: "m2")
            desk.open(app("mole", "Notes"), key: "mole\napp\ncom.apple.Notes", mark: "m2")
            let gone = (sent.first?["id"] as? String) ?? ""
            desk.dropOthers(agent: "scout", mark: "m2")
            check("the agent goes on to another step that changes something: the question its other request asked is taken back",
                  desk.asks.count == 2 && desk.asks["scout\napp\ncom.apple.mail"] == nil && (sent.last?["why"] as? String) == "moved_on"
                    && !desk.answered(id: gone, answer: "once", via: "Telegram"))
            let quiet = sent.count
            if let out = desk.asks["scout\nyes\nm2\nw\nt"]?.id { desk.closed(id: out) }
            check("the deck's word that it doesn't have a question takes it off the list, with nothing sent back", desk.asks.count == 1 && sent.count == quiet)
            desk.forget()
            check("a replaced connection: nothing is out any more, nothing sent", desk.asks.isEmpty && sent.count == quiet)

            // ── A longer yes, from away ──
            sent = []
            var wide = yes()
            wide.covers = "“30 min” and “Always” cover every step in Mail."
            desk.open(wide, key: "scout\nyes\nm3\nw\nt", mark: "m3")
            let wideId = (sent.first?["id"] as? String) ?? ""
            check("a question with a longer yes goes out with what it covers",
                  (sent.first?["covers"] as? String) == wide.covers
                    && ((sent.first?["answers"] as? [[String: String]]) ?? []).compactMap { $0["id"] } == ["no", "yes", "half_hour", "always"], note: Probe.json(sent.first ?? [:]))
            let saidAt = clock
            check("and takes it, but still no “Never”", !desk.answered(id: wideId, answer: "never", via: "") && desk.answered(id: wideId, answer: "half_hour", via: "Telegram"))
            clock = clock.addingTimeInterval(300)
            check("kept, it says when the person gave it", desk.take("scout\nyes\nm3\nw\nt")?.answer == "half_hour" && desk.lastAt == saidAt)

            // ── Which question is which ──
            let m1 = AwayAsker.mark(["action": "press", "app": "Mail", "find": "Send"])
            check("a request is the same request whatever order its arguments came in — and another with other arguments",
                  m1 == AwayAsker.mark(["find": "Send", "app": "Mail", "action": "press"]) && m1 != AwayAsker.mark(["action": "press", "app": "Mail", "find": "Delete"])
                    && m1.count == 24)
            let probe = AwayAsker(WaitAsker(), desk: desk, store: store)
            probe.step(agent: "scout", ["action": "press", "app": "Mail", "find": "Send"], acts: true)
            probe.about("Mail", target: "com.apple.mail\nDraft A", onlyHere: false)
            let stepKey = probe.key(yes())
            probe.about("Mail", target: "com.apple.mail\nDraft B", onlyHere: false)
            check("the same words in another window are another question", probe.key(yes()) != stepKey)
            probe.about("Mail", target: "com.apple.mail\nDraft A", onlyHere: false)
            probe.step(agent: "scout", ["action": "press", "app": "Mail", "find": "Send", "at": [10, 20]], acts: true)
            check("so is the same button asked for by a different request", probe.key(yes()) != stepKey)
            probe.about("Notes", target: "com.apple.Notes", onlyHere: false)
            let notesKey = probe.key(app("scout", "Notes"))
            probe.about("Notes", target: "com.example.other-notes", onlyHere: false)
            check("an app is told by its id, not its name", probe.key(app("scout", "Notes")) != notesKey)

            // ── At the Mac and away at once ──
            let here = WaitAsker()
            let both = AwayAsker(here, desk: desk, store: store)
            let send: [String: Any] = ["action": "press", "app": "Mail", "find": "Send"]
            sent = []
            both.step(agent: "scout", ["action": "look", "app": "Mail"], acts: false)
            both.about("Mail", target: "com.apple.mail", onlyHere: false)
            var a = await both.ask(app())
            check("away mode off: the question is asked at the Mac and nowhere else", a == nil && here.asked.count == 1 && sent.isEmpty && !both.wentOut)
            store.setAway(true)
            desk.reaches = { false }
            a = await both.ask(app())
            check("away mode on but no deck that knows it: asked at the Mac only, and the agent isn't told otherwise",
                  a == nil && here.asked.count == 2 && sent.isEmpty && !both.wentOut)
            desk.reaches = { true }
            Task { @MainActor in
                await HandsProbe.nap(0.05)
                let out = (sent.first?["id"] as? String) ?? ""
                desk.answered(id: out, answer: "once", via: "Telegram")
            }
            a = await both.ask(app())
            check("away mode on: the answer from away counts, and the window at the Mac closes",
                  a == "once" && here.asked.count == 3 && here.cancelled == 1 && kinds() == ["ask", "ask_over"] && desk.asks.isEmpty
                    && store.log.last?.words == "The person answered from away (Telegram).", note: "\(String(describing: a)) \(kinds()) \(store.log.last?.words ?? "")")
            sent = []
            Task { @MainActor in
                await HandsProbe.nap(0.05)
                here.click("always")
            }
            a = await both.ask(app())
            let outId = (sent.first?["id"] as? String) ?? ""
            check("a click at the Mac counts as before, and the phone's copy is taken back",
                  a == "always" && kinds() == ["ask", "ask_over"] && (sent.last?["why"] as? String) == "answered_here" && desk.asks.isEmpty
                    && !desk.answered(id: outId, answer: "once", via: "Telegram"))
            sent = []
            both.step(agent: "scout", send, acts: true)
            both.about("Mail", target: "com.apple.mail\nDraft C", onlyHere: false)
            a = await both.ask(yes())
            check("sent, but the deck never said it is with the person: the agent isn't told they were asked there",
                  a == nil && !both.wentOut && kinds() == ["ask"] && desk.asks.count == 1)
            desk.drop()
            acks = true
            sent = []
            both.about("Mail", target: "com.apple.mail\nDraft A", onlyHere: false)
            a = await both.ask(yes())
            let late = (sent.first?["id"] as? String) ?? ""
            check("no answer in time: the question stays open on the phone", a == nil && both.wentOut && kinds() == ["ask"] && desk.asks.count == 1)
            var panels = here.asked.count
            check("its answer, when it comes, is kept", desk.answered(id: late, answer: "yes", via: "Flight Deck"))
            both.step(agent: "scout", ["action": "look", "app": "Mail"], acts: false)
            check("a look in between changes nothing", desk.asks.count == 1)
            both.step(agent: "scout", send, acts: true)
            a = await both.ask(yes())
            check("the same step, sent again, uses it — without asking anybody again", a == "yes" && here.asked.count == panels && desk.asks.isEmpty
                    && store.log.last?.words == "The person answered from away (Flight Deck).")
            both.step(agent: "scout", send, acts: true)
            a = await both.ask(yes())
            check("an answer is used once: the step sent a third time asks anew", a == nil && here.asked.count == panels + 1 && desk.asks.count == 1)
            let third = desk.asks.values.first?.id ?? ""
            desk.answered(id: third, answer: "yes", via: "Telegram")
            both.step(agent: "scout", ["action": "set_text", "app": "Mail", "find": "To", "text": "someone else"], acts: true)
            check("another step that changes something first: the kept yes is gone", desk.asks.isEmpty && (sent.last?["why"] as? String) == "moved_on")
            panels = here.asked.count
            both.step(agent: "scout", send, acts: true)
            a = await both.ask(yes())
            check("so the step asks anew — the yes was for what the person was shown", a == nil && here.asked.count == panels + 1)
            desk.drop()
            sent = []
            both.step(agent: "scout", send, acts: true)
            Task { @MainActor in
                await HandsProbe.nap(0.05)
                desk.closed(id: (sent.first?["id"] as? String) ?? "")
            }
            a = await both.ask(yes())
            check("a question the deck didn't take isn't out: the agent hears no answer, not “asked on their phone”", a == nil && !both.wentOut && desk.asks.isEmpty)
            sent = []
            both.about("Terminal", target: "com.apple.Terminal", onlyHere: true)
            a = await both.ask(app("scout", "Terminal"))
            check("a question about an app that runs commands stays at the Mac", a == nil && sent.isEmpty && !both.wentOut)
            store.setAway(false)

            // ── With the channel ──
            let s2 = HandsStore(defaults: nil)
            let link = HandsLink(store: s2)
            link.keepsAwake = false
            s2.on = true
            s2.setAway(true)
            await HandsProbe.nap(0.1)          // the channel takes the switch in (and starts clean)
            link.desk.open(app(), key: "scout\napp\ncom.apple.mail", mark: "m1")
            link.desk.open(app("mole", "Notes"), key: "mole\napp\ncom.apple.Notes", mark: "m2")
            s2.stop("scout")
            await HandsProbe.nap(0.1)
            check("stopped at the Mac: that agent's question is taken back", link.desk.asks.count == 1 && link.desk.asks.values.first?.agent == "mole")
            s2.on = false
            await HandsProbe.nap(0.1)
            check("the main switch off: away mode goes with it, and its questions", s2.awayUntil == nil && link.desk.asks.isEmpty)
            s2.on = true
            await HandsProbe.nap(0.05)
            check("and doesn't come back by itself", !s2.away)

            // ── The gate ──
            let person = ScriptAsker()
            let gate = HandsGate(store: store, agent: "scout", asker: AwayAsker(person, desk: desk, store: store))
            store.agentNames["scout"] = "Scout"
            gate.askTimeout = 0.2
            gate.remote = "Telegram"
            var c = await code { try gate.general() }
            check("a task from the phone, away mode off: nothing on the Mac is its", c == "away_off")
            gate.remote = nil
            c = await code { try gate.general() }
            check("a task from the Mac doesn't need away mode", c == "" || c == "locked", note: c)
            gate.remote = "a scheduled task"
            store.setAway(true)
            c = await code { try gate.general() }
            check("away mode on: a scheduled task may ask", c == "" || c == "locked", note: c)
            c = await code { try gate.admit(bundle: "com.apple.Terminal", key: "com.apple.Terminal", name: "Terminal") }
            check("an app that runs commands is never used for a task that didn't start at the Mac", c == "never")
            gate.remote = nil
            c = await code { try gate.admit(bundle: "com.apple.Terminal", key: "com.apple.Terminal", name: "Terminal") }
            check("for a task from the Mac it is asked for like any app", c == "need_answer", note: c)
            if !ScreenLock.locked {
                gate.remote = "Telegram"
                let mail = HandsGate.NeedAnswer(key: "com.apple.mail", name: "Mail")
                person.next = ["not_now"]
                c = await code { try await gate.settle(mail) }
                check("“Not now” refuses this once and keeps nothing", c == "not_allowed" && store.answers["scout"]?["com.apple.mail"] == nil && !gate.once.contains("com.apple.mail"))
                person.next = ["once"]
                c = await code { try await gate.settle(mail) }
                check("“Only now” lets it in for this task and keeps nothing", c == "" && gate.once.contains("com.apple.mail") && store.answers["scout"]?["com.apple.mail"] == nil)
                person.next = [nil]
                c = await code { try await gate.settle(HandsGate.NeedAnswer(key: "com.apple.Notes", name: "Notes")) }
                check("no answer yet in away mode: the agent hears they were asked, not that they said no", c == "asked", note: c)
                person.next = [nil]
                c = await code { try await gate.yes("press Send", why: "it sends", in: "Mail", bundle: "com.apple.mail") }
                check("the same for a step that can't be taken back", c == "asked", note: c)
                person.next = [nil]
                c = await code { try await gate.yes("run it", why: "it runs a command", in: "Terminal", bundle: "com.apple.Terminal") }
                check("a question that stayed at the Mac is simply not answered", c == "no_answer", note: c)
                person.next = [nil]
                c = await code { try await gate.yes("open build.command", why: "opening that kind of file runs it", in: "Finder", window: "/tmp/build.command", onlyHere: true) }
                check("so is one about a file that runs", c == "no_answer", note: c)

                // ── A yes that lasts ──
                var time = Date()
                store.now = { time }
                let send = HandsGate.Longer(key: HandsGate.stepKey(app: "com.apple.mail", site: "", why: "it says “send”"),
                                            covers: "every step in Mail asked about for this same reason", words: "Steps asked about because it says “send”")
                let erase = HandsGate.Longer(key: HandsGate.stepKey(app: "com.apple.mail", site: "", why: "it says “delete”"),
                                             covers: "every step in Mail asked about for this same reason", words: "Steps asked about because it says “delete”")
                @MainActor func press(_ g: HandsGate, _ l: HandsGate.Longer?, in bundle: String = "com.apple.mail", onlyHere: Bool = false) async -> String {
                    await code { try await g.yes("press Send", why: "it says “send”", in: "Mail", bundle: bundle, onlyHere: onlyHere, longer: l) }
                }
                person.next = ["yes"]
                c = await press(gate, send)
                check("asked with a longer yes: “Allow this once” stays last, and the question says what the longer one covers",
                      c == "" && person.asked.last?.answers.map(\.id) == ["no", "always", "half_hour", "yes"]
                        && person.asked.last?.says.contains("cover every step in Mail asked about for this same reason, for Scout only") == true, note: person.asked.last?.says ?? "")
                check("once is once: nothing is kept", store.lasting.isEmpty)
                person.next = ["half_hour"]
                c = await press(gate, send)
                var n = person.asked.count
                let c2 = await press(gate, send)
                check("for 30 minutes: the same kind of step isn't asked about again, and the record says so",
                      c == "" && c2 == "" && person.asked.count == n && store.log.last?.words.contains("Not asked (allowed until") == true, note: store.log.last?.words ?? "")
                gate.inBatch = true
                c = await press(gate, send)
                gate.inBatch = false
                check("it goes in a batch too", c == "" && person.asked.count == n)
                person.next = ["no", "no"]
                c = await press(gate, erase)
                let moleAsker = ScriptAsker()
                moleAsker.next = ["no"]
                let mole = await press(HandsGate(store: store, agent: "mole", asker: moleAsker, decks: []), send)
                check("another reason is asked about, and so is another agent", c == "refused" && person.asked.count == n + 1 && mole == "refused" && moleAsker.asked.count == 1)
                time = time.addingTimeInterval(HandsStore.halfHour + 1)
                n = person.asked.count
                person.next = ["always"]
                c = await press(gate, send)
                check("after 30 minutes it is asked again", c == "" && person.asked.count == n + 1)
                time = time.addingTimeInterval(86400 * 30)
                c = await press(gate, send)
                check("always: a month later it still isn't asked", c == "" && person.asked.count == n + 1 && store.lasting.count == 1 && store.lasting.first?.until == nil)
                if let kept = store.lasting.first { store.forget(kept) }
                person.next = ["no"]
                c = await press(gate, send)
                check("taken back in Settings: asked again", c == "refused" && person.asked.count == n + 2)
                person.next = ["always", "always"]
                c = await press(gate, send, in: "com.apple.Terminal")
                let c3 = await press(gate, send, onlyHere: true)
                check("an app that runs commands, and what is asked at the Mac only, have no longer yes — an answer the question didn't have is none",
                      c == "no_answer" && c3 == "no_answer" && store.lasting.isEmpty && person.asked.suffix(2).allSatisfy { $0.answers.map(\.id) == ["no", "yes"] && $0.covers.isEmpty }, note: "\(c) \(c3)")
                let cal = HandsGate.NeedAnswer(key: "com.apple.iCal", name: "Calendar")
                person.next = ["half_hour"]
                c = await code { try await gate.settle(cal) }
                gate.once = []
                let c4 = await code { try gate.admit(bundle: "com.apple.iCal", key: "com.apple.iCal", name: "Calendar") }
                time = time.addingTimeInterval(HandsStore.halfHour + 1)
                let c5 = await code { try gate.admit(bundle: "com.apple.iCal", key: "com.apple.iCal", name: "Calendar") }
                check("an app for 30 minutes: also in the next task, and asked for again after that", c == "" && c4 == "" && c5 == "need_answer", note: "\(c) \(c4) \(c5)")
                person.next = ["half_hour", "always"]
                _ = await press(gate, send)
                _ = await press(gate, erase)
                store.stop("scout")
                store.letAgain("scout")
                check("stopping the agent ends what was allowed for 30 minutes, not what is always allowed", store.lasting.map(\.key) == [erase.key])
                store.allow(LastingYes(agent: "scout", key: send.key, app: "Mail", words: "", until: time.addingTimeInterval(HandsStore.halfHour)))
                time = time.addingTimeInterval(-7200)
                check("the clock set back doesn't make 30 minutes longer", store.allowed("scout", send.key) == nil)
                let shelf = UserDefaults(suiteName: "captain-lasting-selftest-\(getpid())")
                let writes = HandsStore(defaults: shelf)
                writes.allow(LastingYes(agent: "scout", key: "a", app: "Mail", words: "w", until: nil))
                writes.allow(LastingYes(agent: "scout", key: "b", app: "Mail", words: "w", until: Date().addingTimeInterval(600)))
                check("kept across a restart: always, and not the 30 minutes", writes.lasting.count == 2 && HandsStore(defaults: shelf).lasting.map(\.key) == ["a"])
                shelf?.removePersistentDomain(forName: "captain-lasting-selftest-\(getpid())")
                check("one site is one site: its host and an unusual port; two sites, or no page, are none",
                      HandsGate.site(["https://Mail.example.com/a", "https://mail.example.com/b"]) == "mail.example.com" && HandsGate.site(["http://localhost:3000/"]) == "localhost:3000"
                        && HandsGate.site(["https://a.example/", "https://b.example/"]) == nil && HandsGate.site(["about:blank"]) == nil && HandsGate.site([]) == nil)
                store.now = { Date() }
                for y in store.lasting { store.forget(y) }

                store.setAway(false)
                gate.remote = nil
                person.next = [nil]
                c = await code { try await gate.settle(HandsGate.NeedAnswer(key: "com.apple.Notes", name: "Notes")) }
                check("away mode off: no answer is no answer, as before", c == "no_answer", note: c)
            } else {
                check("the gate's questions (skipped: the screen is locked)", true)
            }
            check("what the agent is told says to send the same step again, not to ask the person itself",
                  HandsGate.askedAway("whether Scout may use Mail").contains("Send this same step again, unchanged") && HandsGate.askedAway("x").contains("Don't ask them the same thing yourself")
                    && HandsGate.askedInBatch(done: 2).contains("The 2 steps before this one were done: don't send them again")
                    && HandsGate.askedInBatch(done: 1).contains("The step before this one was done: don't send it again"))

            let failed = checks.filter { ($0["ok"] as? Bool) != true }.compactMap { $0["check"] as? String }
            print(Probe.json(["ok": failed.isEmpty, "passed": checks.count - failed.count, "failed": failed, "checks": checks]))
            exit(failed.isEmpty ? 0 : 1)
        }
    }
}
