import AppKit
import CryptoKit
import Foundation
import IOKit.pwr_mgt

// Hands plan H7b: away mode.
//
// At the Mac, a question ("Let Scout use Mail?", "Scout wants to press Send")
// is a window that only a click of the real mouse answers. Away from it the
// person can't click. With away mode on — a switch on this Mac, off until the
// person turns it on here, and off again by itself after the time they chose —
// the same question also goes to their Flight Deck, which puts it on their
// phone, and the first answer counts: the click here, or the answer from there.
//
// What an answer from away can and can't do is decided here, not on the deck:
//   - an app: "Only now" or "Not now". "Never" is given at the Mac.
//   - something that can't be taken back: "Allow this once" or "Don't".
//   - either of them for the next 30 minutes, or always, when the question says
//     what that covers (AskRequest.covers). An app that runs commands, and what
//     is asked at the Mac only, don't: they are allowed once at most from away.
//   - what is never an agent's stays never; apps that run commands are not
//     used at all for a task that didn't start at the Mac, and a question
//     about one never leaves the Mac.
// A task that came from the phone or from a schedule reaches the Mac only
// while away mode is on.
//
// An answer may come after the agent's request stopped waiting. It is kept —
// for at most ten minutes from when the question was asked — and used once,
// by the same request sent again: the same step, with the same words, on the
// same window. Anything else the agent does on the Mac in between that
// changes something takes its questions back, and so do the end of its run,
// a stop, away mode going off and a lost connection. So the yes the person
// gave on their phone is for what they were shown, and for nothing else.

/// The questions that went out to the person's phone.
@MainActor
final class AwayDesk {
    static let keep: TimeInterval = 600

    struct Asked {
        let id: String
        let agent: String
        let kind: AskRequest.Kind
        /// The request that asked it (AwayAsker.mark): only that request, sent again, may use its answer.
        let mark: String
        let at: Date
        /// It can also be answered with a yes that lasts.
        var longer = false
        var answer: String?
        var answeredAt = Date.distantPast
        var via = ""
        var waiter: ((String) -> Void)?
        /// The deck said it has put it to the person (not just that we sent it).
        var out = false
    }

    /// To the deck (Hands.swift sets it): an "ask" when a question goes out, an "ask_over" when it is settled.
    var send: (([String: Any]) -> Void)?
    /// Is there a deck to send it to, one that knows away mode?
    var reaches: () -> Bool = { true }
    var now: () -> Date = { Date() }
    private(set) var asks: [String: Asked] = [:]      // by the question's key (AwayAsker.key)

    /// What can be answered from away.
    static func answers(_ kind: AskRequest.Kind, longer: Bool = false) -> [AskRequest.Answer] {
        var all: [AskRequest.Answer]
        switch kind {
        case .app: all = [.init(id: "not_now", title: "Not now"), .init(id: "once", title: "Only now")]
        case .yes: all = [.init(id: "no", title: "Don't"), .init(id: "yes", title: "Allow this once")]
        }
        if longer {
            all.append(AskRequest.Answer(id: "half_hour", title: "Allow for the next 30 min"))
            all.append(AskRequest.Answer(id: "always", title: "Always allow"))
        }
        return all
    }

    /// The answer that came for this question since it was asked (used once), if any.
    func take(_ key: String) -> (answer: String, via: String)? {
        sweep()
        guard let a = asks[key], let answer = a.answer else { return nil }
        asks[key] = nil
        lastAt = a.answeredAt
        send?(["type": "ask_over", "id": a.id, "why": "used"])
        return (answer, a.via)
    }

    /// The question goes out — once: asked again while it is open, nothing more is sent.
    func open(_ r: AskRequest, key: String, mark: String) {
        sweep()
        guard asks[key] == nil else { return }
        let id = "q_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(20)
        let longer = !r.covers.isEmpty
        asks[key] = Asked(id: String(id), agent: r.agent, kind: r.kind, mark: mark, at: now(), longer: longer)
        var ask: [String: Any] = ["type": "ask", "id": String(id), "agent": r.agent, "kind": r.kind == .app ? "app" : "yes",
                                  "title": r.title, "detail": r.detail, "keep": Int(Self.keep),
                                  "answers": Self.answers(r.kind, longer: longer).map { ["id": $0.id, "title": $0.title] }]
        if longer { ask["covers"] = r.covers }
        send?(ask)
    }

    /// Somebody is waiting for this question's answer right now.
    func wait(_ key: String, _ waiter: @escaping (String) -> Void) { asks[key]?.waiter = waiter }
    func unwait(_ key: String) { asks[key]?.waiter = nil }

    /// An answer from the deck. Only one this question can have from away, only while it is open.
    @discardableResult
    func answered(id: String, answer: String, via: String) -> Bool {
        sweep()
        guard let (key, a) = asks.first(where: { $0.value.id == id }), a.answer == nil,
              Self.answers(a.kind, longer: a.longer).contains(where: { $0.id == answer }) else { return false }
        let via = String(via.prefix(40))
        if let waiter = a.waiter {
            asks[key] = nil
            send?(["type": "ask_over", "id": id, "why": "answered"])
            lastVia = via
            lastAt = now()
            waiter(answer)
        } else {
            asks[key]?.answer = answer
            asks[key]?.via = via
            asks[key]?.answeredAt = now()
        }
        return true
    }

    /// Where the answer just handed to a waiter came from (read right after).
    private(set) var lastVia = ""
    /// When the person gave the answer last handed out (kept, it can be minutes before it is used).
    private(set) var lastAt = Date.distantPast

    /// Settled on the Mac, or no longer wanted: the phone's copy is taken back.
    func close(_ key: String, why: String) {
        guard let a = asks.removeValue(forKey: key) else { return }
        send?(["type": "ask_over", "id": a.id, "why": why])
    }

    /// The deck's word that the question is with the person now.
    func isOut(id: String) {
        if let key = asks.first(where: { $0.value.id == id })?.key { asks[key]?.out = true }
    }

    /// The deck's word that it doesn't have this question (any more): it isn't out, and nothing is sent back.
    func closed(id: String) {
        if let key = asks.first(where: { $0.value.id == id })?.key { asks[key] = nil }
    }

    /// The connection was replaced: the deck closed its copies when the old one ended.
    func forget() { asks = [:] }

    /// The person stopped that agent (or everything), its run is over, away mode went off: its questions are over.
    func drop(agent: String? = nil, why: String = "stopped") {
        for (key, a) in asks where agent == nil || a.agent == agent { close(key, why: why) }
    }

    /// The agent goes on to something else that changes things: the questions its other requests
    /// asked are taken back, and an answer to one of them, kept or still to come, counts for nothing.
    func dropOthers(agent: String, mark: String) {
        for (key, a) in asks where a.agent == agent && a.mark != mark { close(key, why: "moved_on") }
    }

    /// Questions and answers older than ten minutes are gone.
    func sweep() {
        let t = now()
        for (key, a) in asks where t.timeIntervalSince(a.at) > Self.keep && a.waiter == nil { close(key, why: "expired") }
    }
}

/// The question on the Mac and, in away mode, on the phone as well: the first answer counts.
@MainActor
final class AwayAsker: Asker {
    let inner: Asker
    let desk: AwayDesk
    let store: HandsStore
    /// Which app the question is about (the gate says it before it asks), for the record.
    private(set) var app = ""
    /// What the question is about, exactly: the app's id, and for a step the window it is in.
    private(set) var target = ""
    /// An app that runs commands, a file that runs: asked at the Mac only, away mode or not.
    private(set) var onlyHere = false
    /// The last question is out on the person's phone as well (and may still be answered there).
    private(set) var wentOut = false
    /// When the last question was answered, if it was from away ("for 30 min" counts from then).
    private(set) var answeredAt: Date?
    /// The request being run for the agent now, as a fingerprint of its action and arguments.
    private(set) var mark = ""

    init(_ inner: Asker, desk: AwayDesk, store: HandsStore) {
        self.inner = inner
        self.desk = desk
        self.store = store
    }

    /// A request of this agent's starts (HandsSession.run says so, once for a batch).
    func step(agent: String, _ req: [String: Any], acts: Bool) {
        mark = Self.mark(req)
        if acts { desk.dropOthers(agent: agent, mark: mark) }
    }

    func about(_ app: String, target: String, onlyHere: Bool) {
        self.app = app
        self.target = target
        self.onlyHere = onlyHere
    }

    /// One request, whatever order its arguments came in.
    static func mark(_ req: [String: Any]) -> String {
        guard JSONSerialization.isValidJSONObject(req),
              let data = try? JSONSerialization.data(withJSONObject: req, options: [.sortedKeys]) else { return UUID().uuidString }
        return SHA256.hash(data: data).prefix(12).map { String(format: "%02x", $0) }.joined()
    }

    /// One question is one agent asking one thing. An app: that app, by its id. A step: that request,
    /// with those words, in that window — asked again, it is the same question; anything else is another.
    func key(_ r: AskRequest) -> String {
        switch r.kind {
        case .app: return [r.agent, "app", target].joined(separator: "\n")
        case .yes: return [r.agent, "yes", mark, target, r.title].joined(separator: "\n")
        }
    }

    func ask(_ r: AskRequest) async -> String? {
        wentOut = false
        answeredAt = nil
        guard store.away, !onlyHere, desk.reaches() else { return await inner.ask(r) }
        let key = key(r)
        let app = app
        if let kept = desk.take(key) {
            answeredAt = desk.lastAt
            store.note(r.agent, app, "The person answered from away\(Self.by(kept.via)).")
            return kept.answer
        }
        desk.open(r, key: key, mark: mark)
        // Whichever comes first: a click here, or the answer from away.
        let answer: String? = await withCheckedContinuation { (c: CheckedContinuation<String?, Never>) in
            MainActor.assumeIsolated {
                let first = First(c)
                desk.wait(key) { a in
                    guard first.settle(a) else { return }
                    self.answeredAt = self.desk.lastAt
                    self.store.note(r.agent, app, "The person answered from away\(Self.by(self.desk.lastVia)).")
                    self.inner.cancel()
                }
                Task { @MainActor in
                    // Answered from away before the window here was even up: it doesn't come up.
                    guard !first.settled else { return }
                    let here = await self.inner.ask(r)
                    _ = first.settle(here)
                }
            }
        }
        desk.unwait(key)
        // Answered with a click here: the phone's copy is taken back (an answer from away already
        // closed it). Not answered: it stays open there, and its answer is kept for the same request.
        if answer != nil { desk.close(key, why: "answered_here") }
        // "Asked through Flight Deck" is said only when the deck said so itself.
        wentOut = answer == nil && desk.asks[key]?.out == true
        return answer
    }

    func cancel() { inner.cancel() }

    private static func by(_ via: String) -> String { via.isEmpty ? "" : " (\(via))" }
}

/// The first answer to a question is its answer; a later one finds it settled.
@MainActor
private final class First {
    private var waiting: CheckedContinuation<String?, Never>?
    init(_ c: CheckedContinuation<String?, Never>) { waiting = c }
    var settled: Bool { waiting == nil }

    func settle(_ answer: String?) -> Bool {
        guard let c = waiting else { return false }
        waiting = nil
        c.resume(returning: answer)
        return true
    }
}

/// Keeps the display from sleeping while away mode is on, when the person asked for that:
/// a Mac that locks itself shows its windows to nobody, agents included.
@MainActor
final class AwayPower {
    static let shared = AwayPower()
    private var assertion: IOPMAssertionID = 0
    private(set) var held = false

    func set(_ keep: Bool) {
        guard keep != held else { return }
        if keep {
            let why = "Captain for Mac: away mode keeps this Mac awake" as CFString
            held = IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
                                               IOPMAssertionLevel(kIOPMAssertionLevelOn), why, &assertion) == kIOReturnSuccess
        } else {
            IOPMAssertionRelease(assertion)
            assertion = 0
            held = false
        }
    }
}
