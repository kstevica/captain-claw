import AppKit
import Foundation

// Hands plan H8: what a person or a release script can ask of a build, and the checks of it.

enum ShipCLI {
    /// `--about`: this copy's version and who signed it, as one JSON line. Works in any build:
    /// it reads nothing but the app itself.
    static func about() {
        let s = AppSignature.current
        let out: [String: Any] = ["version": AppInfo.version, "build": AppInfo.build, "signed": s.kind.rawValue, "signer": s.signer,
                                  "team": s.team, "notarized": s.notarized, "hardened": s.hardened, "words": s.words,
                                  "bundle": Bundle.main.bundleIdentifier ?? ""]
        let data = (try? JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])) ?? Data("{}".utf8)
        print(String(data: data, encoding: .utf8) ?? "{}")
        exit(0)
    }

    #if DEBUG
    /// `--selftest-ship`: versions, the update note, the download address, the signature read.
    /// Opens no window, asks no deck.
    static func selftest(_ args: [String]) {
        HandsProbe.tool {
            var checks: [[String: Any]] = []
            let verbose = args.contains("--verbose")
            func check(_ name: String, _ ok: Bool, note: String = "") {
                var c: [String: Any] = ["check": name, "ok": ok]
                if !note.isEmpty, verbose || !ok { c["note"] = note }
                checks.append(c)
            }

            // ── Versions ──
            check("a version is up to four dotted numbers; trailing zeros don't count",
                  Updates.key("0.5.0") == [0, 5] && Updates.key("1") == [1] && Updates.key("0.10.2.1") == [0, 10, 2, 1] && Updates.key("0.0") == [0])
            check("anything else is no version: words, signs, five parts, nothing",
                  Updates.key("dev") == nil && Updates.key("") == nil && Updates.key("1.2.3.4.5") == nil && Updates.key("1..2") == nil
                    && Updates.key("-1.0") == nil && Updates.key("1.0-beta") == nil && Updates.key("9999999") == nil)
            check("older, same, newer — by numbers, not by letters",
                  Updates.compare(mine: "0.9.0", served: "0.10.0") == .update && Updates.compare(mine: "0.2", served: "0.2.0") == .same
                    && Updates.compare(mine: "1.0", served: "0.9.9") == .ahead && Updates.compare(mine: "0.2.0", served: "0.2.1") == .update)
            check("a development build is never older or newer than anything",
                  Updates.compare(mine: "dev", served: "0.2.0") == .unknown && Updates.compare(mine: "0.2.0", served: "") == .unknown)

            // ── What the deck said ──
            let u = Updates(defaults: nil, mine: "0.2.0")
            check("nothing heard: nothing offered", !u.offer && u.state == .unknown && u.served.isEmpty)
            u.heard(["version": "0.3.0", "state": "same", "notarized": false, "download": true])
            check("a newer version is offered — worked out here, whatever the deck called it",
                  u.offer && u.state == .update && u.served == "0.3.0" && u.line == "Captain for Mac 0.3.0 is ready — this one is 0.2.0.")
            u.later = "0.3.0"
            check("“Later” puts that version off, and only that one", !u.offer && u.state == .update)
            u.heard(["version": "0.3.1", "download": true])
            check("the next version is offered again", u.offer && u.served == "0.3.1")
            u.heard(["version": "0.3.1", "download": false])
            check("a deck that hands out no app offers no download", !u.offer && u.state == .update)
            u.heard(["version": "0.2.0", "download": true])
            check("the same version: nothing to do", !u.offer && u.state == .same)
            u.heard(["version": "0.1.9", "download": true, "own": true])
            check("an older build of the deck's own: said, not offered — the deck is the one behind",
                  !u.offer && u.state == .ahead && u.deckBehind && u.line.contains("newer than your Flight Deck's copy (0.1.9)"))
            u.heard(["version": "0.1.9", "download": true])
            check("an older release the deck only links to: no word that the deck is behind",
                  !u.offer && !u.deckBehind && !u.line.contains("may not work") && u.line.contains("links to (0.1.9)"))
            u.heard(["version": "0.3.1", "download": true, "notarized": true, "own": true])
            u.later = ""
            let offered = u.offer
            u.forget()
            check("another deck, or none: what the last one said is forgotten",
                  offered && !u.offer && u.served.isEmpty && u.state == .unknown && !u.canDownload && !u.servedNotarized && !u.servedOwn)
            u.heard(["version": "<b>9.9</b>\n", "download": true])
            check("a version that isn't one is not shown and offers nothing", u.served.isEmpty && u.state == .unknown && !u.offer)
            u.heard(nil)
            check("no note at all: unknown", u.state == .unknown && !u.offer)
            let dev = Updates(defaults: nil, mine: "dev")
            dev.heard(["version": "0.3.0", "download": true])
            check("a development build is offered nothing", !dev.offer && dev.state == .unknown && dev.line.contains("development build"))

            // ── Where the download is ──
            check("the download is the deck's own, on the address the person connected to",
                  Updates.downloadURL(deck: "https://deck.example.com/")?.absoluteString == "https://deck.example.com/fd/clip/mac-app.zip"
                    && Updates.downloadURL(deck: "http://localhost:25080")?.absoluteString == "http://localhost:25080/fd/clip/mac-app.zip")
            check("an address that isn't a web address opens nothing",
                  Updates.downloadURL(deck: "") == nil && Updates.downloadURL(deck: "file:///Applications") == nil
                    && Updates.downloadURL(deck: "javascript:alert(1)") == nil && Updates.downloadURL(deck: "deck.example.com") == nil)

            // ── Who signed this copy ──
            let s = AppSignature.read()
            check("this binary's signature is read without help: a development build is ad hoc or unsigned, never a Developer ID",
                  s.kind == .adhoc || s.kind == .none, note: "\(s.kind.rawValue) \(s.signer)")
            check("…and is never called notarized, and doesn't keep permissions across builds", !s.notarized && !s.keepsPermissions)
            check("the words for each kind say what a person can do with it",
                  AppSignature(kind: .adhoc).words.contains("asks for its permissions again")
                    && AppSignature(kind: .developerID, signer: "Developer ID Application: Example (ABCDE12345)", team: "ABCDE12345", notarized: true).words
                        == "Signed by Developer ID Application: Example (ABCDE12345), and checked by Apple (notarized)."
                    && AppSignature(kind: .developerID, signer: "Developer ID Application: Example (ABCDE12345)").words.hasSuffix("Not notarized.")
                    && AppSignature(kind: .other, signer: "Apple Development: someone").words.contains("not a Developer ID")
                    && AppSignature(kind: .none).words == "Not signed.")
            check("only a Developer ID build keeps the permissions across updates",
                  AppSignature(kind: .developerID).keepsPermissions && !AppSignature(kind: .other).keepsPermissions && !AppSignature(kind: .adhoc).keepsPermissions)
            // ── Turbo: what a request says about it ──
            func turbo(_ on: Bool, _ jev: Bool, _ p: TurboPictures, _ hands: Bool) -> String {
                Prefs.turboMeta(on: on, jev: jev, pictures: p, hands: hands).map { "\($0["jev"] as? Bool == true)/\($0["pictures"] as? String ?? "?")" } ?? "none"
            }
            check("Turbo off, or agents not let use this Mac: a request says nothing about it",
                  turbo(false, true, .send, true) == "none" && turbo(true, true, .send, false) == "none")
            check("Turbo on: the request says whether Jev checks, and which picture goes with that",
                  turbo(true, true, .off, true) == "true/off" && turbo(true, true, .send, true) == "true/send"
                      && turbo(true, true, .describe, true) == "true/describe")
            check("without Jev's check no picture is ever asked for", turbo(true, false, .send, true) == "false/off"
                      && turbo(true, false, .describe, true) == "false/off")
            check("a picture for Jev is off until the person chooses one",
                  UserDefaults.standard.object(forKey: "turboPictures") == nil ? Prefs.shared.turboPictures == .off : true)
            check("a binary outside an app bundle calls itself a development build", AppInfo.version == "dev" && AppInfo.versionLine == "dev")

            let failed = checks.filter { ($0["ok"] as? Bool) != true }.compactMap { $0["check"] as? String }
            print(Probe.json(["ok": failed.isEmpty, "passed": checks.count - failed.count, "failed": failed, "checks": checks]))
            exit(failed.isEmpty ? 0 : 1)
        }
    }
    #else
    static func selftest(_ args: [String]) {}
    #endif
}
