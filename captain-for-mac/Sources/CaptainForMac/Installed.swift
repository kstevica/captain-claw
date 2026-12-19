import AppKit
import Foundation

// The apps installed on this Mac, by name.
//
// An agent starts an app by what a person would call it ("Photoshop", a game's name), not by its path, and
// apps sit in more places than /Applications: in a folder of their own there (a suite, a store's folder), in
// the person's own Applications folder, where a game store keeps its games. Those places are walked, never
// into an app's own bundle, and a name is matched whole, then by how it begins, then by the words in it.
// Places a file merely arrived in (Downloads, the Desktop, a mounted disk image) are left out: an app there
// is opened by its path, which asks the person.

enum Installed {
    struct App: Equatable {
        let name: String
        let url: URL
        /// One of the system's own helpers: found by name, not listed.
        var system = false
    }

    enum Found: Equatable {
        case one(App)
        case several([App])
        case none
    }

    /// Where apps are installed, how deep each place is walked, and whether it holds the system's helpers.
    static func roots(home: String = FileManager.default.homeDirectoryForCurrentUser.path) -> [(dir: String, depth: Int, system: Bool)] {
        [("/Applications", 3, false), ("/System/Applications", 2, false), (home + "/Applications", 3, false),
         (home + "/Library/Application Support/Steam/steamapps/common", 3, false), ("/Users/Shared/Epic Games", 3, false),
         ("/System/Library/CoreServices", 2, true)]
    }

    private static var kept: (at: Date, apps: [App])?
    private static let lock = NSLock()

    /// Every installed app (read again after half a minute: one may have been installed since).
    static func all() -> [App] {
        lock.lock()
        defer { lock.unlock() }
        if let k = kept, Date().timeIntervalSince(k.at) < 30 { return k.apps }
        let apps = walk(roots())
        kept = (Date(), apps)
        return apps
    }

    /// The apps under *roots*, each name once (the first place wins), by name.
    static func walk(_ roots: [(dir: String, depth: Int, system: Bool)]) -> [App] {
        var out: [App] = []
        var seen = Set<String>()
        func visit(_ dir: String, _ depth: Int, _ system: Bool) {
            guard depth > 0, let items = try? FileManager.default.contentsOfDirectory(atPath: dir) else { return }
            for item in items.sorted() where !item.hasPrefix(".") {
                let path = dir + "/" + item
                if item.lowercased().hasSuffix(".app") {
                    let name = String(item.dropLast(4))
                    if seen.insert(norm(name)).inserted {
                        out.append(App(name: name, url: URL(fileURLWithPath: path), system: system))
                    }
                    continue
                }
                var isDir: ObjCBool = false
                if depth > 1, FileManager.default.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue {
                    visit(path, depth - 1, system)
                }
            }
        }
        for r in roots { visit(r.dir, r.depth, r.system) }
        return out.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    /// A name as it is compared: case and accents don't count (as HandsSession.norm, for any thread).
    static func norm(_ s: String) -> String {
        var t = s.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil).trimmingCharacters(in: .whitespacesAndNewlines)
        while t.hasSuffix("…") || t.hasSuffix(".") { t.removeLast() }
        return t
    }

    static func words(_ s: String) -> [String] {
        norm(s).split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
    }

    /// The app *asked* names among *apps*: the one called exactly that; else the only one whose name begins
    /// with it; else the only one that has its words, in a row. Several that fit as well are all given, so the
    /// one meant can be named: a guess would start the wrong app.
    static func find(_ asked: String, in apps: [App]) -> Found {
        let bare = asked.lowercased().hasSuffix(".app") ? String(asked.dropLast(4)) : asked
        let want = norm(bare)
        guard !want.isEmpty else { return .none }
        if let hit = apps.first(where: { norm($0.name) == want }) { return .one(hit) }
        let ws = words(bare)
        func has(_ name: String) -> Bool {
            let n = words(name)
            guard !ws.isEmpty, n.count >= ws.count else { return false }
            return (0...(n.count - ws.count)).contains { Array(n[$0..<($0 + ws.count)]) == ws }
        }
        for fits in [{ (a: App) in norm(a.name).hasPrefix(want) }, { (a: App) in has(a.name) }] {
            // The person's own apps before the system's helpers of a like name.
            let hits = apps.filter(fits)
            let own = hits.filter { !$0.system }
            let pick = own.isEmpty ? hits : own
            if pick.count == 1 { return .one(pick[0]) }
            if pick.count > 1 { return .several(Array(pick.prefix(8))) }
        }
        return .none
    }

    /// The names in *apps* nearest to *asked*: the ones that share a word with it.
    static func near(_ asked: String, in apps: [App]) -> [String] {
        let ws = Set(words(asked).filter { $0.count >= 3 })
        guard !ws.isEmpty else { return [] }
        return Array(apps.filter { a in !a.system && !ws.isDisjoint(with: words(a.name)) }.map(\.name).prefix(6))
    }

    // The checks of this file that need no Mac's own apps: run by --check-apps.
    static func checks() -> (passed: Int, failed: [String]) {
        var passed = 0
        var failed: [String] = []
        func add(_ name: String, _ ok: Bool, note: String = "") {
            if ok { passed += 1 } else { failed.append(note.isEmpty ? name : "\(name) — \(note)") }
        }
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("captain-apps-\(UUID().uuidString)").path
        defer { try? fm.removeItem(atPath: base) }
        func make(_ path: String) { try? fm.createDirectory(atPath: base + "/" + path, withIntermediateDirectories: true) }
        for p in ["Apps/Sheets.app/Contents/Helpers/Sheets Helper.app", "Apps/Studio Suite 2026/Studio Paint 2026.app",
                  "Apps/Studio Suite 2026/Studio Draw 2026.app", "Apps/Store/Deep/Deeper/Too Deep.app", "Apps/Notes Plus.app",
                  "Games/common/Tile Quest/Tile Quest.app", "Games/common/Tile Quest/Tools/Tile Quest Editor.app",
                  "Own/Sheets.app", "System/Notes Agent.app", "Apps/.Hidden.app"] { make(p) }
        let apps = walk([(base + "/Apps", 3, false), (base + "/Own", 3, false), (base + "/Games/common", 3, false), (base + "/System", 1, true)])
        let names = apps.map(\.name)
        add("apps are found in their own folders, never inside another app", names.contains("Studio Paint 2026")
            && !names.contains("Sheets Helper") && !names.contains(".Hidden"), note: "\(names)")
        add("a place is walked only so deep", !names.contains("Too Deep"), note: "\(names)")
        add("a name is listed once: the first place wins",
            apps.filter { $0.name == "Sheets" }.map(\.url.path) == [base + "/Apps/Sheets.app"], note: "\(apps.filter { $0.name == "Sheets" })")
        add("a game in a store's folder is found", names.contains("Tile Quest") && names.contains("Tile Quest Editor"))
        func one(_ asked: String) -> String {
            if case .one(let a) = find(asked, in: apps) { return a.name }
            return ""
        }
        func several(_ asked: String) -> [String] {
            if case .several(let some) = find(asked, in: apps) { return some.map(\.name) }
            return []
        }
        add("the whole name finds its app, in any case, with or without .app",
            one("sheets") == "Sheets" && one("Tile Quest.app") == "Tile Quest" && one("TILE QUEST") == "Tile Quest")
        add("the whole name wins over one that only begins with it", one("Tile Quest") == "Tile Quest")
        add("the beginning of a name is enough when one app begins so", one("Studio Paint") == "Studio Paint 2026")
        add("a word of a name is enough when one app has it", one("Paint") == "Studio Paint 2026" && one("quest editor") == "Tile Quest Editor")
        add("several that fit are all given, none is guessed", several("Studio") == ["Studio Draw 2026", "Studio Paint 2026"], note: "\(several("Studio"))")
        add("the person's own app comes before a helper of the system", one("Notes") == "Notes Plus", note: one("Notes"))
        add("a helper of the system is still found by its name", one("Notes Agent") == "Notes Agent")
        add("a part of a word finds nothing", find("Pain", in: apps) == .none && find("", in: apps) == .none)
        add("names that share a word are offered when nothing fits", near("Quest Tiles Deluxe", in: apps) == ["Tile Quest", "Tile Quest Editor"],
            note: "\(near("Quest Tiles Deluxe", in: apps))")
        // The rows of "Select application", from what is open now.
        let open: [(pid: pid_t, name: String)] = [(11, "Atlas"), (12, "Board Game"), (13, ""), (14, "Notes")]
        let rows = OpenApps.rows(open: open, agent: 14, captured: 12)
        add("the agent's app is the first row and says so; the captured one says read again",
            rows.map(\.title) == ["Notes (the agent worked here)", "Atlas", "Board Game (read again)"], note: "\(rows.map(\.title))")
        let after = OpenApps.rows(open: [(11, "Atlas"), (15, "New Game")], agent: 14, captured: 12)
        add("an app that quit is no row, whoever worked in it; one that started is a row",
            after.map(\.title) == ["Atlas", "New Game"] && after.map(\.pid) == [11, 15], note: "\(after.map(\.title))")
        let both = OpenApps.rows(open: [(11, "Atlas"), (12, "Board Game")], agent: 12, captured: 12)
        add("one app can be both", both.first?.title == "Board Game (the agent worked here, read again)", note: "\(both.map(\.title))")
        return (passed, failed)
    }

    /// --check-apps: those checks alone, as JSON (debug builds).
    static func checkCLI() {
        let r = checks()
        // How many apps this Mac has in those places, and how long the walk takes (no names).
        let t0 = Date()
        let here = walk(roots())
        let out: [String: Any] = ["ok": r.failed.isEmpty, "passed": r.passed, "failed": r.failed,
                                  "installed_here": here.filter { !$0.system }.count, "system_here": here.filter(\.system).count,
                                  "walk_ms": Int(Date().timeIntervalSince(t0) * 1000)]
        if let data = try? JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys]),
           let text = String(data: data, encoding: .utf8) { print(text) }
        exit(r.failed.isEmpty ? 0 : 1)
    }
}

/// The rows of "Select application", from the apps that are open: which first, and what each is called.
enum OpenApps {
    /// *open*: the apps with windows of their own, in the order to show them (by name). The app an agent last
    /// worked in comes first and says so; the one the capture on show was read from says "read again". An app
    /// with no name is no row, and neither is the agent's or the captured app once it is not among the open.
    static func rows(open: [(pid: pid_t, name: String)], agent: pid_t?, captured: pid_t?) -> [(pid: pid_t, title: String)] {
        let named = open.filter { !$0.name.isEmpty }
        let ordered = named.filter { $0.pid == agent } + named.filter { $0.pid != agent }
        return ordered.map { app in
            var notes: [String] = []
            if app.pid == agent { notes.append("the agent worked here") }
            if app.pid == captured { notes.append("read again") }
            return (app.pid, app.name + (notes.isEmpty ? "" : " (" + notes.joined(separator: ", ") + ")"))
        }
    }
}
