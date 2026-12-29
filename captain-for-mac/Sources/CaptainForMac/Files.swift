import AppKit
import Foundation

// Files between this Mac and an agent, both ways.
//
//   put_file   a file of the agent's arrives and is saved in one folder the person chose
//              (~/Downloads/Captain unless they pick another). Never anywhere else, never over
//              a file that is there, and marked as downloaded, so the system checks it when opened.
//   get_file   the agent gets a copy of a file on this Mac. What is in that folder it takes
//              without a question; for a file anywhere else the person is asked —
//              also when the other questions are switched off: a copy that left can't be
//              taken back. They can say yes for longer, for that one folder (`longer`).
//
// Keys, sign-ins, what apps keep in the Library and system files are never passed
// (NeverList.file). The file travels inside the request and its answer, so there
// is a size it can't be over.

extension HandsStore {
    static let usualFilesFolder = "~/Downloads/Captain"

    var filesURL: URL {
        let said = filesFolder.trimmingCharacters(in: .whitespaces)
        return URL(fileURLWithPath: ((said.isEmpty ? Self.usualFilesFolder : said) as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL
    }

    /// Why *url* can't be the folder agents pass files through (nil: it can). What is in that folder is an
    /// agent's for the taking, so it is never the home folder, anything above it, or a place files are never passed from.
    static func badFilesFolder(_ url: URL) -> String? {
        let real = url.resolvingSymlinksInPath().standardizedFileURL
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().standardizedFileURL
        if real.path == home.path || home.path.hasPrefix(real.path == "/" ? "/" : real.path + "/") {
            return "Your home folder as a whole can't be it: choose a folder inside it."
        }
        if NeverList.file(real.appendingPathComponent("a file.txt")) != nil {
            return "That folder holds what is never passed to an agent."
        }
        return nil
    }
}

extension HandsSession {
    /// A file rides inside one message of the link.
    static let maxFileBytes = 8 * 1024 * 1024

    private static func size(_ n: Int) -> String { ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file) }
    private static func shown(_ url: URL) -> String { (url.path as NSString).abbreviatingWithTildeInPath }

    private static func inside(_ url: URL, _ folder: URL) -> Bool {
        let a = url.resolvingSymlinksInPath().standardizedFileURL.path
        let b = folder.resolvingSymlinksInPath().standardizedFileURL.path
        return a == b || a.hasPrefix(b + "/")
    }

    private func filesOn() throws -> URL {
        guard gate.store.files else {
            throw Fail("switched_off", "Passing files is switched off on this Mac (Captain for Mac › Settings › Hands). Only the person turns it on.")
        }
        if gate.inBatch { throw Fail("bad_request", "A file is passed on its own, not inside a batch.") }
        let folder = gate.store.filesURL
        if let why = HandsStore.badFilesFolder(folder) {
            throw Fail("switched_off", "The folder for files on this Mac has to be chosen again (Captain for Mac › Settings › Hands). \(why)")
        }
        return folder
    }

    /// A name for a file saved here: the last part only, nothing hidden, nothing a path could be made of.
    static func safeName(_ raw: String) -> String {
        var name = (raw.replacingOccurrences(of: "\\", with: "/") as NSString).lastPathComponent
        name = String(name.unicodeScalars.filter { $0.value >= 32 && $0.value != 127 && $0 != ":" && $0 != "/" }.map(Character.init))
        name = name.trimmingCharacters(in: .whitespaces)
        while name.hasPrefix(".") { name.removeFirst() }
        if name.isEmpty { return "file" }
        let ext = (name as NSString).pathExtension
        let stem = (name as NSString).deletingPathExtension
        if stem.count > 150 { name = String(stem.prefix(150)) + (ext.isEmpty ? "" : "." + ext.prefix(20)) }
        return name
    }

    /// *name* in *folder*, or "name 2", "name 3"…: nothing that is there is ever written over.
    static func unused(_ name: String, in folder: URL) -> URL {
        let ext = (name as NSString).pathExtension
        let stem = (name as NSString).deletingPathExtension
        var url = folder.appendingPathComponent(name)
        var n = 2
        while FileManager.default.fileExists(atPath: url.path), n < 10_000 {
            url = folder.appendingPathComponent("\(stem) \(n)" + (ext.isEmpty ? "" : "." + ext))
            n += 1
        }
        return url
    }

    private func listing(_ folder: URL) -> String {
        let keys: [URLResourceKey] = [.fileSizeKey, .isDirectoryKey, .contentModificationDateKey]
        let all = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles])) ?? []
        let rows = all.compactMap { url -> (String, Date)? in
            let v = try? url.resourceValues(forKeys: Set(keys))
            let when = v?.contentModificationDate ?? .distantPast
            if v?.isDirectory == true { return ("\(url.lastPathComponent)/  (a folder)", when) }
            return ("\(url.lastPathComponent)  (\(Self.size(v?.fileSize ?? 0)))", when)
        }.sorted { $0.1 > $1.1 }
        if rows.isEmpty { return "\(Self.shown(folder)) is empty." }
        let cap = 100
        return "\(Self.shown(folder)) holds \(rows.count) " + (rows.count == 1 ? "thing" : "things") + ", newest first"
            + (rows.count > cap ? " (the first \(cap)):" : ":") + "\n" + rows.prefix(cap).map(\.0).joined(separator: "\n")
    }

    // ── get_file: a copy for the agent ──

    func getFile(_ req: [String: Any]) async throws -> [String: Any] {
        let folder = try filesOn()
        let raw = ((req["path"] as? String) ?? "").trimmingCharacters(in: .whitespaces)
        // No path: what is in the folder.
        if raw.isEmpty {
            return ["say": FileManager.default.fileExists(atPath: folder.path) ? listing(folder) : "\(Self.shown(folder)) is empty.", "way": "none"]
        }
        let url = (raw.hasPrefix("/") || raw.hasPrefix("~"))
            ? URL(fileURLWithPath: (raw as NSString).expandingTildeInPath).standardizedFileURL
            : folder.appendingPathComponent(raw).standardizedFileURL
        if let why = NeverList.file(url) { throw Fail("never", why) }
        let free = Self.inside(url, folder)
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
            throw Fail("not_found", "There is no “\(raw)” on this Mac." + (free ? " get_file with no path lists what the Captain folder holds." : ""))
        }
        if isDir.boolValue {
            guard free else { throw Fail("bad_request", "“\(url.lastPathComponent)” is a folder: name one file in it.") }
            return ["say": listing(url), "way": "none"]
        }
        let name = url.lastPathComponent
        let bytes = ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber)?.intValue ?? 0
        guard bytes <= Self.maxFileBytes else {
            throw Fail("too_big", "“\(name)” is \(Self.size(bytes)); a file passed to an agent can be \(Self.size(Self.maxFileBytes)) at most.")
        }
        let place = Self.shown(url.deletingLastPathComponent())
        if !free {
            // A copy that left can't be taken back: asked whatever else is switched off, until the person allows it for longer.
            try await gate.yes("take a copy of “\(name)” (\(Self.size(bytes)))", why: "the copy leaves this Mac", in: place, always: true,
                               longer: Self.longer(url, place))
            if let why = NeverList.file(url) { throw Fail("never", why) }        // the person took their time: still the same file?
        }
        guard let data = try? Data(contentsOf: url), data.count <= Self.maxFileBytes else {
            throw Fail("cant", "“\(name)” couldn't be read.")
        }
        return ["say": "A copy of “\(name)” (\(Self.size(data.count))) from \(place).", "file": data.base64EncodedString(), "file_name": name,
                "way": "file", "log": "Gave it a copy of “\(name)” (\(Self.size(data.count))) from \(place)."]
    }

    /// What a longer yes to a copy covers: the files of that one folder. Not a hidden file (settings and histories
    /// that nobody has in mind when they say "always" for a folder), nor a link to a file somewhere else: those are
    /// asked for each time.
    static func longer(_ url: URL, _ place: String) -> HandsGate.Longer? {
        let folder = url.deletingLastPathComponent().resolvingSymlinksInPath().standardizedFileURL.path
        let real = url.resolvingSymlinksInPath().standardizedFileURL
        let hidden = (try? url.resourceValues(forKeys: [.isHiddenKey]))?.isHidden ?? true
        guard real.deletingLastPathComponent().path == folder, !hidden, !url.lastPathComponent.hasPrefix(".") else { return nil }
        return .init(key: HandsGate.copyKey(folder), covers: "copies of files in \(place) (not hidden ones, nor those in folders inside it)",
                     words: "Take copies of files in this folder")
    }

    // ── put_file: a file of the agent's, saved here ──

    func putFile(_ req: [String: Any]) throws -> [String: Any] {
        let folder = try filesOn()
        guard let b64 = req["_file"] as? String, !b64.isEmpty, let data = Data(base64Encoded: b64) else {
            throw Fail("bad_request", "No file came with the request.")
        }
        guard data.count <= Self.maxFileBytes else {
            throw Fail("too_big", "That file is \(Self.size(data.count)); a file passed to this Mac can be \(Self.size(Self.maxFileBytes)) at most.")
        }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        } catch {
            throw Fail("cant", "The folder for files on this Mac (\(Self.shown(folder))) couldn't be made.")
        }
        if let left = (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage,
           left < 1_000_000_000 {
            throw Fail("cant", "This Mac's disk is nearly full; the file wasn't saved.")
        }
        var url = Self.unused(Self.safeName((req["name"] as? String) ?? ""), in: folder)
        do {
            try data.write(to: url, options: [.withoutOverwriting])
            try? FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: url.path)   // never one that runs by itself
        } catch {
            throw Fail("cant", "The file couldn't be saved in \(Self.shown(folder)).")
        }
        // As a download: the system checks it before it is opened the first time.
        var mark = URLResourceValues()
        mark.quarantineProperties = [kLSQuarantineAgentNameKey as String: "Captain for Mac",
                                     kLSQuarantineTypeKey as String: kLSQuarantineTypeOtherDownload as String]
        try? url.setResourceValues(mark)
        let name = url.lastPathComponent
        return ["say": "Saved “\(name)” (\(Self.size(data.count))) on the Mac: \(Self.shown(url)). open with that path shows it to the person; drop with that path puts it into an app.",
                "path": url.path, "way": "file", "log": "Saved “\(name)” (\(Self.size(data.count))) from it in \(Self.shown(folder))."]
    }
}
