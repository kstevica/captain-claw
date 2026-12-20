import AppKit
import Foundation
import Security
import SwiftUI

// Hands plan H8: shipping.
//
// An app that can work somebody's Mac owes them two plain answers: which
// version is this, and who made it. Both are read from the app itself — the
// version from its bundle, the maker from its code signature as macOS sees it
// — never from anything the app was told.
//
// Updates: the app asks nobody on the internet. Its Flight Deck says which
// version it hands out (in the socket's welcome, and when the app asks who it
// is); a newer one shows as a line in the menu and in Settings › About. The
// download is the deck's own (`/fd/clip/mac-app.zip` on the address the person
// connected to), opened in their browser. Nothing installs itself.

/// This copy of the app.
enum AppInfo {
    static var version: String {
        #if DEBUG
        // A check can have a development build say it is some version (checks/ship_check.py). Never in the app people get.
        if let v = ProcessInfo.processInfo.environment["CAPTAIN_FOR_MAC_VERSION_AS"], !v.isEmpty { return v }
        #endif
        return (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "dev"
    }
    static var build: String { (Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? "" }
    /// "0.2.0 (202612161200)", or "dev" for a binary that isn't in an app bundle.
    static var versionLine: String { build.isEmpty || version == "dev" ? version : "\(version) (\(build))" }
}

/// Who signed this copy, as macOS reads its signature.
struct AppSignature: Equatable {
    enum Kind: String { case developerID = "developer_id", other, adhoc, none }
    var kind: Kind
    /// "Developer ID Application: Name (TEAMID)" — the first certificate's name.
    var signer = ""
    var team = ""
    /// Apple checked this very build (a notarization ticket, stapled or online).
    var notarized = false
    /// The hardened runtime is on: no code other than the app's own can be loaded into it.
    var hardened = false

    static let current: AppSignature = read()

    /// One line a person can act on.
    var words: String {
        switch kind {
        case .developerID:
            return "Signed by \(signer.isEmpty ? "a Developer ID" : signer)" + (notarized ? ", and checked by Apple (notarized)." : ". Not notarized.")
        case .other:
            return "Signed by \(signer.isEmpty ? "an identity macOS doesn't name" : signer) — not a Developer ID."
        case .adhoc:
            return "Not signed by a named developer: a build made on a Mac, for that Mac. macOS asks for its permissions again after every new build."
        case .none:
            return "Not signed."
        }
    }

    /// What a newer build means for the permissions the person gave.
    var keepsPermissions: Bool { kind == .developerID }

    static func read() -> AppSignature {
        var me: SecCode?
        guard SecCodeCopySelf([], &me) == errSecSuccess, let me else { return AppSignature(kind: .none) }
        var code: SecStaticCode?
        guard SecCodeCopyStaticCode(me, [], &code) == errSecSuccess, let code else { return AppSignature(kind: .none) }
        var raw: CFDictionary?
        guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &raw) == errSecSuccess,
              let info = raw as? [String: Any] else { return AppSignature(kind: .none) }
        let flags = (info[kSecCodeInfoFlags as String] as? UInt32) ?? 0
        let adhoc = flags & 0x0002 != 0
        var out = AppSignature(kind: adhoc ? .adhoc : .other)
        out.hardened = flags & 0x10000 != 0
        guard info[kSecCodeInfoIdentifier as String] != nil else { return AppSignature(kind: .none) }
        if adhoc { return out }
        out.team = (info[kSecCodeInfoTeamIdentifier as String] as? String) ?? ""
        if let certs = info[kSecCodeInfoCertificates as String] as? [SecCertificate], let leaf = certs.first {
            out.signer = (SecCertificateCopySubjectSummary(leaf) as String?) ?? ""
        }
        // Apple's own words for "signed with a Developer ID" and "notarized" (the code requirement language).
        if meets(code, "anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists") {
            out.kind = .developerID
        }
        out.notarized = meets(code, "notarized")
        return out
    }

    private static func meets(_ code: SecStaticCode, _ text: String) -> Bool {
        var req: SecRequirement?
        guard SecRequirementCreateWithString(text as CFString, [], &req) == errSecSuccess, let req else { return false }
        return SecStaticCodeCheckValidity(code, [], req) == errSecSuccess
    }
}

/// What the deck said about the app it hands out, against this copy.
@MainActor
final class Updates: ObservableObject {
    /// The check's channel (`--hands-link`, a debug build) keeps nothing on this Mac.
    static let shared = Updates(defaults: CommandLine.arguments.contains("--hands-link") ? nil : .standard)

    enum State: String { case unknown = "", same, update, ahead }

    /// The version the deck hands out ("" = it didn't say, or hands out none).
    @Published private(set) var served = ""
    @Published private(set) var state: State = .unknown
    /// The deck's copy is notarized (its own word about its own file).
    @Published private(set) var servedNotarized = false
    @Published private(set) var canDownload = false
    /// The deck hands out a build of its own (not just a link to a release).
    @Published private(set) var servedOwn = false
    @Published private(set) var checkedAt: Date?
    @Published var checking = false

    /// The person said "later" for this version: the menu doesn't bring it up again (Settings still shows it).
    @Published var later: String {
        didSet { defaults?.set(later, forKey: "updateLater") }
    }

    private let defaults: UserDefaults?
    let mine: String

    init(defaults: UserDefaults? = .standard, mine: String = AppInfo.version) {
        self.defaults = defaults
        self.mine = mine
        later = defaults?.string(forKey: "updateLater") ?? ""
    }

    /// "0.5.0" → [0, 5]; nil for anything that isn't up to four dotted numbers (so "dev" is never older or newer).
    static func key(_ version: String) -> [Int]? {
        let parts = version.trimmingCharacters(in: .whitespaces).split(separator: ".", omittingEmptySubsequences: false)
        guard !parts.isEmpty, parts.count <= 4 else { return nil }
        var out: [Int] = []
        for p in parts {
            guard !p.isEmpty, p.count <= 6, p.allSatisfy(\.isNumber), let n = Int(p) else { return nil }
            out.append(n)
        }
        while out.count > 1, out.last == 0 { out.removeLast() }
        return out
    }

    /// How *mine* stands against *served* — worked out here, not taken from the deck's word.
    static func compare(mine: String, served: String) -> State {
        guard let a = key(mine), let b = key(served) else { return .unknown }
        if a == b { return .same }
        return a.lexicographicallyPrecedes(b) ? .update : .ahead
    }

    /// The deck's note (`welcome.app`, or `mac_app` of "who am I"). Only its version is taken as said.
    func heard(_ note: [String: Any]?) {
        let said = ((note?["version"] as? String) ?? "").trimmingCharacters(in: .whitespaces)
        served = Self.key(said) == nil ? "" : String(said.prefix(20))
        state = Self.compare(mine: mine, served: served)
        servedNotarized = (note?["notarized"] as? Bool) == true
        canDownload = (note?["download"] as? Bool) == true
        servedOwn = (note?["own"] as? Bool) == true
        checkedAt = Date()
    }

    /// Another deck, or none: what the last one said is not this one's word.
    func forget() {
        served = ""
        state = .unknown
        canDownload = false
        servedNotarized = false
        servedOwn = false
        checkedAt = nil
    }

    /// Newer than the deck's own build: the deck is the one behind. (Ahead of a release it only links to says nothing of the deck.)
    var deckBehind: Bool { state == .ahead && servedOwn }

    /// Worth a line in the menu: a newer version the person hasn't put off.
    var offer: Bool { state == .update && canDownload && later != served }

    /// The line for it.
    var line: String {
        switch state {
        case .update: return "Captain for Mac \(served) is ready — this one is \(mine)."
        case .ahead:
            return servedOwn
                ? "This Captain for Mac (\(mine)) is newer than your Flight Deck's copy (\(served)): some things may not work until Flight Deck is updated."
                : "This Captain for Mac (\(mine)) is newer than the one your Flight Deck links to (\(served))."
        case .same: return "This is the version your Flight Deck hands out."
        case .unknown:
            if mine == "dev" { return "A development build: it isn't compared with a released version." }
            return served.isEmpty ? "Your Flight Deck didn't say which version it hands out." : "Your Flight Deck hands out \(served)."
        }
    }

    /// The deck's own download, on the address the person connected to — never an address from a message.
    static func downloadURL(deck: String) -> URL? {
        let base = deck.trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: base), let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http",
              url.host?.isEmpty == false else { return nil }
        return URL(string: base + "/fd/clip/mac-app.zip")
    }
}

struct AboutTab: View {
    @EnvironmentObject var captain: Captain
    @EnvironmentObject var prefs: Prefs
    @ObservedObject var updates = Updates.shared
    private let signature = AppSignature.current

    var body: some View {
        Form {
            Section {
                LabeledContent("Version", value: AppInfo.versionLine)
                VStack(alignment: .leading, spacing: 4) {
                    Text(signature.words)
                    if signature.kind == .developerID, !signature.team.isEmpty {
                        Text("Team \(signature.team). You can check it yourself: in Terminal, codesign -dv --verbose=2 on the app shows the same name.")
                            .settingsFont(.note).foregroundStyle(.secondary)
                    }
                    if !signature.hardened, signature.kind != .none {
                        Text("The hardened runtime is off in this build.").settingsFont(.note).foregroundStyle(.orange)
                    }
                }
            } header: {
                SettingHeader("This copy")
            }
            Section {
                Text(updates.line)
                    .foregroundStyle(updates.state == .update || updates.deckBehind ? Color.orange : Color.primary)
                if updates.state == .update, updates.canDownload {
                    HStack {
                        Button("Download \(updates.served)") {
                            if let url = Updates.downloadURL(deck: prefs.deckBase) { NSWorkspace.shared.open(url) }
                        }
                        if updates.later != updates.served {
                            Button("Later") { updates.later = updates.served }
                        }
                    }
                    Text("It comes from your Flight Deck. Unzip it, quit Captain, put the new app in Applications in place of this one, and open it."
                         + (updates.servedNotarized ? "" : " That copy isn't notarized: if macOS won't open it, press Open Anyway in System Settings › Privacy & Security.")
                         + (signature.keepsPermissions ? "" : " macOS will ask for the permissions again."))
                        .settingsFont(.note).foregroundStyle(.secondary)
                }
                HStack {
                    Button(updates.checking ? "Checking…" : "Check now") { Task { await captain.checkForUpdate() } }
                        .disabled(updates.checking || !captain.connected)
                    if let at = updates.checkedAt {
                        Text("Checked \(at.formatted(date: .omitted, time: .shortened)).").settingsFont(.note).foregroundStyle(.secondary)
                    }
                }
            } header: {
                SettingHeader("Updates")
            } footer: {
                SettingNote(captain.connected
                     ? "Captain asks only your Flight Deck: when it starts, when it connects and a few times a day. Nothing installs itself."
                     : "Connect to your Flight Deck (Settings › Flight Deck) to see whether there is a newer version.")
            }
        }
        .formStyle(.grouped)
    }
}
