import AppKit
import Combine
import Foundation

/// The key that, held alone for a while, asks Captain.
enum HoldKey: String, CaseIterable, Identifiable {
    case fn, rightCommand, rightOption, rightShift, rightControl, off

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fn: return "fn / 🌐"
        case .rightCommand: return "Right ⌘"
        case .rightOption: return "Right ⌥"
        case .rightShift: return "Right ⇧"
        case .rightControl: return "Right ⌃"
        case .off: return "Off"
        }
    }

    /// The key's own code in a flagsChanged event.
    var keyCode: UInt16? {
        switch self {
        case .fn: return 63
        case .rightCommand: return 54
        case .rightOption: return 61
        case .rightShift: return 60
        case .rightControl: return 62
        case .off: return nil
        }
    }

    /// The modifier it sets (device independent).
    var flag: NSEvent.ModifierFlags {
        switch self {
        case .fn: return .function
        case .rightCommand: return .command
        case .rightOption: return .option
        case .rightShift: return .shift
        case .rightControl: return .control
        case .off: return []
        }
    }

    /// The device-dependent bit that tells the right-hand key from the left.
    var deviceBit: UInt? {
        switch self {
        case .rightCommand: return 0x10
        case .rightOption: return 0x40
        case .rightShift: return 0x04
        case .rightControl: return 0x2000
        default: return nil
        }
    }

    var short: String {
        switch self {
        case .fn: return "fn"
        case .rightCommand: return "right ⌘"
        case .rightOption: return "right ⌥"
        case .rightShift: return "right ⇧"
        case .rightControl: return "right ⌃"
        case .off: return ""
        }
    }
}

enum ScreenshotMode: String, CaseIterable, Identifiable {
    case off, window, screen
    var id: String { rawValue }
    var label: String {
        switch self {
        case .off: return "Off"
        case .window: return "The front window"
        case .screen: return "The whole screen"
        }
    }
}

enum VoiceMode: String, CaseIterable, Identifiable {
    case off, button, auto
    var id: String { rawValue }
    var label: String {
        switch self {
        case .off: return "Off"
        case .button: return "When I hold the key or click the mic"
        case .auto: return "Whenever Captain opens"
        }
    }

    /// Captain was opened (*held*: with the held key): does it listen at once?
    func listens(held: Bool) -> Bool { self == .auto || (self == .button && held) }
}

/// Who turns the person's speech into text.
enum HearWith: String, CaseIterable, Identifiable {
    case mac, deck
    var id: String { rawValue }
    var label: String {
        switch self {
        case .mac: return "This Mac (Apple)"
        case .deck: return "Soniox, through Flight Deck"
        }
    }
}

/// With Turbo on: does a picture of the window go into Jev's check of what was done?
enum TurboPictures: String, CaseIterable, Identifiable {
    case off, send, describe
    var id: String { rawValue }
    var label: String {
        switch self {
        case .off: return "Off"
        case .send: return "Send a picture of the window"
        case .describe: return "Describe it first"
        }
    }
}

/// Everything the person sets, kept in UserDefaults (the token is in the Keychain).
final class Prefs: ObservableObject {
    static let shared = Prefs()
    private let d = UserDefaults.standard

    @Published var deckURL: String { didSet { d.set(deckURL, forKey: "deckURL") } }
    @Published var agentSlug: String { didSet { d.set(agentSlug, forKey: "agentSlug") } }
    @Published var holdKey: HoldKey { didSet { d.set(holdKey.rawValue, forKey: "holdKey") } }
    @Published var holdSeconds: Double { didSet { d.set(holdSeconds, forKey: "holdSeconds") } }
    @Published var floatingButton: Bool { didSet { d.set(floatingButton, forKey: "floatingButton") } }
    @Published var includeScreenText: Bool { didSet { d.set(includeScreenText, forKey: "includeScreenText") } }
    @Published var includePointer: Bool { didSet { d.set(includePointer, forKey: "includePointer") } }
    @Published var copyFallback: Bool { didSet { d.set(copyFallback, forKey: "copyFallback") } }
    @Published var screenshotMode: ScreenshotMode { didSet { d.set(screenshotMode.rawValue, forKey: "screenshotMode") } }
    @Published var ocrFallback: Bool { didSet { d.set(ocrFallback, forKey: "ocrFallback") } }
    @Published var voiceMode: VoiceMode { didSet { d.set(voiceMode.rawValue, forKey: "voiceMode") } }
    @Published var voiceAutoSend: Bool { didSet { d.set(voiceAutoSend, forKey: "voiceAutoSend") } }
    @Published var hearWith: HearWith { didSet { d.set(hearWith.rawValue, forKey: "hearWith") } }
    @Published var voiceLocale: String { didSet { d.set(voiceLocale, forKey: "voiceLocale") } }
    @Published var onDeviceSpeech: Bool { didSet { d.set(onDeviceSpeech, forKey: "onDeviceSpeech") } }
    @Published var speakMode: SpeakMode { didSet { d.set(speakMode.rawValue, forKey: "speakMode") } }
    @Published var speakSteps: Bool { didSet { d.set(speakSteps, forKey: "speakSteps") } }
    @Published var speakWith: SpeakWith { didSet { d.set(speakWith.rawValue, forKey: "speakWith") } }
    @Published var speakVoice: String { didSet { d.set(speakVoice, forKey: "speakVoice") } }
    @Published var speakInterrupt: Bool { didSet { d.set(speakInterrupt, forKey: "speakInterrupt") } }
    @Published var textSize: Double { didSet { d.set(textSize, forKey: "textSize") } }
    /// How tall Captain's window is: the person's to set (they drag its lower edge), never changed by what is in it.
    @Published var panelHeight: Double { didSet { d.set(panelHeight, forKey: "panelHeight") } }
    @Published var turbo: Bool { didSet { d.set(turbo, forKey: "turbo") } }
    @Published var turboJev: Bool { didSet { d.set(turboJev, forKey: "turboJev") } }
    @Published var turboPictures: TurboPictures { didSet { d.set(turboPictures.rawValue, forKey: "turboPictures") } }
    /// Live view (LiveView.swift): pictures of the window an agent is working go to the deck as it works.
    @Published var liveView: Bool { didSet { d.set(liveView, forKey: "liveView") } }
    /// …one every so many seconds (0: the next as soon as the last was taken in)…
    @Published var liveEvery: Double { didSet { d.set(liveEvery, forKey: "liveEvery") } }
    /// …and the deck keeps this many descriptions.
    @Published var liveKeep: Int { didSet { d.set(liveKeep, forKey: "liveKeep") } }
    /// Going live (GoLive.swift): where the stream goes (its key is in the Keychain)…
    @Published var streamService: StreamService { didSet { d.set(streamService.rawValue, forKey: "streamService") } }
    /// …at which address, by service (empty: the service's usual one)…
    @Published var streamServers: [String: String] { didSet { d.set(streamServers, forKey: "streamServers") } }
    /// …how large and how fast its picture is…
    @Published var streamSize: String { didSet { d.set(streamSize, forKey: "streamSize") } }
    @Published var streamFps: Int { didSet { d.set(streamFps, forKey: "streamFps") } }
    @Published var streamKbps: Int { didSet { d.set(streamKbps, forKey: "streamKbps") } }
    /// …whether Captain's own window is drawn on it, and where…
    @Published var streamOverlay: Bool { didSet { d.set(streamOverlay, forKey: "streamOverlay") } }
    @Published var streamOverlayCorner: StageCorner { didSet { d.set(streamOverlayCorner.rawValue, forKey: "streamOverlayCorner") } }
    @Published var streamOverlayShare: Double { didSet { d.set(streamOverlayShare, forKey: "streamOverlayShare") } }
    /// …and which sounds are in it (the microphone has its own button, off when a stream begins).
    @Published var streamAppSound: Bool { didSet { d.set(streamAppSound, forKey: "streamAppSound") } }
    @Published var streamVoice: Bool { didSet { d.set(streamVoice, forKey: "streamVoice") } }

    private init() {
        d.register(defaults: [
            "deckURL": "http://localhost:25080",
            "agentSlug": "",
            "holdKey": HoldKey.fn.rawValue,
            "holdSeconds": 3.0,
            "floatingButton": false,
            "includeScreenText": true,
            "includePointer": true,
            "copyFallback": true,
            "screenshotMode": ScreenshotMode.off.rawValue,
            "ocrFallback": true,
            "voiceMode": VoiceMode.button.rawValue,
            "voiceAutoSend": false,
            "hearWith": HearWith.mac.rawValue,
            "voiceLocale": "",
            "onDeviceSpeech": false,
            "speakMode": SpeakMode.voice.rawValue,
            "speakSteps": true,
            "speakWith": SpeakWith.deck.rawValue,
            "speakVoice": "",
            "speakInterrupt": false,
            "textSize": 13.0,
            "panelHeight": PanelSize.usual,
            "turbo": false,
            "turboJev": true,
            "turboPictures": TurboPictures.off.rawValue,
            "liveView": false,
            "liveEvery": 1.0,
            "liveKeep": 10,
            "streamService": StreamService.twitch.rawValue,
            "streamSize": "1920x1080",
            "streamFps": 30,
            "streamKbps": 6000,
            "streamOverlay": true,
            "streamOverlayCorner": StageCorner.bottomRight.rawValue,
            "streamOverlayShare": 0.3,
            "streamAppSound": true,
            "streamVoice": true,
        ])
        deckURL = d.string(forKey: "deckURL") ?? "http://localhost:25080"
        agentSlug = d.string(forKey: "agentSlug") ?? ""
        holdKey = HoldKey(rawValue: d.string(forKey: "holdKey") ?? "") ?? .fn
        holdSeconds = min(5, max(0.5, d.double(forKey: "holdSeconds")))
        floatingButton = d.bool(forKey: "floatingButton")
        includeScreenText = d.bool(forKey: "includeScreenText")
        includePointer = d.bool(forKey: "includePointer")
        copyFallback = d.bool(forKey: "copyFallback")
        screenshotMode = ScreenshotMode(rawValue: d.string(forKey: "screenshotMode") ?? "") ?? .off
        ocrFallback = d.bool(forKey: "ocrFallback")
        voiceMode = VoiceMode(rawValue: d.string(forKey: "voiceMode") ?? "") ?? .button
        voiceAutoSend = d.bool(forKey: "voiceAutoSend")
        hearWith = HearWith(rawValue: d.string(forKey: "hearWith") ?? "") ?? .mac
        voiceLocale = d.string(forKey: "voiceLocale") ?? ""
        onDeviceSpeech = d.bool(forKey: "onDeviceSpeech")
        speakMode = SpeakMode(rawValue: d.string(forKey: "speakMode") ?? "") ?? .voice
        speakSteps = d.bool(forKey: "speakSteps")
        speakWith = SpeakWith(rawValue: d.string(forKey: "speakWith") ?? "") ?? .deck
        speakVoice = d.string(forKey: "speakVoice") ?? ""
        speakInterrupt = d.bool(forKey: "speakInterrupt")
        textSize = min(18, max(11, d.double(forKey: "textSize")))
        panelHeight = PanelSize.kept(d.double(forKey: "panelHeight"), room: .greatestFiniteMagnitude)
        turbo = d.bool(forKey: "turbo")
        turboJev = d.bool(forKey: "turboJev")
        turboPictures = TurboPictures(rawValue: d.string(forKey: "turboPictures") ?? "") ?? .off
        liveView = d.bool(forKey: "liveView")
        liveEvery = LiveView.paces.contains(d.double(forKey: "liveEvery")) ? d.double(forKey: "liveEvery") : 1.0
        liveKeep = LiveView.keeps.contains(d.integer(forKey: "liveKeep")) ? d.integer(forKey: "liveKeep") : 10
        streamService = StreamService(rawValue: d.string(forKey: "streamService") ?? "") ?? .twitch
        streamServers = (d.dictionary(forKey: "streamServers") as? [String: String]) ?? [:]
        streamSize = Stage.size(d.string(forKey: "streamSize") ?? "").id
        streamFps = Stage.rates.contains(d.integer(forKey: "streamFps")) ? d.integer(forKey: "streamFps") : 30
        streamKbps = Stage.kbps.contains(d.integer(forKey: "streamKbps")) ? d.integer(forKey: "streamKbps") : 6000
        streamOverlay = d.bool(forKey: "streamOverlay")
        streamOverlayCorner = StageCorner(rawValue: d.string(forKey: "streamOverlayCorner") ?? "") ?? .bottomRight
        streamOverlayShare = Stage.shares.contains(d.double(forKey: "streamOverlayShare")) ? d.double(forKey: "streamOverlayShare") : 0.3
        streamAppSound = d.bool(forKey: "streamAppSound")
        streamVoice = d.bool(forKey: "streamVoice")
    }

    /// What a request says about Turbo (nil: not asked for). A request in words, to an agent that may work this
    /// Mac, is then done the quick way by Flight Deck; one that isn't a quick job goes to the agent as before.
    /// A picture is only ever asked for together with Jev's check: nothing else would look at it.
    func turboMeta(hands: Bool) -> [String: Any]? {
        Self.turboMeta(on: turbo, jev: turboJev, pictures: turboPictures, hands: hands)
    }

    static func turboMeta(on: Bool, jev: Bool, pictures: TurboPictures, hands: Bool) -> [String: Any]? {
        guard on, hands else { return nil }
        return ["jev": jev, "pictures": (jev ? pictures : .off).rawValue]
    }

    /// Where the chosen service takes a stream in: the address the person gave for it, else its usual one.
    var streamAddress: String {
        let own = (streamServers[streamService.rawValue] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return own.isEmpty ? (streamService.server ?? "") : own
    }

    /// The deck's address without a trailing slash ("" when it isn't one).
    var deckBase: String {
        var s = deckURL.trimmingCharacters(in: .whitespacesAndNewlines)
        if !s.isEmpty && !s.contains("://") { s = "http://" + s }
        while s.hasSuffix("/") { s.removeLast() }
        guard let u = URL(string: s), u.host != nil else { return "" }
        return s
    }
}

/// The deck's token, one per deck address.
enum Keychain {
    static let service = "Captain for Mac"

    static func token(for deck: String) -> String? {
        let q: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: deck,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func setToken(_ token: String, for deck: String) {
        removeToken(for: deck)
        let q: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: deck,
            kSecAttrLabel as String: "Captain for Mac — \(deck)",
            kSecValueData as String: Data(token.utf8),
        ]
        SecItemAdd(q as CFDictionary, nil)
    }

    static func removeToken(for deck: String) {
        let q: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: deck,
        ]
        SecItemDelete(q as CFDictionary)
    }
}
