import AppKit
import AVFoundation
import Combine
import ScreenCaptureKit

// Going live: Captain sends the window an agent is working (or the app picked in Captain's window) to a
// streaming service as a live stream, so people can watch an agent work or play.
//
//   picture: that one window, fitted into the size the person chose, its shape kept (Stage.swift), with
//            Captain's own window on top in a corner when they want it. Nothing else on the screen.
//   sound:   what that app plays and what Captain says for the agent; the person's microphone only while
//            its own button is on (StageSound.swift). Every stream begins with the microphone off.
//   way out: RTMP or RTMPS to the address and stream key the person gave (Rtmp.swift). The key is kept
//            in the Keychain and goes to that service only.
//
// macOS loads a virtual camera or microphone only from an app signed with a paid developer certificate,
// so Captain doesn't pretend to be one: it sends the stream itself.

enum StreamService: String, CaseIterable, Identifiable {
    case twitch, youtube, facebook, custom
    var id: String { rawValue }

    var label: String {
        switch self {
        case .twitch: return "Twitch"
        case .youtube: return "YouTube"
        case .facebook: return "Facebook"
        case .custom: return "Another service"
        }
    }

    /// Where the service usually takes streams in (nil: the person gives the address). The person can put
    /// another in its place: services have regional addresses too, and show theirs beside the stream key.
    var server: String? {
        switch self {
        case .twitch: return "rtmps://live.twitch.tv/app"
        case .youtube: return "rtmps://a.rtmps.youtube.com/live2"
        case .facebook: return "rtmps://live-api-s.facebook.com:443/rtmp/"
        case .custom: return nil
        }
    }

    var keyHelp: String {
        switch self {
        case .twitch: return "Twitch → Creator Dashboard → Settings → Stream → Primary Stream key."
        case .youtube: return "YouTube Studio → Go live → Stream → Stream key."
        case .facebook: return "Facebook → Live video → Streaming software → Stream key. Choose “Go live” there too: Facebook shows the stream only once you do."
        case .custom: return "The service's stream settings give an address (rtmp:// or rtmps://) and a stream key."
        }
    }

    /// Under this name the key is kept in the Keychain.
    var keyAccount: String { "stream key · \(rawValue)" }
}

/// Everything between the screen and the service, off the main thread.
final class StagePipe {
    static let audioKbps = 160

    let composer: StageComposer
    let mixer = StageMixer()
    private(set) lazy var capture = StageCapture(
        onFrame: { [weak self] buffer, content in self?.composer.setWindow(buffer, content: content) },
        onSound: { [weak self] samples in self?.mixer.push(.app, samples) },
        onGone: { [weak self] in self?.composer.setWindow(nil) })
    private let video: H264Encoder
    private let sound: AACEncoder
    private let rtmp: RTMPConnection
    private let size: Stage.Size
    private let fps: Int
    private let kbps: Int
    private let clock = DispatchQueue(label: "captain.stage.clock", qos: .userInteractive)
    private var pictures: DispatchSourceTimer?
    private var packets: DispatchSourceTimer?
    private var began = DispatchTime.now()
    private var mixed = 0
    private var sentPackets = 0
    private var config: Data?
    private var begun = false
    private var wantKey = false
    private var over = false
    private let lock = NSLock()
    private var _dropped = 0
    private var _made = 0

    /// The service took the stream.
    var onLive: (() -> Void)?
    /// It is over, and why.
    var onEnd: ((String) -> Void)?

    init?(target: StreamTarget, size: Stage.Size, fps: Int, kbps: Int, trustLocal: Bool = false) {
        guard let v = H264Encoder(width: size.width, height: size.height, fps: fps, kbps: kbps), let a = AACEncoder(kbps: Self.audioKbps) else { return nil }
        composer = StageComposer(size: size)
        video = v
        sound = a
        rtmp = RTMPConnection(target: target, trustLocal: trustLocal)
        self.size = size
        self.fps = fps
        self.kbps = kbps
    }

    /// Pictures the line was too slow for.
    var dropped: Int { lock.lock(); defer { lock.unlock() }; return _dropped }
    /// Pictures sent.
    var made: Int { lock.lock(); defer { lock.unlock() }; return _made }
    var sentBytes: Int { rtmp.sent }

    func start() {
        video.onFrame = { [weak self] frame in self?.out(frame) }
        rtmp.onLive = { [weak self] in
            guard let self else { return }
            self.clock.async { self.begin() }
            self.onLive?()
        }
        rtmp.onEnd = { [weak self] why in
            guard let self else { return }
            self.clock.async {
                guard !self.over else { return }
                self.halt()
                self.onEnd?(why)
            }
        }
        rtmp.start()
    }

    func stop() async {
        await capture.stop()
        clock.sync {
            guard !over else { return }
            halt()
        }
        video.finish()
        rtmp.close()
    }

    private func halt() {
        over = true
        pictures?.cancel()
        packets?.cancel()
        pictures = nil
        packets = nil
    }

    private var ms: UInt32 { UInt32(truncatingIfNeeded: (DispatchTime.now().uptimeNanoseconds - began.uptimeNanoseconds) / 1_000_000) }

    private func begin() {
        guard !over, pictures == nil else { return }
        began = .now()
        rtmp.meta(FLV.meta(width: size.width, height: size.height, fps: fps, videoKbps: kbps, audioKbps: Self.audioKbps))
        rtmp.audio(FLV.aacConfig(rate: Int(StageMixer.rate), channels: 2), ms: 0)
        let p = DispatchSource.makeTimerSource(flags: .strict, queue: clock)
        p.schedule(deadline: .now(), repeating: 1.0 / Double(fps), leeway: .milliseconds(2))
        p.setEventHandler { [weak self] in self?.picture() }
        pictures = p
        p.resume()
        let a = DispatchSource.makeTimerSource(queue: clock)
        a.schedule(deadline: .now(), repeating: .milliseconds(10), leeway: .milliseconds(2))
        a.setEventHandler { [weak self] in self?.packet() }
        packets = a
        a.resume()
    }

    /// The next picture of the stream. A line too slow to carry them gets fewer, then a fresh start.
    private func picture() {
        let behind = rtmp.pending
        if behind > (kbps + Self.audioKbps) * 1000 / 8 * 3 {
            lock.lock(); _dropped += 1; lock.unlock()
            wantKey = true
            return
        }
        guard let pic = composer.compose() else { return }
        video.encode(pic, ms: ms, key: wantKey)
        wantKey = false
    }

    private func out(_ frame: H264Encoder.Frame) {
        if frame.key, let sps = frame.sps, let pps = frame.pps, let c = FLV.avcConfig(sps: sps, pps: pps), c != config {
            config = c
            rtmp.video(c, ms: frame.ms)
        }
        guard config != nil, begun || frame.key else { return }
        begun = true
        rtmp.video(FLV.video(frame.units, key: frame.key), ms: frame.ms)
        lock.lock(); _made += 1; lock.unlock()
    }

    /// Sound goes out at its own even pace: as many packets as the time that has passed holds.
    private func packet() {
        let due = Int(Double(ms) / 1000 * StageMixer.rate / Double(StageMixer.packet))
        if due - mixed > 100 { mixed = due - 1 }            // the Mac slept: no catching up on what nobody heard
        while mixed < due {
            mixed += 1
            for p in sound.encode(mixer.pull(StageMixer.packet)) {
                rtmp.audio(FLV.audio(p), ms: UInt32(truncatingIfNeeded: sentPackets * StageMixer.packet * 1000 / Int(StageMixer.rate)))
                sentPackets += 1
            }
        }
    }
}

@MainActor
final class GoLive: ObservableObject {
    static let shared = GoLive()

    enum State: Equatable { case off, starting, live, ending }

    struct Target: Equatable {
        var pid: pid_t
        var frame: CGRect?
        var name: String
    }

    @Published private(set) var state = State.off
    /// Why it didn't start, or why it ended by itself.
    @Published private(set) var problem: String?
    @Published private(set) var micOn = false
    /// How it stands, for the panel's line.
    @Published private(set) var status = ""

    /// The window an agent is working now…
    var working: () -> Target? = { nil }
    /// …and the app Captain's window is about, with when the person chose it.
    var picked: () -> (Target, Date)? = { nil }
    private var choice = Choice()

    struct Choice {
        var last: Target?
        var pickedAt = Date.distantPast
    }

    /// Which window a stream shows. The one an agent is working, and it stays on that one between the agent's
    /// steps; the app in Captain's window when the person has chosen it since. Never anything else: a stream
    /// doesn't follow the person to another app by itself.
    nonisolated static func choose(working: Target?, picked: (Target, Date)?, _ c: inout Choice) -> Target? {
        if let picked, picked.1 > c.pickedAt {
            c.pickedAt = picked.1
            c.last = picked.0
        }
        if let working { c.last = working }
        return c.last
    }
    /// Captain's own window (its number; 0 while it is hidden).
    var panelNumber: () -> Int = { 0 }

    private var pipe: StagePipe?
    private var mic: StageMic?
    private var loops: [Task<Void, Never>] = []
    private var content: SCShareableContent?
    private var since = Date()
    private var showing = ""
    private var lastBytes = 0
    private var rate = 0.0
    private var bag: Set<AnyCancellable> = []
    /// The mixer of the stream that is on, for sound that comes from other threads.
    private nonisolated(unsafe) static var mixerNow: StageMixer?
    private nonisolated(unsafe) static var voiceInStream = true
    private nonisolated static let mixerLock = NSLock()

    private init() {
        let prefs = Prefs.shared
        prefs.$streamVoice.sink { on in
            Self.mixerLock.lock(); Self.voiceInStream = on; Self.mixerLock.unlock()
        }.store(in: &bag)
        prefs.$streamAppSound.dropFirst().sink { [weak self] on in self?.pipe?.mixer.setGain(on ? 1 : 0, for: .app) }.store(in: &bag)
        prefs.$streamOverlayCorner.dropFirst().sink { [weak self] c in self?.pipe?.composer.corner = c }.store(in: &bag)
        prefs.$streamOverlayShare.dropFirst().sink { [weak self] s in self?.pipe?.composer.share = s }.store(in: &bag)
    }

    var live: Bool { state == .live }

    /// The address and key as they are set: what a stream would go to. nil with what is missing, in words.
    static func destination(_ prefs: Prefs = .shared) -> (target: StreamTarget?, missing: String?) {
        let service = prefs.streamService
        let key = Keychain.token(for: service.keyAccount) ?? ""
        let server = prefs.streamAddress
        if server.isEmpty { return (nil, "Add the stream's address in Settings → Go live.") }
        guard let t = StreamTarget.parse(server: server, key: key) else {
            return (nil, key.isEmpty ? "Add your \(service.label) stream key in Settings → Go live."
                : "That address isn't one a stream can go to: it begins with rtmp:// or rtmps://.")
        }
        return (t, nil)
    }

    /// Start it, or say (false) that where it goes has to be set first.
    func begin() -> Bool {
        guard Self.destination().target != nil else { return false }
        start()
        return true
    }

    /// The line about a stream that ended is put away.
    func forget() { problem = nil }

    func toggle() {
        switch state {
        case .off: start()
        case .live, .starting: stop()
        case .ending: break
        }
    }

    func start() {
        guard state == .off else { return }
        problem = nil
        let prefs = Prefs.shared
        guard ScreenImage.allowed else {
            problem = "Captain may not record the screen yet: allow it in Settings → Permissions."
            return
        }
        let (dest, missing) = Self.destination(prefs)
        guard let dest else {
            problem = missing
            return
        }
        guard let p = StagePipe(target: dest, size: Stage.size(prefs.streamSize), fps: prefs.streamFps, kbps: prefs.streamKbps) else {
            problem = "This Mac couldn't start its video encoder."
            return
        }
        run(p, host: dest.host)
    }

    /// *p* is started and followed (a check hands in one of its own).
    func run(_ p: StagePipe, host: String) {
        let prefs = Prefs.shared
        p.composer.corner = prefs.streamOverlayCorner
        p.composer.share = prefs.streamOverlayShare
        p.mixer.setGain(prefs.streamAppSound ? 1 : 0, for: .app)
        p.onLive = { [weak self] in DispatchQueue.main.async { MainActor.assumeIsolated { self?.wentLive(p) } } }
        p.onEnd = { [weak self] why in DispatchQueue.main.async { MainActor.assumeIsolated { self?.ended(p, why) } } }
        pipe = p
        state = .starting
        status = "Connecting to \(host)…"
        p.start()
    }

    func stop() {
        guard state == .live || state == .starting, let p = pipe else { return }
        state = .ending
        status = "Ending the stream…"
        tidy()
        Task {
            await p.stop()
            if self.pipe === p { self.pipe = nil }
            self.state = .off
            self.status = ""
        }
    }

    /// The person's microphone into the stream, or out of it. Only while a stream is on.
    func toggleMic() {
        guard state == .live, let p = pipe else { return }
        if let m = mic {
            m.stop()
            mic = nil
            micOn = false
            p.mixer.clear(.mic)
            return
        }
        let open = { [weak self] in
            guard let self, self.state == .live, self.pipe === p, self.mic == nil else { return }
            let m = StageMic { [weak p] samples in p?.mixer.push(.mic, samples) }
            if m.start() {
                self.mic = m
                self.micOn = true
            } else {
                self.problem = "Captain couldn't open the microphone: allow it in System Settings → Privacy & Security → Microphone."
            }
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            open()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { ok in DispatchQueue.main.async { MainActor.assumeIsolated { if ok { open() } } } }
        default:
            problem = "Captain may not use the microphone: allow it in System Settings → Privacy & Security → Microphone."
        }
    }

    // ── what Captain says, from wherever it is played ──

    /// A piece of the voice as the deck sends it (16-bit, one channel).
    nonisolated static func voice(int16 data: Data, rate: Double) {
        mixerLock.lock()
        let m = voiceInStream ? mixerNow : nil
        mixerLock.unlock()
        m?.push(.voice, PCM.stereo48k(int16: data, rate: rate))
    }

    nonisolated static func voice(_ buffer: AVAudioPCMBuffer) {
        mixerLock.lock()
        let m = voiceInStream ? mixerNow : nil
        mixerLock.unlock()
        if let m, let samples = PCM.stereo48k(buffer) { m.push(.voice, samples) }
    }

    /// The line was cut off: what of it was still waiting isn't said in the stream either.
    nonisolated static func voiceCut() {
        mixerLock.lock()
        let m = mixerNow
        mixerLock.unlock()
        m?.clear(.voice)
    }

    nonisolated static var streaming: Bool {
        mixerLock.lock(); defer { mixerLock.unlock() }
        return mixerNow != nil && voiceInStream
    }

    // ── while it is on ──

    private func wentLive(_ p: StagePipe) {
        guard pipe === p, state == .starting else { return }
        state = .live
        since = Date()
        lastBytes = 0
        rate = 0
        showing = ""
        choice = Choice()
        Self.mixerLock.lock(); Self.mixerNow = p.mixer; Self.mixerLock.unlock()
        loops = [
            Task { [weak self] in
                while !Task.isCancelled, let self, self.pipe === p, self.state == .live {
                    await self.follow(p)
                    self.tell(p)
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                }
            },
            Task { [weak self] in
                while !Task.isCancelled, let self, self.pipe === p, self.state == .live {
                    await self.overlay(p)
                    try? await Task.sleep(nanoseconds: 300_000_000)
                }
            },
        ]
    }

    private func ended(_ p: StagePipe, _ why: String) {
        guard pipe === p, state != .ending else { return }
        tidy()
        problem = why
        state = .ending
        Task {
            await p.stop()
            if self.pipe === p { self.pipe = nil }
            self.state = .off
            self.status = ""
        }
    }

    private func tidy() {
        loops.forEach { $0.cancel() }
        loops = []
        mic?.stop()
        mic = nil
        micOn = false
        content = nil
        Self.mixerLock.lock(); Self.mixerNow = nil; Self.mixerLock.unlock()
    }

    /// Which window is shown follows the agent (or the app in hand): looked at again every second.
    private func follow(_ p: StagePipe) async {
        let prefs = Prefs.shared
        content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard pipe === p, state == .live else { return }
        guard let want = Self.choose(working: working(), picked: picked(), &choice), let content,
              let window = StageCapture.find(pid: want.pid, frame: want.frame, in: content) else {
            if p.capture.running { await p.capture.stop() }
            p.composer.setWindow(nil)
            showing = ""
            return
        }
        let most = CGFloat(max(p.composer.size.width, p.composer.size.height))
        do {
            try await p.capture.aim(at: window, fps: prefs.streamFps, most: most, sound: true)
            showing = want.name
        } catch {
            p.composer.setWindow(nil)
            showing = ""
        }
    }

    private func overlay(_ p: StagePipe) async {
        let number = Prefs.shared.streamOverlay ? panelNumber() : 0
        guard number > 0, let content else {
            p.composer.setOverlay(nil)
            return
        }
        let image = await StagePanel.picture(of: number, in: content)
        guard pipe === p else { return }
        p.composer.setOverlay(image)
    }

    private func tell(_ p: StagePipe) {
        let bytes = p.sentBytes
        let now = Double(bytes - lastBytes) * 8 / 1_000_000
        lastBytes = bytes
        rate = rate == 0 ? now : rate * 0.6 + now * 0.4
        status = Self.words(seconds: Date().timeIntervalSince(since), mbit: rate, dropped: p.dropped, showing: showing)
    }

    nonisolated static func words(seconds: Double, mbit: Double, dropped: Int, showing: String) -> String {
        let s = max(0, Int(seconds))
        let clock = s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60) : String(format: "%d:%02d", s / 60, s % 60)
        var out = "Live \(clock) · \(String(format: "%.1f", mbit)) Mbit/s"
        if dropped > 0 { out += " · \(dropped) picture\(dropped == 1 ? "" : "s") dropped (slow line)" }
        out += showing.isEmpty ? " · no window to show" : " · showing \(showing)"
        return out
    }

    nonisolated static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        add("go live: the panel's line says how long, how fast and which app",
            words(seconds: 75, mbit: 5.83, dropped: 0, showing: "Board") == "Live 1:15 · 5.8 Mbit/s · showing Board")
        add("…a slow line and a missing window are said",
            words(seconds: 3725, mbit: 0.4, dropped: 3, showing: "") == "Live 1:02:05 · 0.4 Mbit/s · 3 pictures dropped (slow line) · no window to show")
        let game = Target(pid: 10, frame: CGRect(x: 0, y: 0, width: 800, height: 600), name: "Board")
        let notes = Target(pid: 20, frame: nil, name: "Notes")
        let t0 = Date(timeIntervalSince1970: 1000)
        var c = Choice()
        add("…with nothing chosen there is no window to show", choose(working: nil, picked: nil, &c) == nil)
        add("…the app Captain's window is about is shown", choose(working: nil, picked: (notes, t0), &c) == notes)
        add("…the window an agent works takes its place", choose(working: game, picked: (notes, t0), &c) == game)
        add("…and stays between the agent's steps, though Captain's window is still about the other app",
            choose(working: nil, picked: (notes, t0), &c) == game && choose(working: nil, picked: nil, &c) == game)
        add("…until the person chooses an app in Captain's window again",
            choose(working: nil, picked: (notes, t0.addingTimeInterval(60)), &c) == notes)

        // What Captain says reaches a stream that is on, and a line cut off is cut there too.
        let m = StageMixer()
        mixerLock.lock(); let before = mixerNow; mixerNow = m; mixerLock.unlock()
        voice(int16: Data(count: 4800 * 2), rate: 24_000)
        let waiting = m.waiting(.voice)
        voiceCut()
        let after = m.waiting(.voice)
        mixerLock.lock(); mixerNow = before; mixerLock.unlock()
        add("…Captain's voice goes into a stream that is on, and a line cut off is cut there too", abs(waiting - 0.2) < 0.001 && after == 0 && before == nil,
            note: "\(waiting) s")
        voice(int16: Data(count: 960), rate: 48_000)
        add("…and with no stream on it goes nowhere", m.waiting(.voice) == 0)
        add("…the services' own addresses are ones a stream can go to",
            StreamService.allCases.compactMap(\.server).allSatisfy { StreamTarget.parse(server: $0, key: "k")?.tls == true })
        let fb = StreamService.facebook.server.flatMap { StreamTarget.parse(server: $0, key: "FB-1-0-Ab") }
        add("…an address that names its port and ends in a slash is read whole, the key apart",
            fb?.host == "live-api-s.facebook.com" && fb?.port == 443 && fb?.app == "rtmp" && fb?.key == "FB-1-0-Ab"
                && fb?.address == "rtmps://live-api-s.facebook.com:443/rtmp", note: "\(String(describing: fb))")
        add("…and every service keeps its key under a name of its own",
            Set(StreamService.allCases.map(\.keyAccount)).count == StreamService.allCases.count)
        return out
    }
}
