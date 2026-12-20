import AppKit
import ScreenCaptureKit
import SwiftUI

// Going live, where the person meets it: its tab in Settings, the row in Captain's window while a stream
// is on (how it stands, the microphone's button, End), and a stream sent from the command line for a check.

struct GoLiveTab: View {
    @EnvironmentObject var prefs: Prefs
    @ObservedObject private var live = GoLive.shared
    @State private var key = ""
    @State private var saved = false

    private func look() {
        saved = !(Keychain.token(for: prefs.streamService.keyAccount) ?? "").isEmpty
        key = ""
    }

    var body: some View {
        Form {
            Section {
                HStack(spacing: 10) {
                    Image(systemName: live.state == .live ? "record.circle.fill" : "dot.radiowaves.left.and.right")
                        .foregroundStyle(live.state == .live ? Color.red : Color.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(live.state == .off ? "The stream is off" : live.status).font(live.state == .off ? .body : .body.monospacedDigit())
                        if live.state == .off {
                            SettingNote(saved ? "Ready: it goes to \(prefs.streamService.label)." : "Paste your \(prefs.streamService.label) stream key below first.")
                        }
                    }
                    Spacer(minLength: 8)
                    Button(live.state == .off ? "Go live" : "End the stream") { live.toggle() }
                        .buttonStyle(.borderedProminent).tint(live.state == .off ? accent : .red)
                        .disabled(live.state == .ending)
                }
                if let p = live.problem {
                    SettingNote(p, tone: .red)
                }
            }
            Section {
                Picker("Service", selection: $prefs.streamService) {
                    ForEach(StreamService.allCases) { s in Text(s.label).tag(s) }
                }
                TextField("Address", text: Binding(
                    get: { prefs.streamServers[prefs.streamService.rawValue] ?? "" },
                    set: { prefs.streamServers[prefs.streamService.rawValue] = $0 }),
                    prompt: Text(prefs.streamService.server ?? "rtmps://…"))
                HStack {
                    SecureField("Stream key", text: $key, prompt: Text(saved ? "A key is saved" : "Paste your stream key"))
                    Button("Save") {
                        Keychain.setToken(key.trimmingCharacters(in: .whitespacesAndNewlines), for: prefs.streamService.keyAccount)
                        look()
                    }
                    .disabled(key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    if saved {
                        Button("Remove") {
                            Keychain.removeToken(for: prefs.streamService.keyAccount)
                            look()
                        }
                    }
                }
            } header: {
                Text("Where the stream goes")
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    SettingNote("Where to find the key: " + prefs.streamService.keyHelp)
                    SettingNote((prefs.streamService.server == nil ? "" : "Leave the address empty for the usual one, or paste the one the service shows you. ")
                                + "The key is kept in your Keychain and goes to that service only. Anyone who has it can stream as you.")
                }
            }
            Section {
                Picker("Size", selection: $prefs.streamSize) {
                    ForEach(Stage.sizes) { s in Text(s.name).tag(s.id) }
                }
                Picker("Pictures a second", selection: $prefs.streamFps) {
                    ForEach(Stage.rates, id: \.self) { r in Text("\(r)").tag(r) }
                }
                Picker("Quality", selection: $prefs.streamKbps) {
                    ForEach(Stage.kbps, id: \.self) { k in Text(String(format: "%.1f Mbit/s", Double(k) / 1000)).tag(k) }
                }
            } header: {
                Text("Picture")
            } footer: {
                MoreAbout("The stream shows one window: the one an agent is working, or the app Captain's window is about. It is fitted into the size without changing its shape, with bars where it doesn't fill. Nothing else on your screen is in it. Size, pictures a second and quality are taken when a stream begins.", label: "What is in the picture")
            }
            Section {
                SettingToggle("Captain's window on top of it", note: "Viewers see what the agent says and does, in a corner of the stream.", isOn: $prefs.streamOverlay)
                Picker("In the corner", selection: $prefs.streamOverlayCorner) {
                    ForEach(StageCorner.allCases) { c in Text(c.label).tag(c) }
                }
                .disabled(!prefs.streamOverlay)
                Picker("As wide as", selection: $prefs.streamOverlayShare) {
                    ForEach(Stage.shares, id: \.self) { s in Text("\(Int(s * 100)) % of the stream").tag(s) }
                }
                .disabled(!prefs.streamOverlay)
            } header: {
                Text("Captain's window")
            }
            Section {
                SettingToggle("The app's sound", note: "What the window's app plays.", isOn: $prefs.streamAppSound)
                SettingToggle("Captain's voice", note: "What Captain says aloud.", isOn: $prefs.streamVoice)
            } header: {
                Text("Sound")
            } footer: {
                SettingNote("Your microphone has its own button in Captain's window while a stream is on. Every stream begins with it off. With speakers on, the microphone also hears the app: headphones keep that out.")
            }
        }
        .formStyle(.grouped)
        .onAppear { look() }
        .onChange(of: prefs.streamService) { _ in look() }
    }
}

/// A stream that is on (or one that just failed), said in Captain's window with its buttons.
struct StreamBar: View {
    @ObservedObject var live = GoLive.shared
    @EnvironmentObject var captain: Captain

    var body: some View {
        if live.state != .off || live.problem != nil {
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .center, spacing: 8) {
                    Image(systemName: live.state == .live ? "record.circle.fill" : "dot.radiowaves.left.and.right")
                        .foregroundStyle(live.state == .live ? Color.red : Color.secondary)
                    Text(live.state == .off ? "The stream is off" : live.status)
                        .font(.caption.monospacedDigit())
                        .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 4)
                    if live.state == .live {
                        Button {
                            live.toggleMic()
                        } label: {
                            Label(live.micOn ? "Mic on" : "Mic off", systemImage: live.micOn ? "mic.fill" : "mic.slash")
                                .foregroundStyle(live.micOn ? Color.red : Color.primary)
                        }
                        .controlSize(.small)
                        .help(live.micOn ? "Your microphone is in the stream. Click to take it out." : "Put your microphone into the stream")
                    }
                    if live.state == .off {
                        Button("Try again") { if !live.begin() { captain.settingsTab = "live"; captain.openSettings?() } }.controlSize(.small)
                        Button {
                            live.forget()
                        } label: {
                            Image(systemName: "xmark").font(.system(size: 10, weight: .semibold))
                        }
                        .buttonStyle(.borderless)
                    } else {
                        Button("End") { live.stop() }.controlSize(.small).disabled(live.state == .ending)
                    }
                }
                if let p = live.problem {
                    Text(p).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Color.red.opacity(live.state == .live ? 0.10 : 0.05))
            Divider().opacity(0.4)
        }
    }
}

// ── a stream from the command line, for a check (debug builds) ────────

enum StreamTest {
    /// --stream-test <address> [--key k] [--seconds n] [--size WxH] [--window] [--app] [--trust-local]
    /// Sends a made-up moving picture and a tone made in memory (nothing is played) for some seconds. With
    /// --window the picture is a window of its own, taken from the screen as any window is. With --app the
    /// stream is run as the app runs one: it finds its window by itself and draws a second small window, in
    /// place of Captain's, on top.
    static func run(_ args: [String]) {
        func value(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        let seconds = Double(value("--seconds") ?? "") ?? 6
        guard let server = value("--stream-test"), let target = StreamTarget.parse(server: server, key: value("--key") ?? "") else {
            return done(["ok": false, "error": "an address like rtmp://127.0.0.1:1935/live and --key"])
        }
        guard target.local else { return done(["ok": false, "error": "a check streams to this Mac only"]) }
        let size = Stage.size(value("--size") ?? "1280x720")
        guard let pipe = StagePipe(target: target, size: size, fps: 30, kbps: 2500, trustLocal: args.contains("--trust-local")) else {
            return done(["ok": false, "error": "no encoder"])
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        var report: [String: Any] = ["ok": false, "live": false]
        var window: NSWindow?
        var tick = 0
        var phase = 0.0
        let ownWindow = args.contains("--window")

        func finish() {
            Task {
                await pipe.stop()
                report["pictures"] = pipe.made
                report["dropped"] = pipe.dropped
                report["bytes"] = pipe.sentBytes
                report["window_pictures"] = pipe.capture.frames
                report["ok"] = (report["live"] as? Bool) == true && report["end"] == nil && pipe.made > 0
                try? await Task.sleep(nanoseconds: 700_000_000)        // what was written leaves first
                done(report)
            }
        }
        if args.contains("--app") {
            MainActor.assumeIsolated {
                let main = NSWindow(contentRect: NSRect(x: 120, y: 160, width: 640, height: 400), styleMask: [.titled], backing: .buffered, defer: false)
                main.title = "Stream check"
                let view = NSView(frame: NSRect(x: 0, y: 0, width: 640, height: 400))
                view.wantsLayer = true
                view.layer?.backgroundColor = NSColor(srgbRed: 0.9, green: 0.1, blue: 0.1, alpha: 1).cgColor
                main.contentView = view
                main.orderFrontRegardless()
                let small = NSPanel(contentRect: NSRect(x: 800, y: 200, width: 300, height: 200), styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
                let top = NSView(frame: NSRect(x: 0, y: 0, width: 300, height: 200))
                top.wantsLayer = true
                top.layer?.backgroundColor = NSColor(srgbRed: 0.1, green: 0.85, blue: 0.1, alpha: 1).cgColor
                small.contentView = top
                small.level = .floating
                small.orderFrontRegardless()
                let pid = ProcessInfo.processInfo.processIdentifier
                let live = GoLive.shared
                live.working = { GoLive.Target(pid: pid, frame: nil, name: "Stream check") }
                live.panelNumber = { small.windowNumber }
                live.run(pipe, host: target.host)
                var statuses: [String] = []
                Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in
                    MainActor.assumeIsolated { if !live.status.isEmpty, statuses.last != live.status { statuses.append(live.status) } }
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + seconds + 2) {
                    MainActor.assumeIsolated {
                        let wasLive = live.live
                        let pictures = pipe.made, dropped = pipe.dropped, bytes = pipe.sentBytes, fromWindow = pipe.capture.frames
                        live.stop()
                        main.orderOut(nil)
                        small.orderOut(nil)
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                            MainActor.assumeIsolated {
                                done(["ok": wasLive && pictures > 0 && live.state == .off, "live": wasLive, "pictures": pictures, "dropped": dropped,
                                      "bytes": bytes, "window_pictures": fromWindow, "status": statuses, "problem": live.problem ?? ""])
                            }
                        }
                    }
                }
            }
            app.run()
            return
        }
        pipe.onEnd = { why in DispatchQueue.main.async { report["end"] = why; finish() } }
        pipe.onLive = {
            DispatchQueue.main.async {
                report["live"] = true
                // The tone: 20 ms at a time, straight into the mix.
                Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { _ in
                    var buf = [Float](repeating: 0, count: 960 * 2)
                    for i in 0..<960 {
                        let v = Float(sin(phase)) * 0.2
                        phase += 2 * .pi * 440 / StageMixer.rate
                        buf[i * 2] = v
                        buf[i * 2 + 1] = v
                    }
                    pipe.mixer.push(.app, buf)
                }
                if ownWindow {
                    let w = NSWindow(contentRect: NSRect(x: 120, y: 160, width: 640, height: 400), styleMask: [.titled], backing: .buffered, defer: false)
                    w.title = "Stream check"
                    let view = NSView(frame: NSRect(x: 0, y: 0, width: 640, height: 400))
                    view.wantsLayer = true
                    w.contentView = view
                    w.orderFrontRegardless()
                    window = w
                    Timer.scheduledTimer(withTimeInterval: 1.0 / 15, repeats: true) { _ in
                        tick += 1
                        view.layer?.backgroundColor = NSColor(hue: CGFloat(tick % 90) / 90, saturation: 0.8, brightness: 0.9, alpha: 1).cgColor
                    }
                    Task {
                        try? await Task.sleep(nanoseconds: 600_000_000)
                        let pid = ProcessInfo.processInfo.processIdentifier
                        if let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true),
                           let found = StageCapture.find(pid: pid, frame: nil, in: content) {
                            do {
                                try await pipe.capture.aim(at: found, fps: 30, most: CGFloat(max(size.width, size.height)), sound: false)
                                report["window"] = "\(Int(found.frame.width))x\(Int(found.frame.height))"
                            } catch {
                                report["window_error"] = "\(error.localizedDescription)"
                            }
                        } else {
                            report["window_error"] = "the window wasn't found on the screen"
                        }
                    }
                } else {
                    Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { _ in
                        tick += 1
                        let level = UInt8(40 + tick * 3 % 200)
                        if let pic = Stage.plain(640, 360, b: 255 - level, g: 60, r: level) {
                            pipe.composer.setWindow(pic, content: CGRect(x: 0, y: 0, width: 640, height: 360))
                        }
                    }
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
                    window?.orderOut(nil)
                    finish()
                }
            }
        }
        pipe.start()
        app.run()
    }

    private static func done(_ report: [String: Any]) {
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
        exit((report["ok"] as? Bool) == true ? 0 : 1)
    }
}
