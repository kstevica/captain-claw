import AVFoundation
import CoreMedia
import Foundation

// The sound of a stream (GoLive.swift): what the selected app plays, what Captain says for the agent, and,
// while its button is on, the person's microphone, mixed into one stereo sound at 48 kHz and made into AAC.
//
// Each source hands over its samples as they come; the mix is taken out at the stream's own even pace. A
// source that has just begun is held back a tenth of a second first, so a piece that comes a little late
// leaves no hole.

enum StageSource: Int, CaseIterable {
    case app, voice, mic
}

final class StageMixer {
    static let rate = 48_000.0
    /// Samples in one AAC packet.
    static let packet = 1024

    private struct Line {
        var samples: [Float] = []      // left, right, left, right…
        var at = 0                     // read up to here
        var flowing = false
        var gain: Float = 1
        var most = Int(StageMixer.rate)        // frames kept waiting at most
    }

    private let lock = NSLock()
    private var lines: [StageSource: Line] = [:]
    /// Held back before a source begins to flow.
    static let ahead = Int(rate / 10)

    init() {
        for s in StageSource.allCases { lines[s] = Line() }
        // What Captain says comes faster than it is heard: a whole line may be waiting.
        lines[.voice]?.most = Int(StageMixer.rate) * 120
    }

    func setGain(_ gain: Float, for source: StageSource) {
        lock.lock(); defer { lock.unlock() }
        lines[source]?.gain = gain
    }

    /// Stereo samples (left, right, …) at 48 kHz.
    func push(_ source: StageSource, _ stereo: [Float]) {
        guard !stereo.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        guard var line = lines[source] else { return }
        if line.at > 0, line.at >= line.samples.count / 2 {
            line.samples.removeFirst(line.at)
            line.at = 0
        }
        line.samples.append(contentsOf: stereo)
        let over = (line.samples.count - line.at) / 2 - line.most
        if over > 0 { line.at += over * 2 }             // too far behind: the oldest is let go
        lines[source] = line
    }

    /// What a source still has waiting is dropped (the line it was saying was cut off).
    func clear(_ source: StageSource) {
        lock.lock(); defer { lock.unlock() }
        lines[source]?.samples = []
        lines[source]?.at = 0
        lines[source]?.flowing = false
    }

    /// Seconds a source has waiting.
    func waiting(_ source: StageSource) -> Double {
        lock.lock(); defer { lock.unlock() }
        guard let l = lines[source] else { return 0 }
        return Double((l.samples.count - l.at) / 2) / Self.rate
    }

    /// The next *frames* of the mix: left, right, …
    func pull(_ frames: Int) -> [Float] {
        var out = [Float](repeating: 0, count: frames * 2)
        lock.lock()
        for s in StageSource.allCases {
            guard var line = lines[s] else { continue }
            let have = (line.samples.count - line.at) / 2
            if !line.flowing {
                if have >= Self.ahead { line.flowing = true } else { continue }
            }
            let n = min(have, frames)
            let g = line.gain
            if n > 0, g != 0 {
                line.samples.withUnsafeBufferPointer { p in
                    for i in 0..<n * 2 { out[i] += p[line.at + i] * g }
                }
            }
            line.at += n * 2
            if n < frames { line.flowing = false }         // it ran dry: held back again when it returns
            lines[s] = line
        }
        lock.unlock()
        // Several loud sources together stay inside what can be played: bent, not cut off.
        for i in 0..<out.count where abs(out[i]) > 0.8 { out[i] = Self.soft(out[i]) }
        return out
    }

    /// Up to 0.8 as it is; above, pressed towards 1 and never past it.
    static func soft(_ x: Float) -> Float {
        let a = abs(x)
        guard a > 0.8 else { return x }
        let y = 0.8 + 0.2 * tanh((a - 0.8) / 0.2)
        return x < 0 ? -y : y
    }
}

// ── samples, from whatever shape they come in ─────────────────────────

enum PCM {
    /// The samples of *sb* as stereo at 48 kHz (left, right, …). nil: not sound this can read.
    static func stereo48k(_ sb: CMSampleBuffer) -> [Float]? {
        guard let fd = CMSampleBufferGetFormatDescription(sb),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fd)?.pointee,
              asbd.mFormatID == kAudioFormatLinearPCM else { return nil }
        let frames = CMSampleBufferGetNumSamples(sb)
        guard frames > 0 else { return [] }
        var size = 0
        CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sb, bufferListSizeNeededOut: &size, bufferListOut: nil, bufferListSize: 0,
                                                                blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0, blockBufferOut: nil)
        guard size > 0 else { return nil }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        let list = raw.bindMemory(to: AudioBufferList.self, capacity: 1)
        var block: CMBlockBuffer?
        guard CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(sb, bufferListSizeNeededOut: nil, bufferListOut: list, bufferListSize: size,
                                                                      blockBufferAllocator: nil, blockBufferMemoryAllocator: nil,
                                                                      flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
                                                                      blockBufferOut: &block) == noErr else { return nil }
        let buffers = UnsafeMutableAudioBufferListPointer(list)
        let channels = Int(asbd.mChannelsPerFrame)
        guard channels >= 1 else { return nil }
        let apart = asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved != 0
        let float = asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0
        let bits = Int(asbd.mBitsPerChannel)
        /// Sample *i* of channel *ch*.
        func sample(_ ch: Int, _ i: Int) -> Float {
            let b = apart ? buffers[min(ch, buffers.count - 1)] : buffers[0]
            guard let p = b.mData else { return 0 }
            let at = apart ? i : i * channels + ch
            if float, bits == 32 { return p.load(fromByteOffset: at * 4, as: Float.self) }
            if float, bits == 64 { return Float(p.load(fromByteOffset: at * 8, as: Double.self)) }
            if bits == 16 { return Float(p.load(fromByteOffset: at * 2, as: Int16.self)) / 32768 }
            if bits == 32 { return Float(p.load(fromByteOffset: at * 4, as: Int32.self)) / 2_147_483_648 }
            return 0
        }
        guard float ? (bits == 32 || bits == 64) : (bits == 16 || bits == 32) else { return nil }
        var left = [Float](repeating: 0, count: frames), right = [Float](repeating: 0, count: frames)
        for i in 0..<frames {
            left[i] = sample(0, i)
            right[i] = channels > 1 ? sample(1, i) : left[i]
        }
        return stereo48k(left: left, right: right, rate: asbd.mSampleRate)
    }

    /// 16-bit samples of one channel, as Captain's voice comes from the deck.
    static func stereo48k(int16 data: Data, rate: Double) -> [Float] {
        let n = data.count / 2
        guard n > 0 else { return [] }
        var mono = [Float](repeating: 0, count: n)
        data.withUnsafeBytes { raw in
            for i in 0..<n { mono[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self))) / 32768 }
        }
        return stereo48k(left: mono, right: mono, rate: rate)
    }

    static func stereo48k(_ buf: AVAudioPCMBuffer) -> [Float]? {
        let n = Int(buf.frameLength)
        guard n > 0 else { return [] }
        let channels = Int(buf.format.channelCount)
        if let f = buf.floatChannelData {
            let l = Array(UnsafeBufferPointer(start: f[0], count: n))
            let r = channels > 1 && !buf.format.isInterleaved ? Array(UnsafeBufferPointer(start: f[1], count: n)) : l
            return stereo48k(left: l, right: r, rate: buf.format.sampleRate)
        }
        if let s = buf.int16ChannelData {
            let l = UnsafeBufferPointer(start: s[0], count: n).map { Float($0) / 32768 }
            return stereo48k(left: l, right: l, rate: buf.format.sampleRate)
        }
        return nil
    }

    /// Two channels at *rate*, as stereo at 48 kHz (each new sample lies on the line between its two neighbours).
    static func stereo48k(left: [Float], right: [Float], rate: Double) -> [Float] {
        let n = min(left.count, right.count)
        guard n > 0, rate >= 4000 else { return [] }
        if abs(rate - StageMixer.rate) < 1 {
            var out = [Float](repeating: 0, count: n * 2)
            for i in 0..<n {
                out[i * 2] = left[i]
                out[i * 2 + 1] = right[i]
            }
            return out
        }
        let m = max(1, Int((Double(n) * StageMixer.rate / rate).rounded()))
        var out = [Float](repeating: 0, count: m * 2)
        let step = rate / StageMixer.rate
        for j in 0..<m {
            let x = Double(j) * step
            let i = min(n - 1, Int(x))
            let k = min(n - 1, i + 1)
            let f = Float(x - Double(i))
            out[j * 2] = left[i] + (left[k] - left[i]) * f
            out[j * 2 + 1] = right[i] + (right[k] - right[i]) * f
        }
        return out
    }
}

// ── AAC ───────────────────────────────────────────────────────────────

final class AACEncoder {
    private let converter: AVAudioConverter
    private let from: AVAudioFormat
    private let to: AVAudioFormat

    init?(kbps: Int) {
        guard let from = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: StageMixer.rate, channels: 2, interleaved: false),
              let to = AVAudioFormat(settings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: StageMixer.rate,
                                                AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: kbps * 1000]),
              let c = AVAudioConverter(from: from, to: to) else { return nil }
        self.from = from
        self.to = to
        converter = c
    }

    /// One packet's worth of the mix (left, right, …) in; the AAC that is ready out (none at the very start).
    func encode(_ stereo: [Float]) -> [Data] {
        let frames = stereo.count / 2
        guard frames > 0, let pcm = AVAudioPCMBuffer(pcmFormat: from, frameCapacity: AVAudioFrameCount(frames)),
              let ch = pcm.floatChannelData else { return [] }
        for i in 0..<frames {
            ch[0][i] = stereo[i * 2]
            ch[1][i] = stereo[i * 2 + 1]
        }
        pcm.frameLength = AVAudioFrameCount(frames)
        let out = AVAudioCompressedBuffer(format: to, packetCapacity: 8, maximumPacketSize: max(1024, converter.maximumOutputPacketSize))
        var given = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, state in
            if given {
                state.pointee = .noDataNow
                return nil
            }
            given = true
            state.pointee = .haveData
            return pcm
        }
        guard status != .error, error == nil, out.packetCount > 0, let about = out.packetDescriptions else { return [] }
        var packets: [Data] = []
        for i in 0..<Int(out.packetCount) {
            let d = about[i]
            packets.append(Data(bytes: out.data.advanced(by: Int(d.mStartOffset)), count: Int(d.mDataByteSize)))
        }
        return packets
    }
}

// ── the person's microphone, while its button is on ───────────────────

final class StageMic: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    private var session: AVCaptureSession?
    private let queue = DispatchQueue(label: "captain.stage.mic")
    private let take: ([Float]) -> Void

    init(take: @escaping ([Float]) -> Void) {
        self.take = take
    }

    var on: Bool { session != nil }

    /// Open the usual microphone. False when there is none or it may not be used.
    func start() -> Bool {
        guard session == nil, AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
              let mic = AVCaptureDevice.default(for: .audio), let input = try? AVCaptureDeviceInput(device: mic) else { return false }
        let s = AVCaptureSession()
        let out = AVCaptureAudioDataOutput()
        out.audioSettings = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: StageMixer.rate, AVNumberOfChannelsKey: 2,
                             AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false]
        out.setSampleBufferDelegate(self, queue: queue)
        guard s.canAddInput(input), s.canAddOutput(out) else { return false }
        s.addInput(input)
        s.addOutput(out)
        session = s
        queue.async { s.startRunning() }
        return true
    }

    func stop() {
        guard let s = session else { return }
        session = nil
        queue.async { s.stopRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        if let samples = PCM.stereo48k(sb), !samples.isEmpty { take(samples) }
    }
}

// ── checks that make no sound ─────────────────────────────────────────

extension StageMixer {
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func tone(_ frames: Int, _ level: Float) -> [Float] { [Float](repeating: level, count: frames * 2) }

        let m = StageMixer()
        m.push(.app, tone(2000, 0.25))
        add("sound: a source that has just begun is held back a moment", m.pull(1024).allSatisfy { $0 == 0 })
        m.push(.app, tone(4000, 0.25))
        m.push(.mic, tone(6000, 0.25))
        let both = m.pull(1024)
        add("…then the sources are added together", both.allSatisfy { abs($0 - 0.5) < 0.0001 })
        m.setGain(0, for: .mic)
        add("…and one that is turned off isn't in the mix", m.pull(1024).allSatisfy { abs($0 - 0.25) < 0.0001 })
        m.setGain(1, for: .mic)
        _ = m.pull(6000)
        add("…a source that ran dry leaves silence, not a click of old sound", m.pull(1024).allSatisfy { $0 == 0 })
        m.push(.app, tone(6000, 0.9))
        m.push(.mic, tone(6000, 0.9))
        let loud = m.pull(1024)
        add("…loud sources together stay inside what can be played", loud.allSatisfy { $0 > 0.8 && $0 < 1 }, note: "\(loud[0])")
        add("…and quiet sound isn't touched", soft(0.5) == 0.5 && soft(-0.8) == -0.8 && soft(-3) >= -1 && soft(-3) < -0.99)
        m.push(.app, tone(Int(rate) * 3, 0.1))
        add("…a source far behind lets its oldest go", abs(m.waiting(.app) - 1) < 0.01, note: "\(m.waiting(.app)) s")
        m.push(.voice, tone(Int(rate) * 30, 0.1))
        add("…but a whole spoken line waits its turn", abs(m.waiting(.voice) - 30) < 0.01)
        m.clear(.voice)
        add("…until it is cut off", m.waiting(.voice) == 0)

        let up = PCM.stereo48k(left: [0, 1, 0, -1], right: [0, 1, 0, -1], rate: 24_000)
        add("…sound at another rate is brought to 48 kHz", up.count == 16 && abs(up[2] - 0.5) < 0.0001 && abs(up[4] - 1) < 0.0001, note: "\(up.count / 2) frames")
        let voice = PCM.stereo48k(int16: Data([0x00, 0x40, 0x00, 0xC0]), rate: 48_000)
        add("…Captain's voice, one channel of 16-bit samples, is heard on both sides", voice == [0.5, 0.5, -0.5, -0.5])

        // Sound as the screen gives it (float, each channel by itself) and as a microphone may (16-bit, one channel, 44.1 kHz).
        func buffer(_ format: AVAudioFormat, _ fill: (AVAudioPCMBuffer) -> Void) -> CMSampleBuffer? {
            guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 441) else { return nil }
            pcm.frameLength = 441
            fill(pcm)
            var sb: CMSampleBuffer?
            var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: CMTimeScale(format.sampleRate)), presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
            guard CMSampleBufferCreate(allocator: nil, dataBuffer: nil, dataReady: false, makeDataReadyCallback: nil, refcon: nil,
                                       formatDescription: format.formatDescription, sampleCount: 441, sampleTimingEntryCount: 1,
                                       sampleTimingArray: &timing, sampleSizeEntryCount: 0, sampleSizeArray: nil, sampleBufferOut: &sb) == noErr, let sb,
                  CMSampleBufferSetDataBufferFromAudioBufferList(sb, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0,
                                                                 bufferList: pcm.audioBufferList) == noErr else { return nil }
            return sb
        }
        var apart: [Float]?, mono: [Float]?
        if let f = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000, channels: 2, interleaved: false),
           let sb = buffer(f, { p in
               for i in 0..<441 {
                   p.floatChannelData?[0][i] = 0.25
                   p.floatChannelData?[1][i] = -0.5
               }
           }) {
            apart = PCM.stereo48k(sb)
        }
        add("…sound from the screen keeps its left and right", apart?.count == 882 && apart?[0] == 0.25 && apart?[1] == -0.5 && apart?[881] == -0.5,
            note: "\(apart?.count ?? -1) samples")
        if let f = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 44_100, channels: 1, interleaved: true),
           let sb = buffer(f, { p in for i in 0..<441 { p.int16ChannelData?[0][i] = 8192 } }) {
            mono = PCM.stereo48k(sb)
        }
        add("…a microphone with one channel at another rate comes out on both sides at 48 kHz",
            mono?.count == 960 && abs((mono?[0] ?? 0) - 0.25) < 0.001 && abs((mono?[959] ?? 0) - 0.25) < 0.001, note: "\(mono?.count ?? -1) samples")

        // A tone made in memory (never played) comes out as AAC.
        var packets = 0, bytes = 0
        if let enc = AACEncoder(kbps: 160) {
            var phase = 0.0
            for _ in 0..<47 {                       // one second
                var buf = [Float](repeating: 0, count: packet * 2)
                for i in 0..<packet {
                    let v = Float(sin(phase)) * 0.3
                    phase += 2 * .pi * 440 / rate
                    buf[i * 2] = v
                    buf[i * 2 + 1] = v
                }
                for p in enc.encode(buf) {
                    packets += 1
                    bytes += p.count
                }
            }
        }
        add("…and a second of sound becomes a second of AAC at the rate asked for", packets >= 44 && packets <= 47 && bytes > 1000 && bytes < 40_000,
            note: "\(packets) packets, \(bytes) bytes")
        return out
    }
}
