import AVFoundation

// The sound of a line Captain says, as the deck sends it: in pieces while it is
// being made (PCM), so the voice begins before the line is finished. A deck from
// before that sends one sound file.

enum LineSound {
    /// 16-bit little-endian samples, one channel, *rate* a second.
    case pcm(rate: Double, pieces: AsyncThrowingStream<Data, Error>)
    case file(Data)
}

/// Plays sound that is still arriving. What came is played in order; when the next
/// piece is late there is a short silence, and it goes on.
@MainActor
final class StreamPlayer {
    /// This much is gathered before the first sound, so a small hitch on the way isn't heard.
    static let ahead = 0.12

    /// Everything that came was played (after ``finish``).
    var onDone: (() -> Void)?
    private(set) var started = false
    /// Seconds of sound that came so far.
    private(set) var seconds = 0.0

    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var odd = Data()            // half a sample, waiting for its other half
    private var waiting: [AVAudioPCMBuffer] = []
    private var playing = 0             // pieces handed over and not yet played
    private var ended = false
    private var stopped = false
    private var startedAt = Date()
    private var changes: NSObjectProtocol?

    init?(rate: Double, volume: Float) {
        guard rate >= 8000, rate <= 192_000,
              let f = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false) else { return nil }
        format = f
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: f)
        engine.mainMixerNode.outputVolume = volume
    }

    /// Seconds of what came that are still to be heard.
    var left: Double { started ? max(0, seconds - Date().timeIntervalSince(startedAt)) : seconds }

    /// The next piece. False when this Mac can't play it.
    func add(_ data: Data) -> Bool {
        guard !stopped, !ended else { return false }
        odd.append(data)
        let n = odd.count / 2
        guard n > 0 else { return true }
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)),
              let out = buf.floatChannelData?[0] else { return false }
        odd.withUnsafeBytes { raw in
            for i in 0..<n {
                out[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self))) / 32768
            }
        }
        // A stream that is on gets the same sound (GoLive.swift).
        if GoLive.streaming { GoLive.voice(int16: Data(odd.prefix(n * 2)), rate: format.sampleRate) }
        odd = odd.count % 2 == 1 ? Data(odd.suffix(1)) : Data()
        buf.frameLength = AVAudioFrameCount(n)
        seconds += Double(n) / format.sampleRate
        if started {
            hand(buf)
            return true
        }
        waiting.append(buf)
        return seconds < Self.ahead || begin()
    }

    /// No more comes. False when nothing playable ever came.
    func finish() -> Bool {
        guard !stopped, !ended else { return false }
        ended = true
        if !started {
            guard !waiting.isEmpty, begin() else { return false }
        }
        over()
        return true
    }

    func stop() {
        guard !stopped else { return }
        stopped = true
        if !(ended && playing == 0) { GoLive.voiceCut() }       // cut off: a stream doesn't say the rest either
        if let changes { NotificationCenter.default.removeObserver(changes) }
        changes = nil
        node.stop()
        engine.stop()
        waiting = []
    }

    private func begin() -> Bool {
        engine.prepare()
        do { try engine.start() } catch { return false }
        // Headphones put on or off mid-line: the engine stops for it; go on through the new way out.
        changes = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, !self.stopped, !self.engine.isRunning else { return }
                if (try? self.engine.start()) != nil { self.node.play() }
            }
        }
        started = true
        startedAt = Date()
        let first = waiting
        waiting = []
        first.forEach(hand)
        node.play()
        return true
    }

    private func hand(_ buf: AVAudioPCMBuffer) {
        playing += 1
        // Where the sound ran out before this piece came, the line takes that much longer.
        let behind = Date().timeIntervalSince(startedAt) - (seconds - Double(buf.frameLength) / format.sampleRate)
        if playing == 1, behind > 0 { startedAt = startedAt.addingTimeInterval(behind) }
        node.scheduleBuffer(buf, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, !self.stopped else { return }
                    self.playing -= 1
                    self.over()
                }
            }
        }
    }

    private func over() {
        guard ended, !stopped, playing == 0 else { return }
        stop()
        onDone?()
    }
}
