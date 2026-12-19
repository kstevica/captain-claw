import AppKit
import CoreImage
import CoreMedia
import ScreenCaptureKit
import VideoToolbox

// The picture of a stream (GoLive.swift): the selected window, fitted into the size the person chose
// without changing its shape (bars where it doesn't fill), with Captain's own window drawn on top in a
// corner when they want that. Made of three parts: the window as it comes from the screen, many times a
// second; the composing of each picture of the stream; and H.264 made of those pictures.
//
// Only the one window is ever taken: nothing else on the screen is in the stream.

enum StageCorner: String, CaseIterable, Identifiable {
    case topLeft, topRight, bottomLeft, bottomRight
    var id: String { rawValue }
    var label: String {
        switch self {
        case .topLeft: return "Top left"
        case .topRight: return "Top right"
        case .bottomLeft: return "Bottom left"
        case .bottomRight: return "Bottom right"
        }
    }
}

enum Stage {
    struct Size: Equatable, Identifiable {
        let name: String
        let width: Int
        let height: Int
        var id: String { "\(width)x\(height)" }
        var cg: CGSize { CGSize(width: width, height: height) }
    }

    static let sizes = [
        Size(name: "1280 × 720 (720p)", width: 1280, height: 720),
        Size(name: "1920 × 1080 (1080p)", width: 1920, height: 1080),
        Size(name: "2560 × 1440 (1440p)", width: 2560, height: 1440),
        Size(name: "1080 × 1920 (upright)", width: 1080, height: 1920),
    ]
    static let rates = [30, 60]
    static let kbps = [2500, 4500, 6000, 9000, 12000]
    /// How much of the stream's width Captain's window takes.
    static let shares = [0.2, 0.3, 0.4]

    static func size(_ id: String) -> Size { sizes.first { $0.id == id } ?? sizes[1] }

    /// Where *content* goes in *canvas*: as large as fits, its shape kept, in the middle. Whole pixels, counted
    /// from the top left.
    static func fit(_ content: CGSize, in canvas: CGSize) -> CGRect {
        guard content.width >= 1, content.height >= 1, canvas.width >= 1, canvas.height >= 1 else { return .zero }
        let s = min(canvas.width / content.width, canvas.height / content.height)
        let w = min(canvas.width, max(1, (content.width * s).rounded()))
        let h = min(canvas.height, max(1, (content.height * s).rounded()))
        return CGRect(x: ((canvas.width - w) / 2).rounded(.down), y: ((canvas.height - h) / 2).rounded(.down), width: w, height: h)
    }

    /// Where Captain's window (*panel*, in its own pixels) goes: *share* of the stream's width, never more than
    /// half its height, never drawn larger than it is, a little in from the corner.
    static func overlay(_ panel: CGSize, in canvas: CGSize, corner: StageCorner, share: Double) -> CGRect {
        guard panel.width >= 1, panel.height >= 1 else { return .zero }
        let s = min(1, canvas.width * share / panel.width, canvas.height * 0.5 / panel.height)
        let w = max(1, (panel.width * s).rounded()), h = max(1, (panel.height * s).rounded())
        let m = (min(canvas.width, canvas.height) * 0.02).rounded()
        let left = corner == .topLeft || corner == .bottomLeft
        let top = corner == .topLeft || corner == .topRight
        return CGRect(x: left ? m : canvas.width - m - w, y: top ? m : canvas.height - m - h, width: w, height: h)
    }
}

// ── one picture of the stream ─────────────────────────────────────────

final class StageComposer {
    let size: Stage.Size
    var corner = StageCorner.bottomRight
    var share = 0.3

    private let context = CIContext(options: [.cacheIntermediates: false])
    private let space = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    private var pool: CVPixelBufferPool?
    private let lock = NSLock()
    private var window: (buffer: CVPixelBuffer, content: CGRect)?
    private var overlay: CIImage?

    init(size: Stage.Size) {
        self.size = size
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: size.width, kCVPixelBufferHeightKey: size.height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary, kCVPixelBufferMetalCompatibilityKey: true,
        ]
        CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey: 4] as CFDictionary, attrs as CFDictionary, &pool)
    }

    /// The window as it is now: *content* is the part of *buffer* that is the window (pixels, from the top left).
    func setWindow(_ buffer: CVPixelBuffer?, content: CGRect = .zero) {
        lock.lock(); defer { lock.unlock() }
        window = buffer.map { ($0, content) }
    }

    func setOverlay(_ image: CGImage?) {
        let ci = image.map { CIImage(cgImage: $0) }
        lock.lock(); defer { lock.unlock() }
        overlay = ci
    }

    /// *image* scaled by *s* and put with its top left corner at *place* (counted from the top left of the stream).
    private func put(_ image: CIImage, part: CGRect, at place: CGRect) -> CIImage {
        var img = image.cropped(to: part).transformed(by: CGAffineTransform(translationX: -part.minX, y: -part.minY))
        let s = place.width / part.width
        if s < 0.999 {
            // Made smaller with care: small print stays readable.
            img = img.clampedToExtent().applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: s, kCIInputAspectRatioKey: 1.0])
        } else if s > 1.001 {
            img = img.clampedToExtent().transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        return img.cropped(to: CGRect(x: 0, y: 0, width: place.width, height: place.height))
            .transformed(by: CGAffineTransform(translationX: place.minX, y: CGFloat(size.height) - place.maxY))
    }

    func compose() -> CVPixelBuffer? {
        guard let pool else { return nil }
        var made: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &made) == kCVReturnSuccess, let out = made else { return nil }
        lock.lock()
        let window = self.window, overlay = self.overlay
        lock.unlock()
        let all = CGRect(x: 0, y: 0, width: size.width, height: size.height)
        var image = CIImage(color: .black).cropped(to: all)
        if let window {
            let src = CIImage(cvPixelBuffer: window.buffer)
            let c = window.content
            let part = CGRect(x: c.minX, y: src.extent.height - c.maxY, width: c.width, height: c.height).intersection(src.extent)
            if part.width >= 2, part.height >= 2 {
                image = put(src, part: part, at: Stage.fit(part.size, in: size.cg)).composited(over: image)
            }
        }
        if let overlay, overlay.extent.width >= 2 {
            let place = Stage.overlay(overlay.extent.size, in: size.cg, corner: corner, share: share)
            image = put(overlay, part: overlay.extent, at: place).composited(over: image)
        }
        context.render(image, to: out, bounds: all, colorSpace: space)
        return out
    }
}

// ── the window, as it comes from the screen ───────────────────────────

final class StageCapture: NSObject, SCStreamOutput, SCStreamDelegate {
    private var stream: SCStream?
    private(set) var windowID: CGWindowID = 0
    private var points = CGSize.zero
    private var fps = 30
    private var most: CGFloat = 2560
    private var sound = true
    private let queue = DispatchQueue(label: "captain.stage.capture")
    private let onFrame: (CVPixelBuffer, CGRect) -> Void
    private let onSound: ([Float]) -> Void
    private let onGone: () -> Void
    /// Pictures that came (a still window sends none).
    private(set) var frames = 0

    init(onFrame: @escaping (CVPixelBuffer, CGRect) -> Void, onSound: @escaping ([Float]) -> Void, onGone: @escaping () -> Void) {
        self.onFrame = onFrame
        self.onSound = onSound
        self.onGone = onGone
    }

    var running: Bool { stream != nil }

    /// The window of *pid* a stream shows: the one at *frame* when that is known, else its largest.
    static func find(pid: pid_t, frame: CGRect?, in content: SCShareableContent) -> SCWindow? {
        let mine = content.windows.filter {
            $0.owningApplication?.processID == pid && $0.windowLayer == 0 && $0.isOnScreen && $0.frame.width > 40 && $0.frame.height > 40
        }
        if let frame, let near = mine.min(by: { distance($0.frame, frame) < distance($1.frame, frame) }), distance(near.frame, frame) <= 12 {
            return near
        }
        return mine.max { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }
    }

    private static func distance(_ a: CGRect, _ b: CGRect) -> CGFloat {
        abs(a.minX - b.minX) + abs(a.minY - b.minY) + abs(a.width - b.width) + abs(a.height - b.height)
    }

    private func config(for window: SCWindow, scale: CGFloat) -> SCStreamConfiguration {
        let c = SCStreamConfiguration()
        var w = window.frame.width * scale, h = window.frame.height * scale
        let longest = max(w, h)
        if longest > most {
            w = w * most / longest
            h = h * most / longest
        }
        c.width = max(2, Int(w))
        c.height = max(2, Int(h))
        c.minimumFrameInterval = CMTime(value: 1, timescale: CMTimeScale(fps))
        c.pixelFormat = kCVPixelFormatType_32BGRA
        c.showsCursor = true
        c.scalesToFit = true
        c.queueDepth = 5
        c.ignoreShadowsSingleWindow = true
        c.capturesAudio = sound
        c.sampleRate = Int(StageMixer.rate)
        c.channelCount = 2
        c.excludesCurrentProcessAudio = true
        return c
    }

    /// Show *window* from now on (and take its app's sound when *sound*). Throws when the screen may not be taken.
    func aim(at window: SCWindow, fps: Int, most: CGFloat, sound: Bool) async throws {
        if window.windowID == windowID, let stream {
            // The same window at another size: the stream goes on, at that size.
            guard abs(window.frame.width - points.width) > 1 || abs(window.frame.height - points.height) > 1 else { return }
            points = window.frame.size
            let filter = SCContentFilter(desktopIndependentWindow: window)
            try await stream.updateConfiguration(config(for: window, scale: CGFloat(filter.pointPixelScale)))
            return
        }
        await stop()
        self.fps = fps
        self.most = most
        self.sound = sound
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let s = SCStream(filter: filter, configuration: config(for: window, scale: CGFloat(filter.pointPixelScale)), delegate: self)
        try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        if sound { try s.addStreamOutput(self, type: .audio, sampleHandlerQueue: queue) }
        try await s.startCapture()
        stream = s
        windowID = window.windowID
        points = window.frame.size
    }

    func stop() async {
        guard let s = stream else { return }
        stream = nil
        windowID = 0
        try? await s.stopCapture()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer, of type: SCStreamOutputType) {
        guard sb.isValid else { return }
        switch type {
        case .screen:
            guard let pb = sb.imageBuffer,
                  let about = (CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]])?.first,
                  let status = about[.status] as? Int, SCFrameStatus(rawValue: status) == .complete else { return }
            let whole = CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb))
            var content = whole
            if let d = about[.contentRect], let r = CGRect(dictionaryRepresentation: d as! CFDictionary) {
                let k = (about[.scaleFactor] as? CGFloat) ?? 1
                let px = CGRect(x: r.minX * k, y: r.minY * k, width: r.width * k, height: r.height * k).integral.intersection(whole)
                if px.width >= 2, px.height >= 2 { content = px }
            }
            frames += 1
            onFrame(pb, content)
        case .audio:
            if let samples = PCM.stereo48k(sb), !samples.isEmpty { onSound(samples) }
        default:
            break
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        guard self.stream === stream else { return }
        self.stream = nil
        windowID = 0
        onGone()
    }
}

/// Captain's own window, as a picture.
enum StagePanel {
    static func picture(of number: Int, in content: SCShareableContent) async -> CGImage? {
        guard number > 0, let w = content.windows.first(where: { $0.windowID == CGWindowID(number) }) else { return nil }
        let filter = SCContentFilter(desktopIndependentWindow: w)
        let c = SCStreamConfiguration()
        let k = CGFloat(filter.pointPixelScale)
        c.width = max(2, Int(w.frame.width * k))
        c.height = max(2, Int(w.frame.height * k))
        c.showsCursor = false
        c.ignoreShadowsSingleWindow = true
        return try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: c)
    }
}

// ── H.264 ─────────────────────────────────────────────────────────────

final class H264Encoder {
    struct Frame {
        /// The picture's parts, each behind its four-byte length.
        var units: Data
        /// A viewer can begin with this one…
        var key: Bool
        /// …and this is what a decoder needs first (with every such picture).
        var sps: Data?
        var pps: Data?
        var ms: UInt32
    }

    private var session: VTCompressionSession?
    var onFrame: ((Frame) -> Void)?

    init?(width: Int, height: Int, fps: Int, kbps: Int) {
        var s: VTCompressionSession?
        guard VTCompressionSessionCreate(allocator: nil, width: Int32(width), height: Int32(height), codecType: kCMVideoCodecType_H264,
                                         encoderSpecification: nil, imageBufferAttributes: nil, compressedDataAllocator: nil,
                                         outputCallback: nil, refcon: nil, compressionSessionOut: &s) == noErr, let s else { return nil }
        session = s
        let bits = kbps * 1000
        func set(_ key: CFString, _ value: CFTypeRef) { VTSessionSetProperty(s, key: key, value: value) }
        set(kVTCompressionPropertyKey_RealTime, kCFBooleanTrue)
        set(kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel)
        set(kVTCompressionPropertyKey_H264EntropyMode, kVTH264EntropyMode_CABAC)
        set(kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse)        // each picture is sent as it is made
        set(kVTCompressionPropertyKey_MaxKeyFrameInterval, (fps * 2) as CFNumber)   // a viewer can join every two seconds
        set(kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, 2 as CFNumber)
        set(kVTCompressionPropertyKey_ExpectedFrameRate, fps as CFNumber)
        set(kVTCompressionPropertyKey_AverageBitRate, bits as CFNumber)
        set(kVTCompressionPropertyKey_DataRateLimits, [bits / 8 * 3 / 2, 1] as CFArray)
        VTCompressionSessionPrepareToEncodeFrames(s)
    }

    deinit { finish() }

    func encode(_ buffer: CVPixelBuffer, ms: UInt32, key: Bool = false) {
        guard let session else { return }
        let props = key ? [kVTEncodeFrameOptionKey_ForceKeyFrame: true] as CFDictionary : nil
        VTCompressionSessionEncodeFrame(session, imageBuffer: buffer, presentationTimeStamp: CMTime(value: CMTimeValue(ms), timescale: 1000),
                                        duration: .invalid, frameProperties: props, infoFlagsOut: nil) { [weak self] status, _, sample in
            guard status == noErr, let sample, CMSampleBufferDataIsReady(sample), let block = CMSampleBufferGetDataBuffer(sample) else { return }
            let n = CMBlockBufferGetDataLength(block)
            guard n > 0 else { return }
            var units = Data(count: n)
            let copied = units.withUnsafeMutableBytes { CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: n, destination: $0.baseAddress!) }
            guard copied == kCMBlockBufferNoErr else { return }
            let about = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]])?.first
            let isKey = !((about?[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false)
            var frame = Frame(units: units, key: isKey, sps: nil, pps: nil,
                              ms: UInt32(max(0, CMSampleBufferGetPresentationTimeStamp(sample).seconds * 1000).rounded()))
            if isKey, let fd = CMSampleBufferGetFormatDescription(sample) {
                func set(_ i: Int) -> Data? {
                    var p: UnsafePointer<UInt8>?
                    var size = 0
                    guard CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fd, parameterSetIndex: i, parameterSetPointerOut: &p, parameterSetSizeOut: &size,
                                                                             parameterSetCountOut: nil, nalUnitHeaderLengthOut: nil) == noErr, let p, size > 0 else { return nil }
                    return Data(bytes: p, count: size)
                }
                frame.sps = set(0)
                frame.pps = set(1)
            }
            self?.onFrame?(frame)
        }
    }

    func finish() {
        guard let s = session else { return }
        session = nil
        VTCompressionSessionCompleteFrames(s, untilPresentationTimeStamp: .invalid)
        VTCompressionSessionInvalidate(s)
    }
}

// ── checks that need no screen ────────────────────────────────────────

extension Stage {
    /// A picture all of one colour (blue, green, red, each 0…255).
    static func plain(_ w: Int, _ h: Int, b: UInt8, g: UInt8, r: UInt8) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let row = CVPixelBufferGetBytesPerRow(pb)
        for y in 0..<h {
            let line = base.advanced(by: y * row).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w {
                line[x * 4] = b
                line[x * 4 + 1] = g
                line[x * 4 + 2] = r
                line[x * 4 + 3] = 255
            }
        }
        return pb
    }

    /// The colour at a point of a picture, counted from the top left: blue, green, red.
    static func colour(_ pb: CVPixelBuffer, _ x: Int, _ y: Int) -> (b: Int, g: Int, r: Int) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb), x >= 0, y >= 0, x < CVPixelBufferGetWidth(pb), y < CVPixelBufferGetHeight(pb) else { return (-1, -1, -1) }
        let p = base.advanced(by: y * CVPixelBufferGetBytesPerRow(pb) + x * 4).assumingMemoryBound(to: UInt8.self)
        return (Int(p[0]), Int(p[1]), Int(p[2]))
    }

    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        let hd = CGSize(width: 1920, height: 1080)

        add("stage: a window of the stream's own shape fills it", fit(CGSize(width: 2560, height: 1440), in: hd) == CGRect(x: 0, y: 0, width: 1920, height: 1080))
        let wide = fit(CGSize(width: 2000, height: 500), in: hd)
        add("…a wide window gets bars above and below, its shape kept", wide == CGRect(x: 0, y: 300, width: 1920, height: 480), note: "\(wide)")
        let tall = fit(CGSize(width: 800, height: 1600), in: hd)
        add("…a tall window gets bars left and right, its shape kept", tall == CGRect(x: 690, y: 0, width: 540, height: 1080), note: "\(tall)")
        let small = fit(CGSize(width: 640, height: 480), in: hd)
        add("…a small window is made larger, never stretched", small == CGRect(x: 240, y: 0, width: 1440, height: 1080)
            && abs(small.width / small.height - 640.0 / 480.0) < 0.001, note: "\(small)")
        let up = fit(CGSize(width: 1600, height: 900), in: CGSize(width: 1080, height: 1920))
        add("…and in an upright stream it sits in the middle", up == CGRect(x: 0, y: 656, width: 1080, height: 608), note: "\(up)")
        add("…nothing to show is nowhere", fit(.zero, in: hd) == .zero)

        let panel = CGSize(width: 920, height: 600)
        let br = overlay(panel, in: hd, corner: .bottomRight, share: 0.3)
        add("…Captain's window takes its share of the width in its corner, its shape kept",
            br == CGRect(x: 1322, y: 682, width: 576, height: 376) && abs(br.width / br.height - panel.width / panel.height) < 0.01, note: "\(br)")
        let tl = overlay(panel, in: hd, corner: .topLeft, share: 0.2)
        add("…in the corner that was chosen", tl.minX == 22 && tl.minY == 22 && tl.width == 384, note: "\(tl)")
        let big = overlay(CGSize(width: 300, height: 200), in: hd, corner: .topRight, share: 0.4)
        add("…never drawn larger than it is", big.width == 300 && big.height == 200 && big.maxX == 1898, note: "\(big)")
        let long = overlay(CGSize(width: 920, height: 2400), in: hd, corner: .bottomLeft, share: 0.4)
        add("…and never over more than half the height", long.height == 540 && long.maxY == 1058, note: "\(long)")

        // One picture of the stream: the window where the fit says, bars beside it, Captain's window on top.
        let c = StageComposer(size: size("1280x720"))
        c.corner = .topLeft
        c.share = 0.2
        var okBars = false, okWindow = false, okPart = false, okOver = false, okEmpty = false
        if let none = c.compose() {
            let p = colour(none, 640, 360)
            okEmpty = p.r < 8 && p.g < 8 && p.b < 8
        }
        if let red = plain(400, 400, b: 0, g: 0, r: 255) {
            c.setWindow(red, content: CGRect(x: 0, y: 0, width: 400, height: 400))
            if let pic = c.compose() {
                let bar = colour(pic, 100, 360), mid = colour(pic, 640, 360), edge = colour(pic, 290, 10)
                okBars = bar.r < 8 && bar.g < 8
                okWindow = mid.r > 240 && mid.g < 12 && edge.r > 240
            }
            // Only the part of the buffer that is the window is shown: the rest of it never reaches the stream.
            c.setWindow(red, content: CGRect(x: 0, y: 0, width: 400, height: 200))
            if let pic = c.compose() {
                let above = colour(pic, 640, 20), mid = colour(pic, 640, 360), left = colour(pic, 20, 360)
                okPart = above.r < 8 && mid.r > 240 && left.r > 240
            }
        }
        if let green = plain(200, 100, b: 0, g: 255, r: 0), let cg = CIContext().createCGImage(CIImage(cvPixelBuffer: green), from: CGRect(x: 0, y: 0, width: 200, height: 100)) {
            c.setOverlay(cg)
            if let pic = c.compose() {
                let on = colour(pic, 14 + 100, 14 + 50), off = colour(pic, 14 + 230, 14 + 50)
                okOver = on.g > 240 && on.r < 12 && off.g < 12
            }
        }
        add("…with no window the stream is dark, not gone", okEmpty)
        add("…the picture has the window in the middle and bars beside it", okBars && okWindow)
        add("…only the window's own part of what came from the screen is shown", okPart)
        add("…and Captain's window is drawn over it in its corner", okOver)

        // Pictures made in memory become H.264 a viewer can begin with.
        var first: H264Encoder.Frame?
        var count = 0
        let done = DispatchSemaphore(value: 0)
        if let enc = H264Encoder(width: 1280, height: 720, fps: 30, kbps: 2500), let pic = c.compose() {
            enc.onFrame = { f in
                if first == nil { first = f }
                count += 1
                if count == 3 { done.signal() }
            }
            for i in 0..<3 { enc.encode(pic, ms: UInt32(i * 33)) }
            _ = done.wait(timeout: .now() + 10)
            enc.finish()
        }
        let cfg = first.flatMap { f in f.sps.flatMap { s in f.pps.flatMap { FLV.avcConfig(sps: s, pps: $0) } } }
        add("…pictures become H.264, and the first is one a viewer can begin with", count == 3 && first?.key == true && cfg != nil && (first?.units.count ?? 0) > 4,
            note: "\(count) pictures, first \(first?.units.count ?? 0) bytes")
        return out
    }
}
