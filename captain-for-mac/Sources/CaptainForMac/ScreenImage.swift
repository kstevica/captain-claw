import AppKit
import CoreGraphics
import ScreenCaptureKit
import Vision

// The screenshot (when the person asks for one) and reading text off it
// (OCR) for apps that don't share their text with Accessibility.

enum ScreenImage {
    static var allowed: Bool { CGPreflightScreenCaptureAccess() }

    static func askForPermission() { _ = CGRequestScreenCaptureAccess() }

    /// The front window of *pid* (the one nearest *windowFrame*), or the whole
    /// display under *pointer* without Captain's own windows. Long side at
    /// most *maxSide* pixels.
    static func capture(mode: ScreenshotMode, pid: pid_t, windowFrame: CGRect?, pointer: CGPoint,
                        maxSide: CGFloat = 2400) async -> CGImage? {
        guard mode != .off, allowed else { return nil }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            let filter: SCContentFilter
            var source: CGRect?
            let size: CGSize
            switch mode {
            case .window:
                let mine = content.windows.filter {
                    $0.owningApplication?.processID == pid && $0.windowLayer == 0 && $0.frame.width > 40 && $0.frame.height > 40
                }
                guard !mine.isEmpty else { return nil }
                let pick: SCWindow
                if let wf = windowFrame {
                    pick = mine.min { distance($0.frame, wf) < distance($1.frame, wf) } ?? mine[0]
                } else {
                    pick = mine[0]
                }
                (filter, source) = alone(pick, in: content)
                size = pick.frame.size
            case .screen, .off:
                let display = content.displays.first { $0.frame.contains(pointer) } ?? content.displays.first
                guard let display else { return nil }
                let me = content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }
                filter = SCContentFilter(display: display, excludingApplications: me, exceptingWindows: [])
                size = display.frame.size
            }
            let config = SCStreamConfiguration()
            let scale = CGFloat(filter.pointPixelScale)
            var w = size.width * scale
            var h = size.height * scale
            let longest = max(w, h)
            if longest > maxSide {
                w = w * maxSide / longest
                h = h * maxSide / longest
            }
            config.width = max(1, Int(w))
            config.height = max(1, Int(h))
            config.showsCursor = false
            config.ignoreShadowsSingleWindow = true
            if let source { config.sourceRect = source }
            return try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        } catch {
            return nil
        }
    }

    /// What pictures *pick* alone, as large as its frame: the window out of the display it is on, cut to
    /// its frame. A filter of the window by itself also takes what is attached to it (a menu, a sheet, a
    /// tooltip, the keyboard-layout badge), and when one of those sticks out of the window the whole comes
    /// back shrunk to fit: a point in such a picture is not that point in the window. A window that isn't
    /// wholly on one display is pictured by itself (the part off the display is in the picture then).
    static func alone(_ pick: SCWindow, in content: SCShareableContent) -> (filter: SCContentFilter, source: CGRect?) {
        if let display = content.displays.first(where: { $0.frame.insetBy(dx: -1, dy: -1).contains(pick.frame) }),
           let source = part(pick.frame, of: display.frame) {
            return (SCContentFilter(display: display, including: [pick]), source)
        }
        return (SCContentFilter(desktopIndependentWindow: pick), nil)
    }

    /// *frame* counted from the corner of the *display* it lies on; nil when it isn't wholly on it.
    static func part(_ frame: CGRect, of display: CGRect) -> CGRect? {
        let on = frame.intersection(display)
        guard !on.isNull, on.width >= frame.width - 1, on.height >= frame.height - 1, on.width >= 1, on.height >= 1 else { return nil }
        return CGRect(x: on.minX - display.minX, y: on.minY - display.minY, width: on.width, height: on.height)
    }

    /// A picture of exactly this window of *pid*: the one at *frame*, with *title* when several
    /// are there. *rivals* is how many windows fit: 0 means it isn't on this desktop, more than
    /// one means it can't be told apart from another by place and title — then the one in
    /// front of the others is pictured (raise the one meant first).
    static func captureExact(pid: pid_t, frame: CGRect, title: String, maxSide: CGFloat = 2400) async -> (image: CGImage?, rivals: Int) {
        guard allowed else { return (nil, 0) }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            var fits = content.windows.filter {
                $0.owningApplication?.processID == pid && $0.windowLayer == 0 && distance($0.frame, frame) <= 6
            }
            let named = fits.filter { ($0.title ?? "") == title }
            if !named.isEmpty { fits = named }
            guard !fits.isEmpty else { return (nil, 0) }
            var pick = fits[0]
            if fits.count > 1 {
                // Front to back, as the window server has them.
                let order = (CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? [])
                    .compactMap { $0[kCGWindowNumber as String] as? UInt32 }
                pick = fits.min { (order.firstIndex(of: $0.windowID) ?? .max) < (order.firstIndex(of: $1.windowID) ?? .max) } ?? pick
            }
            let (filter, source) = alone(pick, in: content)
            let config = SCStreamConfiguration()
            let scale = CGFloat(filter.pointPixelScale)
            var w = pick.frame.width * scale
            var h = pick.frame.height * scale
            let longest = max(w, h)
            if longest > maxSide {
                w = w * maxSide / longest
                h = h * maxSide / longest
            }
            config.width = max(1, Int(w))
            config.height = max(1, Int(h))
            config.showsCursor = false
            config.ignoreShadowsSingleWindow = true
            if let source { config.sourceRect = source }
            return (try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config), fits.count)
        } catch {
            return (nil, 0)
        }
    }

    private static func distance(_ a: CGRect, _ b: CGRect) -> CGFloat {
        abs(a.minX - b.minX) + abs(a.minY - b.minY) + abs(a.width - b.width) + abs(a.height - b.height)
    }

    /// The long side of the picture that goes with a task. An agent's model gets 1280 of it.
    static let sentSide = 1600

    /// *image* with a long side of *side* pixels at most.
    static func fitted(_ image: CGImage, _ side: Int) -> CGImage {
        let longest = max(image.width, image.height)
        guard longest > side else { return image }
        let w = max(1, image.width * side / longest), h = max(1, image.height * side / longest)
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return image }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage() ?? image
    }

    static func png(_ image: CGImage) -> Data? {
        NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
    }

    static func jpeg(_ image: CGImage, quality: Double = 0.72) -> Data? {
        NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    private static func textRequest(_ mode: String) -> VNRecognizeTextRequest {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = mode == "fast" ? .fast : .accurate
        req.usesLanguageCorrection = mode != "fast"
        if mode == "detect" {
            req.automaticallyDetectsLanguage = true
        } else {
            // The person's own languages (detecting them on every line is slow).
            let supported = (try? req.supportedRecognitionLanguages()) ?? []
            let mine = Locale.preferredLanguages.compactMap { pref -> String? in
                let base = pref.split(separator: "-").first.map(String.init) ?? pref
                return supported.first { $0 == pref } ?? supported.first { $0.hasPrefix(base + "-") || $0 == base }
            }
            var langs: [String] = []
            for l in mine + ["en-US"] where !langs.contains(l) { langs.append(l) }
            req.recognitionLanguages = langs
        }
        return req
    }

    /// What is written on one drawn key or tile (*crop* = the face inside its rim; *face* = its colour), read two
    /// ways. The sign is drawn afresh, black on white whatever its colours were (a greyed-out key's letter is as
    /// clear as any). A reader of lines often sees nothing in one lone letter, so it is shown the sign three times
    /// in a row ("QQQ"), and once between two letters it knows ("RQR"), which also say which way up the line is.
    /// Each is "" when it reads as nothing that way (an arrow, a picture).
    static func sign(_ crop: CGImage, face: (Int, Int, Int)) -> (thrice: String, between: String) {
        let w = crop.width, h = crop.height
        guard w >= 4, h >= 4 else { return ("", "") }
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let drew: Bool = px.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.draw(crop, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drew else { return ("", "") }
        // How far each dot is from the face's colour; the furthest is the sign's own colour.
        var far = [Int](repeating: 0, count: w * h)
        var most = 0
        for i in 0..<(w * h) {
            let d = max(abs(Int(px[i * 4]) - face.0), abs(Int(px[i * 4 + 1]) - face.1), abs(Int(px[i * 4 + 2]) - face.2))
            far[i] = d
            most = max(most, d)
        }
        guard most >= 24 else { return ("", "") }
        var x0 = w, x1 = -1, y0 = h, y1 = -1
        for y in 0..<h { for x in 0..<w where far[y * w + x] * 2 >= most {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        } }
        guard x1 >= x0, y1 - y0 >= 3 else { return ("", "") }
        let gw = x1 - x0 + 1, gh = y1 - y0 + 1
        var ink = [UInt8](repeating: 255, count: gw * gh)
        for y in 0..<gh { for x in 0..<gw {
            ink[y * gw + x] = UInt8(255 - min(255, far[(y + y0) * w + x + x0] * 255 / most))
        } }
        guard let grey = CGDataProvider(data: Data(ink) as CFData),
              let glyph = CGImage(width: gw, height: gh, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: gw, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: grey, decode: nil,
                                  shouldInterpolate: true, intent: .defaultIntent) else { return ("", "") }
        let ch = 96, pad = 60
        let cw = max(6, Int(CGFloat(gw) * CGFloat(ch) / CGFloat(gh)))
        func page(_ width: Int, _ draw: (CGContext) -> Void) -> String {
            guard let ctx = CGContext(data: nil, width: width, height: ch + pad * 2, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return "" }
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: ch + pad * 2))
            ctx.interpolationQuality = .high
            draw(ctx)
            guard let big = ctx.makeImage() else { return "" }
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.usesLanguageCorrection = false          // letters, not a word to correct
            req.recognitionLanguages = ["en-US"]
            do { try VNImageRequestHandler(cgImage: big, options: [:]).perform([req]) } catch { return "" }
            return (req.results ?? []).sorted { $0.boundingBox.minX < $1.boundingBox.minX }
                .compactMap { $0.topCandidates(1).first?.string }.joined().filter { !$0.isWhitespace }
        }
        // Three times over: what it reads as is a third of that, when it divides.
        let gap = 16
        var thrice = page(pad * 2 + 3 * cw + 2 * gap) { ctx in
            for i in 0..<3 { ctx.draw(glyph, in: CGRect(x: pad + i * (cw + gap), y: pad, width: cw, height: ch)) }
        }
        if thrice.count % 3 == 0, !thrice.isEmpty, String(repeating: String(thrice.prefix(thrice.count / 3)), count: 3) == thrice {
            thrice = String(thrice.prefix(thrice.count / 3))
        } else {
            thrice = ""
        }
        // Between two of a letter the reader knows.
        let font = CTFontCreateWithName("Helvetica-Bold" as CFString, CGFloat(ch) / 0.72, nil)
        let side = CTLineCreateWithAttributedString(NSAttributedString(string: String(carrier), attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 0, green: 0, blue: 0, alpha: 1),
        ]))
        let sw = Int(CTLineGetTypographicBounds(side, nil, nil, nil).rounded(.up))
        var between = page(pad * 2 + sw * 2 + 28 + cw) { ctx in
            ctx.textPosition = CGPoint(x: pad, y: pad)
            CTLineDraw(side, ctx)
            ctx.draw(glyph, in: CGRect(x: pad + sw + 14, y: pad, width: cw, height: ch))
            ctx.textPosition = CGPoint(x: pad + sw + 28 + cw, y: pad)
            CTLineDraw(side, ctx)
        }
        if between.count >= 3, between.first == carrier, between.last == carrier {
            between.removeFirst()
            between.removeLast()
        } else {
            between = ""
        }
        return (latin(thrice), latin(between))
    }

    /// The letter a sign is put between to be read: one that is no letter upside down, so the line has one way up
    /// (between two H a W reads as M).
    static let carrier: Character = "R"

    /// Letters of other alphabets that are drawn like a Latin one, as that one (a reader of lone capitals mixes them).
    static func latin(_ s: String) -> String {
        let like: [Character: Character] = ["А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
                                            "Х": "X", "У": "Y", "Ι": "I", "І": "I", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Κ": "K",
                                            "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X"]
        return String(s.map { like[$0] ?? $0 })
    }

    /// The text in *image*, top to bottom, on this Mac (Vision).
    static func ocr(_ image: CGImage, mode: String = "accurate") -> String {
        let req = textRequest(mode)
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do { try handler.perform([req]) } catch { return "" }
        let obs = (req.results ?? []).compactMap { o -> (CGRect, String)? in
            guard let s = o.topCandidates(1).first?.string, !s.isEmpty else { return nil }
            return (o.boundingBox, s)
        }
        // Vision's boxes start bottom-left; read top to bottom, then left to right.
        let sorted = obs.sorted { a, b in
            if abs(a.0.midY - b.0.midY) > min(a.0.height, b.0.height) * 0.5 { return a.0.midY > b.0.midY }
            return a.0.minX < b.0.minX
        }
        var out = ""
        var lastY: CGFloat?
        var lastH: CGFloat = 0
        for (box, s) in sorted {
            if let y = lastY, abs(y - box.midY) < min(lastH, box.height) * 0.5 {
                out += "  " + s
            } else {
                if lastY != nil { out += "\n" }
                out += s
            }
            lastY = box.midY
            lastH = box.height
        }
        return out
    }

    /// The text in *image* with where each piece is: boxes are shares of the
    /// picture (0…1), measured from its top-left corner. Each line keeps its
    /// words' own boxes, so one word of a line can be pointed at.
    static func textLines(_ image: CGImage, mode: String = "accurate") -> [SeenText] {
        let req = textRequest(mode)
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do { try handler.perform([req]) } catch { return [] }
        func flip(_ r: CGRect) -> CGRect { CGRect(x: r.minX, y: 1 - r.maxY, width: r.width, height: r.height) }
        var out: [SeenText] = []
        for o in req.results ?? [] {
            guard let c = o.topCandidates(1).first else { continue }
            let s = c.string
            guard !s.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
            var words: [SeenWord] = []
            s.enumerateSubstrings(in: s.startIndex..<s.endIndex, options: [.byWords, .substringNotRequired]) { _, range, _, _ in
                // A word with what clings to it ("Count:", "v2.1"): up to the next space.
                var end = range.upperBound
                while end < s.endIndex, !s[end].isWhitespace { end = s.index(after: end) }
                var start = range.lowerBound
                while start > s.startIndex, !s[s.index(before: start)].isWhitespace { start = s.index(before: start) }
                let whole = start..<end
                if let last = words.last, last.range.overlaps(whole) { return }
                if let box = try? c.boundingBox(for: whole) {
                    words.append(SeenWord(text: String(s[whole]), box: flip(box.boundingBox), range: whole))
                }
            }
            out.append(SeenText(text: s, box: flip(o.boundingBox), words: words))
        }
        return out
    }

    /// *image* with a box and its ref drawn on each of *marks* (boxes in the picture's pixels, from its top-left).
    static func marked(_ image: CGImage, marks: [(ref: String, box: CGRect)], scale: CGFloat) -> CGImage? {
        let w = image.width
        let h = image.height
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        let ns = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = ns
        let colour = NSColor(calibratedRed: 0.86, green: 0.0, blue: 0.55, alpha: 1)
        let attrs: [NSAttributedString.Key: Any] = [
            // Monospaced: its 1 has a foot and its 0 a slash, so a ref isn't read as "e6!" or "eO".
            .font: NSFont.monospacedSystemFont(ofSize: max(11, 11 * scale), weight: .bold), .foregroundColor: NSColor.white,
        ]
        // Every box first, then every tag: a neighbour's border is never drawn across a ref.
        for m in marks {
            let box = CGRect(x: m.box.minX, y: CGFloat(h) - m.box.maxY, width: m.box.width, height: m.box.height)
            colour.setStroke()
            let path = NSBezierPath(rect: box.insetBy(dx: 1, dy: 1))
            path.lineWidth = max(1.5, scale)
            path.stroke()
        }
        for m in marks {
            let box = CGRect(x: m.box.minX, y: CGFloat(h) - m.box.maxY, width: m.box.width, height: m.box.height)
            let size = (m.ref as NSString).size(withAttributes: attrs)
            // The tag sits on the box's top-left corner, outside it when there is room above.
            var tag = CGRect(x: box.minX, y: box.maxY, width: size.width + 6, height: size.height + 2)
            if tag.maxY > CGFloat(h) { tag.origin.y = box.maxY - tag.height }
            if tag.maxX > CGFloat(w) { tag.origin.x = CGFloat(w) - tag.width }
            colour.setFill()
            NSBezierPath(rect: tag).fill()
            (m.ref as NSString).draw(at: CGPoint(x: tag.minX + 3, y: tag.minY + 1), withAttributes: attrs)
        }
        NSGraphicsContext.restoreGraphicsState()
        return ctx.makeImage()
    }
}

/// The first text read by a newly installed build of the app can take over half a
/// minute (the system makes its reader ready once per build); every later one takes
/// a fraction of a second. So the reader is started ahead of need, and an act that
/// didn't ask for a picture never waits for it.
final class TextReader: @unchecked Sendable {
    static let shared = TextReader()
    private let lock = NSLock()
    private var started = false
    private var done = false

    var ready: Bool {
        lock.lock()
        defer { lock.unlock() }
        return done
    }

    func isReady() { lock.lock(); done = true; lock.unlock() }

    /// Read a small picture made here, in the background, once.
    func start() {
        lock.lock()
        let first = !started
        started = true
        lock.unlock()
        guard first else { return }
        Task.detached(priority: .utility) {
            if let ctx = CGContext(data: nil, width: 240, height: 64, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                   bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                ctx.setFillColor(CGColor(gray: 1, alpha: 1))
                ctx.fill(CGRect(x: 0, y: 0, width: 240, height: 64))
                let line = CTLineCreateWithAttributedString(NSAttributedString(string: "Ready 123", attributes: [
                    .font: NSFont.systemFont(ofSize: 28), .foregroundColor: NSColor.black,
                ]))
                ctx.textPosition = CGPoint(x: 16, y: 20)
                CTLineDraw(line, ctx)
                if let image = ctx.makeImage() { _ = ScreenImage.textLines(image) }
            }
            self.isReady()
        }
    }

    /// Wait for the reader, at most *seconds*. False when it still isn't ready.
    func wait(_ seconds: Double) async -> Bool {
        start()
        let until = Date().addingTimeInterval(seconds)
        while !ready, Date() < until { try? await Task.sleep(nanoseconds: 100_000_000) }
        return ready
    }
}

/// One word of a piece of text read off a picture.
struct SeenWord {
    let text: String
    var box: CGRect
    var range: Range<String.Index>
}

/// A piece of text read off a picture, and where it is.
struct SeenText {
    var text: String
    var box: CGRect
    var words: [SeenWord] = []
    /// Drawn greyed out: faint on its face, beside others like it that aren't (Keys).
    var dim = false
    /// How the drawn button it is the words of looks; nil when it is on no face of its own.
    var look: Keys.Look?
    /// A tile with nothing drawn on it: listed for its place and its colour.
    var blank = false
    /// Where it stands among tiles like it, when those are in rows one under the other.
    var cell: Keys.Cell?
    /// Its face's colour in a word, where that tells it from the others like it.
    var tint: String?
}
