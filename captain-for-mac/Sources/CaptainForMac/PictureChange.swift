import AppKit
import ApplicationServices
import Foundation

// What an act changed, as pictures show it.
//
// A window worked from its picture (a game, a canvas, a remote screen) says nothing itself about what a click
// did. Its text read again is no measure: the same letters are read differently from one picture to the next,
// so a click that did nothing "changed" a row of keys, and one that landed "changed nothing". An agent told
// that takes a picture after every step, and each picture is a whole turn of its model.
//
// The pictures themselves are the measure. One is taken right before the act and one after it, once the
// window has stopped changing, and the two are compared dot by dot. Where they differ is where the act did
// something; where nothing differs, it did nothing that can be seen. What moves there by itself (rays turning
// behind a board, a blinking caret) is known from two pictures taken before the act, and is left out. The
// answer names each place that changed with what is read there now, and carries a picture of that part: the
// agent sees what its step did without asking.
//
// This is the loop any hands need, whatever they work: see, act, check what the act changed.

enum PictureChange {
    /// The picture is compared in blocks of this many dots a side.
    static let block = 8

    struct Blocks {
        let cols: Int
        let rows: Int
        var on: [Bool]

        var count: Int { on.reduce(0) { $0 + ($1 ? 1 : 0) } }
    }

    /// The blocks in which two pictures of one size differ; nil when they aren't of one size.
    static func differ(_ a: Middle.Dots, _ b: Middle.Dots, tolerance: Int = 28) -> Blocks? {
        guard a.w == b.w, a.h == b.h, a.w >= block, a.h >= block else { return nil }
        let cols = (a.w + block - 1) / block, rows = (a.h + block - 1) / block
        var n = [UInt8](repeating: 0, count: cols * rows)
        a.px.withUnsafeBufferPointer { pa in
            b.px.withUnsafeBufferPointer { pb in
                for y in 0..<a.h {
                    let row = (y / block) * cols
                    var i = y * a.w * 4
                    for x in 0..<a.w {
                        if abs(Int(pa[i]) - Int(pb[i])) > tolerance || abs(Int(pa[i + 1]) - Int(pb[i + 1])) > tolerance
                            || abs(Int(pa[i + 2]) - Int(pb[i + 2])) > tolerance {
                            let k = row + x / block
                            if n[k] < 255 { n[k] += 1 }
                        }
                        i += 4
                    }
                }
            }
        }
        // A dot or two is the grain of a picture, not a change.
        return Blocks(cols: cols, rows: rows, on: n.map { $0 >= 3 })
    }

    /// *b* with every block next to one that is on switched on too.
    static func grown(_ b: Blocks) -> Blocks {
        var out = b
        for r in 0..<b.rows {
            for c in 0..<b.cols where b.on[r * b.cols + c] {
                for dr in -1...1 {
                    for dc in -1...1 where r + dr >= 0 && r + dr < b.rows && c + dc >= 0 && c + dc < b.cols {
                        out.on[(r + dr) * b.cols + c + dc] = true
                    }
                }
            }
        }
        return out
    }

    /// The places where *b* is on and *mask* isn't, as boxes in dots (of a picture *w* by *h*), largest first.
    /// Blocks that touch, corner to corner too, are one place; places a block apart are joined.
    static func places(_ b: Blocks, without mask: Blocks?, w: Int, h: Int) -> [CGRect] {
        var on = b.on
        if let mask, mask.cols == b.cols, mask.rows == b.rows {
            for i in on.indices where mask.on[i] { on[i] = false }
        }
        var boxes: [CGRect] = []
        var stack: [(Int, Int)] = []
        for r in 0..<b.rows {
            for c in 0..<b.cols where on[r * b.cols + c] {
                var c0 = c, c1 = c, r0 = r, r1 = r
                stack = [(c, r)]
                on[r * b.cols + c] = false
                while let (x, y) = stack.popLast() {
                    c0 = min(c0, x); c1 = max(c1, x); r0 = min(r0, y); r1 = max(r1, y)
                    for dy in -1...1 {
                        for dx in -1...1 where y + dy >= 0 && y + dy < b.rows && x + dx >= 0 && x + dx < b.cols && on[(y + dy) * b.cols + x + dx] {
                            on[(y + dy) * b.cols + x + dx] = false
                            stack.append((x + dx, y + dy))
                        }
                    }
                }
                boxes.append(CGRect(x: c0 * block, y: r0 * block, width: (c1 - c0 + 1) * block, height: (r1 - r0 + 1) * block))
            }
        }
        var merged = true
        while merged {
            merged = false
            outer: for i in boxes.indices {
                for j in boxes.indices where j > i && boxes[i].insetBy(dx: -CGFloat(block), dy: -CGFloat(block)).intersects(boxes[j]) {
                    boxes[i] = boxes[i].union(boxes[j])
                    boxes.remove(at: j)
                    merged = true
                    break outer
                }
            }
        }
        let all = CGRect(x: 0, y: 0, width: w, height: h)
        return boxes.map { $0.intersection(all) }.sorted { $0.width * $0.height > $1.width * $1.height }
    }
}

extension HandsSession {
    /// A window as it was pictured right before an act.
    struct Watched {
        let frame: CGRect
        let before: Middle.Dots
        /// What changes in it by itself (nil: nothing was seen to).
        let moving: PictureChange.Blocks?
        /// What was read in it before, when it was read.
        let texts: [SeenText]?
        /// The lines that reading started from, when it is of the window exactly as it was pictured here.
        var raw: [SeenText]? = nil
    }

    /// What an act changed in a window's picture.
    struct PictureSeen {
        var say: String
        var lines: [String] = []
        var changed = false
        /// A picture of the part that changed, and where that part is (points in the window; nil: the whole window).
        var image: CGImage?
        var box: CGRect?
        /// The picture shows where a click went (one that changed nothing), not what a step changed.
        var aim = false
    }

    /// Said with the close-up of a click that changed nothing.
    static let aimNote = " A close-up of where the click went is attached: the ring is drawn on it around the very spot (the ring isn't in the window)."

    /// The most places a change is told as, one by one.
    static let maxPlaces = 8
    /// How long a window is given to stop changing after an act.
    static let settleFor = 1.5

    func dots(_ image: CGImage, _ frame: CGRect) -> Middle.Dots? {
        let by = max(1, Int((CGFloat(image.width) / max(frame.width, 1)).rounded()))
        return Middle.dots(image, part: CGRect(x: 0, y: 0, width: image.width, height: image.height), by: by)
    }

    /// Picture *win* right before an act (*read*: a reading of it taken a moment ago, when there is one).
    func watchPicture(_ t: Target, _ win: AXUIElement, read: Read?) async -> Watched? {
        guard ScreenImage.allowed, onScreen(t, win), let frame = AX.frame(win), frame.width > 40, frame.height > 40 else { return nil }
        var first: Middle.Dots?
        if let read, abs(read.frame.width - frame.width) < 2, abs(read.frame.height - frame.height) < 2 {
            first = dots(read.image, frame)
        } else if let image = try? await picture(of: win, t, frame: frame, maxSide: 2400) {
            first = dots(image, frame)
            await HandsCLI.nap(0.15)
        }
        guard let image = try? await picture(of: win, t, frame: frame, maxSide: 2400), let before = dots(image, frame) else { return nil }
        var moving = first.flatMap { PictureChange.differ($0, before) }.map(PictureChange.grown)
        if moving?.count == 0 { moving = nil }
        // The reading given, when the window still looks as it did for it; else the one kept for how it looks now.
        if let read, let first, first.w == before.w, first.h == before.h, first.px == before.px {
            return Watched(frame: frame, before: before, moving: moving, texts: read.texts, raw: read.raw.isEmpty ? nil : read.raw)
        }
        if let k = kept(of: win, dots: before) {
            return Watched(frame: frame, before: before, moving: moving, texts: k.texts, raw: k.raw.isEmpty ? nil : k.raw)
        }
        return Watched(frame: frame, before: before, moving: moving, texts: read?.texts)
    }

    /// A point of a window, as an agent counts it: on the grid of the window's picture, 0 to 1000 across and down.
    static func onGrid(_ p: CGPoint, _ size: CGSize) -> String {
        "[\(Int((p.x / max(size.width, 1) * 1000).rounded())), \(Int((p.y / max(size.height, 1) * 1000).rounded()))]"
    }

    static func gridBox(_ r: CGRect, _ size: CGSize) -> [Int] {
        [Int((r.minX / max(size.width, 1) * 1000).rounded(.down)), Int((r.minY / max(size.height, 1) * 1000).rounded(.down)),
         Int((r.maxX / max(size.width, 1) * 1000).rounded(.up)), Int((r.maxY / max(size.height, 1) * 1000).rounded(.up))]
    }

    /// Picture *win* again once it has stopped changing, and say what differs from *w*.
    /// The places of *places* that a window lying at *over* doesn't cover (a place mostly under it is that window's).
    nonisolated static func uncovered(_ places: [CGRect], by over: CGRect) -> [CGRect] {
        places.filter { p in
            let both = p.intersection(over.insetBy(dx: -4, dy: -4))
            return both.isNull || both.width * both.height < p.width * p.height * 0.6
        }
    }

    /// *under*: a window the step opened that lies over this one (its frame in points from this window's corner):
    /// what shows there is that window's, told on its own grid, and is left out of what changed here.
    func pictureAfter(_ w: Watched, _ t: Target, _ win: AXUIElement, aim: CGPoint? = nil,
                      under: (frame: CGRect, title: String)? = nil) async -> PictureSeen? {
        guard AX.raw(win, kAXRoleAttribute).0 == .success, onScreen(t, win), (try? gate.enter(t.app, win, .read)) != nil,
              let frame = AX.frame(win) else { return nil }
        guard abs(frame.width - w.frame.width) < 2, abs(frame.height - w.frame.height) < 2 else {
            return PictureSeen(say: "The window changed size, so its picture can't be compared with the one before: take a shot.", changed: true)
        }
        await HandsCLI.nap(0.12)
        guard var image = try? await picture(of: win, t, frame: frame, maxSide: 2400), var now = dots(image, frame) else { return nil }
        var settled = false
        let t0 = Date()
        while Date().timeIntervalSince(t0) < Self.settleFor {
            await HandsCLI.nap(0.16)
            guard let next = try? await picture(of: win, t, frame: frame, maxSide: 2400), let nd = dots(next, frame),
                  let d = PictureChange.differ(now, nd) else { break }
            let still = PictureChange.places(d, without: w.moving, w: nd.w, h: nd.h).isEmpty
            image = next
            now = nd
            if still {
                settled = true
                break
            }
        }
        guard let diff = PictureChange.differ(w.before, now) else { return nil }
        let apart = w.moving == nil ? "" : " (What moves there by itself is left out.)"
        if let m = w.moving, m.count * 10 >= m.on.count * 6 {
            return PictureSeen(say: "Most of this window moves all the time, so what the step changed can't be told from pictures: take a shot.", changed: true)
        }
        // Dots → points in the window.
        let k = CGFloat(now.w) / max(frame.width, 1)
        var places = PictureChange.places(diff, without: w.moving, w: now.w, h: now.h)
            .map { CGRect(x: $0.minX / k, y: $0.minY / k, width: $0.width / k, height: $0.height / k) }
        // A point given from now on is a place in the window as it is now.
        pictures[AXKey(el: win)] = Picture(pixels: CGSize(width: image.width, height: image.height), size: frame.size, at: Date())
        var covered = ""
        if let under {
            let all = places.count
            places = Self.uncovered(places, by: under.frame)
            if places.count != all {
                covered = " (“\(ElementWalker.cut(under.title, 60))” lies over a part of this window now: what shows there is that window's, "
                    + "told with it on its own grid, and is left out here.)"
                if places.isEmpty {
                    return PictureSeen(say: "Nothing else in the picture of this window changed." + covered + apart, changed: true)
                }
            }
        }
        guard !places.isEmpty else {
            var none = PictureSeen(say: "Nothing in the picture of the window changed: the step did nothing that can be seen there, "
                                   + "and doing it again would do the same.\(apart)")
            // A click that did nothing was most likely beside what it was meant for: the agent is shown where it
            // went, close up, and can say how far off that is instead of guessing the whole point again.
            if let aim {
                let part = ScreenImage.around(aim, in: frame.size)
                let scale = CGFloat(image.width) / max(frame.width, 1)
                let crop = CGRect(x: part.minX * scale, y: part.minY * scale, width: part.width * scale, height: part.height * scale).integral
                if let cut = image.cropping(to: crop),
                   let ring = ScreenImage.ringed(cut, at: CGPoint(x: aim.x * scale - crop.minX, y: aim.y * scale - crop.minY), scale: scale) {
                    none.image = ring
                    none.box = CGRect(x: crop.minX / scale, y: crop.minY / scale, width: crop.width / scale, height: crop.height / scale)
                    none.aim = true
                    none.say += Self.aimNote
                }
            }
            return none
        }
        // Only where it changed is read again, when what it read before is known line by line.
        let after = await reading(of: image, frame: frame, was: w.moving == nil ? w.raw : nil, changed: places)
        keep(after, of: win, dots: now)
        let rows = assignSeen(after.texts, win: win, pid: t.pid)
        var union = places[0]
        for p in places.prefix(Self.maxPlaces) { union = union.union(p) }
        let area = places.reduce(0) { $0 + $1.width * $1.height }
        var out = PictureSeen(say: "", changed: true)
        let size = frame.size
        if area >= size.width * size.height * 0.45 {
            // A new screen: what it reads now, whole.
            out.say = "Most of the picture changed (another screen). It reads now:"
            out.lines = Self.seenLines(Array(rows.filter { $0.text.cell == nil }.prefix(60)) + rows.filter { $0.text.cell != nil }, in: size)
            if rows.contains(where: { $0.text.dim }) { out.lines.append("(" + Self.dimNote + ")") }
        } else {
            // What is read where the picture changed: a piece of text any part of which lies there (one digit of
            // a count that went up is a small place inside a longer piece).
            func inside(_ box: CGRect, _ place: CGRect) -> Bool {
                let both = box.intersection(place.insetBy(dx: -2, dy: -2))
                return !both.isNull && both.width >= 2 && both.height >= 2
            }
            for place in places.prefix(Self.maxPlaces) {
                // A tile with nothing on it counts as what was there, and as what is: a letter that came up on
                // one, one that turned another colour.
                let wasThere = (w.texts ?? []).filter { inside($0.box, place) && (!$0.text.isEmpty || $0.blank) }
                let was = wasThere.map { $0.blank ? Self.what($0) : $0.text }
                let has = rows.filter { inside($0.text.box, place) }
                let at = Self.onGrid(CGPoint(x: place.midX, y: place.midY), size)
                let listed = has.prefix(6).map { Self.seenLine($0.ref, $0.text, in: size) }.joined(separator: "; ")
                let old = wasThere.prefix(6).map { Self.what($0, cut: 40) }.joined(separator: ", ")
                if has.isEmpty && was.isEmpty {
                    out.lines.append("• at \(at): the drawing changed (nothing is read there)")
                } else if has.isEmpty {
                    out.lines.append("• at \(at): \(old) was read there, nothing is now")
                } else if w.texts == nil || was.isEmpty {
                    out.lines.append("• now \(listed)" + (w.texts == nil ? "" : " (nothing was read there before)"))
                } else if wasThere.map({ Self.norm(Self.what($0)) }).sorted() == has.map({ Self.norm(Self.what($0.text)) }).sorted() {
                    out.lines.append("• \(listed): reads the same, looks different (its colour, its face)")
                } else {
                    out.lines.append("• was \(old), now \(listed)")
                }
            }
            let n = places.count
            out.say = "The picture of the window changed in \(n) place\(n == 1 ? "" : "s")"
                + (n > Self.maxPlaces ? ", the \(Self.maxPlaces) largest listed" : "") + "."
        }
        if !settled { out.say += String(format: " It was still changing %.1f s after the step (an animation): a wait, then a shot, shows how it ends.", Self.settleFor) }
        out.say += covered + apart
        // A picture of the part that changed, with some room around it; of the whole window when that is most of it.
        var part = union.insetBy(dx: -18, dy: -18)
        if part.width < 240 { part = part.insetBy(dx: -(240 - part.width) / 2, dy: 0) }
        if part.height < 160 { part = part.insetBy(dx: 0, dy: -(160 - part.height) / 2) }
        part = part.intersection(CGRect(origin: .zero, size: size))
        let whole = part.width * part.height >= size.width * size.height * 0.45
        let scale = CGFloat(image.width) / max(size.width, 1)
        var cut: CGImage? = image
        if !whole {
            cut = image.cropping(to: CGRect(x: part.minX * scale, y: part.minY * scale, width: part.width * scale, height: part.height * scale).integral)
            out.box = part
        }
        if let c = cut {
            let side: CGFloat = whole ? 1280 : 1024
            let longest = CGFloat(max(c.width, c.height))
            if longest > side, let ctx = CGContext(data: nil, width: max(1, Int(CGFloat(c.width) * side / longest)), height: max(1, Int(CGFloat(c.height) * side / longest)),
                                                   bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                                   bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                ctx.interpolationQuality = .high
                ctx.draw(c, in: CGRect(x: 0, y: 0, width: ctx.width, height: ctx.height))
                cut = ctx.makeImage() ?? c
            }
        }
        out.image = cut
        return out
    }
}

// The checks of this file that need no window: run by --selftest-hands, and alone by --check-change.
extension PictureChange {
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func drawn(_ draw: (CGContext) -> Void) -> Middle.Dots? {
            guard let ctx = CGContext(data: nil, width: 400, height: 300, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
            ctx.translateBy(x: 0, y: 300)
            ctx.scaleBy(x: 1, y: -1)
            ctx.setFillColor(red: 0.1, green: 0.3, blue: 0.2, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: 400, height: 300))
            draw(ctx)
            return ctx.makeImage().flatMap { Middle.dots($0, part: CGRect(x: 0, y: 0, width: 400, height: 300), by: 1) }
        }
        func tile(_ c: CGContext, _ r: CGRect, _ grey: CGFloat) {
            c.setFillColor(red: grey, green: grey, blue: grey, alpha: 1)
            c.fill(r)
        }
        let a = CGRect(x: 60, y: 80, width: 30, height: 40), b = CGRect(x: 300, y: 200, width: 30, height: 40)
        let spinner = CGRect(x: 180, y: 20, width: 50, height: 50)
        guard let plain = drawn({ c in tile(c, a, 0.9); tile(c, b, 0.9); tile(c, spinner, 0.5) }),
              let same = drawn({ c in tile(c, a, 0.9); tile(c, b, 0.9); tile(c, spinner, 0.5) }),
              let one = drawn({ c in tile(c, a, 0.2); tile(c, b, 0.9); tile(c, spinner, 0.5) }),
              let two = drawn({ c in tile(c, a, 0.2); tile(c, b, 0.3); tile(c, spinner, 0.5) }),
              let spun = drawn({ c in tile(c, a, 0.9); tile(c, b, 0.9); tile(c, spinner, 0.8) }),
              let spunOne = drawn({ c in tile(c, a, 0.2); tile(c, b, 0.9); tile(c, spinner, 0.65) }) else {
            return [("pictures could be drawn", false, "")]
        }
        func found(_ x: Middle.Dots, _ y: Middle.Dots, mask: Blocks? = nil) -> [CGRect] {
            differ(x, y).map { places($0, without: mask, w: x.w, h: x.h) } ?? []
        }
        add("two pictures of the same thing differ nowhere", found(plain, same).isEmpty)
        let p1 = found(plain, one)
        add("one tile that changed is one place, where the tile is",
            p1.count == 1 && p1[0].insetBy(dx: -1, dy: -1).contains(a) && p1[0].width <= a.width + 16 && p1[0].height <= a.height + 16,
            note: "\(p1)")
        let p2 = found(plain, two)
        add("two tiles far apart are two places", p2.count == 2 && p2.contains { $0.intersects(a) } && p2.contains { $0.intersects(b) }, note: "\(p2)")
        // What moves by itself is known from two pictures before the act, and left out of what the act changed.
        let moving = differ(plain, spun).map(grown)
        add("what moves by itself is left out: only the tile is told", found(spun, spunOne, mask: moving).count == 1
            && found(spun, spunOne, mask: moving)[0].intersects(a), note: "\(found(spun, spunOne, mask: moving))")
        add("…and with nothing else changed, nothing is told", found(plain, spun, mask: moving).isEmpty)
        add("pictures of two sizes aren't compared", differ(plain, Middle.Dots(w: 8, h: 8, px: [UInt8](repeating: 0, count: 256))) == nil)
        // After a step only the places that changed are read again: each with the whole of any line it touches.
        func line(_ s: String, _ r: CGRect) -> SeenText { SeenText(text: s, box: r) }
        let lines = [line("Score: 5", CGRect(x: 40, y: 20, width: 120, height: 18)), line("Far away", CGRect(x: 600, y: 500, width: 90, height: 18))]
        let size = CGSize(width: 800, height: 600)
        let parts = HandsSession.parts(toRead: [CGRect(x: 150, y: 22, width: 8, height: 14)], lines: lines, in: size)
        add("a place that changed is read again with the whole line it is part of, and nothing far from it",
            parts.count == 1 && parts[0].contains(lines[0].box) && !parts[0].intersects(lines[1].box), note: "\(parts)")
        let joined = HandsSession.parts(toRead: [CGRect(x: 100, y: 100, width: 20, height: 20), CGRect(x: 130, y: 104, width: 20, height: 20),
                                                 CGRect(x: 700, y: 40, width: 20, height: 20)], lines: [], in: size)
        add("places beside each other are read as one part, one far off as another", joined.count == 2, note: "\(joined)")
        // Read that way, a picture reads as it does read whole.
        func page(_ score: String) -> CGImage? {
            guard let ctx = CGContext(data: nil, width: 1600, height: 600, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
            ctx.setFillColor(red: 0.08, green: 0.1, blue: 0.16, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: 1600, height: 600))
            func write(_ text: String, _ x: CGFloat, _ y: CGFloat) {
                let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 44, nil)
                let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [
                    NSAttributedString.Key(kCTFontAttributeName as String): font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 1, green: 1, blue: 1, alpha: 1),
                ]))
                ctx.textPosition = CGPoint(x: x, y: y)
                CTLineDraw(line, ctx)
            }
            write("Score: " + score, 80, 480)
            write("Lives: 3", 1100, 480)
            write("Press any key to go on", 420, 120)
            return ctx.makeImage()
        }
        if let a = page("5"), let b = page("6") {
            let half = CGSize(width: 800, height: 300)
            let was = HandsSession.lines(of: a, size: half)
            let whole = HandsSession.lines(of: b, size: half)
            // The digit is where the two pictures differ.
            let place = (Middle.dots(a, part: CGRect(x: 0, y: 0, width: 1600, height: 600), by: 2)).flatMap { da in
                Middle.dots(b, part: CGRect(x: 0, y: 0, width: 1600, height: 600), by: 2).flatMap { db in differ(da, db).map { places($0, without: nil, w: da.w, h: da.h) } }
            } ?? []
            let part = HandsSession.lines(of: b, size: half, was: was, changed: place)
            func told(_ t: [SeenText]) -> [String] { t.map { "\($0.text) @\(Int(($0.box.midX / 10).rounded())),\(Int(($0.box.midY / 10).rounded()))" }.sorted() }
            add("a picture read only where it changed reads as it does read whole",
                place.count == 1 && whole.contains { $0.text.contains("6") } && told(part) == told(whole) && was.contains { $0.text.contains("5") },
                note: "\(place.count) place(s); part \(told(part)); whole \(told(whole))")
        } else {
            add("pages of text could be drawn", false)
        }
        return out
    }

    static func checkCLI() {
        let all = checks()
        let failed = all.filter { !$0.ok }
        let report: [String: Any] = ["ok": failed.isEmpty, "passed": all.count - failed.count,
                                     "failed": failed.map { ["check": $0.name, "note": $0.note] }]
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
    }
}
