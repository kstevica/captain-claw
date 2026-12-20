import AppKit
import CoreGraphics
import Foundation

// Reading a window's text closely enough to point at it.
//
// A thing is pressed at the exact spot when it is pressed by what it says: the place of a label read here is
// its place in the window, to the point. A place a model reads off a picture is not (a tab or two off is
// common). So everything hangs on the label being read at all.
//
// The reader of lines works on the picture as a whole, at a size of its own: print that is small beside the
// window (a row of tabs, a toolbar, a status line) is read in part or not at all, and a dark window with
// little in it can come back as holding no text. The same print in a part of the picture, enlarged, is read.
// So a window is read whole and in parts, and the two are put together word by word: what a part read stands,
// and the whole fills in what no part held in one piece (a headline larger than a part, a word cut by an edge).

extension ScreenImage {
    /// How a picture is read closely: the most of the window one part shows (points), how far a part reaches
    /// into its neighbours, and how many dots a point is given at least when a part is read.
    enum Close {
        static let across: CGFloat = 900
        static let down: CGFloat = 560
        static let over: CGFloat = 36
        static let dots: CGFloat = 2.2
        static let most = 12
        /// The longest side a part is enlarged to.
        static let side: CGFloat = 2600
    }

    /// The parts a picture *pixels* large of something *points* large is read in, in the picture's pixels; none
    /// when it is read well enough whole (small, at two dots a point).
    static func parts(of pixels: CGSize, points: CGSize) -> [CGRect] {
        guard pixels.width >= 16, pixels.height >= 16, points.width >= 1, points.height >= 1 else { return [] }
        var cols = max(1, Int((points.width / Close.across).rounded(.up)))
        var rows = max(1, Int((points.height / Close.down).rounded(.up)))
        while cols * rows > Close.most {
            // Fewer along the way its parts are the smaller for their shape.
            let wide = points.width / CGFloat(cols) / Close.across, tall = points.height / CGFloat(rows) / Close.down
            if (wide <= tall && cols > 1) || rows == 1 { cols -= 1 } else { rows -= 1 }
        }
        let k = pixels.width / points.width
        if cols * rows == 1, k >= Close.dots - 0.3 { return [] }
        let whole = CGRect(origin: .zero, size: pixels)
        let w = pixels.width / CGFloat(cols), h = pixels.height / CGFloat(rows)
        let over = Close.over * k
        var out: [CGRect] = []
        for r in 0..<rows {
            for c in 0..<cols {
                out.append(CGRect(x: CGFloat(c) * w - over, y: CGFloat(r) * h - over, width: w + 2 * over, height: h + 2 * over)
                    .intersection(whole).integral.intersection(whole))
            }
        }
        return out
    }

    /// How much a part *size* pixels large, of a picture with *dots* a point, is enlarged to be read.
    static func enlarged(_ size: CGSize, dots: CGFloat) -> CGFloat {
        let want = max(1, Close.dots / max(dots, 0.1))
        let room = Close.side / max(size.width, size.height, 1)
        return max(1, min(want, room, 3))
    }

    private static func larger(_ image: CGImage, by k: CGFloat) -> CGImage {
        guard k > 1.05 else { return image }
        let w = Int(CGFloat(image.width) * k), h = Int(CGFloat(image.height) * k)
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return image }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage() ?? image
    }

    /// A line read in a part (boxes as shares of the part) as a line of the whole picture (shares of it), without
    /// the words an edge of the part cuts through: those are whole in the part next to it. Nil when nothing is left.
    static func placed(_ line: SeenText, part: CGRect, in pixels: CGSize) -> SeenText? {
        // An edge of the part that is no edge of the picture cuts what touches it.
        let eps: CGFloat = 3
        let cutLeft = part.minX > 0.5, cutTop = part.minY > 0.5
        let cutRight = part.maxX < pixels.width - 0.5, cutBottom = part.maxY < pixels.height - 0.5
        func cut(_ r: CGRect) -> Bool {
            let x0 = r.minX * part.width, x1 = r.maxX * part.width, y0 = r.minY * part.height, y1 = r.maxY * part.height
            return (cutLeft && x0 <= eps) || (cutRight && x1 >= part.width - eps) || (cutTop && y0 <= eps) || (cutBottom && y1 >= part.height - eps)
        }
        func whole(_ r: CGRect) -> CGRect {
            CGRect(x: (part.minX + r.minX * part.width) / pixels.width, y: (part.minY + r.minY * part.height) / pixels.height,
                   width: r.width * part.width / pixels.width, height: r.height * part.height / pixels.height)
        }
        guard !line.words.isEmpty else { return cut(line.box) ? nil : SeenText(text: line.text, box: whole(line.box)) }
        let kept = line.words.filter { !cut($0.box) }
        guard !kept.isEmpty else { return nil }
        if kept.count == line.words.count {
            var out = line
            out.box = whole(line.box)
            for i in out.words.indices { out.words[i].box = whole(out.words[i].box) }
            return out
        }
        return made(of: kept.map { SeenWord(text: $0.text, box: whole($0.box), range: $0.range) })
    }

    /// A line of *words* (in their order across): its text, its box, each word's place in the text.
    static func made(of words: [SeenWord]) -> SeenText? {
        guard let first = words.first else { return nil }
        let text = words.map(\.text).joined(separator: " ")
        var box = first.box
        var out: [SeenWord] = []
        var at = text.startIndex
        for w in words {
            box = box.union(w.box)
            let end = text.index(at, offsetBy: w.text.count, limitedBy: text.endIndex) ?? text.endIndex
            out.append(SeenWord(text: w.text, box: w.box, range: at..<end))
            at = end < text.endIndex ? text.index(after: end) : end
        }
        return SeenText(text: text, box: box, words: out)
    }

    /// Are two boxes the same thing read twice (most of the smaller one lies in the other)?
    static func same(_ a: CGRect, _ b: CGRect) -> Bool {
        let both = a.intersection(b)
        guard !both.isNull, both.width > 0, both.height > 0 else { return false }
        return both.width * both.height >= min(a.width * a.height, b.width * b.height) * 0.5
    }

    private static func row(_ a: CGRect, _ b: CGRect) -> Bool {
        min(a.maxY, b.maxY) - max(a.minY, b.minY) >= min(a.height, b.height) * 0.5
    }

    /// What a picture reads as, from what its parts read (*parts*, placed in the whole) and what it read *whole*:
    /// a line two parts both hold is one line with the words of both, and of the whole reading only the words
    /// no part read are added.
    static func joined(parts: [SeenText], whole: [SeenText]) -> [SeenText] {
        var out: [SeenText] = []
        func spans(_ t: SeenText) -> [CGRect] { t.words.isEmpty ? [t.box] : t.words.map(\.box) }
        for line in parts.sorted(by: { $0.box.width > $1.box.width }) {
            // The same line, read by the part next door: one line, each word once.
            if let i = out.firstIndex(where: { row($0.box, line.box) && $0.box.intersects(line.box) && !$0.words.isEmpty && !line.words.isEmpty }) {
                let have = out[i].words
                let new = line.words.filter { w in !have.contains { same($0.box, w.box) } }
                // Words that overlap ones already there without being them: the line is another reading of the
                // same place, and the wider one (taken first) stands.
                let clash = new.contains { w in have.contains { $0.box.intersects(w.box.insetBy(dx: w.box.width * 0.15, dy: 0)) } }
                if !new.isEmpty, !clash, let both = made(of: (have + new).sorted { $0.box.minX < $1.box.minX }) { out[i] = both }
                continue
            }
            if out.contains(where: { same($0.box, line.box) }) { continue }
            out.append(line)
        }
        let read = out.flatMap(spans)
        for line in whole {
            guard !line.words.isEmpty else {
                if !read.contains(where: { same($0, line.box) }) && !out.contains(where: { $0.box.intersects(line.box) && row($0.box, line.box) }) { out.append(line) }
                continue
            }
            // Runs of words nothing else read, each a line of its own.
            var run: [SeenWord] = []
            func close() {
                if let made = made(of: run) { out.append(made) }
                run = []
            }
            for w in line.words {
                if read.contains(where: { same($0, w.box) || ($0.intersects(w.box) && row($0, w.box)) }) { close() } else { run.append(w) }
            }
            close()
        }
        return out
    }

    /// The text in *image*, a picture of something *points* large, with where each piece is (shares of the
    /// picture): read whole and in enlarged parts, so that small print is read too.
    static func textLines(_ image: CGImage, points: CGSize, mode: String = "accurate") -> [SeenText] {
        let pixels = CGSize(width: image.width, height: image.height)
        let plan = mode == "accurate" ? parts(of: pixels, points: points) : []
        guard !plan.isEmpty else { return textLines(image, mode: mode) }
        let dots = pixels.width / max(points.width, 1)
        // One part that is the whole picture: read once, enlarged (a box is a share of the picture either way).
        if plan.count == 1 { return textLines(larger(image, by: enlarged(pixels, dots: dots)), mode: mode) }
        var got = [[SeenText]](repeating: [], count: plan.count + 1)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: plan.count + 1) { i in
            var lines: [SeenText] = []
            if i == plan.count {
                lines = textLines(image, mode: mode)
            } else if let cut = image.cropping(to: plan[i]) {
                let big = larger(cut, by: enlarged(plan[i].size, dots: dots))
                lines = textLines(big, mode: mode).compactMap { placed($0, part: plan[i], in: pixels) }
            }
            lock.lock()
            got[i] = lines
            lock.unlock()
        }
        return joined(parts: Array(got[..<plan.count].joined()), whole: got[plan.count])
    }
}

// ── Where a click went ──

extension ScreenImage {
    /// The part of a window *size* points large shown around a point of it: wide enough to hold what is beside it.
    static func around(_ p: CGPoint, in size: CGSize, width: CGFloat = 360, height: CGFloat = 220) -> CGRect {
        let w = min(width, size.width), h = min(height, size.height)
        let x = min(max(p.x - w / 2, 0), max(size.width - w, 0)), y = min(max(p.y - h / 2, 0), max(size.height - h, 0))
        return CGRect(x: x, y: y, width: w, height: h)
    }

    /// *image* (top-left origin, *scale* pixels a point) with a ring drawn around *p* (pixels): hollow, so what
    /// is at the very spot stays visible, with a tick on each side.
    static func ringed(_ image: CGImage, at p: CGPoint, scale: CGFloat) -> CGImage? {
        let w = image.width, h = image.height
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        let c = CGPoint(x: p.x, y: CGFloat(h) - p.y)
        let r = max(7, 8 * scale), tick = max(6, 7 * scale), gap = max(2, 2 * scale)
        func draw(_ colour: CGColor, _ width: CGFloat) {
            ctx.setStrokeColor(colour)
            ctx.setLineWidth(width)
            ctx.strokeEllipse(in: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2))
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                ctx.move(to: CGPoint(x: c.x + dx * (r + gap), y: c.y + dy * (r + gap)))
                ctx.addLine(to: CGPoint(x: c.x + dx * (r + gap + tick), y: c.y + dy * (r + gap + tick)))
            }
            ctx.strokePath()
        }
        // White under magenta: seen on a dark window and on a light one.
        draw(CGColor(red: 1, green: 1, blue: 1, alpha: 1), max(3.5, 3.5 * scale))
        draw(CGColor(red: 0.86, green: 0.0, blue: 0.55, alpha: 1), max(1.8, 1.8 * scale))
        return ctx.makeImage()
    }
}

// ── A part of a window to picture ──

extension HandsSession {
    /// The widest a part's picture may be for its height (and the tallest for its width): a strip thinner than
    /// that is a shape many models read badly, with points far off.
    nonisolated static let partShape: CGFloat = 4

    /// *part* of a window *size* points large, made no thinner than partShape allows: grown around its middle,
    /// kept inside the window.
    nonisolated static func shaped(_ part: CGRect, in size: CGSize) -> CGRect {
        var p = part
        if p.width > p.height * partShape {
            let h = min(size.height, p.width / partShape)
            p = CGRect(x: p.minX, y: min(max(p.midY - h / 2, 0), max(size.height - h, 0)), width: p.width, height: h)
        } else if p.height > p.width * partShape {
            let w = min(size.width, p.height / partShape)
            p = CGRect(x: min(max(p.midX - w / 2, 0), max(size.width - w, 0)), y: p.minY, width: w, height: p.height)
        }
        return p
    }

    /// How much a part's picture, *pixels* large, is made smaller to go to a model: by how much it holds, not by
    /// its longer side (a wide part keeps its detail). *side*: the longer side asked for a whole picture.
    nonisolated static func fit(part pixels: CGSize, side: CGFloat) -> CGFloat {
        let room = side * side * 0.64
        let byArea = (room / max(pixels.width * pixels.height, 1)).squareRoot()
        let byside = 2400 / max(pixels.width, pixels.height, 1)
        return min(1, byArea, byside)
    }

    /// The words of *t* that say *want* (normalised), when it is those words in a row inside a longer piece:
    /// their own box. The whole piece's box when it says just that; nil when it doesn't say it.
    nonisolated static func spot(of want: String, in t: SeenText) -> CGRect? {
        let n = norm(t.text)
        guard !want.isEmpty else { return nil }
        if n == want { return t.box }
        let tokens = want.split(separator: " ").map(String.init)
        let words = t.words.map { norm($0.text) }
        if !tokens.isEmpty, words.count >= tokens.count {
            for i in 0...(words.count - tokens.count) where Array(words[i..<(i + tokens.count)]) == tokens {
                var box = t.words[i].box
                for w in t.words[(i + 1)..<(i + tokens.count)] { box = box.union(w.box) }
                return box
            }
        }
        // Words without boxes of their own: the piece is all there is to point at.
        return t.words.isEmpty && n.split(separator: " ").contains(Substring(want)) ? t.box : nil
    }
}

// The checks of this file that need no window: run alone by --check-aim.
extension ScreenImage {
    static func aimChecks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }

        // The parts a picture is read in.
        let big = parts(of: CGSize(width: 2400, height: 1505), points: CGSize(width: 1600, height: 1003))
        var covered = true
        for y in stride(from: 0, to: 1505, by: 37) { for x in stride(from: 0, to: 2400, by: 41) where !big.contains(where: { $0.contains(CGPoint(x: x, y: y)) }) { covered = false } }
        add("a large window is read in parts that cover all of it", big.count == 4 && covered, note: "\(big)")
        add("…each reaching into the next", big.count == 4 && big[0].maxX - big[1].minX >= 2 * Close.over * 1.5 - 2, note: "\(big)")
        add("a small window at two dots a point is read whole", parts(of: CGSize(width: 1200, height: 800), points: CGSize(width: 600, height: 400)).isEmpty)
        add("a small window at one dot a point is read enlarged",
            parts(of: CGSize(width: 600, height: 400), points: CGSize(width: 600, height: 400)).count == 1
                && abs(enlarged(CGSize(width: 600, height: 400), dots: 1) - Close.dots) < 0.01)
        add("a very large window is never read in more parts than the most",
            parts(of: CGSize(width: 5120, height: 2880), points: CGSize(width: 5120, height: 2880)).count <= Close.most)

        // A line of a part, placed in the whole.
        func word(_ s: String, _ x: CGFloat, _ w: CGFloat) -> SeenWord { SeenWord(text: s, box: CGRect(x: x, y: 0.4, width: w, height: 0.1), range: s.startIndex..<s.endIndex) }
        let pixels = CGSize(width: 2000, height: 1000)
        let left = CGRect(x: 0, y: 0, width: 1100, height: 1000), right = CGRect(x: 900, y: 0, width: 1100, height: 1000)
        // "File Edit Render" in the left part, "Render" cut by its right edge; "Edit Render Window" in the right one, "Edit" cut by its left edge.
        let a = placed(SeenText(text: "File Edit Render", box: CGRect(x: 0.5, y: 0.4, width: 0.5, height: 0.1),
                                words: [word("File", 0.5, 0.1), word("Edit", 0.84, 0.08), word("Render", 0.93, 0.07)]), part: left, in: pixels)
        let b = placed(SeenText(text: "Edit Render Window", box: CGRect(x: 0, y: 0.4, width: 0.5, height: 0.1),
                                words: [word("Edit", 0.0, 0.094), word("Render", 0.112, 0.1), word("Window", 0.3, 0.12)]), part: right, in: pixels)
        add("a word an inner edge cuts is left to the part next door", a?.text == "File Edit" && b?.text == "Render Window", note: "\(a?.text ?? "nil") / \(b?.text ?? "nil")")
        add("a word keeps its place in the whole picture", a.map { abs($0.words[0].box.minX - 0.275) < 0.001 && abs($0.words[0].box.width - 0.055) < 0.001 } ?? false,
            note: "\(a?.words.first?.box ?? .zero)")
        add("a line at the picture's own edge loses nothing",
            placed(SeenText(text: "Go", box: CGRect(x: 0, y: 0, width: 0.1, height: 0.1), words: [word("Go", 0, 0.1)]), part: left, in: pixels)?.text == "Go")
        // Two parts that both hold some of a line: one line, each word once.
        func line(_ ws: [(String, CGFloat, CGFloat)]) -> SeenText {
            made(of: ws.map { SeenWord(text: $0.0, box: CGRect(x: $0.1, y: 0.4, width: $0.2, height: 0.02), range: $0.0.startIndex..<$0.0.endIndex) })!
        }
        let both = joined(parts: [line([("File", 0.10, 0.04), ("Edit", 0.16, 0.04), ("Render", 0.22, 0.06)]),
                                  line([("Render", 0.221, 0.06), ("Window", 0.30, 0.07), ("Help", 0.39, 0.04)])], whole: [])
        add("a line two parts hold is one line, each word once", both.count == 1 && both[0].text == "File Edit Render Window Help", note: "\(both.map(\.text))")
        let filled = joined(parts: [line([("File", 0.10, 0.04)])], whole: [line([("File", 0.101, 0.04), ("Headline", 0.5, 0.2)])])
        add("of the whole reading only what no part read is added", filled.map(\.text).sorted() == ["File", "Headline"], note: "\(filled.map(\.text))")
        let twice = joined(parts: [line([("Layout", 0.10, 0.04)]), line([("Layout", 0.1005, 0.04)])], whole: [line([("Layout", 0.10, 0.04)])])
        add("the same label read three times is one label", twice.count == 1, note: "\(twice.map(\.text))")

        // A name inside a longer piece is its own words' place.
        let menu = line([("Edit", 0.10, 0.04), ("Render", 0.16, 0.06), ("Window", 0.24, 0.07), ("Help", 0.33, 0.04)])
        let help = HandsSession.spot(of: "help", in: menu)
        add("a name inside a longer piece is where its own words are", help.map { abs($0.midX - 0.35) < 0.001 } ?? false, note: "\(help ?? .zero)")
        let two = HandsSession.spot(of: "render window", in: menu)
        add("…two words in a row too", two.map { abs($0.minX - 0.16) < 0.001 && abs($0.maxX - 0.31) < 0.001 } ?? false, note: "\(two ?? .zero)")
        add("…part of a word is no match", HandsSession.spot(of: "rend", in: menu) == nil)
        add("…a piece that says just that is its whole box", HandsSession.spot(of: "edit render window help", in: menu) == menu.box)

        // A part to picture.
        let size = CGSize(width: 1600, height: 1000)
        let strip = HandsSession.shaped(CGRect(x: 0, y: 0, width: 1600, height: 60), in: size)
        add("a strip across the window is grown to a readable shape, inside the window",
            strip == CGRect(x: 0, y: 0, width: 1600, height: 400), note: "\(strip)")
        let low = HandsSession.shaped(CGRect(x: 0, y: 960, width: 1600, height: 40), in: size)
        add("…at the bottom it grows upwards", low == CGRect(x: 0, y: 600, width: 1600, height: 400), note: "\(low)")
        let fine = CGRect(x: 300, y: 200, width: 400, height: 300)
        add("a part of an ordinary shape is left as it is", HandsSession.shaped(fine, in: size) == fine)
        add("a column is grown sideways", HandsSession.shaped(CGRect(x: 1560, y: 0, width: 40, height: 1000), in: size) == CGRect(x: 1350, y: 0, width: 250, height: 1000))
        add("a small part goes at full detail", HandsSession.fit(part: CGSize(width: 960, height: 600), side: 1280) == 1)
        let wide = HandsSession.fit(part: CGSize(width: 3200, height: 800), side: 1280)
        add("a wide part keeps more detail than its longer side alone would leave it", wide * 3200 > 1280 && wide * 3200 <= 2400.5, note: "\(wide)")

        // Where a click went.
        let near = around(CGPoint(x: 800, y: 500), in: size), corner = around(CGPoint(x: 5, y: 5), in: size)
        add("the close-up of a click has the click in its middle", abs(near.midX - 800) < 0.5 && abs(near.midY - 500) < 0.5)
        add("…and stays inside the window at a corner", corner.minX == 0 && corner.minY == 0 && corner.contains(CGPoint(x: 5, y: 5)))
        if let ctx = CGContext(data: nil, width: 200, height: 120, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
            ctx.setFillColor(CGColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: 200, height: 120))
            if let plain = ctx.makeImage(), let ring = ringed(plain, at: CGPoint(x: 60, y: 30), scale: 1),
               let d = Middle.dots(ring, part: CGRect(x: 0, y: 0, width: 200, height: 120), by: 1) {
                func dot(_ x: Int, _ y: Int) -> (Int, Int, Int) { let i = (y * d.w + x) * 4; return (Int(d.px[i]), Int(d.px[i + 1]), Int(d.px[i + 2])) }
                let centre = dot(60, 30), on = dot(68, 30), far = dot(150, 90)
                add("the ring is drawn around the spot, and the spot itself is left as it was",
                    centre.0 < 60 && on.0 > 150 && far.0 < 60, note: "centre \(centre) ring \(on) far \(far)")
            } else {
                add("a ring could be drawn", false)
            }
        }

        // Small dim print in a dark window with little else in it: read, each label where it is.
        let names = ["Outline", "Drafting", "Figures", "Margins", "Captions", "Indexing", "Footnotes", "Printing"]
        let pts = CGSize(width: 1600, height: 1000)
        if let ctx = CGContext(data: nil, width: 2400, height: 1500, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
            ctx.setFillColor(CGColor(red: 0.11, green: 0.11, blue: 0.11, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: 2400, height: 1500))
            let font = CTFontCreateWithName("Helvetica" as CFString, 16.5, nil)
            var x: CGFloat = 240
            var mids: [String: CGFloat] = [:]
            for n in names {
                let l = CTLineCreateWithAttributedString(NSAttributedString(string: n, attributes: [
                    NSAttributedString.Key(kCTFontAttributeName as String): font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 0.62, green: 0.62, blue: 0.62, alpha: 1),
                ]))
                ctx.textPosition = CGPoint(x: x, y: 1500 - 50)
                CTLineDraw(l, ctx)
                let w = CGFloat(CTLineGetTypographicBounds(l, nil, nil, nil))
                mids[n] = (x + w / 2) / 2400
                x += w + 34
            }
            if let page = ctx.makeImage() {
                let whole = textLines(page).flatMap { Geometry.pieces($0) }
                let close = textLines(page, points: pts).flatMap { Geometry.pieces($0) }
                func found(_ lines: [SeenText]) -> [String] {
                    names.filter { n in
                        lines.contains { t in HandsSession.spot(of: HandsSession.norm(n), in: t).map { abs($0.midX - (mids[n] ?? -1)) < 0.006 } ?? false }
                    }
                }
                let got = found(close)
                add("small dim labels in a dark window are all read, each at its own place (to 0.6% of the width)", got.count == names.count,
                    note: "close \(got.count)/\(names.count), whole \(found(whole).count)/\(names.count); missing \(names.filter { !got.contains($0) })")
            }
        } else {
            add("a page of labels could be drawn", false)
        }
        return out
    }

    static func aimCheckCLI() {
        let all = aimChecks() + HandsSession.twoPlacesChecks() + Synth.keyChecks() + LiveView.checks() + ActivityLog.checks()
            + RTMP.checks() + StageMixer.checks() + Stage.checks() + GoLive.checks() + PanelSize.checks() + Wheel.checks() + SettingsPage.checks() + SettingsText.checks() + AgentPointer.checks()
            + AgentList.checks() + MainActor.assumeIsolated { AgentMenuController.checks() }
        let failed = all.filter { !$0.ok }
        let report: [String: Any] = ["ok": failed.isEmpty, "passed": all.count - failed.count,
                                     "failed": failed.map { ["check": $0.name, "note": $0.note] },
                                     "notes": all.filter { !$0.note.isEmpty && $0.ok }.map { ["check": $0.name, "note": $0.note] }]
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
    }
}
