import CoreGraphics
import Foundation
import ImageIO

// The middle of a button that is only drawn (a game, a canvas, a remote
// screen). A point an agent reads off a picture is often a few pixels beside
// the button, or on its very edge, where a click does nothing. A button is
// told by its label: the words sit on a patch of one colour that ends on
// every side close by. A click meant for it goes to the middle of that patch.

enum Middle {
    /// A part of a picture, shrunk to about one dot per point, as red-green-blue.
    struct Dots {
        let w: Int
        let h: Int
        var px: [UInt8]

        func at(_ x: Int, _ y: Int) -> (Int, Int, Int) {
            let i = (y * w + x) * 4
            return (Int(px[i]), Int(px[i + 1]), Int(px[i + 2]))
        }
    }

    /// How far two colours may be apart and still be one face: first as close as a flat button on a page that
    /// is nearly its colour needs, then as far as a face with a lit edge or a shader's lines over it needs.
    static let tolerances = [16, 40]

    /// *part* of *image* (in its pixels), drawn *by* times smaller.
    static func dots(_ image: CGImage, part: CGRect, by: Int) -> Dots? {
        let r = part.integral.intersection(CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard r.width >= 4, r.height >= 4, let cut = image.cropping(to: r) else { return nil }
        let w = max(1, Int(r.width) / max(by, 1)), h = max(1, Int(r.height) / max(by, 1))
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let ok: Bool = buf.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.interpolationQuality = .medium
            ctx.draw(cut, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? Dots(w: w, h: h, px: buf) : nil
    }

    /// The face of the button *label* is written on, in *d*'s dots: the patch of the colour around the label,
    /// when it ends on every side inside *d*. Nil for words that aren't on such a patch (a line of a page, a
    /// title on a panel, a caption over a picture).
    static func face(of label: CGRect, in d: Dots) -> CGRect? {
        let l = label.integral
        guard l.width >= 3, l.height >= 4 else { return nil }
        // The colour is read right at the words and a little further out: large words nearly fill their
        // button, so "a little further out" is already off it; small ones have a blur around them.
        for tolerance in tolerances {
            var best: CGRect?
            for gap in Set([1, max(2, Int(l.height * 0.2))]).sorted() {
                guard let f = face(of: l, in: d, gap: gap, tolerance: tolerance) else { continue }
                // Of a button on a small panel, the button is the inner patch.
                if best == nil || f.width * f.height < best!.width * best!.height { best = f }
            }
            if let best { return best }
        }
        return nil
    }

    private static func face(of l: CGRect, in d: Dots, gap: Int, tolerance: Int) -> CGRect? {
        let x0 = Int(l.minX) - gap, x1 = Int(l.maxX) + gap - 1, y0 = Int(l.minY) - gap, y1 = Int(l.maxY) + gap - 1
        guard x0 >= 1, y0 >= 1, x1 < d.w - 1, y1 < d.h - 1, x1 > x0, y1 > y0 + 1 else { return nil }
        var ring: [(Int, Int)] = []
        for x in x0...x1 { ring.append((x, y0)); ring.append((x, y1)) }
        for y in (y0 + 1)..<y1 { ring.append((x0, y)); ring.append((x1, y)) }
        func median(_ pick: ((Int, Int, Int)) -> Int) -> Int {
            let v = ring.map { pick(d.at($0.0, $0.1)) }.sorted()
            return v[v.count / 2]
        }
        let face = (median { $0.0 }, median { $0.1 }, median { $0.2 })
        func same(_ x: Int, _ y: Int) -> Bool {
            let c = d.at(x, y)
            return abs(c.0 - face.0) <= tolerance && abs(c.1 - face.1) <= tolerance && abs(c.2 - face.2) <= tolerance
        }
        let seeds = ring.filter { same($0.0, $0.1) }
        // Words over a picture or a pattern have no one colour around them.
        guard seeds.count * 10 >= ring.count * 6 else { return nil }
        // Everything of that colour that hangs together with it.
        var seen = [Bool](repeating: false, count: d.w * d.h)
        var stack = seeds
        for s in seeds { seen[s.1 * d.w + s.0] = true }
        var minX = d.w, maxX = -1, minY = d.h, maxY = -1, count = 0
        while let (x, y) = stack.popLast() {
            // It runs out of the part looked at: a panel or a page, not a button.
            if x == 0 || y == 0 || x == d.w - 1 || y == d.h - 1 { return nil }
            count += 1
            minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] where !seen[ny * d.w + nx] && same(nx, ny) {
                seen[ny * d.w + nx] = true
                stack.append((nx, ny))
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        let box = CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
        // The words lie in it, and it is a filled shape (the letters themselves are holes in it).
        guard box.insetBy(dx: -1, dy: -1).contains(l), box.height >= l.height * 1.15 else { return nil }
        var holes = 0
        for y in Int(l.minY)..<Int(l.maxY) { for x in Int(l.minX)..<Int(l.maxX) where !seen[y * d.w + x] { holes += 1 } }
        guard Double(count + holes) >= Double(box.width * box.height) * 0.6 else { return nil }
        return box
    }

    /// The words of one button: *i* and what is written with it on the face, on its line or right under or over it.
    /// Nil when the face also holds words apart from those (a panel with several things on it, a drawn menu).
    static func words(of i: Int, on face: CGRect, labels: [CGRect]) -> CGRect? {
        let inside = labels.indices.filter { face.contains(CGPoint(x: labels[$0].midX, y: labels[$0].midY)) || $0 == i }
        func together(_ a: CGRect, _ b: CGRect) -> Bool {
            let h = min(a.height, b.height)
            let overY = min(a.maxY, b.maxY) - max(a.minY, b.minY), overX = min(a.maxX, b.maxX) - max(a.minX, b.minX)
            // On one line, a word's width or so apart; or one under the other, as close as lines of one text.
            if overY > h * 0.5 { return -overX < max(a.height, b.height) * 2.5 }
            return overX > 0 && -overY < h * 0.35
        }
        var group: Set<Int> = [i]
        var grew = true
        while grew {
            grew = false
            for j in inside where !group.contains(j) && group.contains(where: { together(labels[$0], labels[j]) }) {
                group.insert(j)
                grew = true
            }
        }
        guard group.count == inside.count else { return nil }
        return group.map { labels[$0] }.reduce(labels[i]) { $0.union($1) }
    }

    /// How far around a label its button is looked for, in the label's own measure.
    static func room(_ label: CGRect) -> CGRect {
        label.insetBy(dx: -(label.height * 3 + 8), dy: -(label.height * 2.5 + 8))
    }

    /// How far beside a button a point still means it.
    static func beside(_ face: CGRect, reach: CGFloat) -> CGFloat {
        min(max(min(face.width, face.height) * 0.35, 6), reach)
    }

    /// Is it one backdrop all the way from *p* to the *face* nearest to it (both in *d*'s dots)?
    static func clear(from p: CGPoint, to face: CGRect, in d: Dots) -> Bool {
        let x = Int(p.x.rounded()), y = Int(p.y.rounded())
        guard x >= 0, y >= 0, x < d.w, y < d.h else { return false }
        let tx = min(max(p.x, face.minX), face.maxX - 1), ty = min(max(p.y, face.minY), face.maxY - 1)
        let far = max(abs(tx - p.x), abs(ty - p.y))
        // The last dots before the face are its edge: a blend of the two colours.
        let steps = Int(far) - 2
        guard steps > 0 else { return true }
        let first = d.at(x, y)
        for k in 1...steps {
            let t = CGFloat(k) / far
            let sx = min(max(Int((p.x + (tx - p.x) * t).rounded()), 0), d.w - 1), sy = min(max(Int((p.y + (ty - p.y) * t).rounded()), 0), d.h - 1)
            let c = d.at(sx, sy)
            if abs(c.0 - first.0) > 40 || abs(c.1 - first.1) > 40 || abs(c.2 - first.2) > 40 { return false }
        }
        return true
    }

    struct Found: Equatable {
        /// The middle of the button, and its face; in the same measure as the labels.
        let middle: CGPoint
        let face: CGRect
        /// Which label it was told by.
        let label: Int
    }

    /// The button a click at *p* is meant for: the one *p* is on, else the nearest it is just beside.
    /// *labels* and *p* are in points from the picture's top-left corner; *scale* is the picture's pixels per point.
    static func button(at p: CGPoint, labels: [CGRect], in image: CGImage, scale: CGFloat, reach: CGFloat = 20) -> Found? {
        choice(at: p, labels: labels, in: image, scale: scale, reach: reach).found
    }

    /// The same, and whether *p* is on the edge between two buttons (then none is given: which is meant can't be told).
    static func choice(at p: CGPoint, labels: [CGRect], in image: CGImage, scale: CGFloat, reach: CGFloat = 20) -> (found: Found?, between: Bool) {
        guard scale > 0 else { return (nil, false) }
        let by = max(1, Int(scale.rounded()))
        var all: [(face: CGRect, off: CGFloat)] = []
        var best: (found: Found, off: CGFloat)?
        for (i, label) in labels.enumerated() where label.height >= 5 && label.height <= 90 {
            let around = room(label).insetBy(dx: -reach, dy: -reach)
            guard around.contains(p) else { continue }
            // The part of the picture around the label, in its pixels, then about a dot per point.
            let part = CGRect(x: around.minX * scale, y: around.minY * scale, width: around.width * scale, height: around.height * scale)
            let cut = part.integral.intersection(CGRect(x: 0, y: 0, width: image.width, height: image.height))
            guard let d = dots(image, part: cut, by: by) else { continue }
            let kx = CGFloat(d.w) / max(cut.width, 1), ky = CGFloat(d.h) / max(cut.height, 1)
            let inDots = CGRect(x: (label.minX * scale - cut.minX) * kx, y: (label.minY * scale - cut.minY) * ky,
                                width: label.width * scale * kx, height: label.height * scale * ky)
            guard let f = face(of: inDots, in: d) else { continue }
            let found = CGRect(x: (f.minX / kx + cut.minX) / scale, y: (f.minY / ky + cut.minY) / scale,
                               width: f.width / kx / scale, height: f.height / ky / scale)
            let off = max(0, max(found.minX - p.x, p.x - found.maxX, found.minY - p.y, p.y - found.maxY))
            guard off <= beside(found, reach: reach) else { continue }
            // A button's words are in its middle; words at a panel's side are a title or a caption.
            guard let words = words(of: i, on: found, labels: labels),
                  abs(words.midX - found.midX) <= found.width * 0.3, abs(words.midY - found.midY) <= found.height * 0.3 else { continue }
            all.append((found, off))
            // Beside it, with nothing else in between: a point on another thing next to the button is that thing.
            if off > 0 {
                let from = CGPoint(x: (p.x * scale - cut.minX) * kx, y: (p.y * scale - cut.minY) * ky)
                guard clear(from: from, to: f, in: d) else { continue }
            }
            let better = best.map { off < $0.off || (off == $0.off && found.width * found.height < $0.found.face.width * $0.found.face.height) } ?? true
            if better {
                best = (Found(middle: CGPoint(x: found.midX, y: found.midY), face: found, label: i), off)
            }
        }
        // Beside two of them, about as near to each: on the edge between two keys (whatever is drawn in the gap).
        if let nearest = all.min(by: { $0.off < $1.off }), nearest.off > 0,
           all.contains(where: { !$0.face.intersects(nearest.face) && $0.off - nearest.off < 2.5 }) { return (nil, true) }
        return (best?.found, false)
    }

    /// --middle <picture> [x y]…: the buttons found in a picture file, and where a click at each point would go
    /// (debug builds). The picture is taken as a window of its own size.
    static func cli(_ args: [String]) {
        guard let i = args.firstIndex(of: "--middle"), i + 1 < args.count,
              let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[i + 1]) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            FileHandle.standardError.write(Data("--middle <picture> [x y]…\n".utf8))
            exit(2)
        }
        // --points <width>: the picture is of a window that many points wide (the app reads one at about two
        // pixels a point); without it, a pixel is a point.
        var scale: CGFloat = 1
        if let k = args.firstIndex(of: "--points"), k + 1 < args.count, let pts = Double(args[k + 1]), pts > 0 {
            scale = CGFloat(image.width) / CGFloat(pts)
        }
        let w = CGFloat(image.width) / scale, h = CGFloat(image.height) / scale
        var texts: [SeenText] = []
        let r0 = Date()
        // --plain: read whole only, as a picture with no size in points is.
        let read = args.contains("--plain") ? ScreenImage.textLines(image) : ScreenImage.textLines(image, points: CGSize(width: w, height: h))
        let readMs = Int(Date().timeIntervalSince(r0) * 1000)
        for var line in read {
            func points(_ r: CGRect) -> CGRect { CGRect(x: r.minX * w, y: r.minY * h, width: r.width * w, height: r.height * h) }
            line.box = points(line.box)
            for k in line.words.indices { line.words[k].box = points(line.words[k].box) }
            texts += Geometry.pieces(line)
        }
        var out: [String: Any] = [:]
        let t0 = Date()
        if !args.contains("--whole") { texts = Keys.sorted(texts, in: image, scale: scale) }
        out["sort_ms"] = Int(Date().timeIntervalSince(t0) * 1000)
        out["read_ms"] = readMs
        // A second time, as for a window that changed a little: the faces seen before aren't read again.
        let t1 = Date()
        if !args.contains("--whole") { _ = Keys.sorted(read.isEmpty ? [] : texts.filter { $0.cell == nil && $0.look == nil }, in: image, scale: scale) }
        out["sort_again_ms"] = Int(Date().timeIntervalSince(t1) * 1000)
        func box(_ r: CGRect) -> [Int] { [Int(r.minX.rounded()), Int(r.minY.rounded()), Int(r.maxX.rounded()), Int(r.maxY.rounded())] }
        out["buttons"] = texts.enumerated().compactMap { k, t -> [String: Any]? in
            let mid = CGPoint(x: t.box.midX, y: t.box.midY)
            guard let f = button(at: mid, labels: texts.map(\.box), in: image, scale: scale), f.label == k else { return nil }
            return ["label": t.text, "text": box(t.box), "face": box(f.face), "middle": [Int(f.middle.x.rounded()), Int(f.middle.y.rounded())], "n": k]
        }
        out["texts"] = texts.map { ["text": $0.text, "box": box($0.box), "dim": $0.dim] as [String: Any] }
        // As an agent is told it (refs here are just the order).
        let inOrder = Geometry.readingOrder(texts) { $0.box }.enumerated().map { (ref: "t\($0.offset + 1)", text: $0.element) }
        out["lines"] = MainActor.assumeIsolated { HandsSession.seenLines(inOrder, in: CGSize(width: w, height: h)) }
        var asked: [[String: Any]] = []
        var rest = Array(args[(i + 2)...]).filter { $0 != "--whole" && $0 != "--plain" }
        if let k = rest.firstIndex(of: "--points") { rest.removeSubrange(k...min(k + 1, rest.count - 1)) }
        let nums = rest.compactMap { Double($0) }
        for k in stride(from: 0, to: nums.count - 1, by: 2) {
            let p = CGPoint(x: nums[k], y: nums[k + 1])
            let pick = choice(at: p, labels: texts.map(\.box), in: image, scale: scale)
            if pick.between {
                asked.append(["at": [Int(p.x), Int(p.y)], "between": true])
            } else if let f = pick.found {
                asked.append(["at": [Int(p.x), Int(p.y)], "button": texts[f.label].text, "face": box(f.face),
                              "middle": [Int(f.middle.x.rounded()), Int(f.middle.y.rounded())]])
            } else if case .one(let k) = Keys.bare(at: p, texts: texts.map(\.box), in: image, scale: scale) {
                asked.append(["at": [Int(p.x), Int(p.y)], "button": NSNull(), "bare": box(k.face),
                              "middle": [Int(k.middle.x.rounded()), Int(k.middle.y.rounded())],
                              "greyed": Keys.greyed(k.look, beside: texts)])
            } else if case .between = Keys.bare(at: p, texts: texts.map(\.box), in: image, scale: scale) {
                asked.append(["at": [Int(p.x), Int(p.y)], "button": NSNull(), "between": true])
            } else {
                asked.append(["at": [Int(p.x), Int(p.y)], "button": NSNull()])
            }
        }
        out["asked"] = asked
        let data = (try? JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
    }
}
