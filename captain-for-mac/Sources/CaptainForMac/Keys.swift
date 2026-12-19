import CoreGraphics
import Foundation
import CoreText

// What is drawn, sorted out before an agent reads it.
//
// Text read off a picture comes as lines. The letters of a drawn keyboard, a
// row of tiles, two buttons side by side are read as one piece ("A S",
// "DFGHJKL"), and a press on that piece lands in its middle: between two keys.
// A piece that lies on several drawn faces is cut into one piece per face,
// each placed on its own face's middle.
//
// A drawn thing has no "enabled" to ask for. One that is off is drawn sunk
// into the page: its words barely differ from its face and its face barely
// from what is behind it, beside others of its size whose words stand out in
// another colour. Those are marked, so they read as greyed out and a press on
// one is refused instead of clicked for nothing. (Words in a light colour on
// a strong one, white on orange, are a design, not a button that is off.)

extension Middle.Dots {
    /// The part of these dots inside *r* (clipped), and where its corner is.
    func part(_ r: CGRect) -> (dots: Middle.Dots, x: Int, y: Int)? {
        let c = r.integral.intersection(CGRect(x: 0, y: 0, width: w, height: h))
        let x0 = Int(c.minX), y0 = Int(c.minY), pw = Int(c.width), ph = Int(c.height)
        guard pw >= 4, ph >= 4 else { return nil }
        var out = [UInt8](repeating: 0, count: pw * ph * 4)
        for y in 0..<ph {
            let from = ((y0 + y) * w + x0) * 4
            out.replaceSubrange((y * pw * 4)..<((y + 1) * pw * 4), with: px[from..<(from + pw * 4)])
        }
        return (Middle.Dots(w: pw, h: ph, px: out), x0, y0)
    }
}

enum Keys {
    /// What may be read where two faces meet: their edge, not a letter.
    private static let edges: Set<Character> = ["|", "I", "l", "1", "!", "¦", "·", "•", ".", ":", "'", "‘", "’"]

    /// How a drawn button looks: the colour of its sign, of its face and of what is behind it; its face's size in points.
    struct Look {
        let ink: (Int, Int, Int)
        let face: (Int, Int, Int)
        let back: (Int, Int, Int)
        let size: CGSize
    }

    /// Colours less apart than this (on their furthest channel) barely differ.
    static let faint = 80
    /// From this on, they plainly do.
    static let plain = 150

    static func differ(_ a: (Int, Int, Int), _ b: (Int, Int, Int)) -> Int { max(abs(a.0 - b.0), abs(a.1 - b.1), abs(a.2 - b.2)) }

    /// *texts* of a picture (boxes in points from its top-left; *scale* = the picture's pixels per point), each cut
    /// where it lies on more than one drawn face, and marked where it is drawn greyed out.
    static func sorted(_ texts: [SeenText], in image: CGImage, scale: CGFloat) -> [SeenText] {
        // (With no text read at all there may still be a board in the picture.)
        guard scale > 0 else { return texts }
        let by = max(1, Int(scale.rounded()))
        guard let all = Middle.dots(image, part: CGRect(x: 0, y: 0, width: image.width, height: image.height), by: by) else { return texts }
        // Dots per point, across and down.
        let kx = CGFloat(all.w) * scale / CGFloat(image.width), ky = CGFloat(all.h) * scale / CGFloat(image.height)
        var out: [SeenText] = []
        for t in texts { out += cut(t, in: all, kx: kx, ky: ky) ?? [t] }
        out = rows(out, in: all, image: image, kx: kx, ky: ky, scale: scale)
        // How far each piece's words stand out from the face they are on (nil: not on a face of its own).
        for (i, t) in out.enumerated() where t.look == nil && t.text.count <= 24 && t.text.split(whereSeparator: \.isWhitespace).count <= 3 {
            let l = CGRect(x: t.box.minX * kx, y: t.box.minY * ky, width: t.box.width * kx, height: t.box.height * ky)
            guard l.height >= 5, l.height <= 90, let sub = all.part(Middle.room(l)) else { continue }
            var inSub = l.offsetBy(dx: -CGFloat(sub.x), dy: -CGFloat(sub.y))
            var face = Middle.face(of: inSub, in: sub.dots)
            if face == nil {
                // The reader's box can sit a little off the sign (on the face's very edge): the sign's own box, then.
                guard t.words.count <= 1, let own = settled(inSub, in: sub.dots), let f = Middle.face(of: own, in: sub.dots) else { continue }
                inSub = own
                face = f
                out[i].box = CGRect(x: (own.minX + CGFloat(sub.x)) / kx, y: (own.minY + CGFloat(sub.y)) / ky, width: own.width / kx, height: own.height / ky)
                if out[i].words.count == 1 { out[i].words[0].box = out[i].box }
            }
            // A button's words are in its middle (words at a field's side are what is typed in it, or its hint).
            guard let f = face, abs(inSub.midX - f.midX) <= f.width * 0.3, abs(inSub.midY - f.midY) <= f.height * 0.3,
                  let c = colours(of: inSub, on: f, in: sub.dots) else { continue }
            out[i].look = Look(ink: c.ink, face: c.face, back: c.back, size: CGSize(width: f.width / kx, height: f.height / ky))
        }
        // (A tile with nothing on it has no sign to be faint: it is never "greyed out".)
        for i in out.indices where !out[i].blank && greyed(out[i].look, beside: out, but: i) { out[i].dim = true }
        return out
    }

    // ── A row of keys, read a key at a time ──
    //
    // A reader of lines is no reader of keys. Given a row of drawn keys or tiles it drops letters, runs others
    // together and reads the same row differently from one picture to the next ("Q w", "ERTYUI" and no O at all).
    // No cutting mends a line whose letters aren't there. So where three or more faces of one size stand in a row,
    // each with a sign on it, what was read along that row is set aside and each face is read on its own: one
    // piece per face, on its face's middle. A face reads the same as long as it looks the same (what it read as
    // is kept by how it looks), so a piece only changes when its face did.

    /// What a face read as, by how it looks: the same dots are never read twice.
    private static var known: [Int: (thrice: String, between: String)] = [:]
    private static let knownLock = NSLock()

    /// *texts* with every row of keys or tiles read a face at a time (boxes in points; *all* = the picture in dots).
    static func rows(_ texts: [SeenText], in all: Middle.Dots, image: CGImage, kx: CGFloat, ky: CGFloat, scale: CGFloat) -> [SeenText] {
        var rowFaces: [Patch] = []                      // in all's dots
        func taken(_ r: CGRect) -> Bool { rowFaces.contains { $0.face.intersects(r) } }
        /// The faces along row *y* that are like *own* and stand on its line, when there are three or more.
        func row(along y: Int, like own: CGRect?, wide: Int) -> [Patch] {
            let found = faces(along: y, in: all, wide: wide).filter(lettered)
            guard let own = own ?? found.first?.face else { return [] }
            let like = found.filter {
                let w = $0.face.width / own.width, h = $0.face.height / own.height
                return w >= 0.7 && w <= 1.45 && h >= 0.8 && h <= 1.25
            }
            return like.count >= 3 ? like : []
        }
        var seeds: [(face: CGRect, wide: Int)] = []
        for t in texts where t.text.count <= 40 {
            let l = CGRect(x: t.box.minX * kx, y: t.box.minY * ky, width: t.box.width * kx, height: t.box.height * ky)
            guard l.height >= 5, l.height <= 90, !taken(l.insetBy(dx: l.width * 0.3, dy: l.height * 0.3)) else { continue }
            let gap = max(2, Int(l.height * 0.15)), wide = max(4, Int(l.height * 0.45))
            for y in [Int(l.minY) - gap, Int(l.maxY) - 1 + gap, Int(l.minY) + gap, Int(l.maxY) - 1 - gap] {
                // The faces of this piece's own size, on its line: its row.
                guard let own = faces(along: y, in: all, wide: wide).first(where: { $0.face.insetBy(dx: -2, dy: -2).intersects(l) }) else { continue }
                let like = row(along: y, like: own.face, wide: wide).filter { abs($0.face.midY - own.face.midY) <= own.face.height * 0.25 }
                if like.count >= 3 { rowFaces += like.filter { !taken($0.face) } }
                // A face of a size not looked for yet: the rows of such faces above and below it are.
                if lettered(own), seeds.count < 6, !seeds.contains(where: {
                    abs($0.face.height - own.face.height) <= 3 && abs($0.face.width - own.face.width) <= 3 && abs($0.face.midX - own.face.midX) <= 400
                }) { seeds.append((own.face, wide)) }
                break
            }
        }
        // A keyboard or a board has more rows than the reader of lines found a letter in: the rows of the same
        // faces above and below each one found.
        for seed in seeds {
            let own = seed.face
            for dir in [-1, 1] {
                var misses = 0
                var k = 1
                while misses < 3, k <= 24, rowFaces.count < 160 {
                    let y = Int(own.midY) + dir * Int(CGFloat(k - 1) * own.height * 0.5) + (dir < 0 ? -Int(own.height * 0.3) : Int(own.height * 0.3))
                    k += 1
                    guard y > 1, y < all.h - 1 else { break }
                    let more = row(along: y, like: own, wide: seed.wide).filter { !taken($0.face) }
                    if more.count >= 3 {
                        rowFaces += more
                        misses = 0
                    } else if !rowFaces.contains(where: { CGFloat(y) >= $0.face.minY && CGFloat(y) <= $0.face.maxY }) {
                        misses += 1
                    }
                }
            }
        }
        // What the picture itself shows as rows of like faces, with no text to start from: a board's tiles (most
        // of them empty), keys the reader of lines made nothing of.
        let inDots = texts.map { CGRect(x: $0.box.minX * kx, y: $0.box.minY * ky, width: $0.box.width * kx, height: $0.box.height * ky) }
        for p in tiles(in: all, texts: inDots) where !taken(p.face) && rowFaces.count < 600 { rowFaces.append(p) }
        guard !rowFaces.isEmpty else { return texts }
        // Each face read on its own: the ones seen before from what is kept, the rest now, side by side.
        var keys: [Int] = []
        var signs = [(thrice: String, between: String)?](repeating: nil, count: rowFaces.count)
        knownLock.lock()
        for (i, f) in rowFaces.enumerated() {
            var h = Hasher()
            h.combine(Int(f.face.width)); h.combine(Int(f.face.height))
            if let part = all.part(f.face) { h.combine(part.dots.px) }
            keys.append(h.finalize())
            signs[i] = f.blank ? ("", "") : known[keys[i]]
        }
        knownLock.unlock()
        let todo = signs.indices.filter { signs[$0] == nil }
        if !todo.isEmpty {
            let crops: [CGImage?] = todo.map { i in
                let f = rowFaces[i].face
                // Inside the face's rim, in the picture's own pixels.
                let r = CGRect(x: f.minX / kx * scale, y: f.minY / ky * scale, width: f.width / kx * scale, height: f.height / ky * scale)
                    .insetBy(dx: f.width / kx * scale * 0.08, dy: f.height / ky * scale * 0.08).integral
                return image.cropping(to: r.intersection(CGRect(x: 0, y: 0, width: image.width, height: image.height)))
            }
            var got = [(thrice: String, between: String)](repeating: ("", ""), count: todo.count)
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: todo.count) { n in
                guard let crop = crops[n] else { return }
                let read = ScreenImage.sign(crop, face: rowFaces[todo[n]].colour)
                lock.lock(); got[n] = read; lock.unlock()
            }
            knownLock.lock()
            if known.count > 6000 { known.removeAll() }
            for (n, i) in todo.enumerated() {
                signs[i] = got[n]
                known[keys[i]] = got[n]
            }
            knownLock.unlock()
        }
        // With what the reader of lines made of each face, when it read it as one thing: a third opinion.
        var words: [String?] = rowFaces.indices.map { i in
            let f = rowFaces[i]
            let lines = texts.filter { t in
                f.face.contains(CGPoint(x: t.box.midX * kx, y: t.box.midY * ky)) && t.box.width * kx <= f.face.width
            }
            return f.blank ? "" : settle(signs[i] ?? ("", ""), line: lines.count == 1 ? lines[0].text : "")
        }
        words = inKeeping(words.map { $0 ?? "" }, faces: rowFaces).map { Optional($0) }
        // What the line reader made of that row goes. A face whose sign isn't read for sure (an arrow, a picture, a
        // letter read two ways) is listed without words: a thing with a place, pressed by its ref like any other.
        func onRow(_ t: SeenText) -> Bool {
            let l = CGRect(x: t.box.minX * kx, y: t.box.minY * ky, width: t.box.width * kx, height: t.box.height * ky)
            let mid = CGPoint(x: l.midX, y: l.midY)
            let over = rowFaces.filter { $0.face.intersects(l) }
            return over.contains { $0.face.contains(mid) } || over.count >= 2
        }
        var out = texts.filter { !onRow($0) }
        // Faces in rows one under the other are told as a board; where its faces differ in colour, each one's is said.
        let cell = cells(rowFaces)
        var tinted = Set<Int>()
        var named: [Int: String] = [:]
        for g in Set(cell.compactMap { $0?.grid }) {
            let own = rowFaces.indices.filter { cell[$0]?.grid == g }
            if let first = own.first, own.contains(where: { differ(rowFaces[$0].colour, rowFaces[first].colour) >= 40 }) {
                tinted.insert(g)
                // Named together: two colours of one board are never the same word.
                for (i, word) in zip(own, tints(own.map { rowFaces[$0].colour })) { named[i] = word }
            }
        }
        for (i, f) in rowFaces.enumerated() {
            let text = words[i] ?? ""
            let box = CGRect(x: f.sign.minX / kx, y: f.sign.minY / ky, width: f.sign.width / kx, height: f.sign.height / ky)
            var piece = SeenText(text: text, box: box, words: [SeenWord(text: text, box: box, range: text.startIndex..<text.endIndex)])
            piece.look = Look(ink: f.ink, face: f.colour, back: f.back, size: CGSize(width: f.face.width / kx, height: f.face.height / ky))
            piece.blank = f.blank
            piece.cell = cell[i]
            if f.blank || cell[i].map({ tinted.contains($0.grid) }) == true { piece.tint = named[i] ?? colourName(f.colour) }
            out.append(piece)
        }
        return out
    }

    /// What a face reads as, going by two readings of its sign and what the reader of lines made of it: what two
    /// of the three agree on, else the one reading there is; "" when they disagree (read two ways is not read).
    static func settle(_ sign: (thrice: String, between: String), line: String) -> String {
        // A nought and an O, a one and an I are one sign to a reader of lone capitals: which it is, its row says.
        func fold(_ s: String) -> String { String(s.uppercased().map { $0 == "0" ? "O" : ($0 == "1" || $0 == "|" || $0 == "L" && s == "l") ? "I" : $0 }) }
        func same(_ a: String, _ b: String) -> Bool { !a.isEmpty && fold(a) == fold(b) }
        func pick(_ a: String, _ b: String) -> String { a.contains(where: \.isLetter) ? a : b }
        let line = ScreenImage.latin(line.filter { !$0.isWhitespace })
        if same(sign.thrice, sign.between) { return pick(sign.thrice, sign.between) }
        if same(sign.thrice, line) { return pick(sign.thrice, line) }
        if same(sign.between, line) { return pick(sign.between, line) }
        let said = [sign.thrice, sign.between, line].filter { !$0.isEmpty }
        return said.count == 1 ? said[0] : ""
    }

    /// The readings of a row's faces, in keeping with each other: in a row of capital letters a "0" is an O and a
    /// "1" an I; in a row of digits it is the other way round.
    static func inKeeping(_ words: [String], faces: [Patch]) -> [String] {
        var out = words
        // Faces of one row: about the same height, on one line.
        var rows: [[Int]] = []
        for i in faces.indices.sorted(by: { faces[$0].face.midY < faces[$1].face.midY }) {
            if let r = rows.indices.last, let j = rows[r].last, abs(faces[j].face.midY - faces[i].face.midY) <= faces[i].face.height * 0.3 {
                rows[r].append(i)
            } else {
                rows.append([i])
            }
        }
        let toLetter: [Character: Character] = ["0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "|": "I", "l": "I"]
        let toDigit: [Character: Character] = ["O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"]
        for row in rows {
            let ones = row.map { out[$0] }.filter { $0.count == 1 }.compactMap(\.first)
            let letters = ones.filter { $0.isLetter && $0.isUppercase }.count, digits = ones.filter(\.isNumber).count
            guard ones.count >= 3 else { continue }
            for i in row where out[i].count == 1 {
                let c = out[i].first!
                if letters * 10 >= ones.count * 7, let l = toLetter[c] { out[i] = String(l) }
                else if letters * 10 >= ones.count * 7, c.isLetter, c.isLowercase { out[i] = String(c).uppercased() }
                else if digits * 10 >= ones.count * 7, let d = toDigit[c] { out[i] = String(d) }
            }
        }
        return out
    }

    /// Is the sign on this face something written (a letter, a figure, a word), and not a frame drawn just inside
    /// the face's rim (an empty tile)?
    static func lettered(_ p: Patch) -> Bool {
        !(p.boxed && p.sign.width >= p.face.width * 0.66 && p.sign.height >= p.face.height * 0.66)
    }

    /// The button-like faces row *y* of *d* runs through, left to right.
    static func faces(along y: Int, in d: Middle.Dots, wide: Int) -> [Patch] {
        var out: [Patch] = []
        for run in runs(row: y, in: d, wide: wide) where !run.open && run.x1 - run.x0 <= 170 {
            let mid = (run.x0 + run.x1) / 2
            if out.contains(where: { $0.face.contains(CGPoint(x: mid, y: y)) }) { continue }
            // Looked for in the part of the picture around it: a face is no larger than that.
            let around = CGRect(x: run.x0 - 14, y: y - 176, width: run.x1 - run.x0 + 29, height: 352)
            guard let part = d.part(around), mid - part.x >= 1, y - part.y >= 1, mid - part.x < part.dots.w - 1, y - part.y < part.dots.h - 1,
                  let k = key(from: (mid - part.x, y - part.y), in: part.dots) else { continue }
            let dx = CGFloat(part.x), dy = CGFloat(part.y)
            out.append(Patch(face: k.face.offsetBy(dx: dx, dy: dy), sign: k.sign.offsetBy(dx: dx, dy: dy), ink: k.ink, colour: k.colour, back: k.back, boxed: k.boxed))
        }
        return out
    }

    /// Is a button that looks like *look* drawn greyed out? Its sign barely differs from its face and its face
    /// barely from what is behind it, beside another of its size (*beside*) whose sign stands out, in another colour.
    static func greyed(_ look: Look?, beside: [SeenText], but: Int? = nil) -> Bool {
        guard let m = look, differ(m.ink, m.face) < faint, differ(m.face, m.back) < faint else { return false }
        return beside.indices.contains { j in
            guard j != but, let o = beside[j].look, differ(o.ink, o.face) >= plain, differ(o.ink, m.ink) >= 60 else { return false }
            let w = o.size.width / max(m.size.width, 1), h = o.size.height / max(m.size.height, 1)
            return w >= 0.7 && w <= 1.43 && h >= 0.7 && h <= 1.43
        }
    }

    /// The box of the sign a reader put at *l*, found on the face under it; nil when there is no such face.
    static func settled(_ l: CGRect, in d: Middle.Dots) -> CGRect? {
        let gap = max(2, Int(l.height * 0.15)), wide = max(4, Int(l.height * 0.45))
        for y in [Int(l.minY) - gap, Int(l.maxY) - 1 + gap, Int(l.minY) + gap, Int(l.maxY) - 1 - gap] {
            guard let run = runs(row: y, in: d, wide: wide).first(where: { !$0.open && CGFloat($0.x0) <= l.midX && l.midX <= CGFloat($0.x1 + 1) }),
                  let box = ink(on: run, row: y, in: d, near: l) else { continue }
            return box
        }
        return nil
    }

    /// A drawn button told without its words: a patch of one colour with a sign in its middle.
    struct Bare {
        let middle: CGPoint
        let face: CGRect
        let look: Look
    }

    enum Choice {
        case one(Bare)
        /// Two of them, and the point is on the edge between them.
        case between
        case none
    }

    /// The drawn button at *p* whose words weren't read (a key, a tile, a button with a picture on it): the one
    /// *p* is on, else the one it is just beside. *p* in points from the picture's top-left; *scale* = pixels per point.
    /// *texts* = the boxes of what was read: a patch inside a word (the hollow of a large letter) is no button.
    static func bare(at p: CGPoint, texts: [CGRect] = [], in image: CGImage, scale: CGFloat, reach: CGFloat = 10) -> Choice {
        guard scale > 0 else { return .none }
        let by = max(1, Int(scale.rounded()))
        let span: CGFloat = 190
        let part = CGRect(x: (p.x - span) * scale, y: (p.y - span) * scale, width: span * 2 * scale, height: span * 2 * scale)
        let cut = part.integral.intersection(CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard let d = Middle.dots(image, part: cut, by: by) else { return .none }
        let kx = CGFloat(d.w) / max(cut.width, 1), ky = CGFloat(d.h) / max(cut.height, 1)
        let c = CGPoint(x: (p.x * scale - cut.minX) * kx, y: (p.y * scale - cut.minY) * ky)
        func off(_ r: CGRect) -> CGFloat { max(0, max(r.minX - c.x, c.x - r.maxX, r.minY - c.y, c.y - r.maxY)) }
        var found: [Patch] = []
        var seeds: [(Int, Int)] = [(Int(c.x), Int(c.y))]
        for r in [4, 8, 12] {
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)] { seeds.append((Int(c.x) + dx * r, Int(c.y) + dy * r)) }
        }
        for s in seeds where s.0 >= 1 && s.1 >= 1 && s.0 < d.w - 1 && s.1 < d.h - 1 {
            if found.contains(where: { $0.face.contains(CGPoint(x: s.0, y: s.1)) }) { continue }
            guard let k = key(from: s, in: d), off(k.face) <= reach * kx else { continue }
            let mid = CGPoint(x: (k.face.midX / kx + cut.minX) / scale, y: (k.face.midY / ky + cut.minY) / scale)
            if texts.contains(where: { $0.contains(mid) && ($0.width > k.face.width / kx / scale || $0.height > k.face.height / ky / scale) }) { continue }
            if !found.contains(where: { $0.face.intersects(k.face) }) { found.append(k) }
        }
        guard let best = found.min(by: { off($0.face) < off($1.face) }) else { return .none }
        // On the edge between two: which one is meant can't be told from the point.
        if off(best.face) > 0, found.contains(where: { $0.face != best.face && off($0.face) - off(best.face) < 2.5 }) { return .between }
        func back(_ r: CGRect) -> CGRect {
            CGRect(x: (r.minX / kx + cut.minX) / scale, y: (r.minY / ky + cut.minY) / scale, width: r.width / kx / scale, height: r.height / ky / scale)
        }
        let face = back(best.face)
        return .one(Bare(middle: CGPoint(x: face.midX, y: face.midY), face: face,
                         look: Look(ink: best.ink, face: best.colour, back: best.back, size: face.size)))
    }

    /// A button-like patch: its face, the box of the sign on it, and the colours of the sign, the face and what is behind it.
    struct Patch {
        let face: CGRect
        let sign: CGRect
        let ink: (Int, Int, Int)
        let colour: (Int, Int, Int)
        let back: (Int, Int, Int)
        /// Nothing is drawn on it (an empty tile): *sign* is then its middle part.
        var blank = false
        /// Its sign is a box: marked all along its four sides (a frame, or another face inside this one).
        var boxed = false
    }

    /// The button-like patch the dot *s* is on: one colour, a filled box of a button's size, a sign in its middle.
    /// *orBlank*: or nothing at all on it (an empty tile), told by `blank`.
    static func key(from s: (Int, Int), in d: Middle.Dots, orBlank: Bool = false) -> Patch? {
        let face = d.at(s.0, s.1)
        func same(_ x: Int, _ y: Int) -> Bool {
            let c = d.at(x, y)
            return abs(c.0 - face.0) <= 24 && abs(c.1 - face.1) <= 24 && abs(c.2 - face.2) <= 24
        }
        var seen = [Bool](repeating: false, count: d.w * d.h)
        var stack = [s]
        seen[s.1 * d.w + s.0] = true
        var minX = d.w, maxX = -1, minY = d.h, maxY = -1, count = 0
        while let (x, y) = stack.popLast() {
            // It runs out of the part looked at: a backdrop, a page.
            if x == 0 || y == 0 || x == d.w - 1 || y == d.h - 1 { return nil }
            count += 1
            minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            if maxX - minX > 170 || maxY - minY > 170 { return nil }
            for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] where !seen[ny * d.w + nx] && same(nx, ny) {
                seen[ny * d.w + nx] = true
                stack.append((nx, ny))
            }
        }
        let w = maxX - minX + 1, h = maxY - minY + 1
        guard w >= 18, h >= 18, w <= h * 6, h <= w * 4 else { return nil }
        // A box: its outer rim is nearly all of the colour (a ring, a blob or a letter's own shape isn't).
        var rim = 0, rimSame = 0
        for x in minX...maxX { for y in [minY + 1, maxY - 1] { rim += 1; if seen[y * d.w + x] { rimSame += 1 } } }
        for y in minY...maxY { for x in [minX + 1, maxX - 1] { rim += 1; if seen[y * d.w + x] { rimSame += 1 } } }
        // (A small tile among others like it has blurred corners: a little less of its rim will do.)
        guard rimSame * 100 >= rim * (orBlank ? 60 : 70) else { return nil }
        // The sign: what inside isn't the face's colour, away from the rim.
        let ix = max(2, w / 8), iy = max(2, h / 8)
        var sx0 = Int.max, sx1 = -1, sy0 = Int.max, sy1 = -1, marks = 0
        var ink: [(Int, (Int, Int, Int))] = []
        for y in (minY + iy)...(maxY - iy) {
            for x in (minX + ix)...(maxX - ix) where !seen[y * d.w + x] {
                marks += 1
                sx0 = min(sx0, x); sx1 = max(sx1, x); sy0 = min(sy0, y); sy1 = max(sy1, y)
                let c = d.at(x, y)
                ink.append((abs(c.0 - face.0) + abs(c.1 - face.1) + abs(c.2 - face.2), c))
            }
        }
        let area = w * h
        let box = CGRect(x: minX, y: minY, width: w, height: h)
        func mid(_ px: [(Int, Int, Int)], _ pick: ((Int, Int, Int)) -> Int) -> Int { px.map(pick).sorted()[px.count / 2] }
        // Behind it: a little way out from its edge, all round.
        var out: [(Int, Int, Int)] = []
        func take(_ x: Int, _ y: Int) { if x >= 0, y >= 0, x < d.w, y < d.h { out.append(d.at(x, y)) } }
        for x in (minX - 3)...(maxX + 3) { take(x, minY - 3); take(x, maxY + 3) }
        for y in (minY - 3)...(maxY + 3) { take(minX - 3, y); take(maxX + 3, y) }
        guard !out.isEmpty else { return nil }
        let back = (mid(out) { $0.0 }, mid(out) { $0.1 }, mid(out) { $0.2 })
        if marks < max(10, area / 40) {
            // Nothing on it to speak of: an empty tile, where those are looked for.
            guard orBlank else { return nil }
            return Patch(face: box, sign: box.insetBy(dx: box.width * 0.3, dy: box.height * 0.3), ink: face, colour: face, back: back, blank: true)
        }
        guard marks * 100 <= area * 60, sx1 - sx0 >= 2, (sy1 - sy0 + 1) * 5 >= h else { return nil }
        let sign = CGRect(x: sx0, y: sy0, width: sx1 - sx0 + 1, height: sy1 - sy0 + 1)
        guard abs(sign.midX - box.midX) <= box.width * 0.25, abs(sign.midY - box.midY) <= box.height * 0.25 else { return nil }
        ink.sort { $0.0 > $1.0 }
        let top = ink.prefix(max(3, ink.count / 8)).map(\.1)
        guard !top.isEmpty else { return nil }
        // Marked all along its four sides: a box, not something written (a letter leaves a side open).
        func full(_ dots: [(Int, Int)]) -> Bool { dots.filter { !seen[$0.1 * d.w + $0.0] }.count * 100 >= dots.count * 85 }
        let boxed = full((sx0...sx1).map { ($0, sy0) }) && full((sx0...sx1).map { ($0, sy1) })
            && full((sy0...sy1).map { (sx0, $0) }) && full((sy0...sy1).map { (sx1, $0) })
        return Patch(face: box, sign: sign, ink: (mid(top) { $0.0 }, mid(top) { $0.1 }, mid(top) { $0.2 }), colour: face, back: back, boxed: boxed)
    }

    // ── Tiles the picture itself shows ──
    //
    // A board's tiles mostly have nothing on them, and a reader of lines reads none of the lone letters on the
    // rest: with no text to start from, a board is not in what is read at all. So rows of like boxes are also
    // looked for in the picture itself: three or more of one size on one line, a regular step apart. Each is
    // listed, the empty ones too, with its place and its colour.

    /// Are two faces of one size, near enough?
    static func alike(_ a: CGRect, _ b: CGRect) -> Bool {
        abs(a.width - b.width) <= max(3, a.width * 0.15) && abs(a.height - b.height) <= max(3, a.height * 0.15)
    }

    /// The rows of like faces *d* shows, three or more to a row and a regular step apart, with or without a
    /// sign on them. *texts* = what was read, in dots: the hollow of a large letter is no tile.
    static func tiles(in d: Middle.Dots, texts: [CGRect] = []) -> [Patch] {
        var found: [Patch] = []
        var failed: [Int: Int] = [:]                    // a stretch that was no face → the line it was tried on
        var tried = 0
        // Every other line: the clear strip between a tile's rim and a large letter on it is a few dots high.
        let step = 2
        var y = step
        while y < d.h - step, tried < 1500, found.count < 600 {
            defer { y += step }
            let line = runs(row: y, in: d, wide: 14).filter { !$0.open && $0.x1 - $0.x0 <= 170 }
            guard line.count >= 3 else { continue }
            for run in line {
                let w = run.x1 - run.x0
                // Two more stretches of its width on this line: a row, perhaps.
                guard line.filter({ abs(($0.x1 - $0.x0) - w) <= max(2, w / 8) }).count >= 3 else { continue }
                let mid = (run.x0 + run.x1) / 2
                if found.contains(where: { $0.face.contains(CGPoint(x: mid, y: y)) }) { continue }
                // Not on a face's blurred edge: the colour here is the colour just above and just below.
                let here = d.at(mid, y)
                guard differ(here, d.at(mid, y - 1)) <= 12, differ(here, d.at(mid, y + 1)) <= 12 else { continue }
                let key = run.x0 * 4096 + run.x1
                if let last = failed[key], y - last <= step { failed[key] = y; continue }
                tried += 1
                let around = CGRect(x: run.x0 - 14, y: y - 176, width: w + 29, height: 352)
                guard let part = d.part(around), mid - part.x >= 1, y - part.y >= 1, mid - part.x < part.dots.w - 1, y - part.y < part.dots.h - 1,
                      let k = Keys.key(from: (mid - part.x, y - part.y), in: part.dots, orBlank: true) else {
                    failed[key] = y
                    continue
                }
                // A tile's own rim, with the tile inside it as its "sign": the tile itself is found on a line further down.
                guard k.blank || lettered(k) else { failed[key] = y; continue }
                let dx = CGFloat(part.x), dy = CGFloat(part.y)
                let face = k.face.offsetBy(dx: dx, dy: dy)
                // Inside a word taller than it: the hollow of a letter.
                let centre = CGPoint(x: face.midX, y: face.midY)
                if texts.contains(where: { $0.contains(centre) && $0.height > face.height }) { failed[key] = y; continue }
                if found.contains(where: { $0.face.intersects(face) }) { continue }
                found.append(Patch(face: face, sign: k.sign.offsetBy(dx: dx, dy: dy), ink: k.ink, colour: k.colour, back: k.back, blank: k.blank, boxed: k.boxed))
            }
        }
        // Kept: the ones that stand three or more in a row, a regular step apart.
        var keep = [Bool](repeating: false, count: found.count)
        let order = found.indices.sorted { found[$0].face.midY < found[$1].face.midY }
        var used = Set<Int>()
        for i in order where !used.contains(i) {
            let own = found[i].face
            let row = order.filter { !used.contains($0) && alike(found[$0].face, own) && abs(found[$0].face.midY - own.midY) <= own.height * 0.25 }
                .sorted { found[$0].face.midX < found[$1].face.midX }
            row.forEach { used.insert($0) }
            guard row.count >= 3 else { continue }
            let xs = row.map { found[$0].face.midX }
            let gaps = zip(xs.dropFirst(), xs).map { $0 - $1 }
            // The step: the smallest gap between two neighbours (tiles are missing from a row, never squeezed in).
            guard let p = gaps.filter({ $0 <= own.width * 2.2 }).min(), p >= own.width * 0.9 else { continue }
            func regular(_ g: CGFloat) -> Bool {
                let k = (g / p).rounded()
                return k >= 1 && k <= 8 && abs(g - k * p) <= max(2, p * 0.12)
            }
            // Runs of neighbours a whole number of steps apart.
            var chain = [row[0]]
            func close() { if chain.count >= 3 { chain.forEach { keep[$0] = true } } }
            for (n, g) in gaps.enumerated() {
                if regular(g) { chain.append(row[n + 1]) } else { close(); chain = [row[n + 1]] }
            }
            close()
        }
        return found.indices.filter { keep[$0] }.map { found[$0] }
    }

    /// Where a face stands among the faces like it.
    struct Cell: Equatable {
        /// Which group of like faces (1, 2, … down the picture), and which row of it (1 = the top one).
        let grid: Int
        let row: Int
    }

    /// *faces* told as groups of rows: faces of one size, in rows one under the other. Nil for a face that is in
    /// a single row with nothing empty in it (a row of buttons: listed as before, one by one).
    static func cells(_ faces: [Patch]) -> [Cell?] {
        var out = [Cell?](repeating: nil, count: faces.count)
        // Rows: faces of one size on one line.
        var rows: [[Int]] = []
        for i in faces.indices.sorted(by: { faces[$0].face.midY < faces[$1].face.midY }) {
            if let r = rows.indices.last(where: { alike(faces[rows[$0][0]].face, faces[i].face)
                && abs(faces[rows[$0][0]].face.midY - faces[i].face.midY) <= faces[i].face.height * 0.25 }) {
                rows[r].append(i)
            } else {
                rows.append([i])
            }
        }
        // Groups: rows of one size of face, each within a face and a half under the one before, over the same stretch.
        var groups: [[Int]] = []                        // indices into rows
        for r in rows.indices {
            let a = faces[rows[r][0]].face
            let x0 = rows[r].map { faces[$0].face.minX }.min()!, x1 = rows[r].map { faces[$0].face.maxX }.max()!
            if let g = groups.indices.last(where: { g in
                let last = rows[groups[g].last!]
                let b = faces[last[0]].face
                let bx0 = last.map { faces[$0].face.minX }.min()!, bx1 = last.map { faces[$0].face.maxX }.max()!
                return alike(a, b) && a.midY - b.midY <= b.height * 1.8 && a.midY > b.midY && x0 < bx1 && bx0 < x1
            }) {
                groups[g].append(r)
            } else {
                groups.append([r])
            }
        }
        var n = 0
        for g in groups {
            let members = g.flatMap { rows[$0] }
            guard g.count >= 2 || members.contains(where: { faces[$0].blank }) else { continue }
            n += 1
            for (k, r) in g.enumerated() { for i in rows[r] { out[i] = Cell(grid: n, row: k + 1) } }
        }
        return out
    }

    /// A colour, in a word.
    static func colourName(_ c: (Int, Int, Int)) -> String {
        let r = CGFloat(c.0) / 255, g = CGFloat(c.1) / 255, b = CGFloat(c.2) / 255
        let hi = max(r, g, b), lo = min(r, g, b), span = hi - lo
        if span < 0.12 || (hi > 0 && span / hi < 0.15) {
            return hi >= 0.8 ? "white" : hi >= 0.55 ? "light grey" : hi >= 0.22 ? "grey" : "black"
        }
        var hue: CGFloat = 0
        if hi == r { hue = (g - b) / span } else if hi == g { hue = 2 + (b - r) / span } else { hue = 4 + (r - g) / span }
        hue = (hue * 60 + 360).truncatingRemainder(dividingBy: 360)
        let name: String
        switch hue {
        case ..<15, 345...: name = "red"
        // Brown is orange with less light in it, or with less colour: a strong, light one is orange.
        case ..<45: name = hi < 0.72 || (span / hi < 0.45 && hi < 0.82) ? "brown" : "orange"
        case ..<70: name = "yellow"
        case ..<165: name = "green"
        // (Cyan is at 180; a sky's blue, near 200, is blue.)
        case ..<190: name = "teal"
        // (Pure blue is at 240: past 250 there is red in it, and it is violet.)
        case ..<250: name = "blue"
        case ..<295: name = "purple"
        case ..<330: name = "magenta"
        default: name = "pink"
        }
        return (hi < 0.35 ? "dark " : "") + name
    }

    /// The colours of one board's tiles, each in a word, so that two colours that are told apart on the board
    /// are never called the same: where one word would do for two of them, they are “lighter …” and “darker …”
    /// (three or more: “… shade 1” for the lightest, and on). Which tile is which colour is often the whole game.
    static func tints(_ colours: [(Int, Int, Int)]) -> [String] {
        // Colours as near each other as one tile's own shading are one colour, and one colour has one word:
        // the word for what its tiles are together (a colour at the edge of a word isn't two words on one board).
        var kinds: [[Int]] = []
        for i in colours.indices {
            if let k = kinds.firstIndex(where: { differ(colours[$0[0]], colours[i]) < 40 }) { kinds[k].append(i) } else { kinds.append([i]) }
        }
        func mean(_ k: [Int]) -> (Int, Int, Int) {
            (k.map { colours[$0].0 }.reduce(0, +) / k.count, k.map { colours[$0].1 }.reduce(0, +) / k.count, k.map { colours[$0].2 }.reduce(0, +) / k.count)
        }
        func light(_ k: [Int]) -> Int { let c = mean(k); return c.0 * 3 + c.1 * 6 + c.2 }
        let names = kinds.map { colourName(mean($0)) }
        var out = Array(repeating: "", count: colours.count)
        for name in Set(names) {
            let same = kinds.indices.filter { names[$0] == name }.sorted { light(kinds[$0]) > light(kinds[$1]) }
            for (n, k) in same.enumerated() {
                let word = same.count == 1 ? name : same.count == 2 ? (n == 0 ? "lighter \(name)" : "darker \(name)") : "\(name) shade \(n + 1)"
                for i in kinds[k] { out[i] = word }
            }
        }
        return out
    }

    /// The colours of a button: of the words in *l*, of the *face* they are on, of what is right behind the face.
    static func colours(of l: CGRect, on face: CGRect, in d: Middle.Dots) -> (ink: (Int, Int, Int), face: (Int, Int, Int), back: (Int, Int, Int))? {
        let b = l.integral
        let x0 = Int(b.minX), x1 = Int(b.maxX) - 1, y0 = Int(b.minY), y1 = Int(b.maxY) - 1
        guard x0 >= 1, y0 >= 1, x1 < d.w - 1, y1 < d.h - 1, x1 > x0, y1 > y0 else { return nil }
        func median(_ px: [(Int, Int, Int)]) -> (Int, Int, Int)? {
            guard !px.isEmpty else { return nil }
            func mid(_ pick: ((Int, Int, Int)) -> Int) -> Int { px.map(pick).sorted()[px.count / 2] }
            return (mid { $0.0 }, mid { $0.1 }, mid { $0.2 })
        }
        var ring: [(Int, Int, Int)] = []
        for x in (x0 - 1)...(x1 + 1) { ring.append(d.at(x, y0 - 1)); ring.append(d.at(x, y1 + 1)) }
        for y in y0...y1 { ring.append(d.at(x0 - 1, y)); ring.append(d.at(x1 + 1, y)) }
        // Behind the face: a little way out from its edge, all round.
        let fx0 = Int(face.minX) - 3, fx1 = Int(face.maxX) + 2, fy0 = Int(face.minY) - 3, fy1 = Int(face.maxY) + 2
        var out: [(Int, Int, Int)] = []
        func take(_ x: Int, _ y: Int) { if x >= 0, y >= 0, x < d.w, y < d.h { out.append(d.at(x, y)) } }
        if fx1 > fx0, fy1 > fy0 {
            for x in fx0...fx1 { take(x, fy0); take(x, fy1) }
            for y in fy0...fy1 { take(fx0, y); take(fx1, y) }
        }
        guard let f = median(ring), let back = median(out) else { return nil }
        // The words' own colour: what in the box is furthest from the face (the strokes' cores, not their blurred rims).
        var inside: [(Int, (Int, Int, Int))] = []
        for y in y0...y1 {
            for x in x0...x1 {
                let c = d.at(x, y)
                inside.append((abs(c.0 - f.0) + abs(c.1 - f.1) + abs(c.2 - f.2), c))
            }
        }
        inside.sort { $0.0 > $1.0 }
        guard let ink = median(inside.prefix(max(3, inside.count / 8)).map(\.1)) else { return nil }
        return (ink, f, back)
    }

    /// The stretches of one colour along row *y* of *d*, each at least *wide*: where a row of faces is crossed,
    /// one stretch per face. `open` = it runs out of the part looked at (the backdrop, not a face).
    static func runs(row y: Int, in d: Middle.Dots, wide: Int) -> [(x0: Int, x1: Int, open: Bool)] {
        guard y >= 0, y < d.h, d.w > 2 else { return [] }
        var out: [(Int, Int, Bool)] = []
        var start = 0
        var first = d.at(0, y), last = first
        func far(_ a: (Int, Int, Int), _ b: (Int, Int, Int), _ t: Int) -> Bool {
            abs(a.0 - b.0) > t || abs(a.1 - b.1) > t || abs(a.2 - b.2) > t
        }
        func close(_ end: Int) {
            if end - start + 1 >= wide { out.append((start, end, start == 0 || end == d.w - 1)) }
        }
        for x in 1..<d.w {
            let c = d.at(x, y)
            // A step from the dot before, or a drift from where the stretch began.
            if far(c, last, 24) || far(c, first, 48) {
                close(x - 1)
                start = x
                first = c
            }
            last = c
        }
        close(d.w - 1)
        return out
    }

    /// Where the sign on one face is: the box of what isn't the face's colour, inside the face (*run* is the face
    /// along *row*; *near* = where the reader put it). Nil when the face has no clear sign.
    static func ink(on run: (x0: Int, x1: Int, open: Bool), row: Int, in d: Middle.Dots, near: CGRect) -> CGRect? {
        guard run.x1 - run.x0 >= 4, row >= 0, row < d.h else { return nil }
        let face = d.at((run.x0 + run.x1) / 2, row)
        func same(_ x: Int, _ y: Int) -> Bool {
            let c = d.at(x, y)
            return abs(c.0 - face.0) <= 24 && abs(c.1 - face.1) <= 24 && abs(c.2 - face.2) <= 24
        }
        // How far the face goes up and down: along its left and right margins, clear of the sign.
        var top = row, bottom = row
        let margins = [run.x0 + 1, run.x1 - 1]
        while top > 0, margins.allSatisfy({ same($0, top - 1) }) { top -= 1 }
        while bottom < d.h - 1, margins.allSatisfy({ same($0, bottom + 1) }) { bottom += 1 }
        guard bottom - top >= 6 else { return nil }
        var minX = Int.max, maxX = -1, minY = Int.max, maxY = -1
        for y in (top + 1)..<bottom {
            for x in (run.x0 + 2)...(run.x1 - 2) where !same(x, y) {
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
            }
        }
        guard maxX >= minX, maxY - minY >= 3 else { return nil }
        let box = CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
        // The reader's box says which sign: what was found must be about there.
        guard box.intersects(near.insetBy(dx: -2, dy: -2)) else { return nil }
        return box
    }

    /// *t* as one piece per drawn face it lies on, or nil when it lies on one face, on none, or it can't be told.
    static func cut(_ t: SeenText, in all: Middle.Dots, kx: CGFloat, ky: CGFloat) -> [SeenText]? {
        let tokens = t.text.split(whereSeparator: \.isWhitespace)
        guard t.text.filter({ !$0.isWhitespace }).count >= 2 else { return nil }
        // Every word with its own box, else the piece as one word.
        var words = t.words.count == tokens.count ? t.words : []
        if words.isEmpty {
            guard tokens.count == 1 else { return nil }
            words = [SeenWord(text: String(tokens[0]), box: t.box, range: t.text.startIndex..<t.text.endIndex)]
        }
        let l = CGRect(x: t.box.minX * kx, y: t.box.minY * ky, width: t.box.width * kx, height: t.box.height * ky)
        guard l.height >= 5, l.height <= 90, let sub = all.part(Middle.room(l)) else { return nil }
        let d = sub.dots
        let ox = CGFloat(sub.x), oy = CGFloat(sub.y)
        func inSub(_ r: CGRect) -> CGRect { CGRect(x: r.minX * kx - ox, y: r.minY * ky - oy, width: r.width * kx, height: r.height * ky) }
        func back(_ r: CGRect) -> CGRect { CGRect(x: (r.minX + ox) / kx, y: (r.minY + oy) / ky, width: r.width / kx, height: r.height / ky) }
        let label = inSub(t.box)
        let gap = max(2, Int(label.height * 0.15))
        let wide = max(4, Int(label.height * 0.45)), touch = max(2, label.height * 0.2)
        // Right above the words, else right below: on the faces, clear of the letters. A line's box can be as tall
        // as the faces themselves, so also just inside it.
        for y in [Int(label.minY) - gap, Int(label.maxY) - 1 + gap, Int(label.minY) + gap, Int(label.maxY) - 1 - gap] {
            let faces = runs(row: y, in: d, wide: wide)
            guard faces.count >= 2 else { continue }
            // Each face's share of the words, left to right.
            var on: [Int: [(text: String, box: CGRect)]] = [:]
            var fits = true
            for word in words {
                let b = inSub(word.box)
                let over = faces.indices.filter { min(b.maxX, CGFloat(faces[$0].x1 + 1)) - max(b.minX, CGFloat(faces[$0].x0)) >= touch }
                let letters = Array(word.text)
                // A sign is placed by the ink on its face: the reader's box is only about right.
                func put(_ text: String, _ f: Int, _ guess: CGRect) {
                    on[f, default: []].append((text, faces[f].open ? guess : ink(on: faces[f], row: y, in: d, near: guess) ?? guess))
                }
                func letter(_ ch: Character, _ f: Int) {
                    let w = min(CGFloat(faces[f].x1 - faces[f].x0 + 1) * 0.6, b.height * 0.7)
                    let mid = CGFloat(faces[f].x0 + faces[f].x1 + 1) / 2
                    put(String(ch), f, CGRect(x: mid - w / 2, y: b.minY, width: w, height: b.height))
                }
                if over.isEmpty {
                    // Read off the edge between two faces, not a word.
                    if letters.allSatisfy({ edges.contains($0) }) { continue }
                    fits = false
                } else if over.count == 1 {
                    put(word.text, over[0], b)
                } else if letters.count == over.count {
                    // One "word" across several faces: its letters, one per face.
                    for (ch, f) in zip(letters, over) { letter(ch, f) }
                } else if letters.count > 1 {
                    // By where each letter stands in the word; one read off an edge is left out.
                    let glyph = min(b.height * 0.7, b.width / CGFloat(letters.count))
                    let pitch = (b.width - glyph) / CGFloat(letters.count - 1)
                    var taken: Set<Int> = []
                    for (i, ch) in letters.enumerated() {
                        let x = b.minX + glyph / 2 + CGFloat(i) * pitch
                        if let f = over.first(where: { CGFloat(faces[$0].x0) <= x && x <= CGFloat(faces[$0].x1 + 1) }), !taken.contains(f) {
                            taken.insert(f)
                            letter(ch, f)
                        } else if !edges.contains(ch) {
                            fits = false
                        }
                    }
                } else {
                    fits = false
                }
                if !fits { break }
            }
            // A row of faces: two at least (one patch behind a word of a line is a highlight, not a row of keys).
            guard fits, on.keys.filter({ !faces[$0].open }).count >= 2 else { continue }
            var pieces: [SeenText] = []
            var theirs: [CGRect] = []
            var faced = true
            for f in on.keys.sorted() {
                let parts = on[f]!
                var box = parts[0].box
                for p in parts.dropFirst() { box = box.union(p.box) }
                let text = parts.map(\.text).joined(separator: " ")
                if faces[f].open {
                    // Words on the backdrop beside the row (a caption, a count): a piece of their own, as read.
                    let ws = parts.map { SeenWord(text: $0.text, box: back($0.box), range: text.startIndex..<text.endIndex) }
                    pieces.append(SeenText(text: text, box: back(box), words: ws))
                    continue
                }
                // Each piece on a face of its own: words a highlight runs behind, a striped page, the letters of
                // one button (they share its face) are left whole.
                guard let own = Middle.face(of: box, in: d), !theirs.contains(where: { $0.intersects(own) }) else { faced = false; break }
                theirs.append(own)
                let ws = parts.map { SeenWord(text: $0.text, box: back($0.box), range: text.startIndex..<text.endIndex) }
                pieces.append(SeenText(text: text, box: back(box), words: ws))
            }
            if faced { return pieces }
        }
        return nil
    }
}

// The checks of this file that need no window: run by --selftest-hands, and alone by --check-keys.
extension Keys {
    static func checks() -> [(name: String, ok: Bool, note: String)] {
        var out: [(name: String, ok: Bool, note: String)] = []
        func add(_ name: String, _ ok: Bool, note: String = "") { out.append((name, ok, note)) }
        func drawn(_ w: Int, _ h: Int, scale: CGFloat = 1, _ draw: (CGContext) -> Void) -> CGImage? {
            guard let ctx = CGContext(data: nil, width: Int(CGFloat(w) * scale), height: Int(CGFloat(h) * scale), bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
            // Counted from the top-left corner, as a window's picture is.
            ctx.translateBy(x: 0, y: CGFloat(h) * scale)
            ctx.scaleBy(x: scale, y: -scale)
            draw(ctx)
            return ctx.makeImage()
        }
        func fill(_ c: CGContext, _ r: CGRect, _ rgb: (CGFloat, CGFloat, CGFloat)) {
            c.setFillColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1)
            c.fill(r)
        }
        // A capital letter drawn in the middle of *r*, 26 points tall (the picture counts from its top-left corner).
        func letter(_ c: CGContext, _ ch: Character, _ r: CGRect, _ rgb: (CGFloat, CGFloat, CGFloat)) {
            let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 26 / 0.72, nil)
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: String(ch), attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1),
            ]))
            let w = CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
            c.saveGState()
            c.translateBy(x: r.midX - w / 2, y: r.midY + 13)
            c.scaleBy(x: 1, y: -1)
            c.textPosition = .zero
            CTLineDraw(line, c)
            c.restoreGState()
        }
        let letters = Array("QWERTY")
        // A row of drawn keys is read as one piece: it is cut into a piece per key. A key that is off is drawn
        // sunk into the page, and reads as greyed out.
        let page: (CGFloat, CGFloat, CGFloat) = (0.23, 0.5, 0.77)
        func key(_ i: Int) -> CGRect { CGRect(x: 50 + CGFloat(i) * 52, y: 100, width: 44, height: 55) }
        func sign(_ i: Int) -> CGRect { CGRect(x: key(i).midX - 8, y: key(i).midY - 13, width: 16, height: 26) }
        let off: Set<Int> = [2, 4]
        func keyboard(_ scale: CGFloat) -> CGImage? {
            drawn(420, 300, scale: scale) { c in
                fill(c, CGRect(x: 0, y: 0, width: 420, height: 300), page)
                for i in 0..<6 {
                    if off.contains(i) {
                        fill(c, key(i), (0.36, 0.61, 0.84)); letter(c, letters[i], key(i), (0.18, 0.46, 0.71))
                    } else {
                        fill(c, key(i).insetBy(dx: -2, dy: -2), (0, 0, 0)); fill(c, key(i), (0.92, 0.92, 0.92)); letter(c, letters[i], key(i), (0, 0, 0))
                    }
                }
                // One wide button with two words on it, and a line with a word a highlight runs behind.
                fill(c, CGRect(x: 50, y: 200, width: 150, height: 40), (0.2, 0.5, 0.95))
                fill(c, CGRect(x: 70, y: 211, width: 40, height: 18), (1, 1, 1)); fill(c, CGRect(x: 130, y: 211, width: 50, height: 18), (1, 1, 1))
                fill(c, CGRect(x: 250, y: 208, width: 40, height: 24), (0.95, 0.85, 0.3))
                for x in [220, 256, 300] as [CGFloat] { fill(c, CGRect(x: x, y: 212, width: 26, height: 16), (0, 0, 0)) }
            }
        }
        if let one = keyboard(1), let two = keyboard(2) {
            // As a reader gives it: the six letters as one word, its box from the first sign to the last, a little loose.
            let row = sign(0).union(sign(5)).insetBy(dx: -2, dy: -3)
            let whole = SeenText(text: "QWERTY", box: row, words: [SeenWord(text: "QWERTY", box: row, range: "QWERTY".startIndex..<"QWERTY".endIndex)])
            let pair = sign(0).union(sign(1)).insetBy(dx: -1, dy: -2)
            func word(_ s: String, _ r: CGRect) -> SeenWord { SeenWord(text: s, box: r, range: s.startIndex..<s.endIndex) }
            let two2 = SeenText(text: "Q W", box: pair, words: [word("Q", sign(0).insetBy(dx: -1, dy: -2)), word("W", sign(1).insetBy(dx: -1, dy: -2))])
            let wide = SeenText(text: "Play Hand", box: CGRect(x: 70, y: 211, width: 110, height: 18),
                                words: [word("Play", CGRect(x: 70, y: 211, width: 40, height: 18)), word("Hand", CGRect(x: 130, y: 211, width: 50, height: 18))])
            let lit = SeenText(text: "the quick fox", box: CGRect(x: 220, y: 212, width: 106, height: 16),
                               words: [word("the", CGRect(x: 220, y: 212, width: 26, height: 16)), word("quick", CGRect(x: 256, y: 212, width: 26, height: 16)),
                                       word("fox", CGRect(x: 300, y: 212, width: 26, height: 16))])
            for (image, scale, name) in [(one, CGFloat(1), ""), (two, CGFloat(2), " (two pixels a point)")] {
                let got = Keys.sorted([whole, wide, lit], in: image, scale: scale)
                let keys = got.filter { $0.text.count == 1 }
                add("a row of drawn keys read as one word is a piece per key, each on its own key's middle" + name,
                      keys.map(\.text) == ["Q", "W", "E", "R", "T", "Y"]
                      && keys.enumerated().allSatisfy { abs($1.box.midX - key($0).midX) <= 2 && abs($1.box.midY - key($0).midY) <= 2 },
                      note: got.map(\.text).joined(separator: " | "))
                add("the keys drawn sunk into the page are greyed out, the others aren't" + name,
                      keys.count == 6 && keys.enumerated().allSatisfy { $1.dim == off.contains($0) })
                add("two words on one button stay one piece, and so does a line with a highlight behind a word" + name,
                      got.contains { $0.text == "Play Hand" && !$0.dim } && got.contains { $0.text == "the quick fox" })
            }
            let cut = Keys.sorted([two2], in: one, scale: 1)
            add("two keys read as two words of a line are two pieces, and the rest of their row is found with them",
                  cut.map(\.text).sorted() == ["E", "Q", "R", "T", "W", "Y"], note: cut.map(\.text).joined(separator: " | "))
            // A key whose letter wasn't read is still a button; on the edge between two, none is chosen.
            let read = Keys.sorted([two2], in: one, scale: 1)
            func bare(_ x: CGFloat, _ y: CGFloat, in image: CGImage = one, scale: CGFloat = 1) -> Keys.Choice {
                Keys.bare(at: CGPoint(x: x, y: y), texts: read.map(\.box), in: image, scale: scale)
            }
            func isKey(_ c: Keys.Choice, _ i: Int) -> Bool {
                if case .one(let k) = c { return abs(k.middle.x - key(i).midX) <= 2 && abs(k.middle.y - key(i).midY) <= 2 }
                return false
            }
            func isBetween(_ c: Keys.Choice) -> Bool { if case .between = c { return true }; return false }
            func isNone(_ c: Keys.Choice) -> Bool { if case .none = c { return true }; return false }
            add("a point in the corner of a key whose letter wasn't read is that key's middle",
                  isKey(bare(key(3).minX + 3, key(3).maxY - 4), 3) && isKey(bare(key(5).maxX - 3, key(5).minY + 4, in: two, scale: 2), 5))
            add("…and so is a point on its letter, or a few pixels beside the key", isKey(bare(sign(3).midX, sign(3).midY), 3) && isKey(bare(key(5).maxX + 6, key(5).midY), 5))
            add("a point on the edge between two keys is neither", isBetween(bare(key(0).maxX + 4, key(0).midY)) && isBetween(bare(key(3).maxX + 4, key(3).midY, in: two, scale: 2)))
            add("a point on the page is no key", isNone(bare(300, 40)) && isNone(bare(400, 280)))
            var greyedKey = false, liveKey = true
            if case .one(let k) = bare(key(4).midX + 10, key(4).midY + 12) { greyedKey = Keys.greyed(k.look, beside: read) }
            if case .one(let k) = bare(key(3).midX + 10, key(3).midY + 12) { liveKey = Keys.greyed(k.look, beside: read) }
            add("an unread key drawn sunk into the page is greyed out, an unread live one isn't", greyedKey && !liveKey)
            let labels2 = read.map(\.box)
            let between = Middle.choice(at: CGPoint(x: key(0).maxX + 4, y: key(0).midY), labels: labels2, in: one, scale: 1)
            let inside = Middle.choice(at: CGPoint(x: key(1).minX + 3, y: key(1).minY + 4), labels: labels2, in: one, scale: 1)
            add("between two keys that were read: neither; in the corner of one: its middle",
                  between.between && between.found == nil && !inside.between && abs((inside.found?.middle.x ?? 0) - key(1).midX) <= 2)
        } else {
            out.append(("a picture of keys could be drawn", false, ""))
        }
        // A board: tiles in rows, most with nothing on them, the top row shorter. No text is given to start from.
        let green: (CGFloat, CGFloat, CGFloat) = (0.3, 0.65, 0.32), white: (CGFloat, CGFloat, CGFloat) = (0.91, 0.91, 0.91)
        func tile(_ row: Int, _ col: Int) -> CGRect { CGRect(x: 60 + CGFloat(col) * 38, y: 60 + CGFloat(row) * 48, width: 34, height: 44) }
        // (row, column) → what is on it; the rest of the white ones are blank.
        let whites: Set<[Int]> = [[0, 2], [0, 3], [1, 1], [1, 2], [1, 3], [1, 4], [2, 0], [2, 5]]
        let lettered: [[Int]: Character] = [[0, 3]: "E", [1, 2]: "T", [2, 5]: "R"]
        var places: [[Int]] = []
        for r in 0..<3 { for c in 0..<6 where !(r == 0 && (c == 0 || c == 5)) { places.append([r, c]) } }
        func board(_ scale: CGFloat) -> CGImage? {
            drawn(420, 300, scale: scale) { c in
                fill(c, CGRect(x: 0, y: 0, width: 420, height: 300), (0, 0, 0))
                for p in places {
                    let r = tile(p[0], p[1]), isWhite = whites.contains(p)
                    fill(c, r, (0.22, 0.5, 0.26))
                    fill(c, r.insetBy(dx: 2, dy: 2), isWhite ? (0.1, 0.1, 0.1) : (0.85, 0.94, 0.86))
                    fill(c, r.insetBy(dx: 4, dy: 4), isWhite ? white : green)
                    if let ch = lettered[p] { letter(c, ch, r, (0, 0, 0)) }
                }
                // Three boxes of one size no regular step apart, and one on its own: no board.
                for x in [40, 96, 190] as [CGFloat] { fill(c, CGRect(x: x, y: 236, width: 30, height: 30), (0.8, 0.3, 0.3)) }
                fill(c, CGRect(x: 340, y: 236, width: 40, height: 40), (0.3, 0.3, 0.8))
            }
        }
        if let one = board(1), let two = board(2) {
            for (image, scale, name) in [(one, CGFloat(1), ""), (two, CGFloat(2), " (two pixels a point)")] {
                let got = Keys.sorted([], in: image, scale: scale)
                func at(_ p: [Int]) -> SeenText? {
                    let r = tile(p[0], p[1])
                    return got.first { abs($0.box.midX - r.midX) <= 2 && abs($0.box.midY - r.midY) <= 2 }
                }
                add("a board's tiles are found in the picture itself, with no text to start from: each one, on its middle" + name,
                    got.count == places.count && places.allSatisfy { at($0) != nil }, note: "\(got.count) of \(places.count)")
                add("…the ones with nothing on them as blank, the others with their letter" + name,
                    places.allSatisfy { p in at(p).map { t in lettered[p].map { t.text == String($0) && !t.blank } ?? (t.blank && t.text.isEmpty) } == true },
                    note: got.filter { !$0.blank }.map(\.text).joined(separator: " | "))
                add("…each with its colour, and its row on the board" + name,
                    places.allSatisfy { p in at(p).map { $0.tint == (whites.contains(p) ? "white" : "green") && $0.cell == Cell(grid: 1, row: p[0] + 1) } == true },
                    note: got.prefix(4).map { "\($0.tint ?? "-") \($0.cell.map { "\($0.grid).\($0.row)" } ?? "-")" }.joined(separator: " | "))
            }
            let got = Keys.sorted([], in: one, scale: 1)
            let lines = MainActor.assumeIsolated {
                HandsSession.seenLines(got.enumerated().map { (ref: "t\($0.offset + 1)", text: $0.element) }, in: CGSize(width: 420, height: 300))
            }
            add("a board is told a row to a line, under a line that says what it is",
                lines.count == 4 && lines[0].contains("\(places.count) tiles") && lines[0].contains("blank") && lines[1].hasPrefix("  row 1,")
                && lines[1].components(separatedBy: " · ").count == 4 && lines[2].contains("white “T”") && lines[3].contains("green blank"),
                note: lines.joined(separator: " / "))
        } else {
            out.append(("a picture of a board could be drawn", false, ""))
        }
        add("brown is not orange, and magenta is not pink",
            colourName((154, 114, 88)) == "brown" && colourName((215, 157, 75)) == "orange" && colourName((139, 69, 19)) == "brown"
                && colourName((255, 140, 0)) == "orange" && colourName((244, 182, 203)) == "pink" && colourName((182, 112, 166)) == "magenta"
                && colourName((123, 100, 178)) == "purple" && colourName((133, 198, 240)) == "blue",
            note: "\(colourName((154, 114, 88))) \(colourName((215, 157, 75))) \(colourName((182, 112, 166)))")
        let board = tints([(157, 206, 127), (214, 238, 202), (160, 208, 125), (133, 198, 240), (60, 120, 60), (200, 40, 40)])
        add("two colours of one board that are told apart are never called the same",
            board == ["green shade 2", "green shade 1", "green shade 2", "blue", "green shade 3", "red"]
                && tints([(157, 206, 127), (214, 238, 202), (133, 198, 240)]) == ["darker green", "lighter green", "blue"]
                && tints([(157, 206, 127), (160, 208, 125)]) == ["green", "green"] && tints([]).isEmpty, note: "\(board)")
        // One colour read a little differently from tile to tile, right at the edge between two words.
        let edge = tints([(131, 200, 240), (136, 196, 240), (133, 198, 240), (244, 182, 203)])
        add("…and one colour is one word on a board, also at the edge between two words",
            Set(edge.prefix(3)).count == 1 && edge[3] == "pink" && colourName((133, 198, 240)) == "blue" && colourName((0, 160, 160)) == "teal",
            note: "\(edge)")
        add("colours have plain names", colourName((231, 231, 231)) == "white" && colourName((76, 170, 79)) == "green" && colourName((10, 10, 10)) == "black"
            && colourName((240, 208, 72)) == "yellow" && colourName((200, 40, 40)) == "red" && colourName((40, 90, 220)) == "blue" && colourName((120, 120, 120)) == "grey")
        return out
    }

    /// --check-keys: those checks alone, as JSON (debug builds).
    static func checkCLI() {
        let all = checks()
        let failed = all.filter { !$0.ok }
        let report: [String: Any] = ["ok": failed.isEmpty, "passed": all.count - failed.count,
                                     "failed": failed.map { ["check": $0.name, "note": $0.note] }]
        let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])) ?? Data()
        FileHandle.standardOutput.write(data + Data("\n".utf8))
    }
}
