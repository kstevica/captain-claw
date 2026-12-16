import CoreGraphics
import Foundation

// Boxes on a screen: which share a row, the order a person reads them in,
// the label that belongs to a thing, the piece of text at a point.
// (The rules the geometry plan's G1 names, on the Mac side.)

enum Geometry {
    /// Boxes into rows, top to bottom, each row left to right. Two boxes share
    /// a row when their middles are within half the lower one's height.
    static func rows<T>(_ items: [T], box: (T) -> CGRect) -> [[T]] {
        var out: [[T]] = []
        var mid: CGFloat = 0
        var height: CGFloat = 0
        for item in items.sorted(by: { box($0).midY < box($1).midY }) {
            let b = box(item)
            if !out.isEmpty, abs(b.midY - mid) <= min(b.height, height) * 0.5 {
                out[out.count - 1].append(item)
            } else {
                out.append([item])
                mid = b.midY
                height = b.height
            }
        }
        return out.map { $0.sorted { box($0).minX < box($1).minX } }
    }

    static func readingOrder<T>(_ items: [T], box: (T) -> CGRect) -> [T] { rows(items, box: box).flatMap { $0 } }

    /// A line cut where its words stand far apart (columns, a row of buttons):
    /// each run of words that belong together becomes a piece of its own.
    static func pieces(_ line: SeenText, gap: CGFloat = 2.2) -> [SeenText] {
        // Only when every word has its own box: a line with one missing stays whole.
        guard line.words.count > 1, line.words.count == line.text.split(whereSeparator: \.isWhitespace).count else { return [line] }
        var out: [SeenText] = []
        var run: [SeenWord] = []
        func close() {
            guard let first = run.first else { return }
            var box = first.box
            for w in run.dropFirst() { box = box.union(w.box) }
            out.append(SeenText(text: run.map(\.text).joined(separator: " "), box: box, words: run))
            run = []
        }
        for w in line.words {
            if let last = run.last, w.box.minX - last.box.maxX > gap * max(line.box.height, 1) { close() }
            run.append(w)
        }
        close()
        return out.isEmpty ? [line] : out
    }

    /// The label a thing with no name of its own most likely has: the text on
    /// its row to the left, else the text right above it. Nil when nothing is near.
    static func nearestLabel(for target: CGRect, among labels: [(text: String, box: CGRect)], reach: CGFloat = 160) -> String? {
        var best: (String, CGFloat)?
        for l in labels where !l.text.isEmpty {
            let sameRow = abs(l.box.midY - target.midY) <= min(l.box.height, target.height) * 0.6
            if sameRow, l.box.maxX <= target.minX + 2 {
                let d = target.minX - l.box.maxX
                if d <= reach, d < (best?.1 ?? .infinity) { best = (l.text, d) }
            }
        }
        if let best { return best.0 }
        for l in labels where !l.text.isEmpty {
            let over = min(l.box.maxX, target.maxX) - max(l.box.minX, target.minX)
            let above = target.minY - l.box.maxY
            if over > 0, above >= -2, above <= reach / 4, above + 1000 < (best?.1 ?? .infinity) { best = (l.text, above + 1000) }
        }
        return best?.0
    }

    /// The piece of text at *pt*, or the nearest within *reach*.
    static func text(at pt: CGPoint, in texts: [SeenText], reach: CGFloat = 6) -> SeenText? {
        if let inside = texts.filter({ $0.box.contains(pt) }).min(by: { $0.box.width * $0.box.height < $1.box.width * $1.box.height }) {
            return inside
        }
        return texts.filter { $0.box.insetBy(dx: -reach, dy: -reach).contains(pt) }
            .min { hypot($0.box.midX - pt.x, $0.box.midY - pt.y) < hypot($1.box.midX - pt.x, $1.box.midY - pt.y) }
    }
}
