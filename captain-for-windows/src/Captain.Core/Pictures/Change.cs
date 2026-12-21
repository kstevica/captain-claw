// What an act changed, as pictures show it (the Mac's PictureChange).
//
// A window worked from its picture says nothing itself about what a click did, and its text read again is no measure:
// the same letters are read differently from one picture to the next. The pictures themselves are: one right before
// the act and one after it, once the window has stopped changing, compared dot by dot. What moves there by itself (a
// blinking caret, an animation) is known from two pictures taken before the act, and is left out.

namespace Captain.Core.Pictures;

public static class Change
{
    /// The picture is compared in blocks of this many dots a side.
    public const int Block = 8;

    public sealed class Blocks
    {
        public readonly int Cols;
        public readonly int Rows;
        public readonly bool[] On;

        public Blocks(int cols, int rows, bool[] on)
        {
            Cols = cols;
            Rows = rows;
            On = on;
        }

        public int Count => On.Count(b => b);
    }

    /// The blocks in which two pictures of one size differ; null when they aren't of one size.
    public static Blocks? Differ(Dots a, Dots b, int tolerance = 28)
    {
        if (a.W != b.W || a.H != b.H || a.W < Block || a.H < Block) return null;
        int cols = (a.W + Block - 1) / Block, rows = (a.H + Block - 1) / Block;
        var n = new byte[cols * rows];
        var pa = a.Px;
        var pb = b.Px;
        for (var y = 0; y < a.H; y++)
        {
            var row = y / Block * cols;
            var i = y * a.W * 4;
            for (var x = 0; x < a.W; x++, i += 4)
            {
                if (Math.Abs(pa[i] - pb[i]) > tolerance || Math.Abs(pa[i + 1] - pb[i + 1]) > tolerance || Math.Abs(pa[i + 2] - pb[i + 2]) > tolerance)
                {
                    var k = row + x / Block;
                    if (n[k] < 255) n[k]++;
                }
            }
        }
        // A dot or two is the grain of a picture, not a change.
        return new Blocks(cols, rows, n.Select(v => v >= 3).ToArray());
    }

    /// *b* with every block next to one that is on switched on too.
    public static Blocks Grown(Blocks b)
    {
        var on = (bool[])b.On.Clone();
        for (var r = 0; r < b.Rows; r++)
            for (var c = 0; c < b.Cols; c++)
            {
                if (!b.On[r * b.Cols + c]) continue;
                for (var dr = -1; dr <= 1; dr++)
                    for (var dc = -1; dc <= 1; dc++)
                        if (r + dr >= 0 && r + dr < b.Rows && c + dc >= 0 && c + dc < b.Cols) on[(r + dr) * b.Cols + c + dc] = true;
            }
        return new Blocks(b.Cols, b.Rows, on);
    }

    /// The places where *b* is on and *mask* isn't, as boxes in dots (of a picture *w* by *h*), largest first. Blocks
    /// that touch, corner to corner too, are one place; places a block apart are joined (their edges meet once grown by
    /// a block, so the test for it can't be the strict overlap).
    public static List<Box> Places(Blocks b, Blocks? mask, int w, int h)
    {
        var on = (bool[])b.On.Clone();
        if (mask != null && mask.Cols == b.Cols && mask.Rows == b.Rows)
            for (var i = 0; i < on.Length; i++) if (mask.On[i]) on[i] = false;
        var boxes = new List<Box>();
        for (var r = 0; r < b.Rows; r++)
            for (var c = 0; c < b.Cols; c++)
            {
                if (!on[r * b.Cols + c]) continue;
                int c0 = c, c1 = c, r0 = r, r1 = r;
                var stack = new Stack<(int, int)>();
                stack.Push((c, r));
                on[r * b.Cols + c] = false;
                while (stack.Count > 0)
                {
                    var (x, y) = stack.Pop();
                    c0 = Math.Min(c0, x); c1 = Math.Max(c1, x); r0 = Math.Min(r0, y); r1 = Math.Max(r1, y);
                    for (var dy = -1; dy <= 1; dy++)
                        for (var dx = -1; dx <= 1; dx++)
                        {
                            int nx = x + dx, ny = y + dy;
                            if (ny < 0 || ny >= b.Rows || nx < 0 || nx >= b.Cols || !on[ny * b.Cols + nx]) continue;
                            on[ny * b.Cols + nx] = false;
                            stack.Push((nx, ny));
                        }
                }
                boxes.Add(new Box(c0 * Block, r0 * Block, (c1 - c0 + 1) * Block, (r1 - r0 + 1) * Block));
            }
        var merged = true;
        while (merged)
        {
            merged = false;
            for (var i = 0; i < boxes.Count && !merged; i++)
                for (var j = i + 1; j < boxes.Count; j++)
                {
                    if (!boxes[i].Inset(-Block - 1, -Block - 1).Intersects(boxes[j])) continue;
                    boxes[i] = boxes[i].Union(boxes[j]);
                    boxes.RemoveAt(j);
                    merged = true;
                    break;
                }
        }
        var whole = new Box(0, 0, w, h);
        return boxes.Select(x => x.Intersect(whole)).Where(x => x != null).Select(x => x!.Value).OrderByDescending(x => x.Area).ToList();
    }

    /// The parts of a window to read again when only *changed* places of it differ from a picture whose lines were
    /// *lines*: each place with some room, grown to hold whole every line it touches, the ones that meet as one.
    public static List<Box> PartsToRead(IEnumerable<Box> changed, IReadOnlyList<SeenText> lines, double w, double h)
    {
        var whole = new Box(0, 0, w, h);
        var parts = new List<Box>();
        foreach (var place in changed)
        {
            var p = place.Inset(-14, -14);
            if (p.W < 160) p = p.Inset(-(160 - p.W) / 2, 0);
            if (p.H < 64) p = p.Inset(0, -(64 - p.H) / 2);
            var grew = true;
            while (grew)
            {
                grew = false;
                foreach (var t in lines)
                {
                    if (!t.Box.Intersects(p) || p.Contains(t.Box)) continue;
                    p = p.Union(t.Box.Inset(-6, -6));
                    grew = true;
                }
            }
            if (p.Intersect(whole) is { } q) parts.Add(q);
        }
        var merged = true;
        while (merged)
        {
            merged = false;
            for (var i = 0; i < parts.Count && !merged; i++)
                for (var j = i + 1; j < parts.Count; j++)
                {
                    if (!parts[i].Intersects(parts[j])) continue;
                    parts[i] = parts[i].Union(parts[j]);
                    parts.RemoveAt(j);
                    merged = true;
                    break;
                }
        }
        return parts.Select(p =>
        {
            foreach (var t in lines)
                if (t.Box.Intersects(p) && !p.Contains(t.Box)) p = p.Union(t.Box.Inset(-6, -6));
            return p.Intersect(whole) ?? p;
        }).ToList();
    }
}
