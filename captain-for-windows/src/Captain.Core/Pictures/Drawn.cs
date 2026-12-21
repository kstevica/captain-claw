// What is drawn, told apart before an agent reads it (the Mac's Middle and Keys).
//
// The middle of a button that is only drawn (a game, a canvas, a remote screen): a point read off a picture is often a
// few pixels beside the button, or on its very edge, where a click does nothing. A button is told by its label: the
// words sit on a patch of one colour that ends on every side close by. A click meant for it goes to that patch's middle.
//
// Text read off a picture comes as lines. Two buttons side by side are read as one line ("Keep Toss Hold"), and a press
// on it lands in its middle: between two keys. A line that lies on several drawn faces is cut into one piece per face.
//
// A drawn thing has no "enabled" to ask for. One that is off is drawn sunk into the page: its words barely differ from
// its face and its face barely from what is behind it, beside others of its size whose words stand out in another
// colour. Those are marked, so they read as greyed out and a press on one is refused instead of clicked for nothing.

namespace Captain.Core.Pictures;

public static class Middle
{
    /// How far two colours may be apart and still be one face: first as close as a flat button on a page that is nearly
    /// its colour needs, then as far as a face with a lit edge needs.
    public static readonly int[] Tolerances = { 16, 40 };

    /// The face of the button *label* is written on, in *d*'s dots: the patch of the colour around the label, when it
    /// ends on every side inside *d*. Null for words that aren't on such a patch (a line of a page, a title on a panel).
    public static Box? Face(Box label, Dots d)
    {
        var l = label.Integral;
        if (l.W < 3 || l.H < 4) return null;
        foreach (var tolerance in Tolerances)
        {
            Box? best = null;
            foreach (var gap in new[] { 1, Math.Max(2, (int)(l.H * 0.2)) }.Distinct().OrderBy(g => g))
            {
                if (Face(l, d, gap, tolerance) is not { } f) continue;
                // Of a button on a small panel, the button is the inner patch.
                if (best == null || f.Area < best.Value.Area) best = f;
            }
            if (best != null) return best;
        }
        return null;
    }

    static Box? Face(Box l, Dots d, int gap, int tolerance)
    {
        int x0 = (int)l.MinX - gap, x1 = (int)l.MaxX + gap - 1, y0 = (int)l.MinY - gap, y1 = (int)l.MaxY + gap - 1;
        if (x0 < 1 || y0 < 1 || x1 >= d.W - 1 || y1 >= d.H - 1 || x1 <= x0 || y1 <= y0 + 1) return null;
        var ring = new List<(int X, int Y)>();
        for (var x = x0; x <= x1; x++) { ring.Add((x, y0)); ring.Add((x, y1)); }
        for (var y = y0 + 1; y < y1; y++) { ring.Add((x0, y)); ring.Add((x1, y)); }
        var face = Rgb.Median(ring.Select(p => d.At(p.X, p.Y)).ToList());
        bool Same(int x, int y) => d.At(x, y).Near(face, tolerance);
        var seeds = ring.Where(p => Same(p.X, p.Y)).ToList();
        // Words over a picture or a pattern have no one colour around them.
        if (seeds.Count * 10 < ring.Count * 6) return null;
        // Everything of that colour that hangs together with it.
        var seen = new bool[d.W * d.H];
        var stack = new Stack<(int X, int Y)>(seeds);
        foreach (var s in seeds) seen[s.Y * d.W + s.X] = true;
        int minX = d.W, maxX = -1, minY = d.H, maxY = -1, count = 0;
        while (stack.Count > 0)
        {
            var (x, y) = stack.Pop();
            // It runs out of the part looked at: a panel or a page, not a button.
            if (x == 0 || y == 0 || x == d.W - 1 || y == d.H - 1) return null;
            count++;
            minX = Math.Min(minX, x); maxX = Math.Max(maxX, x); minY = Math.Min(minY, y); maxY = Math.Max(maxY, y);
            foreach (var (nx, ny) in new[] { (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1) })
            {
                if (seen[ny * d.W + nx] || !Same(nx, ny)) continue;
                seen[ny * d.W + nx] = true;
                stack.Push((nx, ny));
            }
        }
        if (maxX < minX || maxY < minY) return null;
        var box = new Box(minX, minY, maxX - minX + 1, maxY - minY + 1);
        // The words lie in it, and it is a filled shape (the letters themselves are holes in it).
        if (!box.Inset(-1, -1).Contains(l) || box.H < l.H * 1.15) return null;
        var holes = 0;
        for (var y = (int)l.MinY; y < (int)l.MaxY; y++)
            for (var x = (int)l.MinX; x < (int)l.MaxX; x++)
                if (!seen[y * d.W + x]) holes++;
        return count + holes >= box.Area * 0.6 ? box : null;
    }

    /// The words of one button: *i* and what is written with it on the face, on its line or right under or over it.
    /// Null when the face also holds words apart from those (a panel with several things on it, a drawn menu).
    public static Box? Words(int i, Box face, IReadOnlyList<Box> labels)
    {
        var inside = Enumerable.Range(0, labels.Count).Where(j => face.Contains(labels[j].MidX, labels[j].MidY) || j == i).ToList();
        static bool Together(Box a, Box b)
        {
            var h = Math.Min(a.H, b.H);
            var overY = Math.Min(a.MaxY, b.MaxY) - Math.Max(a.MinY, b.MinY);
            var overX = Math.Min(a.MaxX, b.MaxX) - Math.Max(a.MinX, b.MinX);
            // On one line, a word's width or so apart; or one under the other, as close as lines of one text.
            if (overY > h * 0.5) return -overX < Math.Max(a.H, b.H) * 2.5;
            return overX > 0 && -overY < h * 0.35;
        }
        var group = new HashSet<int> { i };
        var grew = true;
        while (grew)
        {
            grew = false;
            foreach (var j in inside)
            {
                if (group.Contains(j) || !group.Any(g => Together(labels[g], labels[j]))) continue;
                group.Add(j);
                grew = true;
            }
        }
        if (group.Count != inside.Count) return null;
        return group.Aggregate(labels[i], (acc, g) => acc.Union(labels[g]));
    }

    /// How far around a label its button is looked for, in the label's own measure.
    public static Box Room(Box label) => label.Inset(-(label.H * 3 + 8), -(label.H * 2.5 + 8));

    /// How far beside a button a point still means it.
    public static double Beside(Box face, double reach) => Math.Min(Math.Max(Math.Min(face.W, face.H) * 0.35, 6), reach);

    /// Is it one backdrop all the way from (px, py) to the *face* nearest to it (both in *d*'s dots)?
    public static bool Clear(double px, double py, Box face, Dots d)
    {
        int x = (int)Math.Round(px), y = (int)Math.Round(py);
        if (x < 0 || y < 0 || x >= d.W || y >= d.H) return false;
        var tx = Math.Min(Math.Max(px, face.MinX), face.MaxX - 1);
        var ty = Math.Min(Math.Max(py, face.MinY), face.MaxY - 1);
        var far = Math.Max(Math.Abs(tx - px), Math.Abs(ty - py));
        // The last dots before the face are its edge: a blend of the two colours.
        var steps = (int)far - 2;
        if (steps <= 0) return true;
        var first = d.At(x, y);
        for (var k = 1; k <= steps; k++)
        {
            var t = k / far;
            var sx = Math.Clamp((int)Math.Round(px + (tx - px) * t), 0, d.W - 1);
            var sy = Math.Clamp((int)Math.Round(py + (ty - py) * t), 0, d.H - 1);
            if (!d.At(sx, sy).Near(first, 40)) return false;
        }
        return true;
    }

    /// A drawn button: its middle and its face, in the same measure as the labels, and the label it was told by.
    public sealed record Found(double X, double Y, Box Face, int Label);

    /// The button a click at (px, py) is meant for (the one it is on, else the nearest it is just beside), and whether
    /// the point is on the edge between two buttons (then none is given: which is meant can't be told). *labels* and the
    /// point are in points from the picture's top-left; *image* is the whole picture at *scale* pixels per point.
    public static (Found? Found, bool Between) Choice(double px, double py, IReadOnlyList<Box> labels, Dots image, double scale, double reach = 20)
    {
        if (scale <= 0) return (null, false);
        var by = Math.Max(1, (int)Math.Round(scale));
        var all = new List<(Box Face, double Off)>();
        (Found Found, double Off)? best = null;
        for (var i = 0; i < labels.Count; i++)
        {
            var label = labels[i];
            if (label.H < 5 || label.H > 90) continue;
            var around = Room(label).Inset(-reach, -reach);
            if (!around.Contains(px, py)) continue;
            // The part of the picture around the label, in its pixels, then about a dot per point.
            if (around.Scaled(scale, scale).Integral.Intersect(new Box(0, 0, image.W, image.H)) is not { } cut) continue;
            if (image.Shrink(cut, by) is not { } d) continue;
            var kx = d.W / Math.Max(cut.W, 1);
            var ky = d.H / Math.Max(cut.H, 1);
            var inDots = new Box((label.MinX * scale - cut.MinX) * kx, (label.MinY * scale - cut.MinY) * ky, label.W * scale * kx, label.H * scale * ky);
            if (Face(inDots, d) is not { } f) continue;
            var found = new Box((f.MinX / kx + cut.MinX) / scale, (f.MinY / ky + cut.MinY) / scale, f.W / kx / scale, f.H / ky / scale);
            var off = Math.Max(0, Math.Max(Math.Max(found.MinX - px, px - found.MaxX), Math.Max(found.MinY - py, py - found.MaxY)));
            if (off > Beside(found, reach)) continue;
            // A button's words are in its middle; words at a panel's side are a title or a caption.
            if (Words(i, found, labels) is not { } words
                || Math.Abs(words.MidX - found.MidX) > found.W * 0.3 || Math.Abs(words.MidY - found.MidY) > found.H * 0.3) continue;
            all.Add((found, off));
            // Beside it, with nothing else in between: a point on another thing next to the button is that thing.
            if (off > 0 && !Clear((px * scale - cut.MinX) * kx, (py * scale - cut.MinY) * ky, f, d)) continue;
            var better = best is not { } b || off < b.Off || (off == b.Off && found.Area < b.Found.Face.Area);
            if (better) best = (new Found(found.MidX, found.MidY, found, i), off);
        }
        // Beside two of them, about as near to each: on the edge between two keys (whatever is drawn in the gap).
        if (all.Count > 0)
        {
            var nearest = all.OrderBy(a => a.Off).First();
            if (nearest.Off > 0 && all.Any(a => !a.Face.Intersects(nearest.Face) && a.Off - nearest.Off < 2.5)) return (null, true);
        }
        return (best?.Found, false);
    }
}

public static class Keys
{
    /// Colours less apart than this (on their furthest channel) barely differ.
    public const int Faint = 80;
    /// From this on, they plainly do.
    public const int Plain = 150;

    /// What may be read where two faces meet: their edge, not a letter.
    static readonly HashSet<char> Edges = new() { '|', 'I', 'l', '1', '!', '¦', '·', '•', '.', ':', '\'', '‘', '’' };

    /// *texts* of a picture (boxes in points from its top-left; *scale* = the picture's pixels per point), each cut where
    /// it lies on more than one drawn face, and marked where it is drawn greyed out.
    public static List<SeenText> Sorted(List<SeenText> texts, Dots image, double scale)
    {
        if (scale <= 0) return texts;
        var by = Math.Max(1, (int)Math.Round(scale));
        if (image.Shrink(new Box(0, 0, image.W, image.H), by) is not { } all) return texts;
        // Dots per point, across and down.
        var kx = all.W * scale / image.W;
        var ky = all.H * scale / image.H;
        var outList = new List<SeenText>();
        foreach (var t in texts) outList.AddRange(Cut(t, all, kx, ky) ?? new List<SeenText> { t });
        // How far each piece's words stand out from the face they are on (null: not on a face of its own).
        foreach (var t in outList)
        {
            if (t.Look != null || t.Text.Length > 24 || t.Text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length > 3) continue;
            var l = t.Box.Scaled(kx, ky);
            if (l.H < 5 || l.H > 90 || all.Part(Middle.Room(l)) is not { } sub) continue;
            var inSub = l.Offset(-sub.X, -sub.Y);
            if (Middle.Face(inSub, sub.Dots) is not { } f) continue;
            // A button's words are in its middle (words at a field's side are what is typed in it, or its hint).
            if (Math.Abs(inSub.MidX - f.MidX) > f.W * 0.3 || Math.Abs(inSub.MidY - f.MidY) > f.H * 0.3) continue;
            if (Colours(inSub, f, sub.Dots) is not { } c) continue;
            t.Look = new Look(c.Ink, c.Face, c.Back, f.W / kx, f.H / ky);
        }
        for (var i = 0; i < outList.Count; i++)
            if (Greyed(outList[i].Look, outList, i)) outList[i].Dim = true;
        return outList;
    }

    /// Is a button that looks like *look* drawn greyed out? Its sign barely differs from its face and its face barely
    /// from what is behind it, beside another of its size (*beside*) whose sign stands out, in another colour.
    public static bool Greyed(Look? look, IReadOnlyList<SeenText> beside, int? but = null)
    {
        if (look is not { } m || Rgb.Differ(m.Ink, m.Face) >= Faint || Rgb.Differ(m.Face, m.Back) >= Faint) return false;
        for (var j = 0; j < beside.Count; j++)
        {
            if (j == but || beside[j].Look is not { } o || Rgb.Differ(o.Ink, o.Face) < Plain || Rgb.Differ(o.Ink, m.Ink) < 60) continue;
            var w = o.W / Math.Max(m.W, 1);
            var h = o.H / Math.Max(m.H, 1);
            if (w >= 0.7 && w <= 1.43 && h >= 0.7 && h <= 1.43) return true;
        }
        return false;
    }

    /// The colours of a button: of the words in *l*, of the *face* they are on, of what is right behind the face.
    public static (Rgb Ink, Rgb Face, Rgb Back)? Colours(Box l, Box face, Dots d)
    {
        var b = l.Integral;
        int x0 = (int)b.MinX, x1 = (int)b.MaxX - 1, y0 = (int)b.MinY, y1 = (int)b.MaxY - 1;
        if (x0 < 1 || y0 < 1 || x1 >= d.W - 1 || y1 >= d.H - 1 || x1 <= x0 || y1 <= y0) return null;
        var ring = new List<Rgb>();
        for (var x = x0 - 1; x <= x1 + 1; x++) { ring.Add(d.At(x, y0 - 1)); ring.Add(d.At(x, y1 + 1)); }
        for (var y = y0; y <= y1; y++) { ring.Add(d.At(x0 - 1, y)); ring.Add(d.At(x1 + 1, y)); }
        // Behind the face: a little way out from its edge, all round.
        int fx0 = (int)face.MinX - 3, fx1 = (int)face.MaxX + 2, fy0 = (int)face.MinY - 3, fy1 = (int)face.MaxY + 2;
        var outside = new List<Rgb>();
        void Take(int x, int y) { if (x >= 0 && y >= 0 && x < d.W && y < d.H) outside.Add(d.At(x, y)); }
        if (fx1 > fx0 && fy1 > fy0)
        {
            for (var x = fx0; x <= fx1; x++) { Take(x, fy0); Take(x, fy1); }
            for (var y = fy0; y <= fy1; y++) { Take(fx0, y); Take(fx1, y); }
        }
        if (ring.Count == 0 || outside.Count == 0) return null;
        var f = Rgb.Median(ring);
        var back = Rgb.Median(outside);
        // The words' own colour: what in the box is furthest from the face (the strokes' cores, not their blurred rims).
        var inside = new List<(int Far, Rgb C)>();
        for (var y = y0; y <= y1; y++)
            for (var x = x0; x <= x1; x++)
            {
                var c = d.At(x, y);
                inside.Add((Math.Abs(c.R - f.R) + Math.Abs(c.G - f.G) + Math.Abs(c.B - f.B), c));
            }
        var core = inside.OrderByDescending(p => p.Far).Take(Math.Max(3, inside.Count / 8)).Select(p => p.C).ToList();
        return (Rgb.Median(core), f, back);
    }

    /// The stretches of one colour along row *y* of *d*, each at least *wide*: where a row of faces is crossed, one
    /// stretch per face. Open = it runs out of the part looked at (the backdrop, not a face).
    public static List<(int X0, int X1, bool Open)> Runs(int y, Dots d, int wide)
    {
        var outList = new List<(int, int, bool)>();
        if (y < 0 || y >= d.H || d.W <= 2) return outList;
        var start = 0;
        var first = d.At(0, y);
        var last = first;
        void Close(int end)
        {
            if (end - start + 1 >= wide) outList.Add((start, end, start == 0 || end == d.W - 1));
        }
        for (var x = 1; x < d.W; x++)
        {
            var c = d.At(x, y);
            // A step from the dot before, or a drift from where the stretch began.
            if (!c.Near(last, 24) || !c.Near(first, 48))
            {
                Close(x - 1);
                start = x;
                first = c;
            }
            last = c;
        }
        Close(d.W - 1);
        return outList;
    }

    /// *t* as one piece per drawn face it lies on; null when it lies on one face, on none, or it can't be told.
    /// (Words only: a "word" read across several faces is left as it is. Windows' reader doesn't read lone keys.)
    public static List<SeenText>? Cut(SeenText t, Dots all, double kx, double ky)
    {
        var tokens = t.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (tokens.Length < 2 || t.Words.Count != tokens.Length) return null;
        var l = t.Box.Scaled(kx, ky);
        if (l.H < 5 || l.H > 90 || all.Part(Middle.Room(l)) is not { } sub) return null;
        var d = sub.Dots;
        Box InSub(Box r) => new(r.MinX * kx - sub.X, r.MinY * ky - sub.Y, r.W * kx, r.H * ky);
        var label = InSub(t.Box);
        var gap = Math.Max(2, (int)(label.H * 0.15));
        var wide = Math.Max(4, (int)(label.H * 0.45));
        var touch = Math.Max(2, label.H * 0.2);
        // Right above the words, else right below: on the faces, clear of the letters. A line's box can be as tall as
        // the faces themselves, so also just inside it.
        foreach (var y in new[] { (int)label.MinY - gap, (int)label.MaxY - 1 + gap, (int)label.MinY + gap, (int)label.MaxY - 1 - gap })
        {
            var faces = Runs(y, d, wide);
            if (faces.Count(f => !f.Open) < 2) continue;
            var on = new SortedDictionary<int, List<SeenWord>>();
            var fits = true;
            foreach (var word in t.Words)
            {
                var b = InSub(word.Box);
                var over = Enumerable.Range(0, faces.Count)
                    .Where(i => Math.Min(b.MaxX, faces[i].X1 + 1) - Math.Max(b.MinX, faces[i].X0) >= touch).ToList();
                if (over.Count == 0)
                {
                    // Read off the edge between two faces, not a word.
                    if (word.Text.All(Edges.Contains)) continue;
                    fits = false;
                    break;
                }
                if (over.Count > 1)
                {
                    fits = false;
                    break;
                }
                if (faces[over[0]].Open)
                {
                    fits = false;
                    break;
                }
                if (!on.TryGetValue(over[0], out var list)) on[over[0]] = list = new List<SeenWord>();
                list.Add(new SeenWord(word.Text, word.Box));
            }
            if (!fits || on.Count < 2) continue;
            return on.Values.Select(ws => new SeenText(string.Join(" ", ws.Select(w => w.Text)), Box.Of(ws.Select(w => w.Box)), ws)).ToList();
        }
        return null;
    }
}
