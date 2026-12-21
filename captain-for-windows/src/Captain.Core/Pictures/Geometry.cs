// Boxes in a picture of a window: which share a row, the order a person reads them in, the piece of text at a point,
// where words stand inside a longer piece, a place on the grid an agent is told (0 to 1000 across and down), and the
// part of a window a region names (the Mac's Geometry, CloseRead and ActKinds.shot rules).

using Captain.Core.Hands;

namespace Captain.Core.Pictures;

public static class Geometry
{
    /// Boxes into rows, top to bottom, each row left to right. Two boxes share a row when their middles are within half
    /// the lower one's height.
    public static List<List<T>> Rows<T>(IEnumerable<T> items, Func<T, Box> box)
    {
        var rows = new List<List<T>>();
        double mid = 0, height = 0;
        foreach (var item in items.OrderBy(i => box(i).MidY))
        {
            var b = box(item);
            if (rows.Count > 0 && Math.Abs(b.MidY - mid) <= Math.Min(b.H, height) * 0.5) rows[^1].Add(item);
            else
            {
                rows.Add(new List<T> { item });
                mid = b.MidY;
                height = b.H;
            }
        }
        return rows.Select(r => r.OrderBy(i => box(i).MinX).ToList()).ToList();
    }

    public static List<T> ReadingOrder<T>(IEnumerable<T> items, Func<T, Box> box) => Rows(items, box).SelectMany(r => r).ToList();

    /// A line cut where its words stand far apart (columns, a row of buttons): each run of words that belong together
    /// becomes a piece of its own.
    public static List<SeenText> Pieces(SeenText line, double gap = 2.2)
    {
        var tokens = line.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (line.Words.Count <= 1 || line.Words.Count != tokens.Length) return new List<SeenText> { line };
        var outList = new List<SeenText>();
        var run = new List<SeenWord>();
        void Close()
        {
            if (run.Count == 0) return;
            outList.Add(new SeenText(string.Join(" ", run.Select(w => w.Text)), Box.Of(run.Select(w => w.Box)), run.ToList()));
            run.Clear();
        }
        foreach (var w in line.Words)
        {
            if (run.Count > 0 && w.Box.MinX - run[^1].Box.MaxX > gap * Math.Max(line.Box.H, 1)) Close();
            run.Add(w);
        }
        Close();
        return outList.Count == 0 ? new List<SeenText> { line } : outList;
    }

    /// The piece of text at a point, or the nearest within *reach*.
    public static SeenText? TextAt(double x, double y, IEnumerable<SeenText> texts, double reach = 6)
    {
        var list = texts.ToList();
        var inside = list.Where(t => t.Box.Contains(x, y)).OrderBy(t => t.Box.Area).FirstOrDefault();
        if (inside != null) return inside;
        return list.Where(t => t.Box.Inset(-reach, -reach).Contains(x, y))
            .OrderBy(t => Math.Sqrt(Math.Pow(t.Box.MidX - x, 2) + Math.Pow(t.Box.MidY - y, 2))).FirstOrDefault();
    }

    /// The words of *t* that say *want* (normalised): their own box when they are words in a row inside a longer piece,
    /// the whole piece's box when it says just that, null when it doesn't say it.
    public static Box? Spot(string want, SeenText t)
    {
        var n = OutlineText.Norm(t.Text);
        if (want.Length == 0) return null;
        if (n == want) return t.Box;
        var tokens = want.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var words = t.Words.Select(w => OutlineText.Norm(w.Text)).ToList();
        if (tokens.Length > 0 && words.Count >= tokens.Length)
        {
            for (var i = 0; i + tokens.Length <= words.Count; i++)
            {
                if (!words.Skip(i).Take(tokens.Length).SequenceEqual(tokens)) continue;
                return Box.Of(t.Words.Skip(i).Take(tokens.Length).Select(w => w.Box));
            }
        }
        // Words without boxes of their own: the piece is all there is to point at.
        return t.Words.Count == 0 && n.Split(' ').Contains(want) ? t.Box : null;
    }

    /// The same words at about the same place (a ref keeps its piece of text from one reading to the next).
    public static bool Near(Box a, Box b) =>
        Math.Sqrt(Math.Pow(a.MidX - b.MidX, 2) + Math.Pow(a.MidY - b.MidY, 2)) <= Math.Max(6, Math.Min(a.H, b.H) * 0.7);

    /// A point of a window, as an agent counts it: on the grid of the window's picture, 0 to 1000 across and down.
    public static string OnGrid(double x, double y, double w, double h) =>
        $"[{(int)Math.Round(x / Math.Max(w, 1) * 1000, MidpointRounding.AwayFromZero)}, {(int)Math.Round(y / Math.Max(h, 1) * 1000, MidpointRounding.AwayFromZero)}]";

    public static int[] GridBox(Box r, double w, double h) => new[]
    {
        (int)Math.Floor(r.MinX / Math.Max(w, 1) * 1000), (int)Math.Floor(r.MinY / Math.Max(h, 1) * 1000),
        (int)Math.Ceiling(r.MaxX / Math.Max(w, 1) * 1000), (int)Math.Ceiling(r.MaxY / Math.Max(h, 1) * 1000),
    };

    /// [left, top, right, bottom] in a picture's pixels, or in whatever size *pixels* names (or [x, y, width, height],
    /// when the last two aren't past the first two), as a part of a window *window* points large, in points from its
    /// corner. Null when nothing of it is in the window, or it is under 8 points either way.
    public static Box? RegionInWindow(IReadOnlyList<double> r, double pixW, double pixH, double winW, double winH)
    {
        if (r.Count != 4 || pixW <= 0 || pixH <= 0 || r.Any(v => !double.IsFinite(v))) return null;
        var corners = r[2] > r[0] && r[3] > r[1];
        var w = corners ? r[2] - r[0] : r[2];
        var h = corners ? r[3] - r[1] : r[3];
        if (w <= 0 || h <= 0) return null;
        var kx = winW / pixW;
        var ky = winH / pixH;
        var got = new Box(r[0] * kx, r[1] * ky, w * kx, h * ky).Intersect(new Box(0, 0, winW, winH));
        return got is { } g && g.W >= 8 && g.H >= 8 ? g : null;
    }

    /// The widest a part's picture may be for its height (and the tallest for its width): a strip thinner than that is a
    /// shape many models read badly, with points far off.
    public const double PartShape = 4;

    /// *part* of a window *w* by *h* made no thinner than PartShape allows: grown around its middle, kept inside.
    public static Box Shaped(Box part, double w, double h)
    {
        var p = part;
        if (p.W > p.H * PartShape)
        {
            var nh = Math.Min(h, p.W / PartShape);
            p = new Box(p.X, Math.Min(Math.Max(p.MidY - nh / 2, 0), Math.Max(h - nh, 0)), p.W, nh);
        }
        else if (p.H > p.W * PartShape)
        {
            var nw = Math.Min(w, p.H / PartShape);
            p = new Box(Math.Min(Math.Max(p.MidX - nw / 2, 0), Math.Max(w - nw, 0)), p.Y, nw, p.H);
        }
        return p;
    }

    /// How much a part's picture, *pw* by *ph* pixels, is made smaller to go to a model: by how much it holds, not by
    /// its longer side (a wide part keeps its detail). *side*: the longer side asked for a whole picture.
    public static double Fit(double pw, double ph, double side)
    {
        var room = side * side * 0.64;
        var byArea = Math.Sqrt(room / Math.Max(pw * ph, 1));
        var bySide = 2400 / Math.Max(Math.Max(pw, ph), 1);
        return Math.Min(1, Math.Min(byArea, bySide));
    }

    /// The part of a window *w* by *h* shown around a point of it: wide enough to hold what is beside it.
    public static Box Around(double x, double y, double w, double h, double width = 360, double height = 220)
    {
        var pw = Math.Min(width, w);
        var ph = Math.Min(height, h);
        return new Box(Math.Min(Math.Max(x - pw / 2, 0), Math.Max(w - pw, 0)), Math.Min(Math.Max(y - ph / 2, 0), Math.Max(h - ph, 0)), pw, ph);
    }

    /// The places of *places* that a window lying at *over* doesn't cover (a place mostly under it is that window's).
    public static List<Box> Uncovered(IEnumerable<Box> places, Box over) => places.Where(p =>
    {
        var both = p.Intersect(over.Inset(-4, -4));
        return both is not { } b || b.Area < p.Area * 0.6;
    }).ToList();
}
