// What is read off a picture of a window, and the picture itself as plain dots. No Windows calls: the boxes are in
// points from the window's top-left corner (a point is 1/96 inch, as on the Mac), a picture's pixels are its own.

namespace Captain.Core.Pictures;

/// A rectangle (CGRect's rules: a point on the left or top edge is inside, on the right or bottom one is not).
public readonly record struct Box(double X, double Y, double W, double H)
{
    public double MinX => X;
    public double MinY => Y;
    public double MaxX => X + W;
    public double MaxY => Y + H;
    public double MidX => X + W / 2;
    public double MidY => Y + H / 2;
    public double Area => W * H;

    /// Smaller by dx and dy on each side (larger when they are below zero).
    public Box Inset(double dx, double dy) => new(X + dx, Y + dy, W - 2 * dx, H - 2 * dy);

    public Box Offset(double dx, double dy) => new(X + dx, Y + dy, W, H);

    public bool Contains(double px, double py) => W > 0 && H > 0 && px >= X && px < MaxX && py >= Y && py < MaxY;

    public bool Contains(Box b) => W > 0 && H > 0 && b.X >= X && b.Y >= Y && b.MaxX <= MaxX && b.MaxY <= MaxY;

    public bool Intersects(Box b) => W > 0 && H > 0 && b.W > 0 && b.H > 0 && b.X < MaxX && X < b.MaxX && b.Y < MaxY && Y < b.MaxY;

    /// Where the two overlap; null when they don't.
    public Box? Intersect(Box b)
    {
        var x0 = Math.Max(X, b.X);
        var y0 = Math.Max(Y, b.Y);
        var x1 = Math.Min(MaxX, b.MaxX);
        var y1 = Math.Min(MaxY, b.MaxY);
        return x1 > x0 && y1 > y0 ? new Box(x0, y0, x1 - x0, y1 - y0) : null;
    }

    public Box Union(Box b)
    {
        var x0 = Math.Min(X, b.X);
        var y0 = Math.Min(Y, b.Y);
        return new Box(x0, y0, Math.Max(MaxX, b.MaxX) - x0, Math.Max(MaxY, b.MaxY) - y0);
    }

    /// Whole numbers: the smallest box of them that holds this one.
    public Box Integral
    {
        get
        {
            var x0 = Math.Floor(X);
            var y0 = Math.Floor(Y);
            return new Box(x0, y0, Math.Ceiling(MaxX) - x0, Math.Ceiling(MaxY) - y0);
        }
    }

    public Box Scaled(double kx, double ky) => new(X * kx, Y * ky, W * kx, H * ky);

    public static Box Of(IEnumerable<Box> boxes)
    {
        Box? all = null;
        foreach (var b in boxes) all = all is { } a ? a.Union(b) : b;
        return all ?? default;
    }
}

public readonly record struct Rgb(int R, int G, int B)
{
    /// How far apart two colours are, on their furthest channel.
    public static int Differ(Rgb a, Rgb b) => Math.Max(Math.Abs(a.R - b.R), Math.Max(Math.Abs(a.G - b.G), Math.Abs(a.B - b.B)));

    public bool Near(Rgb o, int tolerance) => Math.Abs(R - o.R) <= tolerance && Math.Abs(G - o.G) <= tolerance && Math.Abs(B - o.B) <= tolerance;

    public static Rgb Median(IReadOnlyList<Rgb> px)
    {
        int Mid(Func<Rgb, int> pick) => px.Select(pick).OrderBy(v => v).ElementAt(px.Count / 2);
        return new Rgb(Mid(c => c.R), Mid(c => c.G), Mid(c => c.B));
    }
}

/// A picture, or a part of one, as red-green-blue-alpha dots.
public sealed class Dots
{
    public readonly int W;
    public readonly int H;
    public readonly byte[] Px;

    public Dots(int w, int h, byte[] px)
    {
        W = w;
        H = h;
        Px = px;
    }

    public Rgb At(int x, int y)
    {
        var i = (y * W + x) * 4;
        return new Rgb(Px[i], Px[i + 1], Px[i + 2]);
    }

    /// The dots inside *r* (clipped), and where its corner is; null when that is less than 4 by 4.
    public (Dots Dots, int X, int Y)? Part(Box r)
    {
        if (r.Integral.Intersect(new Box(0, 0, W, H)) is not { } c) return null;
        int x0 = (int)c.X, y0 = (int)c.Y, pw = (int)c.W, ph = (int)c.H;
        if (pw < 4 || ph < 4) return null;
        var outPx = new byte[pw * ph * 4];
        for (var y = 0; y < ph; y++) Buffer.BlockCopy(Px, ((y0 + y) * W + x0) * 4, outPx, y * pw * 4, pw * 4);
        return (new Dots(pw, ph, outPx), x0, y0);
    }

    /// *part* (in these dots, clipped), made *by* times smaller: each dot the mean of a block of them.
    public Dots? Shrink(Box part, int by)
    {
        if (part.Integral.Intersect(new Box(0, 0, W, H)) is not { } c || c.W < 4 || c.H < 4) return null;
        by = Math.Max(1, by);
        int x0 = (int)c.X, y0 = (int)c.Y;
        int w = Math.Max(1, (int)c.W / by), h = Math.Max(1, (int)c.H / by);
        var outPx = new byte[w * h * 4];
        for (var y = 0; y < h; y++)
        {
            for (var x = 0; x < w; x++)
            {
                int r = 0, g = 0, b = 0, n = 0;
                for (var dy = 0; dy < by; dy++)
                {
                    var sy = y0 + y * by + dy;
                    if (sy >= H) break;
                    var i = (sy * W + x0 + x * by) * 4;
                    for (var dx = 0; dx < by && x0 + x * by + dx < W; dx++, i += 4)
                    {
                        r += Px[i];
                        g += Px[i + 1];
                        b += Px[i + 2];
                        n++;
                    }
                }
                var o = (y * w + x) * 4;
                n = Math.Max(n, 1);
                outPx[o] = (byte)(r / n);
                outPx[o + 1] = (byte)(g / n);
                outPx[o + 2] = (byte)(b / n);
                outPx[o + 3] = 255;
            }
        }
        return new Dots(w, h, outPx);
    }

    public bool SameAs(Dots o) => o.W == W && o.H == H && Px.AsSpan().SequenceEqual(o.Px);
}

public sealed class SeenWord
{
    public string Text;
    public Box Box;

    public SeenWord(string text, Box box)
    {
        Text = text;
        Box = box;
    }
}

/// How a drawn button looks: the colour of its sign, of its face and of what is behind it; its face's size in points.
public sealed record Look(Rgb Ink, Rgb Face, Rgb Back, double W, double H);

/// A piece of text read off a picture, and where it is.
public sealed class SeenText
{
    public string Text;
    public Box Box;
    public List<SeenWord> Words;
    /// Drawn greyed out: faint on its face, beside others like it that aren't.
    public bool Dim;
    /// How the drawn button it is the words of looks; null when it is on no face of its own.
    public Look? Look;

    public SeenText(string text, Box box, List<SeenWord>? words = null)
    {
        Text = text;
        Box = box;
        Words = words ?? new List<SeenWord>();
    }

    public SeenText Copy() => new(Text, Box, Words.Select(w => new SeenWord(w.Text, w.Box)).ToList()) { Dim = Dim, Look = Look };

    public override string ToString() => $"“{Text}” @{Box.MidX:0},{Box.MidY:0}";
}
