// The picture of a stream (the Mac's Stage.swift): the selected window, fitted into the size the person chose
// without changing its shape (bars where it doesn't fill), with Captain's own window drawn on top in a corner when
// they want that. This is where things go; the drawing is in Captain.Windows (StageComposer.cs).

namespace Captain.Core.Stream;

/// A place in a picture, in whole pixels, counted from the top left.
public readonly record struct Area(int X, int Y, int W, int H)
{
    public static readonly Area None = new(0, 0, 0, 0);
    public int Right => X + W;
    public int Bottom => Y + H;
    public bool Empty => W <= 0 || H <= 0;
    public override string ToString() => $"{W}x{H} at {X},{Y}";
}

public static class StageCorner
{
    public const string TopLeft = "topLeft", TopRight = "topRight", BottomLeft = "bottomLeft", BottomRight = "bottomRight";

    public static readonly (string Id, string Label)[] All =
    {
        (TopLeft, "Top left"), (TopRight, "Top right"), (BottomLeft, "Bottom left"), (BottomRight, "Bottom right"),
    };

    public static string Fix(string? id) => All.Any(c => c.Id == id) ? id! : BottomRight;
}

public static class Stage
{
    public sealed record Size(string Name, int Width, int Height)
    {
        public string Id => $"{Width}x{Height}";
    }

    public static readonly Size[] Sizes =
    {
        new("1280 × 720 (720p)", 1280, 720),
        new("1920 × 1080 (1080p)", 1920, 1080),
        new("2560 × 1440 (1440p)", 2560, 1440),
        new("1080 × 1920 (upright)", 1080, 1920),
    };
    public static readonly int[] Rates = { 30, 60 };
    public static readonly int[] Kbps = { 2500, 4500, 6000, 9000, 12000 };
    /// How much of the stream's width Captain's window takes.
    public static readonly double[] Shares = { 0.2, 0.3, 0.4 };

    public static Size SizeOf(string? id) => Sizes.FirstOrDefault(s => s.Id == id) ?? Sizes[1];

    static double Round(double x) => Math.Round(x, MidpointRounding.AwayFromZero);

    /// Where *content* goes in *canvas*: as large as fits, its shape kept, in the middle.
    public static Area Fit(double contentW, double contentH, double canvasW, double canvasH)
    {
        if (contentW < 1 || contentH < 1 || canvasW < 1 || canvasH < 1) return Area.None;
        var s = Math.Min(canvasW / contentW, canvasH / contentH);
        var w = Math.Min(canvasW, Math.Max(1, Round(contentW * s)));
        var h = Math.Min(canvasH, Math.Max(1, Round(contentH * s)));
        return new Area((int)Math.Floor((canvasW - w) / 2), (int)Math.Floor((canvasH - h) / 2), (int)w, (int)h);
    }

    /// Where Captain's window (*panel*, in its own pixels) goes: *share* of the stream's width, never more than half
    /// its height, never drawn larger than it is, a little in from the corner.
    public static Area Overlay(double panelW, double panelH, double canvasW, double canvasH, string corner, double share)
    {
        if (panelW < 1 || panelH < 1) return Area.None;
        var s = Math.Min(1, Math.Min(canvasW * share / panelW, canvasH * 0.5 / panelH));
        var w = Math.Max(1, Round(panelW * s));
        var h = Math.Max(1, Round(panelH * s));
        var m = Round(Math.Min(canvasW, canvasH) * 0.02);
        var left = corner is StageCorner.TopLeft or StageCorner.BottomLeft;
        var top = corner is StageCorner.TopLeft or StageCorner.TopRight;
        return new Area((int)(left ? m : canvasW - m - w), (int)(top ? m : canvasH - m - h), (int)w, (int)h);
    }
}
