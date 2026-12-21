using Captain.Core.Pictures;
using Xunit;

namespace Captain.Core.Tests;

/// Pictures drawn here, dot by dot: a page, the faces of keys on it, the strokes of their words.
static class Paint
{
    public static Dots Page(int w, int h, Rgb c)
    {
        var px = new byte[w * h * 4];
        var d = new Dots(w, h, px);
        Fill(d, new Box(0, 0, w, h), c);
        return d;
    }

    public static void Fill(Dots d, Box r, Rgb c)
    {
        for (var y = (int)r.MinY; y < (int)r.MaxY; y++)
            for (var x = (int)r.MinX; x < (int)r.MaxX; x++)
            {
                var i = (y * d.W + x) * 4;
                d.Px[i] = (byte)c.R;
                d.Px[i + 1] = (byte)c.G;
                d.Px[i + 2] = (byte)c.B;
                d.Px[i + 3] = 255;
            }
    }

    /// Upright strokes across *label*, as letters would be: two dots wide, every six.
    public static void Words(Dots d, Box label, Rgb ink)
    {
        for (var x = label.MinX + 2; x + 2 <= label.MaxX - 2; x += 6) Fill(d, new Box(x, label.MinY + 2, 2, label.H - 4), ink);
    }

    public static readonly Rgb White = new(255, 255, 255);
}

public class GeometryTests
{
    [Fact]
    public void A_point_on_the_grid_counts_to_a_thousand()
    {
        Assert.Equal("[500, 500]", Geometry.OnGrid(50, 25, 100, 50));
        Assert.Equal("[0, 1000]", Geometry.OnGrid(0, 50, 100, 50));
        Assert.Equal(new[] { 100, 200, 300, 600 }, Geometry.GridBox(new Box(10, 10, 20, 20), 100, 50));
    }

    [Fact]
    public void A_region_comes_in_corners_or_in_a_size()
    {
        // A picture 1000 by 500 of a window 500 by 250 points.
        Assert.Equal(new Box(50, 25, 100, 50), Geometry.RegionInWindow(new double[] { 100, 50, 300, 150 }, 1000, 500, 500, 250));
        // The last two not past the first two: a width and a height.
        Assert.Equal(new Box(300, 150, 50, 25), Geometry.RegionInWindow(new double[] { 600, 300, 100, 50 }, 1000, 500, 500, 250));
        // Partly out of the window: what is in it.
        Assert.Equal(new Box(450, 200, 50, 50), Geometry.RegionInWindow(new double[] { 900, 400, 1200, 700 }, 1000, 500, 500, 250));
    }

    [Fact]
    public void A_region_that_is_no_part_of_the_window_is_none()
    {
        Assert.Null(Geometry.RegionInWindow(new double[] { 0, 0, 10, 10 }, 1000, 500, 500, 250));
        Assert.Null(Geometry.RegionInWindow(new double[] { 1100, 600, 1300, 700 }, 1000, 500, 500, 250));
        Assert.Null(Geometry.RegionInWindow(new double[] { 1, 2, 3 }, 1000, 500, 500, 250));
        Assert.Null(Geometry.RegionInWindow(new double[] { 0, 0, double.NaN, 10 }, 1000, 500, 500, 250));
    }

    [Fact]
    public void A_part_is_made_smaller_by_what_it_holds()
    {
        Assert.Equal(1, Geometry.Fit(100, 100, 1000));
        Assert.Equal(0.8, Geometry.Fit(1000, 1000, 1000), 6);
        // A long strip keeps its detail, up to its longest side.
        Assert.Equal(0.48, Geometry.Fit(5000, 100, 1000), 6);
    }

    [Fact]
    public void A_thin_strip_is_grown_around_its_middle()
    {
        Assert.Equal(new Box(0, 60, 400, 100), Geometry.Shaped(new Box(0, 100, 400, 20), 800, 600));
        Assert.Equal(new Box(0, 0, 400, 100), Geometry.Shaped(new Box(0, 0, 400, 20), 800, 600));
        Assert.Equal(new Box(10, 10, 50, 40), Geometry.Shaped(new Box(10, 10, 50, 40), 800, 600));
        Assert.Equal(new Box(0, 0, 360, 220), Geometry.Around(10, 10, 1000, 800));
        Assert.Equal(new Box(640, 580, 360, 220), Geometry.Around(990, 790, 1000, 800));
    }

    static SeenText Menu() => new("File Edit Help", new Box(0, 0, 120, 10), new List<SeenWord>
    {
        new("File", new Box(0, 0, 20, 10)), new("Edit", new Box(24, 0, 20, 10)), new("Help", new Box(100, 0, 20, 10)),
    });

    [Fact]
    public void A_line_with_words_far_apart_is_cut_in_pieces()
    {
        var pieces = Geometry.Pieces(Menu());
        Assert.Equal(new[] { "File Edit", "Help" }, pieces.Select(p => p.Text));
        Assert.Equal(new Box(0, 0, 44, 10), pieces[0].Box);
        // Words that don't match the line's text: left as it is.
        var odd = new SeenText("File Edit", new Box(0, 0, 120, 10), new List<SeenWord> { new("File", new Box(0, 0, 20, 10)) });
        Assert.Single(Geometry.Pieces(odd));
    }

    [Fact]
    public void Words_are_spotted_in_a_line()
    {
        var line = Menu();
        Assert.Equal(new Box(24, 0, 20, 10), Geometry.Spot("edit", line));
        Assert.Equal(new Box(0, 0, 44, 10), Geometry.Spot("file edit", line));
        Assert.Equal(line.Box, Geometry.Spot("file edit help", line));
        Assert.Null(Geometry.Spot("save", line));
        Assert.Null(Geometry.Spot("", line));
    }

    [Fact]
    public void The_text_at_a_point_is_the_one_it_is_in_else_the_nearest()
    {
        var a = new SeenText("Open", new Box(0, 0, 40, 12));
        var b = new SeenText("Close", new Box(60, 0, 40, 12));
        Assert.Same(a, Geometry.TextAt(10, 6, new[] { a, b }));
        Assert.Same(b, Geometry.TextAt(104, 6, new[] { a, b }));
        Assert.Null(Geometry.TextAt(50, 40, new[] { a, b }));
    }

    [Fact]
    public void Rows_go_top_to_bottom_and_left_to_right()
    {
        var boxes = new[] { new Box(50, 1, 10, 10), new Box(0, 30, 10, 10), new Box(0, 0, 10, 10) };
        Assert.Equal(new[] { boxes[2], boxes[0], boxes[1] }, Geometry.ReadingOrder(boxes, b => b));
    }

    [Fact]
    public void A_place_under_a_window_is_that_windows()
    {
        var places = new[] { new Box(0, 0, 50, 50), new Box(200, 200, 50, 50) };
        Assert.Equal(new[] { places[1] }, Geometry.Uncovered(places, new Box(-10, -10, 100, 100)));
        Assert.True(Geometry.Near(new Box(0, 0, 40, 12), new Box(3, 2, 40, 12)));
        Assert.False(Geometry.Near(new Box(0, 0, 40, 12), new Box(30, 0, 40, 12)));
    }
}

public class MiddleTests
{
    static readonly Rgb Blue = new(40, 90, 220);
    static readonly Box KeyA = new(20, 20, 60, 30);
    static readonly Box LabelA = new(35, 28, 30, 14);
    static readonly Box KeyB = new(84, 20, 60, 30);
    static readonly Box LabelB = new(99, 28, 30, 14);

    static Dots TwoKeys()
    {
        var d = Paint.Page(200, 100, Paint.White);
        Paint.Fill(d, KeyA, Blue);
        Paint.Fill(d, KeyB, Blue);
        Paint.Words(d, LabelA, Paint.White);
        Paint.Words(d, LabelB, Paint.White);
        return d;
    }

    [Fact]
    public void The_face_of_a_key_is_found_around_its_words()
    {
        Assert.Equal(KeyA, Middle.Face(LabelA, TwoKeys()));
        // Words on the page itself are on no face.
        var page = Paint.Page(200, 100, Paint.White);
        Paint.Words(page, LabelA, new Rgb(0, 0, 0));
        Assert.Null(Middle.Face(LabelA, page));
    }

    [Fact]
    public void A_point_on_or_just_beside_a_key_means_its_middle()
    {
        var d = TwoKeys();
        var labels = new[] { LabelA, LabelB };
        var (on, between) = Middle.Choice(24, 23, labels, d, 1);
        Assert.False(between);
        Assert.NotNull(on);
        Assert.Equal(KeyA.MidX, on!.X, 3);
        Assert.Equal(KeyA.MidY, on.Y, 3);
        Assert.Equal(0, on.Label);
        var (beside, _) = Middle.Choice(110, 53, labels, d, 1);
        Assert.Equal(1, beside!.Label);
        Assert.Equal(KeyB, beside.Face);
    }

    [Fact]
    public void A_point_on_the_edge_between_two_keys_means_neither()
    {
        var (found, between) = Middle.Choice(82, 35, new[] { LabelA, LabelB }, TwoKeys(), 1);
        Assert.Null(found);
        Assert.True(between);
    }

    [Fact]
    public void A_point_far_from_every_key_means_none()
    {
        var (found, between) = Middle.Choice(180, 92, new[] { LabelA, LabelB }, TwoKeys(), 1);
        Assert.Null(found);
        Assert.False(between);
    }

    [Fact]
    public void A_picture_at_twice_the_points_is_read_the_same()
    {
        var d = Paint.Page(400, 200, Paint.White);
        Paint.Fill(d, KeyA.Scaled(2, 2), Blue);
        Paint.Words(d, LabelA.Scaled(2, 2), Paint.White);
        var (found, _) = Middle.Choice(23, 48, new[] { LabelA }, d, 2);
        Assert.NotNull(found);
        Assert.Equal(KeyA.MidX, found!.X, 0);
        Assert.Equal(KeyA.MidY, found.Y, 0);
    }
}

public class KeysTests
{
    static readonly Rgb Blue = new(40, 90, 220);
    static readonly Rgb Pale = new(220, 220, 220);
    static readonly Rgb Grey = new(170, 170, 170);
    static readonly Box Lit = new(20, 30, 80, 36);
    static readonly Box LitLabel = new(40, 41, 40, 14);
    static readonly Box Sunk = new(140, 30, 80, 36);
    static readonly Box SunkLabel = new(160, 41, 40, 14);

    static Dots Pair()
    {
        var d = Paint.Page(260, 120, Paint.White);
        Paint.Fill(d, Lit, Blue);
        Paint.Words(d, LitLabel, Paint.White);
        Paint.Fill(d, Sunk, Pale);
        Paint.Words(d, SunkLabel, Grey);
        return d;
    }

    [Fact]
    public void The_colours_of_a_key_are_told()
    {
        var c = Keys.Colours(SunkLabel, Sunk, Pair());
        Assert.NotNull(c);
        Assert.Equal(Grey, c!.Value.Ink);
        Assert.Equal(Pale, c.Value.Face);
        Assert.Equal(Paint.White, c.Value.Back);
    }

    [Fact]
    public void A_key_sunk_into_the_page_beside_a_lit_one_is_greyed()
    {
        var sunk = new Look(Grey, Pale, Paint.White, 80, 36);
        var lit = new SeenText("Go", LitLabel) { Look = new Look(Paint.White, Blue, Paint.White, 80, 36) };
        Assert.True(Keys.Greyed(sunk, new[] { lit }));
        // Alone, or beside one of another size, it can't be told.
        Assert.False(Keys.Greyed(sunk, Array.Empty<SeenText>()));
        var big = new SeenText("Go", LitLabel) { Look = new Look(Paint.White, Blue, Paint.White, 200, 36) };
        Assert.False(Keys.Greyed(sunk, new[] { big }));
        Assert.False(Keys.Greyed(lit.Look, new[] { lit }));
    }

    [Fact]
    public void Reading_a_picture_marks_the_greyed_key()
    {
        var texts = new List<SeenText>
        {
            new("Go", LitLabel, new List<SeenWord> { new("Go", LitLabel) }),
            new("Stop", SunkLabel, new List<SeenWord> { new("Stop", SunkLabel) }),
        };
        var sorted = Keys.Sorted(texts, Pair(), 1);
        Assert.Equal(2, sorted.Count);
        Assert.False(sorted[0].Dim);
        Assert.True(sorted[1].Dim);
        Assert.Equal(80, sorted[1].Look!.W, 3);
    }

    [Fact]
    public void A_line_across_two_keys_is_cut_in_two()
    {
        var d = Paint.Page(260, 120, Paint.White);
        Paint.Fill(d, Lit, Blue);
        Paint.Fill(d, Sunk with { X = 104 }, Blue);
        var left = new Box(40, 41, 40, 14);
        var right = new Box(124, 41, 40, 14);
        Paint.Words(d, left, Paint.White);
        Paint.Words(d, right, Paint.White);
        var line = new SeenText("Keep Toss", left.Union(right), new List<SeenWord> { new("Keep", left), new("Toss", right) });
        var cut = Keys.Sorted(new List<SeenText> { line }, d, 1);
        Assert.Equal(new[] { "Keep", "Toss" }, cut.Select(t => t.Text));
    }
}

public class ChangeTests
{
    [Fact]
    public void Pictures_differ_by_blocks()
    {
        var a = Paint.Page(32, 32, Paint.White);
        var b = Paint.Page(32, 32, Paint.White);
        Assert.Equal(0, Change.Differ(a, b)!.Count);
        // A dot or two is grain.
        Paint.Fill(b, new Box(1, 1, 2, 1), new Rgb(0, 0, 0));
        Assert.Equal(0, Change.Differ(a, b)!.Count);
        Paint.Fill(b, new Box(17, 9, 4, 4), new Rgb(0, 0, 0));
        var diff = Change.Differ(a, b)!;
        Assert.Equal(1, diff.Count);
        Assert.True(diff.On[1 * diff.Cols + 2]);
        Assert.Null(Change.Differ(a, Paint.Page(32, 16, Paint.White)));
        Assert.Equal(9, Change.Grown(diff).Count);
    }

    [Fact]
    public void Changed_places_join_when_a_block_apart()
    {
        var on = new bool[8 * 8];
        on[0] = true;
        on[2] = true;
        on[7 * 8 + 7] = true;
        var places = Change.Places(new Change.Blocks(8, 8, on), null, 64, 60);
        Assert.Equal(2, places.Count);
        Assert.Equal(new Box(0, 0, 24, 8), places[0]);
        // The last block is cut to the picture.
        Assert.Equal(new Box(56, 56, 8, 4), places[1]);
        // What the mask holds doesn't count.
        var mask = new bool[8 * 8];
        mask[7 * 8 + 7] = true;
        Assert.Single(Change.Places(new Change.Blocks(8, 8, on), new Change.Blocks(8, 8, mask), 64, 60));
    }

    [Fact]
    public void The_parts_to_read_hold_whole_lines()
    {
        var line = new SeenText("A long line of text", new Box(10, 100, 400, 14));
        var parts = Change.PartsToRead(new[] { new Box(300, 100, 8, 8) }, new[] { line }, 800, 600);
        Assert.Single(parts);
        Assert.True(parts[0].Contains(line.Box));
    }
}
