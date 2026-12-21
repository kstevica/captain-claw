// --ocr-trial: how well Windows' own OCR reads what agents need from pictures.
//   lines  short interface sentences, drawn as Windows draws text (GDI, ClearType), at small sizes, dark on light
//          and light on dark, read as drawn and scaled up 2x and 3x
//   keys   a pad of drawn keys with one character each, read whole and key by key
// Prints accuracy and time per read. No screen is captured: every picture is drawn here.

using System.Drawing;
using System.Drawing.Imaging;
using System.Windows.Forms;
using Captain.Windows;

namespace CaptainForWindows;

static class OcrTrial
{
    static readonly string[] Lines =
    {
        "Save changes to Quarterly report.docx before closing?",
        "File  Edit  View  Insert  Format  Tools  Help",
        "14 items   2.3 GB free of 476 GB",
        "Sign in with your account to continue",
        "Tuesday, 21 December 2026 11:42",
        "Ctrl+Shift+N   New private window",
        "Build 10.0.405 (x64) - ready",
    };

    static readonly string[] Fonts = { "Segoe UI", "Consolas", "Tahoma" };
    static readonly int[] Sizes = { 8, 9, 10, 11, 12, 13, 14, 16, 18 };
    static readonly double[] Scales = { 1, 2, 3 };

    public static int Run(string[] args)
    {
        if (int.TryParse(Program.Arg(args, "--margin"), out var m)) Margin = m;
        var report = new Dictionary<string, object>
        {
            ["languages"] = Ocr.Languages,
            ["max_dimension"] = Ocr.MaxDimension,
        };
        var lines = new List<Dictionary<string, object>>();
        foreach (var font in Fonts)
        foreach (var dark in new[] { false, true })
        foreach (var px in Sizes)
        foreach (var scale in Scales)
        {
            double chars = 0, words = 0;
            var ms = 0;
            foreach (var line in Lines)
            {
                using var bmp = Render(line, font, px, dark);
                using var big = scale == 1 ? null : Ocr.Scale(bmp, scale);
                var r = Ocr.Read(big ?? bmp);
                ms += r.Ms;
                chars += CharAccuracy(line, r.Text);
                words += WordsFound(line, r.Text);
            }
            lines.Add(new Dictionary<string, object>
            {
                ["font"] = font, ["px"] = px, ["dark"] = dark, ["scale"] = scale,
                ["char_pct"] = (int)Math.Round(100 * chars / Lines.Length),
                ["words_pct"] = (int)Math.Round(100 * words / Lines.Length),
                ["ms_per_read"] = ms / Lines.Length,
            });
        }
        report["lines"] = lines;
        report["keys"] = Keys();
        report["page"] = Page();
        Program.Print(report);
        return 0;
    }

    static int Margin = 60;

    static Bitmap Render(string text, string font, float px, bool dark)
    {
        using var f = new Font(font, px, GraphicsUnit.Pixel);
        var size = TextRenderer.MeasureText(text, f);
        var bg = dark ? Color.FromArgb(32, 32, 32) : Color.White;
        var fg = dark ? Color.FromArgb(230, 230, 230) : Color.FromArgb(20, 20, 20);
        // A wide margin, as on a real screen: Windows' OCR reads nothing in a picture only a line high.
        var bmp = new Bitmap(size.Width + 2 * Margin, size.Height + 2 * Margin, PixelFormat.Format24bppRgb);
        using var g = Graphics.FromImage(bmp);
        g.Clear(bg);
        TextRenderer.DrawText(g, text, f, new Point(Margin, Margin), fg, bg);
        return bmp;
    }

    // ── A whole window of text: how long a read takes at screen sizes ──

    static List<Dictionary<string, object>> Page()
    {
        var rows = new List<Dictionary<string, object>>();
        foreach (var (w, h) in new[] { (1280, 800), (2560, 1440) })
        {
            using var bmp = new Bitmap(w, h, PixelFormat.Format24bppRgb);
            var want = new List<string>();
            using (var g = Graphics.FromImage(bmp))
            using (var f = new Font("Segoe UI", 13, GraphicsUnit.Pixel))
            {
                g.Clear(Color.White);
                for (int y = 20, i = 0; y < h - 30; y += 22, i++)
                    for (var x = 20; x < w - 600; x += 620)
                    {
                        var line = Lines[(i + x) % Lines.Length];
                        TextRenderer.DrawText(g, line, f, new Point(x, y), Color.Black, Color.White);
                        want.Add(line);
                    }
            }
            foreach (var scale in new[] { 1.0, 2.0 })
            {
                using var big = scale == 1 ? null : Ocr.Scale(bmp, scale);
                var pic = big ?? bmp;
                if (Math.Max(pic.Width, pic.Height) > Ocr.MaxDimension) continue;
                var best = int.MaxValue;
                Ocr.Result? r = null;
                for (var k = 0; k < 3; k++) { r = Ocr.Read(pic); best = Math.Min(best, r.Ms); }
                var have = r!.Words.Select(x => x.Text).ToHashSet();
                var words = want.SelectMany(l => Norm(l).Split(' ')).ToList();
                rows.Add(new Dictionary<string, object>
                {
                    ["px"] = $"{w}x{h}", ["scale"] = scale, ["lines"] = want.Count,
                    ["words_found_pct"] = (int)Math.Round(100.0 * words.Count(have.Contains) / words.Count),
                    ["ms"] = best,
                });
            }
        }
        return rows;
    }

    // ── Drawn keys ──

    static readonly string[] Pad = { "7", "8", "9", "÷", "4", "5", "6", "×", "1", "2", "3", "−", "0", ".", "=", "+", "Q", "W", "E", "R", "A", "S", "D", "F" };

    static List<Dictionary<string, object>> Keys()
    {
        var rows = new List<Dictionary<string, object>>();
        foreach (var px in new[] { 12, 16, 20, 28 })
        foreach (var scale in Scales)
        {
            const int key = 44, gap = 6, cols = 8;
            var rowsN = (Pad.Length + cols - 1) / cols;
            using var bmp = new Bitmap(cols * (key + gap) + gap, rowsN * (key + gap) + gap, PixelFormat.Format24bppRgb);
            var boxes = new List<Rectangle>();
            using (var g = Graphics.FromImage(bmp))
            using (var f = new Font("Segoe UI", px, GraphicsUnit.Pixel))
            {
                g.Clear(Color.FromArgb(243, 243, 243));
                for (var i = 0; i < Pad.Length; i++)
                {
                    var r = new Rectangle(gap + i % cols * (key + gap), gap + i / cols * (key + gap), key, key);
                    boxes.Add(r);
                    g.FillRectangle(Brushes.White, r);
                    g.DrawRectangle(Pens.Silver, r);
                    TextRenderer.DrawText(g, Pad[i], f, r, Color.Black, Color.White, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
                }
            }
            using var big = scale == 1 ? null : Ocr.Scale(bmp, scale);
            var whole = Ocr.Read(big ?? bmp);
            var foundWhole = 0;
            for (var i = 0; i < Pad.Length; i++)
            {
                var r = boxes[i];
                var hit = whole.Words.Any(w =>
                {
                    var cx = (w.X + w.W / 2) / scale;
                    var cy = (w.Y + w.H / 2) / scale;
                    return r.Contains((int)cx, (int)cy) && Same(w.Text, Pad[i]);
                });
                if (hit) foundWhole++;
            }
            var foundEach = 0;
            var msEach = 0;
            for (var i = 0; i < Pad.Length; i++)
            {
                using var crop = bmp.Clone(Rectangle.Inflate(boxes[i], 3, 3), PixelFormat.Format24bppRgb);
                // A lone key is too small to read: OCR wants a picture of some size, so set it on a margin.
                using var padded = new Bitmap(crop.Width + 80, crop.Height + 40, PixelFormat.Format24bppRgb);
                using (var g = Graphics.FromImage(padded)) { g.Clear(Color.FromArgb(243, 243, 243)); g.DrawImageUnscaled(crop, 40, 20); }
                using var bigEach = Ocr.Scale(padded, Math.Max(scale, 2));
                var r = Ocr.Read(bigEach);
                msEach += r.Ms;
                if (Same(r.Text.Trim(), Pad[i])) foundEach++;
            }
            rows.Add(new Dictionary<string, object>
            {
                ["px"] = px, ["scale"] = scale, ["keys"] = Pad.Length,
                ["found_reading_whole_pad"] = foundWhole, ["ms_whole"] = whole.Ms,
                ["found_key_by_key"] = foundEach, ["ms_key_by_key_total"] = msEach,
            });
        }
        return rows;
    }

    static bool Same(string got, string want)
    {
        got = got.Trim();
        if (got == want) return true;
        // The usual stand-ins OCR gives for symbols.
        return (want, got) switch
        {
            ("×", "x" or "X") => true,
            ("−", "-" or "—" or "–") => true,
            ("÷", "+") => false,
            ("0", "O" or "o") => true,
            _ => string.Equals(got, want, StringComparison.OrdinalIgnoreCase),
        };
    }

    static string Norm(string s) => string.Join(' ', s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

    static double CharAccuracy(string want, string got)
    {
        var a = Norm(want);
        var b = Norm(got);
        var d = Levenshtein(a, b);
        return Math.Max(0, 1 - (double)d / a.Length);
    }

    static double WordsFound(string want, string got)
    {
        var have = Norm(got).Split(' ').ToHashSet();
        var words = Norm(want).Split(' ');
        return (double)words.Count(have.Contains) / words.Length;
    }

    static int Levenshtein(string a, string b)
    {
        var prev = new int[b.Length + 1];
        var cur = new int[b.Length + 1];
        for (var j = 0; j <= b.Length; j++) prev[j] = j;
        for (var i = 1; i <= a.Length; i++)
        {
            cur[0] = i;
            for (var j = 1; j <= b.Length; j++)
                cur[j] = Math.Min(Math.Min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
            (prev, cur) = (cur, prev);
        }
        return prev[b.Length];
    }
}
