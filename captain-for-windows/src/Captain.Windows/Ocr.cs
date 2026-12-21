// Reading text from pictures with Windows' own OCR (Windows.Media.Ocr), and a window's picture with PrintWindow.

using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices.WindowsRuntime;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;

namespace Captain.Windows;

public static class Ocr
{
    public record Word(string Text, double X, double Y, double W, double H);
    public record Result(string Text, List<Word> Words, int Ms);

    public static IReadOnlyList<string> Languages => OcrEngine.AvailableRecognizerLanguages.Select(l => l.LanguageTag).ToList();

    public static int MaxDimension => (int)OcrEngine.MaxImageDimension;

    static OcrEngine Engine(string? lang)
    {
        if (lang != null)
        {
            var e = OcrEngine.TryCreateFromLanguage(new global::Windows.Globalization.Language(lang));
            if (e != null) return e;
        }
        return OcrEngine.TryCreateFromUserProfileLanguages() ?? throw new InvalidOperationException("no OCR language installed");
    }

    public static SoftwareBitmap ToSoftware(Bitmap bmp)
    {
        using var b32 = bmp.PixelFormat == PixelFormat.Format32bppArgb ? null : new Bitmap(bmp.Width, bmp.Height, PixelFormat.Format32bppArgb);
        var src = bmp;
        if (b32 != null)
        {
            using var g = Graphics.FromImage(b32);
            g.DrawImageUnscaled(bmp, 0, 0);
            src = b32;
        }
        var data = src.LockBits(new Rectangle(0, 0, src.Width, src.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            var bytes = new byte[data.Stride * src.Height];
            System.Runtime.InteropServices.Marshal.Copy(data.Scan0, bytes, 0, bytes.Length);
            return SoftwareBitmap.CreateCopyFromBuffer(bytes.AsBuffer(), BitmapPixelFormat.Bgra8, src.Width, src.Height, BitmapAlphaMode.Premultiplied);
        }
        finally { src.UnlockBits(data); }
    }

    public static Result Read(Bitmap bmp, string? lang = "en-US")
    {
        var engine = Engine(lang);
        using var sb = ToSoftware(bmp);
        var t0 = System.Diagnostics.Stopwatch.StartNew();
        var r = engine.RecognizeAsync(sb).AsTask().GetAwaiter().GetResult();
        var ms = (int)t0.ElapsedMilliseconds;
        var words = r.Lines.SelectMany(l => l.Words)
            .Select(w => new Word(w.Text, w.BoundingRect.X, w.BoundingRect.Y, w.BoundingRect.Width, w.BoundingRect.Height)).ToList();
        return new Result(string.Join("\n", r.Lines.Select(l => l.Text)), words, ms);
    }

    public static Bitmap Scale(Bitmap bmp, double by)
    {
        var w = (int)Math.Round(bmp.Width * by);
        var h = (int)Math.Round(bmp.Height * by);
        var out_ = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(out_);
        g.InterpolationMode = System.Drawing.Drawing2D.InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = System.Drawing.Drawing2D.PixelOffsetMode.HighQuality;
        g.DrawImage(bmp, 0, 0, w, h);
        return out_;
    }

    /// A window's picture even when it's covered (PW_RENDERFULLCONTENT, so Chromium and DirectComposition draw too).
    public static Bitmap? Capture(IntPtr hwnd)
    {
        if (!Native.GetWindowRect(hwnd, out var r) || r.Width <= 0 || r.Height <= 0) return null;
        var bmp = new Bitmap(r.Width, r.Height, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(bmp);
        var hdc = g.GetHdc();
        var ok = Native.PrintWindow(hwnd, hdc, 2);
        g.ReleaseHdc(hdc);
        if (ok) return bmp;
        bmp.Dispose();
        return null;
    }
}
