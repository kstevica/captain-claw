// A picture of one window, even when other windows cover it, and the text read off it.
//
// Taken with Windows.Graphics.Capture (the compositor's own picture of the window: it never asks the app, and it has
// what Direct3D and DirectComposition draw), with PrintWindow as the fallback. A capture shows a yellow frame around the
// window unless Windows lets it go without one; where it doesn't, PrintWindow comes first and the capture is only for a
// window PrintWindow gets blank. The picture is cut to the window's visible frame (DWM's extended frame bounds), so a
// point read off it is that point of the window.
//
// Text is read here with Windows' own OCR (Windows.Media.Ocr), in the window's points (1/96 inch from its top-left).
// W0 found it good for interface text from about 14 pixels up, so a window at under 125% is read at twice its size.

using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using Captain.Core.Pictures;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.DirectX.Direct3D11;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;

namespace Captain.Windows.Pictures;

/// A window's picture: the window's frame on screen (pixels) and its scale (pixels per point) when it was taken.
public sealed class Pic : IDisposable
{
    public readonly Bitmap Image;
    public readonly Native.RECT Frame;
    public readonly double Unit;
    public readonly string Way;
    Dots? _dots;

    public Pic(Bitmap image, Native.RECT frame, double unit, string way)
    {
        Image = image;
        Frame = frame;
        Unit = unit;
        Way = way;
    }

    /// The window's size in points.
    public double W => Frame.Width / Unit;
    public double H => Frame.Height / Unit;

    /// The picture's pixels per point.
    public double Scale => Image.Width / Math.Max(W, 1);

    public Dots Dots => _dots ??= Images.ToDots(Image);

    public void Dispose() => Image.Dispose();
}

public static class WindowPicture
{
    [StructLayout(LayoutKind.Sequential)] struct RECTD { public int Left, Top, Right, Bottom; }

    [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr hwnd, int attr, out RECTD value, int size);
    [DllImport("d3d11.dll")] static extern int D3D11CreateDevice(IntPtr adapter, int driverType, IntPtr software, uint flags, IntPtr levels,
        uint levelCount, uint sdk, out IntPtr device, out int level, out IntPtr context);
    [DllImport("d3d11.dll")] static extern int CreateDirect3D11DeviceFromDXGIDevice(IntPtr dxgi, out IntPtr device);

    [ComImport, Guid("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IGraphicsCaptureItemInterop
    {
        IntPtr CreateForWindow(IntPtr window, ref Guid iid);
        IntPtr CreateForMonitor(IntPtr monitor, ref Guid iid);
    }

    const int DWMWA_EXTENDED_FRAME_BOUNDS = 9;
    static readonly Guid ItemIid = new("79C3F95B-31F7-4EC2-A464-632EF5D30760");
    static readonly Guid DxgiDeviceIid = new("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
    static readonly object Lock = new();
    static IDirect3DDevice? _device;
    static bool? _borderless;

    /// The window's visible frame on screen, in pixels (without the invisible edges Windows keeps for resizing).
    public static Native.RECT Frame(IntPtr hwnd)
    {
        if (DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, out var r, Marshal.SizeOf<RECTD>()) == 0 && r.Right > r.Left && r.Bottom > r.Top)
            return new Native.RECT { Left = r.Left, Top = r.Top, Right = r.Right, Bottom = r.Bottom };
        Native.GetWindowRect(hwnd, out var w);
        return w;
    }

    public static double UnitOf(IntPtr hwnd) => Math.Max(96, Native.GetDpiForWindow(hwnd)) / 96.0;

    /// Can a capture go without the yellow frame around the window? Asked of Windows once.
    public static bool Borderless
    {
        get
        {
            if (_borderless is { } b) return b;
            try
            {
                var got = GraphicsCaptureAccess.RequestAccessAsync(GraphicsCaptureAccessKind.Borderless).AsTask().Wait(3000);
                _borderless = got && GraphicsCaptureAccess.RequestAccessAsync(GraphicsCaptureAccessKind.Borderless).AsTask().Result == global::Windows.Security.Authorization.AppCapabilityAccess.AppCapabilityAccessStatus.Allowed;
            }
            catch { _borderless = false; }
            return _borderless.Value;
        }
    }

    /// The way pictures are taken here ("capture" or "print"), for the self-test's notes.
    public static string LastWay { get; private set; } = "";

    /// A picture of *hwnd* as it is now, cut to its frame; null when neither way gives one.
    public static async Task<Pic?> Take(IntPtr hwnd)
    {
        if (!Native.IsWindow(hwnd) || Native.IsIconic(hwnd)) return null;
        var frame = Frame(hwnd);
        if (frame.Width < 8 || frame.Height < 8) return null;
        var unit = UnitOf(hwnd);
        Bitmap? bmp = null;
        var way = "";
        if (Borderless)
        {
            bmp = await Capture(hwnd, frame);
            way = "capture";
        }
        if (bmp == null || Blank(bmp))
        {
            bmp?.Dispose();
            bmp = Print(hwnd, frame);
            way = "print";
            if ((bmp == null || Blank(bmp)) && !Borderless)
            {
                bmp?.Dispose();
                bmp = await Capture(hwnd, frame);
                way = "capture";
            }
        }
        if (bmp == null) return null;
        LastWay = way;
        return new Pic(bmp, frame, unit, way);
    }

    /// Nothing but one dark colour (a window PrintWindow can't draw comes back black).
    static bool Blank(Bitmap bmp)
    {
        var data = bmp.LockBits(new Rectangle(0, 0, bmp.Width, bmp.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            var bytes = new byte[data.Stride * bmp.Height];
            Marshal.Copy(data.Scan0, bytes, 0, bytes.Length);
            var stepY = Math.Max(1, bmp.Height / 40);
            var stepX = Math.Max(1, bmp.Width / 40);
            for (var y = 0; y < bmp.Height; y += stepY)
                for (var x = 0; x < bmp.Width; x += stepX)
                {
                    var i = y * data.Stride + x * 4;
                    if (bytes[i] > 12 || bytes[i + 1] > 12 || bytes[i + 2] > 12) return false;
                }
            return true;
        }
        finally { bmp.UnlockBits(data); }
    }

    /// PrintWindow with PW_RENDERFULLCONTENT: the app draws its window into ours, covered or not.
    static Bitmap? Print(IntPtr hwnd, Native.RECT frame)
    {
        if (!Native.GetWindowRect(hwnd, out var wr) || wr.Width <= 0 || wr.Height <= 0) return null;
        using var whole = new Bitmap(wr.Width, wr.Height, PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(whole))
        {
            var hdc = g.GetHdc();
            var ok = Native.PrintWindow(hwnd, hdc, 2);
            g.ReleaseHdc(hdc);
            if (!ok) return null;
        }
        return Cut(whole, frame.Left - wr.Left, frame.Top - wr.Top, frame.Width, frame.Height);
    }

    static Bitmap? Cut(Bitmap from, int x, int y, int w, int h)
    {
        var r = Rectangle.Intersect(new Rectangle(x, y, w, h), new Rectangle(0, 0, from.Width, from.Height));
        if (r.Width < 8 || r.Height < 8) return null;
        var outBmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(outBmp);
        g.Clear(Color.Black);
        g.DrawImage(from, new Rectangle(r.X - x, r.Y - y, r.Width, r.Height), r, GraphicsUnit.Pixel);
        return outBmp;
    }

    internal static IDirect3DDevice Device()
    {
        lock (Lock)
        {
            if (_device != null) return _device;
            var hr = D3D11CreateDevice(IntPtr.Zero, 1 /* hardware */, IntPtr.Zero, 0x20 /* BGRA */, IntPtr.Zero, 0, 7, out var d3d, out _, out var ctx);
            if (hr < 0) hr = D3D11CreateDevice(IntPtr.Zero, 5 /* WARP */, IntPtr.Zero, 0x20, IntPtr.Zero, 0, 7, out d3d, out _, out ctx);
            Marshal.ThrowExceptionForHR(hr);
            try
            {
                var iid = DxgiDeviceIid;
                Marshal.ThrowExceptionForHR(Marshal.QueryInterface(d3d, in iid, out var dxgi));
                try
                {
                    Marshal.ThrowExceptionForHR(CreateDirect3D11DeviceFromDXGIDevice(dxgi, out var inspectable));
                    try { _device = WinRT.MarshalInterface<IDirect3DDevice>.FromAbi(inspectable); }
                    finally { Marshal.Release(inspectable); }
                }
                finally { Marshal.Release(dxgi); }
            }
            finally
            {
                Marshal.Release(d3d);
                if (ctx != IntPtr.Zero) Marshal.Release(ctx);
            }
            return _device;
        }
    }

    internal static GraphicsCaptureItem ItemFor(IntPtr hwnd)
    {
        var factory = WinRT.ActivationFactory.Get("Windows.Graphics.Capture.GraphicsCaptureItem");
        var interop = factory.AsInterface<IGraphicsCaptureItemInterop>();
        var iid = ItemIid;
        var ptr = interop.CreateForWindow(hwnd, ref iid);
        try { return GraphicsCaptureItem.FromAbi(ptr); }
        finally { Marshal.Release(ptr); }
    }

    /// One frame of the compositor's picture of the window.
    static async Task<Bitmap?> Capture(IntPtr hwnd, Native.RECT frame)
    {
        try
        {
            if (!GraphicsCaptureSession.IsSupported()) return null;
            var item = ItemFor(hwnd);
            var device = Device();
            using var pool = Direct3D11CaptureFramePool.CreateFreeThreaded(device, DirectXPixelFormat.B8G8R8A8UIntNormalized, 1, item.Size);
            using var session = pool.CreateCaptureSession(item);
            session.IsCursorCaptureEnabled = false;
            if (Borderless)
            {
                try { session.IsBorderRequired = false; } catch { }
            }
            var got = new TaskCompletionSource<Direct3D11CaptureFrame>(TaskCreationOptions.RunContinuationsAsynchronously);
            pool.FrameArrived += (p, _) =>
            {
                var f = p.TryGetNextFrame();
                if (f != null && !got.TrySetResult(f)) f.Dispose();
            };
            session.StartCapture();
            var done = await Task.WhenAny(got.Task, Task.Delay(1500));
            if (done != got.Task) return null;
            using var frameNow = got.Task.Result;
            using var sb = await SoftwareBitmap.CreateCopyFromSurfaceAsync(frameNow.Surface, BitmapAlphaMode.Premultiplied);
            using var bgra = sb.BitmapPixelFormat == BitmapPixelFormat.Bgra8 ? null : SoftwareBitmap.Convert(sb, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
            var src = bgra ?? sb;
            var cw = Math.Min(frameNow.ContentSize.Width, src.PixelWidth);
            var ch = Math.Min(frameNow.ContentSize.Height, src.PixelHeight);
            using var whole = Images.FromSoftware(src, cw, ch);
            // The capture holds the window's frame, or its whole rectangle with the invisible edges.
            Native.GetWindowRect(hwnd, out var wr);
            int dx = 0, dy = 0;
            if (Math.Abs(cw - wr.Width) <= 2 && Math.Abs(ch - wr.Height) <= 2)
            {
                dx = frame.Left - wr.Left;
                dy = frame.Top - wr.Top;
            }
            return Cut(whole, dx, dy, frame.Width, frame.Height);
        }
        catch { return null; }
    }
}

/// Reading a window's text off its picture, with Windows' own OCR.
public static class TextRead
{
    static OcrEngine? _engine;

    static OcrEngine Engine() => _engine ??= OcrEngine.TryCreateFromUserProfileLanguages()
        ?? OcrEngine.TryCreateFromLanguage(new global::Windows.Globalization.Language("en-US"))
        ?? throw new InvalidOperationException("Windows has no OCR language installed.");

    public static bool Ready
    {
        get
        {
            try { return Engine() != null; }
            catch { return false; }
        }
    }

    /// The lines of text in *pic*'s part *part* (points in the window; null: all of it), as pieces with their words, in
    /// the window's points.
    public static async Task<List<SeenText>> Lines(Pic pic, Box? part = null)
    {
        var p = part ?? new Box(0, 0, pic.W, pic.H);
        var px = p.Scaled(pic.Scale, pic.Scale).Integral.Intersect(new Box(0, 0, pic.Image.Width, pic.Image.Height));
        if (px is not { } r || r.W < 8 || r.H < 8) return new List<SeenText>();
        // Small print is read at twice its size (W0): text on a window under 125% is about 12 pixels high.
        var k = pic.Scale < 1.2 ? 2.0 : 1.0;
        var most = (double)OcrEngine.MaxImageDimension;
        k = Math.Min(k, most / Math.Max(r.W, r.H));
        // The reader reads nothing in a picture only a line high: it gets a margin around it.
        const int pad = 24;
        var w = (int)Math.Round(r.W * k) + 2 * pad;
        var h = (int)Math.Round(r.H * k) + 2 * pad;
        using var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(bmp))
        {
            using var edge = new SolidBrush(Images.EdgeColour(pic.Image, r));
            g.FillRectangle(edge, 0, 0, w, h);
            g.InterpolationMode = System.Drawing.Drawing2D.InterpolationMode.HighQualityBicubic;
            g.PixelOffsetMode = System.Drawing.Drawing2D.PixelOffsetMode.HighQuality;
            g.DrawImage(pic.Image, new Rectangle(pad, pad, w - 2 * pad, h - 2 * pad), new Rectangle((int)r.X, (int)r.Y, (int)r.W, (int)r.H), GraphicsUnit.Pixel);
        }
        using var sb = Ocr.ToSoftware(bmp);
        var result = await Engine().RecognizeAsync(sb);
        // Pixels of the read picture → points of the window.
        Box ToPoints(global::Windows.Foundation.Rect b) => new(
            ((b.X - pad) / k + r.X) / pic.Scale, ((b.Y - pad) / k + r.Y) / pic.Scale, b.Width / k / pic.Scale, b.Height / k / pic.Scale);
        var outList = new List<SeenText>();
        foreach (var line in result.Lines)
        {
            var words = line.Words.Select(x => new SeenWord(x.Text, ToPoints(x.BoundingRect))).Where(x => x.Text.Trim().Length > 0).ToList();
            if (words.Count == 0) continue;
            var text = string.Join(" ", words.Select(x => x.Text));
            outList.AddRange(Geometry.Pieces(new SeenText(text, Box.Of(words.Select(x => x.Box)), words)));
        }
        return outList;
    }
}

/// Pictures as files and as dots, and what is drawn on them (the refs of things, a ring around a spot).
public static class Images
{
    public static Bitmap FromSoftware(SoftwareBitmap sb, int w, int h)
    {
        var bytes = new byte[sb.PixelWidth * sb.PixelHeight * 4];
        sb.CopyToBuffer(bytes.AsBuffer());
        var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        var data = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        try
        {
            for (var y = 0; y < h; y++)
            {
                // Opaque: a window's picture has nothing to see through.
                var row = new byte[w * 4];
                Buffer.BlockCopy(bytes, y * sb.PixelWidth * 4, row, 0, w * 4);
                for (var i = 3; i < row.Length; i += 4) row[i] = 255;
                Marshal.Copy(row, 0, data.Scan0 + y * data.Stride, row.Length);
            }
        }
        finally { bmp.UnlockBits(data); }
        return bmp;
    }

    /// The picture as red-green-blue-alpha dots.
    public static Dots ToDots(Bitmap bmp)
    {
        var data = bmp.LockBits(new Rectangle(0, 0, bmp.Width, bmp.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            var px = new byte[bmp.Width * bmp.Height * 4];
            var row = new byte[data.Stride];
            for (var y = 0; y < bmp.Height; y++)
            {
                Marshal.Copy(data.Scan0 + y * data.Stride, row, 0, data.Stride);
                for (var x = 0; x < bmp.Width; x++)
                {
                    int s = x * 4, d = (y * bmp.Width + x) * 4;
                    px[d] = row[s + 2];
                    px[d + 1] = row[s + 1];
                    px[d + 2] = row[s];
                    px[d + 3] = 255;
                }
            }
            return new Dots(bmp.Width, bmp.Height, px);
        }
        finally { bmp.UnlockBits(data); }
    }

    /// The colour most of the edge of *r* has (what a margin added around it is filled with).
    public static Color EdgeColour(Bitmap bmp, Box r)
    {
        var counts = new Dictionary<int, int>();
        void Take(int x, int y)
        {
            if (x < 0 || y < 0 || x >= bmp.Width || y >= bmp.Height) return;
            var c = bmp.GetPixel(x, y).ToArgb() | unchecked((int)0xFF000000);
            counts[c] = counts.GetValueOrDefault(c) + 1;
        }
        int x0 = (int)r.MinX, x1 = (int)r.MaxX - 1, y0 = (int)r.MinY, y1 = (int)r.MaxY - 1;
        var step = Math.Max(1, (int)Math.Max(r.W, r.H) / 60);
        for (var x = x0; x <= x1; x += step) { Take(x, y0); Take(x, y1); }
        for (var y = y0; y <= y1; y += step) { Take(x0, y); Take(x1, y); }
        return counts.Count == 0 ? Color.White : Color.FromArgb(counts.OrderByDescending(c => c.Value).First().Key);
    }

    public static Bitmap Crop(Bitmap bmp, Rectangle r)
    {
        r.Intersect(new Rectangle(0, 0, bmp.Width, bmp.Height));
        return bmp.Clone(r, PixelFormat.Format32bppArgb);
    }

    public static Bitmap Resized(Bitmap bmp, double k)
    {
        var w = Math.Max(1, (int)(bmp.Width * k));
        var h = Math.Max(1, (int)(bmp.Height * k));
        var outBmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(outBmp);
        g.InterpolationMode = System.Drawing.Drawing2D.InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = System.Drawing.Drawing2D.PixelOffsetMode.HighQuality;
        g.DrawImage(bmp, 0, 0, w, h);
        return outBmp;
    }

    public static byte[] Png(Bitmap bmp)
    {
        using var ms = new MemoryStream();
        bmp.Save(ms, ImageFormat.Png);
        return ms.ToArray();
    }

    public static byte[] Jpeg(Bitmap bmp, long quality = 72)
    {
        using var ms = new MemoryStream();
        var codec = ImageCodecInfo.GetImageEncoders().First(c => c.FormatID == ImageFormat.Jpeg.Guid);
        using var ps = new EncoderParameters(1);
        ps.Param[0] = new EncoderParameter(Encoder.Quality, quality);
        // JPEG has no alpha: drawn on white first.
        using var flat = new Bitmap(bmp.Width, bmp.Height, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(flat))
        {
            g.Clear(Color.White);
            g.DrawImageUnscaled(bmp, 0, 0);
        }
        flat.Save(ms, codec, ps);
        return ms.ToArray();
    }

    /// *bmp* with each thing's ref drawn on it (boxes in its pixels): a model that sees says the ref, not a point.
    public static Bitmap Marked(Bitmap bmp, IReadOnlyList<(string Ref, Rectangle Box)> marks, double scale)
    {
        var outBmp = new Bitmap(bmp);
        using var g = Graphics.FromImage(outBmp);
        g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
        g.TextRenderingHint = System.Drawing.Text.TextRenderingHint.AntiAliasGridFit;
        var size = (float)Math.Max(9, 8 * scale);
        using var font = new Font("Segoe UI", size, FontStyle.Bold, GraphicsUnit.Pixel);
        using var pen = new Pen(Color.FromArgb(220, 219, 0, 140), (float)Math.Max(1.5, 1.2 * scale));
        using var tag = new SolidBrush(Color.FromArgb(235, 219, 0, 140));
        foreach (var (r, box) in marks)
        {
            g.DrawRectangle(pen, box);
            var text = g.MeasureString(r, font);
            var x = Math.Max(0, box.X);
            var y = Math.Max(0, box.Y - text.Height + 2);
            g.FillRectangle(tag, x, y, text.Width, text.Height - 2);
            g.DrawString(r, font, Brushes.White, x, y - 1);
        }
        return outBmp;
    }

    /// *bmp* with a ring drawn around (x, y) in its pixels: hollow, so what is at the very spot stays visible.
    public static Bitmap Ringed(Bitmap bmp, double x, double y, double scale)
    {
        var outBmp = new Bitmap(bmp);
        using var g = Graphics.FromImage(outBmp);
        g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
        var r = (float)Math.Max(7, 8 * scale);
        var tick = (float)Math.Max(6, 7 * scale);
        var gap = (float)Math.Max(2, 2 * scale);
        void Draw(Color c, float width)
        {
            using var pen = new Pen(c, width);
            g.DrawEllipse(pen, (float)x - r, (float)y - r, 2 * r, 2 * r);
            foreach (var (dx, dy) in new[] { (1f, 0f), (-1f, 0f), (0f, 1f), (0f, -1f) })
                g.DrawLine(pen, (float)x + dx * (r + gap), (float)y + dy * (r + gap), (float)x + dx * (r + gap + tick), (float)y + dy * (r + gap + tick));
        }
        // White under magenta: seen on a dark window and on a light one.
        Draw(Color.White, (float)Math.Max(3.5, 3.5 * scale));
        Draw(Color.FromArgb(219, 0, 140), (float)Math.Max(1.8, 1.8 * scale));
        return outBmp;
    }
}
