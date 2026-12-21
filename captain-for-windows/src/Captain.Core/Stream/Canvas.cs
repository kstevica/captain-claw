// The stream's picture as it is put together (the Mac's StageComposer does this with Core Image): black, the window
// fitted into it, the panel in a corner, then NV12 for the encoder. Plain arithmetic on blue-green-red-alpha rows, so
// it is the same on every PC and testable without one. Made smaller with care, so small print stays readable: halved
// two by two while it is at least twice too big, then the rest bilinear.

namespace Captain.Core.Stream;

public sealed class Canvas
{
    public readonly int W, H;
    /// Blue, green, red, alpha; rows of W × 4 bytes.
    public readonly byte[] Pixels;
    byte[] _half = System.Array.Empty<byte>(), _half2 = System.Array.Empty<byte>();

    public Canvas(int w, int h)
    {
        if (w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0) throw new ArgumentException("A stream's size is even, and at least 2 × 2.");
        W = w;
        H = h;
        Pixels = new byte[w * h * 4];
        Clear();
    }

    public void Clear()
    {
        var p = Pixels.AsSpan();
        p.Clear();
        for (var i = 3; i < p.Length; i += 4) p[i] = 255;
    }

    /// *from* (a part of *src*, rows of *stride* bytes) drawn into *to* (a part of the canvas), made to fit it.
    public void Draw(byte[] src, int stride, Area from, Area to)
    {
        to = Clip(to, W, H);
        if (from.W < 1 || from.H < 1 || to.Empty) return;
        // At least twice too big: halved first (each dot the mean of four), as often as it takes.
        while (from.W >= 2 * to.W && from.H >= 2 * to.H && from.W >= 2 && from.H >= 2)
        {
            var hw = from.W / 2;
            var hh = from.H / 2;
            var into = _half == src ? _half2 : _half;
            if (into.Length < hw * hh * 4) into = new byte[hw * hh * 4];
            Halve(src, stride, from, into, hw, hh);
            if (_half == src) _half2 = into; else _half = into;
            src = into;
            stride = hw * 4;
            from = new Area(0, 0, hw, hh);
        }
        if (from.W == to.W && from.H == to.H) Copy(src, stride, from, to);
        else Bilinear(src, stride, from, to);
    }

    static Area Clip(Area a, int w, int h)
    {
        var x = Math.Max(0, a.X);
        var y = Math.Max(0, a.Y);
        return new Area(x, y, Math.Min(w, a.Right) - x, Math.Min(h, a.Bottom) - y);
    }

    static void Halve(byte[] src, int stride, Area from, byte[] dst, int hw, int hh)
    {
        Parallel.For(0, hh, y =>
        {
            var r0 = (from.Y + 2 * y) * stride + from.X * 4;
            var r1 = r0 + stride;
            var o = y * hw * 4;
            for (var x = 0; x < hw; x++)
            {
                var a = r0 + 8 * x;
                var b = r1 + 8 * x;
                for (var k = 0; k < 3; k++) dst[o + k] = (byte)((src[a + k] + src[a + 4 + k] + src[b + k] + src[b + 4 + k] + 2) >> 2);
                dst[o + 3] = 255;
                o += 4;
            }
        });
    }

    void Copy(byte[] src, int stride, Area from, Area to)
    {
        for (var y = 0; y < to.H; y++)
        {
            System.Array.Copy(src, (from.Y + y) * stride + from.X * 4, Pixels, ((to.Y + y) * W + to.X) * 4, to.W * 4);
            for (var i = ((to.Y + y) * W + to.X) * 4 + 3; i < ((to.Y + y) * W + to.Right) * 4; i += 4) Pixels[i] = 255;
        }
    }

    void Bilinear(byte[] src, int stride, Area from, Area to)
    {
        // Where each column and row of *to* reads from, in 1/256ths, centre on centre.
        var xs = new int[to.W];
        var fx = new int[to.W];
        for (var x = 0; x < to.W; x++)
        {
            var s = Math.Clamp(((x + 0.5) * from.W / to.W - 0.5) * 256, 0, (from.W - 1) * 256.0);
            xs[x] = (int)s >> 8;
            fx[x] = (int)s & 255;
        }
        var dst = Pixels;
        var w = W;
        Parallel.For(0, to.H, y =>
        {
            var s = Math.Clamp(((y + 0.5) * from.H / to.H - 0.5) * 256, 0, (from.H - 1) * 256.0);
            var sy = (int)s >> 8;
            var fy = (int)s & 255;
            var r0 = (from.Y + sy) * stride + from.X * 4;
            var r1 = sy + 1 < from.H ? r0 + stride : r0;
            var o = ((to.Y + y) * w + to.X) * 4;
            for (var x = 0; x < to.W; x++)
            {
                var a = r0 + xs[x] * 4;
                var b = r1 + xs[x] * 4;
                var step = xs[x] + 1 < from.W ? 4 : 0;
                var f = fx[x];
                for (var k = 0; k < 3; k++)
                {
                    var top = src[a + k] * (256 - f) + src[a + step + k] * f;
                    var bottom = src[b + k] * (256 - f) + src[b + step + k] * f;
                    dst[o + k] = (byte)((top * (256 - fy) + bottom * fy + 32768) >> 16);
                }
                dst[o + 3] = 255;
                o += 4;
            }
        });
    }

    /// The canvas as NV12 (a plane of light, then colour at half size, two by two), BT.709 in the video range, which
    /// is what the encoder is told it is.
    public void ToNv12(byte[] nv12)
    {
        if (nv12.Length < W * H * 3 / 2) throw new ArgumentException("too small for the picture", nameof(nv12));
        var src = Pixels;
        var w = W;
        var h = H;
        Parallel.For(0, h / 2, half =>
        {
            var y = half * 2;
            var r0 = y * w * 4;
            var r1 = r0 + w * 4;
            var y0 = y * w;
            var y1 = y0 + w;
            var c = w * h + half * w;
            for (var x = 0; x < w; x += 2)
            {
                int sr = 0, sg = 0, sb = 0;
                for (var k = 0; k < 2; k++)
                {
                    var p = r0 + (x + k) * 4;
                    int b = src[p], g = src[p + 1], r = src[p + 2];
                    nv12[y0 + x + k] = Luma(r, g, b);
                    sr += r; sg += g; sb += b;
                    p = r1 + (x + k) * 4;
                    b = src[p]; g = src[p + 1]; r = src[p + 2];
                    nv12[y1 + x + k] = Luma(r, g, b);
                    sr += r; sg += g; sb += b;
                }
                sr = (sr + 2) >> 2; sg = (sg + 2) >> 2; sb = (sb + 2) >> 2;
                nv12[c + x] = (byte)Math.Clamp((-26 * sr - 87 * sg + 112 * sb + 32768 + 128) >> 8, 16, 240);
                nv12[c + x + 1] = (byte)Math.Clamp((112 * sr - 102 * sg - 10 * sb + 32768 + 128) >> 8, 16, 240);
            }
        });
    }

    static byte Luma(int r, int g, int b) => (byte)((47 * r + 157 * g + 16 * b + 4096 + 128) >> 8);
}
