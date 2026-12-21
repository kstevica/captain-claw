// The window that is streamed, as the compositor draws it (Windows.Graphics.Capture, continuously; the Mac's
// StageCapture uses ScreenCaptureKit): even when other windows cover it, without the mouse pointer, and without the
// yellow frame wherever Windows lets a capture go without one. Each new picture is copied off the graphics card, at
// most as often as the stream shows them, and kept with the part of it that is the window's visible frame.

using System.Runtime.InteropServices.WindowsRuntime;
using Captain.Core.Stream;
using Captain.Windows.Pictures;
using Windows.Graphics;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.Imaging;

namespace Captain.Windows.Stream;

public sealed class StageCapture : IDisposable
{
    /// The window's picture: *Part* of *Pixels* (blue-green-red-alpha rows of *Stride* bytes) is the window.
    public sealed record Shot(byte[] Pixels, int Stride, Area Part, long Number);

    readonly IntPtr _hwnd;
    readonly GraphicsCaptureItem _item;
    readonly Direct3D11CaptureFramePool _pool;
    readonly GraphicsCaptureSession _session;
    readonly TimeSpan _every;
    readonly object _lock = new();
    SizeInt32 _size;
    Shot? _last;
    byte[] _spare = System.Array.Empty<byte>();
    long _taken;
    DateTime _lastAt = DateTime.MinValue;
    int _busy;
    bool _closed;

    public IntPtr Window => _hwnd;
    /// Pictures taken, for the checks.
    public long Taken => Interlocked.Read(ref _taken);
    /// The window was closed (or can't be captured any more).
    public bool Closed { get { lock (_lock) return _closed; } }

    StageCapture(IntPtr hwnd, GraphicsCaptureItem item, int fps)
    {
        _hwnd = hwnd;
        _item = item;
        _every = TimeSpan.FromSeconds(1.0 / Math.Max(1, fps) * 0.9);
        _size = item.Size;
        _pool = Direct3D11CaptureFramePool.CreateFreeThreaded(WindowPicture.Device(), DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, _size);
        _session = _pool.CreateCaptureSession(item);
        _session.IsCursorCaptureEnabled = false;
        if (WindowPicture.Borderless)
        {
            try { _session.IsBorderRequired = false; } catch { }
        }
        _pool.FrameArrived += Arrived;
        _item.Closed += (_, _) => { lock (_lock) _closed = true; };
    }

    /// *hwnd* captured until Dispose, at most *fps* pictures a second; null with *problem* when Windows won't.
    public static StageCapture? Open(IntPtr hwnd, int fps, out string? problem)
    {
        problem = null;
        try
        {
            if (!GraphicsCaptureSession.IsSupported())
            {
                problem = "This Windows can't capture a window.";
                return null;
            }
            if (!Native.IsWindow(hwnd))
            {
                problem = "That window is gone.";
                return null;
            }
            var c = new StageCapture(hwnd, WindowPicture.ItemFor(hwnd), fps);
            c._session.StartCapture();
            return c;
        }
        catch (Exception e)
        {
            problem = $"The window couldn't be captured: {e.Message.TrimEnd('.')}.";
            return null;
        }
    }

    /// The newest picture of the window, or null before the first.
    public Shot? Last { get { lock (_lock) return _last; } }

    void Arrived(Direct3D11CaptureFramePool pool, object _)
    {
        var frame = pool.TryGetNextFrame();
        if (frame == null) return;
        var now = DateTime.UtcNow;
        if (now - _lastAt < _every || Interlocked.Exchange(ref _busy, 1) == 1)
        {
            frame.Dispose();
            return;
        }
        _lastAt = now;
        _ = Take(frame);
    }

    async Task Take(Direct3D11CaptureFrame frame)
    {
        try
        {
            var content = frame.ContentSize;
            using (frame)
            {
                using var sb = await SoftwareBitmap.CreateCopyFromSurfaceAsync(frame.Surface, BitmapAlphaMode.Ignore);
                var w = sb.PixelWidth;
                var h = sb.PixelHeight;
                var buf = _spare.Length == w * h * 4 ? _spare : new byte[w * h * 4];
                sb.CopyToBuffer(buf.AsBuffer());
                var cw = Math.Min(content.Width, w);
                var ch = Math.Min(content.Height, h);
                // The capture holds the window's frame, or its whole rectangle with the invisible edges around it.
                var part = new Area(0, 0, cw, ch);
                Native.GetWindowRect(_hwnd, out var wr);
                var f = WindowPicture.Frame(_hwnd);
                if (Math.Abs(cw - wr.Width) <= 2 && Math.Abs(ch - wr.Height) <= 2)
                {
                    var dx = Math.Clamp(f.Left - wr.Left, 0, cw - 1);
                    var dy = Math.Clamp(f.Top - wr.Top, 0, ch - 1);
                    part = new Area(dx, dy, Math.Min(f.Width, cw - dx), Math.Min(f.Height, ch - dy));
                }
                lock (_lock)
                {
                    _spare = _last != null && _last.Pixels != buf ? _last.Pixels : System.Array.Empty<byte>();
                    _last = new Shot(buf, w * 4, part, Interlocked.Increment(ref _taken));
                }
            }
            // The window changed size: the pool follows, so the next pictures are whole.
            if (content.Width != _size.Width || content.Height != _size.Height)
            {
                _size = content;
                _pool.Recreate(WindowPicture.Device(), DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, content);
            }
        }
        catch { }
        finally { Interlocked.Exchange(ref _busy, 0); }
    }

    public void Dispose()
    {
        lock (_lock) _closed = true;
        try { _pool.FrameArrived -= Arrived; } catch { }
        try { _session.Dispose(); } catch { }
        try { _pool.Dispose(); } catch { }
    }
}
