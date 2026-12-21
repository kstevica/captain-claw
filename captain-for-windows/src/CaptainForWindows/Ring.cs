// The ring by the pointer while the ask key is held (HoldKey.swift): it shows only once the key has been held a
// moment (quick taps show nothing), fills in purple, turns green when Captain opens, then goes. It never takes
// a click or the keyboard, and stays out of screenshots (Captain's own "whole screen" one included).

using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using Path = System.Windows.Shapes.Path;
using Ellipse = System.Windows.Shapes.Ellipse;
using System.Windows.Threading;
using Captain.Windows;

namespace CaptainForWindows;

sealed class Ring : Window
{
    const double Size = 46;
    readonly Func<double> _progress;
    readonly Func<TimeSpan> _hold;
    readonly Path _arc = new() { StrokeThickness = 4, Stroke = Theme.Accent, StrokeStartLineCap = PenLineCap.Round, StrokeEndLineCap = PenLineCap.Round };
    readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromMilliseconds(33) };
    DateTime _since;
    bool _holding;

    [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int i);
    [DllImport("user32.dll")] static extern int SetWindowLong(IntPtr h, int i, int v);
    [DllImport("user32.dll")] static extern bool SetWindowDisplayAffinity(IntPtr h, uint affinity);

    public Ring(Func<double> progress, Func<TimeSpan> hold)
    {
        _progress = progress;
        _hold = hold;
        WindowStyle = WindowStyle.None;
        AllowsTransparency = true;
        Background = Brushes.Transparent;
        Topmost = true;
        ShowInTaskbar = false;
        ShowActivated = false;
        Width = Height = Size;
        ResizeMode = ResizeMode.NoResize;
        Content = new System.Windows.Controls.Grid
        {
            Children =
            {
                new Ellipse { Fill = new SolidColorBrush(Color.FromArgb(0xD8, 0x1E, 0x1E, 0x24)) },
                new Ellipse { Margin = new Thickness(5), Stroke = new SolidColorBrush(Color.FromArgb(0x50, 0xFF, 0xFF, 0xFF)), StrokeThickness = 4 },
                _arc,
            },
        };
        SourceInitialized += (_, _) =>
        {
            var h = new WindowInteropHelper(this).Handle;
            // Click-through, never active, not in Alt+Tab.
            SetWindowLong(h, -20, GetWindowLong(h, -20) | 0x20 | 0x08000000 | 0x80);
            SetWindowDisplayAffinity(h, 0x11);   // WDA_EXCLUDEFROMCAPTURE
        };
        _timer.Tick += (_, _) => Draw();
    }

    public void Holding(bool on)
    {
        _holding = on;
        if (on)
        {
            _since = DateTime.UtcNow;
            _arc.Stroke = Theme.Accent;
            _timer.Start();
        }
        else
        {
            _timer.Stop();
            Hide();
        }
    }

    public async void Fired()
    {
        _holding = false;
        _timer.Stop();
        if (!IsVisible) return;
        _arc.Stroke = new SolidColorBrush(Color.FromRgb(0x4C, 0xC9, 0x6B));
        _arc.Data = Arc(1);
        await Task.Delay(350);
        if (!_holding) Hide();
    }

    void Draw()
    {
        if (!_holding) return;
        var wait = TimeSpan.FromSeconds(Math.Min(0.35, _hold().TotalSeconds / 2));
        if (DateTime.UtcNow - _since < wait) return;
        if (!IsVisible) Place();
        _arc.Data = Arc(_progress());
    }

    void Place()
    {
        Native.GetCursorPos(out var p);
        var h = new WindowInteropHelper(this).EnsureHandle();
        var s = Native.GetDpiForWindow(h) / 96.0;
        if (s <= 0) s = 1;
        Show();
        Native.SetWindowPos(h, Native.HWND_TOPMOST, p.X + (int)(14 * s), p.Y + (int)(14 * s), (int)(Size * s), (int)(Size * s), Native.SWP_NOACTIVATE);
    }

    static Geometry Arc(double p)
    {
        const double r = 18, c = Size / 2;
        if (p >= 0.999) return new EllipseGeometry(new Point(c, c), r, r);
        if (p <= 0.001) return Geometry.Empty;
        var a = p * 2 * Math.PI;
        var end = new Point(c + r * Math.Sin(a), c - r * Math.Cos(a));
        var fig = new PathFigure { StartPoint = new Point(c, c - r), IsClosed = false };
        fig.Segments.Add(new ArcSegment(end, new System.Windows.Size(r, r), 0, p > 0.5, SweepDirection.Clockwise, true));
        return new PathGeometry(new[] { fig });
    }
}
