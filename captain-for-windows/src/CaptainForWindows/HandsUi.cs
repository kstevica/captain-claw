// What the person sees of an agent at work (the Mac's WorkFrame, AgentPointer and AskPanel):
//   a frame on the window the agent works in, with a label above it: its name, Stop, and Go on when it is paused;
//   the agent's own pointer, which travels to where a real click will land;
//   its questions, in a window that never takes the keyboard and that only a real click of the person's answers.
// Every window here is placed in the display's own pixels (the app is per-monitor aware, as UI Automation is).

using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;
using Forms = System.Windows.Forms;

namespace CaptainForWindows;

static class Overlay
{
    [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int i);
    [DllImport("user32.dll")] static extern int SetWindowLong(IntPtr h, int i, int v);
    [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr hwnd, int attr, out Native.RECT value, int size);

    const int GWL_EXSTYLE = -20;
    const int WS_EX_TRANSPARENT = 0x20, WS_EX_TOOLWINDOW = 0x80, WS_EX_LAYERED = 0x80000, WS_EX_NOACTIVATE = 0x8000000;
    public const uint SWP_NOSIZE = 0x1, SWP_NOMOVE = 0x2, SWP_NOZORDER = 0x4, SWP_NOACTIVATE = 0x10, SWP_SHOWWINDOW = 0x40;
    public static readonly IntPtr Top = IntPtr.Zero, Topmost = new(-1);

    /// A window of ours that never takes the keyboard, and, when *through*, lets every click through to what is under it.
    public static Window Make(bool through, bool topmost)
    {
        var w = new Window
        {
            WindowStyle = WindowStyle.None, AllowsTransparency = true, Background = Brushes.Transparent, ShowInTaskbar = false,
            ShowActivated = false, Topmost = topmost, ResizeMode = ResizeMode.NoResize, Focusable = false,
            Left = -32000, Top = -32000,
        };
        w.SourceInitialized += (_, _) =>
        {
            var h = new WindowInteropHelper(w).Handle;
            var ex = GetWindowLong(h, GWL_EXSTYLE) | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_LAYERED;
            if (through) ex |= WS_EX_TRANSPARENT;
            SetWindowLong(h, GWL_EXSTYLE, ex);
        };
        return w;
    }

    public static IntPtr Handle(Window w) => new WindowInteropHelper(w).EnsureHandle();

    /// The window's edges as the person sees them (without the invisible resize border).
    public static Native.RECT? Edges(IntPtr win)
    {
        if (DwmGetWindowAttribute(win, 9 /* DWMWA_EXTENDED_FRAME_BOUNDS */, out var f, Marshal.SizeOf<Native.RECT>()) == 0 && f.Right > f.Left) return f;
        return Native.GetWindowRect(win, out var r) ? r : null;
    }

    public static double Scale(IntPtr win) => Math.Max(1, Native.GetDpiForWindow(win)) / 96.0;

    /// Can the person see the window at all (not minimized, hidden or on another desktop)?
    public static bool Seen(IntPtr win) =>
        win != IntPtr.Zero && Native.IsWindow(win) && Native.IsWindowVisible(win) && !Native.IsIconic(win) && !Native.Cloaked(win);

    /// The work area of the display that holds this point, in pixels.
    public static System.Drawing.Rectangle WorkArea(int x, int y) => Forms.Screen.FromPoint(new System.Drawing.Point(x, y)).WorkingArea;

    /// A picture of one of Captain's own windows, from what it draws (never from the screen): for the checks.
    public static void Save(Window w, string path)
    {
        if (w.ActualWidth < 1) return;
        var scale = Scale(Handle(w));
        var bmp = new System.Windows.Media.Imaging.RenderTargetBitmap((int)Math.Ceiling(w.ActualWidth * scale), (int)Math.Ceiling(w.ActualHeight * scale),
            96 * scale, 96 * scale, PixelFormats.Pbgra32);
        bmp.Render(w);
        var png = new System.Windows.Media.Imaging.PngBitmapEncoder();
        png.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(bmp));
        using var f = File.Create(path);
        png.Save(f);
    }

    public static System.Drawing.Size Pixels(Window w)
    {
        Native.GetWindowRect(Handle(w), out var r);
        return new System.Drawing.Size(r.Right - r.Left, r.Bottom - r.Top);
    }
}

/// The frame on the window an agent works in, and its label. One per agent; it goes when the agent's turn is over.
sealed class WorkFrame
{
    readonly HandsGate _g;
    readonly Window _frame;
    readonly Border _edge;
    readonly Window _label;
    readonly TextBlock _words;
    readonly Button _goOn;
    readonly DispatcherTimer _tick = new() { Interval = TimeSpan.FromMilliseconds(80) };
    IntPtr _win;

    public WorkFrame(HandsGate g)
    {
        _g = g;
        _frame = Overlay.Make(through: true, topmost: false);
        _edge = new Border { BorderThickness = new Thickness(3), CornerRadius = new CornerRadius(9), BorderBrush = Theme.Accent };
        _frame.Content = _edge;

        _label = Overlay.Make(through: false, topmost: false);
        _label.SizeToContent = SizeToContent.WidthAndHeight;
        _words = Theme.T("", 12.5, Brushes.White, FontWeights.SemiBold, wrap: false);
        _words.VerticalAlignment = VerticalAlignment.Center;
        _words.Margin = new Thickness(8, 0, 10, 0);
        _goOn = LabelButton("Go on", () => { if (Real()) _g.GoOn(); });
        var stop = LabelButton("Stop", () => _g.Store.Stop(_g.Agent));
        var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(8, 4, 5, 4) };
        row.Children.Add(Theme.Mark(16));
        row.Children.Add(_words);
        row.Children.Add(_goOn);
        row.Children.Add(stop);
        _label.Content = new Border { CornerRadius = new CornerRadius(8), Background = Theme.AccentDeep, Child = row };
        _tick.Tick += (_, _) => Follow();
    }

    static Button LabelButton(string text, Action click)
    {
        var b = new Button
        {
            Content = new TextBlock { Text = text, Foreground = Brushes.White, FontSize = 12, FontFamily = Theme.Font, Margin = new Thickness(8, 1, 8, 2) },
            Background = new SolidColorBrush(Color.FromArgb(0x40, 0xFF, 0xFF, 0xFF)), BorderThickness = new Thickness(0), Margin = new Thickness(3, 0, 0, 0),
            Focusable = false, Cursor = System.Windows.Input.Cursors.Hand,
        };
        b.Click += (_, _) => click();
        return b;
    }

    /// Go on is the person's: a click made by a program doesn't count.
    static bool Real() => !InputWatch.On || Environment.TickCount64 - InputWatch.LastRealClick.At < 1500;

    public void Show()
    {
        _win = _g.WorkingWindow;
        Render();
        if (!_tick.IsEnabled) _tick.Start();
        Follow();
    }

    public void Render()
    {
        var paused = _g.Paused;
        _edge.BorderBrush = paused ? Theme.Warn : Theme.Accent;
        _words.Text = paused ? $"{_g.Who} is paused: you used this window" : $"{_g.Who} is working here";
        _goOn.Visibility = paused ? Visibility.Visible : Visibility.Collapsed;
        ((Border)_label.Content).Background = paused ? Theme.Warn : Theme.AccentDeep;
    }

    public void Hide()
    {
        _tick.Stop();
        _win = IntPtr.Zero;
        _frame.Hide();
        _label.Hide();
    }

    public bool Visible => _frame.IsVisible;

    public void Picture(string dir) => Overlay.Save(_label, Path.Combine(dir, $"label-{(_g.Paused ? "paused" : "working")}.png"));
    public IntPtr Window => _win;

    /// The frame keeps to the window: its place, its size, just above it among the windows, gone while it is out of sight.
    void Follow()
    {
        var win = _g.WorkingWindow;
        if (win == IntPtr.Zero) { Hide(); return; }
        _win = win;
        if (!Overlay.Seen(win) || Overlay.Edges(win) is not { } r)
        {
            _frame.Hide();
            _label.Hide();
            return;
        }
        if (!_frame.IsVisible) _frame.Show();
        if (!_label.IsVisible) _label.Show();
        var f = Overlay.Handle(_frame);
        var l = Overlay.Handle(_label);
        var pad = (int)Math.Round(2 * Overlay.Scale(win));
        // Just above the window it frames (the label just above the frame): under whatever covers that window, as
        // the window itself is.
        Native.SetWindowPos(f, IntPtr.Zero, r.Left - pad, r.Top - pad, r.Right - r.Left + 2 * pad, r.Bottom - r.Top + 2 * pad,
            Overlay.SWP_NOACTIVATE | Overlay.SWP_NOZORDER);
        Over(f, win);
        var size = Overlay.Pixels(_label);
        var work = Overlay.WorkArea((r.Left + r.Right) / 2, r.Top);
        var x = Math.Clamp((r.Left + r.Right - size.Width) / 2, work.Left, Math.Max(work.Left, work.Right - size.Width));
        // Above the window's top edge when there is room; otherwise on its title bar.
        var y = r.Top - size.Height - pad >= work.Top ? r.Top - size.Height - pad : r.Top + pad + 2;
        Native.SetWindowPos(l, IntPtr.Zero, x, y, 0, 0, Overlay.SWP_NOACTIVATE | Overlay.SWP_NOSIZE | Overlay.SWP_NOZORDER);
        Over(l, f);
    }

    /// Puts *mine* right above *under* among the windows, unless it is there already.
    static void Over(IntPtr mine, IntPtr under)
    {
        var above = Native.GetWindow(under, 3 /* GW_HWNDPREV */);
        if (above == mine) return;
        // HWND_TOP when nothing is above it; otherwise just under what was above it.
        Native.SetWindowPos(mine, above, 0, 0, 0, 0, Overlay.SWP_NOACTIVATE | Overlay.SWP_NOMOVE | Overlay.SWP_NOSIZE);
    }

    public void Close()
    {
        _tick.Stop();
        _frame.Close();
        _label.Close();
    }
}

/// Every agent's frame, kept in step with its gate.
sealed class Frames
{
    readonly Dispatcher _d;
    readonly Dictionary<HandsGate, WorkFrame> _all = new();

    public Frames(Dispatcher d) => _d = d;

    public void Watch(HandsGate g)
    {
        g.Entered += x => _d.BeginInvoke(() => Of(x).Show());
        g.Refreshed += x => _d.BeginInvoke(() => { if (_all.TryGetValue(x, out var f)) f.Render(); });
        g.Released += x => _d.BeginInvoke(() => { if (_all.TryGetValue(x, out var f)) f.Hide(); });
    }

    WorkFrame Of(HandsGate g)
    {
        if (!_all.TryGetValue(g, out var f)) _all[g] = f = new WorkFrame(g);
        return f;
    }

    /// For the checks: pictures of every label shown now.
    public void Pictures(string dir) => _d.Invoke(() => { foreach (var f in _all.Values.Where(f => f.Visible)) f.Picture(dir); });

    /// For the self-test: which window each visible frame is on.
    public List<(string Agent, IntPtr Window, bool Visible)> Now() =>
        _d.Invoke(() => _all.Select(p => (p.Key.Agent, p.Value.Window, p.Value.Visible)).ToList());

    public void CloseAll() => _d.Invoke(() => { foreach (var f in _all.Values) f.Close(); _all.Clear(); });
}

/// The agent's own pointer: a small arrow with its name that travels to where its click will land, so a real
/// click is never a surprise. The person's pointer is put back after the click; this one stays a moment, then goes.
sealed class AgentPointer
{
    readonly Dispatcher _d;
    Window? _w;
    TextBlock? _name;
    DispatcherTimer? _gone;
    Native.POINT _at;

    public AgentPointer(Dispatcher d) => _d = d;

    public int Trips { get; private set; }

    Window Make()
    {
        var w = Overlay.Make(through: true, topmost: true);
        w.SizeToContent = SizeToContent.WidthAndHeight;
        var arrow = new System.Windows.Shapes.Path
        {
            Data = Geometry.Parse("M 1,1 L 1,19 L 6,14.5 L 9.5,22 L 12.5,20.5 L 9,13.5 L 15,13.5 Z"),
            Fill = Theme.Accent, Stroke = Brushes.White, StrokeThickness = 1.4, StrokeLineJoin = PenLineJoin.Round,
        };
        _name = new TextBlock { Foreground = Brushes.White, FontSize = 11, FontFamily = Theme.Font, FontWeight = FontWeights.SemiBold, Margin = new Thickness(6, 1, 6, 2) };
        var tag = new Border { Background = Theme.AccentDeep, CornerRadius = new CornerRadius(6), Child = _name, Margin = new Thickness(12, 18, 0, 0), HorizontalAlignment = HorizontalAlignment.Left };
        var g = new Grid();
        g.Children.Add(arrow);
        g.Children.Add(tag);
        w.Content = g;
        return w;
    }

    /// Travel to *to* (pixels); false when *goOn* says no on the way.
    public Task<bool> Travel(Native.POINT to, string who, Func<bool> goOn)
    {
        var done = new TaskCompletionSource<bool>();
        _d.BeginInvoke(async () =>
        {
            try
            {
                _gone?.Stop();
                _w ??= Make();
                _name!.Text = who;
                var from = _at;
                if (!_w.IsVisible)
                {
                    Native.GetCursorPos(out var real);
                    from = new Native.POINT { X = real.X + 40, Y = real.Y + 40 };
                    Place(from);
                    _w.Show();
                }
                var steps = 18;
                for (var i = 1; i <= steps; i++)
                {
                    if (!goOn()) { done.TrySetResult(false); return; }
                    var t = (double)i / steps;
                    var ease = t < 0.5 ? 2 * t * t : 1 - Math.Pow(-2 * t + 2, 2) / 2;
                    Place(new Native.POINT { X = (int)Math.Round(from.X + (to.X - from.X) * ease), Y = (int)Math.Round(from.Y + (to.Y - from.Y) * ease) });
                    await Task.Delay(16);
                }
                Trips++;
                done.TrySetResult(goOn());
            }
            catch (Exception e) { done.TrySetException(e); }
        });
        return done.Task;
    }

    /// Put the pointer at *p* at once (it goes along with a drag), if it is out.
    public void At(Native.POINT p) => _d.BeginInvoke(() =>
    {
        if (_w is { IsVisible: true }) Place(p);
    });

    void Place(Native.POINT p)
    {
        _at = p;
        Native.SetWindowPos(Overlay.Handle(_w!), Overlay.Topmost, p.X, p.Y, 0, 0, Overlay.SWP_NOSIZE | Overlay.SWP_NOACTIVATE);
    }

    /// The click is over: the pointer stays a moment where it clicked, then goes.
    public void Done() => _d.BeginInvoke(() =>
    {
        if (_w == null) return;
        _gone ??= new DispatcherTimer { Interval = TimeSpan.FromSeconds(1.2) };
        _gone.Tick -= Hide;
        _gone.Tick += Hide;
        _gone.Stop();
        _gone.Start();
    });

    void Hide(object? s, EventArgs e)
    {
        _gone?.Stop();
        _w?.Hide();
    }
}

/// A question to the person at the PC. It never takes the keyboard (nothing typed, by them or an agent, answers it),
/// and only a real click of theirs on an answer does: a click a program makes, or UI Automation's Invoke, is ignored.
/// So is a click through a remote connection (Windows passes those on as a program's): the window says why, and the
/// question goes to the person's Flight Deck as well (Away.cs).
sealed class AskWindow : IAsker, IAtPc
{
    readonly Dispatcher _d;
    Window? _w;
    TaskCompletionSource<string?>? _open;
    DispatcherTimer? _timer;
    TextBlock? _note;
    bool _refused, _onDeck;
    int _right, _bottom;          // where the window's bottom-right corner stays, in pixels

    public AskWindow(Dispatcher d) => _d = d;

    /// A click on an answer didn't count.
    public event Action? Refused;

    public void OnDeck() => _d.BeginInvoke(() =>
    {
        if (_w == null) return;
        _onDeck = true;
        Note();
    });

    /// The line under the answers: what counts, and where else the question is.
    void Note()
    {
        if (_note == null) return;
        const string Didnt = "That click came from a program or through a remote connection, so it doesn't count.";
        _note.Text = (_refused, _onDeck) switch
        {
            (true, true) => Didnt + " Answer it on your Flight Deck.",
            (true, false) => Didnt + " Click it at the PC itself.",
            (false, true) => "Also on your Flight Deck: answer it there if you're using this PC through a remote connection, where a click doesn't count.",
            _ => "Only a click answers this. If nobody answers, nothing is done.",
        };
        _note.Foreground = _refused ? Theme.Warn : Theme.Sub;
    }

    /// Kept in the corner of the work area as the note grows or shrinks.
    void Place()
    {
        if (_w == null) return;
        var size = Overlay.Pixels(_w);
        Native.SetWindowPos(Overlay.Handle(_w), Overlay.Topmost, _right - size.Width, _bottom - size.Height, 0, 0,
            Overlay.SWP_NOSIZE | Overlay.SWP_NOACTIVATE | Overlay.SWP_SHOWWINDOW);
    }

    /// How many questions this one asked (Settings shows none of it; the checks count).
    public static int Asked;

    /// A question is on the PC now (the voice may say it), and it went (answered, taken back or timed out).
    public static Action<AskRequest>? Showing;
    public static Action? Gone;

    public Task<string?> Ask(AskRequest r)
    {
        var tcs = new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
        Interlocked.Increment(ref Asked);
        _d.BeginInvoke(() =>
        {
            Close(null);
            _open = tcs;
            _refused = _onDeck = false;
            _w = Build(r, tcs);
            _w.Show();
            Showing?.Invoke(r);
            Native.GetCursorPos(out var at);
            var work = Overlay.WorkArea(at.X, at.Y);
            var margin = (int)(16 * Overlay.Scale(Overlay.Handle(_w)));
            _right = work.Right - margin;
            _bottom = work.Bottom - margin;
            Place();
            _w.SizeChanged += (_, _) => Place();
            var left = r.Timeout;
            _timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
            _timer.Tick += (_, _) =>
            {
                left -= 1;
                if (left <= 0) Close(null);
            };
            _timer.Start();
        });
        return tcs.Task;
    }

    public void Cancel() => _d.BeginInvoke(() => Close(null));

    /// For the checks: a picture of the question shown now.
    public void Picture(string path) => _d.Invoke(() => { if (_w != null) Overlay.Save(_w, path); });

    void Close(string? answer)
    {
        _timer?.Stop();
        _timer = null;
        var was = _w != null;
        _w?.Close();
        _w = null;
        if (was) Gone?.Invoke();
        var t = _open;
        _open = null;
        t?.TrySetResult(answer);
    }

    Window Build(AskRequest r, TaskCompletionSource<string?> tcs)
    {
        var w = Overlay.Make(through: false, topmost: true);
        w.SizeToContent = SizeToContent.WidthAndHeight;
        var body = new StackPanel { Margin = new Thickness(16, 14, 16, 14), Width = r.Answers.Length > 3 ? 480 : 360 };
        var head = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 6) };
        head.Children.Add(Theme.Mark(18));
        head.Children.Add(new TextBlock { Text = "  Captain", FontSize = 12, Foreground = Theme.Sub, FontFamily = Theme.Font, VerticalAlignment = VerticalAlignment.Center });
        body.Children.Add(head);
        body.Children.Add(Theme.T(r.Title, 15, null, FontWeights.SemiBold));
        var detail = Theme.T(r.Says, 12.5, Theme.Sub);
        detail.Margin = new Thickness(0, 4, 0, 12);
        body.Children.Add(detail);
        // (Wraps rather than cuts an answer off, should larger text not fit them in one line.)
        var row = new WrapPanel { HorizontalAlignment = HorizontalAlignment.Right };
        for (var i = 0; i < r.Answers.Length; i++)
        {
            var a = r.Answers[i];
            // The last answer is the one that lets the agent go on; the first changes nothing.
            var b = Theme.Btn(a.Title, () => { }, i == r.Answers.Length - 1 ? "Primary" : "Flat");
            b.Focusable = false;
            b.Margin = new Thickness(8, 0, 0, 0);
            b.Click += (_, _) =>
            {
                if (tcs != _open) return;
                if (!RealClickOn(b))
                {
                    _refused = true;
                    Note();
                    Refused?.Invoke();
                    return;
                }
                Close(a.Id);
            };
            row.Children.Add(b);
        }
        body.Children.Add(row);
        _note = new TextBlock
        {
            FontSize = 11, FontFamily = Theme.Font, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 10, 0, 0),
        };
        Note();
        body.Children.Add(_note);
        w.Content = new Border
        {
            Background = Theme.Card, BorderBrush = Theme.Line, BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(10), Child = body,
            Margin = new Thickness(10),
            Effect = new System.Windows.Media.Effects.DropShadowEffect { BlurRadius = 14, ShadowDepth = 2, Opacity = 0.25 },
        };
        return w;
    }

    /// The person's own click, just now, on this very button.
    static bool RealClickOn(Button b)
    {
        if (!InputWatch.On) return false;
        var (at, x, y) = InputWatch.LastRealClick;
        if (Environment.TickCount64 - at > 1500) return false;
        var src = PresentationSource.FromVisual(b);
        if (src == null) return false;
        var tl = b.PointToScreen(new Point(0, 0));
        var br = b.PointToScreen(new Point(b.ActualWidth, b.ActualHeight));
        return x >= tl.X - 2 && x <= br.X + 2 && y >= tl.Y - 2 && y <= br.Y + 2;
    }
}

/// The checks' stand-in for the person: answers from a list, in order; then nothing.
sealed class ScriptAsker : IAsker
{
    readonly object _lock = new();
    readonly Queue<string?> _next = new();
    readonly List<AskRequest> _asked = new();

    public ScriptAsker(IEnumerable<string?>? answers = null)
    {
        foreach (var a in answers ?? Array.Empty<string?>()) _next.Enqueue(a);
    }

    public void Then(params string?[] answers) { lock (_lock) foreach (var a in answers) _next.Enqueue(a); }

    public List<AskRequest> Asked { get { lock (_lock) return _asked.ToList(); } }

    public void Clear() { lock (_lock) { _asked.Clear(); _next.Clear(); } }

    public Task<string?> Ask(AskRequest r)
    {
        lock (_lock)
        {
            _asked.Add(r);
            return Task.FromResult(_next.Count == 0 ? null : _next.Dequeue());
        }
    }

    public void Cancel() { }
}

/// The person at the PC, for away mode's checks: answers when told to (a click), or never (the question runs out).
sealed class WaitAsker : IAsker
{
    readonly object _lock = new();
    readonly List<AskRequest> _asked = new();
    TaskCompletionSource<string?>? _waiting;
    public int Cancelled { get; private set; }

    public List<AskRequest> Asked { get { lock (_lock) return _asked.ToList(); } }

    public Task<string?> Ask(AskRequest r)
    {
        var tcs = new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
        int n;
        lock (_lock)
        {
            _asked.Add(r);
            n = _asked.Count;
            _waiting?.TrySetResult(null);
            _waiting = tcs;
        }
        _ = Task.Delay(TimeSpan.FromSeconds(r.Timeout)).ContinueWith(_ =>
        {
            lock (_lock) if (_asked.Count != n || _waiting != tcs) return;
            Settle(tcs, null);
        });
        return tcs.Task;
    }

    /// The person clicks an answer at the PC.
    public void Click(string answer)
    {
        TaskCompletionSource<string?>? t;
        lock (_lock) t = _waiting;
        if (t != null) Settle(t, answer);
    }

    public void Cancel()
    {
        TaskCompletionSource<string?>? t;
        lock (_lock)
        {
            Cancelled++;
            t = _waiting;
        }
        if (t != null) Settle(t, null);
    }

    void Settle(TaskCompletionSource<string?> t, string? answer)
    {
        lock (_lock) if (_waiting == t) _waiting = null;
        t.TrySetResult(answer);
    }
}
