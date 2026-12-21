// Captain's window: what was read (as chips), the task, the one-click actions, then the run as it goes and its
// answer, with Copy, Paste into <app>, Copy log and a follow-up. Port of PanelController / PanelView.swift.
// It opens without taking the keyboard (so the copy fallback still reaches the app), then takes it once the
// screen is read. Esc hides it; the run goes on.

using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;
using Captain.Core;
using Captain.Core.Voice;
using Captain.Windows;

namespace CaptainForWindows;

sealed class Panel : Window
{
    readonly Brain _b;
    public readonly double Size;

    // Header
    readonly Button _agentButton;
    readonly TextBlock _agentName = new();
    readonly Ellipse _agentDot = new() { Width = 8, Height = 8, Margin = new Thickness(0, 0, 6, 0) };

    // Compose
    readonly DockPanel _compose = new();
    readonly StackPanel _context = new();
    readonly TextBox _task;
    readonly TextBlock _taskHint;
    readonly WrapPanel _actions = new() { Margin = new Thickness(0, 8, 0, 0) };
    readonly TextBlock _error;
    readonly TextBlock _keys;
    readonly Button _send;

    // Run
    readonly DockPanel _runView = new();
    readonly TextBlock _runTop;
    readonly ScrollViewer _scroll = new() { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Padding = new Thickness(0, 0, 4, 0) };
    readonly StackPanel _log = new();
    readonly TextBox _follow;
    readonly TextBlock _followHint;
    readonly Button _followSend;
    readonly StackPanel _runButtons = new() { Orientation = Orientation.Horizontal };
    readonly Button _copyLog;
    readonly TextBlock _flash;

    // The voice: the mic by Send and by the follow-up box, and a line for listening, speaking or why it didn't
    readonly Button _mic, _mic2;
    readonly TextBlock _voiceNote, _voiceNote2;

    string _sig = "";
    bool _allLines, _showSteps;
    TextBlock? _status, _elapsed, _live;
    readonly DispatcherTimer _tick = new() { Interval = TimeSpan.FromSeconds(1) };

    public Panel(Brain b)
    {
        _b = b;
        Size = b.Prefs.TextSize;
        Title = "Captain";
        Width = 460;
        Height = b.Prefs.PanelHeight;
        WindowStyle = WindowStyle.None;
        ResizeMode = ResizeMode.NoResize;
        Topmost = true;
        ShowInTaskbar = false;
        ShowActivated = false;
        Background = Theme.Bg;
        FontFamily = Theme.Font;
        Resources.MergedDictionaries.Add(Theme.Styles);

        // ── Header ──
        _agentButton = Theme.Btn(new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Children =
            {
                _agentDot, _agentName,
                // Windows's own chevron (Segoe Fluent Icons on 11, MDL2 Assets on 10).
                new TextBlock
                {
                    Text = "\uE70D", FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"), FontSize = 10,
                    Foreground = Theme.Sub, Margin = new Thickness(8, 2, 0, 0), VerticalAlignment = VerticalAlignment.Center,
                },
            },
        }, OpenAgentMenu, "Bare", "Which agent gets it. The list is read again from Flight Deck each time you open it.");
        _agentName.FontSize = Size;
        _agentName.Foreground = Theme.Text;
        var more = Theme.Btn(new TextBlock { Text = "⋯", FontSize = Size + 3, Foreground = Theme.Text }, () => { }, "Bare");
        more.Click += (_, _) => OpenMoreMenu(more);
        var close = Theme.Btn(new TextBlock { Text = "✕", FontSize = Size, Foreground = Theme.Sub }, () => _b.Close(), "Bare", "Close (Esc)");
        var header = new DockPanel { Margin = new Thickness(12, 10, 8, 6), Background = Brushes.Transparent };
        DockPanel.SetDock(close, Dock.Right);
        DockPanel.SetDock(more, Dock.Right);
        header.Children.Add(close);
        header.Children.Add(more);
        header.Children.Add(new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Children =
            {
                Theme.Mark(18),
                new TextBlock { Text = "Captain", FontSize = Size + 1, FontWeight = FontWeights.SemiBold, Foreground = Theme.Text,
                                Margin = new Thickness(8, 0, 10, 0), VerticalAlignment = VerticalAlignment.Center },
                _agentButton,
            },
        });
        header.MouseLeftButtonDown += (_, e) => { if (e.ButtonState == MouseButtonState.Pressed) try { DragMove(); } catch { } };

        // ── Compose ──
        _task = new TextBox
        {
            Style = Theme.Style("Box"), AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MinHeight = 76, MaxHeight = 170,
            FontSize = Size, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
        };
        _task.TextChanged += (_, _) => { _b.Typed = _task.Text; _taskHint!.Visibility = _task.Text.Length == 0 ? Visibility.Visible : Visibility.Collapsed; };
        _task.PreviewKeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0) { e.Handled = true; _ = _b.Send(); }
        };
        _taskHint = new TextBlock { FontSize = Size, Foreground = Theme.Sub, Margin = new Thickness(9, 7, 9, 0), IsHitTestVisible = false, TextWrapping = TextWrapping.Wrap };
        var taskGrid = new Grid { Margin = new Thickness(0, 10, 0, 0), Children = { _task, _taskHint } };
        _error = Theme.T("", Size - 1, Theme.Error);
        _error.Margin = new Thickness(0, 6, 0, 0);
        _keys = Theme.T("", Size - 2, Theme.Sub, wrap: false);
        _keys.VerticalAlignment = VerticalAlignment.Center;
        _send = Theme.Btn("Send", () => _ = _b.Send(), "Primary");
        _send.IsDefault = false;
        _mic = Mic();
        _mic2 = Mic();
        _voiceNote = Theme.T("", Size - 1, Theme.Sub);
        _voiceNote.Margin = new Thickness(0, 6, 0, 0);
        _voiceNote2 = Theme.T("", Size - 1, Theme.Sub);
        _voiceNote2.Margin = new Thickness(0, 0, 0, 4);
        var bottom = new DockPanel { Margin = new Thickness(0, 10, 0, 0) };
        DockPanel.SetDock(_send, Dock.Right);
        DockPanel.SetDock(_mic, Dock.Right);
        bottom.Children.Add(_send);
        bottom.Children.Add(_mic);
        bottom.Children.Add(_keys);
        var card = new Border
        {
            Background = Theme.Card, BorderBrush = Theme.Line, BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12, 10, 12, 8), Child = _context,
        };
        DockPanel.SetDock(card, Dock.Top);
        DockPanel.SetDock(bottom, Dock.Bottom);
        DockPanel.SetDock(_error, Dock.Bottom);
        DockPanel.SetDock(_actions, Dock.Bottom);
        _compose.Children.Add(card);
        _compose.Children.Add(bottom);
        _compose.Children.Add(_error);
        _compose.Children.Add(_actions);
        DockPanel.SetDock(_voiceNote, Dock.Bottom);
        _compose.Children.Add(_voiceNote);
        _compose.Children.Add(new StackPanel { Children = { taskGrid } });

        // ── Run ──
        _runTop = Theme.T("", Size - 1, Theme.Sub, wrap: false);
        _runTop.Margin = new Thickness(0, 0, 0, 8);
        _scroll.Content = _log;
        _follow = new TextBox
        {
            Style = Theme.Style("Box"), AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MaxHeight = 110, FontSize = Size,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
        };
        _follow.TextChanged += (_, _) => { _b.FollowUp = _follow.Text; _followHint!.Visibility = _follow.Text.Length == 0 ? Visibility.Visible : Visibility.Collapsed; };
        _follow.PreviewKeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0) { e.Handled = true; FollowUp(); }
        };
        _followHint = new TextBlock { FontSize = Size, Foreground = Theme.Sub, Margin = new Thickness(9, 6, 9, 0), IsHitTestVisible = false };
        _followSend = Theme.Btn("↑", FollowUp, "Primary");
        _followSend.Margin = new Thickness(6, 0, 0, 0);
        _followSend.VerticalAlignment = VerticalAlignment.Bottom;
        var followRow = new DockPanel { Margin = new Thickness(0, 8, 0, 0) };
        DockPanel.SetDock(_followSend, Dock.Right);
        DockPanel.SetDock(_mic2, Dock.Right);
        _mic2.VerticalAlignment = VerticalAlignment.Bottom;
        followRow.Children.Add(_followSend);
        followRow.Children.Add(_mic2);
        followRow.Children.Add(new Grid { Children = { _follow, _followHint } });
        _copyLog = Theme.Btn("Copy log", () => { _b.CopyLog(); Flashed(_copyLog!, "Log copied", "Copy log"); }, "Flat",
            "The whole run as text: what you asked, every step with its time, the answer");
        var buttons = new DockPanel { Margin = new Thickness(0, 8, 0, 0) };
        DockPanel.SetDock(_copyLog, Dock.Right);
        buttons.Children.Add(_copyLog);
        buttons.Children.Add(_runButtons);
        _flash = Theme.T("", Size - 1, Theme.Warn);
        var runBottom = new StackPanel { Children = { _flash, buttons, _voiceNote2, followRow } };
        DockPanel.SetDock(_runTop, Dock.Top);
        DockPanel.SetDock(runBottom, Dock.Bottom);
        _runView.Children.Add(_runTop);
        _runView.Children.Add(runBottom);
        _runView.Children.Add(_scroll);

        // ── The window ──
        var body = new Grid { Margin = new Thickness(14, 0, 14, 4), Children = { _compose, _runView } };
        var grip = new Thumb { Height = 10, Cursor = Cursors.SizeNS, Background = Brushes.Transparent, ToolTip = "Drag to make the window taller or shorter" };
        // The template's parts are made whole first: a template in use can't be changed.
        var f = new FrameworkElementFactory(typeof(Border));
        f.SetValue(Border.BackgroundProperty, Brushes.Transparent);
        var dash = new FrameworkElementFactory(typeof(Border));
        dash.SetValue(WidthProperty, 36.0);
        dash.SetValue(HeightProperty, 4.0);
        dash.SetValue(Border.CornerRadiusProperty, new CornerRadius(2));
        dash.SetValue(Border.BackgroundProperty, Theme.Line);
        f.AppendChild(dash);
        grip.Template = new ControlTemplate(typeof(Thumb)) { VisualTree = f };
        grip.DragDelta += (_, e) => Height = Math.Max(360, Height + e.VerticalChange);
        grip.DragCompleted += (_, _) => { _b.Prefs.PanelHeight = Prefs.ClampHeight(Height); _b.SavePrefs(); };
        var root = new DockPanel();
        DockPanel.SetDock(header, Dock.Top);
        // A stream that is on, or just ended by itself (GoLiveUi.cs).
        if (b.Live != null)
        {
            var bar = new StreamBar(b.Live, Size, () => b.OpenSettings?.Invoke("golive"));
            DockPanel.SetDock(bar, Dock.Top);
            root.Children.Add(header);
            root.Children.Add(bar);
        }
        else root.Children.Add(header);
        DockPanel.SetDock(grip, Dock.Bottom);
        root.Children.Add(grip);
        root.Children.Add(body);
        Content = new Border { BorderBrush = Theme.Line, BorderThickness = new Thickness(1), Child = root };

        PreviewKeyDown += (_, e) => { if (e.Key == Key.Escape) { e.Handled = true; _b.Close(); } };
        _tick.Tick += (_, _) => Tick();
        SourceInitialized += (_, _) => Chrome();
        _b.Changed += Render;
        _b.Voice.Changed += RenderVoice;
        _b.Speaker.Changed += RenderVoice;
        Render();
    }

    Button Mic()
    {
        var m = Theme.Btn(new TextBlock { Text = "\uE720", FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"), FontSize = Size },
            () => _b.ToggleVoice(), "Flat");
        m.Margin = new Thickness(0, 0, 6, 0);
        return m;
    }

    /// The mic and the voice's line, as often as the microphone's level changes.
    void RenderVoice()
    {
        if (!Dispatcher.CheckAccess()) { Dispatcher.BeginInvoke(RenderVoice); return; }
        var b = _b;
        var on = b.Prefs.VoiceMode != VoiceMode.Off;
        foreach (var m in new[] { _mic, _mic2 })
        {
            m.Visibility = on ? Visibility.Visible : Visibility.Collapsed;
            m.Background = b.Voice.Listening ? Theme.AccentSoft : null;
            m.ToolTip = b.Voice.Listening ? "Stop listening: what you said stays in the box" : "Say it: Captain listens, through Flight Deck";
        }
        var text = "";
        Brush color = Theme.Sub;
        if (b.Voice.Listening)
        {
            var lit = (int)Math.Round(b.Voice.Level * 5);
            text = (b.Voice.Text.Length > 0 ? "Listening: " + b.Voice.Text : "Listening…") + "  " + new string('▮', lit) + new string('▯', 5 - lit);
        }
        else if (b.Voice.Busy) text = "Listening: the last words…";
        else if (b.Voice.Problem is { } p) { text = p; color = Theme.Warn; }
        else if (b.Speaker.Speaking) text = "Captain is speaking · Esc stops it";
        else if (b.Speaker.Problem is { } sp) { text = sp; color = Theme.Warn; }
        foreach (var n in new[] { _voiceNote, _voiceNote2 })
        {
            n.Text = text;
            n.Foreground = color;
            n.Visibility = text.Length == 0 ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    // ── Window chrome and placement ──

    [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int i);
    [DllImport("user32.dll")] static extern int SetWindowLong(IntPtr h, int i, int v);
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr h, int attr, ref int v, int size);
    [DllImport("user32.dll")] static extern IntPtr MonitorFromPoint(Native.POINT pt, uint flags);
    [DllImport("shcore.dll")] static extern int GetDpiForMonitor(IntPtr mon, int type, out uint x, out uint y);
    const int GWL_EXSTYLE = -20, WS_EX_NOACTIVATE = 0x08000000, WS_EX_TOOLWINDOW = 0x80;

    IntPtr Hwnd => new WindowInteropHelper(this).EnsureHandle();
    /// The panel's window, for a stream's picture of it.
    public IntPtr Handle => Hwnd;

    void Chrome()
    {
        var h = Hwnd;
        SetWindowLong(h, GWL_EXSTYLE, GetWindowLong(h, GWL_EXSTYLE) | WS_EX_TOOLWINDOW);
        var round = 2;   // DWMWCP_ROUND
        DwmSetWindowAttribute(h, 33, ref round, 4);
    }

    void NoActivate(bool on)
    {
        var h = Hwnd;
        var ex = GetWindowLong(h, GWL_EXSTYLE);
        SetWindowLong(h, GWL_EXSTYLE, on ? ex | WS_EX_NOACTIVATE : ex & ~WS_EX_NOACTIVATE);
    }

    /// Opens it on the pointer's screen: on the left when the pointer is in the right half, else on the right.
    public void Open(Native.POINT pointer, bool keyboard)
    {
        if (!IsVisible)
        {
            var h = Hwnd;
            var screen = System.Windows.Forms.Screen.FromPoint(new System.Drawing.Point(pointer.X, pointer.Y));
            var wa = screen.WorkingArea;
            var s = GetDpiForMonitor(MonitorFromPoint(pointer, 2), 0, out var dpi, out _) == 0 ? dpi / 96.0 : 1.0;
            var w = (int)(460 * s);
            var ht = (int)Math.Min(Height * s, wa.Height - 80 * s);
            var x = pointer.X > wa.Left + wa.Width / 2 ? wa.Left + (int)(24 * s) : wa.Right - (int)(24 * s) - w;
            var y = wa.Top + (int)(60 * s);
            Native.SetWindowPos(h, Native.HWND_TOPMOST, x, y, w, ht, Native.SWP_NOACTIVATE);
            NoActivate(!keyboard);
            ShowActivated = false;
            Show();
        }
        if (keyboard) TakeKeyboard();
        else NoActivate(true);
    }

    /// The panel takes the keyboard: the task box (or the follow-up box) is ready for typing.
    public void TakeKeyboard()
    {
        NoActivate(false);
        Native.TakeFront(Hwnd);
        Activate();
        var box = _b.Phase is Phase.Running or Phase.Finished ? _follow : _task;
        box.Focus();
        Keyboard.Focus(box);
    }

    // ── Menus ──

    void OpenAgentMenu()
    {
        var menu = new ContextMenu { PlacementTarget = _agentButton, Placement = PlacementMode.Bottom };
        void Fill()
        {
            menu.Items.Clear();
            MenuItem Off(string t) => new() { Header = t, IsEnabled = false };
            if (!_b.Connected)
            {
                menu.Items.Add(Off("Not connected to a Flight Deck."));
                menu.Items.Add(Item("Connect…", () => _b.OpenSettings?.Invoke("deck")));
                return;
            }
            if (_b.LoadingMe) { menu.Items.Add(Off("Asking Flight Deck…")); }
            else if (_b.MeError != null) { menu.Items.Add(Off(_b.MeError)); menu.Items.Add(Item("Try again", Again)); return; }
            var agents = _b.Me?.agents ?? new List<Agent>();
            if (!_b.LoadingMe && agents.Count == 0) { menu.Items.Add(Off("No agents")); menu.Items.Add(Item("Try again", Again)); return; }
            foreach (var (title, group) in new[]
                     {
                         ("Active", agents.Where(a => a.Running)), ("Asleep", agents.Where(a => a.Asleep)),
                         ("Turned off", agents.Where(a => !a.Running && !a.Asleep)),
                     })
            {
                var list = group.OrderBy(a => a.name, StringComparer.OrdinalIgnoreCase).ToList();
                if (list.Count == 0) continue;
                if (menu.Items.Count > 0 && menu.Items[^1] is not Separator) menu.Items.Add(new Separator());
                menu.Items.Add(Off(title));
                foreach (var a in list)
                {
                    var mi = Item(a.name, () => _b.Choose(a));
                    mi.IsChecked = _b.Agent?.slug == a.slug;
                    if (!string.IsNullOrEmpty(a.description)) mi.ToolTip = a.description;
                    menu.Items.Add(mi);
                }
            }
        }
        async void Again() { menu.IsOpen = true; var t = _b.RefreshMe(); Fill(); await t; Fill(); }
        menu.IsOpen = true;
        var refresh = _b.RefreshMe();
        Fill();
        refresh.ContinueWith(_ => Dispatcher.Invoke(Fill));
    }

    void OpenMoreMenu(Button from)
    {
        var who = _b.Agent?.name ?? "your agent";
        var menu = new ContextMenu { PlacementTarget = from, Placement = PlacementMode.Bottom };
        var topic = Item($"New topic with {who}", () => _ = _b.NewTopic());
        topic.IsEnabled = _b.Agent != null;
        menu.Items.Add(topic);
        menu.Items.Add(Item("Open Flight Deck", () => Brain.OpenUrl(_b.Deck.Base)));
        var log = Item("Copy the log of this run", _b.CopyLog);
        log.IsEnabled = _b.Run != null;
        menu.Items.Add(log);
        menu.Items.Add(new Separator());
        menu.Items.Add(Item("Settings…", () => _b.OpenSettings?.Invoke("")));
        menu.IsOpen = true;
    }

    static MenuItem Item(string text, Action act)
    {
        var mi = new MenuItem { Header = text };
        mi.Click += (_, _) => act();
        return mi;
    }

    static async void Flashed(Button b, string now, string after)
    {
        b.Content = now;
        await Task.Delay(1500);
        b.Content = after;
    }

    void FollowUp()
    {
        if (_b.Phase == Phase.Running) _ = _b.AddToRun();
        else _ = _b.SendFollowUp();
    }

    // ── Drawing what's there ──

    void Render()
    {
        if (!Dispatcher.CheckAccess()) { Dispatcher.BeginInvoke(Render); return; }
        var b = _b;
        var who = b.Agent?.name ?? "";
        _agentName.Text = !b.Connected ? "Connect…" : b.Agent != null ? b.Agent.name : b.LoadingMe ? "Loading…" : "Pick an agent";
        _agentDot.Fill = b.Agent == null ? Brushes.Transparent
            : b.Agent.Running ? new SolidColorBrush(Color.FromRgb(0x3C, 0xB3, 0x71))
            : b.Agent.Asleep ? new SolidColorBrush(Color.FromRgb(0xF0, 0xA0, 0x30)) : Theme.Sub;

        var composing = b.Phase is Phase.Idle or Phase.Capturing or Phase.Compose or Phase.Sending;
        _compose.Visibility = composing ? Visibility.Visible : Visibility.Collapsed;
        _runView.Visibility = composing ? Visibility.Collapsed : Visibility.Visible;
        if (composing) RenderCompose(who);
        else RenderRun(who);
        _tick.IsEnabled = b.Phase == Phase.Running;
        RenderVoice();
    }

    void RenderCompose(string who)
    {
        var b = _b;
        _context.Children.Clear();
        if (b.Phase is Phase.Capturing or Phase.Idle || b.Capture == null)
        {
            _context.Children.Add(new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Children = { Theme.Spinner(), new TextBlock { Text = "  Reading the screen…", FontSize = Size, Foreground = Theme.Sub } },
            });
        }
        else
        {
            var c = b.Capture;
            _context.Children.Add(Theme.T(c.AppName.Length > 0 ? c.AppName : "No app", Size, null, FontWeights.SemiBold, wrap: false));
            if (c.WindowTitle.Length > 0 && c.WindowTitle != c.AppName) _context.Children.Add(Theme.T(c.WindowTitle, Size - 1, Theme.Sub, wrap: false));
            if (c.Url.Length > 0) _context.Children.Add(Theme.T(c.Url, Size - 2, Theme.Sub, wrap: false));
            var chips = new WrapPanel { Margin = new Thickness(0, 8, 0, 0) };
            if (c.Selection.Length > 0)
                chips.Children.Add(Chip("Selection", Ask.Chars(c.Selection.Length) + (c.SelectionFrom == "copy" ? " · copied" : ""),
                    b.UseSelection, on => b.UseSelection = on, bold: true));
            if (c.HasText)
                chips.Children.Add(Chip(c.TextFrom == "ocr" ? "Screen text (OCR)" : "Screen text", Ask.Chars(c.VisibleText.Length + c.MoreText.Length),
                    b.UseScreen, on => b.UseScreen = on));
            if (c.Pointer is { } p && !(p.Text.Length == 0 && p.Near.Length == 0))
                chips.Children.Add(Chip("Pointer", p.Text.Length > 0 ? "“" + (p.Text.Length > 22 ? p.Text[..22] + "…" : p.Text) + "”" : p.Role.Length > 0 ? p.Role : "here",
                    b.UsePointer, on => b.UsePointer = on));
            if (c.Screenshot != null)
                chips.Children.Add(Chip("Screenshot", $"{c.ShotWidth}×{c.ShotHeight}", b.UseShot, on => b.UseShot = on));
            var eye = Theme.Btn(new TextBlock { Text = "\uE7B3", FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"), FontSize = Size, Foreground = Theme.Sub },
                () => { }, "Bare", "See what Captain read");
            eye.Click += (_, _) => ShowRead(eye);
            chips.Children.Add(eye);
            _context.Children.Add(chips);
            foreach (var n in c.Notes) _context.Children.Add(Theme.T(n, Size - 2, Theme.Warn));
        }
        _taskHint.Text = who.Length > 0 ? $"What should {who} do? Empty = Handle it" : "What should Captain do?";
        if (_task.Text != b.Typed) _task.Text = b.Typed;
        _task.IsEnabled = b.Phase != Phase.Sending;
        _actions.Children.Clear();
        foreach (var a in b.Actions)
        {
            var btn = Theme.Btn(a.label, () => _ = _b.Send(a.id), "Flat", a.hint);
            btn.Margin = new Thickness(0, 0, 6, 6);
            btn.FontSize = Size - 1;
            btn.IsEnabled = b.Phase == Phase.Compose;
            _actions.Children.Add(btn);
        }
        _error.Text = b.Error ?? "";
        _error.Visibility = b.Error == null ? Visibility.Collapsed : Visibility.Visible;
        var key = b.Prefs.KeyShort;
        _keys.Text = key.Length > 0 ? $"Enter send · Shift+Enter new line · hold {key} to ask again" : "Enter send · Shift+Enter new line · Esc close";
        _send.IsEnabled = b.Phase == Phase.Compose;
        _send.Content = b.Phase == Phase.Sending
            ? new StackPanel { Orientation = Orientation.Horizontal, Children = { Theme.Spinner(12), new TextBlock { Text = "  Sending…", Foreground = Brushes.White } } }
            : "Send";
        _sig = "";
    }

    ToggleButton Chip(string name, string detail, bool on, Action<bool> set, bool bold = false)
    {
        var t = new ToggleButton
        {
            Style = Theme.Style("Chip"), IsChecked = on,
            Content = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                Children =
                {
                    new TextBlock { Text = name, FontSize = Size - 1, FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
                                    Foreground = bold ? Theme.Accent : Theme.Text },
                    new TextBlock { Text = "  " + detail, FontSize = Size - 2, Foreground = Theme.Sub },
                },
            },
        };
        void Tip() => t.ToolTip = t.IsChecked == true ? "Sent with your task — click to leave it out" : "Left out — click to send it";
        Tip();
        t.Checked += (_, _) => { set(true); Tip(); };
        t.Unchecked += (_, _) => { set(false); Tip(); };
        return t;
    }

    void ShowRead(Button from)
    {
        if (_b.Capture is not { } c) return;
        var doc = ScreenDoc.Markdown(c, _b.UseScreen, _b.UseSelection, _b.UsePointer);
        var box = new TextBox
        {
            Text = doc.Length > 6000 ? doc[..6000] + "\n…" : doc, IsReadOnly = true, TextWrapping = TextWrapping.Wrap,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto, FontFamily = Theme.Mono, FontSize = Size - 2,
            Foreground = Theme.Text, Background = Theme.Card, BorderBrush = Theme.Line, Padding = new Thickness(8),
        };
        new Popup
        {
            PlacementTarget = from, Placement = PlacementMode.Bottom, StaysOpen = false, AllowsTransparency = true,
            Child = new Border { Width = 380, Height = 260, Child = box, BorderBrush = Theme.Line, BorderThickness = new Thickness(1) },
            IsOpen = true,
        };
    }

    void RenderRun(string who)
    {
        var b = _b;
        var run = b.Run;
        var c = b.Capture;
        // A recording's run has no app of its own: its name.
        _runTop.Text = c == null ? "" : c.AppName.Length == 0 ? c.WindowTitle
            : c.WindowTitle.Length > 0 && c.WindowTitle != c.AppName ? $"{c.AppName} — {c.WindowTitle}" : c.AppName;
        _followHint.Text = b.Phase == Phase.Running ? $"Add to it while {(who.Length > 0 ? who : "the agent")} works…" : "Ask a follow-up…";
        _followSend.ToolTip = b.Phase == Phase.Running ? "Tell the agent now: it reads this at its next step, without starting over" : "Send as the next message";
        if (_follow.Text != b.FollowUp) _follow.Text = b.FollowUp;
        _follow.IsEnabled = b.Phase != Phase.Sending;
        _flash.Text = b.Flash ?? "";
        _flash.Visibility = b.Flash == null ? Visibility.Collapsed : Visibility.Visible;

        _runButtons.Children.Clear();
        if (b.Phase == Phase.Running && run != null)
        {
            var stop = Theme.Btn(run.StopAsked ? "Stopping…" : "Stop", b.Stop, "Flat");
            stop.IsEnabled = !run.StopAsked;
            _runButtons.Children.Add(stop);
        }
        else if (b.Phase == Phase.Finished && run is { Answer.Length: > 0 })
        {
            Button? copy = null;
            copy = Theme.Btn("Copy", () => { b.CopyAnswer(); Flashed(copy!, "Copied", "Copy"); });
            _runButtons.Children.Add(copy);
            var paste = Theme.Btn($"Paste into {b.PasteTarget}", () => _ = b.PasteBack(), "Flat",
                "Back to the app you were in, with the answer pasted where you were");
            paste.Margin = new Thickness(6, 0, 0, 0);
            paste.IsEnabled = b.CanPaste;
            _runButtons.Children.Add(paste);
        }

        var sig = run == null ? "none" : string.Join("|", b.Phase, run.ClipId, run.Events.Count, run.Live.Length, run.Answer.Length,
            run.Error, run.Files.Count, b.History.Count, _allLines, _showSteps, run.StopAsked);
        if (sig == _sig) { Tick(); return; }
        _sig = sig;
        var atEnd = _scroll.VerticalOffset >= _scroll.ScrollableHeight - 4;
        _log.Children.Clear();
        foreach (var x in b.History)
        {
            _log.Children.Add(Bubble(x.Asked));
            _log.Children.Add(MarkdownView.Make(x.Answer.Length > 0 ? x.Answer : "(no answer)", Size, x.Failed ? Theme.Error : null));
            if (x.Receipt is { text.Length: > 0 } rc) _log.Children.Add(Theme.T("On this PC, by Captain's count: " + rc.text, Size - 2, Theme.Sub));
        }
        if (run != null)
        {
            _log.Children.Add(Bubble(run.Asked));
            var log = new RunLog(run.Events, who);
            if (b.Phase == Phase.Running)
            {
                AddLines(log, 6);
                _status = Theme.T("", Size - 1, Theme.Sub, wrap: false);
                _elapsed = Theme.T("", Size - 2, Theme.Sub, wrap: false);
                var line = new DockPanel { Margin = new Thickness(0, 6, 0, 6) };
                DockPanel.SetDock(_elapsed, Dock.Right);
                line.Children.Add(_elapsed);
                line.Children.Add(new StackPanel { Orientation = Orientation.Horizontal, Children = { Theme.Spinner(12), new Border { Width = 6 }, _status } });
                _log.Children.Add(line);
                _statusNow = run.StopAsked ? "Stopping" : log.Now;
                // Live view: which picture went and how long ago, and when it was described.
                _live = Theme.T("", Size - 2, Theme.Sub);
                _live.Margin = new Thickness(0, 0, 0, 6);
                _log.Children.Add(_live);
                Tick();
                if (run.Live.Length > 0)
                {
                    var live = MarkdownView.Make(run.Live, Size);
                    live.Opacity = 0.8;
                    _log.Children.Add(live);
                }
            }
            else
            {
                var fold = new TextBlock { FontSize = Size - 2, Foreground = Theme.Sub, Margin = new Thickness(0, 2, 0, 6), Cursor = Cursors.Hand };
                fold.Text = log.Steps == 0 && log.Lines.Count == 0 ? log.Summary : $"{log.Summary} · {(_showSteps ? "Hide" : "See what happened")}";
                fold.MouseLeftButtonUp += (_, _) => { _showSteps = !_showSteps; _sig = ""; Render(); };
                _log.Children.Add(fold);
                if (_showSteps) AddLines(log, int.MaxValue);
                if (run.Answer.Length > 0) _log.Children.Add(MarkdownView.Make(run.Answer, Size));
                if (run.Receipt is { text.Length: > 0 } rc) _log.Children.Add(Theme.T("On this PC, by Captain's count: " + rc.text, Size - 2, Theme.Sub));
                if (run.Error is { Length: > 0 } err) _log.Children.Add(Theme.T(err, Size - 1, Theme.Error));
                if (run.Files.Count > 0)
                {
                    _log.Children.Add(Theme.T("In the capture's folder", Size - 2, Theme.Sub, FontWeights.SemiBold));
                    foreach (var f in run.Files)
                    {
                        var file = Theme.Btn(f.path, () => _ = b.OpenFile(f), "Bare", "Download to Downloads\\Captain and open");
                        file.HorizontalAlignment = HorizontalAlignment.Left;
                        file.Foreground = Theme.Accent;
                        _log.Children.Add(file);
                    }
                }
            }
        }
        if (atEnd || b.Phase == Phase.Running) _scroll.ScrollToEnd();
    }

    string _statusNow = "";

    void AddLines(RunLog log, int last)
    {
        var lines = log.Lines;
        var hidden = Math.Max(0, lines.Count - (_allLines ? int.MaxValue : last));
        if (last != int.MaxValue && lines.Count > last)
        {
            var more = new TextBlock
            {
                Text = _allLines ? "Show fewer" : $"{hidden} earlier", FontSize = Size - 2, Foreground = Theme.Accent, Cursor = Cursors.Hand,
                Margin = new Thickness(0, 0, 0, 4),
            };
            more.MouseLeftButtonUp += (_, _) => { _allLines = !_allLines; _sig = ""; Render(); };
            _log.Children.Add(more);
        }
        foreach (var l in lines.Skip(hidden))
        {
            var (text, brush, style) = l.Kind switch
            {
                RunLog.Kind.Step => ("• " + l.Text + (l.Times > 1 ? $"  ×{l.Times}" : ""), Theme.Sub, FontStyles.Normal),
                RunLog.Kind.Said => ("You added: " + l.Text, Theme.Accent, FontStyles.Normal),
                RunLog.Kind.Note => (l.Text, Theme.Sub, FontStyles.Italic),
                _ => (l.Text, Theme.Text, FontStyles.Normal),
            };
            var tb = Theme.T(text, Size - 1, brush);
            tb.FontStyle = style;
            tb.Margin = new Thickness(0, 1, 0, 1);
            _log.Children.Add(tb);
        }
    }

    FrameworkElement Bubble(string text) => new Border
    {
        Background = Theme.Bubble, CornerRadius = new CornerRadius(10), Padding = new Thickness(10, 6, 10, 6),
        Margin = new Thickness(60, 8, 0, 8), HorizontalAlignment = HorizontalAlignment.Right,
        Child = new TextBlock { Text = text, FontSize = Size, Foreground = Theme.Text, TextWrapping = TextWrapping.Wrap },
    };

    void Tick()
    {
        if (_b.Run is not { } run || _status == null || _elapsed == null) return;
        var t = DateTimeOffset.Now - run.StartedAt;
        _status.Text = _statusNow + "…" + (t.TotalSeconds >= 8 ? RunLog.Time(t) : "");
        _elapsed.Text = RunLog.Time(t);
        if (_live != null)
        {
            var live = _b.LiveNow()?.Words(DateTime.Now) ?? "";
            _live.Text = live;
            _live.Visibility = live.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    /// The window's picture as it is drawn now (the self-test keeps them).
    public byte[] Picture()
    {
        UpdateLayout();
        var el = (FrameworkElement)Content;
        var dpi = VisualTreeHelper.GetDpi(this);
        var bmp = new System.Windows.Media.Imaging.RenderTargetBitmap(
            (int)Math.Ceiling(el.ActualWidth * dpi.DpiScaleX), (int)Math.Ceiling(el.ActualHeight * dpi.DpiScaleY),
            dpi.PixelsPerInchX, dpi.PixelsPerInchY, PixelFormats.Pbgra32);
        var dv = new DrawingVisual();
        using (var dc = dv.RenderOpen())
        {
            dc.DrawRectangle(Theme.Bg, null, new Rect(0, 0, el.ActualWidth, el.ActualHeight));
            dc.DrawRectangle(new VisualBrush(el), null, new Rect(0, 0, el.ActualWidth, el.ActualHeight));
        }
        bmp.Render(dv);
        var enc = new System.Windows.Media.Imaging.PngBitmapEncoder();
        enc.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(bmp));
        using var ms = new MemoryStream();
        enc.Save(ms);
        return ms.ToArray();
    }

    public void Detach() => _b.Changed -= Render;
}
