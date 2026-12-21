// The tray app: Captain's icon by the clock (left click asks, right click is the menu), the held key and its
// ring, the panel and Settings. One per person signed in: starting it again opens Settings in the one running.

using System.Windows;
using Captain.Windows;
using Forms = System.Windows.Forms;

namespace CaptainForWindows;

sealed class TrayApp
{
    readonly Application _app;
    readonly Brain _b = new();
    readonly HoldKey _key = new();
    Forms.NotifyIcon? _icon;
    Forms.ToolStripMenuItem? _hint;
    Ring? _ring;
    Panel? _panel;
    SettingsWindow? _settings;

    TrayApp(Application app) => _app = app;

    public static int Run()
    {
        using var one = new Mutex(true, @"Local\CaptainForWindows", out var first);
        using var wake = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\CaptainForWindows-Show");
        if (!first)
        {
            wake.Set();   // the one running opens Settings
            return 0;
        }
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        Theme.Use(app);
        var tray = new TrayApp(app);
        app.Startup += (_, _) => tray.Start(wake);
        return app.Run();
    }

    void Start(EventWaitHandle wake)
    {
        _b.ShowPanel = (pt, keyboard) => Panel().Open(pt, keyboard);
        _b.FocusPanel = () => Panel().TakeKeyboard();
        _b.HidePanel = () => _panel?.Hide();
        _b.OpenSettings = OpenSettings;

        _icon = new Forms.NotifyIcon { Icon = Icons.Tray(), Text = "Captain — click to ask about what's on screen", Visible = true };
        var menu = new Forms.ContextMenuStrip();
        menu.Items.Add("Ask about the screen", null, (_, _) => _b.Trigger(false));
        _hint = new Forms.ToolStripMenuItem { Enabled = false };
        menu.Items.Add(_hint);
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Open Flight Deck", null, (_, _) => Brain.OpenUrl(_b.Deck.Base));
        menu.Items.Add("Settings…", null, (_, _) => OpenSettings(""));
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Quit Captain", null, (_, _) => Quit());
        menu.Opening += (_, _) => Hint();
        _icon.ContextMenuStrip = menu;
        _icon.MouseClick += (_, e) => { if (e.Button == Forms.MouseButtons.Left) _b.Trigger(false); };
        Hint();

        _ring = new Ring(() => _key.Progress, () => _key.Hold);
        _key.Holding += on => _app.Dispatcher.BeginInvoke(() => _ring.Holding(on));
        _key.Fired += () => _app.Dispatcher.BeginInvoke(() => { _ring.Fired(); _b.Trigger(true); });
        SetKey();

        // Started again: open Settings here.
        var waiter = new Thread(() =>
        {
            while (wake.WaitOne()) _app.Dispatcher.BeginInvoke(() => OpenSettings(""));
        }) { IsBackground = true };
        waiter.Start();

        if (_b.Connected) _ = _b.RefreshMe();
        else OpenSettings("deck");
    }

    void Hint()
    {
        if (_hint == null) return;
        var key = _b.Prefs.KeyShort;
        _hint.Text = key.Length > 0 ? $"Or hold {key} for {_b.Prefs.HoldSeconds:0.0} s" : "The ask key is off (Settings → Trigger)";
    }

    /// The keyboard is hooked only while a key is set.
    void SetKey()
    {
        _key.Stop();
        _key.Key = _b.Prefs.KeyVk;
        _key.Hold = TimeSpan.FromSeconds(_b.Prefs.HoldSeconds);
        if (_key.Key != 0) _key.Start();
        Hint();
    }

    Panel Panel()
    {
        if (_panel != null && _panel.Size == _b.Prefs.TextSize) return _panel;
        // The text size changed: a panel drawn at the new size.
        if (_panel != null)
        {
            _panel.Detach();
            _panel.Close();
        }
        return _panel = new Panel(_b);
    }

    void OpenSettings(string page)
    {
        if (_settings == null)
        {
            _settings = new SettingsWindow(_b);
            _settings.KeyChanged += SetKey;
            _settings.LooksChanged += () => { if (_panel is { IsVisible: false }) Panel(); };
            _settings.Closed += (_, _) => _settings = null;
        }
        _settings.Show(page);
    }

    void Quit()
    {
        _key.Stop();
        if (_icon != null) { _icon.Visible = false; _icon.Dispose(); }
        _b.Front.Dispose();
        _app.Shutdown();
    }
}

static class Icons
{
    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool DestroyIcon(IntPtr h);

    /// Captain's mark for the tray, drawn at the size the tray wants (it follows the display's scale).
    public static System.Drawing.Icon Tray()
    {
        var size = Forms.SystemInformation.SmallIconSize.Width;
        using var bmp = new System.Drawing.Bitmap(size, size);
        using (var g = System.Drawing.Graphics.FromImage(bmp))
        {
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            g.TextRenderingHint = System.Drawing.Text.TextRenderingHint.AntiAliasGridFit;
            using var fill = new System.Drawing.SolidBrush(System.Drawing.Color.FromArgb(0x8C, 0x73, 0xFF));
            g.FillEllipse(fill, 0, 0, size - 1, size - 1);
            using var font = new System.Drawing.Font("Segoe UI", size * 0.52f, System.Drawing.FontStyle.Bold, System.Drawing.GraphicsUnit.Pixel);
            var fmt = new System.Drawing.StringFormat { Alignment = System.Drawing.StringAlignment.Center, LineAlignment = System.Drawing.StringAlignment.Center };
            g.DrawString("C", font, System.Drawing.Brushes.White, new System.Drawing.RectangleF(0, 0, size, size + 1), fmt);
        }
        var h = bmp.GetHicon();
        var icon = (System.Drawing.Icon)System.Drawing.Icon.FromHandle(h).Clone();
        DestroyIcon(h);
        return icon;
    }

    /// The same mark for a window's title bar and the taskbar.
    public static System.Windows.Media.ImageSource Window()
    {
        var mark = Theme.Mark(32);
        mark.Measure(new System.Windows.Size(32, 32));
        mark.Arrange(new System.Windows.Rect(0, 0, 32, 32));
        var bmp = new System.Windows.Media.Imaging.RenderTargetBitmap(32, 32, 96, 96, System.Windows.Media.PixelFormats.Pbgra32);
        bmp.Render(mark);
        bmp.Freeze();
        return bmp;
    }
}
