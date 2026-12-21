// The tray app: Captain's icon by the clock (left click asks, right click is the menu), the held key and its
// ring, the panel and Settings. One per person signed in: starting it again opens Settings in the one running.

using System.Windows;
using Captain.Core;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;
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
    // The hands: agents working in this PC's apps, when the person lends it (Settings › Hands).
    readonly HandsStore _hands = new(Path.Combine(Home.Folder, "hands.json"));
    HandsLink? _link;
    Frames? _frames;
    (string Base, string? Token) _linkedTo = ("", null);
    Forms.ToolStripMenuItem? _lend, _stop, _goOn, _letAll, _away, _record, _goLive, _update;
    // Recordings: the person shows a process once (Settings › Recordings).
    RecordUi? _rec;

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
        // A release unzipped somewhere new: "open at sign-in" follows it when the old copy is gone.
        Startup.Follow();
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
        _lend = new Forms.ToolStripMenuItem("Agents can use this PC", null, (_, _) => _hands.On = !_hands.On);
        _stop = new Forms.ToolStripMenuItem("Stop agents", null, (_, _) => _hands.StopAll());
        _goOn = new Forms.ToolStripMenuItem("Go on", null, (_, _) => _link?.GoOnAll());
        _letAll = new Forms.ToolStripMenuItem("Let stopped agents work again", null, (_, _) => _hands.LetAll());
        _away = new Forms.ToolStripMenuItem("Away mode…", null, (_, _) => OpenSettings("away"));
        _record = new Forms.ToolStripMenuItem("Record what I do", null, (_, _) => { if (_rec?.On == true) _rec.Stop(); else _rec?.Start(); });
        var recordings = new Forms.ToolStripMenuItem("Recordings…", null, (_, _) => OpenSettings("recordings"));
        // Going live: started here, or set up in Settings first when where it goes isn't set yet.
        _b.Live = new GoLive { Prefs = () => _b.Prefs, Picked = () => _b.StagePlace, Panel = () => _panel is { IsVisible: true } p ? p.Handle : IntPtr.Zero };
        _goLive = new Forms.ToolStripMenuItem("Go live", null, (_, _) =>
        {
            var live = _b.Live!;
            if (live.On) live.Stop();
            else if (GoLive.Destination(_b.Prefs).Target == null) OpenSettings("golive");
            else live.Start();
        });
        menu.Items.AddRange(new Forms.ToolStripItem[]
        {
            _lend, _stop, _goOn, _letAll, _away, new Forms.ToolStripSeparator(), _record, recordings, _goLive, new Forms.ToolStripSeparator(),
        });
        // A newer version from the deck: the deck's own download, on the address the person connected to.
        _update = new Forms.ToolStripMenuItem("Update", null, (_, _) =>
        {
            if (Updates.DownloadUrl(_b.Deck.Base) is { } url) Brain.OpenUrl(url);
        }) { Visible = false };
        menu.Items.Add(_update);
        menu.Items.Add("Open Flight Deck", null, (_, _) => Brain.OpenUrl(_b.Deck.Base));
        menu.Items.Add("Settings…", null, (_, _) => OpenSettings(""));
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Quit Captain", null, (_, _) => Quit());
        menu.Opening += (_, _) => { Hint(); HandsItems(); GoLiveItem(); UpdateItem(); };
        _icon.ContextMenuStrip = menu;
        _icon.MouseClick += (_, e) => { if (e.Button == Forms.MouseButtons.Left) _b.Trigger(false); };
        Hint();

        _ring = new Ring(() => _key.Progress, () => _key.Hold);
        _key.Holding += on => _app.Dispatcher.BeginInvoke(() => _ring.Holding(on));
        _key.Fired += () => _app.Dispatcher.BeginInvoke(() => { _ring.Fired(); _b.Trigger(true); });
        _key.Released += () => _app.Dispatcher.BeginInvoke(_b.KeyReleased);
        // The voice: a question on the PC is said when questions are, and its line ends with it; locked, it is quiet.
        _b.Speaker.FollowLock();
        AskWindow.Showing = r => _b.Speaker.Question(r.Title);
        AskWindow.Gone = _b.Speaker.QuestionOver;
        SetKey();

        // Started again: open Settings here.
        var waiter = new Thread(() =>
        {
            while (wake.WaitOne()) _app.Dispatcher.BeginInvoke(() => OpenSettings(""));
        }) { IsBackground = true };
        waiter.Start();

        StartHands();
        if (_b.Connected) _ = _b.RefreshMe();
        else OpenSettings("deck");
    }

    void StartHands()
    {
        var d = _app.Dispatcher;
        _frames = new Frames(d);
        var pointer = new AgentPointer(d);
        _link = new HandsLink(_hands, () => new AskWindow(d)) { Machine = Home.Machine, Version = Home.Version };
        if (_b.Live != null) _b.Live.Working = _link.WorkingPlace;
        // What the deck says about the app it hands out: from the link's welcome and from "who am I".
        _link.Updates.Later = _b.Prefs.UpdateLater;
        _b.Updates = () => _link?.Updates;
        _link.UpdatesChanged += () => d.BeginInvoke(_b.Notify);
        // Turbo goes with a request only while agents can use this PC; the live view follows the person's choices.
        _b.HandsOn = () => _hands.On;
        _link.LiveOn = () => _b.Prefs.LiveView;
        _link.LivePace = () => _b.Prefs.LiveEvery;
        _link.LiveKeep = () => _b.Prefs.LiveKeep;
        LiveFrames.Progress? live = null;
        _link.Live.Shows = p => live = p;
        _b.LiveNow = () => live;
        _b.PrefsSaved += _link.Live.Poke;
        _link.Prepare = s =>
        {
            _frames.Watch(s.Gate);
            s.Travel = pointer.Travel;
            s.PointerDone = pointer.Done;
            s.PointerAt = pointer.At;
        };
        // The person's own input is watched only while agents can use this PC.
        InputWatch.Enable(_hands.On);
        _hands.OnChanged += on => InputWatch.Enable(on);
        InputWatch.EscTwice += () => d.BeginInvoke(() =>
            _icon?.ShowBalloonTip(4000, "Captain", "Agents stopped: Esc twice. Let them work again from this menu or Settings › Hands.", Forms.ToolTipIcon.Info));
        LinkDeck();
        _b.Changed += () => d.BeginInvoke(LinkDeck);
        // A recording is of what no agent may do only where the person keeps such apps from agents.
        _rec = new RecordUi(_b, d, () => _hands.Terminals) { OpenRecordings = () => OpenSettings("recordings") };
        _rec.Changed += () =>
        {
            if (_icon != null) _icon.Text = _rec.On ? "Captain — recording what you do" : "Captain — click to ask about what's on screen";
        };
    }

    /// The link follows the deck the ask uses: its address and this PC's token.
    void LinkDeck()
    {
        var now = (_b.Deck.Base, _b.Deck.Token);
        if (_link == null || now == _linkedTo) return;
        _linkedTo = now;
        _link.Configure(now.Base, now.Token);
    }

    void HandsItems()
    {
        if (_lend == null || _link == null) return;
        _lend.Checked = _hands.On;
        var busy = _hands.Working != null || _link.Gates.Any(g => g.WorkingWindow != IntPtr.Zero);
        _stop!.Enabled = busy;
        _goOn!.Visible = _link.Gates.Any(g => g.Paused);
        _letAll!.Visible = _hands.Stopped.Length > 0;
        _away!.Checked = _hands.Away;
        _away.Enabled = _hands.On;
        if (_record != null && _rec != null)
        {
            var n = _rec.Shown;
            _record.Text = _rec.On ? $"Stop recording ({n} step{(n == 1 ? "" : "s")})" : "Record what I do";
        }
    }

    void UpdateItem()
    {
        if (_update == null) return;
        var up = _link?.Updates;
        _update.Visible = up is { Offer: true } && _b.Connected;
        if (_update.Visible) _update.Text = $"Update to {up!.Served}…";
    }

    void GoLiveItem()
    {
        if (_goLive == null || _b.Live is not { } live) return;
        _goLive.Text = live.State switch
        {
            GoLive.States.Live => "End the stream",
            GoLive.States.Starting => "End the stream (connecting…)",
            GoLive.States.Ending => "Ending the stream…",
            _ => "Go live",
        };
        _goLive.Enabled = live.State != GoLive.States.Ending;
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
            _settings = new SettingsWindow(_b, _link == null ? null : new HandsParts(_hands, _link), _rec);
            _settings.KeyChanged += SetKey;
            _settings.LooksChanged += () => { if (_panel is { IsVisible: false }) Panel(); };
            _settings.Closed += (_, _) => _settings = null;
        }
        _settings.Show(page);
    }

    void Quit()
    {
        // A recording under way is dropped: nothing of it was sent.
        if (Recorder.Shared.On) Recorder.Shared.Discard();
        _key.Stop();
        _link?.Dispose();
        InputWatch.Enable(false);
        _frames?.CloseAll();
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
