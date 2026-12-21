// Captain Settings: Flight Deck (address, pairing, the agent), Trigger (the held key), What it reads, Voice
// (SettingsVoice.cs), Hands (SettingsHands.cs), Turbo and Live view (SettingsSpeed.cs), Away mode (SettingsAway.cs),
// Recordings (SettingsRecordings.cs), Go live (GoLiveUi.cs), General.
// Port of the ask side of SettingsView.swift, in its words.

using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using Captain.Core;
using Captain.Windows;

namespace CaptainForWindows;

sealed partial class SettingsWindow : Window
{
    readonly Brain _b;
    readonly TabControl _tabs = new() { TabStripPlacement = Dock.Left, BorderThickness = new Thickness(0), Background = Theme.Bg };
    readonly TextBlock _overview;
    readonly TextBox _address;
    readonly StackPanel _deckState = new();
    readonly ComboBox _agents = new() { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
    readonly DispatcherTimer _addressWait = new() { Interval = TimeSpan.FromMilliseconds(600) };
    bool _filling;
    // General › About: this copy, who signed it, and the deck's word on the version it hands out.
    readonly StackPanel _about = new();
    AppSignature? _signed;
    public event Action? KeyChanged;
    public event Action? LooksChanged;

    double S => _b.Prefs.TextSize;

    public SettingsWindow(Brain b, HandsParts? hands = null, RecordUi? record = null)
    {
        _b = b;
        Title = "Captain Settings";
        Width = 720;
        Height = 560;
        Background = Theme.Bg;
        Foreground = Theme.Text;
        FontFamily = Theme.Font;
        FontSize = S;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        Icon = Icons.Window();
        Theme.TitleBar(this);
        Resources.MergedDictionaries.Add(Theme.Styles);

        _overview = Theme.T("", S, Theme.Sub);
        _overview.Margin = new Thickness(16, 12, 16, 4);
        _address = new TextBox { Style = Theme.Style("Box"), Text = b.Deck.Base, MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left, FontSize = S };
        _address.TextChanged += (_, _) => { _addressWait.Stop(); _addressWait.Start(); };
        _addressWait.Tick += (_, _) => { _addressWait.Stop(); _ = _b.SetDeck(_address.Text); };
        _agents.SelectionChanged += (_, _) =>
        {
            if (!_filling && _agents.SelectedItem is ComboBoxItem { Tag: Agent a }) _b.Choose(a);
        };

        _tabs.Items.Add(Page("Flight Deck", "deck", DeckPage()));
        _tabs.Items.Add(Page("Trigger", "trigger", TriggerPage()));
        _tabs.Items.Add(Page("What it reads", "reads", ReadsPage()));
        _tabs.Items.Add(Page("Voice", "voice", VoicePage()));
        if (hands != null)
        {
            _tabs.Items.Add(Page("Hands", "hands", HandsPage(hands)));
            _tabs.Items.Add(Page("Turbo", "turbo", TurboPage(hands)));
            _tabs.Items.Add(Page("Live view", "live", LiveViewPage(hands)));
            _tabs.Items.Add(Page("Away mode", "away", AwayPage(hands)));
            if (record != null) _tabs.Items.Add(Page("Recordings", "recordings", RecordingsPage(hands, record)));
        }
        if (b.Live != null) _tabs.Items.Add(Page("Go live", "golive", GoLivePage(b.Live)));
        _tabs.Items.Add(Page("General", "general", GeneralPage()));

        // The recordings are asked of the deck when their page is shown.
        _tabs.SelectionChanged += (_, e) =>
        {
            if (e.OriginalSource == _tabs && _tabs.SelectedItem is TabItem { Tag: "recordings" }) _ = _loadRecordings?.Invoke();
        };

        var root = new DockPanel();
        DockPanel.SetDock(_overview, Dock.Top);
        root.Children.Add(_overview);
        root.Children.Add(_tabs);
        Content = root;
        _b.Changed += Render;
        Closed += (_, _) => _b.Changed -= Render;
        Render();
    }

    public void Show(string page)
    {
        var was = _tabs.SelectedItem;
        foreach (TabItem t in _tabs.Items) if ((string)t.Tag == page) _tabs.SelectedItem = t;
        if (page == "deck" && _b.Connected) _ = _b.RefreshMe();   // the agents, read again
        // Already showing: asked again (a recording just saved, or one run since).
        if (page == "recordings" && was == _tabs.SelectedItem) _ = _loadRecordings?.Invoke();
        Show();
        if (WindowState == WindowState.Minimized) WindowState = WindowState.Normal;
        Activate();
    }

    TabItem Page(string title, string tag, FrameworkElement body) => new()
    {
        Header = new TextBlock { Text = title, FontSize = S, Margin = new Thickness(6, 4, 12, 4) }, Tag = tag,
        Content = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Padding = new Thickness(18, 8, 18, 18), Content = body,
        },
    };

    TextBlock Head(string text) { var t = Theme.T(text, S + 1, null, FontWeights.SemiBold); t.Margin = new Thickness(0, 14, 0, 6); return t; }
    TextBlock Note(string text) { var t = Theme.T(text, S - 1, Theme.Sub); t.Margin = new Thickness(0, 2, 0, 6); return t; }

    CheckBox Check(string text, string note, bool on, Action<bool> set)
    {
        var c = new CheckBox
        {
            IsChecked = on, Margin = new Thickness(0, 8, 0, 0), Foreground = Theme.Text,
            Content = new StackPanel { Children = { Theme.T(text, S), Theme.T(note, S - 1, Theme.Sub) } },
        };
        c.Checked += (_, _) => { set(true); _b.SavePrefs(); };
        c.Unchecked += (_, _) => { set(false); _b.SavePrefs(); };
        return c;
    }

    static ComboBox Choice<T>(IEnumerable<(T Value, string Label)> items, T now, Action<T> set)
    {
        var box = new ComboBox { MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left };
        foreach (var (v, l) in items)
        {
            var it = new ComboBoxItem { Content = l, Tag = v };
            box.Items.Add(it);
            if (EqualityComparer<T>.Default.Equals(v, now)) box.SelectedItem = it;
        }
        box.SelectionChanged += (_, _) => { if (box.SelectedItem is ComboBoxItem { Tag: T v }) set(v); };
        return box;
    }

    // ── Flight Deck ──

    FrameworkElement DeckPage() => new StackPanel
    {
        Children =
        {
            Note("The Flight Deck this PC talks to, and the agent your requests go to."),
            Head("Your Flight Deck"),
            Theme.T("Flight Deck address", S - 1, Theme.Sub),
            _address,
            new Border { Height = 10 },
            _deckState,
            Note("Captain asks the deck for a connection; you approve it there, signed in. The app gets a token of its own — " +
                 "remove it any time in Flight Deck → Connections → Browser."),
            Head("Your requests go to"),
            _agents,
            Note("Read again from Flight Deck each time this page opens. You can also choose another one in Captain's window, for one request."),
        },
    };

    void RenderDeck()
    {
        var b = _b;
        _deckState.Children.Clear();
        if (b.ConnectState == "waiting" && b.PairCode != null)
        {
            _deckState.Children.Add(Theme.T("Approve this code in Flight Deck (a browser window opened):", S));
            var code = new TextBox
            {
                Text = b.PairCode, IsReadOnly = true, BorderThickness = new Thickness(0), Background = System.Windows.Media.Brushes.Transparent,
                FontFamily = Theme.Mono, FontSize = S + 14, FontWeight = FontWeights.SemiBold, Foreground = Theme.Text, Margin = new Thickness(0, 6, 0, 6),
            };
            _deckState.Children.Add(code);
            var row = new StackPanel { Orientation = Orientation.Horizontal };
            row.Children.Add(Theme.Spinner());
            row.Children.Add(Theme.T("  Waiting for the approval…  ", S - 1, Theme.Sub, wrap: false));
            row.Children.Add(Theme.Btn("Open it again", () => { if (b.ApproveUrl != null) Brain.OpenUrl(b.ApproveUrl); }));
            var cancel = Theme.Btn("Cancel", b.CancelPairing);
            cancel.Margin = new Thickness(6, 0, 0, 0);
            row.Children.Add(cancel);
            _deckState.Children.Add(row);
        }
        else if (b.Connected)
        {
            var who = b.Me?.user.name is { Length: > 0 } n ? n : b.Me?.user.email ?? "";
            if (b.Me != null)
            {
                _deckState.Children.Add(Theme.T($"✓ Connected as {who} to {b.Me.deck.name}", S, Theme.Good));
                var count = b.Me.agents.Count;
                _deckState.Children.Add(Theme.T($"{count} agent{(count == 1 ? "" : "s")} · captures go to {b.Me.screen?.folder ?? "screen-clips"}", S - 1, Theme.Sub));
            }
            else if (b.MeError != null) _deckState.Children.Add(Theme.T(b.MeError, S - 1, Theme.Warn));
            else _deckState.Children.Add(Theme.T("Connected", S));
            var off = Theme.Btn("Disconnect", () => _ = b.Disconnect());
            off.HorizontalAlignment = HorizontalAlignment.Left;
            off.Margin = new Thickness(0, 8, 0, 0);
            _deckState.Children.Add(off);
        }
        else
        {
            _deckState.Children.Add(Theme.T("Not connected", S));
            var connect = Theme.Btn("Connect", () => _ = b.Connect(), "Primary");
            connect.HorizontalAlignment = HorizontalAlignment.Left;
            connect.Margin = new Thickness(0, 8, 0, 0);
            connect.IsEnabled = _address.Text.Trim().Length > 0 && b.ConnectState == "";
            _deckState.Children.Add(connect);
            if (b.MeError != null) _deckState.Children.Add(Theme.T(b.MeError, S - 1, Theme.Warn));
        }
        if (b.ConnectNote != null && b.ConnectState != "waiting") _deckState.Children.Add(Theme.T(b.ConnectNote, S - 1, Theme.Warn));

        _filling = true;
        _agents.Items.Clear();
        foreach (var a in (b.Me?.agents ?? new()).OrderBy(a => a.Running ? 0 : a.Asleep ? 1 : 2).ThenBy(a => a.name, StringComparer.OrdinalIgnoreCase))
        {
            var it = new ComboBoxItem { Content = a.name + (a.Running ? "" : a.Asleep ? "  (asleep)" : "  (turned off)"), Tag = a };
            _agents.Items.Add(it);
            if (b.Agent?.slug == a.slug) _agents.SelectedItem = it;
        }
        _agents.IsEnabled = _agents.Items.Count > 0;
        _filling = false;
    }

    // ── Trigger ──

    FrameworkElement TriggerPage()
    {
        var p = _b.Prefs;
        var seconds = Theme.T($"{p.HoldSeconds:0.0} s", S, wrap: false);
        var slider = new Slider { Minimum = 0.5, Maximum = 5, TickFrequency = 0.5, IsSnapToTickEnabled = true, Value = p.HoldSeconds, Width = 220 };
        slider.ValueChanged += (_, _) =>
        {
            p.HoldSeconds = Prefs.ClampHold(slider.Value);
            seconds.Text = $"{p.HoldSeconds:0.0} s";
            _b.SavePrefs();
            KeyChanged?.Invoke();
        };
        return new StackPanel
        {
            Children =
            {
                Note("How you open Captain: a held key, or a button."),
                Head("Hold a key"),
                Theme.T("Hold this key", S - 1, Theme.Sub),
                Choice(Prefs.Keys.Select(k => (k.Id, k.Label)), p.HoldKey, v => { p.HoldKey = v; _b.SavePrefs(); KeyChanged?.Invoke(); }),
                new Border { Height = 8 },
                Theme.T("For", S - 1, Theme.Sub),
                new StackPanel { Orientation = Orientation.Horizontal, Children = { slider, new Border { Width = 10 }, seconds } },
                Note("Hold the key alone: a ring by the pointer fills, then Captain opens. Any other key cancels it."),
                Head("Or click"),
                Note("Click the Captain icon by the clock (in the taskbar's corner) to ask about what's on screen."),
            },
        };
    }

    // ── What it reads ──

    FrameworkElement ReadsPage()
    {
        var p = _b.Prefs;
        return new StackPanel
        {
            Children =
            {
                Note("What Captain takes from the screen along with your request."),
                Check("The window's text", "What the front window says, as far as the app shares it.", p.WindowText, v => p.WindowText = v),
                Check("What's under the pointer", "The thing you point at when you call Captain.", p.Pointer, v => p.Pointer = v),
                Check("Read the picture when an app doesn't share its text", "Text is read off a picture of the window (OCR).", p.OcrFallback, v => p.OcrFallback = v),
                Note("The selection always goes first — it's what you mean; the rest is context. Each piece shows as a chip you can switch off before sending."),
                Check("Copy the selection when the app doesn't share it", "Presses Ctrl+C for you and puts your clipboard back as it was.", p.CopyFallback, v => p.CopyFallback = v),
                Head("Screenshot"),
                Choice(Prefs.Shots.Select(s => (s.Id, s.Label)), p.Screenshot, v => { p.Screenshot = v; _b.SavePrefs(); }),
                Note("The agent sees the picture too."),
            },
        };
    }

    // ── General ──

    FrameworkElement GeneralPage()
    {
        var p = _b.Prefs;
        var login = new CheckBox { IsChecked = Startup.Enabled, Content = Theme.T("Open Captain when I sign in", S), Margin = new Thickness(0, 12, 0, 0) };
        login.Checked += (_, _) => Startup.Enabled = true;
        login.Unchecked += (_, _) => Startup.Enabled = false;
        return new StackPanel
        {
            Children =
            {
                Theme.T("Text size", S - 1, Theme.Sub),
                Choice(Prefs.TextSizes.Select(t => (t.Size, t.Label)), p.TextSize, v => { p.TextSize = v; _b.SavePrefs(); LooksChanged?.Invoke(); }),
                Note("For Captain's window and for these settings."),
                login,
                Head("About"),
                _about,
            },
        };
    }

    void RenderAbout()
    {
        _signed ??= Signatures.Mine();
        _about.Children.Clear();
        var build = Home.Build.Length > 0 ? $" (build {Home.Build})" : "";
        _about.Children.Add(Note($"Captain for Windows {Home.Version}{build}. It shows up in Flight Deck as “{_b.Label}”."));
        _about.Children.Add(Note(_signed.Words));
        var up = _b.Updates();
        if (up == null || !_b.Connected) return;
        var line = up.Line;
        if (line.Length > 0) _about.Children.Add(Note(line));
        var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 0) };
        if (up.State == UpdateState.Update && up.CanDownload && Updates.DownloadUrl(_b.Deck.Base) is { } url)
        {
            row.Children.Add(Theme.Btn($"Download {up.Served}", () => Brain.OpenUrl(url), "Primary"));
            if (up.Later != up.Served)
                row.Children.Add(Spaced(Theme.Btn("Later", () =>
                {
                    up.Later = up.Served;
                    _b.Prefs.UpdateLater = up.Served;
                    _b.SavePrefs();
                    RenderAbout();
                })));
        }
        row.Children.Add(Spaced(Theme.Btn("Check now", async () => { await _b.RefreshMe(); RenderAbout(); })));
        _about.Children.Add(row);
    }

    static FrameworkElement Spaced(FrameworkElement e) { e.Margin = new Thickness(8, 0, 0, 0); return e; }

    void Render()
    {
        if (!Dispatcher.CheckAccess()) { Dispatcher.BeginInvoke(Render); return; }
        var b = _b;
        _overview.Text = !b.Connected
            ? "Not connected. Captain needs your Flight Deck to send anything."
            : b.Me == null ? "Connected." : $"Connected as {(b.Me.user.name.Length > 0 ? b.Me.user.name : b.Me.user.email)} to {b.Me.deck.name}. " +
              (b.Agent != null ? $"Your requests go to {b.Agent.name}." : "No agent yet.");
        RenderDeck();
        RenderAbout();
    }
}

/// "Open Captain when I sign in": the per-user Run key (StartAtSignIn says what goes in it). On for this copy only:
/// a value left by a copy somewhere else shows as off, and turning it on points it here.
static class Startup
{
    static string Exe => Environment.ProcessPath ?? "";

    static string? Value()
    {
        try
        {
            using var k = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(StartAtSignIn.RunKey);
            return k?.GetValue(StartAtSignIn.ValueName) as string;
        }
        catch { return null; }
    }

    public static bool Enabled
    {
        get => StartAtSignIn.IsThis(Value(), Exe);
        set
        {
            try
            {
                using var k = Microsoft.Win32.Registry.CurrentUser.CreateSubKey(StartAtSignIn.RunKey);
                if (value) k.SetValue(StartAtSignIn.ValueName, StartAtSignIn.ValueFor(Exe));
                else k.DeleteValue(StartAtSignIn.ValueName, false);
            }
            catch { }
        }
    }

    /// A release unzipped somewhere new, where the old copy is gone: the person's choice follows it here. A value for a
    /// copy that is still there is left alone (it may be the one the person uses), and a development build never
    /// writes it.
    public static void Follow()
    {
        if (Home.Debug || Exe.Length == 0) return;
        var v = Value();
        if (v == null || StartAtSignIn.IsThis(v, Exe)) return;
        var was = v.Trim().Trim('"');
        if (!was.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) || File.Exists(was)) return;
        Enabled = true;
    }
}
