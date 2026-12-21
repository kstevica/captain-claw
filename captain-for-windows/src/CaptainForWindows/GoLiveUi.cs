// Going live, where the person meets it (the Mac's GoLiveView.swift): its page in Settings, and the row in Captain's
// panel while a stream is on (how it stands, the microphone's button, End) or just ended by itself (why, Try again).

using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Captain.Core;
using Captain.Core.Stream;
using Captain.Windows;

namespace CaptainForWindows;

/// A stream that is on (or one that just failed), said in Captain's panel with its buttons.
sealed class StreamBar : Border
{
    readonly GoLive _live;
    readonly Action _openSettings;
    readonly double _size;
    readonly TextBlock _dot, _status, _problem;
    readonly StackPanel _buttons = new() { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };

    public StreamBar(GoLive live, double size, Action openSettings)
    {
        _live = live;
        _size = size;
        _openSettings = openSettings;
        _dot = new TextBlock { FontSize = size, Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Center };
        _status = Theme.T("", size - 1, Theme.Text);
        _status.VerticalAlignment = VerticalAlignment.Center;
        _problem = Theme.T("", size - 1, Theme.Error);
        _problem.Margin = new Thickness(0, 4, 0, 0);
        var row = new DockPanel();
        DockPanel.SetDock(_dot, Dock.Left);
        DockPanel.SetDock(_buttons, Dock.Right);
        row.Children.Add(_dot);
        row.Children.Add(_buttons);
        row.Children.Add(_status);
        Child = new StackPanel { Children = { row, _problem } };
        Padding = new Thickness(14, 6, 10, 6);
        BorderBrush = Theme.Line;
        BorderThickness = new Thickness(0, 0, 0, 1);
        _live.Changed += Render;
        Unloaded += (_, _) => _live.Changed -= Render;
        Loaded += (_, _) => { _live.Changed -= Render; _live.Changed += Render; Render(); };
        Render();
    }

    void Render()
    {
        if (!Dispatcher.CheckAccess()) { Dispatcher.BeginInvoke(Render); return; }
        var l = _live;
        Visibility = l.State != GoLive.States.Off || l.Problem != null ? Visibility.Visible : Visibility.Collapsed;
        if (Visibility != Visibility.Visible) return;
        var on = l.State == GoLive.States.Live;
        Background = new SolidColorBrush(Color.FromArgb((byte)(on ? 40 : 18), 0xE0, 0x40, 0x40));
        _dot.Text = on ? "●" : "◌";
        _dot.Foreground = on ? new SolidColorBrush(Color.FromRgb(0xE0, 0x40, 0x40)) : Theme.Sub;
        _status.Text = l.State == GoLive.States.Off ? "The stream is off" : l.Status;
        _problem.Text = l.Problem ?? "";
        _problem.Visibility = l.Problem == null ? Visibility.Collapsed : Visibility.Visible;
        _buttons.Children.Clear();
        if (on)
            _buttons.Children.Add(Small(l.MicOn ? "Mic on" : "Mic off", l.ToggleMic,
                l.MicOn ? "Your microphone is in the stream. Click to take it out." : "Put your microphone into the stream"));
        if (l.State == GoLive.States.Off)
        {
            _buttons.Children.Add(Small("Try again", () =>
            {
                l.Start();
                if (l.State == GoLive.States.Off && l.Problem != null && GoLive.Destination(l.Prefs()).Target == null) _openSettings();
            }));
            _buttons.Children.Add(Small("✕", l.Forget, "Put this line away"));
        }
        else
        {
            var end = Small("End", l.Stop, "End the stream");
            end.IsEnabled = l.State != GoLive.States.Ending;
            _buttons.Children.Add(end);
        }
    }

    Button Small(string text, Action act, string? tip = null)
    {
        var b = Theme.Btn(new TextBlock { Text = text, FontSize = _size - 1 }, act, "Flat", tip);
        b.Margin = new Thickness(6, 0, 0, 0);
        return b;
    }
}

sealed partial class SettingsWindow
{
    // ── Go live ──

    FrameworkElement GoLivePage(GoLive live)
    {
        var p = _b.Prefs;
        var stateDot = new TextBlock { FontSize = S + 2, Margin = new Thickness(0, 0, 10, 0), VerticalAlignment = VerticalAlignment.Center };
        var stateText = Theme.T("", S);
        var stateNote = Theme.T("", S - 1, Theme.Sub);
        var problem = Theme.T("", S - 1, Theme.Error);
        problem.Margin = new Thickness(0, 6, 0, 0);
        var go = Theme.Btn("Go live", () => live.Toggle(), "Primary");
        var stateRow = new DockPanel { Margin = new Thickness(0, 4, 0, 4) };
        DockPanel.SetDock(stateDot, Dock.Left);
        DockPanel.SetDock(go, Dock.Right);
        stateRow.Children.Add(stateDot);
        stateRow.Children.Add(go);
        stateRow.Children.Add(new StackPanel { VerticalAlignment = VerticalAlignment.Center, Children = { stateText, stateNote } });

        // Where it goes: the service, its address, the key (in Credential Manager, never shown again).
        var address = new TextBox { Style = Theme.Style("Box"), MinWidth = 360, HorizontalAlignment = HorizontalAlignment.Left, FontSize = S };
        var addressHint = Theme.T("", S - 1, Theme.Sub);
        var key = new PasswordBox { MinWidth = 260, FontSize = S, Padding = new Thickness(6, 4, 6, 4), VerticalContentAlignment = VerticalAlignment.Center };
        var keyState = Theme.T("", S - 1, Theme.Sub);
        keyState.Margin = new Thickness(0, 4, 0, 0);
        var keyHelp = Note("");
        var save = Theme.Btn("Save", () => { }, "Flat");
        var remove = Theme.Btn("Remove", () => { }, "Flat");
        save.Margin = remove.Margin = new Thickness(8, 0, 0, 0);
        var keyRow = new StackPanel { Orientation = Orientation.Horizontal, Children = { key, save, remove } };
        var filling = false;

        StreamService Service() => StreamService.Of(p.StreamService);
        bool Saved() => (Secrets.Get(Service().KeyName) ?? "").Length > 0;

        void Look()
        {
            filling = true;
            var s = Service();
            address.Text = p.StreamServers.TryGetValue(s.Id, out var own) ? own : "";
            addressHint.Text = s.Server == null ? "The address your service shows you, beginning with rtmp:// or rtmps://."
                : $"Leave it empty for the usual one ({s.Server}), or paste the one {s.Label} shows you.";
            key.Password = "";
            var saved = Saved();
            keyState.Text = saved ? "A key is saved. Paste another to change it." : $"No key yet: paste your {s.Label} stream key.";
            remove.Visibility = saved ? Visibility.Visible : Visibility.Collapsed;
            keyHelp.Text = "Where to find the key: " + s.KeyHelp + " The key is kept in Windows' Credential Manager and goes to that service only. Anyone who has it can stream as you.";
            filling = false;
            State();
        }

        void State()
        {
            var on = live.State == GoLive.States.Live;
            stateDot.Text = on ? "●" : "◌";
            stateDot.Foreground = on ? new SolidColorBrush(Color.FromRgb(0xE0, 0x40, 0x40)) : Theme.Sub;
            stateText.Text = live.State == GoLive.States.Off ? "The stream is off" : live.Status;
            stateNote.Text = live.State != GoLive.States.Off ? "" : Saved() ? $"Ready: it goes to {Service().Label}." : $"Paste your {Service().Label} stream key below first.";
            stateNote.Visibility = stateNote.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
            go.Content = live.State == GoLive.States.Off ? "Go live" : "End the stream";
            go.IsEnabled = live.State != GoLive.States.Ending;
            problem.Text = live.Problem ?? "";
            problem.Visibility = live.Problem == null ? Visibility.Collapsed : Visibility.Visible;
        }

        save.Click += (_, _) =>
        {
            var k = key.Password.Trim();
            if (k.Length == 0) return;
            Secrets.Set(Service().KeyName, k);
            Look();
        };
        remove.Click += (_, _) =>
        {
            Secrets.Delete(Service().KeyName);
            Look();
        };
        address.TextChanged += (_, _) =>
        {
            if (filling) return;
            var t = address.Text.Trim();
            if (t.Length == 0) p.StreamServers.Remove(Service().Id);
            else p.StreamServers[Service().Id] = t;
            _b.SavePrefs();
        };
        var service = Choice(StreamService.All.Select(s => (s.Id, s.Label)), p.StreamService, v => { p.StreamService = v; _b.SavePrefs(); Look(); });

        void Changed() => Dispatcher.BeginInvoke(State);
        live.Changed += Changed;
        Closed += (_, _) => live.Changed -= Changed;

        var corner = Choice(StageCorner.All.Select(c => (c.Id, c.Label)), p.StreamOverlayCorner, v => { p.StreamOverlayCorner = v; _b.SavePrefs(); });
        var share = Choice(Stage.Shares.Select(s => (s, $"{(int)Math.Round(s * 100)} % of the stream")), p.StreamOverlayShare, v => { p.StreamOverlayShare = v; _b.SavePrefs(); });
        corner.IsEnabled = share.IsEnabled = p.StreamOverlay;
        var overlay = Check("Captain's panel on top of it", "Viewers see what the agent says and does, in a corner of the stream.",
            p.StreamOverlay, v => { p.StreamOverlay = v; corner.IsEnabled = share.IsEnabled = v; });

        var page = new StackPanel
        {
            Children =
            {
                stateRow, problem,
                Head("Where the stream goes"),
                Theme.T("Service", S - 1, Theme.Sub), service,
                Label("Address"), address, addressHint,
                Label("Stream key"), keyRow, keyState, keyHelp,
                Head("Picture"),
                Theme.T("Size", S - 1, Theme.Sub),
                Choice(Stage.Sizes.Select(s => (s.Id, s.Name)), p.StreamSize, v => { p.StreamSize = v; _b.SavePrefs(); }),
                Label("Pictures a second"),
                Choice(Stage.Rates.Select(r => (r, $"{r}")), p.StreamFps, v => { p.StreamFps = v; _b.SavePrefs(); }),
                Label("Quality"),
                Choice(Stage.Kbps.Select(k => (k, $"{k / 1000.0:0.0} Mbit/s")), p.StreamKbps, v => { p.StreamKbps = v; _b.SavePrefs(); }),
                Note("The stream shows one window: the one an agent is working, or the app Captain's panel is about. It is fitted into the size without changing its shape, with bars where it doesn't fill. Nothing else on your screen is in it. Size, pictures a second and quality are taken when a stream begins."),
                Head("Captain's panel"),
                overlay,
                Label("In the corner"), corner,
                Label("As wide as"), share,
                Head("Sound"),
                Check("The app's sound", AppSoundNote(), p.StreamAppSound, v => p.StreamAppSound = v),
                Check("Captain's voice", "What Captain says aloud, as loud as you hear it.", p.StreamVoice, v => p.StreamVoice = v),
                Note("Your microphone has its own button in Captain's panel while a stream is on. Every stream begins with it off. With speakers on, the microphone also hears the app: headphones keep that out."),
            },
        };
        Look();
        return page;

        TextBlock Label(string text)
        {
            var t = Theme.T(text, S - 1, Theme.Sub);
            t.Margin = new Thickness(0, 10, 0, 2);
            return t;
        }
    }

    static string AppSoundNote() => Captain.Windows.Stream.AppSound.Available
        ? "What the window's app plays, and nothing else on this PC."
        : "What the window's app plays. This Windows can't take one app's sound apart (that needs Windows 11), so the stream goes without it.";
}
