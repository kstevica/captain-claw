// Settings › Recordings (the Mac's RecordingsTab, hands plan H7a; W5): Record and Stop, what is noted and what never
// is, and the recordings kept on the deck, each with Run… (which agent, the values it asks for, what is different
// this time) and Delete.

using System.Windows;
using System.Windows.Controls;
using Captain.Core;
using Captain.Core.Hands;
using Captain.Windows.Hands;

namespace CaptainForWindows;

sealed partial class SettingsWindow
{
    RecordUi? _record;
    Func<Task>? _loadRecordings;

    FrameworkElement RecordingsPage(HandsParts h, RecordUi rec)
    {
        _record = rec;
        var state = Theme.T("", S - 1, Theme.Sub);
        var button = Theme.Btn("Record", () => { if (rec.On) rec.Stop(); else rec.Start(); }, "Primary");
        button.VerticalAlignment = VerticalAlignment.Center;
        var headRow = new DockPanel { Margin = new Thickness(0, 6, 0, 0) };
        DockPanel.SetDock(button, Dock.Right);
        headRow.Children.Add(button);
        headRow.Children.Add(new StackPanel { Children = { Theme.T("Show it once, an agent does it again", S + 1, null, FontWeights.SemiBold), state } });

        var list = new StackPanel();
        var error = Theme.T("", S - 1, Theme.Error);
        var items = new List<RecordingInfo>();
        var loading = false;
        string? failed = null;

        void FitRecord()
        {
            button.Content = rec.On ? "Stop" : "Record";
            state.Text = rec.On ? "Recording now — press Stop in the strip at the top of the screen."
                : "Press Record, do the thing in your apps, press Stop. You look the steps over before anything is saved.";
        }

        string Detail(RecordingInfo r)
        {
            var parts = new List<string> { $"{r.steps} step{(r.steps == 1 ? "" : "s")}" };
            if (r.apps is { Count: > 0 } apps) parts.Add(string.Join(", ", apps.Take(4)));
            if (r.runs is > 0 and var n) parts.Add($"ran {n} time{(n == 1 ? "" : "s")}");
            if (r.about is { Length: > 0 } a) parts.Add(a);
            return string.Join(" · ", parts);
        }

        void FitList()
        {
            list.Children.Clear();
            if (!_b.Connected) list.Children.Add(Theme.T("Connect Captain to your Flight Deck to keep and run recordings.", S - 1, Theme.Sub));
            else if (loading && items.Count == 0) list.Children.Add(Theme.T("Loading…", S - 1, Theme.Sub));
            else if (items.Count == 0 && failed == null) list.Children.Add(Theme.T("None yet.", S - 1, Theme.Sub));
            foreach (var r in items)
            {
                var row = new DockPanel { Margin = new Thickness(0, 6, 0, 6) };
                var run = Theme.Btn("Run…", () => RunDialog(r, h));
                var del = Theme.Btn("Delete", () => _ = Delete(r));
                del.Margin = new Thickness(6, 0, 0, 0);
                var buttons = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Top, Children = { run, del } };
                DockPanel.SetDock(buttons, Dock.Right);
                row.Children.Add(buttons);
                var detail = Theme.T(Detail(r), S - 1, Theme.Sub);
                detail.MaxHeight = (S + 4) * 2.4;
                row.Children.Add(new StackPanel { Margin = new Thickness(0, 0, 10, 0), Children = { Theme.T(r.name, S), detail } });
                list.Children.Add(row);
            }
            error.Text = failed ?? "";
        }

        async Task Load()
        {
            if (!_b.Connected)
            {
                FitList();
                return;
            }
            loading = true;
            FitList();
            try
            {
                var got = await _b.Deck.RecordingsAsync();
                items.Clear();
                items.AddRange(got);
                failed = null;
            }
            catch (Exception e) { failed = e.Message; }
            loading = false;
            FitList();
        }

        async Task Delete(RecordingInfo r)
        {
            var sure = MessageBox.Show(this, "The recording and its runs' history are removed from your Flight Deck. What its runs made stays in screen-clips.",
                $"Delete “{r.name}”?", MessageBoxButton.OKCancel, MessageBoxImage.Warning, MessageBoxResult.Cancel);
            if (sure != MessageBoxResult.OK) return;
            try
            {
                await _b.Deck.DeleteRecordingAsync(r.id);
                await Load();
            }
            catch (Exception e)
            {
                failed = e.Message;
                FitList();
            }
        }

        _loadRecordings = Load;
        void Later() => Dispatcher.BeginInvoke(FitRecord);
        rec.Changed += Later;
        Closed += (_, _) => rec.Changed -= Later;
        FitRecord();
        FitList();                       // the list is asked for when the page is shown
        return new StackPanel
        {
            Children =
            {
                headRow,
                Head("What is noted, and what never is"),
                Note("Noted: presses, ticks, what a field reads when you leave it, drop-down choices, menu commands, shortcuts — each by the name of the thing, not its place. Never noted: your keystrokes, anything typed into a password field, anything in a password manager, Settings or Windows' own prompts, or what an app that runs commands shows. A recording gives an agent no more than it has: when it runs, every step still asks what this PC asks (the app, and a yes before what can't be taken back)."),
                Head("Your recordings"),
                list,
                error,
            },
        };
    }

    /// Who does it, with which values, and what is different this time.
    void RunDialog(RecordingInfo rec, HandsParts h)
    {
        var w = new Window
        {
            Title = $"Run “{rec.name}”", Owner = this, Width = 480, SizeToContent = SizeToContent.Height, ResizeMode = ResizeMode.NoResize,
            Background = Theme.Bg, Foreground = Theme.Text, FontFamily = Theme.Font, FontSize = S, WindowStartupLocation = WindowStartupLocation.CenterOwner,
            ShowInTaskbar = false,
        };
        Theme.TitleBar(w);
        w.Resources.MergedDictionaries.Add(Theme.Styles);
        var body = new StackPanel { Margin = new Thickness(18) };
        body.Children.Add(Theme.T($"Run “{rec.name}”", S + 2, null, FontWeights.SemiBold));

        var agents = _b.Me?.agents ?? new();
        var pick = new ComboBox { MinWidth = 240, HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 2, 0, 0) };
        foreach (var a in agents.OrderBy(a => a.Running ? 0 : a.Asleep ? 1 : 2).ThenBy(a => a.name, StringComparer.OrdinalIgnoreCase))
        {
            var it = new ComboBoxItem { Content = a.name + (a.Running ? "" : a.Asleep ? "  (asleep)" : "  (turned off)"), Tag = a.slug };
            pick.Items.Add(it);
            if (_b.Agent?.slug == a.slug) pick.SelectedItem = it;
        }
        if (agents.Count == 0)
        {
            var none = Theme.T(_b.LoadingMe ? "Still loading your agents…" : _b.MeError ?? "You have no agents yet: make one in Flight Deck, then run this.", S - 1, Theme.Sub);
            none.Margin = new Thickness(0, 10, 0, 0);
            body.Children.Add(none);
        }
        else
        {
            var label = Theme.T("Agent", S - 1, Theme.Sub);
            label.Margin = new Thickness(0, 10, 0, 0);
            body.Children.Add(label);
            body.Children.Add(pick);
        }

        var values = new Dictionary<string, Func<string>>();
        foreach (var a in rec.asks ?? new())
        {
            var label = Theme.T(a.label, S - 1, Theme.Sub);
            label.Margin = new Thickness(0, 10, 0, 0);
            body.Children.Add(label);
            if (a.options is { Count: >= 2 } options)
            {
                var box = new ComboBox { MinWidth = 240, HorizontalAlignment = HorizontalAlignment.Left };
                box.Items.Add(new ComboBoxItem { Content = "Choose…", Tag = "" });
                foreach (var o in options) box.Items.Add(new ComboBoxItem { Content = o, Tag = o });
                box.SelectedIndex = 0;
                values[a.id] = () => box.SelectedItem is ComboBoxItem { Tag: string v } ? v : "";
                body.Children.Add(box);
            }
            else
            {
                var box = new TextBox { Style = Theme.Style("Box"), FontSize = S };
                values[a.id] = () => box.Text;
                body.Children.Add(box);
                if (a.was is { Length: > 0 } was) body.Children.Add(Theme.T($"When recorded: {was}", S - 2, Theme.Sub));
            }
        }

        var noteLabel = Theme.T("What's different this time (optional)", S - 1, Theme.Sub);
        noteLabel.Margin = new Thickness(0, 10, 0, 0);
        var note = new TextBox { Style = Theme.Style("Box"), AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MinHeight = 44, FontSize = S };
        body.Children.Add(noteLabel);
        body.Children.Add(note);
        if (rec.asks_during is { Count: > 0 } during)
        {
            var t = Theme.T($"It will ask you on the way for: {string.Join(", ", during)}.", S - 2, Theme.Sub);
            t.Margin = new Thickness(0, 8, 0, 0);
            body.Children.Add(t);
        }
        if (!h.Store.On)
        {
            var t = Theme.T("Agents can't use this PC right now (Settings › Hands). The agent will say so and stop.", S - 1, Theme.Warn);
            t.Margin = new Thickness(0, 8, 0, 0);
            body.Children.Add(t);
        }
        var error = Theme.T("", S - 1, Theme.Error);
        error.Margin = new Thickness(0, 6, 0, 0);
        body.Children.Add(error);

        var busy = false;
        Button? go = null;
        bool Ready() => !busy && pick.SelectedItem is ComboBoxItem { Tag: string } && values.Values.All(v => v().Trim().Length > 0);
        void Fit()
        {
            if (go == null) return;
            go.IsEnabled = Ready();
            go.Content = busy ? "Starting…" : "Run";
        }
        async void Run()
        {
            if (!Ready() || pick.SelectedItem is not ComboBoxItem { Tag: string slug }) return;
            busy = true;
            error.Text = "";
            Fit();
            try
            {
                await _b.RunRecording(rec, slug, values.ToDictionary(x => x.Key, x => x.Value().Trim()), note.Text.Trim());
                w.Close();
            }
            catch (Exception e)
            {
                busy = false;
                error.Text = e.Message;
                Fit();
            }
        }
        go = Theme.Btn("Run", Run, "Primary");
        go.IsDefault = true;
        var cancel = Theme.Btn("Cancel", w.Close);
        cancel.IsCancel = true;
        cancel.Margin = new Thickness(0, 0, 8, 0);
        body.Children.Add(new StackPanel
        {
            Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0), Children = { cancel, go },
        });
        pick.SelectionChanged += (_, _) => Fit();
        foreach (var c in body.Children.OfType<Control>())
        {
            if (c is TextBox t) t.TextChanged += (_, _) => Fit();
            else if (c is ComboBox cb && cb != pick) cb.SelectionChanged += (_, _) => Fit();
        }
        Fit();
        w.Content = body;
        if (agents.Count == 0 && _b.Connected) _ = _b.RefreshMe();
        w.ShowDialog();
    }
}
