// What the person sees of a recording (the Mac's RecordingsView.swift, hands plan H7a; W5):
//   · while recording: a small strip at the top of the screen with the step count, the last step in words, and Stop.
//     It never takes the keyboard, and the recorder never notes what is done in Captain's own windows;
//   · after Stop: the steps to look over — remove one, move it, add an instruction to one, write a step in their own
//     words, say where a value that differs each time comes from — then a name, and Save. Nothing has left the PC
//     until Save;
//   · Settings › Recordings (SettingsRecordings.cs): the recordings kept on the deck, each with Run….

using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Captain.Core;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;

namespace CaptainForWindows;

sealed class RecordUi
{
    readonly Brain _b;
    readonly Dispatcher _d;
    Window? _strip;
    TextBlock? _head, _line;
    Window? _review;

    /// A recording began or ended (the tray's menu and Settings show it). On the UI thread.
    public event Action? Changed;

    /// Settings › Recordings, after a save.
    public Action? OpenRecordings;

    public RecordUi(Brain b, Dispatcher d, Func<bool> terminalsOn)
    {
        _b = b;
        _d = d;
        Recorder.Shared.TerminalsOn = terminalsOn;
        // Steps are noted on the recorder's own threads: the strip follows on this one.
        Recorder.Shared.Changed += () => _d.BeginInvoke(Fit);
    }

    public bool On => Recorder.Shared.On;

    /// The steps noted so far (the tray's menu says how many).
    public int Shown => Recorder.Shared.Steps.Count(s => s.Kind != "open");

    public void Start()
    {
        if (Recorder.Shared.On) return;
        if (_review != null)
        {
            // What was recorded last is still waiting to be saved or discarded: that first.
            _review.Activate();
            return;
        }
        Recorder.Shared.Start();
        ShowStrip();
        Changed?.Invoke();
    }

    public void Stop()
    {
        if (!Recorder.Shared.On) return;
        var steps = Recorder.Shared.Stop();
        _strip?.Hide();
        Changed?.Invoke();
        ShowReview(steps, Recorder.Shared.Left, Recorder.Shared.Full);
    }

    // ── While recording ──

    /// The strip: a red dot, what is being recorded, and Stop. It never takes the keyboard.
    internal static Window MakeStrip(Action stop, out TextBlock head, out TextBlock line)
    {
        var w = Overlay.Make(through: false, topmost: true);
        w.SizeToContent = SizeToContent.WidthAndHeight;
        var dot = new System.Windows.Shapes.Ellipse { Width = 10, Height = 10, Fill = Brushes.Red, VerticalAlignment = VerticalAlignment.Center };
        head = Theme.T("", 12.5, null, FontWeights.SemiBold, wrap: false);
        line = Theme.T("", 11.5, Theme.Sub, wrap: false);
        var words = new StackPanel { Margin = new Thickness(10, 0, 10, 0), Width = 380, Children = { head, line } };
        var button = Theme.Btn("Stop", stop, "Primary");
        button.Focusable = false;
        button.VerticalAlignment = VerticalAlignment.Center;
        var row = new DockPanel { Margin = new Thickness(12, 7, 10, 7) };
        DockPanel.SetDock(dot, Dock.Left);
        DockPanel.SetDock(button, Dock.Right);
        row.Children.Add(dot);
        row.Children.Add(button);
        row.Children.Add(words);
        w.Content = new Border
        {
            Background = Theme.Card, BorderBrush = Theme.Line, BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(12), Child = row,
            Margin = new Thickness(10),
            Effect = new System.Windows.Media.Effects.DropShadowEffect { BlurRadius = 14, ShadowDepth = 2, Opacity = 0.25 },
        };
        return w;
    }

    /// What the strip says: how many steps, and the last one in words.
    internal static void FitStrip(TextBlock head, TextBlock line, bool full, IReadOnlyList<RecStep> steps)
    {
        var shown = steps.Count(s => s.Kind != "open");
        head.Text = full ? $"Recording is full ({Recording.MaxSteps} steps) — press Stop"
            : shown == 0 ? "Recording — do it as you usually do" : $"Recording — {shown} step{(shown == 1 ? "" : "s")}";
        line.Text = full ? "What you do now isn't noted any more."
            : steps.LastOrDefault() is { } last ? last.Kind == "do" && last.Text.Length == 0 ? last.Hint : last.Sentence
            : "Passwords are never recorded. Nothing leaves this PC until you save.";
    }

    void ShowStrip()
    {
        _strip ??= MakeStrip(Stop, out _head, out _line);
        Fit();
        _strip.Show();
        // At the top of the display the pointer is on, in its pixels.
        var size = Overlay.Pixels(_strip);
        Native.GetCursorPos(out var at);
        var work = Overlay.WorkArea(at.X, at.Y);
        Native.SetWindowPos(Overlay.Handle(_strip), Overlay.Topmost, work.Left + (work.Width - size.Width) / 2, work.Top + 4, 0, 0,
            Overlay.SWP_NOSIZE | Overlay.SWP_NOACTIVATE | Overlay.SWP_SHOWWINDOW);
    }

    void Fit()
    {
        if (_head == null || _line == null) return;
        var rec = Recorder.Shared;
        FitStrip(_head, _line, rec.Full, rec.Steps);
        if (!rec.On) _strip?.Hide();
    }

    // ── Looking the steps over ──

    void ShowReview(List<RecStep> steps, Dictionary<string, int> left, bool full)
    {
        var saved = false;
        var w = new ReviewWindow(_b.Prefs.TextSize, () => _b.Connected, p => _b.Deck.SaveRecordingAsync(p), steps, left, full, done =>
        {
            saved = done;
            _review?.Close();
        });
        w.Closed += (_, _) =>
        {
            if (_review == w) _review = null;
            // Closed without saving: what was recorded is dropped, never sent. Only what this review held: never a
            // recording begun since.
            if (!Recorder.Shared.On) Recorder.Shared.Discard();
            if (saved) OpenRecordings?.Invoke();
            Changed?.Invoke();
        };
        _review = w;
        w.Show();
        w.Activate();
    }
}

/// The steps of a recording, to look over before it is saved.
sealed class ReviewWindow : Window
{
    readonly Func<bool> _connected;
    readonly Func<System.Text.Json.Nodes.JsonObject, Task> _send;
    readonly List<RecStep> _steps;
    readonly Dictionary<string, int> _left;
    readonly bool _full;
    readonly Action<bool> _done;
    readonly HashSet<string> _noteOpen = new();
    readonly StackPanel _rows = new();
    readonly TextBox _name = new() { Style = Theme.Style("Box") };
    readonly TextBox _about = new() { Style = Theme.Style("Box"), AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MinHeight = 44, MaxHeight = 80 };
    readonly TextBlock _unwritten;
    readonly TextBlock _error;
    readonly Button _save;
    int _added;
    bool _saving;

    readonly double S;

    /// *connected*: whether Captain can save to a deck now; *send*: the save.
    public ReviewWindow(double textSize, Func<bool> connected, Func<System.Text.Json.Nodes.JsonObject, Task> send, List<RecStep> steps,
        Dictionary<string, int> left, bool full, Action<bool> done)
    {
        S = textSize;
        _connected = connected;
        _send = send;
        _steps = steps;
        _left = left;
        _full = full;
        _done = done;
        Title = "New recording";
        Width = 660;
        Height = 640;
        MinWidth = 560;
        MinHeight = 420;
        Background = Theme.Bg;
        Foreground = Theme.Text;
        FontFamily = Theme.Font;
        FontSize = S;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        Icon = Icons.Window();
        Theme.TitleBar(this);
        Resources.MergedDictionaries.Add(Theme.Styles);
        _unwritten = Theme.T("", S - 1, Theme.Warn);
        _error = Theme.T("", S - 1, Theme.Error);
        _save = Theme.Btn("Save recording", Save, "Primary");
        _name.FontSize = _about.FontSize = S;
        _name.TextChanged += (_, _) => FitSave();
        Content = steps.Count == 0 ? Empty() : Body();
    }

    string LeftOut => string.Join(", ", _left.OrderBy(x => x.Key, StringComparer.OrdinalIgnoreCase)
        .Select(x => $"{x.Value} thing{(x.Value == 1 ? "" : "s")} you did in {x.Key}"));

    TextBlock LeftNote() => Theme.T($"Not recorded: {LeftOut}. Agents never use {(_left.Count == 1 ? "that app" : "those apps")}.", S - 1, Theme.Sub);

    FrameworkElement Empty()
    {
        var p = new StackPanel { Margin = new Thickness(18) };
        p.Children.Add(Theme.T("Nothing was recorded.", S + 2, null, FontWeights.SemiBold));
        var t = Theme.T("Captain notes presses, ticks, what a field reads when you leave it, drop-down choices, menu commands and shortcuts, in apps that tell Windows what they show.", S - 1, Theme.Sub);
        t.Margin = new Thickness(0, 6, 0, 6);
        p.Children.Add(t);
        if (_left.Count > 0) p.Children.Add(LeftNote());
        var close = Theme.Btn("Close", () => _done(false), "Primary");
        close.HorizontalAlignment = HorizontalAlignment.Right;
        close.Margin = new Thickness(0, 16, 0, 0);
        p.Children.Add(close);
        return p;
    }

    FrameworkElement Body()
    {
        var top = new StackPanel { Margin = new Thickness(18, 14, 18, 6) };
        top.Children.Add(Theme.T("Name — what this is, as you'd ask for it (“Monthly invoice”)", S - 1, Theme.Sub));
        top.Children.Add(_name);
        var aboutLabel = Theme.T("About it: when to use it, what to watch for (optional)", S - 1, Theme.Sub);
        aboutLabel.Margin = new Thickness(0, 8, 0, 0);
        top.Children.Add(aboutLabel);
        top.Children.Add(_about);
        _unwritten.Margin = new Thickness(0, 8, 0, 0);
        top.Children.Add(_unwritten);
        if (_full)
        {
            var f = Theme.T($"The recording was full at {Recording.MaxSteps} steps: what you did after that isn't in it.", S - 1, Theme.Warn);
            f.Margin = new Thickness(0, 6, 0, 0);
            top.Children.Add(f);
        }

        var list = new StackPanel { Margin = new Thickness(18, 4, 18, 4) };
        list.Children.Add(_rows);
        var add = Theme.Btn("+  Add a step in your own words", () => AddWords(null));
        add.HorizontalAlignment = HorizontalAlignment.Left;
        add.Margin = new Thickness(0, 6, 0, 0);
        list.Children.Add(add);
        var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = list };

        var bottom = new StackPanel { Margin = new Thickness(18, 6, 18, 14) };
        if (_left.Count > 0) bottom.Children.Add(LeftNote());
        bottom.Children.Add(_error);
        var row = new DockPanel { Margin = new Thickness(0, 8, 0, 0) };
        var discard = Theme.Btn("Discard", () => _done(false));
        discard.Margin = new Thickness(0, 0, 8, 0);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Children = { discard, _save } };
        DockPanel.SetDock(buttons, Dock.Right);
        row.Children.Add(buttons);
        row.Children.Add(Theme.T(_connected()
            ? "Nothing has left this PC. Save sends these steps to your Flight Deck."
            : "Connect Captain to your Flight Deck to save (Settings › Flight Deck).", S - 1, Theme.Sub));
        bottom.Children.Add(row);

        var root = new DockPanel();
        DockPanel.SetDock(top, Dock.Top);
        DockPanel.SetDock(bottom, Dock.Bottom);
        root.Children.Add(top);
        root.Children.Add(bottom);
        root.Children.Add(scroll);
        Rows();
        Loaded += (_, _) => _name.Focus();
        return root;
    }

    /// Steps still to be written by the person (the recorder couldn't say them): left out unless they are.
    int Unwritten => _steps.Count(s => s.Fill && s.Text.Trim().Length == 0);

    bool CanSave => _name.Text.Trim().Length > 0 && !_saving && _connected() && _steps.Any(s => !(s.Kind == "do" && s.Text.Trim().Length == 0));

    void FitSave()
    {
        _save.IsEnabled = CanSave;
        _save.Content = _saving ? "Saving…" : "Save recording";
        var n = Unwritten;
        _unwritten.Text = n == 0 ? "" : $"{n} step{(n == 1 ? "" : "s")} couldn't be named: say in your own words what to do there. Left empty, {(n == 1 ? "it isn't" : "they aren't")} saved.";
        _unwritten.Visibility = n == 0 ? Visibility.Collapsed : Visibility.Visible;
    }

    void Rows()
    {
        _rows.Children.Clear();
        for (var i = 0; i < _steps.Count; i++) _rows.Children.Add(Row(i + 1, _steps[i]));
        FitSave();
    }

    void Move(RecStep s, int by)
    {
        var i = _steps.IndexOf(s);
        if (i < 0 || i + by < 0 || i + by >= _steps.Count) return;
        (_steps[i], _steps[i + by]) = (_steps[i + by], _steps[i]);
        Rows();
    }

    void AddWords(RecStep? after)
    {
        _added++;
        var s = new RecStep { Id = "w" + _added, Kind = "do" };
        var i = after == null ? -1 : _steps.IndexOf(after);
        if (i >= 0) _steps.Insert(i + 1, s);
        else _steps.Add(s);
        Rows();
    }

    static readonly (string Id, string Label)[] Asks =
    {
        ("", "The same every time"), ("before", "Ask me before it starts"), ("during", "Ask me at this step"), ("agent", "The agent decides"),
    };

    FrameworkElement Row(int n, RecStep step)
    {
        var body = new StackPanel();
        if (step.Kind == "do")
        {
            if (step.Hint.Length > 0) body.Children.Add(Theme.T(step.Hint, S - 1, Theme.Warn));
            var words = new TextBox { Style = Theme.Style("Box"), Text = step.Text, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, FontSize = S, MinHeight = 30 };
            words.ToolTip = "What to do here, in your own words";
            words.TextChanged += (_, _) =>
            {
                step.Text = words.Text;
                FitSave();
            };
            if (step.Text.Length == 0) words.Loaded += (_, _) => { if (step.Id.StartsWith('w')) words.Focus(); };
            body.Children.Add(Theme.T("What to do here, in your own words", S - 2, Theme.Sub));
            body.Children.Add(words);
        }
        else
        {
            body.Children.Add(Theme.T(step.Sentence, S));
            if (step.Place.Length > 0) body.Children.Add(Theme.T(step.Place, S - 2, Theme.Sub, wrap: false));
            if (step.Kind == "type" && step.Secret)
                body.Children.Add(Theme.T("When this runs the agent stops here and asks you to type it. Keys pressed in a secret field aren't seen by anyone: if you pressed Enter there, add that as a step in your own words.", S - 2, Theme.Sub));
            if (step.TakesValue)
            {
                var ask = new ComboBox { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(0, 4, 0, 0) };
                foreach (var (id, label) in Asks)
                {
                    var it = new ComboBoxItem { Content = label, Tag = id };
                    ask.Items.Add(it);
                    if (step.Ask == id) ask.SelectedItem = it;
                }
                ask.SelectionChanged += (_, _) => { if (ask.SelectedItem is ComboBoxItem { Tag: string v }) step.Ask = v; };
                body.Children.Add(ask);
            }
            if (step.Note.Length > 0 || _noteOpen.Contains(step.Id))
            {
                var note = new TextBox { Style = Theme.Style("Box"), Text = step.Note, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, FontSize = S - 1, Margin = new Thickness(0, 4, 0, 0) };
                note.ToolTip = "Your instruction for this step (what you mean beyond what you pressed)";
                note.TextChanged += (_, _) => step.Note = note.Text;
                if (step.Note.Length == 0) note.Loaded += (_, _) => note.Focus();
                body.Children.Add(Theme.T("Your instruction for this step (what you mean beyond what you pressed)", S - 2, Theme.Sub));
                body.Children.Add(note);
            }
        }
        var tools = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Top, Margin = new Thickness(6, 0, 0, 0) };
        Button Tool(string glyph, string tip, Action act)
        {
            var b = Theme.Btn(glyph, act, tip: tip);
            b.Padding = new Thickness(6, 2, 6, 2);
            System.Windows.Automation.AutomationProperties.SetName(b, tip);
            return b;
        }
        if (step.Kind is not ("do" or "open") && step.Note.Length == 0 && !_noteOpen.Contains(step.Id))
            tools.Children.Add(Tool("✎", "Add an instruction", () => { _noteOpen.Add(step.Id); Rows(); }));
        tools.Children.Add(Tool("↑", "Earlier", () => Move(step, -1)));
        tools.Children.Add(Tool("↓", "Later", () => Move(step, 1)));
        tools.Children.Add(Tool("✕", "Remove this step", () => { _steps.Remove(step); Rows(); }));
        var num = Theme.T($"{n}.", S, Theme.Sub, wrap: false);
        num.Width = 30;
        num.TextAlignment = TextAlignment.Right;
        num.Margin = new Thickness(0, 0, 8, 0);
        var row = new DockPanel { Margin = new Thickness(0, 4, 0, 4) };
        DockPanel.SetDock(num, Dock.Left);
        DockPanel.SetDock(tools, Dock.Right);
        row.Children.Add(num);
        row.Children.Add(tools);
        row.Children.Add(body);
        return row;
    }

    async void Save()
    {
        if (!CanSave) return;
        _saving = true;
        _error.Text = "";
        FitSave();
        var payload = Recording.Payload(_name.Text.Trim(), _about.Text.Trim(), _steps);
        try
        {
            await _send(payload);
            _saving = false;
            _done(true);
        }
        catch (Exception e)
        {
            _saving = false;
            _error.Text = e.Message;
            FitSave();
        }
    }
}
