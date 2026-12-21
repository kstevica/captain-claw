// The hands fixture: the Mac's "Captain hands fixture" window for Windows. Plain controls on the left; on the right
// what the rules need (a button that sends, a list that is cleared after a confirm, a secret field, a dialog, a
// second window, a thing that turns up later, things the app makes anew). Below them a part made with WinForms (the
// Mac's SwiftUI part: another toolkit inside the same window) and a page (WebView2, the Mac's web view). Everything
// that happens to it is counted in the state file.

using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;

namespace Captain.Fixture;

sealed class HandsFixture : Window
{
    readonly State _state;
    readonly StackPanel _right;
    readonly TextBlock _count;
    readonly StackPanel _replaceable = new() { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
    Window? _sheet;
    CanvasWindow? _canvas;
    DragPadWindow? _pad;
    Window? _second;
    StackPanel? _secondBody;

    /// The page inside the window: it says what happened to it in its title and, through WebView2, to this window.
    const string Page = """
        <!doctype html><meta charset="utf-8"><title>FX {}</title>
        <body style="font:14px system-ui;margin:10px">
        <button id="b" onclick="bump('press')">Web press</button>
        <label><input type="checkbox" id="c" onchange="put('tick', this.checked)">Web tick</label>
        <a href="#" id="l" onclick="bump('link'); return false">Web link</a><br><br>
        <input id="i" aria-label="Web input" oninput="put('input', this.value)" style="width:300px"><br><br>
        <textarea id="t" aria-label="Web area" oninput="put('area', this.value)" style="width:300px;height:40px"></textarea>
        <script>
        const s = {press: 0, tick: false, link: 0, input: '', inputNow: '', area: '', areaNow: ''};
        function out() {
          document.title = 'FX ' + JSON.stringify(s);
          try { chrome.webview.postMessage(JSON.stringify(s)); } catch (e) {}
        }
        function bump(k) { s[k]++; out(); }
        function put(k, v) { s[k] = v; out(); }
        setInterval(() => {
          const i = document.getElementById('i').value, t = document.getElementById('t').value;
          if (i !== s.inputNow || t !== s.areaNow) { s.inputNow = i; s.areaNow = t; out(); }
        }, 80);
        out();
        </script>
        """;

    public HandsFixture(State state, int x, int y, bool openCanvas = false)
    {
        _state = state;
        Title = "Captain hands fixture";
        ShowActivated = false;
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = x;
        Top = y;
        Width = 760;
        Height = 800;

        foreach (var (k, v) in new (string, object)[]
        {
            ("button", 0), ("check", false), ("field", ""), ("fieldEdits", 0), ("textView", "start"), ("textViewEdits", 0),
            ("selectedRow", -1), ("popup", "One"), ("menu", 0), ("pointer", 0), ("doubles", 0), ("secretEdits", 0),
            ("sheetSaved", ""), ("later", false), ("second", 0), ("thanks", 0), ("rowButton", 0), ("sent", 0), ("deleted", 0),
            ("confirmed", 0), ("allowed", false), ("messages", 0), ("message", ""),
            ("canvasOpen", false), ("canvasRefill", 0), ("canvasDeleted", 0), ("canvasIcon", 0), ("canvasGear", 0), ("canvasShuffles", 0),
            ("canvasBin", 0), ("canvasKeep", 0), ("canvasToss", 0), ("canvasHold", 0), ("wheelY", 0), ("wheelX", 0), ("wheelCtrl", 0),
            ("wheels", 0), ("pinches", 0), ("pinchMilli", 0), ("pinchEnds", 0),
            ("padOpen", false), ("level", 0), ("drops", 0), ("dropped", ""), ("fileDrops", 0), ("droppedFile", ""),
            ("fresh", 0), ("twins", 0), ("rebuilds", 0), ("notes", 0),
            ("formsButton", 0), ("formsToggle", false), ("formsField", ""), ("web", "{}"), ("webReady", false),
        }) state.Quiet(k, v);

        // The menu: Bump, Delete Everything (a command that can't be taken back, with a shortcut), Float.
        var bump = new RoutedCommand();
        CommandBindings.Add(new CommandBinding(bump, (_, _) => _state.Bump("menu")));
        InputBindings.Add(new KeyBinding(bump, Key.B, ModifierKeys.Control | ModifierKeys.Shift));
        var wipe = new RoutedCommand();
        CommandBindings.Add(new CommandBinding(wipe, (_, _) => _state.Bump("deleted")));
        InputBindings.Add(new KeyBinding(wipe, Key.D, ModifierKeys.Control | ModifierKeys.Shift));
        var menu = new Menu();
        var top = new MenuItem { Header = "_Fixture" };
        top.Items.Add(new MenuItem { Header = "_Bump", InputGestureText = "Ctrl+Shift+B", Command = bump });
        top.Items.Add(new MenuItem { Header = "_Delete Everything", InputGestureText = "Ctrl+Shift+D", Command = wipe });
        var flt = new MenuItem { Header = "_Float" };
        flt.Click += (_, _) => Topmost = !Topmost;
        top.Items.Add(flt);
        // The windows for pictures and the pointer (HandsCanvas.cs), opened and closed.
        var canvas = new MenuItem { Header = "_Canvas" };
        canvas.Click += (_, _) => ToggleCanvas();
        top.Items.Add(canvas);
        var shuffle = new MenuItem { Header = "_Shuffle" };
        shuffle.Click += (_, _) => _canvas?.Board.Shuffle();
        top.Items.Add(shuffle);
        var pad = new MenuItem { Header = "Drag _pad" };
        pad.Click += (_, _) =>
        {
            if (_pad != null)
            {
                _pad.Close();
                return;
            }
            _pad = new DragPadWindow(_state, Left + Width + 8, Top + 340);
            _pad.Closed += (_, _) => { _pad = null; _state.Set("padOpen", false); };
            _pad.Show();
            _state.Set("padOpen", true);
        };
        top.Items.Add(pad);
        menu.Items.Add(top);
        DockPanel.SetDock(menu, Dock.Top);

        // ── Left ──
        var left = new StackPanel { Margin = new Thickness(12), Width = 400 };
        var press = Button("Press me", "button", () =>
        {
            _state.Bump("button");
            _count!.Text = $"Pressed {_state.Int("button")} times";
        });
        var tick = new CheckBox { Content = "Tick me", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(12, 0, 0, 0) };
        AutomationProperties.SetAutomationId(tick, "check");
        tick.Checked += (_, _) => _state.Set("check", true);
        tick.Unchecked += (_, _) => _state.Set("check", false);
        left.Children.Add(Row(press, tick));
        _count = new TextBlock { Text = "Pressed 0 times", Margin = new Thickness(0, 0, 0, 8) };
        left.Children.Add(_count);

        var nameLabel = new Label { Content = "Name", Width = 60, Padding = new Thickness(0, 4, 0, 0) };
        var field = new TextBox { Width = 320, Height = 24 };
        AutomationProperties.SetAutomationId(field, "field");
        AutomationProperties.SetLabeledBy(field, nameLabel);
        field.TextChanged += (_, _) => { _state.Quiet("fieldEdits", _state.Int("fieldEdits") + 1); _state.Set("field", field.Text); };
        left.Children.Add(Row(nameLabel, field));

        var popup = new ComboBox { Width = 160, ItemsSource = new[] { "One", "Two", "Three", "Erase" }, SelectedIndex = 0, Margin = new Thickness(0, 0, 0, 8) };
        AutomationProperties.SetAutomationId(popup, "popup");
        AutomationProperties.SetName(popup, "Choice");
        popup.SelectionChanged += (_, _) => _state.Set("popup", popup.SelectedItem?.ToString() ?? "");
        left.Children.Add(popup);

        var notes = new TextBox { Height = 70, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, Text = "start", Margin = new Thickness(0, 0, 0, 8) };
        AutomationProperties.SetAutomationId(notes, "textview");
        AutomationProperties.SetName(notes, "Notes");
        notes.TextChanged += (_, _) => { _state.Quiet("textViewEdits", _state.Int("textViewEdits") + 1); _state.Set("textView", notes.Text); };
        left.Children.Add(notes);

        var table = new ListBox { Height = 200 };
        AutomationProperties.SetAutomationId(table, "table");
        AutomationProperties.SetName(table, "Rows");
        for (var i = 0; i < 40; i++)
        {
            if (i % 10 == 9)
            {
                // Every tenth row holds a button and no text of its own.
                var act = new Button { Content = $"Act {i}", Padding = new Thickness(8, 0, 8, 0) };
                act.Click += (_, _) => _state.Bump("rowButton");
                table.Items.Add(act);
            }
            else table.Items.Add($"Row {i}");
        }
        table.SelectionChanged += (_, _) => _state.Set("selectedRow", table.SelectedIndex);
        left.Children.Add(table);

        // ── Right ──
        _right = new StackPanel { Margin = new Thickness(12), Width = 300 };
        var pointerOnly = new PointerOnly { Width = 130, Height = 28 };
        pointerOnly.MouseLeftButtonDown += (_, e) => { if (e.ClickCount == 2) _state.Bump("doubles"); else _state.Bump("pointer"); };
        var off = new Button { Content = "Not now", Width = 110, Height = 28, IsEnabled = false, Margin = new Thickness(12, 0, 0, 0) };
        AutomationProperties.SetAutomationId(off, "off");
        _right.Children.Add(Row(pointerOnly, off));

        var secret = new PasswordBox { Width = 280, Height = 24, Margin = new Thickness(0, 0, 0, 8) };
        AutomationProperties.SetAutomationId(secret, "secret");
        AutomationProperties.SetName(secret, "Password");
        // Counted, never kept: what goes into a secret field is nobody's to write down.
        secret.PasswordChanged += (_, _) => _state.Bump("secretEdits");
        _right.Children.Add(secret);

        _right.Children.Add(Row(Button("Open sheet", "sheet-open", OpenSheet), Button("Later", "later", Later)));
        _right.Children.Add(Row(Button("New window", "new-window", NewWindow), Button("Rebuild", "rebuild", Rebuild)));
        BuildReplaceable();
        _right.Children.Add(_replaceable);
        _right.Children.Add(Row(Button("Send", "send", () => _state.Bump("sent")), Button("Clear list", "clear", OpenConfirm)));

        var allow = new CheckBox { Content = "Allow tracking", Margin = new Thickness(0, 0, 0, 8) };
        allow.Checked += (_, _) => _state.Set("allowed", true);
        allow.Unchecked += (_, _) => _state.Set("allowed", false);
        _right.Children.Add(allow);

        var msgLabel = new Label { Content = "Message", Width = 64, Padding = new Thickness(0, 4, 0, 0) };
        var message = new TextBox { Width = 210, Height = 24 };
        AutomationProperties.SetAutomationId(message, "message");
        AutomationProperties.SetLabeledBy(message, msgLabel);
        message.KeyDown += (_, e) =>
        {
            if (e.Key != Key.Return) return;
            _state.Quiet("message", message.Text);
            _state.Bump("messages");
            message.Text = "";
        };
        _right.Children.Add(Row(msgLabel, message));

        var columns = new StackPanel { Orientation = Orientation.Horizontal };
        columns.Children.Add(left);
        columns.Children.Add(_right);

        // ── Below: another toolkit inside this window (WinForms), and a page ──
        var forms = new System.Windows.Forms.FlowLayoutPanel { WrapContents = false, Padding = new System.Windows.Forms.Padding(0) };
        var formsPress = new System.Windows.Forms.Button { Text = "Forms press", AutoSize = true };
        formsPress.Click += (_, _) => _state.Bump("formsButton");
        var formsToggle = new System.Windows.Forms.CheckBox { Text = "Forms toggle", AutoSize = true, Margin = new System.Windows.Forms.Padding(12, 6, 0, 0) };
        formsToggle.CheckedChanged += (_, _) => _state.Set("formsToggle", formsToggle.Checked);
        var formsField = new System.Windows.Forms.TextBox { Width = 220, AccessibleName = "Forms field", Margin = new System.Windows.Forms.Padding(12, 4, 0, 0) };
        formsField.TextChanged += (_, _) => _state.Set("formsField", formsField.Text);
        forms.Controls.AddRange(new System.Windows.Forms.Control[] { formsPress, formsToggle, formsField });
        var formsHost = new System.Windows.Forms.Integration.WindowsFormsHost { Child = forms, Height = 36, Margin = new Thickness(12, 0, 12, 8) };

        var web = new Microsoft.Web.WebView2.Wpf.WebView2
        {
            Height = 150, Margin = new Thickness(12, 0, 12, 12),
            // Its own folder in the temp folder, one for every run: never a browser profile of the person's.
            CreationProperties = new Microsoft.Web.WebView2.Wpf.CoreWebView2CreationProperties
            {
                UserDataFolder = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "captain-fixture-web"),
            },
        };
        web.CoreWebView2InitializationCompleted += (_, e) =>
        {
            if (!e.IsSuccess)
            {
                _state.Set("webError", e.InitializationException?.Message ?? "WebView2 didn't start");
                return;
            }
            web.CoreWebView2.WebMessageReceived += (_, m) =>
            {
                try { _state.Set("web", m.TryGetWebMessageAsString()); } catch (ArgumentException) { }
            };
            web.CoreWebView2.NavigationCompleted += (_, _) => _state.Set("webReady", true);
            web.NavigateToString(Page);
        };
        web.Loaded += async (_, _) =>
        {
            try { await web.EnsureCoreWebView2Async(); }
            catch (Exception e) { _state.Set("webError", e.Message); }
        };

        var body = new StackPanel();
        body.Children.Add(columns);
        body.Children.Add(formsHost);
        body.Children.Add(web);
        var dock = new DockPanel();
        dock.Children.Add(menu);
        dock.Children.Add(body);
        Content = dock;

        Activated += (_, _) => _state.Set("active", true);
        Deactivated += (_, _) => _state.Set("active", false);
        Loaded += (_, _) =>
        {
            _state.Set("pid", Environment.ProcessId);
            _state.Set("hwnd", (long)new WindowInteropHelper(this).Handle);
            if (openCanvas) ToggleCanvas();
            _state.Set("ready", true);
        };
        // Never left behind when the one that opened it has gone.
        var quit = new DispatcherTimer { Interval = TimeSpan.FromMinutes(15) };
        quit.Tick += (_, _) => Application.Current.Shutdown();
        quit.Start();
    }

    /// The drawn window (HandsCanvas.cs), opened or closed.
    void ToggleCanvas()
    {
        if (_canvas != null)
        {
            _canvas.Close();
            return;
        }
        _canvas = new CanvasWindow(_state, Left + Width + 8, Top);
        _canvas.Closed += (_, _) => { _canvas = null; _state.Set("canvasOpen", false); };
        _canvas.Show();
        _state.Set("canvasOpen", true);
    }

    /// Three buttons the app throws away and makes again (Rebuild): one of a kind, and two alike.
    void BuildReplaceable()
    {
        _replaceable.Children.Clear();
        foreach (var (title, key) in new[] { ("Fresh", "fresh"), ("Twin", "twins"), ("Twin", "twins") })
        {
            var b = new Button { Content = title, Width = 84, Height = 28, Margin = new Thickness(0, 0, 8, 0) };
            b.Click += (_, _) => _state.Bump(key);
            _replaceable.Children.Add(b);
        }
    }

    void Rebuild()
    {
        BuildReplaceable();
        _state.Bump("rebuilds");
    }

    static StackPanel Row(params UIElement[] items)
    {
        var p = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
        foreach (var i in items) p.Children.Add(i);
        return p;
    }

    Button Button(string title, string id, Action action)
    {
        var b = new Button { Content = title, MinWidth = 110, Height = 28, Margin = new Thickness(0, 0, 12, 0) };
        AutomationProperties.SetAutomationId(b, id);
        b.Click += (_, _) => action();
        return b;
    }

    /// A dialog that asks about something that can't be undone; OK is what Return presses.
    void OpenConfirm()
    {
        if (_sheet != null) return;
        var d = Dialog("Clear list", 380, 140);
        var body = new StackPanel { Margin = new Thickness(14) };
        body.Children.Add(new TextBlock { Text = "Are you sure you want to delete all the items? This can't be undone.", TextWrapping = TextWrapping.Wrap });
        var cancel = new Button { Content = "Cancel", Width = 80, IsCancel = true, Margin = new Thickness(0, 0, 8, 0) };
        cancel.Click += (_, _) => d.Close();
        var ok = new Button { Content = "OK", Width = 80, IsDefault = true };
        ok.Click += (_, _) => { _state.Bump("confirmed"); d.Close(); };
        var buttons = Row(cancel, ok);
        buttons.HorizontalAlignment = HorizontalAlignment.Right;
        buttons.Margin = new Thickness(0, 16, 0, 0);
        body.Children.Add(buttons);
        d.Content = body;
        d.Show();
    }

    void OpenSheet()
    {
        if (_sheet != null) return;
        var d = Dialog("Save As", 380, 130);
        var body = new StackPanel { Margin = new Thickness(14) };
        var label = new Label { Content = "Save As", Width = 70, Padding = new Thickness(0, 4, 0, 0) };
        var f = new TextBox { Width = 260, Height = 24 };
        AutomationProperties.SetAutomationId(f, "sheet-field");
        AutomationProperties.SetLabeledBy(f, label);
        body.Children.Add(Row(label, f));
        var cancel = new Button { Content = "Cancel", Width = 80, IsCancel = true, Margin = new Thickness(0, 0, 8, 0) };
        cancel.Click += (_, _) => d.Close();
        var save = new Button { Content = "Save", Width = 80 };
        save.Click += (_, _) => { _state.Set("sheetSaved", f.Text); d.Close(); };
        var buttons = Row(cancel, save);
        buttons.HorizontalAlignment = HorizontalAlignment.Right;
        body.Children.Add(buttons);
        d.Content = body;
        d.Show();
    }

    /// A dialog that stays over this window and holds it, as a sheet on the Mac does.
    Window Dialog(string title, int w, int h)
    {
        var d = new Window
        {
            Title = title, Width = w, Height = h, Owner = this, ResizeMode = ResizeMode.NoResize, ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.CenterOwner, WindowStyle = WindowStyle.ToolWindow,
            ShowActivated = IsActive,
        };
        _sheet = d;
        IsEnabled = false;
        d.Closed += (_, _) => { _sheet = null; IsEnabled = true; };
        return d;
    }

    void Later()
    {
        var t = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(800) };
        t.Tick += (_, _) =>
        {
            t.Stop();
            _right.Children.Add(new TextBlock { Text = "Done later" });
            _state.Set("later", true);
        };
        t.Start();
    }

    void NewWindow()
    {
        var w = new Window { Title = "Second window", Width = 340, Height = 180, Left = Left - 360, Top = Top + 40, ShowActivated = false };
        var body = new StackPanel { Margin = new Thickness(14) };
        body.Children.Add(new TextBlock { Text = "A second window", Margin = new Thickness(0, 0, 0, 10) });
        var thanks = new Button { Content = "Thanks", Width = 90 };
        thanks.Click += (_, _) => _state.Bump("thanks");
        // A thing that turns up a moment later (Note later), with no word from the app that anything changed.
        var note = new Button { Content = "Note later", Width = 90, Margin = new Thickness(8, 0, 0, 0) };
        note.Click += (_, _) => NoteLater();
        var close = new Button { Content = "Close", Width = 70, Margin = new Thickness(8, 0, 0, 0) };
        close.Click += (_, _) => w.Close();
        body.Children.Add(Row(thanks, note, close));
        w.Content = body;
        w.Closed += (_, _) =>
        {
            if (_second != w) return;
            _second = null;
            _secondBody = null;
        };
        w.Show();
        _second = w;
        _secondBody = body;
        _state.Bump("second");
    }

    void NoteLater()
    {
        var t = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(700) };
        t.Tick += (_, _) =>
        {
            t.Stop();
            if (_secondBody == null) return;
            _secondBody.Children.Add(new TextBlock { Text = "Note added" });
            _state.Bump("notes");
        };
        t.Start();
    }

    /// Looks like a button and says it is one, but takes no press: only a real click works it.
    sealed class PointerOnly : Border
    {
        public PointerOnly()
        {
            Background = Brushes.Gainsboro;
            BorderBrush = Brushes.Gray;
            BorderThickness = new Thickness(1);
            Child = new TextBlock { Text = "Pointer only", HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center };
        }

        protected override AutomationPeer OnCreateAutomationPeer() => new Peer(this);

        sealed class Peer : FrameworkElementAutomationPeer
        {
            public Peer(FrameworkElement owner) : base(owner) { }
            protected override AutomationControlType GetAutomationControlTypeCore() => AutomationControlType.Button;
            protected override string GetNameCore() => "Pointer only";
            protected override string GetAutomationIdCore() => "pointer-only";
            protected override string GetClassNameCore() => "PointerOnly";
            protected override List<AutomationPeer>? GetChildrenCore() => null;
        }
    }
}
