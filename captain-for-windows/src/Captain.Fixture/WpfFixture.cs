// The WPF fixture: the same controls as the Win32 one, drawn by WPF in one window handle.

using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;

namespace Captain.Fixture;

sealed class WpfFixture : Window
{
    readonly State _state;

    public WpfFixture(State state, int x, int y)
    {
        _state = state;
        Title = "Captain fixture (wpf)";
        ShowActivated = false;
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = x;
        Top = y;
        Width = 520;
        Height = 500;

        var bump = new RoutedCommand();
        CommandBindings.Add(new CommandBinding(bump, (_, _) => _state.Bump("menu")));
        InputBindings.Add(new KeyBinding(bump, Key.B, ModifierKeys.Control | ModifierKeys.Shift));

        var menu = new Menu();
        var top = new MenuItem { Header = "_Fixture" };
        var item = new MenuItem { Header = "_Bump", InputGestureText = "Ctrl+Shift+B", Command = bump };
        AutomationProperties.SetAutomationId(item, "menu-bump");
        top.Items.Add(item);
        menu.Items.Add(top);
        DockPanel.SetDock(menu, Dock.Top);

        var button = new Button { Content = "Press me", Width = 120, Height = 30, Margin = new Thickness(0, 0, 12, 0) };
        AutomationProperties.SetAutomationId(button, "button");
        button.Click += (_, _) => _state.Bump("button");

        var check = new CheckBox { Content = "Allow", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 12, 0) };
        AutomationProperties.SetAutomationId(check, "check");
        // An app that listens to Click doesn't hear a toggle made through UI Automation; one bound to IsChecked does.
        check.Checked += (_, _) => _state.Set("check", true);
        check.Unchecked += (_, _) => _state.Set("check", false);
        check.Click += (_, _) => _state.Bump("checkClicks");

        var pointerOnly = new PointerOnly { Width = 120, Height = 30 };
        pointerOnly.MouseLeftButtonDown += (_, _) => _state.Bump("pointerOnly");

        var row1 = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 10) };
        row1.Children.Add(button);
        row1.Children.Add(check);
        row1.Children.Add(pointerOnly);

        var field = new TextBox { Width = 260, Height = 26, Margin = new Thickness(0, 0, 12, 0) };
        AutomationProperties.SetAutomationId(field, "field");
        AutomationProperties.SetName(field, "Message");
        field.TextChanged += (_, _) => _state.Set("field", field.Text);

        var popup = new ComboBox { Width = 120, ItemsSource = new[] { "One", "Two", "Three" }, SelectedIndex = 0 };
        AutomationProperties.SetAutomationId(popup, "popup");
        AutomationProperties.SetName(popup, "Choice");
        popup.SelectionChanged += (_, _) => _state.Set("popup", popup.SelectedItem?.ToString() ?? "");

        var row2 = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 10) };
        row2.Children.Add(field);
        row2.Children.Add(popup);

        var textView = new TextBox { Height = 70, AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 10) };
        AutomationProperties.SetAutomationId(textView, "textview");
        AutomationProperties.SetName(textView, "Notes");
        textView.TextChanged += (_, _) => _state.Set("textView", textView.Text);

        var table = new ListBox { Height = 220 };
        AutomationProperties.SetAutomationId(table, "table");
        AutomationProperties.SetName(table, "Rows");
        for (var i = 0; i < 40; i++) table.Items.Add($"Row {i}");
        table.SelectionChanged += (_, _) => _state.Set("selectedRow", table.SelectedIndex);

        var body = new StackPanel { Margin = new Thickness(12) };
        body.Children.Add(row1);
        body.Children.Add(row2);
        body.Children.Add(textView);
        body.Children.Add(table);

        var dock = new DockPanel();
        dock.Children.Add(menu);
        dock.Children.Add(body);
        Content = dock;

        Loaded += (_, _) =>
        {
            FocusManager.SetFocusedElement(this, field);
            _state.Set("popup", "One");
            _state.Set("selectedRow", -1);
            _state.Set("hwnd", (long)new WindowInteropHelper(this).Handle);
            _state.Set("ready", true);
        };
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
