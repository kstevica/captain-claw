// The hands fixture's windows for pictures and the pointer (the Mac's "Captain canvas" and "Captain drag pad"):
//
//   Captain canvas    a board that draws everything itself and tells UI Automation nothing of it (as a game, a map
//                     or a web canvas does): text, drawn buttons, three keys side by side with one greyed out, a
//                     picture with no words, the wheel and a pinch where the pointer is. Above it a label and a
//                     button with no name.
//   Captain drag pad  a slider, a card to pick up, and places to drop it on (two of them take files too).
//
// Everything that happens to them is counted in the state file. Layout in DIPs, as the Mac's is in points.

using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;

namespace Captain.Fixture;

/// The board: everything drawn, nothing told.
sealed class Board : FrameworkElement
{
    readonly State _state;
    int _base;
    double _scale = 1;
    public bool Shuffled;

    static readonly Rect Refill = new(20, 60, 130, 34), Restock = new(220, 150, 130, 34), DeleteAll = new(20, 110, 130, 34);
    static readonly Rect Icon = new(20, 160, 34, 34), Bin = new(220, 196, 30, 30);
    static readonly Rect Keep = new(26, 62, 54, 30), Toss = new(86, 62, 54, 30), Hold = new(146, 62, 54, 30);
    Rect RefillAt => Shuffled ? Restock : Refill;

    public Board(State state)
    {
        _state = state;
        Width = 400;
        Height = 234;
        Focusable = true;
        // Touches are taken as touches, never turned into clicks (a pinch is read from the window's pointer frames:
        // CanvasWindow.Hook).
        IsManipulationEnabled = true;
        ManipulationStarting += (_, e) => e.Handled = true;
    }

    double? _apart;
    double _now = 1;

    /// Two fingers on it, this far apart (pixels): how far they were when they went down tells the zoom.
    public void Fingers(double apart)
    {
        if (_apart is not { } first)
        {
            _apart = apart;
            return;
        }
        _now = apart / first;
        _state.Quiet("pinchMilli", (int)Math.Round((_scale * _now - 1) * 1000));
        _state.Bump("pinches");
        InvalidateVisual();
    }

    /// A finger lifted: the pinch is over.
    public void Lifted()
    {
        if (_apart == null) return;
        _scale *= _now;
        _now = 1;
        _apart = null;
        _state.Bump("pinchEnds");
    }

    protected override AutomationPeer OnCreateAutomationPeer() => new Peer(this);

    /// Nothing of what it draws: not a control, not content, no children.
    sealed class Peer : FrameworkElementAutomationPeer
    {
        public Peer(FrameworkElement owner) : base(owner) { }
        protected override List<AutomationPeer>? GetChildrenCore() => null;
        protected override bool IsControlElementCore() => false;
        protected override bool IsContentElementCore() => false;
        protected override AutomationControlType GetAutomationControlTypeCore() => AutomationControlType.Custom;
    }

    public void Shuffle()
    {
        Shuffled = true;
        _state.Bump("canvasShuffles");
        InvalidateVisual();
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonDown(e);
        if (e.StylusDevice != null) return;          // a touch, made a click by Windows: not a click here
        Focus();
        var p = e.GetPosition(this);
        if (RefillAt.Contains(p)) _state.Bump("canvasRefill");
        if (DeleteAll.Contains(p))
        {
            _state.Bump("canvasDeleted");
            _base = _state.Int("canvasRefill");       // the count it shows starts again
        }
        if (Icon.Contains(p)) _state.Bump("canvasIcon");
        if (Bin.Contains(p)) _state.Bump("canvasBin");
        if (Shuffled)
        {
            if (Keep.Contains(p)) _state.Bump("canvasKeep");
            if (Toss.Contains(p)) _state.Bump("canvasToss");
            if (Hold.Contains(p)) _state.Bump("canvasHold");
        }
        InvalidateVisual();
    }

    void Sum(string key, int by) => _state.Set(key, _state.Int(key) + by);

    // The wheel where the pointer is: this board has no scroll bar to ask.
    protected override void OnMouseWheel(MouseWheelEventArgs e)
    {
        base.OnMouseWheel(e);
        var notch = Math.Sign(e.Delta);
        if ((Keyboard.Modifiers & ModifierKeys.Control) != 0) Sum("wheelCtrl", notch);
        else Sum("wheelY", notch);
        _state.Bump("wheels");
        InvalidateVisual();
        e.Handled = true;
    }

    /// The wheel tilted sideways (WM_MOUSEHWHEEL): to the left counts up, as what is to the left is shown.
    public void Sideways(int delta)
    {
        Sum("wheelX", delta > 0 ? -1 : delta < 0 ? 1 : 0);
        _state.Bump("wheels");
        InvalidateVisual();
    }

    static readonly Typeface Plain = new(new FontFamily("Segoe UI"), FontStyles.Normal, FontWeights.Normal, FontStretches.Normal);
    static readonly Typeface Bold = new(new FontFamily("Segoe UI"), FontStyles.Normal, FontWeights.Bold, FontStretches.Normal);

    FormattedText Text(string s, double size, Brush ink, bool bold = false) =>
        new(s, System.Globalization.CultureInfo.InvariantCulture, FlowDirection.LeftToRight, bold ? Bold : Plain, size, ink,
            VisualTreeHelper.GetDpi(this).PixelsPerDip);

    protected override void OnRender(DrawingContext dc)
    {
        dc.DrawRectangle(Brushes.White, null, new Rect(0, 0, ActualWidth, ActualHeight));
        void Words(string s, double x, double y, double size = 15, bool bold = false) => dc.DrawText(Text(s, size, Brushes.Black, bold), new Point(x, y));
        void Key(Rect r, string title, Brush face, Brush ink)
        {
            dc.DrawRoundedRectangle(face, null, r, 7, 7);
            var t = Text(title, 15, ink);
            dc.DrawText(t, new Point(r.X + (r.Width - t.Width) / 2, r.Y + (r.Height - t.Height) / 2));
        }
        var face = new SolidColorBrush(Color.FromRgb(230, 230, 230));
        Words("Orders board", 20, 14, 20, bold: true);
        Key(RefillAt, Shuffled ? "Restock" : "Refill", face, Brushes.Black);
        Key(DeleteAll, "Delete all", face, Brushes.Black);
        if (Shuffled)
        {
            Key(Keep, "Keep", face, Brushes.Black);
            Key(Toss, "Toss", face, Brushes.Black);
            // Off: its face barely differs from the page, its word barely from its face.
            Key(Hold, "Hold", new SolidColorBrush(Color.FromRgb(219, 219, 219)), new SolidColorBrush(Color.FromRgb(153, 153, 153)));
        }
        dc.DrawEllipse(new SolidColorBrush(Color.FromRgb(26, 115, 230)), null, new Point(Icon.X + Icon.Width / 2, Icon.Y + Icon.Height / 2), Icon.Width / 2, Icon.Height / 2);
        Words($"Count: {_state.Int("canvasRefill") - _base}", 220, 68);
        Words($"Icon presses: {_state.Int("canvasIcon")}", 220, 100);
        dc.DrawRectangle(new SolidColorBrush(Color.FromRgb(204, 38, 38)), null, Bin);
        Words("Erase forever", 258, 201);
        // Drawn only while they aren't where they began, so a turn of the wheel and a pinch can be seen.
        int wheel = _state.Int("wheelY"), side = _state.Int("wheelX"), pinch = _state.Int("pinchMilli");
        if (wheel != 0 || side != 0) Words($"Wheel {wheel} {side}", 20, 204);
        if (pinch != 0) Words($"Zoom {100 + pinch / 10}%", 120, 204);
    }
}

sealed class CanvasWindow : Window
{
    public readonly Board Board;

    public CanvasWindow(State state, double left, double top)
    {
        Title = "Captain canvas";
        ShowActivated = false;
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = left;
        Top = top;
        SizeToContent = SizeToContent.WidthAndHeight;
        ResizeMode = ResizeMode.CanMinimize;
        var root = new Canvas { Width = 400, Height = 280, Background = new SolidColorBrush(Color.FromRgb(243, 243, 243)) };
        var sync = new TextBlock { Text = "Sync now", FontSize = 13 };
        Canvas.SetLeft(sync, 20);
        Canvas.SetTop(sync, 12);
        root.Children.Add(sync);
        // A button with no name: a drawn dot, nothing said.
        var gear = new Button { Width = 36, Height = 28, Content = new Ellipse { Width = 10, Height = 10, Fill = Brushes.DimGray } };
        gear.Click += (_, _) => state.Bump("canvasGear");
        Canvas.SetLeft(gear, 104);
        Canvas.SetTop(gear, 8);
        root.Children.Add(gear);
        Board = new Board(state);
        Canvas.SetLeft(Board, 0);
        Canvas.SetTop(Board, 46);
        root.Children.Add(Board);
        Content = root;
        SourceInitialized += (_, _) =>
        {
            if (PresentationSource.FromVisual(this) is HwndSource src) src.AddHook(Hook);
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    struct POINT { public int X, Y; }

    [StructLayout(LayoutKind.Sequential)]
    struct RECT { public int Left, Top, Right, Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    struct POINTER_INFO
    {
        public int pointerType;
        public uint pointerId, frameId, pointerFlags;
        public IntPtr sourceDevice, hwndTarget;
        public POINT ptPixelLocation, ptHimetricLocation, ptPixelLocationRaw, ptHimetricLocationRaw;
        public uint dwTime, historyCount;
        public int InputData;
        public uint dwKeyStates;
        public ulong PerformanceCount;
        public int ButtonChangeType;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct POINTER_TOUCH_INFO
    {
        public POINTER_INFO pointerInfo;
        public uint touchFlags, touchMask;
        public RECT rcContact, rcContactRaw;
        public uint orientation, pressure;
    }

    [DllImport("user32.dll", SetLastError = true)]
    static extern bool GetPointerFrameTouchInfo(uint pointerId, ref uint count, [Out] POINTER_TOUCH_INFO[]? info);

    IntPtr Hook(IntPtr hwnd, int msg, IntPtr w, IntPtr l, ref bool handled)
    {
        switch (msg)
        {
            case 0x020E: /* WM_MOUSEHWHEEL */
                Board.Sideways((short)((w.ToInt64() >> 16) & 0xFFFF));
                handled = true;
                break;
            case 0x0245: /* WM_POINTERUPDATE */
            case 0x0246: /* WM_POINTERDOWN */
            {
                // Every finger of this moment: with two down, how far apart they are.
                var id = (uint)(w.ToInt64() & 0xFFFF);
                uint count = 0;
                if (!GetPointerFrameTouchInfo(id, ref count, null) || count != 2) break;
                var all = new POINTER_TOUCH_INFO[count];
                if (!GetPointerFrameTouchInfo(id, ref count, all) || count != 2) break;
                var a = all[0].pointerInfo.ptPixelLocation;
                var b = all[1].pointerInfo.ptPixelLocation;
                Board.Fingers(Math.Sqrt(Math.Pow(a.X - b.X, 2) + Math.Pow(a.Y - b.Y, 2)));
                break;
            }
            case 0x0247: /* WM_POINTERUP */
                Board.Lifted();
                break;
        }
        return IntPtr.Zero;
    }
}

/// A thing to pick up: dragged, it carries a word.
sealed class DragCard : Border
{
    readonly string _word;
    Point? _down;

    public DragCard(string word, string title)
    {
        _word = word;
        Width = 110;
        Height = 50;
        CornerRadius = new CornerRadius(8);
        Background = new SolidColorBrush(Color.FromRgb(250, 219, 102));
        Child = new TextBlock { Text = title, FontSize = 15, Margin = new Thickness(14, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center };
        AutomationProperties.SetName(this, title);
    }

    protected override AutomationPeer OnCreateAutomationPeer() => new Peer(this);

    sealed class Peer : FrameworkElementAutomationPeer
    {
        public Peer(FrameworkElement owner) : base(owner) { }
        protected override AutomationControlType GetAutomationControlTypeCore() => AutomationControlType.Button;
        protected override string GetClassNameCore() => "DragCard";
        protected override List<AutomationPeer>? GetChildrenCore() => null;
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonDown(e);
        _down = e.GetPosition(this);
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        if (_down is not { } from || e.LeftButton != MouseButtonState.Pressed) return;
        var p = e.GetPosition(this);
        if (Math.Abs(p.X - from.X) + Math.Abs(p.Y - from.Y) <= 3) return;
        _down = null;
        DragDrop.DoDragDrop(this, new DataObject(DataFormats.UnicodeText, _word), DragDropEffects.Copy);
    }

    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e)
    {
        base.OnMouseLeftButtonUp(e);
        _down = null;
    }
}

sealed class DragPadWindow : Window
{
    public DragPadWindow(State state, double left, double top)
    {
        Title = "Captain drag pad";
        ShowActivated = false;
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = left;
        Top = top;
        SizeToContent = SizeToContent.WidthAndHeight;
        ResizeMode = ResizeMode.CanMinimize;
        var root = new Canvas { Width = 400, Height = 250, Background = new SolidColorBrush(Color.FromRgb(243, 243, 243)) };
        void Put(UIElement e, double x, double y)
        {
            Canvas.SetLeft(e, x);
            Canvas.SetTop(e, y);
            root.Children.Add(e);
        }
        Put(new TextBlock { Text = "Level", FontSize = 13 }, 16, 20);
        var slider = new Slider { Width = 300, Height = 26, Minimum = 0, Maximum = 100, Value = 0 };
        AutomationProperties.SetName(slider, "Level");
        slider.ValueChanged += (_, _) => state.Set("level", (int)Math.Round(slider.Value));
        // A press anywhere on it puts the knob there, and the knob goes on with the pointer while the button is held
        // (as a Mac slider does).
        double ValueAt(MouseEventArgs e)
        {
            var x = e.GetPosition(slider).X;
            return Math.Clamp((x - 5.5) / (slider.ActualWidth - 11) * 100, 0, 100);
        }
        slider.PreviewMouseLeftButtonDown += (_, e) =>
        {
            slider.Value = ValueAt(e);
            slider.CaptureMouse();
            e.Handled = true;
        };
        slider.PreviewMouseMove += (_, e) =>
        {
            if (slider.IsMouseCaptured && e.LeftButton == MouseButtonState.Pressed) slider.Value = ValueAt(e);
        };
        slider.PreviewMouseLeftButtonUp += (_, e) =>
        {
            if (!slider.IsMouseCaptured) return;
            slider.ReleaseMouseCapture();
            e.Handled = true;
        };
        Put(slider, 70, 18);
        Put(new DragCard("card-a", "Card A"), 20, 80);
        var names = new[] { "Inbox", "Done", "Delete forever" };
        for (var i = 0; i < names.Length; i++)
        {
            var name = names[i];
            var files = name != "Inbox";
            var zone = new Button { Content = name, Width = 118, Height = 64, AllowDrop = true };
            void Over(object _, DragEventArgs e)
            {
                e.Effects = files && e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy
                    : e.Data.GetDataPresent(DataFormats.UnicodeText) && !e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy
                    : DragDropEffects.None;
                e.Handled = true;
            }
            zone.DragEnter += Over;
            zone.DragOver += Over;
            zone.Drop += (_, e) =>
            {
                if (e.Data.GetData(DataFormats.FileDrop) is string[] paths && paths.Length > 0)
                {
                    if (!files) return;
                    state.Set("droppedFile", name + ":" + string.Join(",", paths.Select(System.IO.Path.GetFileName)));
                    state.Bump("fileDrops");
                    e.Effects = DragDropEffects.Copy;
                }
                else if (e.Data.GetData(DataFormats.UnicodeText) is string word)
                {
                    state.Set("dropped", word + ">" + name);
                    state.Bump("drops");
                    e.Effects = DragDropEffects.Copy;
                }
                e.Handled = true;
            };
            Put(zone, 16 + i * 126, 166);
        }
        Content = root;
    }
}
