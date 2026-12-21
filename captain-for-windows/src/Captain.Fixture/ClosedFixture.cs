// The closed fixture: an app that doesn't share its text. Its words are drawn, not controls, so UI Automation sees
// an empty window; one line is shown selected, and Ctrl+C copies that line as such an app would. The ask has to read
// it off the screen (OCR) and copy the selection. Writes down each copy.

using System.Globalization;
using System.Windows;
using System.Windows.Automation.Peers;
using System.Windows.Input;
using System.Windows.Media;

namespace Captain.Fixture;

sealed class ClosedFixture : Window
{
    public const string Selected = "Payment is due within 45 days of delivery.";

    public static readonly string[] Lines =
    {
        "Supplier contract, draft 3",
        "",
        "The penalty clause applies after 30 days.",
        Selected,
        "Either side may end it with a month's notice.",
    };

    public ClosedFixture(State state, int x, int y)
    {
        Title = "Captain fixture (closed)";
        ShowActivated = false;
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = x;
        Top = y;
        Width = 620;
        Height = 300;
        Background = Brushes.White;
        Content = new Drawn();
        state.Set("copies", 0);
        KeyDown += (_, e) =>
        {
            if (e.Key != Key.C || (Keyboard.Modifiers & ModifierKeys.Control) == 0) return;
            Clipboard.SetText(Selected);
            state.Bump("copies");
            e.Handled = true;
        };
    }

    /// The words, drawn; no automation peer, so nothing of them reaches UI Automation.
    sealed class Drawn : FrameworkElement
    {
        protected override AutomationPeer? OnCreateAutomationPeer() => null;

        protected override void OnRender(DrawingContext dc)
        {
            var face = new Typeface("Segoe UI");
            var dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
            double top = 24;
            foreach (var line in Lines)
            {
                var text = new FormattedText(line, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, face, 20,
                    line == Selected ? Brushes.White : Brushes.Black, dpi);
                if (line == Selected)
                    dc.DrawRectangle(new SolidColorBrush(Color.FromRgb(0x1F, 0x5F, 0xD1)), null, new Rect(20, top - 2, text.Width + 8, text.Height + 4));
                dc.DrawText(text, new Point(24, top));
                top += 36;
            }
        }
    }
}
