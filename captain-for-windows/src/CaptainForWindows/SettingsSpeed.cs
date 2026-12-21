// Settings › Turbo and Settings › Live view: the Mac's two pages under "Agents on this Mac", in the PC's words.
// Turbo: a short request is done the quick way by Flight Deck (mac_turbo.py); the switch travels with each request.
// Live view: pictures of the window an agent is working go to the deck while it works (LiveView.cs).

using System.Windows;
using System.Windows.Controls;
using Captain.Core;

namespace CaptainForWindows;

sealed partial class SettingsWindow
{
    /// Said at the top of a page whose switches do nothing while agents can't use this PC.
    FrameworkElement HandsOffNote(HandsParts h)
    {
        var row = new DockPanel { Margin = new Thickness(0, 4, 0, 8) };
        var open = Theme.Btn("Open Hands", () => Show("hands"));
        DockPanel.SetDock(open, Dock.Right);
        row.Children.Add(open);
        row.Children.Add(Theme.T("Agents can't use this PC now, so nothing on this page does anything yet.", S - 1, Theme.Warn));
        void Seen() => row.Visibility = h.Store.On ? Visibility.Collapsed : Visibility.Visible;
        void Live(bool _) => Dispatcher.BeginInvoke(Seen);
        h.Store.OnChanged += Live;
        Closed += (_, _) => h.Store.OnChanged -= Live;
        Seen();
        return row;
    }

    // ── Turbo ──

    FrameworkElement TurboPage(HandsParts h)
    {
        var p = _b.Prefs;
        var jev = Check("Check progress with Jev",
            "Jev says whether the request is done and on track. Needs a Jev key in your Flight Deck; without one your agent's model checks.",
            p.TurboJev, v => p.TurboJev = v);
        var picturesLabel = Theme.T("Pictures for Jev", S - 1, Theme.Sub);
        picturesLabel.Margin = new Thickness(0, 12, 0, 2);
        var pictures = Choice(Prefs.TurboPictureWays.Select(w => (w.Id, w.Label)), p.TurboPictures, v => { p.TurboPictures = v; _b.SavePrefs(); });
        var warn = Theme.T("", S - 1, Theme.Warn);
        warn.Margin = new Thickness(0, 6, 0, 0);
        void Fit()
        {
            jev.IsEnabled = p.Turbo;
            pictures.IsEnabled = p.Turbo && p.TurboJev;
            warn.Text = p.TurboPictures switch
            {
                "send" => "After the steps, a picture of the window they were done in goes to Jev (TypeSafe's service, outside your Flight Deck) with the check. A picture shows everything in the window, also what you didn't ask about. Jev's reading of pictures is still a preview.",
                "describe" => "After the steps, your agent's model looks at a picture of the window and Jev gets its description, never the picture. A few seconds slower. The agent needs a model that sees pictures.",
                _ => "",
            };
            warn.Visibility = p.Turbo && p.TurboJev && warn.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }
        var on = Check("Do short requests the quick way",
            "What you ask in a few words (“click Sheet3”, “fill this in and save”) is done in seconds. Anything bigger goes to the agent as before.",
            p.Turbo, v => p.Turbo = v);
        foreach (var c in new[] { on, jev })
        {
            c.Checked += (_, _) => Fit();
            c.Unchecked += (_, _) => Fit();
        }
        pictures.SelectionChanged += (_, _) => Fit();
        Fit();
        return new StackPanel
        {
            Children =
            {
                HandsOffNote(h),
                on, jev, picturesLabel, pictures, warn,
                Head("How this works"),
                Note("Your agent's model plans the steps from the window alone, without its long conversation, and its closing sentence is checked against what really ran. Anything bigger (writing, files, the web, a judgement) goes to the agent as before, and so does everything while your privacy gate is on. The questions this PC asks you stay the same, and Esc twice still stops it. Jev is told your request and what the steps answered, and says whether it is done and on track; it needs a Jev key in your Flight Deck. Without one, your agent's model does that check."),
            },
        };
    }

    // ── Live view ──

    FrameworkElement LiveViewPage(HandsParts h)
    {
        var p = _b.Prefs;
        var link = h.Link;
        var paceLabel = Theme.T("A picture", S - 1, Theme.Sub);
        paceLabel.Margin = new Thickness(0, 12, 0, 2);
        var pace = Choice(LiveFrames.Paces.Select(x => (x, LiveFrames.PaceLabel(x))), p.LiveEvery, v => { p.LiveEvery = v; _b.SavePrefs(); });
        var keepLabel = Theme.T("The agent goes by the last", S - 1, Theme.Sub);
        keepLabel.Margin = new Thickness(0, 12, 0, 2);
        var keep = Choice(LiveFrames.Keeps.Select(x => (x, $"{x} pictures")), p.LiveKeep, v => { p.LiveKeep = v; _b.SavePrefs(); });
        var now = Theme.T("", S - 1, Theme.Sub);
        now.Margin = new Thickness(0, 10, 0, 0);
        void Fit()
        {
            pace.IsEnabled = keep.IsEnabled = p.LiveView;
            var words = link.Live.Words;
            now.Text = !p.LiveView || !h.Store.On ? ""
                : !link.DeckLive && link.Connected ? "Your Flight Deck doesn't take a live view yet: it needs an update."
                : words.Length == 0 ? "Nothing is going out now: pictures go only while an agent is working a window here." : words;
            now.Foreground = words.StartsWith("Sending", StringComparison.Ordinal) ? Theme.Warn : Theme.Sub;
            now.Visibility = now.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }
        var on = Check("Send pictures of the window an agent is working",
            "For windows that don't wait, like a game. The agent chooses its next move from descriptions of the last few pictures.",
            p.LiveView, v => p.LiveView = v);
        on.Checked += (_, _) => Fit();
        on.Unchecked += (_, _) => Fit();
        void Later(string _) => Dispatcher.BeginInvoke(Fit);
        void Changed() => Dispatcher.BeginInvoke(Fit);
        link.Live.Said += Later;
        link.Changed += Changed;
        Closed += (_, _) =>
        {
            link.Live.Said -= Later;
            link.Changed -= Changed;
        };
        Fit();
        return new StackPanel
        {
            Children =
            {
                HandsOffNote(h),
                on, paceLabel, pace, keepLabel, keep, now,
                Head("How this works, and what it costs"),
                Note("While an agent's run is working a window here, a picture of that window goes to your Flight Deck every so often. Your agent's model describes each one, apart from the agent's turn, and the agent chooses its next move from the last few descriptions instead of asking for a picture and waiting. Every picture is a call to the agent's model, so a faster pace costs more; a picture in which nothing changed costs nothing. Only the window being worked is pictured, never while you use it yourself, and no picture is kept. Needs a model that sees pictures; off while your privacy gate is on."),
            },
        };
    }
}
