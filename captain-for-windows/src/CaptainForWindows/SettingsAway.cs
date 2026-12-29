// Settings › Away mode: the Mac's page under "Agents on this Mac", in the PC's words (Away.cs, hands plan H7b).
// Off until the person turns it on here; it turns itself off after the time they chose, and goes off with "Agents can
// use this PC". Flight Deck can turn it off, never on.

using System.Windows;
using System.Windows.Controls;

namespace CaptainForWindows;

sealed partial class SettingsWindow
{
    static readonly (double Hours, string Label)[] AwayLengths =
    {
        (1, "1 hour"), (4, "4 hours"), (8, "8 hours"), (24, "24 hours"), (0, "Until I turn it off"),
    };

    /// When away mode goes off by itself, in the person's own words for a time.
    static string AwayEnd(DateTime until) => until.ToLocalTime().ToString("t");

    FrameworkElement AwayPage(HandsParts h)
    {
        var s = h.Store;
        var link = h.Link;
        var filling = false;
        var on = HandsCheck("Away mode",
            "On: a task you send from your phone, or one on a schedule, can use this PC, and its questions also go to your phone.",
            s.Away, v => { if (!filling) s.SetAway(v); });
        var lengthLabel = Theme.T("Stays on for", S - 1, Theme.Sub);
        lengthLabel.Margin = new Thickness(26, 10, 0, 2);
        var length = Choice(AwayLengths.Select(x => (x.Hours, x.Label)), AwayLengths.Any(x => x.Hours == s.AwayHours) ? s.AwayHours : 8, v => s.AwayHours = v);
        length.Margin = new Thickness(26, 0, 0, 0);
        var awake = HandsCheck("Keep the display on while it is on",
            "A locked PC can't be worked. This keeps the display on and the PC from sleeping, so it doesn't lock when the display would go off, and leaves it open to anyone who walks up to it. A screen saver that asks for your sign-in still locks it.",
            s.AwayKeepAwake, v => { if (!filling) s.AwayKeepAwake = v; });
        var until = Theme.T("", S - 1, Theme.Sub);
        until.Margin = new Thickness(26, 8, 0, 0);
        var old = Theme.T("Your Flight Deck is older and doesn't know away mode yet: until it is updated, questions stay on this PC.", S - 1, Theme.Warn);
        old.Margin = new Thickness(0, 8, 0, 0);
        void Fit()
        {
            filling = true;
            on.IsChecked = s.Away;
            awake.IsChecked = s.AwayKeepAwake;
            filling = false;
            on.IsEnabled = awake.IsEnabled = s.On;
            length.IsEnabled = s.On && !s.Away;
            until.Text = !s.Away ? "" : s.AwayUntil is { } u && u < DateTime.MaxValue ? $"On until {AwayEnd(u)}." : "On until you turn it off.";
            until.Visibility = until.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
            old.Visibility = link.Connected && !link.DeckAway ? Visibility.Visible : Visibility.Collapsed;
        }
        void Later() => Dispatcher.BeginInvoke(Fit);
        void LaterOn(bool _) => Later();
        s.AwayChanged += Later;
        s.OnChanged += LaterOn;
        link.Changed += Later;
        Closed += (_, _) =>
        {
            s.AwayChanged -= Later;
            s.OnChanged -= LaterOn;
            link.Changed -= Later;
        };
        Fit();
        return new StackPanel
        {
            Children =
            {
                HandsOffNote(h),
                on, lengthLabel, length, until, awake, old,
                Head("How this works"),
                Note("Off: a task you send from your phone, or one that runs on a schedule, doesn't touch this PC, and questions are asked only here. On: such a task can use this PC, and each question also goes to your phone through Flight Deck. From there you can say “Only now” or “Not now” for an app, and “Allow this once” or “Don't” for something that can't be taken back, and allow either for the next 30 minutes or always. “Never” is still said here. The first answer counts, here or there; an answer that comes late is kept for ten minutes and used once, by the same step on the same window. Apps that run commands, and files that run when opened, are never used for a task that didn't start at the PC, and their questions never leave it. It can only be turned on here, and turns itself off after the time you chose; Flight Deck can turn it off."),
            },
        };
    }
}
