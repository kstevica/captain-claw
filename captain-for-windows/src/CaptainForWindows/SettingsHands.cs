// Settings › Hands: whether agents can use this PC, and how. The Mac's Hands settings, in the PC's words: the switch,
// the window coming to the front, apps that run commands, any app without asking, no asking before steps that can't
// be taken back (said twice), files passed to and from this PC and the folder for them, the answers kept, the agents
// stopped, and the record.

using System.Windows;
using System.Windows.Controls;
using Captain.Core.Hands;
using Captain.Windows.Hands;

namespace CaptainForWindows;

/// What Settings needs of the hands: the person's choices, and the link that serves the deck.
sealed record HandsParts(HandsStore Store, HandsLink Link);

sealed partial class SettingsWindow
{
    readonly StackPanel _handsLive = new();

    CheckBox HandsCheck(string text, string note, bool on, Action<bool> set)
    {
        var c = new CheckBox
        {
            IsChecked = on, Margin = new Thickness(0, 10, 0, 0), Foreground = Theme.Text,
            Content = new StackPanel { Children = { Theme.T(text, S), Theme.T(note, S - 1, Theme.Sub) } },
        };
        c.Checked += (_, _) => set(true);
        c.Unchecked += (_, _) => set(false);
        return c;
    }

    FrameworkElement HandsPage(HandsParts h)
    {
        var s = h.Store;
        var noAsk = HandsCheck("Don't ask before steps that can't be taken back",
            "Sending, deleting, paying, closing without saving: done without your yes, and written in the record below. Only for tasks you start at this PC.",
            s.NoAsk, _ => { });
        noAsk.Checked += (_, _) =>
        {
            if (s.NoAsk) return;
            var first = MessageBox.Show(this,
                "Agents will send messages, delete things and press buttons that can't be undone without asking you first.\n\nTurn off the question?",
                "Captain", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No);
            var second = first == MessageBoxResult.Yes && MessageBox.Show(this,
                "Are you sure? You'll only see what was done afterwards, in the record.",
                "Captain", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No) == MessageBoxResult.Yes;
            if (second) s.NoAsk = true;
            else noAsk.IsChecked = false;
        };
        noAsk.Unchecked += (_, _) => s.NoAsk = false;

        void Live() => Dispatcher.BeginInvoke(() => RenderHands(h));
        s.Changed += Live;
        s.StoppedChanged += _ => Live();
        h.Link.Changed += Live;
        Closed += (_, _) =>
        {
            s.Changed -= Live;
            h.Link.Changed -= Live;
        };
        RenderHands(h);

        return new StackPanel
        {
            Children =
            {
                HandsCheck("Agents can use this PC",
                    "Your agents in Flight Deck can read windows and work in apps here: app by app, as you allow. Esc twice, or Stop on the window's frame, stops them at once.",
                    s.On, v => s.On = v),
                HandsCheck("Bring the window an agent works in to the front",
                    "Keys and real clicks reach only the window in front. Off: such a step waits for you to bring the window forward.",
                    s.Front, v => s.Front = v),
                HandsCheck("Apps that run commands can be asked for",
                    "Terminals, PowerShell and scripting apps: asked for like any other app. Off: never an agent's.",
                    s.Terminals, v => s.Terminals = v),
                HandsCheck("Any app, without asking app by app",
                    "For tasks you start at this PC. Apps that run commands are still asked for, and a Never stays never.",
                    s.AnyApp, v => s.AnyApp = v),
                noAsk,
                HandsCheck("Agents can pass files to and from this PC",
                    "A file an agent hands over is saved in the folder below, marked as downloaded. A copy of a file from anywhere else is asked for; a longer yes is for one folder, and never for hidden files. Keys, sign-ins, AppData and Windows' own files never leave.",
                    s.Files, v => s.Files = v),
                FilesFolderRow(s),
                _handsLive,
            },
        };
    }

    /// The folder files are passed through, and a way to choose another.
    FrameworkElement FilesFolderRow(HandsStore s)
    {
        var shown = Theme.T(s.FilesPath, S - 1, Theme.Sub, wrap: false);
        var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(26, 4, 0, 0) };
        row.Children.Add(shown);
        row.Children.Add(Theme.Btn("Choose…", () =>
        {
            var pick = new Microsoft.Win32.OpenFolderDialog { Title = "The folder files are passed through", InitialDirectory = s.FilesPath };
            if (pick.ShowDialog(this) != true) return;
            if (FileRules.BadFolder(pick.FolderName, FileRules.Places.OfThisPc()) is { } why)
            {
                MessageBox.Show(this, why, "Captain", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            s.FilesFolder = pick.FolderName;
            shown.Text = s.FilesPath;
        }));
        row.Children.Add(Theme.Btn("The usual one", () =>
        {
            s.FilesFolder = "";
            shown.Text = s.FilesPath;
        }));
        return row;
    }

    void RenderHands(HandsParts h)
    {
        var s = h.Store;
        var live = _handsLive;
        live.Children.Clear();

        live.Children.Add(Head("Now"));
        live.Children.Add(Theme.T(h.Link.Words, S - 1, h.Link.Connected ? Theme.Good : Theme.Sub));
        if (s.Working is { } w)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 6, 0, 0) };
            row.Children.Add(Theme.T(w.Paused ? $"{s.Label(w.Agent)} is paused in {w.App}: you used the window.  " : $"{s.Label(w.Agent)} is working in {w.App}.  ",
                S, w.Paused ? Theme.Warn : Theme.Text, wrap: false));
            if (w.Paused) row.Children.Add(Theme.Btn("Go on", () => h.Link.GoOn(w.Agent)));
            row.Children.Add(Theme.Btn("Stop", () => s.Stop(w.Agent)));
            live.Children.Add(row);
        }

        var stopped = s.Stopped;
        if (stopped.Length > 0)
        {
            live.Children.Add(Head("Stopped"));
            foreach (var a in stopped)
            {
                var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 2, 0, 2) };
                row.Children.Add(Theme.T($"{s.Label(a)}  ", S, wrap: false));
                row.Children.Add(Theme.Btn("Let it work again", () => s.LetAgain(a)));
                live.Children.Add(row);
            }
        }

        live.Children.Add(Head("Your answers"));
        var answers = s.AllAnswers().OrderBy(x => s.Label(x.Agent)).ThenBy(x => x.Name).ToList();
        var longer = s.LastingNow().OrderBy(x => s.Label(x.Agent)).ThenBy(x => x.App).ToList();
        if (answers.Count == 0 && longer.Count == 0) live.Children.Add(Note("None kept. “Only now” answers last until the agent's task is over."));
        foreach (var (agent, app, name, answer) in answers)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 2, 0, 2) };
            row.Children.Add(Theme.T($"{s.Label(agent)} · {name} · {(answer == "always" ? "Always" : "Never")}  ", S, wrap: false));
            row.Children.Add(Theme.Btn("Forget", () => s.Set(agent, app, name, null)));
            live.Children.Add(row);
        }

        foreach (var y in longer)
        {
            var row = new StackPanel { Margin = new Thickness(0, 2, 0, 2) };
            var line = new StackPanel { Orientation = Orientation.Horizontal };
            line.Children.Add(Theme.T($"{s.Label(y.Agent)} · {y.App} · {(y.Until is { } until ? $"Until {HandsGate.Clock(until)}" : "Always")}  ", S, wrap: false));
            line.Children.Add(Theme.Btn("Forget", () => s.Forget(y)));
            row.Children.Add(line);
            row.Children.Add(Note(y.Words + "."));
            live.Children.Add(row);
        }

        live.Children.Add(Head("Record"));
        var log = s.Log;
        if (log.Count == 0) live.Children.Add(Note("Nothing yet. What agents do here, and what they were refused, is written here (never what they typed)."));
        foreach (var l in Enumerable.Reverse(log).Take(40))
        {
            var t = Theme.T($"{l.At:HH:mm:ss}  {s.Label(l.Agent)}{(l.App.Length > 0 ? " · " + l.App : "")} — {l.Words}", S - 1, l.Refused ? Theme.Warn : Theme.Sub);
            t.Margin = new Thickness(0, 1, 0, 1);
            live.Children.Add(t);
        }
    }
}
