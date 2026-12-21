// Settings › Voice (the Mac's VoiceTab, in the PC's words): saying a task, and hearing how it went. Captain listens
// through Flight Deck's Soniox connection; it has no speech recognition of its own (where the deck can't listen,
// Windows' own voice typing, Win+H, types into the task box). It speaks in the deck's voice, or Windows' own.

using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using Captain.Core;
using Captain.Core.Voice;

namespace CaptainForWindows;

sealed partial class SettingsWindow
{
    /// The languages offered as a hint for what the person says (Soniox understands others too).
    static readonly string[] Spoken =
    {
        "en-US", "en-GB", "hr-HR", "sr-Latn-RS", "bs-Latn-BA", "sl-SI", "de-DE", "fr-FR", "it-IT", "es-ES", "pt-PT", "pt-BR",
        "nl-NL", "pl-PL", "cs-CZ", "sk-SK", "hu-HU", "ro-RO", "sv-SE", "da-DK", "nb-NO", "fi-FI", "el-GR", "tr-TR", "ru-RU", "uk-UA",
        "ja-JP", "zh-CN", "ko-KR",
    };

    FrameworkElement VoicePage()
    {
        var p = _b.Prefs;
        var sp = _b.Speaker;
        VoiceInfo? info = null;

        Label Caption(string text)
        {
            var l = new Label { Content = text, Padding = new Thickness(0), Margin = new Thickness(0, 12, 0, 2), Foreground = Theme.Sub, FontSize = S - 1 };
            return l;
        }

        // ── Saying the task ──
        var mic = Choice(VoiceMode.All.Select(m => (m.Id, m.Label)), p.VoiceMode, v => { p.VoiceMode = v; _b.SavePrefs(); });
        var send = Check("Send when I stop talking", "Otherwise your words wait in the task box for you to send.", p.VoiceAutoSend, v => p.VoiceAutoSend = v);
        var own = CultureInfo.CurrentUICulture;
        var languages = new List<(string, string)> { ("", $"This PC's ({own.EnglishName})") };
        languages.AddRange(Spoken.Select(id => (id, CultureInfo.GetCultureInfo(id).EnglishName)));
        if (p.VoiceLocale.Length > 0 && !Spoken.Contains(p.VoiceLocale)) languages.Add((p.VoiceLocale, p.VoiceLocale));
        var language = Choice(languages, p.VoiceLocale, v => { p.VoiceLocale = v; _b.SavePrefs(); });
        var earNote = Note("");

        // ── Hearing how it went ──
        var speak = Choice(SpeakMode.All.Select(m => (m.Id, m.Label)), p.SpeakMode, v => { p.SpeakMode = v; _b.SavePrefs(); });
        var steps = Check("Also say what the agent is doing", "Its short notes while it works, not only how it ended.", p.SpeakSteps, v => p.SpeakSteps = v);
        var with = Choice(SpeakWith.All.Select(m => (m.Id, m.Label)), p.SpeakWith, v => { p.SpeakWith = v; _b.SavePrefs(); });
        var voicesLabel = Caption("Flight Deck's voice");
        var voices = new ComboBox { MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left };
        voices.SelectionChanged += (_, _) =>
        {
            if (voices.SelectedItem is ComboBoxItem { Tag: string v } && v != p.SpeakVoice) { p.SpeakVoice = v; _b.SavePrefs(); }
        };
        var interrupt = Check("Stop talking when I speak", "With headphones on. Through speakers Captain would hear itself, so there it stays off.",
            p.SpeakInterrupt, v => p.SpeakInterrupt = v);
        var who = Theme.T("", S - 1, Theme.Sub, wrap: false);
        who.Margin = new Thickness(10, 0, 0, 0);
        who.VerticalAlignment = VerticalAlignment.Center;
        var tryIt = Theme.Btn("Try it", () =>
        {
            if (sp.Speaking) sp.Stop();
            else sp.Say("This is how Captain sounds when a task is done.", Captain.Windows.Voice.Speaker.Kind.Sample);
        });
        var problem = Theme.T("", S - 1, Theme.Warn);
        problem.Margin = new Thickness(0, 6, 0, 0);
        var deckNote = Note("");

        void Fit()
        {
            send.IsEnabled = language.IsEnabled = p.VoiceMode != VoiceMode.Off;
            var speaks = p.SpeakMode != SpeakMode.Never;
            steps.IsEnabled = with.IsEnabled = voices.IsEnabled = speaks;
            interrupt.IsEnabled = speaks && p.VoiceMode != VoiceMode.Off;
            var deckVoices = p.SpeakWith == SpeakWith.Deck && info is { connected: true };
            voicesLabel.Visibility = voices.Visibility = deckVoices ? Visibility.Visible : Visibility.Collapsed;
            earNote.Text = "What you say goes to Soniox through your Flight Deck, with its Soniox connection, while you speak; the language is a hint, others are understood too. "
                + (!_b.Connected ? "Connect Captain to Flight Deck first: until then it can't listen. "
                    : info == null ? ""
                    : info.listens != true ? "Your Flight Deck needs an update before it can listen. "
                    : !info.connected ? "Your Flight Deck has no Soniox connection (Connections → Soniox), so it can't listen yet. " : "")
                + "Captain has no speech recognition of its own: where Flight Deck can't listen, Windows' own voice typing works in the task box (press Win+H).";
            deckNote.Text = "One short sentence when a task ends or waits for you, two at most; the whole answer stays in Captain's window. Esc stops the voice. "
                + (p.SpeakWith != SpeakWith.Deck ? "Windows' own voice makes the sound; nothing leaves the PC for it."
                    : info == null ? "Flight Deck's voice needs Soniox connected there; without it Windows' own voice speaks."
                    : info.connected ? "Flight Deck makes the sound with your Soniox connection: the line that is spoken goes to Soniox."
                    : "Your Flight Deck has no Soniox connection (Connections → Soniox), so Windows' own voice speaks.");
            tryIt.Content = sp.Speaking ? "Stop" : "Try it";
            who.Text = sp.Speaking && sp.Through.Length == 0 ? "…" : sp.Through == "deck" ? "Flight Deck's voice" : sp.Through == "pc" ? "This PC's voice" : "";
            problem.Text = sp.Problem ?? "";
            problem.Visibility = problem.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        async void Load()
        {
            if (!_b.Connected) return;
            try { info = await _b.Deck.VoiceInfoAsync(); }
            catch { return; }
            voices.Items.Clear();
            var usual = new ComboBoxItem { Content = $"The usual one ({info.voice})", Tag = "" };
            voices.Items.Add(usual);
            voices.SelectedItem = usual;
            foreach (var v in info.voices)
            {
                var it = new ComboBoxItem { Content = v, Tag = v };
                voices.Items.Add(it);
                if (v == p.SpeakVoice) voices.SelectedItem = it;
            }
            Fit();
        }

        foreach (var c in new[] { mic, speak, with }) c.SelectionChanged += (_, _) => Fit();
        void Changed() => Dispatcher.BeginInvoke(Fit);
        sp.Changed += Changed;
        Closed += (_, _) => sp.Changed -= Changed;
        Fit();
        Load();

        return new StackPanel
        {
            Children =
            {
                Head("Say the task"),
                Caption("Listen"), mic, send, Caption("Language"), language, earNote,
                Note("Hold the key until the ring is full, then talk: let go right away, or keep holding while you talk. Or click the mic in Captain's window. Your words go into the task box as you speak; a pause ends it, and so does letting go after you said something. With “Send when I stop talking”, that also sends it. Say “stop” while an agent works and it stops."),
                Head("Hear how it went"),
                Caption("Speak"), speak, steps, Caption("Voice"), with, voicesLabel, voices, interrupt,
                new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 12, 0, 0), Children = { tryIt, who } },
                problem, deckNote,
                Note("With “Also say what the agent is doing”, you hear its short notes while it works. Esc stops the voice, for the rest of that task's notes too. With “Stop talking when I speak” and headphones on, the microphone listens while Captain tells how a task ended (when your language is the answer's), and what you say then is put in the message box for you to send; through speakers it would hear Captain itself, so there it stays off: hold the key or click the mic to speak up. A question on the PC is answered with a click, never by voice. Nothing is said while the PC is locked."),
            },
        };
    }
}
