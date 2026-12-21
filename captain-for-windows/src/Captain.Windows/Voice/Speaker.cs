// The voice (the Mac's Speaker, hands plan H7d): one line at a time; a new line takes the place of the one being said.
// The sound comes from the person's Flight Deck (its Soniox voice, with the key the deck keeps: this app holds none),
// played while it is still being made and, where the deck has no voice or doesn't answer in time, from Windows' own
// voice. Esc stops it; so does the person speaking (the app listens over it, BargeIn tells whose words are whose).
// Nothing is said on a locked PC, nor into the person's microphone. Used on the UI thread.

using System.Globalization;
using Captain.Core;
using Captain.Core.Voice;
using Captain.Windows.Hands;
using Microsoft.Win32;
using Windows.Media.SpeechSynthesis;

namespace Captain.Windows.Voice;

public sealed class Speaker
{
    /// What a line is: what the agent is doing, how a run ended, a question waiting on the PC, or the sample in Settings.
    public enum Kind { Step, Status, Question, Sample }

    public sealed record Said(string Line, string Through, SpeakEnd End);

    /// The line being said (or fetched), null when quiet.
    public string? Line { get; private set; }
    /// Whose voice says the last line: "deck" or "pc".
    public string Through { get; private set; } = "";
    /// Why the last line wasn't said.
    public string? Problem { get; private set; }
    public event Action? Changed;

    /// The deck's voice: the line, its language and a token that lets the deck go → sound. null: no deck to ask.
    public Func<string, string?, CancellationToken, Task<LineSound>>? Fetch;
    public Func<bool> UseDeck = () => true;
    /// Is a question waiting on the PC said aloud right now?
    public Func<bool> SpeaksQuestions = () => false;
    /// The microphone is on for the person: Captain doesn't talk into what they are saying.
    public Func<bool> MicOn = () => false;
    /// The sound has begun (the line, and what it is).
    public Action<string, Kind>? OnStart;
    public Action<string, SpeakEnd>? OnEnd;
    /// Nothing is said aloud on a locked PC: whoever is in the room isn't who asked.
    public Func<bool> Locked = Hands.Lock.IsLocked;
    /// 0 in the self-test: everything runs, nothing is heard.
    public float Volume = 1;
    /// The deck's voice has this long to begin before the PC's own speaks.
    public double DeckWait = 6;
    /// What the agent is doing isn't said any more: the person stopped the voice during this run.
    public bool Hushed { get; private set; }
    /// False in the self-test: an Esc pressed at the PC meanwhile is not part of it.
    public bool WatchesEsc = true;
    /// A line whose sound never reports its end is ended this long after it should have (the self-test shortens it).
    public double Slack = 4;

    /// What was said and how it ended (the self-test reads it).
    public readonly List<Said> SaidLines = new();

    int _turn;
    CancellationTokenSource? _job, _late, _watchdog;
    StreamPlayer? _stream, _here;
    FilePlayer? _file;
    string? _next;          // what the agent did meanwhile: said after this line
    string? _asking;
    Kind _kind = Kind.Status;
    EscWatch? _keys;
    DateTime? _lastHeard;

    public bool Speaking => Line != null;

    /// The PC was locked mid-line: the rest isn't for whoever is left in the room (the app's own voice only).
    public void FollowLock()
    {
        var ui = SynchronizationContext.Current;
        SystemEvents.SessionSwitch += (_, e) =>
        {
            if (e.Reason != SessionSwitchReason.SessionLock) return;
            if (ui == null) Stop();
            else ui.Post(_ => Stop(), null);
        };
    }

    void Tell() => Changed?.Invoke();

    public void Say(string text, Kind kind = Kind.Status, string? language = null)
    {
        var t = text.Trim();
        if (t.Length == 0 || Locked() || MicOn()) return;
        Stop(SpeakEnd.Replaced);
        _next = null;
        _kind = kind;
        var mine = ++_turn;
        Line = t;
        Through = "";
        Problem = null;
        WatchKeys();
        Tell();
        var lang = language ?? SpokenLine.Language(t);
        if (!UseDeck() || Fetch == null)
        {
            SpeakHere(t, lang, mine);
            return;
        }
        // Is it still this line, and has nothing of it been heard?
        bool Silent() => _turn == mine && Line != null && Through.Length == 0;
        _late = Later(DeckWait, () =>
        {
            if (!Silent()) return;
            LetGo();
            SpeakHere(t, lang, mine);
        });
        var job = _job = new CancellationTokenSource();
        _ = FromDeck(t, lang, mine, job.Token, Silent);
    }

    async Task FromDeck(string t, string? lang, int mine, CancellationToken stop, Func<bool> silent)
    {
        try
        {
            var sound = await Fetch!(t, lang, stop);
            if (!silent()) return;
            switch (sound)
            {
                case LineSound.File f:
                    if (await PlayFile(f.Data, mine)) return;
                    break;
                case LineSound.Pieces p:
                    await PlayPieces(p.Rate, p.Sound, mine, stop);
                    break;
            }
        }
        catch { }
        // Nothing playable came: this PC's own voice says it.
        if (!silent()) return;
        LetGo();
        SpeakHere(t, lang, mine);
    }

    // ── What the agent is doing ──

    /// A run begins: what the agent does is said again (the person may have quieted the last one).
    public void NewRun()
    {
        Stop(SpeakEnd.Replaced);
        Hushed = false;
    }

    /// What the agent says it is doing. It never cuts in: while a line is being said, only the newest of these waits
    /// for its end. One that has been overtaken by the next is not worth hearing.
    public void Step(string text)
    {
        if (Hushed || SpokenLine.Step(text) is not { } t || t == Line) return;
        if (Speaking) _next = t;
        else Say(t, Kind.Step);
    }

    /// The person stopped the voice: also what the agent is doing from here on, until the next run.
    public void Hush(SpeakEnd why = SpeakEnd.Closed)
    {
        Hushed = true;
        Stop(why);
    }

    /// The question now on the PC (its title), when questions are said.
    public void Question(string title)
    {
        if (!SpeaksQuestions()) return;
        var q = SpokenLine.Question(title);
        _asking = q;
        Say(q, Kind.Question);
    }

    /// The question was answered or taken back: its line needn't be finished.
    public void QuestionOver()
    {
        if (_asking is { } q && Line == q) Stop();
        _asking = null;
    }

    public void Stop(SpeakEnd why = SpeakEnd.Closed)
    {
        if (Line is not { } was) return;
        _turn++;
        _next = null;
        LetGo();
        _here?.Stop();
        _here = null;
        Finish(was, why);
    }

    /// Stop the deck's sound: what is playing and what is still on its way.
    void LetGo()
    {
        _late?.Cancel();
        _late = null;
        _job?.Cancel();
        _job = null;
        _stream?.Stop();
        _stream = null;
        _file?.Stop();
        _file = null;
    }

    /// The sound should be over in *seconds*: if nothing says so by then (and a little), the line is ended.
    void Arm(double seconds, int mine)
    {
        _watchdog?.Cancel();
        _watchdog = Later(Math.Max(0.2, seconds + Slack), () =>
        {
            if (_turn == mine && Line != null) Stop(SpeakEnd.Failed);
        });
    }

    /// How much longer its sound may hang in the room, through speakers.
    public double DyingAway => _lastHeard is { } t ? Math.Max(0, 0.35 - (DateTime.UtcNow - t).TotalSeconds) : 0;

    void Finish(string was, SpeakEnd why)
    {
        if (Through.Length > 0) _lastHeard = DateTime.UtcNow;
        _watchdog?.Cancel();
        _watchdog = null;
        Line = null;
        UnwatchKeys();
        SaidLines.Add(new Said(was, Through, why));
        if (SaidLines.Count > 200) SaidLines.RemoveRange(0, 100);
        Tell();
        OnEnd?.Invoke(was, why);
        // What the agent did while this was said.
        if (Line == null && _next is { } n && !Hushed)
        {
            _next = null;
            Say(n, Kind.Step);
        }
    }

    /// The first sound is out: from here on it is this voice's line.
    void Begun(string through, double seconds, int mine)
    {
        if (Through.Length == 0)
        {
            _late?.Cancel();
            _late = null;
            Through = through;
            Tell();
            if (Line is { } l) OnStart?.Invoke(l, _kind);
        }
        Arm(seconds, mine);
    }

    // ── The deck's voice ──

    /// The sound as it comes. Returns when all of it has come (it is then still being played).
    async Task PlayPieces(double rate, IAsyncEnumerable<byte[]> pieces, int mine, CancellationToken stop)
    {
        if (StreamPlayer.Make(rate, Volume) is not { } p) return;
        _stream = p;
        var whole = true;
        p.OnDone = () =>
        {
            if (_stream != p || Line is not { } was) return;
            _stream = null;
            Finish(was, whole ? SpeakEnd.Finished : SpeakEnd.Failed);
        };
        void Heard()
        {
            if (p.Started) Begun("deck", p.Left, mine);
        }
        try
        {
            await foreach (var piece in pieces.WithCancellation(stop))
            {
                if (_stream != p || _turn != mine) return;
                if (!p.Add(piece)) break;
                Heard();
            }
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { return; }
        catch
        {
            // It broke off: what came is played to its end.
            whole = false;
        }
        if (_stream != p || _turn != mine) return;
        if (p.Finish()) Heard();
    }

    /// A whole sound file. False when it isn't sound this PC can play.
    async Task<bool> PlayFile(byte[] data, int mine)
    {
        if (Pcm.ReadWav(data) is { } wav)
        {
            if (StreamPlayer.Make(wav.Rate, Volume, wav.Channels) is not { } p) return false;
            if (!p.Add(wav.Samples) || !p.Finish())
            {
                p.Stop();
                return false;
            }
            _stream = p;
            p.OnDone = () =>
            {
                if (_stream != p || Line is not { } was) return;
                _stream = null;
                Finish(was, SpeakEnd.Finished);
            };
            Begun("deck", wav.Seconds, mine);
            return true;
        }
        if (data.Length <= 64) return false;
        var f = await FilePlayer.Open(data, Volume);
        if (f == null) return false;
        if (_turn != mine || Line == null || Through.Length > 0)
        {
            f.Dispose();
            return true;
        }
        _file = f;
        f.OnEnd = ok =>
        {
            if (_file != f || Line is not { } was) return;
            _file = null;
            f.Dispose();
            Finish(was, ok ? SpeakEnd.Finished : SpeakEnd.Failed);
        };
        f.Play();
        Begun("deck", f.Seconds, mine);
        return true;
    }

    // ── This PC's voice ──

    /// Windows' own voice for a language ("hr"); null when it has none. No language: its usual voice.
    public static VoiceInformation? PcVoice(string? language)
    {
        try
        {
            if (string.IsNullOrEmpty(language)) return SpeechSynthesizer.DefaultVoice;
            var lang = language.ToLowerInvariant();
            bool Of(string tag) => tag.ToLowerInvariant() == lang || tag.ToLowerInvariant().StartsWith(lang + "-", StringComparison.Ordinal);
            var all = SpeechSynthesizer.AllVoices;
            // The person's own region of that language first, then the usual voice where it speaks it, else any.
            foreach (var mine in global::Windows.System.UserProfile.GlobalizationPreferences.Languages.Where(Of))
                if (all.FirstOrDefault(v => v.Language.Equals(mine, StringComparison.OrdinalIgnoreCase)) is { } v) return v;
            var usual = SpeechSynthesizer.DefaultVoice;
            if (usual != null && Of(usual.Language)) return usual;
            return all.FirstOrDefault(v => Of(v.Language));
        }
        catch { return null; }
    }

    static string LanguageName(string? language)
    {
        if (string.IsNullOrEmpty(language)) return "this language";
        try
        {
            var c = CultureInfo.GetCultureInfo(language);
            return c.EnglishName.StartsWith("Unknown", StringComparison.Ordinal) ? "this language" : c.EnglishName;
        }
        catch (CultureNotFoundException) { return "this language"; }
    }

    void SpeakHere(string text, string? language, int mine)
    {
        if (_turn != mine || Line is not { } was) return;
        if (PcVoice(language) is not { } voice)
        {
            Problem = $"This PC has no voice for {LanguageName(language)} — add one in Settings › Time & language › Speech.";
            Finish(was, SpeakEnd.Failed);
            return;
        }
        Through = "pc";
        Tell();
        _ = Here(text, voice, mine);
    }

    async Task Here(string text, VoiceInformation voice, int mine)
    {
        byte[] data;
        try
        {
            using var synth = new SpeechSynthesizer { Voice = voice };
            using var made = await synth.SynthesizeTextToStreamAsync(text);
            using var read = made.AsStreamForRead();
            using var copy = new MemoryStream();
            await read.CopyToAsync(copy);
            data = copy.ToArray();
        }
        catch (Exception e)
        {
            if (_turn != mine || Line is not { } line) return;
            Problem = "This PC's voice didn't speak: " + e.Message;
            Finish(line, SpeakEnd.Failed);
            return;
        }
        if (_turn != mine || Line is not { } was) return;
        if (Pcm.ReadWav(data) is not { } wav || StreamPlayer.Make(wav.Rate, Volume, wav.Channels) is not { } p
            || !p.Add(wav.Samples) || !p.Finish())
        {
            Problem = "This PC's voice didn't speak: its sound couldn't be played.";
            Finish(was, SpeakEnd.Failed);
            return;
        }
        _here = p;
        p.OnDone = () =>
        {
            if (_here != p || Line is not { } line) return;
            _here = null;
            Finish(line, SpeakEnd.Finished);
        };
        Arm(text.Length / 8.0 + 6, mine);
        OnStart?.Invoke(was, _kind);
    }

    // ── Esc ──

    void WatchKeys()
    {
        if (_keys != null || !WatchesEsc) return;
        _keys = new EscWatch(p => Key(p));
        _keys.Start();
    }

    void UnwatchKeys()
    {
        _keys?.Stop();
        _keys = null;
    }

    /// A key going down as the hook passes it (the self-test feeds its own): true when it stopped the voice.
    public bool Key(EscWatch.Press e)
    {
        if (!Speaking || e.Vk != EscWatch.VK_ESCAPE || e.Repeat || e.Ours) return false;
        Hush(SpeakEnd.Esc);
        return true;
    }

    /// *a* in *seconds* on this thread, unless cancelled first.
    static CancellationTokenSource Later(double seconds, Action a)
    {
        var cts = new CancellationTokenSource();
        _ = Run();
        return cts;

        async Task Run()
        {
            try { await Task.Delay(TimeSpan.FromSeconds(Math.Max(0, seconds)), cts.Token); }
            catch (OperationCanceledException) { return; }
            a();
        }
    }
}
