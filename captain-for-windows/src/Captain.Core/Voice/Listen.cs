// The task, spoken (the Mac's Voice.swift): the microphone, and the Flight Deck turning its sound into text (Ear.cs).
// The words go into the task box as they come; a pause after speaking ends it. Used on the UI thread: what the ear and
// the microphone report comes back there.

namespace Captain.Core.Voice;

public sealed class Listen
{
    public bool Listening { get; private set; }
    public float Level { get; private set; }
    public string Text { get; private set; } = "";
    public string? Problem { get; private set; }

    /// Something above changed.
    public event Action? Changed;
    /// The words when listening ended; *bySilence* when a pause ended it.
    public Action<string, bool>? OnFinish;
    public double SilenceSeconds = 1.8;

    bool _hold;
    /// Captain itself is speaking: a pause ends nothing until it is done (the pause counts from then).
    public bool Hold
    {
        get => _hold;
        set
        {
            var was = _hold;
            _hold = value;
            if (!was || value) return;
            _started = DateTime.UtcNow;
            _lastChange = DateTime.UtcNow;
        }
    }

    /// Listening broke off: the words may not be all that was said (they are never sent by themselves).
    public bool BrokeOff { get; private set; }

    // What the self-test puts something of its own in place of.
    public IMic Mic;
    public Func<DeckEar.Deck, IEar?> MakeEar = d => DeckEar.Make(d);
    /// How long the last words may take.
    public double Tail = 5;

    public const string VoiceTyping = "Windows' own voice typing works in the task box too: press Win+H.";

    SynchronizationContext? _ui;
    Sound? _sound;
    DateTime _started = DateTime.UtcNow, _lastChange = DateTime.UtcNow;
    bool _finishing, _endedBySilence, _discard;
    /// One number per listening session: what a finished session left to run later can't end the next one.
    int _session;
    int _waits;

    public Listen(IMic mic) => Mic = mic;

    /// Listening, or still collecting the last words.
    public bool Busy => Listening || _finishing;

    void Tell() => Changed?.Invoke();

    /// *deck*: where the sound goes (null: Captain isn't connected, and can't listen). *skip*: the first seconds aren't
    /// used (Captain was talking until now).
    public void Start(DeckEar.Deck? deck, double skip = 0)
    {
        if (Listening || _finishing) return;
        _ui = SynchronizationContext.Current;
        Problem = null;
        _session++;
        var mine = _session;
        Text = "";
        _endedBySilence = false;
        BrokeOff = false;
        if (deck == null)
        {
            Problem = "Captain listens through Flight Deck: connect it in Settings first. " + VoiceTyping;
            Tell();
            return;
        }
        var ear = MakeEar(deck);
        if (ear == null)
        {
            Problem = "Flight Deck's address can't be listened through. " + VoiceTyping;
            Tell();
            return;
        }
        var sound = new Sound(ear, skip);
        _sound = sound;
        ear.OnHeard = h => Heard(h, mine);
        try
        {
            Mic.Open(raw =>
            {
                sound.Add(raw);
                var lvl = Pcm.Level(raw);
                Post(() =>
                {
                    if (mine != _session || !Listening) return;
                    Level = Level * 0.6f + lvl * 0.4f;
                    Tell();
                });
            });
        }
        catch (Exception e)
        {
            sound.Cancel();
            _sound = null;
            Problem = e.Message;
            Tell();
            return;
        }
        Listening = true;
        _started = DateTime.UtcNow;
        _lastChange = DateTime.UtcNow;
        Tell();
        _ = Watch(mine);
    }

    void Post(Action a)
    {
        if (_ui == null) a();
        else _ui.Post(_ => a(), null);
    }

    void Heard(Heard what, int mine)
    {
        if (mine != _session || !Busy) return;
        switch (what.Kind)
        {
            case HeardKind.Text or HeardKind.Done:
                if (what.Text != Text)
                {
                    Text = what.Text;
                    _lastChange = DateTime.UtcNow;
                    Tell();
                }
                if (what.Kind == HeardKind.Done) Complete();
                break;
            case HeardKind.Failed:
                BrokeOff = true;
                var why = what.Text.Length == 0 ? "it stopped" : what.Text;
                Problem = Text.Length == 0
                    ? $"Flight Deck didn't listen: {why}. {VoiceTyping}"
                    : $"Listening broke off ({why}). Check the words before you send them.";
                Complete();
                break;
        }
    }

    async Task Watch(int mine)
    {
        while (mine == _session && Listening)
        {
            await Task.Delay(250);
            if (mine != _session || !Listening) return;
            if (Hold) continue;
            var now = DateTime.UtcNow;
            if (Text.Length > 0 && (now - _lastChange).TotalSeconds > SilenceSeconds)
            {
                _endedBySilence = true;
                Stop();
            }
            else if (Text.Length == 0 && (now - _started).TotalSeconds > 12) Stop();
        }
    }

    /// Stop listening; the last words still come (a moment later at most).
    public void Stop()
    {
        if (!Listening) return;
        Listening = false;
        _finishing = true;
        Mic.Close();
        _sound?.Finish();
        Level = 0;
        Tell();
        Wait(Tail);
    }

    /// The held key went up. Whoever talked while holding it is done; whoever let go as Captain began to listen hasn't
    /// said anything yet: for them a pause ends it, as ever.
    public void Released()
    {
        if (Listening && Text.Length > 0) Stop();
    }

    /// The last words may take this long; then what came is what was heard.
    async void Wait(double seconds)
    {
        var mine = ++_waits;
        await Task.Delay(TimeSpan.FromSeconds(seconds));
        if (_waits != mine || !_finishing) return;
        Heard(new Heard(HeardKind.Failed, "the last words didn't come back"), _session);
    }

    /// Stop without using the words.
    public void Cancel()
    {
        if (!Listening && !_finishing) return;
        _discard = true;
        Complete();
    }

    void Complete()
    {
        if (!_finishing && !Listening) return;
        var discard = _discard;
        _discard = false;
        _waits++;
        if (Listening) Mic.Close();
        Listening = false;
        _finishing = false;
        _sound?.Cancel();
        _sound = null;
        Level = 0;
        Tell();
        if (!discard) OnFinish?.Invoke(Text.Trim(), _endedBySilence);
    }
}
