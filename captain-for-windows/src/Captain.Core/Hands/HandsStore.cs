// What the person has decided, and what is going on now (the Mac's HandsStore, Consent.swift). Kept as JSON in a
// file of the app's own; a store with no file keeps nothing (the checks never touch the person's own answers).

using System.Text.Json;
using System.Text.Json.Serialization;

namespace Captain.Core.Hands;

public sealed record Working(string Agent, string App, bool Paused);

public sealed record LogLine(DateTime At, string Agent, string App, string Words, bool Refused);

/// A yes that lasts: one agent, one kind of step (or one app), for half an hour or until the person takes it back.
/// *Key*: what it covers, exactly (HandsGate.StepKey, CopyKey, AppKey). *App*: the app or the folder, and *Words* what
/// is allowed there, for the list in Settings. *Until* (UTC) null: always.
public sealed record LastingYes(string Agent, string Key, string App, string Words, DateTime? Until);

public sealed class HandsStore
{
    sealed class Saved
    {
        public bool On { get; set; }
        public bool Terminals { get; set; } = true;
        public bool AnyApp { get; set; }
        public bool NoAsk { get; set; }
        public bool Front { get; set; } = true;
        public bool Files { get; set; } = true;
        public string FilesFolder { get; set; } = "";
        public Dictionary<string, Dictionary<string, string>> Answers { get; set; } = new();
        public Dictionary<string, string> Names { get; set; } = new();
        /// The longer answers that are kept: "always". (One for 30 minutes is over when this app is.)
        public List<LastingYes> Lasting { get; set; } = new();
        public List<string> Stopped { get; set; } = new();
        public Dictionary<string, string> AgentNames { get; set; } = new();
        /// Away mode is on until then (UTC; null: off; DateTime.MaxValue: until the person turns it off).
        public DateTime? AwayUntil { get; set; }
        public double AwayHours { get; set; } = 8;
        public bool AwayKeepAwake { get; set; }
    }

    readonly object _lock = new();
    readonly string? _path;
    Saved _s = new();
    Working? _working;
    readonly List<LogLine> _log = new();
    /// What is allowed for 30 minutes.
    List<LastingYes> _timed = new();

    /// Any change the person's pages or the link should hear.
    public event Action? Changed;
    /// The switch went on or off.
    public event Action<bool>? OnChanged;
    /// The list of stopped agents changed.
    public event Action<string[]>? StoppedChanged;
    /// What is being worked now changed.
    public event Action<Working?>? WorkingChanged;
    /// An agent was stopped (its session lets go of its window).
    public event Action<string>? AgentStopped;
    /// Away mode went on or off, or "keep the display awake" changed.
    public event Action? AwayChanged;
    /// The clock away mode and the longer answers go by (the self-test turns it by hand).
    public Func<DateTime> Now = () => DateTime.UtcNow;

    /// Agents with a session open here.
    public readonly HashSet<string> Active = new();

    /// *path* null: nothing is kept.
    public HandsStore(string? path)
    {
        _path = path;
        if (path == null || !File.Exists(path)) return;
        try { _s = JsonSerializer.Deserialize<Saved>(File.ReadAllText(path), Json) ?? new Saved(); }
        catch { _s = new Saved(); }
    }

    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    void Save()
    {
        if (_path == null) return;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
            var tmp = _path + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(_s, Json));
            File.Move(tmp, _path, true);
        }
        catch { }
    }

    T Read<T>(Func<Saved, T> f) { lock (_lock) return f(_s); }

    void Write(Action<Saved> f)
    {
        lock (_lock) { f(_s); Save(); }
        Changed?.Invoke();
    }

    // ── The person's switches ──

    public bool On
    {
        get => Read(s => s.On);
        set
        {
            if (On == value) return;
            Write(s => s.On = value);
            // Agents can't use this PC any more: away mode goes with it, and doesn't come back by itself.
            if (!value) SetAway(false);
            OnChanged?.Invoke(value);
        }
    }

    /// Apps that run commands may be asked for (on unless the person turns them off).
    public bool Terminals { get => Read(s => s.Terminals); set => Write(s => s.Terminals = value); }
    /// Any app without the "let it use this app?" question (off until the person turns it on).
    public bool AnyApp { get => Read(s => s.AnyApp); set => Write(s => s.AnyApp = value); }
    /// No yes-question before a step that can't be taken back (off until the person turns it on, and says so twice).
    public bool NoAsk { get => Read(s => s.NoAsk); set => Write(s => s.NoAsk = value); }
    /// The window an agent works in comes to the front. On unless the person turns it off.
    public bool Front { get => Read(s => s.Front); set => Write(s => s.Front = value); }
    /// Agents may pass files to and from this PC (on unless the person turns it off).
    public bool Files { get => Read(s => s.Files); set => Write(s => s.Files = value); }
    /// The folder files are passed through (empty: Downloads\Captain).
    public string FilesFolder { get => Read(s => s.FilesFolder); set => Write(s => s.FilesFolder = value ?? ""); }

    /// The folder files are passed through, as a full path.
    public string FilesPath => FilesFolder.Trim().Length > 0 ? Path.GetFullPath(Environment.ExpandEnvironmentVariables(FilesFolder.Trim()))
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), FileRules.UsualFolder);

    // ── Away mode (Away.cs) ──

    /// Away mode is on until then (UTC; null: off). Turned on only here, at the PC; kept across a restart.
    public DateTime? AwayUntil
    {
        get => Read(s => s.AwayUntil);
        set
        {
            if (AwayUntil == value) return;
            Write(s => s.AwayUntil = value);
            AwayChanged?.Invoke();
        }
    }

    /// How long away mode stays on once turned on, in hours (0: until it is turned off).
    public double AwayHours { get => Read(s => s.AwayHours); set => Write(s => s.AwayHours = value); }

    /// Keep the display awake while away mode is on (a PC that locks itself can't be worked).
    public bool AwayKeepAwake
    {
        get => Read(s => s.AwayKeepAwake);
        set
        {
            if (AwayKeepAwake == value) return;
            Write(s => s.AwayKeepAwake = value);
            AwayChanged?.Invoke();
        }
    }

    /// Away mode: questions also go to the person's phone, and a task that came from there may use this PC.
    public bool Away => On && AwayUntil is { } u && u > Now();

    /// Turned on only while agents can use this PC; off is always off.
    public void SetAway(bool wanted)
    {
        if (wanted && !On) return;
        if (!wanted && AwayUntil == null) return;
        var hours = AwayHours;
        AwayUntil = wanted ? (hours > 0 ? Now().AddHours(hours) : DateTime.MaxValue) : null;
        Note("", "", wanted ? "The person turned away mode on." : "Away mode is off.");
    }

    /// The time the person chose is over: away mode turns itself off. True when it just did.
    public bool AwayTick()
    {
        if (AwayUntil is not { } until || until > Now()) return false;
        AwayUntil = null;
        Note("", "", "Away mode turned itself off: its time is over.");
        return true;
    }

    // ── Answers, app by app ──

    /// The name *agent* goes by.
    public string Label(string agent) => Read(s => s.AgentNames.GetValueOrDefault(agent) ?? agent);

    public void NameAgent(string agent, string name)
    {
        if (string.IsNullOrWhiteSpace(name) || Label(agent) == name) return;
        Write(s => s.AgentNames[agent] = name.Length > 80 ? name[..80] : name);
    }

    /// "always" | "never" | null. "Only now" is never kept.
    public string? Answer(string agent, string app) => Read(s => s.Answers.GetValueOrDefault(agent)?.GetValueOrDefault(app));

    public void Set(string agent, string app, string name, string? answer)
    {
        Write(s =>
        {
            var mine = s.Answers.GetValueOrDefault(agent) ?? new Dictionary<string, string>();
            if (answer == null) mine.Remove(app); else mine[app] = answer;
            if (mine.Count == 0) s.Answers.Remove(agent); else s.Answers[agent] = mine;
            if (answer != null) s.Names[app] = name;
        });
    }

    /// Every kept answer: agent, app, the app's name, the answer.
    public List<(string Agent, string App, string Name, string Answer)> AllAnswers() => Read(s =>
        s.Answers.SelectMany(a => a.Value.Select(x => (a.Key, x.Key, s.Names.GetValueOrDefault(x.Key) ?? x.Key, x.Value))).ToList());

    // ── A yes that lasts ──

    public static readonly TimeSpan HalfHour = TimeSpan.FromMinutes(30);

    /// Does it still hold? (One that ends later than half an hour from now is from before the clock was set back.)
    public bool Holds(LastingYes y) => y.Until is not { } until || until > Now() && until - Now() <= HalfHour;

    static bool Same(LastingYes y, string agent, string key) => y.Agent == agent && y.Key == key;

    public LastingYes? Allowed(string agent, string key) => LastingNow().FirstOrDefault(y => Same(y, agent, key));

    /// Every longer answer that holds now.
    public List<LastingYes> LastingNow() => Read(s => s.Lasting.Concat(_timed).Where(Holds).ToList());

    public void Allow(LastingYes y) => Write(s =>
    {
        s.Lasting.RemoveAll(x => Same(x, y.Agent, y.Key));
        _timed.RemoveAll(x => Same(x, y.Agent, y.Key) || !Holds(x));
        (y.Until == null ? s.Lasting : _timed).Add(y);
    });

    public void Forget(LastingYes y) => Write(s =>
    {
        s.Lasting.RemoveAll(x => Same(x, y.Agent, y.Key));
        _timed.RemoveAll(x => Same(x, y.Agent, y.Key));
    });

    // ── Stop ──

    public string[] Stopped => Read(s => s.Stopped.ToArray());

    public bool IsStopped(string agent) => Read(s => s.Stopped.Contains(agent));

    public void Stop(string agent)
    {
        // Stopped: what was allowed "for 30 min" is over. "Always" stays, as it does for an app.
        Write(s => { if (!s.Stopped.Contains(agent)) s.Stopped.Add(agent); _timed.RemoveAll(y => y.Agent == agent); });
        if (Working?.Agent == agent) Working = null;
        Note(agent, "", "Stopped by the person.", refused: true);
        StoppedChanged?.Invoke(Stopped);
        AgentStopped?.Invoke(agent);
    }

    /// Stop from anywhere: every agent with a session here.
    public void StopAll()
    {
        HashSet<string> all;
        lock (_lock) all = new HashSet<string>(Active);
        if (Working is { } w) all.Add(w.Agent);
        foreach (var a in all) Stop(a);
    }

    public void LetAgain(string agent)
    {
        Write(s => s.Stopped.Remove(agent));
        StoppedChanged?.Invoke(Stopped);
    }

    public void LetAll()
    {
        Write(s => s.Stopped.Clear());
        StoppedChanged?.Invoke(Stopped);
    }

    // ── Now ──

    public Working? Working
    {
        get { lock (_lock) return _working; }
        set
        {
            lock (_lock)
            {
                if (_working == value) return;
                _working = value;
            }
            WorkingChanged?.Invoke(value);
            Changed?.Invoke();
        }
    }

    public void Activate(string agent) { lock (_lock) Active.Add(agent); }

    /// The record: plain words, never typed text or a field's value.
    public void Note(string agent, string app, string words, bool refused = false)
    {
        lock (_lock)
        {
            _log.Add(new LogLine(DateTime.Now, agent, app, words, refused));
            if (_log.Count > 200) _log.RemoveRange(0, _log.Count - 200);
        }
        Changed?.Invoke();
    }

    public List<LogLine> Log { get { lock (_lock) return _log.ToList(); } }
}
