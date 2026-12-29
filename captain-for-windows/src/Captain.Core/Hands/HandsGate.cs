// The person stays in charge (the Mac's HandsGate, Consent.swift). Everything an agent asks of this PC passes here
// first:
//   · off until switched on;
//   · app by app: Never / Only now / Always, asked in a window of this app;
//   · never, whatever the answers: password managers, Windows' own prompts and settings, this app's windows, the
//     person's Flight Deck;
//   · a yes before anything that can't be taken back (Risk.cs says which), never inside a batch: for that one step, for
//     half an hour, or always. A longer yes covers one agent, one app and one reason, and is taken back in Settings;
//   · a task that didn't start at the PC only in away mode, and its questions also on the person's phone (Away.cs);
//   · the person's own input in the window pauses the agent;
//   · Stop, which holds until the person lets the agent again.
// The decisions are code in this app. No request can change them.

namespace Captain.Core.Hands;

/// A step that can't be done, with the reason in words.
public sealed class Fail : Exception
{
    public string Code { get; }
    public string Say { get; }
    public string Url { get; }

    public Fail(string code, string say, string url = "") : base(say)
    {
        Code = code;
        Say = say;
        Url = url;
    }
}

/// The person hasn't said yet whether this agent may use this app.
public sealed class NeedAnswer : Exception
{
    public string Key { get; }
    public string Name { get; }
    public string Exe { get; }

    public NeedAnswer(string key, string name, string exe) : base(name)
    {
        Key = key;
        Name = name;
        Exe = exe;
    }
}

public sealed record AskAnswer(string Id, string Title);

/// A question to the person. The first answer is the one that changes nothing. *Covers*: what a longer yes covers, in a
/// sentence ("": this question has none — from away, for an app that runs commands).
public sealed record AskRequest(string Kind, string Agent, string Title, string Detail, AskAnswer[] Answers, double Timeout, string Covers = "")
{
    /// The words under the title.
    public string Says => Covers.Length == 0 ? Detail : Detail + " " + Covers;
}

/// What a longer yes to a step covers. *Covers*: "every step in Mail asked about for this same reason"; *Words*: the
/// same for the list in Settings, where the reason isn't beside it.
public sealed record Longer(string Key, string Covers, string Words);

/// Where a question to the person goes. At the PC it is a window of this app that only real mouse input answers.
public interface IAsker
{
    /// The answer's id; null when the person didn't answer in time or the question was taken back.
    Task<string?> Ask(AskRequest r);
    void Cancel();
}

/// The question's window at the PC. It tells a click on it that didn't count (a program's, or one brought by a
/// remote connection: Windows can't tell the two apart), and says so when the question is on the deck as well.
public interface IAtPc
{
    event Action? Refused;
    /// The deck says the question shown now is with the person there too.
    void OnDeck();
}

public enum Use { Read, Act, Keys }

public sealed class HandsGate
{
    public readonly HandsStore Store;
    /// The agent's id: what the person's answers are kept by.
    public readonly string Agent;
    /// The name it goes by, for what the person and the agent read.
    public string Who => Store.Label(Agent);
    public IAsker Asker;
    public double AskTimeout = 60;
    /// Apps allowed "only now": for this run, never kept.
    public HashSet<string> Once = new();
    /// Apps let in by "any app without asking", so the record says it once for each.
    readonly HashSet<string> _waved = new();
    /// Where the person's Flight Deck is (its pages are never an agent's).
    public List<string> Decks;
    public bool InBatch;
    /// Where this request's task came from when it didn't start at the PC ("Telegram", "a scheduled task"); null
    /// for one that did. The deck says it for each request; such a task needs away mode.
    public string? Remote;
    /// Is the session locked (or a secure desktop up)? Nothing is read or worked then.
    public Func<bool> Locked = () => false;
    /// Apps (process ids) this agent has looked at or searched: a browser's page can be told only after that.
    public readonly HashSet<int> Looked = new();

    volatile bool _paused;
    public bool Paused => _paused;
    public string PausedBy { get; private set; } = "";
    public IntPtr WorkingWindow { get; private set; }
    public int WorkingPid { get; private set; }
    public string WorkingName { get; private set; } = "";
    /// The site the browser window entered last shows; "" for an app that isn't a browser, null for a browser whose
    /// page can't be told.
    public string? WorkingSite { get; private set; } = "";
    public DateTime LastUse { get; private set; } = DateTime.MinValue;

    /// The frame goes on a window (and is refreshed), and comes off.
    public event Action<HandsGate>? Entered;
    public event Action<HandsGate>? Released;
    public event Action<HandsGate>? Refreshed;

    public HandsGate(HandsStore store, string agent, IAsker asker, List<string>? decks = null)
    {
        Store = store;
        Agent = agent;
        Asker = asker;
        Decks = decks ?? new List<string>();
        store.Activate(agent);
        // A stop ends a pause: when the person lets the agent work again, it starts afresh.
        store.AgentStopped += a =>
        {
            if (a != Agent || !_paused) return;
            _paused = false;
            Refreshed?.Invoke(this);
        };
    }

    /// What an agent is told of an app that runs commands, under the question's title.
    public static string AppDetail(string name, bool runsCommands) => runsCommands
        ? $"{name} runs commands. It could read what is there and type and run anything you can run in it, without asking you before each command."
        : $"It could read what is in {name}'s windows, and press, type and choose things there. Anything that can't be taken back still needs your yes.";

    // ── Before anything ──

    public void General()
    {
        if (Store.IsStopped(Agent))
            throw new Fail("stopped", $"The person stopped {Who} on this PC. Only they can let it work here again (“Let it again”, in Captain for Windows' tray menu or Settings › Hands).");
        if (!Store.On)
            throw new Fail("switched_off", "Agents can't use this PC: the person hasn't switched it on (Captain for Windows › Settings › Hands › Agents can use this PC).");
        if (Remote != null && !Store.Away)
            throw new Fail("away_off", $"This task came from {Remote}, not from the PC, and away mode is off there. Nothing on the PC is read or worked for it. The person turns it on at the PC: Captain for Windows › Settings › Away mode.");
        if (Locked())
            throw new Fail("locked", "This PC's screen is locked. Nothing on it is read or worked until the person unlocks it. Tell them, and go on with what doesn't need the PC.");
    }

    // ── Which app ──

    /// May this agent use the app *key* (its program, or its package)? *app* says what it is.
    public void Admit(WindowFacts app, string key)
    {
        var why = NeverList.Why(app, Store.Terminals);
        if (why != null) throw new Fail("never", why);
        if (Remote != null && NeverList.RunsCommands(app))
            throw new Fail("never", $"{app.Name} runs commands: for a task that didn't start at the PC it is never used.");
        switch (Store.Answer(Agent, key))
        {
            case "always": return;
            case "never": throw new Fail("not_allowed", $"The person doesn't let {Who} use {app.Name} on this PC.");
        }
        lock (Once) if (Once.Contains(key)) return;
        if (Store.Allowed(Agent, AppKey(key)) != null) return;
        if (AnyApp(app))
        {
            bool first;
            lock (_waved) first = _waved.Add(key);
            if (first) Store.Note(Agent, app.Name, $"Uses {app.Name} without asking: any app is allowed (Settings › Hands).");
            return;
        }
        throw new NeedAnswer(key, app.Name, app.Exe);
    }

    /// Does "any app without asking" let this app in? Only the app question is lifted, and only where the person is
    /// there to see it: a task that didn't start at the PC (away mode) still asks app by app, an app that runs
    /// commands always asks, and a "Never" stays never.
    public bool AnyApp(WindowFacts app) => Store.AnyApp && Remote == null && !NeverList.RunsCommands(app);

    /// May its name and window titles be told? Without asking the person anything.
    public bool MayList(WindowFacts app, string key)
    {
        if (NeverList.Why(app, Store.Terminals) != null) return false;
        switch (Store.Answer(Agent, key))
        {
            case "always": return true;
            case "never": return false;
        }
        lock (Once) if (Once.Contains(key)) return true;
        return Store.Allowed(Agent, AppKey(key)) != null || AnyApp(app);
    }

    /// Why the person may be answering on their Flight Deck rather than at the PC.
    static string Why(bool remote) => remote
        ? "The person is using the PC through a remote connection, where a click on the PC's question doesn't count."
        : "Away mode is on: the person may not be at the PC.";

    /// What an agent is told when the question went to the person's phone and no answer came yet. *remote*: it went
    /// there because the PC is used through a remote connection.
    public static string AskedAway(string what, bool remote = false) =>
        $"{Why(remote)} They have been asked {what}, on the PC and through their Flight Deck, and haven't answered yet. Nothing was done. Send this same step again, unchanged, as your next step on the PC: it waits for their answer, and uses it if it has come. Any other step that changes something on the PC or in their browser takes the question back. Don't ask them the same thing yourself.";

    /// The same, for a step of a batch that earlier steps came before: those are done, and sending the batch again
    /// would do them twice. The question is taken back; the step alone asks again.
    public static string AskedInBatch(int done, bool remote = false) =>
        $"{Why(remote)} They were asked, on the PC and through their Flight Deck, and haven't answered yet. The {(done == 1 ? "step" : $"{done} steps")} before this one {(done == 1 ? "was" : "were")} done: don't send {(done == 1 ? "it" : "them")} again. The question was taken back. Send this step by itself, not in a batch: it asks again and waits for their answer.";

    bool WentOut => (Asker as AwayAsker)?.WentOut == true;
    bool Remotely => (Asker as AwayAsker)?.Remotely == true;

    // ── A yes that lasts: what it covers ──

    public static string AppKey(string key) => "app\n" + key;
    public static string StepKey(string app, string site, string why) => string.Join("\n", "step", app, site, why);
    public static string CopyKey(string folder) => "copy\n" + folder.ToLowerInvariant();

    /// The end of the sentence that says what a longer yes covers.
    public const string TakenBack = "until you take it back in Captain for Windows › Settings › Hands.";

    /// The site a browser's window shows: its host, and its port when it isn't the usual one. Null: no page, or pages
    /// of several sites.
    public static string? Site(IEnumerable<string> addresses)
    {
        var hosts = addresses.Where(IsWeb).Select(a => new Uri(a.Trim()))
            .Select(u => u.Host.ToLowerInvariant() + (u.IsDefaultPort ? "" : $":{u.Port}")).Distinct().Take(2).ToList();
        return hosts.Count == 1 && hosts[0].Length > 0 ? hosts[0] : null;
    }

    /// What a longer yes to a step in the window just entered covers: this app (in a browser, this one site) and this
    /// one reason to ask. Null when that can't be told: then it is allowed once at most.
    public Longer? LongerStep(string why, string app, string key)
    {
        if (WorkingSite is not { } site || key.Length == 0) return null;
        var on = site.Length == 0 ? "" : $" on {site}";
        return new Longer(StepKey(key, site, why), $"every step in {app}{on} asked about for this same reason", $"Steps{on} asked about because {why}");
    }

    /// Until when "for 30 min" holds: from when the person said it, which from away can be before it is used.
    DateTime HalfHourOn()
    {
        var now = Store.Now();
        var from = (Asker as AwayAsker)?.AnsweredAt ?? now;
        return (from < now ? from : now) + HandsStore.HalfHour;
    }

    public static string Clock(DateTime utc) => utc.ToLocalTime().ToString("t");

    /// Ask the person about an app, and keep what they said.
    public async Task Settle(NeedAnswer need)
    {
        var runs = NeverList.Terminals.Contains(need.Exe);
        (Asker as AwayAsker)?.About(need.Name, need.Key, onlyHere: runs);
        var a = await Asker.Ask(new AskRequest("app", Agent, $"Let {Who} use {need.Name}?", AppDetail(need.Name, runs),
            new[] { new AskAnswer("never", "Never"), new AskAnswer("once", "Only now"), new AskAnswer("half_hour", "For 30 min"), new AskAnswer("always", "Always") },
            // An app that runs commands: a longer yes is said at the PC only.
            AskTimeout, runs ? "" : $"“30 min” and “Always” hold in {Who}'s later tasks too, {TakenBack}"));
        General();
        switch (a)
        {
            case "always":
                Store.Set(Agent, need.Key, need.Name, "always");
                Store.Note(Agent, need.Name, $"The person lets it use {need.Name}, always.");
                break;
            case "half_hour":
                var until = HalfHourOn();
                Store.Allow(new LastingYes(Agent, AppKey(need.Key), need.Name, "Use the app", until));
                Store.Note(Agent, need.Name, $"The person lets it use {need.Name} until {Clock(until)}.");
                break;
            case "once":
                lock (Once) Once.Add(need.Key);
                Store.Note(Agent, need.Name, $"The person lets it use {need.Name}, only now.");
                break;
            case "not_now":
                Store.Note(Agent, need.Name, "The person said not now.", refused: true);
                throw new Fail("not_allowed", $"The person said not now: {Who} may not use {need.Name} for this.");
            case "never":
                Store.Set(Agent, need.Key, need.Name, "never");
                Store.Note(Agent, need.Name, $"The person doesn't let it use {need.Name}.", refused: true);
                throw new Fail("not_allowed", $"The person doesn't let {Who} use {need.Name} on this PC.");
            default:
                if (WentOut) throw new Fail("asked", AskedAway($"whether {Who} may use {need.Name}", Remotely));
                throw new Fail("no_answer", $"The person hasn't answered whether {Who} may use {need.Name}. Nothing was read or done there.");
        }
    }

    // ── Which window ──

    static string? Origin(string s)
    {
        if (!Uri.TryCreate(s.Trim(), UriKind.Absolute, out var u) || string.IsNullOrEmpty(u.Host)) return null;
        var host = u.Host.ToLowerInvariant();
        if (host is "127.0.0.1" or "::1" or "[::1]" or "0.0.0.0") host = "localhost";
        return $"{host}:{u.Port}";
    }

    /// A web page's address (not a browser's own page, a file or an extension's).
    public static bool IsWeb(string address) =>
        Uri.TryCreate(address.Trim(), UriKind.Absolute, out var u) && (u.Scheme == "http" || u.Scheme == "https");

    public bool ShowsDeck(string address)
    {
        var o = Origin(address.Contains("://") ? address : "http://" + address);
        return o != null && Decks.Any(d => Origin(d) == o);
    }

    static readonly Fail DeckFail = new("never",
        "That window shows the person's Flight Deck. An agent never reads or works the deck's own pages (it would be answering itself).");

    /// Entering a window, to read it or to act in it. *urls*: the addresses it shows (a browser's address bar);
    /// *browser*: it is a browser's window, whose page has to be told before anything is done there.
    public void Enter(IntPtr window, int pid, string appName, IReadOnlyList<string> urls, bool browser, Use use)
    {
        if (urls.Any(ShowsDeck)) throw DeckFail;
        // A browser's page can be told only once its window has been read: nothing is done there before.
        if (window != IntPtr.Zero && urls.Count == 0 && browser && (use == Use.Keys || !Looked.Contains(pid)))
        {
            throw new Fail("unknown_page", use == Use.Keys
                ? $"It can't be told yet which page that {appName} window shows, so no keys are sent to it. Look at the window first."
                : $"It can't be told yet which page that {appName} window shows. Look at the window first (look).");
        }
        if (use != Use.Read && Paused)
        {
            throw new Fail("paused", $"The person is using that window themself, so {Who} is paused. It goes on when they say so: Go on, on the window's label, in Captain's tray menu or in Settings › Hands; or when they ask you again from Captain for Windows.");
        }
        WorkingWindow = window;
        WorkingPid = pid;
        WorkingName = appName;
        WorkingSite = browser ? Site(urls) : "";
        LastUse = DateTime.Now;
        Store.Working = new Working(Agent, appName, Paused);
        Entered?.Invoke(this);
    }

    /// The agent's turn here is over, or it was stopped: the frame goes.
    public void Release()
    {
        WorkingWindow = IntPtr.Zero;
        WorkingPid = 0;
        if (Store.Working?.Agent == Agent) Store.Working = null;
        Released?.Invoke(this);
    }

    // ── The person's own input ──

    /// *how*: "clicked", "typed", "scrolled".
    public void Pause(string how = "is working")
    {
        if (_paused) return;
        _paused = true;
        PausedBy = how;
        Store.Working = new Working(Agent, WorkingName, true);
        Store.Note(Agent, WorkingName, $"Paused: the person {how} in the window.", refused: true);
        Refreshed?.Invoke(this);
    }

    /// The person says go on (the label on the window, Settings, the tray menu). *asked*: they asked this agent for
    /// something from this PC, which is their go-on too.
    public void GoOn(bool asked = false)
    {
        if (!_paused) return;
        _paused = false;
        if (Store.Working is { } w && w.Agent == Agent) Store.Working = w with { Paused = false };
        Store.Note(Agent, WorkingName, asked ? "The person asked it for more: it goes on." : "The person let it go on.");
        Refreshed?.Invoke(this);
    }

    // ── A yes before what can't be taken back ──

    /// Does "don't ask before steps" let this step go without the question? For a task started at the PC only (one
    /// that came from elsewhere still asks, the person not being there to see it), and never for what is asked at the
    /// PC only (opening a file that runs).
    public bool GoesUnasked(bool onlyHere) => Store.NoAsk && Remote == null && !onlyHere;

    /// *what*: "press button “Send”"; *why*: "it says “send”". *key* and *window* say where the step lands (a kept
    /// answer from away is for that app and window only); *onlyHere*: a question that never leaves the PC, away mode
    /// or not. *always*: asked whatever is switched off. *longer*: what a yes for 30 minutes, or for always, covers
    /// (null: allowed once at most). What is asked at the PC only, and any step in an app that runs commands, never has
    /// one.
    public async Task Yes(string what, string why, string app, string key = "", string window = "", bool onlyHere = false,
        bool always = false, Longer? longer = null)
    {
        var runs = NeverList.Terminals.Contains(Path.GetFileName(key));
        if (onlyHere || runs) longer = null;
        if (longer != null && Store.Allowed(Agent, longer.Key) is { } given)
        {
            // The person's own answer to this very thing, so it holds for a task from elsewhere and in a batch too.
            Store.Note(Agent, app, $"Not asked ({(given.Until is { } end ? $"allowed until {Clock(end)}" : "always allowed")}): it went on to {what} — {why}.");
            return;
        }
        if (!always && GoesUnasked(onlyHere))
        {
            // What would have been asked is written down instead: the person can read what went without their yes.
            Store.Note(Agent, app, $"Not asked (asking is switched off): it went on to {what} — {why}.");
            return;
        }
        if (InBatch)
            throw new Fail("alone", $"To {what} in {app} needs the person's yes ({why}), and such a step is never inside a batch. Send it on its own.");
        Store.Note(Agent, app, $"Asked the person: may it {what}?");
        (Asker as AwayAsker)?.About(app, key + "\n" + window, onlyHere || runs);
        // "Allow this once" keeps its place at the end, where it is when there is no longer yes.
        var answers = longer == null
            ? new[] { new AskAnswer("no", "Don't"), new AskAnswer("yes", "Allow this once") }
            : new[] { new AskAnswer("no", "Don't"), new AskAnswer("always", "Always allow"), new AskAnswer("half_hour", "Allow for 30 min"), new AskAnswer("yes", "Allow this once") };
        var a = await Asker.Ask(new AskRequest("yes", Agent, $"{Who} wants to {what} in {app}",
            $"It asks first because {why}, and that may not be something you can take back.",
            answers, AskTimeout, longer == null ? "" : $"“30 min” and “Always” cover {longer.Covers}, for {Who} only, {TakenBack}"));
        General();
        switch (a)
        {
            // (An answer the question didn't have is no answer.)
            case "half_hour" or "always" when longer != null:
                DateTime? until = a == "always" ? null : HalfHourOn();
                Store.Allow(new LastingYes(Agent, longer.Key, app, longer.Words, until));
                Store.Note(Agent, app, $"The person said yes, {(until is { } u ? $"until {Clock(u)}" : "always")}: {longer.Covers}.");
                break;
            case "yes":
                Store.Note(Agent, app, "The person said yes.");
                break;
            case "no":
                Store.Note(Agent, app, "The person said no.", refused: true);
                throw new Fail("refused", $"The person said no: {Who} may not {what} in {app}.");
            default:
                if (WentOut) throw new Fail("asked", AskedAway($"whether {Who} may {what} in {app}", Remotely));
                throw new Fail("no_answer", $"The person hasn't answered whether {Who} may {what} in {app}. It was not done.");
        }
    }
}
