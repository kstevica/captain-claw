// Away mode (the Mac's Away.swift, hands plan H7b).
//
// At the PC, a question ("Let Scout use Mail?", "Scout wants to press Send") is a window that only the real mouse
// answers. Away from it the person can't click. With away mode on (a switch on this PC, off until the person turns it
// on here, and off again by itself after the time they chose) the same question also goes to their Flight Deck, which
// puts it on their phone, and the first answer counts: the click here, or the answer from there.
//
// What an answer from away can and can't do is decided here, not on the deck:
//   · an app: "Only now" or "Not now". "Never" is given at the PC;
//   · something that can't be taken back: "Allow this once" or "Don't";
//   · either of them for the next 30 minutes, or always, when the question says what that covers (AskRequest.Covers). An
//     app that runs commands, and what is asked at the PC only, don't: they are allowed once at most from away;
//   · what is never an agent's stays never; apps that run commands are not used at all for a task that didn't start
//     at the PC, and a question about one never leaves the PC.
// A task that came from the phone or from a schedule reaches the PC only while away mode is on.
//
// An answer may come after the agent's request stopped waiting. It is kept, for at most ten minutes from when the
// question was asked, and used once, by the same request sent again: the same step, with the same words, on the same
// window. Anything else the agent does on the PC in between that changes something takes its questions back, and so
// do the end of its run, a stop, away mode going off and a lost connection. So the yes the person gave on their phone
// is for what they were shown, and for nothing else.
//
// A remote connection (Chrome Remote Desktop, Remote Desktop, …) is the other way the person can be "not at the PC"
// while looking right at it: Windows passes the clicks it brings on as a program's, so they never answer the window
// here. While the PC is used through one, away mode or not, every question also goes to the deck, one about an app
// that runs commands included (the person sees the PC); the answers from there are the same as from away. A click on
// the window that didn't count says the same for the next ten minutes, whatever tool brought it.

using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Captain.Core.Hands;

/// The questions that went out to the person's phone.
public sealed class AwayDesk
{
    public const double Keep = 600;

    public sealed class Asked
    {
        public required string Id;
        public required string Agent;
        public required string Kind;
        /// The request that asked it (AwayAsker.Mark): only that request, sent again, may use its answer.
        public required string Mark;
        public required DateTime At;
        /// It can also be answered with a yes that lasts.
        public bool Longer;
        public string? Answer;
        public DateTime AnsweredAt;
        public string Via = "";
        public Action<string>? Waiter;
        /// The deck said it has put it to the person (not just that it was sent).
        public bool Out;
        /// It went out because the PC is used through a remote connection, not because of away mode: its answer
        /// counts with away mode off, and away mode going off doesn't take it back.
        public bool Remote;
        /// Told once when the deck says it is with the person (the window here says so).
        public Action? OnOut;
    }

    /// To the deck: an "ask" when a question goes out, an "ask_over" when it is settled.
    public Action<JsonObject>? Send;
    /// Is there a deck to send it to, one that knows away mode?
    public Func<bool> Reaches = () => true;
    /// Is the PC being used through a remote connection that says so (Windows' own Remote Desktop, Chrome Remote
    /// Desktop)? Other tools are known only by a click of theirs that didn't count (Refused).
    public Func<bool> RemoteConnection = () => false;
    public Func<DateTime> Now = () => DateTime.UtcNow;

    readonly object _lock = new();
    readonly Dictionary<string, Asked> _asks = new();     // by the question's key (AwayAsker.Key)
    DateTime _refused = DateTime.MinValue;

    /// A click on a question at the PC didn't count: made by a program, or brought by a remote connection (Windows
    /// can't tell the two apart). For the next ten minutes, questions go to the deck as with a remote connection.
    public void Refused() { lock (_lock) _refused = Now(); }

    /// Is the person likely using the PC through a remote connection now?
    public bool RemoteNow()
    {
        DateTime at;
        lock (_lock) at = _refused;
        return (Now() - at).TotalSeconds < Keep || RemoteConnection();
    }

    /// The questions open now, by key (a copy).
    public Dictionary<string, Asked> Asks { get { lock (_lock) return new(_asks); } }

    /// What can be answered from away.
    public static AskAnswer[] Answers(string kind, bool longer = false)
    {
        var usual = kind == "app"
            ? new[] { new AskAnswer("not_now", "Not now"), new AskAnswer("once", "Only now") }
            : new[] { new AskAnswer("no", "Don't"), new AskAnswer("yes", "Allow this once") };
        return longer
            ? usual.Concat(new[] { new AskAnswer("half_hour", "Allow for the next 30 min"), new AskAnswer("always", "Always allow") }).ToArray()
            : usual;
    }

    static JsonObject Over(string id, string why) => new() { ["type"] = "ask_over", ["id"] = id, ["why"] = why };

    /// The answer that came for this question since it was asked (used once), if any.
    public (string Answer, string Via, bool Remote)? Take(string key)
    {
        Sweep();
        Asked? a;
        lock (_lock)
        {
            if (!_asks.TryGetValue(key, out a) || a.Answer == null) return null;
            _asks.Remove(key);
            LastAt = a.AnsweredAt;
        }
        Send?.Invoke(Over(a.Id, "used"));
        return (a.Answer, a.Via, a.Remote);
    }

    /// The question goes out, once: asked again while it is open, nothing more is sent. *remote*: because the PC is
    /// used through a remote connection (the deck takes it with away mode off). *onOut*: told when the deck says it is
    /// with the person (at once, if it said so already).
    public void Open(AskRequest r, string key, string mark, bool remote = false, Action? onOut = null)
    {
        Sweep();
        var id = "q_" + Guid.NewGuid().ToString("N")[..20];
        var longer = r.Covers.Length > 0;
        Action? outAlready = null;
        lock (_lock)
        {
            if (_asks.TryGetValue(key, out var open))
            {
                open.Remote |= remote;
                if (open.Out) outAlready = onOut;
                else open.OnOut = onOut;
                id = "";
            }
            else _asks[key] = new Asked { Id = id, Agent = r.Agent, Kind = r.Kind, Mark = mark, At = Now(), Remote = remote, OnOut = onOut, Longer = longer };
        }
        if (id.Length == 0)
        {
            outAlready?.Invoke();
            return;
        }
        var answers = new JsonArray();
        foreach (var a in Answers(r.Kind, longer)) answers.Add(new JsonObject { ["id"] = a.Id, ["title"] = a.Title });
        var ask = new JsonObject
        {
            ["type"] = "ask", ["id"] = id, ["agent"] = r.Agent, ["kind"] = r.Kind == "app" ? "app" : "yes",
            ["title"] = r.Title, ["detail"] = r.Detail, ["keep"] = (int)Keep, ["answers"] = answers,
        };
        if (longer) ask["covers"] = r.Covers;
        if (remote) ask["remote"] = true;
        Send?.Invoke(ask);
    }

    /// Somebody is waiting for this question's answer right now.
    public void Wait(string key, Action<string> waiter) { lock (_lock) if (_asks.TryGetValue(key, out var a)) a.Waiter = waiter; }

    public void Unwait(string key) { lock (_lock) if (_asks.TryGetValue(key, out var a)) a.Waiter = null; }

    /// Where the answer just handed to a waiter came from (read right after).
    public string LastVia { get; private set; } = "";
    /// When the person gave the answer last handed out (kept, it can be minutes before it is used).
    public DateTime LastAt { get; private set; }

    /// An answer from the deck. Only one this question can have from away, only while it is open, and with away mode
    /// off (*away* false) only for a question that went out because of a remote connection.
    public bool Answered(string id, string answer, string via, bool away = true)
    {
        Sweep();
        Action<string>? waiter;
        lock (_lock)
        {
            var hit = _asks.FirstOrDefault(x => x.Value.Id == id);
            var a = hit.Value;
            if (a == null || a.Answer != null || !Answers(a.Kind, a.Longer).Any(x => x.Id == answer) || !away && !a.Remote) return false;
            via = via.Length > 40 ? via[..40] : via;
            waiter = a.Waiter;
            if (waiter != null)
            {
                _asks.Remove(hit.Key);
                LastVia = via;
                LastAt = Now();
            }
            else
            {
                a.Answer = answer;
                a.Via = via;
                a.AnsweredAt = Now();
            }
        }
        if (waiter != null)
        {
            Send?.Invoke(Over(id, "answered"));
            waiter(answer);
        }
        return true;
    }

    /// Settled at the PC, or no longer wanted: the phone's copy is taken back.
    public void Close(string key, string why)
    {
        Asked? a;
        lock (_lock)
        {
            if (!_asks.Remove(key, out a)) return;
        }
        Send?.Invoke(Over(a.Id, why));
    }

    /// The deck's word that the question is with the person now.
    public void IsOut(string id)
    {
        var told = new List<Action>();
        lock (_lock)
            foreach (var a in _asks.Values)
            {
                if (a.Id != id) continue;
                a.Out = true;
                if (a.OnOut != null) told.Add(a.OnOut);
                a.OnOut = null;
            }
        foreach (var t in told) t();
    }

    /// Is the question asked by *key* out with the person (the deck said so)?
    public bool OutNow(string key) { lock (_lock) return _asks.TryGetValue(key, out var a) && a.Out; }

    /// The deck's word that it doesn't have this question (any more): it isn't out, and nothing is sent back.
    public void Closed(string id)
    {
        lock (_lock)
        {
            var key = _asks.FirstOrDefault(x => x.Value.Id == id).Key;
            if (key != null) _asks.Remove(key);
        }
    }

    /// The connection was replaced: the deck closed its copies when the old one ended.
    public void Forget() { lock (_lock) _asks.Clear(); }

    /// The person stopped that agent (or everything), its run is over, away mode went off: its questions are over.
    /// *awayOnly*: only those that went out because of away mode (it went off; a remote connection's stay).
    public void Drop(string? agent = null, string why = "stopped", bool awayOnly = false)
    {
        List<string> keys;
        lock (_lock) keys = _asks.Where(x => (agent == null || x.Value.Agent == agent) && !(awayOnly && x.Value.Remote)).Select(x => x.Key).ToList();
        foreach (var k in keys) Close(k, why);
    }

    /// The agent goes on to something else that changes things: the questions its other requests asked are taken
    /// back, and an answer to one of them, kept or still to come, counts for nothing.
    public void DropOthers(string agent, string mark)
    {
        List<string> keys;
        lock (_lock) keys = _asks.Where(x => x.Value.Agent == agent && x.Value.Mark != mark).Select(x => x.Key).ToList();
        foreach (var k in keys) Close(k, "moved_on");
    }

    /// Questions and answers older than ten minutes are gone.
    public void Sweep()
    {
        var t = Now();
        List<string> keys;
        lock (_lock) keys = _asks.Where(x => (t - x.Value.At).TotalSeconds > Keep && x.Value.Waiter == null).Select(x => x.Key).ToList();
        foreach (var k in keys) Close(k, "expired");
    }
}

/// The question at the PC and, in away mode, on the phone as well: the first answer counts.
public sealed class AwayAsker : IAsker
{
    public readonly IAsker Inner;
    public readonly AwayDesk Desk;
    public readonly HandsStore Store;
    /// Which app the question is about (the gate says it before it asks), for the record.
    public string App { get; private set; } = "";
    /// What the question is about, exactly: the app's key, and for a step the window it is in.
    public string Target { get; private set; } = "";
    /// An app that runs commands, a file that runs: asked at the PC only, away mode or not.
    public bool OnlyHere { get; private set; }
    /// The last question is out on the person's phone as well (and may still be answered there).
    public bool WentOut { get; private set; }
    /// It went out because the PC is used through a remote connection (not because of away mode).
    public bool Remotely { get; private set; }
    /// When the last question was answered, if it was from the deck ("for 30 min" counts from then).
    public DateTime? AnsweredAt { get; private set; }
    /// The request being run for the agent now, as a fingerprint of its action and arguments.
    public string Mark { get; private set; } = "";

    public AwayAsker(IAsker inner, AwayDesk desk, HandsStore store)
    {
        Inner = inner;
        Desk = desk;
        Store = store;
    }

    /// A request of this agent's starts (the session says so, once for a batch).
    public void Step(string agent, JsonObject req, bool acts)
    {
        Mark = MarkOf(req);
        if (acts) Desk.DropOthers(agent, Mark);
    }

    public void About(string app, string target, bool onlyHere)
    {
        App = app;
        Target = target;
        OnlyHere = onlyHere;
    }

    /// One request, whatever order its arguments came in.
    public static string MarkOf(JsonObject req)
    {
        var text = Canonical(req);
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(text));
        return Convert.ToHexString(hash, 0, 12).ToLowerInvariant();
    }

    static string Canonical(JsonNode? n) => n switch
    {
        null => "null",
        JsonObject o => "{" + string.Join(",", o.OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(x => JsonSerializer.Serialize(x.Key) + ":" + Canonical(x.Value))) + "}",
        JsonArray a => "[" + string.Join(",", a.Select(Canonical)) + "]",
        _ => n.ToJsonString(),
    };

    /// One question is one agent asking one thing. An app: that app, by its key. A step: that request, with those
    /// words, in that window. Asked again, it is the same question; anything else is another.
    public string Key(AskRequest r) => r.Kind == "app"
        ? string.Join("\n", r.Agent, "app", Target)
        : string.Join("\n", r.Agent, "yes", Mark, Target, r.Title);

    /// Does this question go to the deck too? With away mode on, unless it is asked at the PC only; while the PC is
    /// used through a remote connection, any question (the person sees the PC, but can't click it from there).
    bool AwayTakes => Store.Away && !OnlyHere;
    bool GoesOut => Desk.Reaches() && (AwayTakes || Desk.RemoteNow());

    public async Task<string?> Ask(AskRequest r)
    {
        WentOut = false;
        Remotely = false;
        AnsweredAt = null;
        var pc = Inner as IAtPc;
        if (!GoesOut && pc == null) return await Inner.Ask(r);
        var key = Key(r);
        var app = App;
        if (GoesOut && Desk.Take(key) is { } kept)
        {
            AnsweredAt = Desk.LastAt;
            Store.Note(r.Agent, app, $"The person answered {(kept.Remote ? "remotely" : "from away")}{By(kept.Via)}.");
            return kept.Answer;
        }
        // Whichever comes first: a click here, or the answer from the deck. The first one settles it (once), and what
        // it brings with it (the record's line, the question here closed) is done before the asker hears the answer.
        var first = new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
        var settled = new int[1];
        var sent = new int[1];
        void Out()
        {
            if (Volatile.Read(ref settled[0]) == 1 || !Desk.Reaches() || Interlocked.Exchange(ref sent[0], 1) == 1) return;
            var remote = !AwayTakes || Desk.RemoteNow();
            Remotely = remote;
            Desk.Open(r, key, Mark, remote, pc == null ? null : pc.OnDeck);
            Desk.Wait(key, a =>
            {
                if (Interlocked.Exchange(ref settled[0], 1) == 1) return;
                AnsweredAt = Desk.LastAt;
                Store.Note(r.Agent, app, $"The person answered {(remote ? "remotely" : "from away")}{By(Desk.LastVia)}.");
                Inner.Cancel();
                first.TrySetResult(a);
            });
        }
        // A click here that didn't count: a program's, or one through a remote connection. The question goes to the
        // deck as well, where the person can answer it.
        void Refused()
        {
            Desk.Refused();
            Out();
        }
        if (GoesOut) Out();
        if (pc != null) pc.Refused += Refused;
        try
        {
            // Answered from the deck before the window here was even up: it doesn't come up.
            if (Volatile.Read(ref settled[0]) == 0)
            {
                var here = Inner.Ask(r);
                if (Volatile.Read(ref settled[0]) == 1) Inner.Cancel();
                _ = here.ContinueWith(t =>
                {
                    if (Interlocked.Exchange(ref settled[0], 1) == 0) first.TrySetResult(t.IsCompletedSuccessfully ? t.Result : null);
                }, TaskScheduler.Default);
            }
            var answer = await first.Task;
            if (Volatile.Read(ref sent[0]) == 0) return answer;
            Desk.Unwait(key);
            // Answered with a click here: the deck's copy is taken back (an answer from there already closed it). Not
            // answered: it stays open there, and its answer is kept for the same request.
            if (answer != null) Desk.Close(key, "answered_here");
            // "Asked through Flight Deck" is said only when the deck said so itself.
            WentOut = answer == null && Desk.OutNow(key);
            return answer;
        }
        finally
        {
            if (pc != null) pc.Refused -= Refused;
        }
    }

    public void Cancel() => Inner.Cancel();

    static string By(string via) => via.Length == 0 ? "" : $" ({via})";
}
