// Away mode (the Mac's Away.swift, hands plan H7b).
//
// At the PC, a question ("Let Scout use Mail?", "Scout wants to press Send") is a window that only the real mouse
// answers. Away from it the person can't click. With away mode on (a switch on this PC, off until the person turns it
// on here, and off again by itself after the time they chose) the same question also goes to their Flight Deck, which
// puts it on their phone, and the first answer counts: the click here, or the answer from there.
//
// What an answer from away can and can't do is decided here, not on the deck:
//   · an app: "Only now" or "Not now". "Always" and "Never" are kept answers, and those are given at the PC;
//   · something that can't be taken back: "Allow this once" or "Don't";
//   · what is never an agent's stays never; apps that run commands are not used at all for a task that didn't start
//     at the PC, and a question about one never leaves the PC.
// A task that came from the phone or from a schedule reaches the PC only while away mode is on.
//
// An answer may come after the agent's request stopped waiting. It is kept, for at most ten minutes from when the
// question was asked, and used once, by the same request sent again: the same step, with the same words, on the same
// window. Anything else the agent does on the PC in between that changes something takes its questions back, and so
// do the end of its run, a stop, away mode going off and a lost connection. So the yes the person gave on their phone
// is for what they were shown, and for nothing else.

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
        public string? Answer;
        public string Via = "";
        public Action<string>? Waiter;
        /// The deck said it has put it to the person (not just that it was sent).
        public bool Out;
    }

    /// To the deck: an "ask" when a question goes out, an "ask_over" when it is settled.
    public Action<JsonObject>? Send;
    /// Is there a deck to send it to, one that knows away mode?
    public Func<bool> Reaches = () => true;
    public Func<DateTime> Now = () => DateTime.UtcNow;

    readonly object _lock = new();
    readonly Dictionary<string, Asked> _asks = new();     // by the question's key (AwayAsker.Key)

    /// The questions open now, by key (a copy).
    public Dictionary<string, Asked> Asks { get { lock (_lock) return new(_asks); } }

    /// What can be answered from away.
    public static AskAnswer[] Answers(string kind) => kind == "app"
        ? new[] { new AskAnswer("not_now", "Not now"), new AskAnswer("once", "Only now") }
        : new[] { new AskAnswer("no", "Don't"), new AskAnswer("yes", "Allow this once") };

    static JsonObject Over(string id, string why) => new() { ["type"] = "ask_over", ["id"] = id, ["why"] = why };

    /// The answer that came for this question since it was asked (used once), if any.
    public (string Answer, string Via)? Take(string key)
    {
        Sweep();
        Asked? a;
        lock (_lock)
        {
            if (!_asks.TryGetValue(key, out a) || a.Answer == null) return null;
            _asks.Remove(key);
        }
        Send?.Invoke(Over(a.Id, "used"));
        return (a.Answer, a.Via);
    }

    /// The question goes out, once: asked again while it is open, nothing more is sent.
    public void Open(AskRequest r, string key, string mark)
    {
        Sweep();
        string id;
        lock (_lock)
        {
            if (_asks.ContainsKey(key)) return;
            id = "q_" + Guid.NewGuid().ToString("N")[..20];
            _asks[key] = new Asked { Id = id, Agent = r.Agent, Kind = r.Kind, Mark = mark, At = Now() };
        }
        var answers = new JsonArray();
        foreach (var a in Answers(r.Kind)) answers.Add(new JsonObject { ["id"] = a.Id, ["title"] = a.Title });
        Send?.Invoke(new JsonObject
        {
            ["type"] = "ask", ["id"] = id, ["agent"] = r.Agent, ["kind"] = r.Kind == "app" ? "app" : "yes",
            ["title"] = r.Title, ["detail"] = r.Detail, ["keep"] = (int)Keep, ["answers"] = answers,
        });
    }

    /// Somebody is waiting for this question's answer right now.
    public void Wait(string key, Action<string> waiter) { lock (_lock) if (_asks.TryGetValue(key, out var a)) a.Waiter = waiter; }

    public void Unwait(string key) { lock (_lock) if (_asks.TryGetValue(key, out var a)) a.Waiter = null; }

    /// Where the answer just handed to a waiter came from (read right after).
    public string LastVia { get; private set; } = "";

    /// An answer from the deck. Only one this question can have from away, only while it is open.
    public bool Answered(string id, string answer, string via)
    {
        Sweep();
        Action<string>? waiter;
        lock (_lock)
        {
            var hit = _asks.FirstOrDefault(x => x.Value.Id == id);
            var a = hit.Value;
            if (a == null || a.Answer != null || !Answers(a.Kind).Any(x => x.Id == answer)) return false;
            via = via.Length > 40 ? via[..40] : via;
            waiter = a.Waiter;
            if (waiter != null)
            {
                _asks.Remove(hit.Key);
                LastVia = via;
            }
            else
            {
                a.Answer = answer;
                a.Via = via;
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
        lock (_lock) foreach (var a in _asks.Values) if (a.Id == id) a.Out = true;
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
    public void Drop(string? agent = null, string why = "stopped")
    {
        List<string> keys;
        lock (_lock) keys = _asks.Where(x => agent == null || x.Value.Agent == agent).Select(x => x.Key).ToList();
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

    public async Task<string?> Ask(AskRequest r)
    {
        WentOut = false;
        if (!Store.Away || OnlyHere || !Desk.Reaches()) return await Inner.Ask(r);
        var key = Key(r);
        var app = App;
        if (Desk.Take(key) is { } kept)
        {
            Store.Note(r.Agent, app, $"The person answered from away{By(kept.Via)}.");
            return kept.Answer;
        }
        Desk.Open(r, key, Mark);
        // Whichever comes first: a click here, or the answer from away. The first one settles it (once), and what it
        // brings with it (the record's line, the question here closed) is done before the asker hears the answer.
        var first = new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
        var settled = new int[1];
        Desk.Wait(key, a =>
        {
            if (Interlocked.Exchange(ref settled[0], 1) == 1) return;
            Store.Note(r.Agent, app, $"The person answered from away{By(Desk.LastVia)}.");
            Inner.Cancel();
            first.TrySetResult(a);
        });
        // Answered from away before the window here was even up: it doesn't come up.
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
        Desk.Unwait(key);
        // Answered with a click here: the phone's copy is taken back (an answer from away already closed it). Not
        // answered: it stays open there, and its answer is kept for the same request.
        if (answer != null) Desk.Close(key, "answered_here");
        // "Asked through Flight Deck" is said only when the deck said so itself.
        WentOut = answer == null && Desk.OutNow(key);
        return answer;
    }

    public void Cancel() => Inner.Cancel();

    static string By(string via) => via.Length == 0 ? "" : $" ({via})";
}
