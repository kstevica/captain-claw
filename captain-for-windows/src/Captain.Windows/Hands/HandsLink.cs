// The channel to the person's Flight Deck (the Mac's Hands.swift, plan H3).
//
// With "Agents can use this PC" on, the app keeps one socket open to the deck it is connected to (/fd/clip/desk/ws).
// The deck sends what one of the person's own agents asks ("act"); the answer goes back ("result").
//
// The channel carries requests and answers. It decides nothing: every request passes the gate exactly as one from the
// self-test does, and there is no message that switches the PC on, answers for an app, says yes to a step, or lets a
// stopped agent again. The deck can ask for less ("stop", "cancel", "turn_over"), never for more.
//
// Live view (LiveView.cs) goes over the same socket: pictures of the window an agent works ("frame"), each answered by
// the deck ("frame_ok"), only to a deck whose welcome says it takes them.
//
// Away mode (Away.cs): with it on here, a question to the person also goes to the deck ("ask"), which puts it on their
// phone; the deck says when it is out ("ask_out") or that it doesn't have it ("ask_closed"), and brings back the first
// answer ("answer"). An answer counts only while away mode is on here, for a question this PC sent, and only one such a
// question can have from away. The deck may turn away mode off ("away_off"); no message turns it on.
//
// While the PC is used through a remote connection (RemoteControl.cs), its questions go to the deck the same way with
// away mode off ("ask" with "remote"): Windows passes the clicks such a connection brings on as a program's, so they
// don't answer the window here. An answer to one of those counts with away mode off; away mode going off leaves them.
//
// Off (the switch, no deck, no token): no socket at all.

using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Captain.Core;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public sealed class HandsLink : IDisposable
{
    public const int Protocol = 1;
    /// The longest a question to the person may stay open for one request.
    public const double LongestAsk = 45;
    /// An agent quiet this long has finished its run as far as this PC can tell.
    public const double QuietMeansOver = 600;

    public readonly HandsStore Store;
    /// Who answers the questions (a window of this app; the checks use a stand-in).
    public Func<IAsker> MakeAsker;
    /// Away mode: the questions that went out to the person's phone.
    public readonly AwayDesk Desk = new();
    /// The deck this PC is connected to knows away mode (its welcome says so): questions can go out.
    public bool DeckAway { get; private set; }
    /// Whether this PC keeps its display on is the person's choice, and only while away mode is on (the self-test
    /// turns it off: it never holds the person's display).
    public bool KeepsAwake = true;
    /// Apps counted as answered "only now" for every agent (the checks' own fixture).
    public HashSet<string> PreAllowed = new();
    /// The host's say in each new session (the pointer's travel, the frame).
    public Action<Session>? Prepare;
    public string Machine = Environment.MachineName;
    public string Version = "0";

    /// What the deck says about the Captain for Windows it hands out (its welcome's "app"), against this copy.
    public Updates Updates => _updates ??= new Updates(Version);
    Updates? _updates;
    /// The deck said something new about it.
    public event Action? UpdatesChanged;

    /// A deck's note about the app (welcome "app", who-am-I "win_app") as Updates takes it: only its plain values.
    public static Dictionary<string, object?>? AppNote(JsonNode? note)
    {
        if (note is not JsonObject o) return null;
        var d = new Dictionary<string, object?>();
        foreach (var (k, v) in o)
            if (v is JsonValue jv)
            {
                if (jv.TryGetValue<string>(out var s)) d[k] = s;
                else if (jv.TryGetValue<bool>(out var b)) d[k] = b;
            }
        return d;
    }

    public string Words { get; private set; } = "Off. No agent can reach this PC.";
    public bool Connected { get; private set; }
    /// The deck said it takes a live view's pictures.
    public bool DeckLive { get; private set; }
    /// What the requests answered so far cost, all told: window readings made and used again (each answer's
    /// `cost`, which the deck doesn't pass on). Test mode prints it for the bench.
    public (int Walks, int WalkMs, int Reused) Spent { get { lock (_lock) return _spent; } }
    (int Walks, int WalkMs, int Reused) _spent;

    /// Live view: pictures of the window an agent is working, while the person has it on (LiveOn, LivePace,
    /// LiveKeep: their choices, the host's to say).
    public readonly LiveView Live = new();
    public Func<bool> LiveOn = () => false;
    public Func<double> LivePace = () => 1;
    public Func<int> LiveKeep = () => 10;
    bool _denied;
    bool _waiting;
    public event Action? Changed;

    string _base = "";
    string _token = "";
    ClientWebSocket? _ws;
    int _generation;
    int _retries;
    DateTime _lastHeard = DateTime.Now;
    bool _lastLocked;
    readonly object _lock = new();
    readonly SemaphoreSlim _sendLock = new(1, 1);
    readonly HashSet<string> _pending = new();
    readonly HashSet<string> _dropped = new();
    readonly Dictionary<string, DateTime> _lastAsked = new();
    readonly Dictionary<string, Session> _sessions = new();
    readonly Dictionary<string, Task> _queues = new();
    readonly Dictionary<string, string> _current = new();
    readonly System.Threading.Timer _beat;
    readonly System.Threading.Timer _watch;

    public HandsLink(HandsStore store, Func<IAsker> makeAsker)
    {
        Store = store;
        MakeAsker = makeAsker;
        store.OnChanged += _ => Reconnect();
        store.StoppedChanged += list =>
        {
            Send(new JsonObject { ["type"] = "stopped", ["agents"] = J.Arr(list) });
            foreach (var agent in list) Desk.Drop(agent);
            Live.Poke();
        };
        // Away mode on or off (or its time over): the deck hears it, and the display is kept on if asked.
        store.AwayChanged += AwayChanged;
        Desk.Send = m => Send(m);
        Desk.Reaches = () => Connected && DeckAway;
        Desk.RemoteConnection = RemoteControl.On;
        store.WorkingChanged += _ =>
        {
            SendState();
            Live.Poke();
        };
        Live.Want = LiveTarget;
        Live.Send = SendNow;
        Live.Wanted = () => Store.On && Connected && DeckLive && LiveOn();
        Live.Pace = () => LivePace();
        Live.Keep = () => LiveKeep();
        Changed += Live.Poke;
        store.AgentStopped += slug =>
        {
            Session? s;
            lock (_lock) s = _sessions.GetValueOrDefault(slug);
            if (s == null) return;
            s.Gate.Asker.Cancel();
            s.Gate.Release();
        };
        _beat = new System.Threading.Timer(_ => Beat(), null, 20_000, 20_000);
        // Locked or unlocked: the deck hears it, so an agent is told before it asks.
        if (KeepsAwake && store.Away && store.AwayKeepAwake) AwayPower.Shared.Set(true);      // kept across a restart
        _watch = new System.Threading.Timer(_ =>
        {
            var locked = Lock.IsLocked();
            if (locked == _lastLocked) return;
            _lastLocked = locked;
            SendState();
        }, null, 2000, 2000);
    }

    void AwayChanged()
    {
        if (!Store.Away) Desk.Drop(why: "away_off", awayOnly: true);
        if (KeepsAwake) AwayPower.Shared.Set(Store.Away && Store.AwayKeepAwake);
        SendState();
        Changed?.Invoke();
    }

    public void Dispose()
    {
        Store.AwayChanged -= AwayChanged;
        if (KeepsAwake) AwayPower.Shared.Set(false);
        Live.Dispose();
        _beat.Dispose();
        _watch.Dispose();
        lock (_lock)
        {
            _generation++;
            _ws?.Abort();
            _ws = null;
        }
        DropSessions();
    }

    void SetState(string words, bool connected, bool waiting = false)
    {
        Words = words;
        Connected = connected;
        _waiting = waiting;
        Changed?.Invoke();
    }

    /// Where the deck is and this PC's token for it ("" or null: none).
    public void Configure(string baseUrl, string? token)
    {
        token ??= "";
        baseUrl = baseUrl.TrimEnd('/');
        if (baseUrl == _base && token == _token && (Connected || _waiting)) return;
        // Another deck, or none: what the last one said about the app is not this one's word.
        if (baseUrl != _base)
        {
            Updates.Forget();
            UpdatesChanged?.Invoke();
        }
        _base = baseUrl;
        _token = token;
        _denied = false;
        Reconnect();
    }

    Uri? Address
    {
        get
        {
            if (!Uri.TryCreate(_base, UriKind.Absolute, out var u)) return null;
            var b = new UriBuilder(u) { Scheme = u.Scheme == "https" ? "wss" : "ws" };
            b.Path = b.Path.TrimEnd('/') + "/fd/clip/desk/ws";
            return b.Uri;
        }
    }

    /// Close what is open and, if the person lends this PC, connect.
    public void Reconnect()
    {
        int gen;
        lock (_lock)
        {
            _generation++;
            _ws?.Abort();
            _ws = null;
            gen = _generation;
        }
        Desk.Forget();          // the deck closes its copies when the old connection ends
        DeckAway = false;
        if (!Store.On)
        {
            SetState("Off. No agent can reach this PC.", false);
            DropSessions();
            return;
        }
        if (_denied) return;
        if (_token.Length == 0 || Address == null)
        {
            SetState("This PC isn't connected to a Flight Deck yet (Settings › Flight Deck).", false);
            return;
        }
        if (!_waiting) SetState("Connecting to Flight Deck…", false);
        _ = Task.Run(() => Connect(gen));
    }

    static JsonNode? WorkingJson(Working? w) => w == null ? null : new JsonObject { ["agent"] = w.Agent, ["app"] = w.App, ["paused"] = w.Paused };

    async Task Connect(int gen)
    {
        var ws = new ClientWebSocket();
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            await ws.ConnectAsync(Address!, cts.Token);
        }
        catch (Exception e)
        {
            ws.Dispose();
            if (gen == _generation) Lost(e is OperationCanceledException ? "the deck isn't answering" : "the deck isn't answering");
            return;
        }
        lock (_lock)
        {
            if (gen != _generation)
            {
                ws.Abort();
                return;
            }
            _ws = ws;
            _lastHeard = DateTime.Now;
        }
        _lastLocked = Lock.IsLocked();
        // "away": whether away mode is on here (the deck refuses a task that didn't start at the PC while it is off).
        // "files": this app can pass files (whether it does is the person's switch, asked here).
        Send(new JsonObject
        {
            ["type"] = "hello", ["token"] = _token, ["machine"] = Machine, ["os"] = "windows", ["version"] = Version,
            ["protocol"] = Protocol, ["stopped"] = J.Arr(Store.Stopped), ["working"] = WorkingJson(Store.Working), ["locked"] = _lastLocked,
            ["away"] = Store.Away, ["files"] = true,
        });
        var why = "the connection closed";
        try
        {
            var buffer = new byte[64 * 1024];
            while (gen == _generation)
            {
                var text = await Receive(ws, buffer);
                if (text == null) break;
                _lastHeard = DateTime.Now;
                Handle(text);
            }
        }
        catch (Exception e)
        {
            why = e is WebSocketException ? "the deck isn't answering" : e.Message.Split('\n')[0];
        }
        if (gen == _generation) Lost(why);
    }

    static async Task<string?> Receive(ClientWebSocket ws, byte[] buffer)
    {
        using var ms = new MemoryStream();
        while (true)
        {
            var r = await ws.ReceiveAsync(buffer, CancellationToken.None);
            if (r.MessageType == WebSocketMessageType.Close) return null;
            ms.Write(buffer, 0, r.Count);
            if (ms.Length > 32 * 1024 * 1024) return null;
            if (r.EndOfMessage) return r.MessageType == WebSocketMessageType.Text ? Encoding.UTF8.GetString(ms.ToArray()) : "";
        }
    }

    /// The runs this PC was carrying are over: questions are taken back, the frame comes off, and an app allowed "only
    /// now" has to be asked for again.
    void EndRuns(IEnumerable<string>? slugs = null)
    {
        List<(string, Session)> list;
        lock (_lock) list = _sessions.Where(x => slugs == null || slugs.Contains(x.Key)).Select(x => (x.Key, x.Value)).ToList();
        foreach (var (slug, s) in list)
        {
            if (slugs == null) s.Gate.Asker.Cancel();
            s.Gate.Release();
            lock (s.Gate.Once)
            {
                s.Gate.Once.Clear();
                s.Gate.Once.UnionWith(PreAllowed);
            }
            s.TurnOver();
            Desk.Drop(slug, "run_over");       // an answer is for the run that asked
            Live.RunOver(slug);
            lock (_lock) _lastAsked.Remove(slug);
        }
    }

    void Lost(string why)
    {
        lock (_lock)
        {
            _ws = null;
            // Nobody waits any more for what was asked over that connection.
            _dropped.UnionWith(_pending);
        }
        DeckAway = false;
        EndRuns();
        Desk.Drop(why: "lost");        // no answer can come back over a connection that is gone
        if (_denied || !Store.On || _token.Length == 0) return;
        _retries++;
        SetState($"Not connected to Flight Deck ({why}). Trying again…", false, waiting: true);
        var gen = _generation;
        var delay = Math.Min(60, Math.Pow(2, Math.Min(_retries, 6)));
        _ = Task.Delay(TimeSpan.FromSeconds(delay)).ContinueWith(_ =>
        {
            if (gen == _generation) Reconnect();
        });
    }

    /// Every 20 s: say we're here; a deck silent for a minute is gone.
    void Beat()
    {
        var now = DateTime.Now;
        List<string> quiet;
        lock (_lock) quiet = _lastAsked.Where(x => (now - x.Value).TotalSeconds > QuietMeansOver && !_current.ContainsKey(x.Key)).Select(x => x.Key).ToList();
        if (quiet.Count > 0) EndRuns(quiet);
        if (Store.AwayTick()) Desk.Drop(why: "away_off", awayOnly: true);
        Desk.Sweep();
        ClientWebSocket? ws;
        lock (_lock) ws = _ws;
        if (ws == null) return;
        if ((now - _lastHeard).TotalSeconds > 65)
        {
            lock (_lock)
            {
                _generation++;
                _ws?.Abort();
            }
            Lost("the deck went quiet");
            return;
        }
        Send(new JsonObject { ["type"] = "ping" });
    }

    void SendState() => Send(new JsonObject
    {
        ["type"] = "state", ["working"] = WorkingJson(Store.Working), ["locked"] = Lock.IsLocked(), ["away"] = Store.Away,
    });

    void Send(JsonObject message) => SendNow(message);

    /// The message goes out; false when there is no connection to send it on.
    bool SendNow(JsonObject message)
    {
        ClientWebSocket? ws;
        lock (_lock) ws = _ws;
        if (ws == null) return false;
        var bytes = Encoding.UTF8.GetBytes(message.ToJsonString());
        _ = Task.Run(async () =>
        {
            await _sendLock.WaitAsync();
            try { await ws.SendAsync(bytes, WebSocketMessageType.Text, true, CancellationToken.None); }
            catch { }
            finally { _sendLock.Release(); }
        });
        return true;
    }

    /// The window an agent is working now, for a stream to show (GoLive.cs).
    public Captain.Core.Stream.GoLiveRules.Target? WorkingPlace()
    {
        if (Store.Working is not { } w) return null;
        foreach (var g in Gates)
            if (g.Agent == w.Agent && g.WorkingWindow != IntPtr.Zero && g.WorkingPid != 0)
                return new Captain.Core.Stream.GoLiveRules.Target(g.WorkingPid, g.WorkingWindow, w.App);
        return null;
    }

    /// The window to picture for the live view: the one an agent is working now, while it works and nobody else
    /// does (not paused by the person's own hand, not stopped, the screen not locked).
    LiveView.Target? LiveTarget()
    {
        if (Lock.IsLocked()) return null;
        var stopped = Store.Stopped;
        foreach (var g in Gates)
        {
            var win = g.WorkingWindow;
            if (win == IntPtr.Zero || g.Paused || stopped.Contains(g.Agent) || !Native.IsWindow(win)) continue;
            return new LiveView.Target(g.Agent, win, g.WorkingName);
        }
        return null;
    }

    // ── What the deck says ──

    void Handle(string text)
    {
        JsonObject? msg;
        try { msg = JsonNode.Parse(text) as JsonObject; } catch (JsonException) { return; }
        if (msg == null) return;
        switch (J.S(msg, "type"))
        {
            case "welcome":
                _retries = 0;
                DeckLive = J.B(msg, "live") == true;
                DeckAway = J.B(msg, "away") == true;
                var who = J.S(msg, "user") ?? "";
                SetState("Connected to Flight Deck" + (who.Length == 0 ? "." : $" as {who}."), true);
                Updates.Heard(AppNote(msg["app"]));
                UpdatesChanged?.Invoke();
                break;
            case "frame_ok":
                Live.Heard(msg);
                break;
            case "denied":
                // The token was removed on the deck: no retry until the PC is connected again.
                _denied = true;
                lock (_lock)
                {
                    _generation++;
                    _ws?.Abort();
                    _ws = null;
                }
                SetState("Flight Deck doesn't know this PC any more — connect it again (Settings › Flight Deck).", false);
                break;
            case "act":
                Act(msg);
                break;
            case "cancel":
                // The deck stopped waiting for that request: a question it has open is taken back, and the request
                // itself is dropped (not started, or stopped before its next step).
                if (J.S(msg, "id") is { } id)
                {
                    Session? s = null;
                    lock (_lock)
                    {
                        if (!_pending.Contains(id)) break;
                        _dropped.Add(id);
                        var slug = _current.FirstOrDefault(x => x.Value == id).Key;
                        if (slug != null) s = _sessions.GetValueOrDefault(slug);
                    }
                    s?.Gate.Asker.Cancel();
                }
                break;
            case "turn_over":
                if ((msg["agent"] as JsonObject) is { } a && J.S(a, "slug") is { } over)
                {
                    bool has;
                    lock (_lock) has = _sessions.ContainsKey(over);
                    if (has) EndRuns(new[] { over });
                }
                break;
            case "stop":
                // The person, from the deck. (There is no message that lets an agent again.)
                var who2 = J.S(msg, "agent") ?? "";
                if (who2.Length == 0) Store.StopAll(); else Store.Stop(who2);
                Desk.Drop(who2.Length == 0 ? null : who2);
                break;
            case "ask_out":
                if (J.S(msg, "id") is { } outId) Desk.IsOut(outId);
                break;
            case "moved_on":
                // The agent went on to change something in the person's browser: what it asked here is over, a kept
                // answer included.
                if (J.S(msg, "agent") is { Length: > 0 } movedOn) Desk.Drop(movedOn, "moved_on");
                break;
            case "ask_closed":
                // The deck doesn't have that question (any more): it isn't out on the person's phone.
                if (J.S(msg, "id") is { } closedId) Desk.Closed(closedId);
                break;
            case "away_off":
                // The person, from the deck: away mode goes off. (No message turns it on.)
                if (Store.AwayUntil != null) Store.SetAway(false);
                break;
            case "answer":
                // The person, from away, through the deck: counted only for a question this PC sent, with an answer
                // that question can have from away, while away mode is on here or for a question that went out
                // because of a remote connection (Away.cs).
                if (J.S(msg, "id") is { } answerId && J.S(msg, "answer") is { } answer)
                    Desk.Answered(answerId, answer, J.S(msg, "via") ?? "", away: Store.Away);
                break;
        }
    }

    /// The person said go on for that agent (the label on the window, Settings, the tray menu).
    public void GoOn(string slug)
    {
        Session? s;
        lock (_lock) s = _sessions.GetValueOrDefault(slug);
        s?.Gate.GoOn();
    }

    public void GoOnAll()
    {
        List<Session> all;
        lock (_lock) all = _sessions.Values.ToList();
        foreach (var s in all) s.Gate.GoOn();
    }

    public IEnumerable<HandsGate> Gates
    {
        get
        {
            lock (_lock) return _sessions.Values.Select(s => s.Gate).ToList();
        }
    }

    Session SessionFor(string slug)
    {
        lock (_lock)
        {
            if (_sessions.TryGetValue(slug, out var have)) return have;
            var gate = new HandsGate(Store, slug, new AwayAsker(MakeAsker(), Desk, Store), new List<string> { _base }) { Locked = Lock.IsLocked };
            lock (gate.Once) gate.Once.UnionWith(PreAllowed);
            var s = new Session(gate);
            Prepare?.Invoke(s);
            InputWatch.Add(gate);
            _sessions[slug] = s;
            return s;
        }
    }

    void DropSessions()
    {
        List<Session> all;
        lock (_lock)
        {
            all = _sessions.Values.ToList();
            _sessions.Clear();
            _queues.Clear();
            _current.Clear();
        }
        foreach (var s in all)
        {
            s.Gate.Asker.Cancel();
            s.Gate.Release();
            s.Dispose();
        }
    }

    /// A request from the deck, fitted to this PC: a picture travels in the answer (no file is written here, and no
    /// path of the agent's choosing is used).
    public static void Fit(JsonObject req)
    {
        if (J.S(req, "action") == "shot")
        {
            req.Remove("path");
            req["inline"] = true;
        }
        if (req["steps"] is JsonArray steps)
            foreach (var step in steps)
                if (step is JsonObject o) Fit(o);
    }

    void Act(JsonObject msg)
    {
        var id = J.S(msg, "id");
        var action = J.S(msg, "action");
        if (id == null || action == null) return;
        var agent = msg["agent"] as JsonObject;
        var slug = agent != null ? J.S(agent, "slug") ?? "" : "";
        if (slug.Length == 0)
        {
            Send(new JsonObject { ["type"] = "result", ["id"] = id, ["ok"] = false, ["code"] = "bad_request", ["error"] = "The request doesn't say which agent it is for." });
            return;
        }
        if (agent != null && J.S(agent, "name") is { Length: > 0 } name) Store.NameAgent(slug, name);
        var req = msg["args"] is JsonObject args ? (JsonObject)args.DeepClone() : new JsonObject();
        req["action"] = action;
        Fit(req);
        // A file rides beside the agent's arguments, never in them.
        req.Remove("_file");
        if (action == "put_file" && msg["file"] is JsonObject file)
        {
            req["_file"] = J.S(file, "data");
            req["name"] = J.S(file, "name");
        }
        var wait = J.D(msg, "wait") ?? 50;
        // Where the task came from when it didn't start at the PC: the deck's to say, never the agent's.
        var from = J.S(msg, "from") is { Length: > 0 } f ? (f.Length > 60 ? f[..60] : f) : null;
        var s = SessionFor(slug);
        lock (_lock)
        {
            var before = _queues.GetValueOrDefault(slug) ?? Task.CompletedTask;
            _pending.Add(id);
            _lastAsked[slug] = DateTime.Now;
            // One request of an agent at a time, in the order they came.
            _queues[slug] = Task.Run(async () =>
            {
                try { await before; } catch { }
                try
                {
                    lock (_lock)
                    {
                        if (_dropped.Contains(id)) return;      // the deck gave up on it before its turn came
                        _current[slug] = id;
                    }
                    s.Gate.AskTimeout = Math.Max(5, Math.Min(LongestAsk, wait - 8));
                    s.Gate.Remote = from;
                    s.Dropped = () => { lock (_lock) return _dropped.Contains(id); };
                    JsonObject outObj;
                    try { outObj = await s.Run(req); }
                    catch (Exception e) { outObj = new JsonObject { ["ok"] = false, ["code"] = "error", ["say"] = e.Message.Split('\n')[0] }; }
                    s.Dropped = null;
                    bool gone;
                    lock (_lock)
                    {
                        if (outObj["cost"] is JsonObject cost)
                            _spent = (_spent.Walks + (J.I(cost, "walks") ?? 0), _spent.WalkMs + (J.I(cost, "walk_ms") ?? 0),
                                      _spent.Reused + (J.I(cost, "reused") ?? 0));
                        if (_current.GetValueOrDefault(slug) == id) _current.Remove(slug);
                        _lastAsked[slug] = DateTime.Now;
                        gone = _dropped.Contains(id);
                    }
                    if (!gone) Send(OutlineText.Result(id, outObj));
                }
                finally
                {
                    lock (_lock)
                    {
                        _pending.Remove(id);
                        _dropped.Remove(id);
                    }
                }
            });
        }
    }
}
