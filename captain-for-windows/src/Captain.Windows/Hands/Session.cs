// What an agent can ask of this PC, and the answers (the Mac's Acts.swift). One request is a JSON object
// ({"action": "press", "ref": "e12"}); the answer says in words what was done, which way, and what changed in the
// window. Every request passes the gate first (Captain.Core.Hands.HandsGate): the person's switch, their answer for
// the app, the never list, a yes before what can't be taken back.
//
// This file: the session, the looking (apps, look, find), wait and batch, and how an act's effects are read.
// Session.Acts.cs holds the acts, Session.Risk.cs what makes one need a yes, Session.Front.cs the window in front.
//
// Windows differs from the Mac in one thing that shapes the rest: keys and real clicks go to the window in front and
// nowhere else. A step that needs them brings its window forward (when the person lets windows come forward and
// isn't typing), checks before every few keys that it is still in front, and otherwise says why in words.

using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Captain.Core.Hands;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

/// A step that was done.
public sealed record Done(string Say, string Way = "", bool Unsure = false, JsonObject? Extra = null, string? Log = null);

/// Reading a request's fields.
public static class J
{
    public static string? S(JsonObject r, string k) =>
        r[k] is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    public static bool? B(JsonObject r, string k) =>
        r[k] is JsonValue v && v.TryGetValue<bool>(out var b) ? b : null;

    public static double? D(JsonObject r, string k)
    {
        if (r[k] is not JsonValue v) return null;
        if (v.TryGetValue<double>(out var d)) return d;
        if (v.TryGetValue<int>(out var i)) return i;
        if (v.TryGetValue<long>(out var l)) return l;
        if (v.TryGetValue<decimal>(out var m)) return (double)m;
        if (v.TryGetValue<string>(out var s) && double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var p)) return p;
        return null;
    }

    public static int? I(JsonObject r, string k) => D(r, k) is { } d && Math.Abs(d - Math.Round(d)) < 1e-9 ? (int)Math.Round(d) : null;

    public static JsonArray Arr(IEnumerable<string> items) => new(items.Select(s => (JsonNode?)JsonValue.Create(s)).ToArray());
}

public sealed partial class Session : IDisposable
{
    public const int MaxSteps = 10;
    /// Requests that change nothing.
    public static readonly HashSet<string> Reads = new() { "apps", "look", "find", "see", "wait", "shot" };
    /// Acts whose refusal or doing goes in the record.
    public static readonly HashSet<string> ActNames = new()
    {
        "press", "tick", "set_text", "type", "keys", "menu", "select", "scroll", "zoom", "drag", "drop", "show", "open", "clipboard", "get_file", "put_file",
    };
    /// Refusals that are the person's rules, worth a line in the record whatever was asked.
    public static readonly HashSet<string> Ruled = new()
    {
        "never", "not_allowed", "stopped", "switched_off", "paused", "refused", "no_answer", "alone", "secret", "unknown_page",
        "locked", "away_off", "asked", "admin",
    };
    public static readonly Dictionary<string, string> RecordWords = new()
    {
        ["never"] = "Refused: that is never an agent's.", ["not_allowed"] = "Refused: the person doesn't let it use that app.",
        ["stopped"] = "Refused: the person stopped it.", ["switched_off"] = "Refused: agents can't use this PC.",
        ["paused"] = "Paused: the person is using the window.", ["refused"] = "The person said no.",
        ["no_answer"] = "The person didn't answer.", ["alone"] = "Refused: a step that needs a yes was inside a batch.",
        ["secret"] = "Refused: a secret is never read or typed.", ["unknown_page"] = "Refused: the page couldn't be told.",
        ["away_off"] = "Refused: the task didn't start at the PC, and away mode is off.",
        ["asked"] = "The person was asked, here and through Flight Deck, and hasn't answered yet.",
        ["locked"] = "Refused: the screen is locked.", ["dropped"] = "nobody was waiting for it any more.",
        ["admin"] = "Refused: that app runs as administrator.",
    };
    public const string DroppedSay = "Not done: nobody was waiting for this request any more.";

    public readonly HandsGate Gate;
    public readonly RefTable Refs = new();
    /// The clipboard (the self-test uses one of its own, never the person's).
    public IBoard Board = new SystemBoard();
    /// The pointer way takes the person's pointer and the front for a moment.
    public bool AllowPointer = true;
    /// Is the person typing, or holding a mouse button, just now? (The self-test answers for them.)
    public Func<bool> PersonBusy = Input.PersonIsBusy;
    /// True once nobody waits for the request being run (the deck gave up, or the connection went): a batch stops
    /// before its next step, a wait stops waiting, typing stops.
    public Func<bool>? Dropped;
    /// The agent's pointer, seen travelling to a click (the overlay draws it): true when it got there.
    public Func<Native.POINT, string, Func<bool>, Task<bool>>? Travel;
    /// The agent's pointer can go.
    public Action? PointerDone;
    /// The app's windows, read anew: the self-test can narrow them.
    public Func<int, List<IntPtr>> WindowsOf = Apps.WindowsOf;

    int? _currentPid;
    string _lastApp = "";
    string _lastExe = "";
    int _walks;
    double _walkMs;
    /// Readings used again instead of reading the window (a request's cost).
    int _reused;
    readonly Dictionary<IntPtr, (List<string> Lines, DateTime At)> _baselines = new();

    /// The app's own change signals, window by window (Signals.cs).
    readonly Signals _signals = new();
    /// The last reading of each window, of each kind, with the count of its app's signals from before it was made.
    sealed record KeptOutline(Outline Outline, bool All, bool Assign, DateTime At, long Ever);
    readonly Dictionary<IntPtr, List<KeptOutline>> _readings = new();
    /// How long a reading is used again when the app has signalled nothing.
    public const double KeptFor = 6;

    /// What the agent has been told of each window: its last look, brought up to date by what each act answered. A
    /// later look answers with the difference.
    sealed class Told
    {
        public List<string> Lines = new();
        public DateTime FullAt;
        public DateTime At;
        public bool All;
    }

    readonly Dictionary<IntPtr, Told> _told = new();
    /// A whole outline given this long ago is taken as still known to the agent.
    public const double ToldFor = 240;
    /// An outline shorter than this is always given whole.
    public const int ShortFrom = 12;
    /// While a batch runs: each window its steps touched, as it read before the first of them.
    Dictionary<IntPtr, List<string>>? _batchBefore;
    readonly List<IntPtr> _batchOrder = new();
    /// Windows looked at before: only a first look waits for a page to fill in.
    readonly HashSet<IntPtr> _seen = new();
    /// Windows whose pages were woken: Chromium (WebView2, Edge, Electron) builds a page's tree only when asked the
    /// way screen readers ask (Web.cs), and an app with a page inside it otherwise shows an empty pane there.
    readonly HashSet<IntPtr> _woken = new();
    /// The window where text or keys last went, by app: where the agent has been typing.
    readonly Dictionary<int, IntPtr> _typedIn = new();

    public const int MaxChanged = 30;

    public Session(HandsGate gate)
    {
        Gate = gate;
    }

    // ── One request ──

    public async Task<JsonObject> Run(JsonObject req, bool inBatch = false)
    {
        var clock = Stopwatch.StartNew();
        JsonObject outObj;
        var action = J.S(req, "action") ?? "";
        if (!inBatch)
        {
            // Away mode: a question asked for another request of this agent's is over once it goes on to change
            // something.
            (Gate.Asker as AwayAsker)?.Step(Gate.Agent, req, acts: !Reads.Contains(action));
            _walks = 0;
            _walkMs = 0;
            _reused = 0;
        }
        try
        {
            Gate.General();
            _lastApp = "";
            _lastExe = "";
            // An app the person hasn't answered for yet: ask them, then do it.
            var asked = 0;
            while (true)
            {
                try
                {
                    outObj = await Dispatch(action, req, inBatch);
                    break;
                }
                catch (NeedAnswer need)
                {
                    asked++;
                    if (asked > 2) throw new Fail("no_answer", $"The person hasn't answered for {need.Name}.");
                    await Gate.Settle(need);
                }
            }
            if (outObj["ok"] == null) outObj["ok"] = true;
            // What must be true after it.
            JsonObject? after = req["then"] switch
            {
                JsonObject o => (JsonObject)o.DeepClone(),
                JsonValue v when v.TryGetValue<string>(out var s) && s.Length > 0 => new JsonObject { ["text"] = s },
                _ => null,
            };
            if (outObj["ok"]?.GetValue<bool>() == true && after != null)
            {
                if (after["timeout"] == null) after["timeout"] = 2.0;
                if (after["app"] == null && J.S(req, "app") is { } app) after["app"] = app;
                try
                {
                    var w = await Wait(after);
                    outObj["then"] = w["say"]?.DeepClone();
                }
                catch (Fail f)
                {
                    outObj["ok"] = false;
                    outObj["code"] = "then_failed";
                    outObj["say"] = (J.S(outObj, "say") ?? "") + " But what should follow didn't: " + f.Say;
                }
            }
        }
        catch (Fail f)
        {
            outObj = new JsonObject { ["ok"] = false, ["code"] = f.Code, ["say"] = f.Say };
            if (f.Url.Length > 0) outObj["url"] = f.Url;
        }
        catch (Exception e)
        {
            outObj = new JsonObject { ["ok"] = false, ["code"] = "error", ["say"] = e.Message.Split('\n')[0] };
        }
        // The record: what was done, in plain words; never what was typed.
        var ok = outObj["ok"]?.GetValue<bool>() == true;
        var code = J.S(outObj, "code") ?? "";
        string? record = null;
        if (action == "batch")
        {
            var total = (req["steps"] as JsonArray)?.Count ?? 0;
            var ran = outObj["steps"] as JsonArray ?? new JsonArray();
            if (ok) record = $"Did {total} steps.";
            else if (ran.Count == 0) record = RecordWords.GetValueOrDefault(code) ?? $"Couldn't run the steps ({code}).";
            else
            {
                var why = (ran[^1] as JsonObject) is { } last ? J.S(last, "code") ?? "" : "";
                record = $"Stopped at step {ran.Count} of {total}" + (why.Length == 0 ? "." : ": " + (RecordWords.GetValueOrDefault(why) ?? $"it couldn't be done ({why})."));
            }
        }
        else if (ok && ActNames.Contains(action) && J.S(outObj, "way") != "none")
        {
            record = J.S(outObj, "log") ?? J.S(outObj, "say") ?? action;
            Gate.Store.Note(Gate.Agent, _lastApp, record);
        }
        else if (!ok && Ruled.Contains(code))
        {
            record = RecordWords.GetValueOrDefault(code) ?? code;
            Gate.Store.Note(Gate.Agent, _lastApp, J.S(outObj, "say") ?? code, refused: true);
        }
        else if (!ok && ActNames.Contains(action))
        {
            record = $"Couldn't {action.Replace('_', ' ')} ({code}).";
            Gate.Store.Note(Gate.Agent, _lastApp, record, refused: true);
        }
        outObj.Remove("log");
        if (record != null) outObj["record"] = record;
        if (_lastApp.Length > 0) outObj["in_app"] = _lastApp;
        if (_lastExe.Length > 0) outObj["in_exe"] = _lastExe;
        outObj["action"] = action;
        outObj["ms"] = (int)clock.ElapsedMilliseconds;
        if (!inBatch) outObj["cost"] = new JsonObject { ["walks"] = _walks, ["walk_ms"] = (int)_walkMs, ["reused"] = _reused };
        return outObj;
    }

    Task<JsonObject> Dispatch(string action, JsonObject req, bool inBatch) => action switch
    {
        "apps" => Task.FromResult(ListApps(req)),
        "look" => Look(req),
        "find" => Find(req),
        "press" => Press(req),
        "tick" => Tick(req),
        "set_text" => SetText(req),
        "type" => TypeText(req),
        "keys" => Keys(req),
        "menu" => Menu(req),
        "select" => Select(req),
        "scroll" => Scroll(req),
        "show" => Show(req),
        "open" => Open(req),
        "wait" => Wait(req),
        "clipboard" => Task.FromResult(Clipboard(req)),
        "batch" => inBatch ? throw new Fail("bad_request", "A batch can't hold a batch.") : Batch(req),
        "see" => See(req),
        "shot" => Shot(req),
        "zoom" => Zoom(req),
        "drag" => Drag(req),
        "drop" => Drop(req),
        "get_file" => GetFile(req),
        "put_file" => Task.FromResult(PutFile(req)),
        _ => throw new Fail("bad_request",
            $"No action “{action}”. There are: apps, look, find, see, shot, press, tick, set_text, type, keys, menu, select, scroll, zoom, drag, drop, show, open, wait, clipboard, get_file, put_file, batch."),
    };

    // ── Which app, which window, which element ──

    static Fail Admin(RunningApp app) => new("admin",
        $"{app.Name} runs as administrator, and Captain for Windows doesn't: Windows keeps an app that isn't from reading or working an administrator's windows. An agent can't use it. The person can do it themself, or tell you what it shows.");

    /// Every way to an app goes through here: the gate says whether this agent may use it.
    RunningApp Make(RunningApp app)
    {
        _lastApp = app.Name;
        _lastExe = app.Exe;
        if (NeverList.Why(app.Facts(), Gate.Store.Terminals) == null && !Apps.SelfElevated && Apps.Elevated(app.Pid)) throw Admin(app);
        Gate.Admit(app.Facts(), app.Key);
        _currentPid = app.Pid;
        return app;
    }

    RunningApp AppOf(int pid) => Apps.Of(pid) is { } a ? Make(a) : throw new Fail("gone", "That app has quit.");

    RunningApp TargetApp(JsonObject req)
    {
        if (J.S(req, "app") is { Length: > 0 } id)
        {
            var app = Apps.Find(id) ?? throw new Fail("not_found", $"No running app “{id}”. apps lists what's open; open starts one.");
            return Make(app);
        }
        if (_currentPid is int p && Apps.Of(p) is { } cur) return Make(cur);
        var fg = Native.Root(Native.GetForegroundWindow());
        if (fg != IntPtr.Zero)
        {
            var pid = Apps.PidOf(fg);
            if (pid != Apps.OwnPid && Apps.Of(pid) is { } front) return Make(front);
        }
        throw new Fail("not_found", "No app to work in: name one (app).");
    }

    public static string Title(IntPtr win) => Native.WindowTitle(win);

    IntPtr Window(RunningApp t, JsonObject req)
    {
        var all = WindowsOf(t.Pid);
        if (J.I(req, "window") is int n)
        {
            if (n < 1 || n > all.Count) throw new Fail("not_found", $"{t.Name} has {all.Count} windows; there is no window {n}.");
            return all[n - 1];
        }
        if (J.S(req, "window") is { Length: > 0 } s)
        {
            var want = OutlineText.Norm(s);
            var titles = all.Select(Title).ToList();
            var i = titles.FindIndex(x => OutlineText.Norm(x) == want);
            if (i < 0) i = titles.FindIndex(x => OutlineText.Norm(x).Contains(want));
            if (i >= 0) return all[i];
            var have = string.Join(", ", titles.Where(x => x.Length > 0).Take(8).Select(x => $"“{x}”"));
            throw new Fail("not_found", $"{t.Name} has no window “{s}”." + (have.Length == 0 ? "" : $" It has: {have}."));
        }
        var fg = Native.Root(Native.GetForegroundWindow());
        if (all.Contains(fg)) return fg;
        if (all.Count > 0) return all[0];
        throw new Fail("no_window", $"{t.Name} has no window open.");
    }

    /// The gate for a window: the never list by what the window is (the Run dialog, a security page), the deck's pages,
    /// the person's own hand on it.
    void Enter(RunningApp t, IntPtr win, Use use)
    {
        var facts = t.Facts(win);
        if (win != IntPtr.Zero && NeverList.Why(facts, Gate.Store.Terminals) is { } why) throw new Fail("never", why);
        var urls = facts.Address.Length > 0 && HandsGate.IsWeb(facts.Address) ? new[] { facts.Address } : Array.Empty<string>();
        if (facts.Address.Length > 0 && Gate.ShowsDeck(facts.Address)) urls = new[] { facts.Address };
        Gate.Enter(win, t.Pid, t.Name, urls, Apps.IsBrowser(t.Exe), use);
    }

    static readonly Fail DeckNow = new("never", "That window shows the person's Flight Deck. An agent never reads or works the deck's own pages (it would be answering itself).");

    /// Read a window (or a part of one). A window that shows the person's Flight Deck is refused: nothing of it is kept.
    Outline WalkWindow(IntPtr win, bool all = false, bool assign = true, UIA.IUIAutomationElement? root = null)
    {
        // The app's signals are counted from before the reading: one that comes during it makes it old.
        var ever = root == null ? _signals.Ever(win) : null;
        var clock = Stopwatch.StartNew();
        try
        {
            if (root == null && _woken.Add(win) && Web.Wake(win) > 0) Thread.Sleep(400);
            var el = root ?? Uia.FromHandle(win);
            var o = Outline.Walk(el, win, all, budget: all ? 4.0 : 2.5, maxNodes: all ? 20_000 : 8000, minimized: Native.IsIconic(win));
            // The page a browser's window shows, as its address bar reads now.
            foreach (var e in o.Items)
            {
                if (e.Type != Uia.Type.Edit) continue;
                if (AddressBar.LooksLikeAddress(e.Label, e.Value) is { } address && Gate.ShowsDeck(address))
                {
                    _readings.Remove(win);
                    throw DeckNow;
                }
            }
            if (assign) o.AssignRefs(Refs, Apps.PidOf(win), win);
            // Kept for the next step, unless it holds a page (a page doesn't always say it changed) or wasn't read to
            // the end.
            if (root == null)
            {
                var mine = _readings.GetValueOrDefault(win)?.Where(x => x.All != all || x.Assign != assign).ToList() ?? new();
                if (ever is { } n && !o.SawWeb && !o.HitDeadline) mine.Add(new KeptOutline(o, all, assign, DateTime.Now, n));
                if (mine.Count > 0) _readings[win] = mine; else _readings.Remove(win);
                if (_readings.Count > 24)
                    foreach (var k in _readings.Where(x => x.Value.All(r => (DateTime.Now - r.At).TotalSeconds >= KeptFor)).Select(x => x.Key).ToList())
                        _readings.Remove(k);
            }
            return o;
        }
        finally
        {
            _walks++;
            _walkMs += clock.Elapsed.TotalMilliseconds;
        }
    }

    /// The last reading of *win* of this kind, when its app has signalled nothing since and it is recent. (A window
    /// that changes without saying so is read again by anything that finds nothing in this.)
    Outline? KeptWalk(IntPtr win, bool all = false, bool assign = true)
    {
        if (!_readings.TryGetValue(win, out var list) || list.FirstOrDefault(x => x.All == all && x.Assign == assign) is not { } k) return null;
        if (_signals.Now(win) is not { } now || now != k.Ever || (DateTime.Now - k.At).TotalSeconds >= KeptFor || !Native.IsWindow(win))
        {
            list.Remove(k);
            if (list.Count == 0) _readings.Remove(win);
            return null;
        }
        _reused++;
        return k.Outline;
    }

    /// Nothing read of this window is used again (an act was just done in it).
    void ForgetKept(IntPtr win) => _readings.Remove(win);

    public void Dispose() => _signals.Dispose();

    public static T? Pat<T>(UIA.IUIAutomationElement el, int id) where T : class
    {
        try { return el.GetCurrentPattern(id) as T; } catch { return null; }
    }

    public static bool Alive(UIA.IUIAutomationElement el)
    {
        try
        {
            _ = el.CurrentControlType;
            _ = el.GetRuntimeId();
            return true;
        }
        catch { return false; }
    }

    /// An element the app took out of its window can go on answering for as long as the app keeps it (WPF does: its
    /// way up still leads to the window), but it has no place and is off screen. So is a thing scrolled out of sight:
    /// that one is found again where it is (Resolve), at the cost of a reading.
    static bool TakenOut(UIA.IUIAutomationElement el)
    {
        try
        {
            var r = el.CurrentBoundingRectangle;
            return r.right <= r.left && r.bottom <= r.top && el.CurrentIsOffscreen != 0;
        }
        catch { return false; }
    }

    static int TypeNow(UIA.IUIAutomationElement el)
    {
        try { return el.CurrentControlType; } catch { return 0; }
    }

    static bool PasswordNow(UIA.IUIAutomationElement el) => Uia.Bool(el, Uia.Prop.IsPassword, cached: false);

    static bool IsOff(UIA.IUIAutomationElement el)
    {
        try { return el.GetCurrentPropertyValue(Uia.Prop.IsEnabled) is bool b && !b; } catch { return false; }
    }

    public static string RuntimeIdOf(UIA.IUIAutomationElement el)
    {
        try { object v = el.GetRuntimeId(); return v is int[] ids ? string.Join(".", ids) : ""; } catch { return ""; }
    }

    public static string Desc(RefTable.Entry e) => e.Label.Length == 0 ? e.Word : $"{e.Word} “{OutlineText.Cut(e.Label, 60)}”";

    public static string DescLive(UIA.IUIAutomationElement el)
    {
        try
        {
            var type = el.CurrentControlType;
            var name = (el.CurrentName ?? "").Trim();
            var word = type == Uia.Type.Edit ? (PasswordNow(el) ? "secret field" : "text field") : Uia.Word(type);
            return name.Length == 0 ? word : $"{word} “{OutlineText.Cut(name, 60)}”";
        }
        catch { return "something"; }
    }

    /// What a field or a document holds (a secret one is never read).
    public static string ValueOf(UIA.IUIAutomationElement el)
    {
        if (PasswordNow(el)) return "";
        if (Pat<UIA.IUIAutomationValuePattern>(el, Uia.Pattern.Value) is { } vp)
        {
            try { return vp.CurrentValue ?? ""; } catch { }
        }
        if (Pat<UIA.IUIAutomationTextPattern>(el, Uia.Pattern.Text) is { } tp)
        {
            try { return tp.DocumentRange.GetText(20_000) ?? ""; } catch { }
        }
        return "";
    }

    /// On, off or mixed (a toggle); a radio button, a tab or a row: selected or not.
    public static int? StateOf(UIA.IUIAutomationElement el)
    {
        if (Pat<UIA.IUIAutomationTogglePattern>(el, Uia.Pattern.Toggle) is { } tg)
        {
            try { return (int)tg.CurrentToggleState; } catch { }
        }
        if (Pat<UIA.IUIAutomationSelectionItemPattern>(el, Uia.Pattern.SelectionItem) is { } si)
        {
            try { return si.CurrentIsSelected != 0 ? 1 : 0; } catch { }
        }
        return null;
    }

    /// The element a ref stands for. An element the app has replaced is found again by kind, label and place, and only
    /// when exactly one thing fits.
    RefTable.Entry Resolve(string r)
    {
        if (!Refs.Entries.TryGetValue(r, out var entry)) throw new Fail("no_ref", $"There is no {r}. Refs come from look and find.");
        var app = Apps.Of(entry.Pid);
        if (app != null) Make(app);
        if (Alive(entry.Ui) && TypeNow(entry.Ui) == entry.Type && !TakenOut(entry.Ui)) return entry;
        if (app == null) throw new Fail("gone", $"The app that had {r} has quit.");
        var fits = new List<(Item Item, IntPtr Win)>();
        // What's on screen first; everything only when nothing there fits.
        foreach (var everything in new[] { false, true })
        {
            if (fits.Count > 0) break;
            foreach (var w in WindowsOf(entry.Pid).Take(6))
            {
                Outline o;
                try { o = WalkWindow(w, everything, assign: false); } catch (Fail) { continue; }
                fits.AddRange(o.Items.Where(e => e.Kind == Item.Kinds.Control && e.Type == entry.Type && e.Label == entry.Label && e.Path == entry.Path)
                    .Select(e => (e, w)));
            }
        }
        if (fits.Count == 1)
        {
            Refs.Rebind(r, fits[0].Item, entry.Pid, fits[0].Win);
            return Refs.Entries[r];
        }
        if (fits.Count == 0) throw new Fail("look_again", $"{Desc(entry)} ({r}) is no longer there. Look again.");
        throw new Fail("look_again", $"{r} was replaced and {fits.Count} things now fit it; it won't be guessed. Look again.");
    }

    /// The element a step means: by ref, or by what it's called (find).
    (string Ref, RefTable.Entry Entry) TargetElement(JsonObject req)
    {
        if (J.S(req, "ref") is { Length: > 0 } r)
        {
            var entry = Resolve(r);
            // The window's own gate before anything of the element is read or focused: a ref can be older than what
            // its window shows now.
            Enter(AppOf(entry.Pid), entry.Window, Use.Read);
            return (r, entry);
        }
        var q = J.S(req, "find");
        if (string.IsNullOrEmpty(q)) throw new Fail("bad_request", "Say which element: ref (from look) or find (what it's called).");
        var t = TargetApp(req);
        var first = Window(t, req);
        var kind = J.S(req, "kind");
        Enter(t, first, Use.Read);
        // No window named: the app's front window first, then its others (a small window of the app's in front
        // doesn't hide the main one).
        var wins = req["window"] != null ? new List<IntPtr> { first } : new[] { first }.Concat(WindowsOf(t.Pid)).Distinct().Take(6).ToList();
        foreach (var win in wins)
        {
            if (win != first)
            {
                try { Enter(t, win, Use.Read); }
                catch (Fail) { continue; }
            }
            // The reading kept from the step before, when the app has said nothing since and exactly one thing in it
            // fits and is still there. Anything else is settled by reading the window.
            if (KeptWalk(win) is { } kept)
            {
                var had = Matches(kept, q, kind, controlsOnly: true);
                var only = had.Exact.Count > 0 ? had.Exact : had.Loose;
                if (only.Count > 1)
                {
                    var shown = only.Where(e => !e.OffScreen && e.Enabled).ToList();
                    if (shown.Count == 1) only = shown;
                }
                if (only.Count == 1 && Refs.Entries.TryGetValue(only[0].Ref, out var still) && Alive(still.Ui)) return (only[0].Ref, still);
                _reused--;
            }
            // What's on screen first; the whole window only when that finds nothing.
            var hits = Matches(WalkWindow(win), q, kind, controlsOnly: true);
            if (hits.Exact.Count == 0 && hits.Loose.Count == 0)
            {
                var far = Matches(WalkWindow(win, all: true, assign: false), q, kind, controlsOnly: false);
                hits = (far.Exact.Select(e => Actable(e, t.Pid, win)).OfType<Item>().ToList(),
                    far.Loose.Select(e => Actable(e, t.Pid, win)).OfType<Item>().ToList());
            }
            var pick = hits.Exact.Count > 0 ? hits.Exact : hits.Loose;
            if (pick.Count == 0 && !Gate.Paused && Undrawn(WalkWindow(win, assign: false), q, realize: true) != null)
            {
                // A row the list hadn't drawn: drawn now, so it has a ref like any other.
                Thread.Sleep(120);
                hits = Matches(WalkWindow(win), q, kind, controlsOnly: true);
                pick = hits.Exact.Count > 0 ? hits.Exact : hits.Loose;
            }
            if (pick.Count == 0) continue;
            if (pick.Count > 1)
            {
                var shown = pick.Where(e => !e.OffScreen && e.Enabled).ToList();
                if (shown.Count == 1) pick = shown;
            }
            // A row and the one control in it, both called the same: one thing. Select and scroll take the row; the
            // rest, the control.
            if (pick.Count == 2 && pick.FirstOrDefault(e => e.Type is Uia.Type.ListItem or Uia.Type.TreeItem or Uia.Type.DataItem) is { } row
                && pick.First(e => e != row) is var inner && OutlineText.Norm(row.Label) == OutlineText.Norm(inner.Label) && Inside(inner.Ui, row.Ui))
                pick = new List<Item> { J.S(req, "action") is "select" or "scroll" ? row : inner };
            if (pick.Count == 1 && Refs.Entries.TryGetValue(pick[0].Ref, out var one)) return (pick[0].Ref, one);
            var some = string.Join("; ", pick.Take(6).Select(e => Outline.Line(e) + (e.Path.Length == 0 ? "" : " in " + e.Path)));
            throw new Fail("ambiguous", $"“{q}” fits {pick.Count} things: {some}. Use a ref, or add kind.");
        }
        throw new Fail("not_found", $"Nothing in “{Title(first)}”" + (wins.Count > 1 ? $" or {t.Name}'s other windows" : "") + $" is called “{q}”"
                                    + (kind != null ? $" ({kind})" : "") + ". Look to see what is there.");
    }

    static bool Inside(UIA.IUIAutomationElement el, UIA.IUIAutomationElement outer)
    {
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = walker.GetParentElement(el);
            for (var hops = 0; cur != null && hops < 4; hops++, cur = walker.GetParentElement(cur))
                if (Uia.Auto.CompareElements(cur, outer) != 0) return true;
        }
        catch { }
        return false;
    }

    /// A match from a walk of everything, made into something to act on: a control gets its ref; a text is the
    /// nearest thing around it that takes a press.
    Item? Actable(Item e, int pid, IntPtr win)
    {
        if (e.Kind == Item.Kinds.Control)
        {
            if (e.Ref.Length == 0) e.Ref = Refs.Ref(e, pid, win);
            return e;
        }
        // A list, a table, a tree: what scroll works on, by its name.
        if (e.Kind == Item.Kinds.Container && e.Type is Uia.Type.List or Uia.Type.DataGrid or Uia.Type.Table or Uia.Type.Tree or Uia.Type.Document or Uia.Type.Pane)
        {
            if (e.Ref.Length == 0) e.Ref = Refs.Ref(e, pid, win);
            return e;
        }
        if (e.Kind != Item.Kinds.Text) return null;
        var walker = Uia.Auto.ControlViewWalker;
        UIA.IUIAutomationElement? cur;
        try { cur = walker.GetParentElement(e.Ui); } catch { return null; }
        for (var hops = 0; cur != null && hops < 4; hops++)
        {
            if (Uia.Bool(cur, Uia.Prop.IsInvokeAvailable, cached: false))
            {
                var item = new Item
                {
                    Ui = cur, Kind = Item.Kinds.Control, Type = TypeNow(cur), Label = e.Label, LabelFrom = "contents", Plain = true,
                    Rect = Uia.Rect(cur, cached: false), OffScreen = e.OffScreen, InWeb = e.InWeb, Path = e.Path, Invoke = true,
                    RuntimeId = RuntimeIdOf(cur),
                };
                item.Plain = !Uia.ControlTypes.Contains(item.Type);
                item.Ref = Refs.Ref(item, pid, win);
                return item;
            }
            try { cur = walker.GetParentElement(cur); } catch { return null; }
        }
        return null;
    }

    /// The agent's words for kinds, as the outline has them.
    static string KindWord(string kind)
    {
        var k = OutlineText.Norm(kind);
        return k switch
        {
            "field" or "textfield" or "text box" or "textbox" or "edit" or "input" or "text area" or "textarea" => "text field",
            "check box" or "toggle" or "switch" => "checkbox",
            "popup" or "pop-up" or "pop up" or "popup button" or "dropdown" or "drop-down" or "drop down" or "combobox" or "select" => "combo box",
            "radio" => "radio button",
            "row" or "list item" or "cell" => "item",
            "hyperlink" => "link",
            _ => k,
        };
    }

    (List<Item> Exact, List<Item> Loose) Matches(Outline o, string query, string? kind, bool controlsOnly)
    {
        var q = OutlineText.Norm(query);
        var k = kind == null ? "" : KindWord(kind);
        var exact = new List<Item>();
        var loose = new List<Item>();
        foreach (var e in o.Items)
        {
            if (controlsOnly && e.Kind != Item.Kinds.Control) continue;
            if (k.Length > 0)
            {
                var word = e.Word;
                if (word != k && !word.Contains(k) && !(k == "item" && e.Type is Uia.Type.DataItem or Uia.Type.TreeItem)) continue;
            }
            var label = OutlineText.Norm(e.Label);
            if (label == q) exact.Add(e);
            else if (label.Contains(q) || (!e.Secret && OutlineText.Norm(e.Value).Contains(q))) loose.Add(e);
        }
        return (exact, loose);
    }

    // ── apps, look, find ──

    /// What is open; with all=true also what is installed and not open (find = a part of a name, to narrow it).
    JsonObject ListApps(JsonObject req)
    {
        var fgPid = Apps.PidOf(Native.Root(Native.GetForegroundWindow()));
        var lines = new List<string>();
        var list = new JsonArray();
        foreach (var app in Apps.Open())
        {
            if (!Gate.MayList(app.Facts(), app.Key))
            {
                var never = NeverList.Why(app.Facts(), Gate.Store.Terminals) != null || Gate.Store.Answer(Gate.Agent, app.Key) == "never";
                lines.Add(app.Name + (never ? " — not for agents" : " — the person hasn't been asked yet"));
                list.Add(new JsonObject { ["name"] = app.Name, ["exe"] = app.Exe, ["pid"] = app.Pid, ["allowed"] = false, ["never"] = never });
                continue;
            }
            var titles = WindowsOf(app.Pid).Take(6).Select(Title).ToList();
            var line = app.Name + (app.Pid == fgPid ? " (in front)" : "");
            var shown = titles.Where(x => x.Length > 0).ToList();
            line += titles.Count == 0 ? " — no windows"
                : " — " + (shown.Count == 0 ? $"{titles.Count} untitled" : string.Join(", ", shown.Select(x => $"“{OutlineText.Cut(x, 60)}”")));
            var admin = !Apps.SelfElevated && Apps.Elevated(app.Pid);
            if (admin) line += " (runs as administrator: an agent can't work it)";
            lines.Add(line);
            list.Add(new JsonObject
            {
                ["name"] = app.Name, ["exe"] = app.Exe, ["pid"] = app.Pid, ["front"] = app.Pid == fgPid, ["windows"] = J.Arr(titles),
                ["allowed"] = !admin,
            });
        }
        var outObj = new JsonObject { ["apps"] = list };
        if (J.B(req, "all") == true)
        {
            var open = Apps.Open().Select(a => OutlineText.Norm(a.Name)).ToHashSet();
            var want = OutlineText.Norm(J.S(req, "find") ?? "");
            var rest = Installed.All().Where(a => !open.Contains(OutlineText.Norm(a.Name)) && (want.Length == 0 || OutlineText.Norm(a.Name).Contains(want))).ToList();
            var names = rest.Take(Installed.Cap).Select(a => a.Name).ToList();
            lines.Add("");
            lines.Add(names.Count == 0
                ? "Installed and not open: none" + (want.Length == 0 ? "." : $" whose name has “{want}”.")
                : "Installed and not open (open starts one by its name): " + string.Join(", ", names)
                  + (rest.Count > names.Count ? $" — and {rest.Count - names.Count} more: narrow it with find='a part of the name'." : "."));
            outObj["installed"] = J.Arr(names);
        }
        outObj["say"] = string.Join("\n", lines);
        return outObj;
    }

    string WindowState(RunningApp t, IntPtr win)
    {
        if (!Native.IsWindowVisible(win)) return "hidden";
        if (Native.IsIconic(win)) return "minimized";
        var fg = Native.Root(Native.GetForegroundWindow());
        if (fg == win) return "in front";
        if (fg != IntPtr.Zero && Apps.PidOf(fg) == t.Pid) return "behind another window";
        return "behind another app";
    }

    async Task<JsonObject> Look(JsonObject req)
    {
        // One part of a window, opened: everything inside a list or a group.
        if (J.S(req, "ref") is { Length: > 0 } r)
        {
            var entry = Resolve(r);
            var app = AppOf(entry.Pid);
            Enter(app, entry.Window, Use.Read);
            await BringForward(app, entry.Window);
            var part = WalkWindow(entry.Window, all: true, root: entry.Ui);
            var o = new JsonObject { ["say"] = $"Inside {Desc(entry)}: {part.Items.Count} lines.", ["outline"] = string.Join("\n", part.Lines()) };
            if (part.HitDeadline) o["cut"] = "Stopped early: it is very large.";
            return o;
        }
        var t = TargetApp(req);
        lock (Gate.Looked) Gate.Looked.Add(t.Pid);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        await BringForward(t, win);
        var all = J.B(req, "all") ?? false;
        var w = WalkWindow(win, all);
        // A web page builds its tree when first asked: a thin answer gets a second question.
        var first = _seen.Add(win);
        var pages = first && !w.SawWeb && Web.Surfaces(win).Count > 0;      // a page inside that hasn't filled in yet
        for (var tries = 0; tries < 3 && (Apps.IsBrowser(t.Exe) && w.Nodes < 40 || first && tries == 0 && w.Items.Count == 0 || pages && !w.SawWeb); tries++)
        {
            await Task.Delay(350);
            w = WalkWindow(win, all);
        }
        var lines = w.Lines();
        _baselines[win] = (OutlineText.Bare(lines), DateTime.Now);
        var head = $"{t.Name} — window “{Title(win)}” ({WindowState(t, win)})";
        var whole = J.B(req, "full") ?? false;
        var controls = w.Items.Count(e => e.Kind == Item.Kinds.Control);
        // A window the agent was given whole a moment ago: only what is different now.
        if (!whole && _told.TryGetValue(win, out var was) && was.All == all && (DateTime.Now - was.FullAt).TotalSeconds < ToldFor
            && lines.Count >= ShortFrom && !w.HitDeadline && OutlineText.Delta(was.Lines, lines) is { } changed
            && changed.Count * 3 <= Math.Max(lines.Count, was.Lines.Count))
        {
            var ago = OutlineText.Ago(DateTime.Now - was.At);
            was.Lines = lines;
            was.At = DateTime.Now;
            var o = new JsonObject { ["controls"] = controls, ["off_screen"] = w.Deferred, ["same"] = changed.Count == 0 };
            if (changed.Count == 0)
            {
                o["say"] = head + $"\nNothing in it has changed since you last read it ({ago}): the outline and the refs you have still hold. (full=true lists the whole window again.)";
            }
            else
            {
                o["say"] = head + $"\n{changed.Count} {(changed.Count == 1 ? "line has" : "lines have")} changed since you last read it ({ago}); the rest, and its refs, are as they were. (full=true lists the whole window again.)";
                o["changed"] = J.Arr(changed);
            }
            return o;
        }
        _told[win] = new Told { Lines = lines, FullAt = DateTime.Now, At = DateTime.Now, All = all };
        if (_told.Count > 24)
        {
            foreach (var k in _told.Where(x => (DateTime.Now - x.Value.At).TotalSeconds >= ToldFor).Select(x => x.Key).ToList()) _told.Remove(k);
        }
        var others = WindowsOf(t.Pid).Where(x => x != win).Select(Title).Where(x => x.Length > 0).ToList();
        if (others.Count > 0) head += "\nOther windows: " + string.Join(", ", others.Take(6).Select(x => $"“{x}”"));
        if (w.Deferred > 0) head += w.Deferred == 1
            ? "\n1 part or row is off screen: find reads it, scroll brings it in."
            : $"\n{w.Deferred} parts or rows are off screen: find reads them, scroll brings them in.";
        if (w.HitDeadline) head += "\nStopped early: the window is very large.";
        // A window that shares little of what it shows: what a picture of it reads comes with the look.
        var beyond = await SeenBeyond(t, win, w);
        var shown = lines.ToList();
        if (beyond.Note.Length > 0) shown.Add(beyond.Note);
        shown.AddRange(beyond.Lines);
        if (shown.Count == 0) head += "\nIts outline names nothing, and no text could be read from a picture of it: see reads it again, shot shows it.";
        var outLook = new JsonObject { ["say"] = head, ["outline"] = string.Join("\n", shown), ["controls"] = controls, ["off_screen"] = w.Deferred, ["seen"] = beyond.Lines.Count };
        if (_byPicture.Contains(win)) outLook["by_picture"] = true;
        return outLook;
    }

    async Task<JsonObject> Find(JsonObject req)
    {
        var q = J.S(req, "text") ?? J.S(req, "find");
        if (string.IsNullOrEmpty(q)) throw new Fail("bad_request", "find needs text: what to look for.");
        var t = TargetApp(req);
        lock (Gate.Looked) Gate.Looked.Add(t.Pid);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        await BringForward(t, win);
        // A walk of everything (a list of a thousand rows is all read); only the matches get refs.
        Outline w;
        (List<Item> Exact, List<Item> Loose) hits;
        if (KeptWalk(win, all: true, assign: false) is { } kept)
        {
            w = kept;
            hits = Matches(w, q, J.S(req, "kind"), controlsOnly: false);
            // "Nothing" is never said from memory, and neither is a thing that has gone.
            var some = hits.Exact.Concat(hits.Loose).Take(25).ToList();
            if (some.Count == 0 || some.Any(e => !Alive(e.Ui)))
            {
                _reused--;
                w = WalkWindow(win, all: true, assign: false);
                hits = Matches(w, q, J.S(req, "kind"), controlsOnly: false);
            }
        }
        else
        {
            w = WalkWindow(win, all: true, assign: false);
            hits = Matches(w, q, J.S(req, "kind"), controlsOnly: false);
        }
        var limit = Math.Clamp(J.I(req, "limit") ?? 25, 1, 100);
        var found = hits.Exact.Concat(hits.Loose).OrderBy(e => e.Kind == Item.Kinds.Control ? 0 : 1).ToList();
        var lines = found.Take(limit).Select(e =>
        {
            var shown = Actable(e, t.Pid, win) ?? e;
            return Outline.Line(shown) + (shown.Path.Length == 0 ? "" : "  — in " + shown.Path);
        }).ToList();
        // A row a long list hasn't drawn: found through the list, by its whole name.
        var undrawn = 0;
        if (!found.Any(e => OutlineText.Norm(e.Label) == OutlineText.Norm(q)) && Undrawn(w, q, realize: false) is { } row)
        {
            lines.Add($"{Uia.Word(row.Type)} “{OutlineText.Cut(q, 100)}” — in {row.Where}, not drawn yet: scroll (find “{OutlineText.Cut(q, 60)}”) brings it in");
            undrawn = 1;
        }
        var total = found.Count + undrawn;
        if (total == 0 && !Apps.IsBrowser(t.Exe) && await FindInPicture(q, t, win, limit) is { } seen) return seen;
        var say = total == 0 ? $"Nothing in “{Title(win)}” matches “{q}”."
            : $"{total} found" + (found.Count > limit ? $", the first {limit} shown." : ".");
        if (w.HitDeadline) say += " The window is very large: not all of it was read.";
        return new JsonObject { ["say"] = say, ["found"] = J.Arr(lines), ["count"] = total };
    }

    /// A row that a long list hasn't drawn (WPF and others make only the rows on screen): found by its whole name
    /// through the list itself. *realize*: the list draws it (it scrolls to it), so it can be worked.
    static (int Type, string Where)? Undrawn(Outline w, string name, bool realize)
    {
        foreach (var c in w.Items.Where(i => i.Kind == Item.Kinds.Container && i.Type is Uia.Type.List or Uia.Type.DataGrid or Uia.Type.Tree or Uia.Type.Table).Take(12))
        {
            if (Pat<UIA.IUIAutomationItemContainerPattern>(c.Ui, 10019 /* ItemContainer */) is not { } ic) continue;
            UIA.IUIAutomationElement? found = null;
            try { found = ic.FindItemByProperty(null!, Uia.Prop.Name, name); } catch { }
            if (found == null) continue;
            var type = 0;
            try { type = found.CurrentControlType; } catch { }
            if (realize && Pat<UIA.IUIAutomationVirtualizedItemPattern>(found, 10020 /* VirtualizedItem */) is { } v)
            {
                try { v.Realize(); } catch { }
            }
            return (type == 0 ? Uia.Type.ListItem : type, c.Word + (c.Label.Length > 0 ? $" “{OutlineText.Cut(c.Label, 40)}”" : ""));
        }
        return null;
    }

    // ── What an act changed ──

    sealed class Snap
    {
        public readonly List<IntPtr> Windows = new();
        public readonly Dictionary<IntPtr, string> Titles = new();
        public string Focused = "";
        public UIA.IUIAutomationElement? FocusedEl;
        public bool Front;
    }

    Snap TakeSnap(RunningApp t)
    {
        var s = new Snap();
        foreach (var w in WindowsOf(t.Pid))
        {
            s.Windows.Add(w);
            s.Titles[w] = Title(w);
        }
        try
        {
            var f = Uia.Auto.GetFocusedElement();
            if (f != null && f.CurrentProcessId == t.Pid)
            {
                s.FocusedEl = f;
                s.Focused = RuntimeIdOf(f);
            }
        }
        catch { }
        var fg = Native.Root(Native.GetForegroundWindow());
        s.Front = fg != IntPtr.Zero && Apps.PidOf(fg) == t.Pid;
        return s;
    }

    static string NotRead(Fail f) => f.Code == "never" && f.Say.Contains("Flight Deck")
        ? "The window now shows the person's Flight Deck, which an agent never reads."
        : "The window couldn't be read again after it: look to go on.";

    /// Run an act and answer with what it changed: a moment for the app to settle, then the window is read again and
    /// compared.
    async Task<JsonObject> WithEffects(RunningApp t, IntPtr window, RefTable.Entry? target, Func<Task<Done>> body,
        double quiet = 0.2, double most = 0.45, bool reportValue = true, Use use = Use.Act, Read? picture = null, (double X, double Y)? aim = null)
    {
        // The gate: not the deck's pages, not while the person is using the window. The frame goes on it.
        Enter(t, window, use);
        await BringForward(t, window);
        List<string>? beforeLines = null;
        var batching = _batchBefore != null;
        if (window != IntPtr.Zero)
        {
            if (batching && _batchBefore!.ContainsKey(window))
            {
                // Read before an earlier step of this batch: the batch answers with the whole difference.
            }
            else
            {
                var lines = _baselines.TryGetValue(window, out var b) && (DateTime.Now - b.At).TotalSeconds < 2
                    ? b.Lines
                    : OutlineText.Bare((KeptWalk(window) ?? WalkWindow(window)).Lines());
                if (batching)
                {
                    _batchBefore![window] = lines;
                    _batchOrder.Add(window);
                }
                else beforeLines = lines;
            }
        }
        var before = TakeSnap(t);
        var valueBefore = target == null || target.Secret ? null : target.Type is Uia.Type.CheckBox or Uia.Type.RadioButton
            ? StateOf(target.Ui)?.ToString() : ValueOf(target.Ui);

        // A window worked from its picture: pictured right before the act, to tell what the act changes in it.
        Watched? watched = null;
        if (window != IntPtr.Zero && (picture != null || _byPicture.Contains(window))) watched = await WatchPicture(window, picture);

        var done = await body();
        _baselines.Clear();
        ForgetKept(window);

        // Settling: no signal of the app's own is listened to here, so a fixed moment (most), a short one (quiet) for an
        // act that has seen its own effect already.
        await Task.Delay(TimeSpan.FromSeconds(done.Extra?["quiet"] != null ? quiet : most));

        var after = TakeSnap(t);
        var say = new List<string> { done.Say };
        var outObj = done.Extra != null ? (JsonObject)done.Extra.DeepClone() : new JsonObject();
        outObj["log"] = done.Log ?? done.Say;
        if (done.Way.Length > 0) outObj["way"] = done.Way;
        if (done.Unsure) outObj["unsure"] = true;

        var opened = after.Windows.Where(w => !before.Windows.Contains(w)).ToList();
        var closed = before.Windows.Where(w => !after.Windows.Contains(w) && !Native.IsWindowVisible(w)).ToList();
        foreach (var w in closed.Take(3)) say.Add($"The window “{before.Titles.GetValueOrDefault(w, "")}” closed.");
        foreach (var w in opened.Take(3)) say.Add($"A window “{after.Titles.GetValueOrDefault(w, "")}” opened.");
        if (opened.Count > 0)
        {
            try
            {
                var w = WalkWindow(opened[0]);
                var lines = w.Lines(3000);
                _baselines[opened[0]] = (OutlineText.Bare(lines), DateTime.Now);
                outObj["opened"] = string.Join("\n", lines);
            }
            catch (Fail) { }
        }
        if (after.Focused.Length > 0 && after.Focused != before.Focused && after.FocusedEl != null
            && (target == null || RuntimeIdOf(target.Ui) != after.Focused))
        {
            say.Add($"Focus is now on {DescLive(after.FocusedEl)}.");
        }
        if (after.Front && !before.Front) say.Add($"{t.Name} came to the front.");

        var changed = new List<string>();
        if (window != IntPtr.Zero && batching)
        {
            // The batch reads the window once, when its steps are over.
            _baselines.Remove(window);
        }
        else if (window != IntPtr.Zero && beforeLines != null)
        {
            if (closed.Contains(window) || !Native.IsWindow(window))
            {
                _told.Remove(window);
            }
            else
            {
                try
                {
                    var lines = WalkWindow(window).Lines();
                    var bare = OutlineText.Bare(lines);
                    _baselines[window] = (bare, DateTime.Now);
                    changed = OutlineText.Diff(beforeLines, bare, lines);
                    Heard(window, beforeLines, lines, changed.Count <= MaxChanged);
                }
                catch (Fail f)
                {
                    // It was done; what the window shows now isn't an agent's to read.
                    _told.Remove(window);
                    say.Add(NotRead(f));
                }
            }
        }
        if (target != null)
        {
            if (!Alive(target.Ui)) say.Add("It is gone now.");
            else if (reportValue && valueBefore != null)
            {
                if (target.Type is Uia.Type.CheckBox or Uia.Type.RadioButton)
                {
                    var now = StateOf(target.Ui)?.ToString();
                    if (now != valueBefore) say.Add(now == "1" ? "It is on now." : "It is not on now.");
                }
                else
                {
                    var now = ValueOf(target.Ui);
                    if (now != valueBefore)
                    {
                        say.Add(now.Length <= 80 ? $"It now reads “{now.Replace("\r\n", "\n").Replace("\n", " ⏎ ")}”." : $"It now holds {now.Length} characters.");
                    }
                }
            }
        }
        if (watched != null && await PictureAfter(watched, t, window, aim) is { } seen)
        {
            say.Add(seen.Say);
            changed.AddRange(seen.Lines);
            outObj["by_picture"] = true;
            outObj["picture_changed"] = seen.Changed;
            if (seen.Image is { } image)
            {
                using (image) outObj["image"] = Convert.ToBase64String(Pictures.Images.Jpeg(image));
                outObj["image_type"] = "image/jpeg";
                if (seen.Box is { } box) outObj["image_box"] = new JsonArray(Captain.Core.Pictures.Geometry.GridBox(box, watched.W, watched.H).Select(v => (JsonNode)v).ToArray());
                if (seen.Aim) outObj["image_kind"] = "aim";
            }
        }
        if (changed.Count > 0)
        {
            if (changed.Count > MaxChanged)
            {
                outObj["changed"] = J.Arr(changed.Take(MaxChanged));
                say.Add($"{changed.Count} lines of the window changed (the first {MaxChanged} are listed): look again for the rest.");
            }
            else outObj["changed"] = J.Arr(changed);
        }
        else if (say.Count == 1 && !done.Unsure && done.Extra?["quiet"] == null && !batching)
        {
            // Compared and found the same: said so plainly, so the agent doesn't spend a round on a look.
            say.Add(window != IntPtr.Zero && beforeLines != null
                ? "The window's outline is the same as before it, so a look now would show nothing new."
                : "Nothing else changed that the app reported.");
        }
        outObj.Remove("quiet");
        outObj["say"] = string.Join(" ", say);
        return outObj;
    }

    /// The agent has now been told how *win* reads (an act's answer listed every difference), or not all of it.
    void Heard(IntPtr win, List<string> before, List<string> shown, bool all)
    {
        if (!all || !_told.TryGetValue(win, out var was) || was.All) return;
        if (!OutlineText.Bare(was.Lines).SequenceEqual(before)) return;
        was.Lines = shown;
    }

    /// The agent's turn is over: what it was told of the windows is taken as forgotten.
    public void TurnOver()
    {
        _told.Clear();
        _baselines.Clear();
        _readings.Clear();
        _typedIn.Clear();
    }

    // ── wait ──

    /// A path's kinds of place without their names: “list “Rows” › group” → “list › group”.
    static string KindsInPath(string path)
    {
        var sb = new System.Text.StringBuilder();
        var quoted = 0;
        foreach (var ch in path)
        {
            if (ch == '“') quoted++;
            else if (ch == '”') quoted = Math.Max(0, quoted - 1);
            else if (quoted == 0) sb.Append(ch);
        }
        return sb.ToString();
    }

    (bool Is, string What) Holds(JsonObject cond, RunningApp t)
    {
        if (J.S(cond, "window") is { } title && cond["text"] == null && cond["ref"] == null)
        {
            var want = OutlineText.Norm(title);
            return (WindowsOf(t.Pid).Any(w => OutlineText.Norm(Title(w)).Contains(want)), $"a window “{title}”");
        }
        if (J.S(cond, "ref") is { } r)
        {
            if (!Refs.Entries.TryGetValue(r, out var entry)) return (false, r);
            var alive = Alive(entry.Ui);
            if (alive && J.S(cond, "value") is { } wantValue)
                return (OutlineText.Norm(ValueOf(entry.Ui)).Contains(OutlineText.Norm(wantValue)), $"{Desc(entry)} reading “{wantValue}”");
            return (alive, Desc(entry));
        }
        if (J.S(cond, "text") is { } text)
        {
            Outline w;
            try { w = WalkWindow(Window(t, cond), assign: false); } catch (Fail) { return (false, $"“{text}”"); }
            var q = OutlineText.Norm(text);
            var kind = J.S(cond, "kind") is { } k ? KindWord(k) : "";
            var place = OutlineText.Norm(J.S(cond, "in") ?? "");
            var has = w.Items.Any(e =>
            {
                if (!OutlineText.Norm(e.Label).Contains(q) && (e.Secret || !OutlineText.Norm(e.Value).Contains(q))) return false;
                if (kind.Length > 0 && !e.Word.Contains(kind)) return false;
                if (place.Length > 0 && !OutlineText.Norm(KindsInPath(e.Path)).Contains(place)) return false;
                return true;
            });
            return (has, (kind.Length == 0 ? "" : $"a {kind} ") + $"“{text}”" + (place.Length == 0 ? "" : $" in a {place}"));
        }
        return (false, "");
    }

    async Task<JsonObject> Wait(JsonObject req)
    {
        var cond = req["for"] as JsonObject ?? req;
        if (cond["window"] == null && cond["text"] == null && cond["ref"] == null)
        {
            // Only a time: a short pause, for what moves by itself.
            if ((J.D(req, "timeout") ?? J.D(req, "seconds")) is { } s && s > 0)
            {
                var pause = Math.Clamp(s, 0.1, 5);
                await Task.Delay(TimeSpan.FromSeconds(pause));
                return new JsonObject { ["say"] = string.Format(CultureInfo.InvariantCulture, "Paused {0:0.0} s.", pause) };
            }
            throw new Fail("bad_request", "wait needs what to wait for: window (a title), text (anything in the window), or ref; gone: true waits for it to go. With only a timeout it is a pause of that many seconds (5 at most).");
        }
        var c = (JsonObject)cond.DeepClone();
        if (c["app"] == null && J.S(req, "app") is { } app) c["app"] = app;
        var t = TargetApp(c);
        IntPtr win;
        try { win = Window(t, c); } catch (Fail) { win = IntPtr.Zero; }
        Enter(t, win, Use.Read);
        var gone = J.B(c, "gone") ?? J.B(req, "gone") ?? false;
        var limit = Math.Clamp(J.D(c, "timeout") ?? J.D(req, "timeout") ?? 5, 0.1, 30);
        var clock = Stopwatch.StartNew();
        var what = "";
        while (true)
        {
            var (isNow, words) = Holds(c, t);
            what = words;
            if (isNow != gone)
            {
                var took = clock.Elapsed.TotalSeconds;
                var waited = took < 0.05 ? "Already" : string.Format(CultureInfo.InvariantCulture, "After {0:0.0} s", took);
                return new JsonObject { ["say"] = gone ? $"{waited}: {what} is gone." : $"{waited}: {what} is there." };
            }
            if (clock.Elapsed.TotalSeconds >= limit) break;
            if (Dropped?.Invoke() == true) throw new Fail("dropped", DroppedSay);
            Gate.General();
            await Task.Delay(250);
        }
        throw new Fail("timeout", gone
            ? string.Format(CultureInfo.InvariantCulture, "After {0:0.0} s {1} is still there.", limit, what)
            : string.Format(CultureInfo.InvariantCulture, "After {0:0.0} s there is still no {1}.", limit, what));
    }

    // ── batch ──

    /// In a batch, before a step that types without saying where: did a step since text last went out close the window
    /// that was in front, so that the typing would land somewhere unseen? Null: go on.
    string? StrayFocus(int pid, (IntPtr Win, string Name, int Step) was)
    {
        if (Native.IsWindow(was.Win) && Native.IsWindowVisible(was.Win)) return null;
        var all = WindowsOf(pid);
        var now = Native.Root(Native.GetForegroundWindow());
        var place = now == IntPtr.Zero ? "nowhere" : $"the window “{Title(now)}”";
        var began = $"Step {was.Step} closed {was.Name}, which was in front, and the front is now {place}";
        const string rest = "Nothing more was sent: the next step types without saying where, and would have typed there unseen. "
            + "To type there, send the remaining steps again as they are; to type somewhere else, name the window (window=…) or press in it first.";
        if (_typedIn.TryGetValue(pid, out var last) && all.Contains(last))
        {
            if (last == now) return null;
            return $"{began}, not in “{Title(last)}” where you last typed. {rest}";
        }
        if (all.Count(w => !Native.IsIconic(w)) < 2) return null;
        return $"{began}; the app has other windows too. {rest}";
    }

    async Task<JsonObject> Batch(JsonObject req)
    {
        if (req["steps"] is not JsonArray steps || steps.Count == 0) throw new Fail("bad_request", "batch needs steps: a list of actions.");
        if (steps.Count > MaxSteps) throw new Fail("bad_request", $"A batch holds at most {MaxSteps} steps; this one has {steps.Count}.");
        var results = new JsonArray();
        var ok = true;
        (IntPtr Win, string Name, int Step)? before = null;
        // A step that needs the person's yes is never inside a batch.
        Gate.InBatch = true;
        _batchBefore = new Dictionary<IntPtr, List<string>>();
        _batchOrder.Clear();
        try
        {
            foreach (var node in steps)
            {
                if (Dropped?.Invoke() == true)
                {
                    results.Add(new JsonObject { ["ok"] = false, ["code"] = "dropped", ["say"] = DroppedSay });
                    ok = false;
                    break;
                }
                if (node is not JsonObject s0)
                {
                    results.Add(new JsonObject { ["ok"] = false, ["code"] = "bad_request", ["say"] = "A step is an object: {\"action\": …}." });
                    ok = false;
                    break;
                }
                var step = (JsonObject)s0.DeepClone();
                // The batch's app and window are every step's, unless a step names its own app.
                var own = step["app"] != null;
                if (!own && req["app"] != null) step["app"] = req["app"]!.DeepClone();
                if (!own && step["window"] == null && req["window"] != null) step["window"] = req["window"]!.DeepClone();
                var action = J.S(step, "action") ?? "";
                var types = action is "type" or "keys";
                int? pid = J.S(step, "app") is { } a ? Apps.Find(a)?.Pid : _currentPid;
                var had = pid is int p ? WindowsOf(p).FirstOrDefault(w => w == Native.Root(Native.GetForegroundWindow())) : IntPtr.Zero;
                if (types && step["ref"] == null && step["find"] == null && step["window"] == null && before is { } b && pid is int p2
                    && StrayFocus(p2, b) is { } stray)
                {
                    results.Add(new JsonObject { ["ok"] = false, ["code"] = "focus_moved", ["say"] = stray });
                    ok = false;
                    break;
                }
                var r = await Run(step, inBatch: true);
                if (r["ok"]?.GetValue<bool>() == true)
                {
                    if (types) before = null;
                    else if (before == null && had != IntPtr.Zero) before = (had, $"the window “{Title(had)}”", results.Count + 1);
                }
                if (J.S(r, "code") == "asked")
                {
                    if (results.Count == 0)
                        r["say"] = (J.S(r, "say") ?? "") + " (This step is the first of a batch: send the whole batch again, unchanged.)";
                    else
                    {
                        // Steps before it are done: a kept answer would be for a batch that must not be sent again.
                        (Gate.Asker as AwayAsker)?.Desk.Drop(Gate.Agent, "moved_on");
                        r["say"] = HandsGate.AskedInBatch(results.Count, (Gate.Asker as AwayAsker)?.Remotely == true);
                    }
                }
                results.Add(r);
                if (r["ok"]?.GetValue<bool>() != true)
                {
                    ok = false;
                    break;
                }
            }
            var say = ok ? $"All {steps.Count} steps done." : $"Stopped at step {results.Count} of {steps.Count}: {J.S((JsonObject)results[^1]!, "say")}";
            var outObj = new JsonObject { ["ok"] = ok, ["steps"] = results, ["done"] = ok ? results.Count : results.Count - 1 };
            // What the steps changed, all told: each window they worked is read once and compared with how it read
            // before the first of them.
            var changed = new List<string>();
            // A step worked from a picture told what it changed there itself; the last picture of a change goes with the
            // batch's answer (one close-up of where a click went only when that click was the last step).
            for (var i = 0; i < results.Count; i++)
            {
                if (results[i] is not JsonObject sr) continue;
                if (sr["by_picture"] != null)
                {
                    outObj["by_picture"] = true;
                    if (sr["changed"] is JsonArray seenLines && seenLines.Count > 0)
                    {
                        changed.Add($"Step {i + 1}, in its picture:");
                        changed.AddRange(seenLines.Select(x => x?.GetValue<string>() ?? ""));
                        sr.Remove("changed");
                    }
                }
                if (sr["image"] is JsonNode img)
                {
                    var aim = J.S(sr, "image_kind") == "aim";
                    if (!aim || i == results.Count - 1)
                    {
                        outObj["image"] = img.DeepClone();
                        outObj["image_type"] = sr["image_type"]?.DeepClone() ?? "image/jpeg";
                        outObj.Remove("image_box");
                        outObj.Remove("image_kind");
                        if (sr["image_box"] is JsonNode box) outObj["image_box"] = box.DeepClone();
                        if (aim) outObj["image_kind"] = "aim";
                        outObj["image_step"] = i + 1;
                    }
                }
                foreach (var key in new[] { "image", "image_type", "image_box", "image_kind" }) sr.Remove(key);
            }
            var cut = false;
            var read = 0;
            var unread = 0;
            foreach (var key in _batchOrder.ToList())
            {
                if (!_batchBefore.TryGetValue(key, out var was)) continue;
                if (!Native.IsWindow(key))
                {
                    _told.Remove(key);
                    unread++;
                    continue;
                }
                // This reading passes the gate like any other: after a stop, a lock or the switch going off, nothing is read.
                List<string> lines;
                try
                {
                    if (Dropped?.Invoke() == true) throw new Fail("dropped", DroppedSay);
                    Gate.General();
                    var app = Apps.Of(Apps.PidOf(key)) ?? throw new Fail("gone", "");
                    Enter(app, key, Use.Read);
                    lines = WalkWindow(key).Lines();
                }
                catch (Fail f)
                {
                    unread++;
                    if (f.Code == "never") say += " " + NotRead(f).Replace("The window now", "A window now");
                    continue;
                }
                read++;
                var bare = OutlineText.Bare(lines);
                _baselines[key] = (bare, DateTime.Now);
                var mine = OutlineText.Diff(was, bare, lines);
                Heard(key, was, lines, mine.Count <= MaxChanged);
                if (mine.Count > MaxChanged)
                {
                    mine = mine.Take(MaxChanged).ToList();
                    cut = true;
                }
                if (_batchOrder.Count > 1 && mine.Count > 0) changed.Add($"In “{Title(key)}”:");
                changed.AddRange(mine);
            }
            if (changed.Count > 0)
            {
                outObj["changed"] = J.Arr(changed);
                if (cut) say += " More lines changed than are listed: look again for the rest.";
            }
            else if (read > 0 && unread == 0) say += " The window reads the same as before the steps.";
            outObj["say"] = say;
            if (!ok && results[^1] is JsonObject lastStep)
            {
                if (J.S(lastStep, "code") is { } why) outObj["code"] = why;
                if (J.S(lastStep, "url") is { } page) outObj["url"] = page;
            }
            return outObj;
        }
        finally
        {
            Gate.InBatch = false;
            _batchBefore = null;
            _batchOrder.Clear();
        }
    }

    // ── Small helpers ──

    public static async Task<bool> Poll(double seconds, Func<bool> test)
    {
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed.TotalSeconds < seconds)
        {
            if (test()) return true;
            await Task.Delay(25);
        }
        return test();
    }

    static bool IsTimeout(COMException e) => (uint)e.HResult is 0x80131505 or 0x80040202;
}
