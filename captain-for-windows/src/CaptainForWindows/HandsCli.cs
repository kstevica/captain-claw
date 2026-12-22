// The hands from outside, on the fixture window (never on the person's own windows):
//   --hands-link   the channel (HandsLink) against a deck, for a check that drives it from the deck's side:
//                  -deckURL <address> and CAPTAIN_FOR_WINDOWS_TOKEN say which deck and this PC's token for it;
//                  --answers once,yes,none,…  what a stand-in answers to the questions, in order (then: no answer);
//                  --off  the switch starts off;  --ask-app  the fixture has to be asked for, like any app;
//                  --canvas  the fixture's drawn window (Captain canvas) opens with it;
//                  --live <seconds>  live view on, a picture at that pace (0: as fast as they are described);
//                  --nobody  nobody is at the PC: its questions run out unanswered, unless "click:<answer>" comes;
//                  --away  away mode starts on.
//                  Prints a line of JSON per event; reads "on", "off", "let", "away", "back", "later" (the update
//                  note's Later), "click:<answer>" and "quit" on stdin.
//   --selftest-hands  every act and rule, run here against the fixture, with a stand-in for the person and a
//                  clipboard of its own. Prints a line per check and a summary; exits 1 when one fails.
//                  --only page,speed,live,canvas,pad,files,link  runs only those parts (W3's and W4's), for a quicker look.
// The person's own switch, answers and clipboard are neither read nor changed.

using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows.Threading;
using Captain.Core;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

/// The fixture window, started for one run and stopped after it (by its own pid).
sealed class HandsFixture : IDisposable
{
    public required Process Proc;
    public required string StatePath;
    public IntPtr Hwnd;
    public int Pid => Proc.Id;
    public string App => $"pid:{Pid}";

    /// *canvas*: its drawn window (Captain canvas) opens with it.
    public static HandsFixture Start(bool canvas = false)
    {
        var path = Path.Combine(Path.GetTempPath(), $"captain-hands-fixture-{Environment.ProcessId}.json");
        try { File.Delete(path); } catch { }
        var proc = Process.Start(new ProcessStartInfo(HandsTrial.FixtureExe(), $"--kind hands --state \"{path}\"" + (canvas ? " --canvas" : "")) { UseShellExecute = false })
                   ?? throw new InvalidOperationException("the fixture didn't start");
        var f = new HandsFixture { Proc = proc, StatePath = path };
        var until = DateTime.Now.AddSeconds(20);
        while (DateTime.Now < until)
        {
            var s = f.State();
            if (Target.Flag(s, "ready") && s.TryGetValue("hwnd", out var h) && h.ValueKind == JsonValueKind.Number)
            {
                f.Hwnd = new IntPtr(h.GetInt64());
                return f;
            }
            Thread.Sleep(100);
        }
        f.Dispose();
        throw new TimeoutException("the fixture didn't start");
    }

    public Dictionary<string, JsonElement> State()
    {
        for (var i = 0; i < 5; i++)
        {
            try
            {
                if (!File.Exists(StatePath)) return new();
                using var doc = JsonDocument.Parse(File.ReadAllText(StatePath));
                return doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.Clone());
            }
            catch (IOException) { Thread.Sleep(20); }
            catch (JsonException) { Thread.Sleep(20); }
        }
        return new();
    }

    public int Int(string k) => Target.Int(State(), k);
    public bool Flag(string k) => Target.Flag(State(), k);
    public string Str(string k) => Target.Str(State(), k);

    public void Dispose()
    {
        try { if (!Proc.HasExited) Proc.Kill(entireProcessTree: true); } catch { }
        try { File.Delete(StatePath); } catch { }
    }
}

static class HandsCli
{
    static readonly JsonSerializerOptions Compact = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    static void Out(object o)
    {
        Console.WriteLine(JsonSerializer.Serialize(o, Compact));
        Console.Out.Flush();
    }

    // ── --hands-link ──

    public static int Link(string[] args)
    {
        var token = Home.TokenOverride;
        var deck = Prefs.CleanDeckUrl(Program.Arg(args, "-deckURL") ?? Home.DeckOverride);
        if (token == null || string.IsNullOrEmpty(deck))
        {
            Out(new Dictionary<string, object> { ["event"] = "error", ["say"] = "needs -deckURL and CAPTAIN_FOR_WINDOWS_TOKEN" });
            return 2;
        }
        using var fx = HandsFixture.Start(args.Contains("--canvas"));
        var store = new HandsStore(null) { Front = false };   // the test window stays behind: the person may be working
        // Files pass through a folder of the check's own (--files), never the person's Downloads\Captain.
        store.FilesFolder = Program.Arg(args, "--files") ?? Path.Combine(Path.GetTempPath(), $"captain-hands-link-{Environment.ProcessId}");
        var answers = (Program.Arg(args, "--answers") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(a => a == "none" ? null : a);
        var asker = new ScriptAsker(answers);
        // --nobody: nobody is at the PC; its questions run out unanswered (away mode's checks).
        var nobody = new WaitAsker();
        IAsker atPc = args.Contains("--nobody") ? nobody : asker;
        using var link = new HandsLink(store, () => atPc) { Machine = Home.Machine, Version = Home.Version, KeepsAwake = false };
        if (!args.Contains("--ask-app") && Apps.Of(fx.Pid) is { } app) link.PreAllowed = new HashSet<string> { app.Key };
        // Live view on, at this pace (seconds; 0: as fast as they are described).
        if (Program.Arg(args, "--live") is { } pace && double.TryParse(pace, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var every))
        {
            link.LiveOn = () => true;
            link.LivePace = () => every;
        }
        InputWatch.Enable(true);
        link.Configure(deck, token);
        store.On = !args.Contains("--off");
        if (args.Contains("--away")) store.SetAway(true);
        Out(new Dictionary<string, object> { ["event"] = "started", ["fixture"] = fx.App, ["state"] = fx.StatePath, ["files"] = store.FilesPath });

        using var quit = new CancellationTokenSource();
        var printer = Task.Run(async () =>
        {
            var last = "";
            while (!quit.IsCancellationRequested)
            {
                var asked = asker.Asked.Concat(nobody.Asked).Select(a => a.Title).ToList();
                var stopped = store.Stopped;
                var record = store.Log.Select(l => l.Words).ToList();
                var spent = link.Spent;
                var away = store.Away;
                var up = link.Updates;
                var now = $"{link.Words}|{asked.Count}|{string.Join(",", stopped)}|{record.Count}|{link.Live.Words}|{spent}|{away}|{up.Served}|{up.State}|{up.Offer}";
                if (now != last)
                {
                    last = now;
                    Out(new Dictionary<string, object>
                    {
                        ["event"] = "state", ["link"] = link.Words, ["connected"] = link.Connected, ["asked"] = asked,
                        ["stopped"] = stopped, ["record"] = record, ["live"] = link.Live.Words, ["deck_live"] = link.DeckLive,
                        ["away"] = away, ["deck_away"] = link.DeckAway,
                        ["cost"] = new Dictionary<string, int> { ["walks"] = spent.Walks, ["walk_ms"] = spent.WalkMs, ["reused"] = spent.Reused },
                        // What the deck said about the app it hands out, as this copy works it out (W6).
                        ["update"] = new Dictionary<string, object>
                        {
                            ["mine"] = up.Mine, ["served"] = up.Served, ["state"] = Updates.StateWord(up.State), ["offer"] = up.Offer, ["line"] = up.Line,
                        },
                    });
                }
                try { await Task.Delay(100, quit.Token); } catch (OperationCanceledException) { }
            }
        });
        string? line;
        while ((line = Console.In.ReadLine()) != null)
        {
            switch (line.Trim())
            {
                case "on": store.On = true; break;
                case "off": store.On = false; break;
                case "let": store.LetAll(); break;
                case "away": store.SetAway(true); break;
                case "back": store.SetAway(false); break;
                case "later": link.Updates.Later = link.Updates.Served; break;
                case "quit": goto done;
                case var word when word.StartsWith("click:", StringComparison.Ordinal): nobody.Click(word[6..]); break;
            }
        }
        done:
        quit.Cancel();
        try { printer.Wait(1000); } catch { }
        InputWatch.Enable(false);
        return 0;
    }

    // ── --selftest-hands ──

    public static int Selftest(string[] args)
    {
        // The frame, the pointer and the questions' windows live on a thread of their own, as in the tray app.
        Dispatcher? ui = null;
        using var uiReady = new ManualResetEventSlim();
        var uiThread = new Thread(() =>
        {
            ui = Dispatcher.CurrentDispatcher;
            uiReady.Set();
            Dispatcher.Run();
        }) { IsBackground = true, Name = "Captain self-test UI" };
        uiThread.SetApartmentState(ApartmentState.STA);
        uiThread.Start();
        uiReady.Wait();
        try
        {
            // The person's window stays in front: the fixture opens behind it, as an agent's app would be.
            var person = Native.GetForegroundWindow();
            using var fx = HandsFixture.Start();
            Thread.Sleep(400);
            if (person != IntPtr.Zero && Native.Root(Native.GetForegroundWindow()) == fx.Hwnd) Native.SetForegroundWindow(person);
            var t = new HandsTest(fx, ui!, person) { Out = Program.Arg(args, "--out"), Only = Program.Arg(args, "--only") };
            if (t.Out != null) Directory.CreateDirectory(t.Out);
            Task.Run(t.Run).GetAwaiter().GetResult();
            return t.Failed == 0 ? 0 : 1;
        }
        finally
        {
            InputWatch.Enable(false);
            ui?.InvokeShutdown();
        }
    }
}

/// The self-test's checks. Each says what is true when it passes; a line "note" is what was seen, not judged.
sealed partial class HandsTest
{
    const string Agent = "selftest";
    const string Other = "selftest-other";
    const string DeckBase = "http://127.0.0.1:59871";

    readonly HandsFixture _fx;
    readonly Dispatcher _ui;
    readonly IntPtr _person;
    readonly HandsStore _store = new(null);
    readonly ScriptAsker _asker = new();
    readonly MemoryBoard _board = new();
    readonly Frames _frames;
    readonly AgentPointer _pointer;
    readonly string _key;
    readonly List<string> _failed = new();
    readonly List<string> _notes = new();
    int _passed;
    HandsGate _g = null!;
    Session _s = null!;

    public int Failed => _failed.Count;

    /// Where pictures of Captain's own windows go (--out), when asked for.
    public string? Out;

    /// Only these parts (--only canvas,pad,files,link,questions), when asked for.
    public string? Only;

    bool Wanted(string part) => Only == null || Only.Split(',', StringSplitOptions.TrimEntries).Contains(part);

    public HandsTest(HandsFixture fx, Dispatcher ui, IntPtr person)
    {
        _fx = fx;
        _ui = ui;
        _person = person;
        _frames = new Frames(ui);
        _pointer = new AgentPointer(ui);
        _key = Apps.Of(fx.Pid)?.Key ?? throw new InvalidOperationException("the fixture isn't seen as an app");
        _store.NameAgent(Agent, "Test agent");
        _store.NameAgent(Other, "Other agent");
    }

    // ── Small things ──

    void Check(string name, bool pass, string detail = "")
    {
        if (pass) _passed++;
        else _failed.Add(name);
        Console.WriteLine((pass ? "PASS " : "FAIL ") + name + (pass || detail.Length == 0 ? "" : " — " + OutlineText.Cut(detail.Replace("\n", " ⏎ "), 1500)));
        Console.Out.Flush();
    }

    void Note(string words)
    {
        _notes.Add(words);
        Console.WriteLine("NOTE " + words);
        Console.Out.Flush();
    }

    (HandsGate, Session) Fresh(string agent = Agent, bool allowed = true)
    {
        var g = new HandsGate(_store, agent, _asker, new List<string> { DeckBase }) { AskTimeout = 5 };
        if (allowed) lock (g.Once) g.Once.Add(_key);
        InputWatch.Add(g);
        _frames.Watch(g);
        var s = new Session(g) { Board = _board, Travel = _pointer.Travel, PointerDone = _pointer.Done, PointerAt = _pointer.At };
        return (g, s);
    }

    JsonObject R(string action, params (string K, object? V)[] kv)
    {
        var o = new JsonObject { ["action"] = action, ["app"] = _fx.App };
        foreach (var (k, v) in kv)
        {
            if (v == null) o.Remove(k);
            else o[k] = v is JsonNode n ? n.DeepClone() : JsonSerializer.SerializeToNode(v);
        }
        return o;
    }

    Task<JsonObject> Do(string action, params (string K, object? V)[] kv) => _s.Run(R(action, kv));

    static bool Ok(JsonObject o) => o["ok"]?.GetValue<bool>() == true;
    static string Code(JsonObject o) => o["code"]?.GetValue<string>() ?? "";
    static string Say(JsonObject o) => o["say"]?.GetValue<string>() ?? "";
    static string All(JsonObject o) => OutlineText.Result("x", o)["content"]?.GetValue<string>() ?? "";
    static string Why(JsonObject o) => $"{Code(o)}: {Say(o)}";

    async Task<bool> Until(Func<bool> cond, double seconds = 3)
    {
        var until = DateTime.Now.AddSeconds(seconds);
        while (DateTime.Now < until)
        {
            if (cond()) return true;
            await Task.Delay(50);
        }
        return cond();
    }

    bool FixtureInFront()
    {
        var fg = Native.Root(Native.GetForegroundWindow());
        return fg == _fx.Hwnd || Apps.PidOf(fg) == _fx.Pid;
    }

    int AskedCount => _asker.Asked.Count;

    /// The person's window back in front, when the fixture took it.
    void SendBack()
    {
        if (FixtureInFront() && _person != IntPtr.Zero && Native.IsWindow(_person)) Native.TakeFront(_person);
    }

    // ── The run ──

    public async Task Run()
    {
        InputWatch.Enable(true);
        _store.On = true;
        // The window stays behind unless a step needs it in front (keys, typing, a real click): the person may be
        // working. Bringing it forward is checked on its own (Keys).
        _store.Front = false;
        (_g, _s) = Fresh();
        var personWindow = _person;

        if (Only == null)
        {
            await Looking();
            await Acting();
            await EffectsWaitsBatches();
            await Refs();
            await TheSwitch();
            await AppByApp();
            await NeverWhatever();
            await YesFirst();
            await Keys();
            await PersonsInput();
            await Stop();
            await Minimized();
            await ThePointer();
        }
        if (Wanted("questions")) await Questions();
        if (Wanted("link")) Fitted();
        if (Wanted("files")) await Files();
        if (Wanted("canvas")) await Canvas();
        if (Wanted("pad")) await DragPad();
        // W4's after W3's, so these find the fixture as they always did.
        if (Wanted("page")) await PagePart();
        if (Wanted("speed")) await Speed();
        if (Wanted("live")) await LiveViewPart();
        if (Only == null) Record();

        _frames.CloseAll();
        // The person's window back in front, if it was theirs.
        if (personWindow != IntPtr.Zero && Native.IsWindow(personWindow) && Apps.PidOf(personWindow) != _fx.Pid) Native.SetForegroundWindow(personWindow);
        Console.WriteLine(JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["passed"] = _passed, ["failed"] = _failed.Count, ["failures"] = _failed, ["notes"] = _notes,
        }, new JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
    }

    // ── Looking ──

    async Task Looking()
    {
        var front = FixtureInFront();
        var apps = await _s.Run(new JsonObject { ["action"] = "apps" });
        Check("apps lists the fixture", Ok(apps) && All(apps).Contains("Captain hands fixture"), All(apps));

        var look = await Do("look");
        var outline = All(look);
        Check("look: the window as an outline", Ok(look) && outline.Contains("Press me") && outline.Contains("Tick me") && outline.Contains("Name"), outline);
        Check("the answer says which app was worked", look["in_exe"]?.GetValue<string>() == "captain.fixture.exe", look["in_exe"]?.ToString() ?? "");
        var controls = outline.Split('\n').Where(l => l.TrimStart().StartsWith("[") || l.Contains("button “")).ToList();
        Check("look: every control has a ref", controls.Count > 5 && outline.Split('\n').Where(l => l.Contains("button “")).All(l => l.Contains("[")), outline);
        Check("look: a secret field shows no value", outline.Contains("secret field") && !outline.Contains("secret field “Password” = "), outline);
        Check("look: a list that draws only what shows says how many rows it holds, all of them counted", System.Text.RegularExpressions.Regex.IsMatch(outline, @"list “Rows” — 40 rows, \d+ on screen"), outline);

        var far = await Do("find", ("find", "Row 37"));
        Check("find reads the rows that are off screen, even those not drawn yet", Ok(far) && All(far).Contains("“Row 37”") && All(far).Contains("not drawn"), All(far));
        var none = await Do("find", ("find", "Zebra crossing"));
        Check("find says when nothing matches", !Ok(none) || All(none).Contains("No") || All(none).Contains("nothing"), All(none));
        Check("reading left the fixture where it was", FixtureInFront() == front, $"in front before: {front}, after: {FixtureInFront()}");
    }

    // ── Acting ──

    async Task Acting()
    {
        var wasFront = FixtureInFront();
        var press = await Do("press", ("find", "Press me"));
        Check("press a button", Ok(press) && await Until(() => _fx.Int("button") == 1), Why(press));
        await Task.Delay(200);
        Note($"requirement 1: a press through UI Automation {(wasFront ? "on the window in front" : FixtureInFront() ? "brought the window behind to the front" : "left the window behind where it was")}");
        SendBack();
        var tickFront = FixtureInFront();

        var tick = await Do("tick", ("find", "Tick me"));
        Check("tick a checkbox", Ok(tick) && await Until(() => _fx.Flag("check")), Why(tick));
        await Task.Delay(200);
        Note($"requirement 1: a tick through UI Automation {(tickFront ? "on the window in front" : FixtureInFront() ? "brought the window behind to the front" : "left the window behind where it was")}");
        SendBack();
        var setFront = FixtureInFront();
        var again = await Do("tick", ("find", "Tick me"));
        Check("tick again: already on, nothing pressed", Ok(again) && Say(again).Contains("already"), Why(again));
        var untick = await Do("tick", ("find", "Tick me"), ("on", false));
        Check("untick", Ok(untick) && await Until(() => !_fx.Flag("check")), Why(untick));

        var name = await Do("set_text", ("find", "Name"), ("text", "Ada"));
        Check("text into a field (the app is told)", Ok(name) && await Until(() => _fx.Str("field") == "Ada"), Why(name) + " field=" + _fx.Str("field"));
        await Task.Delay(200);
        Note($"requirement 1: setting a field's text through UI Automation {(setFront ? "on the window in front" : FixtureInFront() ? "brought the window behind to the front" : "left the window behind where it was")}");
        SendBack();
        var more = await Do("set_text", ("find", "Notes"), ("text", " and more"), ("mode", "append"));
        Check("text appended in a text box", Ok(more) && await Until(() => _fx.Str("textView") == "start and more"), Why(more) + " notes=" + _fx.Str("textView"));
        var secret = await Do("set_text", ("find", "Password"), ("text", "hunter2"));
        Check("a secret field is refused", !Ok(secret) && Code(secret) == "secret" && _fx.Int("secretEdits") == 0, Why(secret));
        var typeSecret = await Do("type", ("find", "Password"), ("text", "hunter2"));
        Check("typing into a secret field is refused", !Ok(typeSecret) && _fx.Int("secretEdits") == 0, Why(typeSecret));

        var row = await Do("select", ("find", "Row 3"));
        Check("select a row", Ok(row) && await Until(() => _fx.Int("selectedRow") == 3), Why(row));
        var pick = await Do("select", ("find", "Choice"), ("option", "Three"));
        Check("choose a drop-down's option", Ok(pick) && await Until(() => _fx.Str("popup") == "Three"), Why(pick));
        var missing = await Do("select", ("find", "Choice"), ("option", "Seventeen"));
        var closed = await Do("look");
        Check("a drop-down option that isn't there: said, list closed", !Ok(missing) && !All(closed).Contains("combo box “Choice” = “Three” — open") && !All(closed).Contains(" open"), Why(missing));

        var menu = await Do("menu", ("path", "Fixture > Bump"));
        Check("a menu command by its place", Ok(menu) && await Until(() => _fx.Int("menu") == 1), Why(menu));
        var list = await Do("menu", ("path", "Fixture"));
        Check("a menu's contents, listed", Ok(list) && All(list).Contains("Bump") && All(list).Contains("Delete Everything"), All(list));
        var noSuch = await Do("menu", ("path", "Fixture > Frobnicate"));
        Check("a menu command that isn't there", !Ok(noSuch) && Say(noSuch).Contains("Bump"), Why(noSuch));
        var openMenus = await Do("look");
        Check("…and the menus were closed again", !All(openMenus).Contains("“Bump”"), All(openMenus));

        var off = await Do("press", ("find", "Not now"));
        Check("a greyed-out button is refused", !Ok(off) && Code(off) == "off", Why(off));

        _board.Set("words from the fixture's clipboard");
        var read = await _s.Run(new JsonObject { ["action"] = "clipboard" });
        Check("the clipboard is read", Ok(read) && read["text"]?.GetValue<string>() == "words from the fixture's clipboard", read.ToJsonString());
        var set = await _s.Run(new JsonObject { ["action"] = "clipboard", ["text"] = "put there by the agent" });
        Check("the clipboard is set", Ok(set) && _board.Text() == "put there by the agent", Why(set));
        Check("none of the plain acts above asked the person anything", AskedCount == 0, string.Join(" | ", _asker.Asked.Select(a => a.Title)));

        var frame = _frames.Now().FirstOrDefault(f => f.Agent == Agent);
        if (Out != null) { await Task.Delay(300); _frames.Pictures(Out); }
        Check("the frame is on the window the agent works in", await Until(() => _frames.Now().Any(f => f.Agent == Agent && f.Window == _fx.Hwnd && f.Visible), 2),
            $"{frame.Window} {frame.Visible}");
        _g.Release();
        Check("…and goes when its turn is over", await Until(() => !_frames.Now().Any(f => f.Agent == Agent && f.Visible), 2));
    }

    // ── Effects, waits, batches ──

    async Task EffectsWaitsBatches()
    {
        var batch = await Do("batch", ("steps", new JsonArray(
            new JsonObject { ["action"] = "press", ["find"] = "Open sheet" },
            new JsonObject { ["action"] = "set_text", ["find"] = "Save As", ["text"] = "report", ["window"] = "Save As" },
            new JsonObject { ["action"] = "press", ["find"] = "Save", ["window"] = "Save As", ["kind"] = "button" })));
        Check("a batch: open a dialog, fill it, save it — one round", Ok(batch) && await Until(() => _fx.Str("sheetSaved") == "report"), Why(batch) + " " + All(batch));
        Check("a batch says what is different after all its steps, not after each (the dialog came and went)",
            All(batch).Contains("All 3 steps done") && !All(batch).Contains("Opened:"), All(batch));

        var half = await Do("batch", ("steps", new JsonArray(
            new JsonObject { ["action"] = "press", ["find"] = "Open sheet" },
            new JsonObject { ["action"] = "press", ["find"] = "Frobnicate everything" },
            new JsonObject { ["action"] = "press", ["find"] = "Press me" })));
        Check("a batch stops at the first step that fails", !Ok(half) && (half["steps"] as JsonArray)?.Count == 2 && _fx.Int("button") == 1, Why(half));
        Check("a batch stopped half-way says what is different so far: the dialog is there", All(half).Contains("Save As"), All(half));
        var cancel = await Do("press", ("find", "Cancel"), ("window", "Save As"));
        Check("press in a named window (the dialog)", Ok(cancel), Why(cancel));
        var gone = await Do("wait", ("window", "Save As"), ("gone", true), ("timeout", 3));
        Check("wait until a window is gone", Ok(gone), Why(gone));

        var steps = new JsonArray();
        for (var i = 0; i < 11; i++) steps.Add(new JsonObject { ["action"] = "find", ["find"] = "Press me" });
        var tooMany = await Do("batch", ("steps", steps));
        Check("a batch over ten steps is refused", !Ok(tooMany) && Code(tooMany) == "bad_request", Why(tooMany));

        var later = await Do("press", ("find", "Later"));
        var waited = await Do("wait", ("text", "Done later"), ("timeout", 5));
        Check("wait until a text appears", Ok(later) && Ok(waited), Why(waited));
        var clock = Stopwatch.StartNew();
        var never = await Do("wait", ("text", "A text that never comes"), ("timeout", 1));
        Check("wait gives up at its time limit", !Ok(never) && Code(never) == "timeout" && clock.Elapsed.TotalSeconds < 4, Why(never));
        clock.Restart();
        var pause = await _s.Run(new JsonObject { ["action"] = "wait", ["seconds"] = 0.5 });
        Check("a wait with only a time is a pause of that long", Ok(pause) && clock.Elapsed.TotalSeconds is >= 0.45 and < 3, Why(pause));

        var opened = await Do("press", ("find", "New window"));
        Check("the answer says a window opened, with its outline", Ok(opened) && All(opened).Contains("Second window") && All(opened).Contains("Thanks"), All(opened));
        var thanks = await Do("press", ("find", "Thanks"), ("window", "Second window"));
        Check("press in another window of the app", Ok(thanks) && await Until(() => _fx.Int("thanks") == 1), Why(thanks));
        var inMain = await Do("find", ("find", "Press me"));
        Check("with no window named, the app's other windows are searched too", Ok(inMain), Why(inMain));
        _asker.Then("yes");
        _store.Front = true;   // keys go only to the window in front
        var close = await Do("keys", ("keys", "alt+f4"), ("window", "Second window"));
        _store.Front = false;
        SendBack();
        Check("alt+f4: asked first; with a yes the window closes, and the answer says so",
            Ok(close) && _asker.Asked.Count == 1 && All(close).Contains("closed"), $"{Why(close)} {All(close)}");
        _asker.Clear();
        var then = await Do("press", ("find", "Press me"), ("then", $"Pressed {_fx.Int("button") + 1} times"));
        Check("what must follow a step can be plain words", Ok(then), Why(then));
        var thenFails = await Do("press", ("find", "Press me"), ("then", "Pressed 99 times"));
        Check("…and the step says so when it doesn't follow", !Ok(thenFails) && Code(thenFails) == "then_failed", Why(thenFails));
    }

    // ── Refs that outlive the element ──

    async Task Refs()
    {
        var look = await Do("look");
        var line = All(look).Split('\n').FirstOrDefault(l => l.Contains("button “Press me”")) ?? "";
        var r = line.Length > 0 && line.Contains('[') ? line[(line.IndexOf('[') + 1)..line.IndexOf(']')] : "";
        var count = _fx.Int("button");
        var byRef = await _s.Run(new JsonObject { ["action"] = "press", ["ref"] = r });
        Check("a ref from look works the element", r.Length > 0 && Ok(byRef) && await Until(() => _fx.Int("button") == count + 1), $"ref {r}: {Why(byRef)}");
        var noRef = await _s.Run(new JsonObject { ["action"] = "press", ["ref"] = "e9999" });
        Check("a ref that never was", !Ok(noRef) && Code(noRef) is "no_ref" or "look_again" or "not_found", Why(noRef));
        var scroll = await Do("scroll", ("find", "Act 39"));
        var after = await Do("look", ("full", true));
        Check("scroll a row into view", Ok(scroll) && All(after).Contains("Act 39"), Why(scroll) + " ⏎ " + All(after));
        var top = await Do("scroll", ("find", "Rows"), ("dir", "top"));
        var atTop = await Do("look", ("full", true));
        Check("scroll a list to its top", Ok(top) && All(atTop).Contains("Row 0"), Why(top) + " ⏎ " + All(atTop));
    }

    // ── The switch ──

    async Task TheSwitch()
    {
        var pressed = _fx.Int("button");
        _store.On = false;
        var look = await Do("look");
        var press = await Do("press", ("find", "Press me"));
        var apps = await _s.Run(new JsonObject { ["action"] = "apps" });
        _store.On = true;
        Check("switched off: looking is refused", !Ok(look) && Code(look) == "switched_off", Why(look));
        Check("switched off: acting is refused", !Ok(press) && Code(press) == "switched_off" && _fx.Int("button") == pressed, Why(press));
        Check("switched off: not even the list of apps", !Ok(apps) && Code(apps) == "switched_off", Why(apps));
    }

    // ── App by app ──

    async Task AppByApp()
    {
        var (g, s) = Fresh(Other, allowed: false);
        _asker.Clear();
        var listed = await s.Run(new JsonObject { ["action"] = "apps" });
        var line = All(listed).Split('\n').FirstOrDefault(l => l.Contains("Captain hands fixture") || l.Contains("Captain.Fixture")) ?? "";
        Check("an app not answered for is listed without its windows", !All(listed).Contains("Captain hands fixture") , line);

        _asker.Then((string?)null);
        var unanswered = await s.Run(R("look"));
        Check("an app not answered for: the person is asked", _asker.Asked.Count == 1 && _asker.Asked[0].Kind == "app", string.Join(" | ", _asker.Asked.Select(a => a.Title)));
        Check("no answer: nothing is read", !Ok(unanswered) && !All(unanswered).Contains("Press me"), Why(unanswered));

        _asker.Then("never");
        var no = await s.Run(R("look"));
        Check("answered Never: refused, and kept", !Ok(no) && Code(no) == "not_allowed" && _store.Answer(Other, _key) == "never", Why(no));
        var count = _asker.Asked.Count;
        var no2 = await s.Run(R("look"));
        Check("answered Never: not asked again", !Ok(no2) && _asker.Asked.Count == count, Why(no2));
        _store.Set(Other, _key, "Captain hands fixture", null);

        _asker.Then("once");
        var once = await s.Run(R("look"));
        count = _asker.Asked.Count;
        var once2 = await s.Run(R("look"));
        Check("answered Only now: allowed, not asked twice, not kept", Ok(once) && Ok(once2) && _asker.Asked.Count == count && _store.Answer(Other, _key) == null, Why(once));

        var (_, s3) = Fresh(Other, allowed: false);
        _asker.Then("always");
        var always = await s3.Run(R("look"));
        Check("answered Always: allowed and kept", Ok(always) && _store.Answer(Other, _key) == "always", Why(always));
        var (_, s4) = Fresh("selftest-third", allowed: false);
        _asker.Then((string?)null);
        count = _asker.Asked.Count;
        var third = await s4.Run(R("look"));
        Check("one agent's Always isn't another agent's", !Ok(third) && _asker.Asked.Count == count + 1, Why(third));
        _store.Set(Other, _key, "Captain hands fixture", null);

        _store.AnyApp = true;
        var (_, s5) = Fresh("selftest-any", allowed: false);
        count = _asker.Asked.Count;
        var any = await s5.Run(R("look"));
        Check("any app on: an app nobody answered for is used without the question, and nothing is kept",
            Ok(any) && _asker.Asked.Count == count && _store.Answer("selftest-any", _key) == null, Why(any));
        Check("…and the record says so once", _store.Log.Count(l => l.Agent == "selftest-any" && l.Words.Contains("without asking")) == 1,
            string.Join(" | ", _store.Log.Where(l => l.Agent == "selftest-any").Select(l => l.Words)));
        _store.Set("selftest-any", _key, "Captain hands fixture", "never");
        var stillNever = await s5.Run(R("look"));
        Check("any app on: an app answered Never stays never", !Ok(stillNever) && Code(stillNever) == "not_allowed", Why(stillNever));
        _store.Set("selftest-any", _key, "Captain hands fixture", null);
        var (gRemote, sRemote) = Fresh("selftest-remote", allowed: false);
        gRemote.Remote = "the deck's chat";
        var remote = await sRemote.Run(R("look"));
        Check("a task that didn't start at the PC: nothing is read while away mode is off", !Ok(remote) && Code(remote) == "away_off", Why(remote));
        _store.AnyApp = false;
        var (_, s6) = Fresh("selftest-any2", allowed: false);
        _asker.Then((string?)null);
        count = _asker.Asked.Count;
        var asked = await s6.Run(R("look"));
        Check("any app off again: an app nobody answered for is asked for", !Ok(asked) && _asker.Asked.Count == count + 1, Why(asked));
        _asker.Clear();
    }

    // ── Never, whatever the answers ──

    async Task NeverWhatever()
    {
        var own = await _s.Run(new JsonObject { ["action"] = "look", ["app"] = $"pid:{Environment.ProcessId}" });
        Check("this app's own windows: refused, nobody asked", !Ok(own) && Code(own) is "never" or "not_found" && AskedCount == 0, Why(own));
        var deck = await _s.Run(new JsonObject { ["action"] = "open", ["url"] = DeckBase + "/fd" });
        Check("the deck's address is never opened", !Ok(deck) && Code(deck) == "never", Why(deck));
        foreach (var (exe, name) in new[] { ("powershell.exe", "PowerShell"), ("regedit.exe", "Registry Editor"), ("keepass.exe", "KeePass") })
        {
            var why = NeverList.Why(new WindowFacts(exe, name), terminalsOn: exe != "powershell.exe");
            Check($"never, whatever the answer: {name}", why != null, "");
        }
        Check("terminals on: a terminal is asked for like any app", NeverList.Why(new WindowFacts("powershell.exe", "PowerShell"), terminalsOn: true) == null);
        await Task.CompletedTask;
    }

    // ── A yes before what can't be taken back ──

    async Task YesFirst()
    {
        _asker.Clear();
        _asker.Then("no");
        var no = await Do("press", ("find", "Send"), ("kind", "button"));
        Check("press “Send”: the person is asked first", _asker.Asked.Count == 1 && _asker.Asked[0].Kind == "yes", string.Join(" | ", _asker.Asked.Select(a => a.Title)));
        Check("answered no: not pressed", !Ok(no) && Code(no) == "refused" && _fx.Int("sent") == 0, Why(no));
        _asker.Then((string?)null);
        var none = await Do("press", ("find", "Send"), ("kind", "button"));
        Check("no answer: not pressed", !Ok(none) && _fx.Int("sent") == 0, Why(none));
        _asker.Then("yes");
        var yes = await Do("press", ("find", "Send"), ("kind", "button"));
        Check("answered yes: pressed, once", Ok(yes) && await Until(() => _fx.Int("sent") == 1), Why(yes));
        var count = _asker.Asked.Count;
        var inBatch = await Do("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "press", ["find"] = "Send", ["kind"] = "button" })));
        Check("inside a batch such a step is refused, and nobody is asked", !Ok(inBatch) && _asker.Asked.Count == count && _fx.Int("sent") == 1, Why(inBatch) + " " + All(inBatch));

        _asker.Then("no");
        var wipe = await Do("menu", ("path", "Fixture > Delete Everything"));
        Check("a menu command that deletes: asked, and not chosen on a no", !Ok(wipe) && Code(wipe) == "refused" && _fx.Int("deleted") == 0, Why(wipe));
        var table = Session.UiaShortcuts(_fx.Hwnd);
        Check("a WPF menu's shortcuts are read (its items are there only while it is open)",
            table.GetValueOrDefault("ctrl+shift+d") == "Delete Everything", string.Join(", ", table.Select(p => $"{p.Key}={p.Value}")));
        _asker.Then("no");
        _store.Front = true;   // keys go only to the window in front
        var keysWipe = await Do("keys", ("keys", "ctrl+shift+d"));
        _store.Front = false;
        Check("its shortcut: read as the command it stands for, and asked", !Ok(keysWipe) && Code(keysWipe) is "refused" && _fx.Int("deleted") == 0, Why(keysWipe));
        _asker.Then("no");
        var allow = await Do("tick", ("find", "Allow tracking"));
        Check("ticking “Allow …”: asked, and left alone on a no", !Ok(allow) && Code(allow) == "refused" && !_fx.Flag("allowed"), Why(allow));
        _asker.Then("no");
        var erase = await Do("select", ("find", "Choice"), ("option", "Erase"));
        Check("a drop-down option that erases: asked, and not chosen on a no", !Ok(erase) && Code(erase) == "refused" && _fx.Str("popup") == "Three", Why(erase));

        // Asking off: done without the question, and written down; never for what is asked at the PC only.
        _store.NoAsk = true;
        count = _asker.Asked.Count;
        var unasked = await Do("press", ("find", "Send"), ("kind", "button"));
        Check("asking off: a step that can't be taken back is done without the question, and the record says what went unasked",
            Ok(unasked) && _asker.Asked.Count == count && await Until(() => _fx.Int("sent") == 2) && _store.Log.Any(l => l.Words.StartsWith("Not asked")), Why(unasked));
        var batchUnasked = await Do("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "press", ["find"] = "Send", ["kind"] = "button" })));
        Check("asking off: such a step also runs inside a batch", Ok(batchUnasked) && await Until(() => _fx.Int("sent") == 3), Why(batchUnasked));
        _store.NoAsk = false;
        _asker.Then("no");
        var back = await Do("press", ("find", "Send"), ("kind", "button"));
        Check("asking on again: the question is back, and a no is a no", !Ok(back) && _asker.Asked.Count == count + 1 && _fx.Int("sent") == 3, Why(back));
    }

    // ── Keys and typing: these need the window in front ──

    async Task Keys()
    {
        _asker.Clear();
        // The person's window back in front: the fixture is behind it, as the window an agent works in often is.
        SendBack();
        var behind = await Until(() => !FixtureInFront(), 2);
        var menus = _fx.Int("menu");
        _store.Front = false;
        var refused = await Do("keys", ("keys", "ctrl+shift+b"));
        Check("Front off: keys to a window behind are refused, nothing sent", behind && !Ok(refused) && Code(refused) == "needs_front" && _fx.Int("menu") == menus,
            $"behind: {behind}; {Why(refused)}");
        _store.Front = true;
        var keys = await Do("keys", ("keys", "ctrl+shift+b"));
        Check("Front on: the window comes forward, and the shortcut is sent to it", Ok(keys) && await Until(() => _fx.Int("menu") == menus + 1) && FixtureInFront(), Why(keys));
        Check("a harmless shortcut isn't asked about", _asker.Asked.Count == 0);
        var typed = await Do("type", ("find", "Name"), ("text", " Lovelace"));
        Check("typing goes to the field", Ok(typed) && await Until(() => _fx.Str("field").EndsWith(" Lovelace")), Why(typed) + " field=" + _fx.Str("field"));
        var win = await Do("keys", ("keys", "win+r"));
        Check("the Windows key is never pressed", !Ok(win) && Code(win) == "never", Why(win));
        var alttab = await Do("keys", ("keys", "alt+tab"));
        Check("switching windows by keys is refused", !Ok(alttab) && Code(alttab) == "cant", Why(alttab));
        var cmd = await Do("keys", ("keys", "cmd+shift+b"));
        Check("cmd is ctrl on Windows, and it says so", Ok(cmd) && Say(cmd).Contains("cmd is ctrl") && await Until(() => _fx.Int("menu") == menus + 2), Why(cmd));

        // Enter in a dialog presses its default button: “OK” on “delete all the items”.
        _asker.Then("no");
        var clear = await Do("press", ("find", "Clear list"));
        var enter = await Do("keys", ("keys", "enter"), ("window", "Clear list"));
        Check("Enter where it would press OK on a delete: asked, and not sent on a no", Ok(clear) && !Ok(enter) && Code(enter) == "refused" && _fx.Int("confirmed") == 0,
            $"{Why(clear)}; {Why(enter)}; asked {string.Join(" | ", _asker.Asked.Select(a => a.Title))}");
        _asker.Then("no");
        var ok = await Do("press", ("find", "OK"), ("window", "Clear list"));
        Check("pressing that OK: asked, and not pressed on a no", !Ok(ok) && Code(ok) == "refused" && _fx.Int("confirmed") == 0, Why(ok));
        await Do("press", ("find", "Cancel"), ("window", "Clear list"));
        await Do("wait", ("window", "Clear list"), ("gone", true), ("timeout", 3));
        _asker.Clear();
    }

    // ── The person's own input (a made-up event with no mark of ours stands in for their hand) ──

    async Task PersonsInput()
    {
        var look = await Do("press", ("find", "Press me"));
        var before = _fx.Int("button");
        Native.GetWindowRect(_fx.Hwnd, out var r);
        var at = new Native.POINT { X = (r.Left + r.Right) / 2, Y = r.Bottom - 30 };
        var mine = Native.Root(Native.WindowFromPoint(at)) == _fx.Hwnd;
        InputWatch.Feed(InputWatch.Kind.Click, at: at);
        Check("the person clicks in the window: the agent is paused", mine && _g.Paused, $"window under the point is the fixture's: {mine}; {Why(look)}");
        var refused = await Do("press", ("find", "Press me"));
        Check("paused: acting is refused, and says how to go on", !Ok(refused) && Code(refused) == "paused" && Say(refused).Contains("Go on") && _fx.Int("button") == before, Why(refused));
        var read = await Do("find", ("find", "Press me"));
        Check("paused: reading still works", Ok(read), Why(read));
        Check("the frame turns to paused", await Until(() => _frames.Now().Any(f => f.Agent == Agent && f.Visible), 2));
        if (Out != null) { await Task.Delay(300); _frames.Pictures(Out); }
        _g.GoOn();
        var again = await Do("press", ("find", "Press me"));
        Check("Go on: it acts again", Ok(again) && await Until(() => _fx.Int("button") == before + 1), Why(again));

        InputWatch.Feed(InputWatch.Kind.Key);
        Check("the person types in the window: paused too", _g.Paused == FixtureInFront(), $"in front: {FixtureInFront()}, paused: {_g.Paused}");
        _g.GoOn();
        await Task.Delay((int)(Input.TypingFor * 1000) + 100);   // their typing is over
    }

    // ── Stop ──

    async Task Stop()
    {
        await Do("press", ("find", "Press me"));
        InputWatch.Feed(InputWatch.Kind.Key, esc: true);
        await Task.Delay(120);
        InputWatch.Feed(InputWatch.Kind.Key, esc: true);
        var stopped = await Do("press", ("find", "Press me"));
        Check("Esc twice: the agent at work is stopped", _store.IsStopped(Agent) && !Ok(stopped) && Code(stopped) == "stopped", Why(stopped));
        var look = await Do("look");
        Check("stopped: not even reading", !Ok(look) && Code(look) == "stopped", Why(look));
        _store.LetAgain(Agent);
        await Task.Delay((int)(Input.TypingFor * 1000) + 100);
        var back = await Do("press", ("find", "Press me"));
        Check("let again: it works again", Ok(back), Why(back));
        _store.Stop(Agent);
        var byStop = await Do("look");
        Check("Stop (the label, the tray, Settings): refused the same way", !Ok(byStop) && Code(byStop) == "stopped", Why(byStop));
        _store.LetAgain(Agent);
    }

    // ── Minimized: what still works ──

    async Task Minimized()
    {
        Native.ShowWindow(_fx.Hwnd, 7 /* SW_SHOWMINNOACTIVE */);
        await Task.Delay(400);
        var look = await Do("look");
        Check("minimized: the window is still read", Ok(look) && All(look).Contains("Press me"), Why(look));
        var press = await Do("press", ("find", "Press me"));
        Check("minimized: a press still works", Ok(press), Why(press));
        Native.ShowWindow(_fx.Hwnd, 4 /* SW_SHOWNOACTIVATE */);
        await Task.Delay(300);
    }

    // ── The pointer: one real click, on the fixture's own button ──

    async Task ThePointer()
    {
        _s.AllowPointer = false;
        var refused = await Do("press", ("find", "Pointer only"));
        Check("no pointer allowed: a button that takes no press is refused", !Ok(refused) && Code(refused) == "needs_pointer" && _fx.Int("pointer") == 0, Why(refused));
        _s.AllowPointer = true;
        Native.GetCursorPos(out var was);
        var trips = _pointer.Trips;
        var click = await Do("press", ("find", "Pointer only"));
        Native.GetCursorPos(out var now);
        Check("a button that takes no press: one real click with the pointer", Ok(click) && await Until(() => _fx.Int("pointer") == 1), Why(click));
        Check("the agent's own pointer went there first", _pointer.Trips == trips + 1, $"trips {_pointer.Trips}");
        Check("the person's pointer is put back", Math.Abs(now.X - was.X) <= 2 && Math.Abs(now.Y - was.Y) <= 2, $"{was.X},{was.Y} → {now.X},{now.Y}");
    }

    // ── A question at the PC: only the person's own click answers it ──

    async Task Questions()
    {
        var ask = new AskWindow(_ui);
        var refusedClicks = 0;
        ask.Refused += () => refusedClicks++;
        var pending = ask.Ask(new AskRequest("yes", Agent, "Test agent wants to press button “Send” in Captain.Fixture",
            "It asks first because it says “send”, and that may not be something you can take back.",
            new[] { new AskAnswer("no", "Don't"), new AskAnswer("yes", "Allow this once") }, 4));
        await Task.Delay(700);
        UIA.IUIAutomationElement? allow = null;
        IntPtr askWin = IntPtr.Zero;
        // This app's own windows, owned ones too (WPF gives a window kept off the taskbar a hidden owner).
        var mine = new List<IntPtr>();
        Native.EnumWindows((h, _) =>
        {
            if (Native.IsWindowVisible(h) && Native.Pid(h) == (uint)Environment.ProcessId) mine.Add(h);
            return true;
        }, IntPtr.Zero);
        foreach (var h in mine)
        {
            try
            {
                var el = Uia.FromHandle(h).FindFirst(UIA.TreeScope.TreeScope_Descendants,
                    Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, "Allow this once"));
                if (el != null) { allow = el; askWin = h; break; }
            }
            catch { }
        }
        Check("a question shows at the PC", allow != null);
        if (Out != null) ask.Picture(Path.Combine(Out, "question.png"));
        Check("…and doesn't take the keyboard", askWin != IntPtr.Zero && Native.Root(Native.GetForegroundWindow()) != askWin);
        if (allow != null && Session.Pat<UIA.IUIAutomationInvokePattern>(allow, Uia.Pattern.Invoke) is { } inv)
        {
            try { inv.Invoke(); } catch { }
        }
        // What the window says under its answers, read as the person would (UI Automation).
        string Note()
        {
            try
            {
                var all = askWin == IntPtr.Zero ? null : Uia.FromHandle(askWin).FindAll(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.CreateTrueCondition());
                for (var i = 0; all != null && i < all.Length; i++)
                {
                    var name = all.GetElement(i).CurrentName ?? "";
                    if (name.StartsWith("That click") || name.StartsWith("Also on your") || name.StartsWith("Only a click")) return name;
                }
            }
            catch { }
            return "";
        }
        await Task.Delay(300);
        var said = Note();
        Check("…and says why: the click came from a program or a remote connection, and doesn't count",
            refusedClicks == 1 && said.StartsWith("That click came from a program or through a remote connection") && said.EndsWith("Click it at the PC itself."),
            $"refused {refusedClicks}: {said}");
        ask.OnDeck();
        await Task.Delay(300);
        said = Note();
        Check("…and, once the question is on Flight Deck too, that it is answered there", said.EndsWith("Answer it on your Flight Deck."), said);
        if (Out != null) ask.Picture(Path.Combine(Out, "question-refused.png"));
        var answer = await pending;
        Check("a program pressing its answer doesn't answer it (only a real click does): unanswered, it runs out", answer == null, answer ?? "");
        ask.Cancel();
    }

    // ── The record ──

    void Record()
    {
        var log = _store.Log.Select(l => l.Words).ToList();
        Check("the record says what was done", log.Any(w => w.Contains("Press me")), string.Join(" | ", log.TakeLast(10)));
        Check("the record says what was refused", _store.Log.Any(l => l.Refused), "");
        Check("the record never holds what was typed", !log.Any(w => w.Contains("Lovelace") || w.Contains("hunter2")), string.Join(" | ", log.Where(w => w.Contains("Lovelace") || w.Contains("hunter2"))));
    }
}
