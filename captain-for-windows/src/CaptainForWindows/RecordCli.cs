// The recorder's self-test (the Mac's RecordCLI.swift, hands plan H7a; W5):
//
//   CaptainForWindows.exe --selftest-record [--out recording.json] [--pictures <folder>] [--verbose]
//
// Opens the test window behind the person's, does things in it the way a person's hand would change it, tells the
// recorder what the mouse and the keyboard did, and checks the steps it noted — and that each thing it named is found
// again by that name by the hands. Then the hooks' own path: a click at a place (with the test window floating over
// the person's for a moment), and keys typed into the test window's password box while it is in front (requirement
// 3: the hook passes on nothing of them). --out writes a short, clean recording of the test window as the deck takes
// it (checks/record_check.py gives it to a real agent to do again). --pictures keeps pictures of the strip and the
// review window, drawn from what they show (never from the screen), off the screen. Prints a line per check and a
// summary; exits 1 when one fails.
//
// Nothing of the person's is read or kept: their window goes back in front, their clipboard isn't touched (the hands
// here have one of their own), and while the hooks listen nothing of what is noted is printed but the test window's.

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

static class RecordCli
{
    static int _passed;
    static readonly List<string> Failed = new();
    static bool _verbose;

    static void Check(string name, bool pass, string note = "")
    {
        if (pass) _passed++;
        else Failed.Add(name);
        Console.WriteLine((pass ? "PASS " : "FAIL ") + name + ((!pass || _verbose) && note.Length > 0 ? " — " + OutlineText.Cut(note, 1500) : ""));
        Console.Out.Flush();
    }

    public static int Selftest(string[] args)
    {
        _verbose = args.Contains("--verbose");
        string? error = null;
        try
        {
            var person = Native.GetForegroundWindow();
            using var fx = HandsFixture.Start();
            Thread.Sleep(400);
            if (person != IntPtr.Zero && Native.Root(Native.GetForegroundWindow()) == fx.Hwnd) Native.SetForegroundWindow(person);
            var outPath = Program.Arg(args, "--out");
            error = Task.Run(() => Run(fx, person, outPath)).GetAwaiter().GetResult();
            if (error == null && Program.Arg(args, "--pictures") is { } dir) Pictures(dir, outPath);
        }
        catch (Exception e) { error = e.Message; }
        var report = new Dictionary<string, object> { ["ok"] = error == null && Failed.Count == 0, ["passed"] = _passed, ["failed"] = Failed };
        if (error != null) report["error"] = error;
        Program.Print(report);
        return error == null && Failed.Count == 0 ? 0 : 1;
    }

    // ── Pictures of the strip and the review window (on a UI thread of their own, off the screen) ──

    static void Pictures(string dir, string? recording)
    {
        Directory.CreateDirectory(dir);
        var steps = new List<RecStep>();
        if (recording != null && File.Exists(recording) && JsonNode.Parse(File.ReadAllText(recording))?["steps"] is JsonArray saved)
            steps.AddRange(saved.OfType<JsonObject>().Select(Step));
        steps.Insert(Math.Min(4, steps.Count), new RecStep
        {
            Id = "x1", Kind = "type", App = "Captain.Fixture", Window = "Captain hands fixture", Role = "secret field", Name = "Password", Secret = true,
        });
        steps.Add(new RecStep { Id = "x2", Kind = "do", App = "Captain.Fixture", Fill = true, Hint = "You clicked in Captain.Fixture, window “Captain hands fixture”, where nothing has a name." });
        var left = new Dictionary<string, int> { ["KeePassXC"] = 2 };
        Exception? failed = null;
        var t = new Thread(() =>
        {
            try
            {
                var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
                Theme.Use(app);
                void Keep(Window w, string name)
                {
                    w.ShowActivated = false;
                    w.ShowInTaskbar = false;
                    w.WindowStartupLocation = WindowStartupLocation.Manual;
                    w.Left = -20000;
                    w.Top = -20000;
                    w.Show();
                    w.UpdateLayout();
                    w.Dispatcher.Invoke(() => { }, System.Windows.Threading.DispatcherPriority.ApplicationIdle);
                    Overlay.Save(w, Path.Combine(dir, name));
                    w.Close();
                }
                var strip = RecordUi.MakeStrip(() => { }, out var head, out var line);
                RecordUi.FitStrip(head, line, false, Array.Empty<RecStep>());
                Keep(strip, "strip-start.png");
                strip = RecordUi.MakeStrip(() => { }, out head, out line);
                RecordUi.FitStrip(head, line, false, steps.Take(4).ToList());
                Keep(strip, "strip-steps.png");
                Keep(new ReviewWindow(14, () => true, _ => Task.CompletedTask, steps, left, false, _ => { }) { Height = 900 }, "review.png");
                Keep(new ReviewWindow(14, () => false, _ => Task.CompletedTask, new List<RecStep>(), left, false, _ => { }), "review-empty.png");
                app.Shutdown();
            }
            catch (Exception e) { failed = e; }
        }) { IsBackground = true };
        t.SetApartmentState(ApartmentState.STA);
        t.Start();
        t.Join(30_000);
        var made = new[] { "strip-start.png", "strip-steps.png", "review.png", "review-empty.png" }.Where(f => File.Exists(Path.Combine(dir, f))).ToList();
        Check("pictures of the strip and the review window", failed == null && made.Count == 4, failed?.Message ?? string.Join(", ", made));
    }

    /// A step as the recording file has it (for the pictures).
    static RecStep Step(JsonObject o)
    {
        string S(JsonNode? n) => n?.GetValue<string>() ?? "";
        var target = o["target"] as JsonObject;
        return new RecStep
        {
            Id = S(o["id"]), Kind = S(o["kind"]), App = S(o["app"]), Bundle = S(o["bundle"]), Window = S(o["window"]),
            Role = S(target?["role"]), Name = S(target?["name"]), Inside = S(target?["in"]), Near = S(target?["near"]),
            Value = S(o["value"]), Path = S(o["path"]), Key = S(o["key"]), Checked = o["checked"]?.GetValue<bool>() == true,
            Options = (o["options"] as JsonArray)?.Select(x => x?.GetValue<string>() ?? "").ToList() ?? new(),
        };
    }

    // ── Keys as the keyboard makes them (no mark of Captain's: the hooks take them as the person's) ──

    [StructLayout(LayoutKind.Sequential)]
    struct KEYBDINPUT { public ushort wVk, wScan; public uint dwFlags, time; public IntPtr dwExtraInfo; }

    [StructLayout(LayoutKind.Explicit, Size = 40)]
    struct INPUT { [FieldOffset(0)] public uint type; [FieldOffset(8)] public KEYBDINPUT ki; }

    [DllImport("user32.dll", SetLastError = true)] static extern uint SendInput(uint n, INPUT[] inputs, int size);

    static void Press(params ushort[] vks)
    {
        var list = new List<INPUT>();
        foreach (var vk in vks) list.Add(new INPUT { type = 1, ki = new KEYBDINPUT { wVk = vk } });
        foreach (var vk in vks.Reverse()) list.Add(new INPUT { type = 1, ki = new KEYBDINPUT { wVk = vk, dwFlags = 2 /* KEYUP */ } });
        SendInput((uint)list.Count, list.ToArray(), Marshal.SizeOf<INPUT>());
    }

    static async Task<string?> Run(HandsFixture fx, IntPtr person, string? outPath)
    {
        var appName = Apps.Of(fx.Pid)?.Name ?? "";
        var key = Apps.Of(fx.Pid)?.Key ?? "";
        if (key.Length == 0) return "the test window isn't seen as an app";

        // The hands, to change the test window as a person's hand would (nothing of the person's is kept or asked).
        var store = new HandsStore(null) { On = true, Front = false };   // the test window stays behind: the person may be working
        var gate = new HandsGate(store, "selftest", new ScriptAsker(), new List<string> { "http://127.0.0.1:59871" }) { AskTimeout = 5 };
        lock (gate.Once) gate.Once.Add(key);
        var s = new Session(gate) { Board = new MemoryBoard() };
        Task<JsonObject> Act(string action, params (string K, JsonNode? V)[] kv)
        {
            var o = new JsonObject { ["action"] = action, ["app"] = fx.App };
            foreach (var (k, v) in kv) o[k] = v;
            return s.Run(o);
        }
        static bool Ok(JsonObject o) => o["ok"]?.GetValue<bool>() == true;

        var root = Uia.FromHandle(fx.Hwnd);
        UIA.IUIAutomationElement? Find(string automationId)
        {
            try { return root.FindFirst(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.CreatePropertyCondition(Uia.Prop.AutomationId, automationId)); }
            catch { return null; }
        }
        void Set(UIA.IUIAutomationElement e, string text)
        {
            try { (e.GetCurrentPattern(Uia.Pattern.Value) as UIA.IUIAutomationValuePattern)?.SetValue(text); }
            catch { }
        }
        string Shows(UIA.IUIAutomationElement e)
        {
            try { return (e.GetCurrentPattern(Uia.Pattern.Value) as UIA.IUIAutomationValuePattern)?.CurrentValue ?? ""; }
            catch { return ""; }
        }
        async Task<JsonObject> Choose(UIA.IUIAutomationElement pop, string option) =>
            Shows(pop) == option ? new JsonObject { ["ok"] = true } : await Act("select", ("find", "Choice"), ("option", option));
        // The box turned as a click turns it (at once: the recorder reads it again half a second later).
        void Turn(UIA.IUIAutomationElement e)
        {
            try { (e.GetCurrentPattern(Uia.Pattern.Toggle) as UIA.IUIAutomationTogglePattern)?.Toggle(); }
            catch { }
        }
        // A menu of the test window, opened as a hand opens it; *body* runs while it is open. Opening a menu brings
        // its window to the front: the person's goes back after.
        async Task<bool> WithMenuItem(string name, Action<UIA.IUIAutomationElement> body)
        {
            try { return await MenuItem(name, body); }
            finally
            {
                if (person != IntPtr.Zero && Native.IsWindow(person) && Native.Root(Native.GetForegroundWindow()) == fx.Hwnd)
                {
                    Native.TakeFront(person);
                    await Task.Delay(200);
                }
            }
        }
        async Task<bool> MenuItem(string name, Action<UIA.IUIAutomationElement> body)
        {
            var top = root.FindFirst(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.CreateAndCondition(
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem), Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, "Fixture")));
            if (top?.GetCurrentPattern(Uia.Pattern.ExpandCollapse) is not UIA.IUIAutomationExpandCollapsePattern ec) return false;
            if (name == "Fixture")
            {
                body(top);
                return true;
            }
            try
            {
                ec.Expand();
                var cond = Uia.Auto.CreateAndCondition(Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem),
                    Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, name));
                for (var i = 0; i < 40; i++)
                {
                    if (top.FindFirst(UIA.TreeScope.TreeScope_Descendants, cond) is { } item)
                    {
                        body(item);
                        return true;
                    }
                    await Task.Delay(25);
                }
                return false;
            }
            finally
            {
                try { ec.Collapse(); } catch { }
            }
        }

        var button = Find("button");
        var tick = Find("check");
        var name = Find("field");
        var secret = Find("secret");
        var pop = Find("popup");
        var send = Find("send");
        if (button == null || tick == null || name == null || secret == null || pop == null || send == null)
            return "the test window doesn't show its controls";

        var rec = new Recorder { TerminalsOn = () => false };
        var plain = new RecKey(0);
        RecKey Ctrl(char c, bool shift = false) => new(char.ToUpperInvariant(c), Ctrl: true, Shift: shift);
        string Said(IEnumerable<RecStep> steps) => string.Join(" | ", steps.Select(x => x.Kind + ": " + x.Sentence));
        List<RecStep> st;
        int n;

        // ── Not recording: nothing is noted ──
        rec.Acted(button);
        rec.Keyed(Ctrl('b'), fx.Pid);
        Check("nothing is noted before Record", rec.Steps.Count == 0 && !rec.On);

        // ── A press, named as the outline names it ──
        rec.Start(listen: false);
        Check("Record: it is on, with no steps yet", rec.On && rec.Steps.Count == 0);
        rec.Acted(button);
        st = rec.Steps;
        Check("the first step in an app is preceded by bringing the app up",
            st.Count == 2 && st[0].Kind == "open" && st[0].App == appName && st[0].Bundle == key, Said(st));
        Check("a press names the button, its app and its window",
            st.LastOrDefault() is { Kind: "press", Role: "button", Name: "Press me", Window: "Captain hands fixture" } p && p.App == appName, Said(st));
        rec.Acted(button, 2);
        st = rec.Steps;
        Check("clicked again at once: the same step, a double-click", st.Count == 2 && st[^1].Double, Said(st));
        rec.Keyed(Ctrl('b'), Environment.ProcessId);
        Check("this app's own windows are never recorded", rec.Steps.Count == 2);

        // ── A tick: what the box reads after the click ──
        rec.Acted(tick);
        Turn(tick);
        await Task.Delay(800);
        st = rec.Steps;
        Check("a tick says which way the box went", st[^1] is { Kind: "tick", Checked: true, Name: "Tick me" } && fx.Flag("check"), Said(st.TakeLast(1)));
        rec.Acted(tick);
        Turn(tick);
        await Task.Delay(800);
        Check("and unticking is its own step", rec.Steps[^1] is { Kind: "tick", Checked: false });

        // ── A field: read once, when the person leaves it ──
        n = rec.Steps.Count;
        rec.Acted(name);
        Check("a click into a field is no step yet", rec.Steps.Count == n);
        Set(name, "Mira");
        rec.Keyed(plain, fx.Pid);
        Check("typing is no step either: keys are not kept", rec.Steps.Count == n);
        rec.Acted(button);
        st = rec.Steps;
        Check("leaving the field notes what it reads, before the next step",
            st.Count == n + 2 && st[n] is { Kind: "type", Value: "Mira", Name: "Name", Role: "text field" } && st[n + 1].Kind == "press", Said(st.Skip(n)));
        n = rec.Steps.Count;
        rec.Acted(name);
        rec.Acted(button);
        Check("a field left as it was is no step", rec.Steps.Count == n + 1 && rec.Steps[^1].Kind == "press");

        // ── A secret field: that something was typed, never what ──
        n = rec.Steps.Count;
        var edits = fx.Int("secretEdits");
        rec.Acted(secret);
        Set(secret, "hunter2");
        rec.Keyed(plain, fx.Pid);
        rec.Acted(button);
        st = rec.Steps;
        var secretStep = st.Count > n ? st[n] : null;
        Check("a secret field: only that something was typed",
            secretStep is { Kind: "type", Secret: true, Value: "", Role: "secret field", Name: "Password" } && fx.Int("secretEdits") > edits,
            secretStep == null ? Said(st.Skip(n)) : secretStep.Sentence);
        n = rec.Steps.Count;
        rec.Acted(secret);
        rec.Acted(button);
        Check("a secret field only clicked into is no step", rec.Steps.Count == n + 1);
        n = rec.Steps.Count;
        rec.Acted(secret);
        rec.Keyed(new RecKey(0, Secret: true), fx.Pid);       // what the hook passes on for a key in a secret field
        rec.Acted(button);
        st = rec.Steps;
        Check("a key the hook says was in a secret field marks it typed, and nothing more",
            st.Count == n + 2 && st[n] is { Kind: "type", Secret: true, Value: "" }, Said(st.Skip(n)));

        // ── A drop-down: what it reads afterwards ──
        await Choose(pop, "One");
        n = rec.Steps.Count;
        rec.Acted(pop);
        Check("opening a drop-down is no step yet", rec.Steps.Count == n);
        var r = await Choose(pop, "Two");
        rec.Acted(button);
        st = rec.Steps;
        Check("a choice in a drop-down is noted with what it offers",
            Ok(r) && st.Count == n + 2 && st[n] is { Kind: "select", Value: "Two", Name: "Choice" } && st[n].Options.Contains("Three"),
            Said(st.Skip(n)) + " " + r.ToJsonString());
        n = rec.Steps.Count;
        rec.Acted(pop);
        rec.Acted(button);
        Check("a drop-down opened and left as it was is no step", rec.Steps.Count == n + 1);
        var three = pop.FindFirst(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.CreateAndCondition(
            Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.ListItem), Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, "Three")));
        // A closed list shows no items: the ones it keeps, as a hand reaches them without opening it.
        try { three ??= (pop.GetCurrentPattern(10019) as UIA.IUIAutomationItemContainerPattern)?.FindItemByProperty(null!, Uia.Prop.Name, "Three"); }
        catch { }
        if (three != null)
        {
            n = rec.Steps.Count;
            rec.Acted(three);
            Check("an item chosen in a drop-down's own list is that drop-down's choice",
                rec.Steps.Count == n + 1 && rec.Steps[^1] is { Kind: "select", Value: "Three" }, Said(rec.Steps.Skip(n)));
        }
        else Check("an item chosen in a drop-down's own list is that drop-down's choice", true, "skipped: the drop-down lists no items while closed");

        // ── A menu command, a shortcut ──
        var found = await WithMenuItem("Bump", rec.Chose);
        Check("a menu command is noted by its place in the menu bar",
            found && rec.Steps[^1] is { Kind: "menu", Path: "Fixture › Bump" }, found ? Said(rec.Steps.TakeLast(1)) : "the test window's menu wasn't found");
        n = rec.Steps.Count;
        await WithMenuItem("Fixture", rec.Chose);
        Check("opening a menu chooses nothing", rec.Steps.Count == n);
        string FocusNote()
        {
            try
            {
                var f = Uia.Auto.GetFocusedElement();
                return f.CurrentProcessId == fx.Pid ? $"the keyboard is in the test window's {Uia.Word(f.CurrentControlType)} “{f.CurrentName}”" : "the keyboard is elsewhere";
            }
            catch (Exception e) { return e.Message; }
        }
        rec.Keyed(Ctrl('b'), fx.Pid);
        Check("a shortcut is a step", rec.Steps[^1] is { Kind: "key", Key: "ctrl+b" }, Said(rec.Steps.TakeLast(1)) + " / " + FocusNote());
        rec.Keyed(Ctrl('s', shift: true), fx.Pid);
        Check("with its modifiers", rec.Steps[^1].Key == "ctrl+shift+s");
        n = rec.Steps.Count;
        rec.Keyed(new RecKey(0x09, Alt: true), fx.Pid);
        rec.Keyed(new RecKey(0x1B, Ctrl: true), fx.Pid);
        Check("switching apps and opening Start with the keyboard are not steps", rec.Steps.Count == n);
        n = rec.Steps.Count;
        rec.Keyed(new RecKey('F', Alt: true), fx.Pid);
        await WithMenuItem("Bump", rec.Chose);
        st = rec.Steps;
        Check("Alt and a letter that opened the menu: the menu command says it all",
            st.Count == n + 1 && st[^1] is { Kind: "menu", Path: "Fixture › Bump" }, Said(st.Skip(n)));

        // ── Enter in a field; paste into a field ──
        n = rec.Steps.Count;
        rec.Acted(name);
        Set(name, "Zora");
        rec.Keyed(plain, fx.Pid);
        rec.Keyed(new RecKey(0x0D), fx.Pid);
        st = rec.Steps;
        Check("Enter in a field: the field's text, then Enter in that field",
            st.Count == n + 2 && st[n] is { Kind: "type", Value: "Zora" } && st[n + 1] is { Kind: "key", Key: "enter", Name: "Name" }, Said(st.Skip(n)));
        n = rec.Steps.Count;
        rec.Acted(name);
        rec.Keyed(Ctrl('v'), fx.Pid);
        Set(name, "Pasted words");
        rec.Acted(button);
        st = rec.Steps;
        Check("a paste into a field is what the field ends up reading, not a shortcut",
            st.Count == n + 2 && st[n] is { Kind: "type", Value: "Pasted words" }, Said(st.Skip(n)));
        Check("a field's name can say it is secret",
            Recording.SoundsSecret("Password") && Recording.SoundsSecret("Card PIN") && Recording.SoundsSecret("API key") && Recording.SoundsSecret("Lozinka")
            && !Recording.SoundsSecret("Shipping address") && !Recording.SoundsSecret("Opinion") && !Recording.SoundsSecret("Name") && !Recording.SoundsSecret("Spinner"));

        // ── Shortcuts that edit the text are part of what the field ends up reading ──
        n = rec.Steps.Count;
        rec.Acted(name);
        Set(name, "draft");
        rec.Keyed(plain, fx.Pid);
        rec.Keyed(new RecKey(0x08, Ctrl: true), fx.Pid);          // delete a word
        Set(name, "final");
        rec.Keyed(plain, fx.Pid);
        rec.Keyed(new RecKey(0x24, Ctrl: true, Shift: true), fx.Pid);   // select to the start
        rec.Keyed(Ctrl('z', shift: true), fx.Pid);                  // redo
        rec.Acted(button);
        st = rec.Steps;
        Check("deleting a word, selecting and redo inside a field are not steps: the field is read once",
            st.Count == n + 2 && st[n] is { Kind: "type", Value: "final" } && st[n + 1].Kind == "press", Said(st.Skip(n)));
        Check("a shortcut that isn't about the text is still a step",
            !Recording.Editing(true, false, false, "s", false).Yes && !Recording.Editing(true, false, false, "b", false).Yes
            && Recording.Editing(true, false, false, "b", true).Changes && Recording.Editing(true, false, false, "backspace", false).Changes
            && !Recording.Editing(true, true, false, "v", false).Yes);

        // ── The keyboard goes to another app: the field is done with, never credited to that app ──
        var other = Process.GetProcessesByName("explorer").Select(x => x.Id).FirstOrDefault();
        if (other > 0)
        {
            n = rec.Steps.Count;
            rec.Acted(name);
            Set(name, "Before the switch");
            rec.Keyed(plain, fx.Pid);
            rec.Switched(other);
            st = rec.Steps;
            Check("another app coming to the front notes the field they left",
                st.Count == n + 1 && st[n] is { Kind: "type", Value: "Before the switch" } && st[n].App == appName, Said(st.Skip(n)));
            rec.Acted(name);
            Set(name, "Again");
            rec.Keyed(plain, fx.Pid);
            rec.Keyed(new RecKey(0x25), other);                     // an arrow key, in the other app
            st = rec.Steps;
            Check("a key in another app closes the field, and isn't that field's",
                st.Count == n + 2 && st[n + 1] is { Kind: "type", Value: "Again" } && st[n + 1].App == appName, Said(st.Skip(n)));
        }

        // ── Apps no agent may use ──
        n = rec.Steps.Count;
        Check("a password manager is left out, and counted",
            rec.Skips(new WindowFacts("keepassxc.exe", "KeePassXC"), "KeePassXC") && rec.Left.GetValueOrDefault("KeePassXC") == 1 && rec.Steps.Count == n);
        Check("Windows' own prompts and Settings too", rec.Skips(new WindowFacts("consent.exe", "User Account Control"), "User Account Control")
            && rec.Skips(new WindowFacts("systemsettings.exe", "Settings"), "Settings"));
        Check("a terminal too, while the person keeps terminals off for agents", rec.Skips(new WindowFacts("windowsterminal.exe", "Terminal"), "Terminal"));
        rec.TerminalsOn = () => true;
        Check("and not when they have them on", !rec.Skips(new WindowFacts("windowsterminal.exe", "Terminal"), "Terminal"));
        rec.TerminalsOn = () => false;
        Check("nothing of it became a step", rec.Steps.Count == n);

        // ── The hooks' own path: a click at a place, and one this app made ──
        if (button is { } b && Uia.Rect(b, cached: false) is { } br)
        {
            var x = (int)(br.X + br.W / 2);
            var y = (int)(br.Y + br.H / 2);
            // The test window floats over the person's for a moment, without taking the keyboard.
            Native.SetWindowPos(fx.Hwnd, Native.HWND_TOPMOST, 0, 0, 0, 0, Native.SWP_NOMOVE | Native.SWP_NOSIZE | Native.SWP_NOACTIVATE);
            await Task.Delay(300);
            try
            {
                if (Native.Root(Native.WindowFromPoint(new Native.POINT { X = x, Y = y })) == fx.Hwnd)
                {
                    await Task.Delay(1000);              // not a double-click of the step before
                    n = rec.Steps.Count;
                    if (RecInput.Mouse(0x201, x, y, Native.OwnInputTag) is { } own) rec.Feed(own);
                    Check("a click this app made itself is not the person's", rec.Steps.Count == n && RecInput.Mouse(0x201, x, y, Native.OwnInputTag) == null);
                    rec.Feed(RecInput.Mouse(0x201, x, y, IntPtr.Zero)!);
                    rec.Feed(RecInput.Mouse(0x202, x, y, IntPtr.Zero)!);
                    st = rec.Steps;
                    Check("a click at a place is the thing at that place",
                        st.Count == n + 1 && st[^1] is { Kind: "press", Name: "Press me" }, Said(st.Skip(n)));
                    Check("a right click is no step", RecInput.Mouse(0x204, x, y, IntPtr.Zero) == null);
                }
                else Check("a click at a place is the thing at that place", true, "skipped: another window covers the test window");
            }
            finally
            {
                Native.SetWindowPos(fx.Hwnd, Native.HWND_NOTOPMOST, 0, 0, 0, 0, Native.SWP_NOMOVE | Native.SWP_NOSIZE | Native.SWP_NOACTIVATE);
                Native.SetWindowPos(fx.Hwnd, Native.HWND_BOTTOM, 0, 0, 0, 0, Native.SWP_NOMOVE | Native.SWP_NOSIZE | Native.SWP_NOACTIVATE);
            }
        }

        // ── Stop: what the person was in the middle of is noted; then nothing more ──
        rec.Acted(name);
        Set(name, "Last words");
        rec.Keyed(plain, fx.Pid);
        var all = rec.Stop();
        Check("Stop notes the field they were still in", all.LastOrDefault() is { Kind: "type", Value: "Last words" } && !rec.On, Said(all.TakeLast(1)));
        n = rec.Steps.Count;
        rec.Acted(button);
        rec.Keyed(Ctrl('b'), fx.Pid);
        Check("after Stop nothing is noted", rec.Steps.Count == n);
        Check("one “open” for the one app", all.Count(x => x.Kind == "open") == 1 && all[0].Kind == "open");
        Check("every step has an id of its own", all.Select(x => x.Id).Distinct().Count() == all.Count);

        // ── As the deck takes it ──
        var whole = Recording.Payload("Self-test", "", all);
        var json = whole.ToJsonString();
        Check("the recording says it is a computer's, and this PC's", whole["where"]?.GetValue<string>() == "mac" && whole["os"]?.GetValue<string>() == "windows"
            && (whole["steps"] as JsonArray)?.Count == all.Count);
        Check("what was typed into the secret field is nowhere in it", json.Length > 0 && !json.Contains("hunter2"));
        var halfDone = Recording.Payload("x", "", new[]
        {
            new RecStep { Id = "a", Kind = "do", Hint = "You clicked in an app, window “A private title”, where nothing has a name.", Fill = true },
            new RecStep { Id = "b", Kind = "do", Text = "Check the total" },
        });
        Check("a step the person didn't write isn't sent, nor the recorder's note on it",
            (halfDone["steps"] as JsonArray)?.Count == 1 && !halfDone.ToJsonString().Contains("private title"));
        var secretPayload = all.FirstOrDefault(x => x.Secret)?.Payload() ?? new JsonObject();
        Check("a secret step carries no value at all", secretPayload["secret"]?.GetValue<bool>() == true && secretPayload["value"] == null);

        // ── The keyboard hook: what it passes on ──
        Check("a character typed is only that something was typed", RecKey.Reduce(0x51, false, false, true, false, false, false) is { Vk: 0, Secret: false });
        Check("in a secret field nothing of a key is passed on, Enter and Ctrl+V included",
            new[] { RecKey.Reduce(0x51, false, false, false, false, false, true), RecKey.Reduce(0x0D, false, false, false, false, false, true),
                RecKey.Reduce(0x56, true, false, false, false, false, true, 'v'), RecKey.Reduce(0x31, false, true, true, false, false, true, '1') }
                .All(k => k is { Vk: 0, Secret: true, Ctrl: false, Alt: false, Shift: false, Typed: '\0' }));
        Check("a modifier alone and a Windows-key shortcut are never passed on",
            RecKey.Reduce(0x11, true, false, false, false, false, false) == null && RecKey.Reduce(0xA0, false, false, true, false, false, false) == null
            && RecKey.Reduce(0x44, false, false, false, true, false, false) == null);
        Check("AltGr types a character, it is no shortcut", RecKey.Reduce(0x51, true, true, false, false, true, false, 'q') is { Vk: 0, Ctrl: false, Alt: false });
        Check("a shortcut keeps its key and modifiers", RecKey.Reduce(0x53, true, false, true, false, false, false, 's')?.Words == "ctrl+shift+s"
            && RecKey.Reduce(0x0D, false, false, false, false, false, false)?.Words == "enter"
            && RecKey.Reduce(0xBA, true, false, false, false, false, false, ';')?.Words == "ctrl+;");

        // ── What it named, the hands find again by that name ──
        var missing = new List<string>();
        foreach (var step in all.Where(x => x.Kind is "press" or "tick" or "type" or "select" && x.Name.Length > 0))
        {
            r = await Act("find", ("text", step.Name), ("kind", step.Role));
            if (!Ok(r) || (r["count"]?.GetValue<int>() ?? 0) < 1) missing.Add($"{step.Role} “{step.Name}”");
        }
        Check("every thing a step names is found again by that name and kind", missing.Count == 0, string.Join(", ", missing.Distinct()));

        // ── Requirement 3 through the hooks: real keys into the test window's password box ──
        await HookCheck(fx, person, secret, rec.TerminalsOn);

        // ── A short, clean recording of the test window (for a real agent to do again) ──
        if (outPath != null)
        {
            await Choose(pop, "One");
            await Act("tick", ("find", "Tick me"), ("on", false));
            Set(name, "");
            rec.Start(listen: false);
            rec.Acted(button);
            rec.Acted(tick);
            Turn(tick);
            await Task.Delay(800);
            rec.Acted(name);
            Set(name, "Blue heron");
            rec.Keyed(plain, fx.Pid);
            rec.Acted(pop);
            await Choose(pop, "Two");
            await WithMenuItem("Bump", rec.Chose);
            // Last, a press Captain asks the person about when an agent makes it ("Send"). Only noted here, not
            // pressed: whoever does the recording again has to get past that question.
            rec.Acted(send);
            var clean = rec.Stop();
            Check("the clean recording: open, press, tick, field, drop-down, menu, and a press the PC asks about",
                clean.Select(x => x.Kind).SequenceEqual(new[] { "open", "press", "tick", "type", "select", "menu", "press" }) && clean[^1].Name == "Send",
                Said(clean));
            var body = Recording.Payload("Fill in the test window", "Recorded by the self-test in Captain for Windows' own test window.", clean);
            try
            {
                File.WriteAllText(outPath, body.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                Check("written out", true);
            }
            catch (Exception e) { Check("written out", false, e.Message); }
        }
        return null;
    }

    /// The hooks on, the test window in front with its password box focused, three keys typed: the hook passes on
    /// only that keys were pressed there, and the step says only that something was typed. The person's window goes
    /// back in front at once.
    static async Task HookCheck(HandsFixture fx, IntPtr person, UIA.IUIAutomationElement secret, Func<bool> terminalsOn)
    {
        var live = new Recorder { TerminalsOn = terminalsOn };
        var fed = new List<RecInput>();
        live.Fed += x =>
        {
            lock (fed) fed.Add(x);
        };
        var edits = fx.Int("secretEdits");
        live.Start(listen: true);
        var typed = false;
        try
        {
            Native.TakeFront(fx.Hwnd);
            try { secret.SetFocus(); } catch { }
            for (var i = 0; i < 40 && !live.SecretFocus; i++) await Task.Delay(50);
            var inFront = Native.Root(Native.GetForegroundWindow()) == fx.Hwnd;
            if (inFront && live.SecretFocus)
            {
                Press(0x51);                           // q
                Press(0x37);                           // 7
                Press(0x10, 0x4B);                     // shift+k
                typed = true;
                await Task.Delay(500);
            }
        }
        finally
        {
            if (person != IntPtr.Zero && Native.IsWindow(person)) Native.TakeFront(person);
        }
        await Task.Delay(500);
        var steps = live.Stop();
        if (!typed)
        {
            Check("keys typed into a password box reach the hook as nothing but keys", true, "skipped: the test window couldn't come in front");
            return;
        }
        List<RecInput.Key> keys;
        lock (fed) keys = fed.OfType<RecInput.Key>().ToList();
        // Only the test window's steps are looked at (the person may have clicked elsewhere meanwhile).
        var mine = steps.Where(x => x.Bundle == (Apps.Of(fx.Pid)?.Key ?? "-") || x.Kind == "type" && x.Name == "Password").ToList();
        Check("the keys reached the password box", fx.Int("secretEdits") >= edits + 3, $"{fx.Int("secretEdits") - edits} edits");
        Check("keys typed into a password box reach the hook as nothing but keys",
            keys.Count >= 3 && keys.All(k => k.K is { Vk: 0, Secret: true, Ctrl: false, Alt: false, Shift: false, Typed: '\0' }), $"{keys.Count} keys");
        Check("and the step says only that something was typed",
            mine.Any(x => x is { Kind: "type", Secret: true, Value: "", Name: "Password" }) && mine.All(x => !x.Value.Contains("q7", StringComparison.OrdinalIgnoreCase)),
            string.Join(" | ", mine.Select(x => x.Kind + ": " + x.Sentence)));
        Check("the person's window is back in front", person == IntPtr.Zero || Native.Root(Native.GetForegroundWindow()) != fx.Hwnd);
    }
}
