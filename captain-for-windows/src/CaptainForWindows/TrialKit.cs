// What the hands trial is built from: a fixture to act on and its own account of what happened to it, the ways
// of bringing a window to the front, and one act tried and timed.

using System.Diagnostics;
using System.Text.Json;
using Captain.Windows;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

/// A fixture window and what it says happened to it.
sealed class Target
{
    public IntPtr Hwnd;
    public required Process Proc;
    public required Func<Dictionary<string, JsonElement>> Read;
    public readonly Dictionary<string, UIA.IUIAutomationElement> ById = new();

    public static int Int(Dictionary<string, JsonElement> s, string k) =>
        s.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : 0;
    public static bool Flag(Dictionary<string, JsonElement> s, string k) =>
        s.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.True;
    public static string Str(Dictionary<string, JsonElement> s, string k) =>
        s.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : "";

    /// The window's controls by their automation ids.
    public void Find()
    {
        ById.Clear();
        var req = Uia.Auto.CreateCacheRequest();
        req.AddProperty(Uia.Prop.AutomationId);
        req.AddProperty(Uia.Prop.ControlType);
        req.AddProperty(Uia.Prop.Name);
        try
        {
            var all = Uia.FromHandle(Hwnd).FindAllBuildCache(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.ControlViewCondition, req);
            foreach (var e in Uia.Items(all))
            {
                var id = Uia.Str(e, Uia.Prop.AutomationId);
                if (id.Length > 0 && !ById.ContainsKey(id)) ById[id] = e;
            }
        }
        catch { }
    }

    public UIA.IUIAutomationElement? this[string id] => ById.GetValueOrDefault(id);
}

static class Front
{
    public static bool IsFront(IntPtr h) => Native.GetForegroundWindow() == h;

    public static readonly (string Name, Action<IntPtr> Do)[] Ways =
    {
        ("set_foreground_window", h => Native.SetForegroundWindow(h)),
        ("uia_set_focus", h => { try { Uia.FromHandle(h).SetFocus(); } catch { } }),
        ("attach_thread_input", h => Attach(h)),
        ("minimize_then_restore", h => { Native.ShowWindow(h, Native.SW_MINIMIZE); Native.ShowWindow(h, Native.SW_RESTORE); }),
    };

    /// Joins the front window's input queue for a moment, which lifts Windows' rule on who may take the front.
    public static void Attach(IntPtr h)
    {
        var fg = Native.GetForegroundWindow();
        var fgThread = Native.GetWindowThreadProcessId(fg, out _);
        var me = Native.GetCurrentThreadId();
        var attached = fgThread != me && Native.AttachThreadInput(me, fgThread, true);
        if (Native.IsIconic(h)) Native.ShowWindow(h, Native.SW_RESTORE);
        Native.BringWindowToTop(h);
        Native.SetForegroundWindow(h);
        if (attached) Native.AttachThreadInput(me, fgThread, false);
    }

    /// Brings *h* to the front by whichever way works; says which.
    public static string Bring(IntPtr h)
    {
        if (IsFront(h)) return "already";
        foreach (var (name, act) in new[] { Ways[2], Ways[1], Ways[0] })
        {
            act(h);
            Thread.Sleep(250);
            if (IsFront(h)) return name;
        }
        return "";
    }

    /// Back to the person's window, unless they've moved on to another one themselves.
    public static void GiveBack(IntPtr person, IntPtr fixture)
    {
        if (person == IntPtr.Zero || !Native.IsWindow(person)) return;
        var fg = Native.GetForegroundWindow();
        if (fg != fixture && fg != IntPtr.Zero && Native.Pid(fg) != Native.Pid(fixture)) return;
        Bring(person);
    }
}

sealed class Trials
{
    public readonly Dictionary<string, object> Out = new();
    readonly Target _t;
    readonly string _cond;
    readonly Action _reset;

    /// *reset* puts the window back as the condition wants it (behind, minimized) after an act moved it.
    public Trials(Target t, string cond, Action reset)
    {
        _t = t;
        _cond = cond;
        _reset = reset;
    }

    public Dictionary<string, JsonElement> State => _t.Read();

    public void Go(string name, Func<string> act, Func<Dictionary<string, JsonElement>, Dictionary<string, JsonElement>, bool> test, double limit = 1.2)
    {
        var was = State;
        var sw = Stopwatch.StartNew();
        string note;
        try { note = act(); }
        catch (Exception e) { note = "threw: " + e.Message; }
        var frontAtOnce = _cond != "front" && Front.IsFront(_t.Hwnd);
        var ok = false;
        while (sw.Elapsed.TotalSeconds < limit)
        {
            if (test(was, State)) { ok = true; break; }
            Thread.Sleep(30);
        }
        var row = new Dictionary<string, object> { ["ok"] = ok, ["ms"] = (int)sw.ElapsedMilliseconds, ["note"] = note };
        if (_cond != "front")
        {
            var tookFront = Front.IsFront(_t.Hwnd);
            var restored = _cond == "minimized" && !Native.IsIconic(_t.Hwnd);
            if (tookFront) row["took_front"] = true;
            if (frontAtOnce) row["front_when_the_act_returned"] = true;
            if (restored) row["unminimized"] = true;
            if (tookFront || restored) _reset();
        }
        Out[name] = row;
    }

    public void Skip(string name, string why) => Out[name] = new Dictionary<string, object> { ["ok"] = false, ["ms"] = 0, ["note"] = why };
}
