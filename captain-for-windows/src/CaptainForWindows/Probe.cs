// Finding a program's front window, and reading one: the parts --outline and --survey share.

using System.Diagnostics;
using Captain.Windows;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

static class Probe
{
    /// The front window of the program *target* (a name, pid:<n> or hwnd:<n>), the first in z-order whose title
    /// has *title* in it when given.
    public static IntPtr FindWindow(string target, string? title = null, string? className = null)
    {
        if (target.StartsWith("hwnd:")) return (IntPtr)Convert.ToInt64(target[5..], target[5..].StartsWith("0x") ? 16 : 10);
        HashSet<uint> pids;
        if (target.StartsWith("pid:")) pids = new() { uint.Parse(target[4..]) };
        else
        {
            var names = target.Split('|').Select(n => n.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) ? n[..^4] : n);
            pids = names.SelectMany(n => Process.GetProcessesByName(n)).Select(p => (uint)p.Id).ToHashSet();
        }
        foreach (var h in Native.TopWindows())
        {
            if (!pids.Contains(Native.Pid(h))) continue;
            if (title != null && !WindowTitle(h).Contains(title, StringComparison.OrdinalIgnoreCase)) continue;
            if (className != null && Native.ClassName(h) != className) continue;
            return h;
        }
        return IntPtr.Zero;
    }

    public static string WindowTitle(IntPtr h)
    {
        var n = Native.GetWindowTextLength(h);
        var sb = new System.Text.StringBuilder(n + 1);
        GetWindowText(h, sb, sb.Capacity);
        return sb.ToString();
    }

    [System.Runtime.InteropServices.DllImport("user32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
    static extern int GetWindowText(IntPtr h, System.Text.StringBuilder sb, int max);

    public static int Ms(Stopwatch sw) => (int)sw.ElapsedMilliseconds;

    public static int Outline(string[] args)
    {
        var target = Program.Arg(args, "--outline") ?? "";
        var title = Program.Arg(args, "--title");
        return Uia.OnMta(() =>
        {
            var hwnd = FindWindow(target, title);
            if (hwnd == IntPtr.Zero) { Program.Print(new Dictionary<string, object> { ["error"] = "no window" }); return 1; }
            var window = Uia.FromHandle(hwnd);
            new Walker(3.0).WalkByLevel(window);   // a web page builds its tree when first asked
            var sw = Stopwatch.StartNew();
            var w = new Walker();
            w.WalkByLevel(window);
            w.AssignRefs();
            var ms = Ms(sw);
            Console.WriteLine(w.Outline());
            var s = w.Stats();
            s["ms"] = ms;
            Program.Print(s);
            return 0;
        });
    }

    /// Everything the survey counts about one window. Numbers only: no names, values or titles.
    public static Dictionary<string, object> Measure(IntPtr hwnd)
    {
        var row = new Dictionary<string, object>();
        Native.GetWindowRect(hwnd, out var r);
        row["window_px"] = $"{r.Width}x{r.Height}";
        row["dpi"] = Native.GetDpiForWindow(hwnd);
        row["minimized"] = Native.IsIconic(hwnd);
        row["class"] = Native.ClassName(hwnd);
        row["child_hwnds"] = Native.Children(hwnd).Count;

        var sw = Stopwatch.StartNew();
        var window = Uia.FromHandle(hwnd);
        row["ms_element_from_handle"] = Ms(sw);

        // Warm up (Chromium turns its tree on when first asked), then measure.
        sw.Restart();
        var warm = new Walker(3.0);
        warm.WalkByLevel(window);
        row["ms_first_read"] = Ms(sw);
        row["nodes_first_read"] = warm.Nodes;
        row["web_surfaces"] = Web.Surfaces(hwnd).Count;
        var woken = Web.Wake(hwnd);
        row["web_woken"] = woken;
        if (woken > 0)
        {
            Thread.Sleep(1500);
            new Walker(3.0).WalkByLevel(window);
        }
        Thread.Sleep(300);

        sw.Restart();
        var byLevel = new Walker(4.0);
        byLevel.WalkByLevel(window);
        byLevel.AssignRefs();
        var msLevel = Ms(sw);
        var stats = byLevel.Stats();
        stats["ms"] = msLevel;
        stats["ms_per_100_nodes"] = byLevel.Nodes == 0 ? 0 : (int)(100.0 * msLevel / byLevel.Nodes);
        if (byLevel.Error.Length > 0) stats["error"] = byLevel.Error;
        row["outline"] = stats;

        sw.Restart();
        var one = new Walker(30.0, 100_000);
        one.WalkOneCall(window);
        row["one_call"] = new Dictionary<string, object>
        {
            ["ms"] = Ms(sw),
            ["nodes"] = one.Nodes,
            ["error"] = one.Error.Length > 0 ? "failed" : "",
        };

        row["text"] = ReadText(byLevel);
        return row;
    }

    /// The window's text as the ask would read it: text lines and values, plus a document's whole text.
    static Dictionary<string, object> ReadText(Walker w)
    {
        var lines = w.Elements.Where(e => e.Kind == Element.Kinds.Text).Sum(e => e.Label.Length);
        var values = w.Elements.Where(e => e.Value.Length > 0).Sum(e => e.Value.Length);
        var docs = w.Elements.Where(e => e.Text && e.Type is Uia.Type.Document or Uia.Type.Edit).Take(3).ToList();
        var docChars = 0;
        var sw = Stopwatch.StartNew();
        foreach (var d in docs)
        {
            try
            {
                if (d.Ui.GetCurrentPattern(Uia.Pattern.Text) is UIA.IUIAutomationTextPattern tp)
                    docChars += tp.DocumentRange.GetText(200_000)?.Length ?? 0;
            }
            catch { }
        }
        return new Dictionary<string, object>
        {
            ["text_line_chars"] = lines,
            ["value_chars"] = values,
            ["text_pattern_docs"] = docs.Count,
            ["text_pattern_chars"] = docChars,
            ["text_pattern_ms"] = Ms(sw),
        };
    }
}
