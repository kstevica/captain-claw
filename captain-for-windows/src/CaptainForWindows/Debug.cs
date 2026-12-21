// Tools for looking at the ask's capture without the panel, and for setting up the checks.

using Captain.Core;
using Captain.Windows;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

static class Debug
{
    /// --read: the capture an ask would make of the front window (or of <target>'s), as JSON; --doc adds screen.md,
    /// --shot window|screen takes the picture and --png <file> keeps it.
    public static int Read(string[] args)
    {
        var target = Program.Arg(args, "--read");
        if (target != null && target.StartsWith("--")) target = null;
        var delay = double.TryParse(Program.Arg(args, "--delay"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var d) ? d : 0;
        if (delay > 0) Thread.Sleep(TimeSpan.FromSeconds(delay));
        var hwnd = target == null ? Native.Root(Native.GetForegroundWindow()) : Probe.FindWindow(target, Program.Arg(args, "--title"));
        if (hwnd == IntPtr.Zero) { Program.Print(new Dictionary<string, object> { ["error"] = "no window" }); return 1; }
        Native.GetCursorPos(out var pt);
        var opt = new CaptureOptions { Screenshot = Program.Arg(args, "--shot") ?? "off", CopyFallback = false };
        if (opt.Screenshot == "screen") opt.ScreenPicture = ScreenReader.ScreenUnder(pt);
        var c = Uia.OnMta(() => ScreenReader.Read(hwnd, pt, opt));
        var o = Describe(c);
        o["visible_head"] = c.VisibleText.Length > 400 ? c.VisibleText[..400] : c.VisibleText;
        o["selection"] = c.Selection;
        if (args.Contains("--doc")) o["doc"] = ScreenDoc.Markdown(c, true, true, true);
        if (Program.Arg(args, "--png") is { } png && c.Screenshot != null) File.WriteAllBytes(png, c.Screenshot);
        Program.Print(o);
        return 0;
    }

    public static Dictionary<string, object?> Describe(ScreenCapture c) => new()
    {
        ["app"] = c.AppName, ["app_id"] = c.AppId, ["window"] = c.WindowTitle, ["url"] = c.Url, ["text_from"] = c.TextFrom,
        ["visible_chars"] = c.VisibleText.Length, ["more_chars"] = c.MoreText.Length, ["selection_chars"] = c.Selection.Length,
        ["selection_from"] = c.SelectionFrom,
        ["pointer"] = c.Pointer == null ? null : new Dictionary<string, object> { ["role"] = c.Pointer.Role, ["text"] = c.Pointer.Text, ["near_chars"] = c.Pointer.Near.Length, ["app"] = c.Pointer.App },
        ["screenshot"] = c.Screenshot == null ? "" : $"{c.ShotWidth}x{c.ShotHeight}",
        ["notes"] = c.Notes, ["timings"] = c.Timings,
    };

    /// --select-text: finds the words in the window's documents and selects them there (a UI Automation select).
    public static int SelectText(string[] args)
    {
        var target = Program.Arg(args, "--select-text") ?? "";
        var text = Program.Arg(args, "--text") ?? "";
        var title = Program.Arg(args, "--title");
        return Uia.OnMta(() =>
        {
            var hwnd = Probe.FindWindow(target, title);
            if (hwnd == IntPtr.Zero) { Program.Print(new Dictionary<string, object> { ["error"] = "no window" }); return 1; }
            if (Native.ClassName(hwnd) == "Chrome_WidgetWin_1") Web.Wake(hwnd);
            var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.IsTextAvailable, true);
            for (var attempt = 0; attempt < 10; attempt++)
            {
                // Fields first: a browser's page-wide find lands off by a few characters inside a text area.
                var all = Uia.Items(Uia.FromHandle(hwnd).FindAll(UIA.TreeScope.TreeScope_Descendants, cond))
                    .OrderBy(e => { try { return e.CurrentControlType == Uia.Type.Edit ? 0 : 1; } catch { return 1; } }).ToList();
                foreach (var el in all)
                {
                    try
                    {
                        if (el.GetCurrentPattern(Uia.Pattern.Text) is not UIA.IUIAutomationTextPattern tp) continue;
                        var found = tp.DocumentRange.FindText(text, 0, 0);
                        if (found == null) continue;
                        try { el.SetFocus(); } catch { }
                        found.Select();
                        Program.Print(new Dictionary<string, object> { ["selected"] = true, ["in"] = Uia.Word(el.CurrentControlType), ["name"] = el.CurrentName ?? "" });
                        return 0;
                    }
                    catch { }
                }
                Thread.Sleep(500);
            }
            Program.Print(new Dictionary<string, object> { ["selected"] = false });
            return 1;
        });
    }

    /// --close-tab: the one tab whose name starts with --tab, closed with its own close button (Notepad keeps the
    /// person's other tabs in the same window, so the checks close only theirs).
    public static int CloseTab(string[] args)
    {
        var target = Program.Arg(args, "--close-tab") ?? "";
        var tab = Program.Arg(args, "--tab") ?? "";
        return Uia.OnMta(() =>
        {
            var hwnd = Probe.FindWindow(target, Program.Arg(args, "--title"));
            if (hwnd == IntPtr.Zero || tab.Length == 0) { Program.Print(new Dictionary<string, object> { ["closed"] = false, ["error"] = "no window" }); return 1; }
            var tabs = Uia.Items(Uia.FromHandle(hwnd).FindAll(UIA.TreeScope.TreeScope_Descendants,
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.TabItem))).ToList();
            var mine = tabs.Where(t => (t.CurrentName ?? "").StartsWith(tab, StringComparison.OrdinalIgnoreCase)).ToList();
            if (mine.Count != 1)
            {
                // "tabs": 0 is a window without tabs (classic Notepad): the window is the one document.
                Program.Print(new Dictionary<string, object> { ["closed"] = false, ["tabs"] = tabs.Count, ["error"] = $"{mine.Count} tabs of that name" });
                return 1;
            }
            var close = Uia.Items(mine[0].FindAll(UIA.TreeScope.TreeScope_Descendants,
                    Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.Button)))
                .FirstOrDefault(b => (b.CurrentName ?? "").Contains("Close", StringComparison.OrdinalIgnoreCase));
            if (close?.GetCurrentPattern(Uia.Pattern.Invoke) is not UIA.IUIAutomationInvokePattern press)
            { Program.Print(new Dictionary<string, object> { ["closed"] = false, ["error"] = "no close button" }); return 1; }
            var name = mine[0].CurrentName ?? "";
            press.Invoke();
            Program.Print(new Dictionary<string, object> { ["closed"] = true, ["tab"] = name, ["tabs_left"] = tabs.Count - 1 });
            return 0;
        });
    }

    /// --history-has <text>: whether the clipboard's history (Win+V) holds that exact text — yes or no and how many
    /// items there are, never what's in them (the checks see that a copy didn't stay behind).
    public static int HistoryHas(string[] args)
    {
        var text = Program.Arg(args, "--history-has") ?? "";
        var o = new Dictionary<string, object>();
        try
        {
            o["enabled"] = global::Windows.ApplicationModel.DataTransfer.Clipboard.IsHistoryEnabled();
            var r = global::Windows.ApplicationModel.DataTransfer.Clipboard.GetHistoryItemsAsync().AsTask().GetAwaiter().GetResult();
            o["status"] = r.Status.ToString();
            var found = false;
            var n = 0;
            foreach (var item in r.Items)
            {
                n++;
                if (!item.Content.Contains(global::Windows.ApplicationModel.DataTransfer.StandardDataFormats.Text)) continue;
                if (item.Content.GetTextAsync().AsTask().GetAwaiter().GetResult() == text) found = true;
            }
            o["items"] = n;
            o["found"] = found;
        }
        catch (Exception e) { o["error"] = e.Message; }
        Program.Print(o);
        return 0;
    }

    /// A window's documents' text, read through UI Automation (the checks see what paste-back put there).
    public static string DocumentText(IntPtr hwnd) => Uia.OnMta(() =>
    {
        var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.IsTextAvailable, true);
        var parts = new List<string>();
        foreach (var el in Uia.Items(Uia.FromHandle(hwnd).FindAll(UIA.TreeScope.TreeScope_Descendants, cond)))
        {
            try
            {
                if (el.GetCurrentPattern(Uia.Pattern.Text) is UIA.IUIAutomationTextPattern tp) parts.Add(tp.DocumentRange.GetText(200_000) ?? "");
                else if (el.GetCurrentPropertyValue(Uia.Prop.ValueValue) is string v) parts.Add(v);
            }
            catch { }
        }
        return string.Join("\n", parts);
    });
}
