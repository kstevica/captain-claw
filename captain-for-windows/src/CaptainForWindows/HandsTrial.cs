// --hands-trial [--kinds forms,wpf,web] [--no-front]
// Opens fixture windows of its own and tries each way of acting on them, as the Mac's --hands-trial:
//   back       covered by other windows, not in front
//   minimized
//   front      first: which ways of bringing a window to the front Windows allows; then the acts that need it
// forms and wpf are Captain.Fixture; web is the same controls on a page in a throwaway Edge (its own profile,
// never the person's), the stand-in for Chromium, Electron and WebView2 apps.
// Real input (SendInput, the pointer) is only ever sent when the fixture is in front, checked right before.

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Captain.Windows;
using UIA = Interop.UIAutomationClient;

namespace CaptainForWindows;

static class HandsTrial
{
    public static int Run(string[] args)
    {
        var kinds = (Program.Arg(args, "--kinds") ?? "forms,wpf,web").Split(',');
        var noFront = args.Contains("--no-front");
        var person = Native.GetForegroundWindow();
        var report = new Dictionary<string, object> { ["dpi"] = Native.GetDpiForWindow(person) };
        foreach (var k in kinds)
        {
            Console.Error.WriteLine($"hands trial: {k}");
            report[k] = Uia.OnMta(() => Kind(k, noFront, person));
        }
        Program.Print(report);
        return 0;
    }

    public static string FixtureExe()
    {
        var here = Path.Combine(AppContext.BaseDirectory, "Captain.Fixture.exe");
        if (File.Exists(here)) return here;
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d != null; d = d.Parent)
        {
            var src = Path.Combine(d.FullName, "src", "Captain.Fixture", "bin");
            if (Directory.Exists(src))
            {
                var found = Directory.GetFiles(src, "Captain.Fixture.exe", SearchOption.AllDirectories)
                    .OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault();
                if (found != null) return found;
            }
        }
        throw new FileNotFoundException("Captain.Fixture.exe not built");
    }

    static string? EdgeExe() => new[]
    {
        Environment.ExpandEnvironmentVariables(@"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        Environment.ExpandEnvironmentVariables(@"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
    }.FirstOrDefault(File.Exists);

    static Dictionary<string, JsonElement> ParseState(string? json)
    {
        if (string.IsNullOrEmpty(json)) return new();
        try { return JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(json) ?? new(); }
        catch { return new(); }
    }

    static Dictionary<string, object> Kind(string kind, bool noFront, IntPtr person)
    {
        var rep = new Dictionary<string, object>();
        var dir = Path.Combine(Path.GetTempPath(), $"captain-trial-{Environment.ProcessId}-{kind}");
        Directory.CreateDirectory(dir);
        Target? t = null;
        try
        {
            if (kind == "web")
            {
                var edge = EdgeExe();
                if (edge == null) { rep["error"] = "no Edge"; return rep; }
                var page = Path.Combine(dir, "fixture.html");
                File.WriteAllText(page, WebPage);
                var psi = new ProcessStartInfo(edge)
                {
                    ArgumentList =
                    {
                        $"--user-data-dir={Path.Combine(dir, "profile")}", "--no-first-run", "--no-default-browser-check",
                        "--force-renderer-accessibility", "--window-size=560,520", "--window-position=80,80",
                        "--app=" + new Uri(page).AbsoluteUri,
                    },
                };
                var proc = Process.Start(psi)!;
                IntPtr hwnd = IntPtr.Zero;
                var sw = Stopwatch.StartNew();
                while (hwnd == IntPtr.Zero && sw.Elapsed.TotalSeconds < 20)
                {
                    Thread.Sleep(400);
                    hwnd = Native.TopWindows((uint)proc.Id).FirstOrDefault(h => Probe.WindowTitle(h).StartsWith("FX "));
                }
                if (hwnd == IntPtr.Zero) { rep["error"] = "Edge's window never came up"; try { proc.Kill(true); } catch { } return rep; }
                var h0 = hwnd;
                t = new Target { Proc = proc, Hwnd = hwnd, Read = () => ParseState(Probe.WindowTitle(h0) is var s && s.StartsWith("FX ") ? s[3..] : "") };
            }
            else
            {
                var statePath = Path.Combine(dir, "state.json");
                var proc = Process.Start(new ProcessStartInfo(FixtureExe())
                {
                    ArgumentList = { "--kind", kind, "--state", statePath, "--x", "80", "--y", "80" },
                    UseShellExecute = false,
                })!;
                t = new Target
                {
                    Proc = proc,
                    Read = () => { try { return ParseState(File.ReadAllText(statePath)); } catch { return new(); } },
                };
                var sw = Stopwatch.StartNew();
                while (!Target.Flag(t.Read(), "ready") && sw.Elapsed.TotalSeconds < 15) Thread.Sleep(200);
                if (!Target.Flag(t.Read(), "ready")) { rep["error"] = "the fixture never came up"; return rep; }
                t.Hwnd = (IntPtr)t.Read()["hwnd"].GetInt64();
            }

            Thread.Sleep(1200);
            rep["came_front_on_start"] = Front.IsFront(t.Hwnd);
            Front.GiveBack(person, t.Hwnd);
            Thread.Sleep(300);
            t.Find();
            rep["controls_found"] = t.ById.Count;
            var points = ClientPoints(t, kind);

            var conds = new Dictionary<string, object>();
            var hwndT = t.Hwnd;
            void ToBack()
            {
                if (Front.IsFront(hwndT)) Front.GiveBack(person, hwndT);
                Native.SetWindowPos(hwndT, Native.HWND_BOTTOM, 0, 0, 0, 0, Native.SWP_NOMOVE | Native.SWP_NOSIZE | Native.SWP_NOACTIVATE);
                Thread.Sleep(200);
            }
            void ToMinimized()
            {
                Native.ShowWindow(hwndT, Native.SW_SHOWMINNOACTIVE);
                if (Front.IsFront(hwndT)) Front.GiveBack(person, hwndT);
                Thread.Sleep(300);
            }

            ToBack();
            conds["back"] = Acts(t, kind, "back", ToBack, points);
            ToMinimized();
            Thread.Sleep(500);
            conds["minimized"] = Acts(t, kind, "minimized", ToMinimized, points);

            // Which ways of taking the front Windows lets a background program use.
            Native.ShowWindow(t.Hwnd, Native.SW_SHOWNOACTIVATE);
            Thread.Sleep(400);
            var ways = new Dictionary<string, object>();
            foreach (var (name, act) in Front.Ways)
            {
                Front.GiveBack(person, t.Hwnd);
                Thread.Sleep(300);
                if (Front.IsFront(t.Hwnd)) { ways[name] = "couldn't give the front back first"; continue; }
                act(t.Hwnd);
                Thread.Sleep(400);
                ways[name] = Front.IsFront(t.Hwnd);
            }
            rep["bring_to_front"] = ways;

            if (!noFront)
            {
                var how = Front.Bring(t.Hwnd);
                rep["front_by"] = how;
                Thread.Sleep(300);
                if (Front.IsFront(t.Hwnd)) conds["front"] = Acts(t, kind, "front", () => Front.Bring(hwndT), points);
                else conds["front"] = new Dictionary<string, object> { ["error"] = "couldn't bring the fixture to the front" };
            }
            Front.GiveBack(person, t.Hwnd);
            rep["conditions"] = conds;
        }
        catch (Exception e) { rep["error"] = e.Message; }
        finally
        {
            if (t != null)
            {
                try
                {
                    if (kind == "web") t.Proc.Kill(true);
                    else
                    {
                        Native.PostMessage(t.Hwnd, Native.WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
                        if (!t.Proc.WaitForExit(3000)) t.Proc.Kill();
                    }
                    t.Proc.WaitForExit(5000);
                }
                catch { }
            }
            for (var i = 0; i < 5; i++)
            {
                try { Directory.Delete(dir, true); break; }
                catch { Thread.Sleep(500); }
            }
        }
        return rep;
    }

    /// Where to post a click for each control: the window handle that gets it and the point in its client area.
    /// Read once while the window is on screen: a minimized window has no place.
    static Dictionary<string, (IntPtr Hwnd, int X, int Y)> ClientPoints(Target t, string kind)
    {
        var map = new Dictionary<string, (IntPtr, int, int)>();
        var surface = kind == "web" ? RenderWidget(t.Hwnd) : t.Hwnd;
        foreach (var id in new[] { "button", "pointer-only" })
        {
            var el = t[id];
            if (el == null) continue;
            var own = (IntPtr)Uia.Int(el, Uia.Prop.NativeWindowHandle, cached: false);
            if (own != IntPtr.Zero && kind == "forms")
            {
                Native.GetClientRect(own, out var cr);
                map[id] = (own, cr.Width / 2, cr.Height / 2);
                continue;
            }
            if (Uia.Rect(el, cached: false) is not { } r) continue;
            var p = new Native.POINT { X = (int)(r.X + r.W / 2), Y = (int)(r.Y + r.H / 2) };
            Native.ScreenToClient(surface, ref p);
            map[id] = (surface, p.X, p.Y);
        }
        return map;
    }

    static IntPtr RenderWidget(IntPtr top) =>
        Native.Children(top).FirstOrDefault(h => Native.ClassName(h) == "Chrome_RenderWidgetHostHWND") is var h && h != IntPtr.Zero ? h : top;

    /// Where posted keys go: the field's own handle (Win32), the window (WPF), the page's surface (web).
    static IntPtr KeyTarget(Target t, string kind) => kind switch
    {
        "forms" => (IntPtr)t.Read()["fieldHwnd"].GetInt64(),
        "web" => RenderWidget(t.Hwnd),
        _ => t.Hwnd,
    };

    static T? Pat<T>(UIA.IUIAutomationElement el, int id) where T : class
    {
        try { return el.GetCurrentPattern(id) as T; } catch { return null; }
    }

    static string Err(Action a)
    {
        try { a(); return ""; }
        catch (COMException e) { return $"error 0x{e.HResult:X8}"; }
        catch (Exception e) { return "error: " + e.Message; }
    }

    static void PostClick(IntPtr h, int x, int y)
    {
        Native.PostMessage(h, Native.WM_MOUSEMOVE, IntPtr.Zero, Native.MakeLParam(x, y));
        Native.PostMessage(h, Native.WM_LBUTTONDOWN, (IntPtr)Native.MK_LBUTTON, Native.MakeLParam(x, y));
        Native.PostMessage(h, Native.WM_LBUTTONUP, IntPtr.Zero, Native.MakeLParam(x, y));
    }

    static IEnumerable<IntPtr> OpenMenus(uint pid)
    {
        var list = new List<IntPtr>();
        Native.EnumWindows((h, _) =>
        {
            if (Native.ClassName(h) == "#32768" && Native.IsWindowVisible(h) && Native.Pid(h) == pid) list.Add(h);
            return true;
        }, IntPtr.Zero);
        return list;
    }

    static Dictionary<string, object> Acts(Target t, string kind, string cond, Action reset,
        Dictionary<string, (IntPtr Hwnd, int X, int Y)> points)
    {
        var tr = new Trials(t, cond, reset);
        var front = cond == "front";
        int I(Dictionary<string, JsonElement> s, string k) => Target.Int(s, k);
        string S(Dictionary<string, JsonElement> s, string k) => Target.Str(s, k);
        tr.Out["fixture_is_front"] = Front.IsFront(t.Hwnd);
        tr.Out["minimized"] = Native.IsIconic(t.Hwnd);
        // A control: doing nothing must not show the window taking the front.
        if (!front) tr.Go("nothing", () => "", (_, _) => true);
        // Another control: reading the window's outline (as an agent's look does) must not either.
        if (!front) tr.Go("read_outline", () => { var w = new Walker(); w.WalkByLevel(Uia.FromHandle(t.Hwnd)); return $"{w.Nodes} nodes"; }, (_, _) => true);
        // A Win32 button pressed by its own message, without UI Automation.
        if (kind == "forms")
        {
            var bh = (IntPtr)t.Read()["buttonHwnd"].GetInt64();
            tr.Go("press_by_message", () => { Native.PostMessage(bh, 0x00F5 /* BM_CLICK */, IntPtr.Zero, IntPtr.Zero); return "BM_CLICK"; },
                (w, n) => I(n, "button") == I(w, "button") + 1);
        }

        if (t["button"] is { } button)
            tr.Go("press_button", () => Err(() => Pat<UIA.IUIAutomationInvokePattern>(button, Uia.Pattern.Invoke)!.Invoke()),
                (w, n) => I(n, "button") == I(w, "button") + 1);

        if (t["check"] is { } check)
            tr.Go("tick", () => Err(() => Pat<UIA.IUIAutomationTogglePattern>(check, Uia.Pattern.Toggle)!.Toggle()),
                (w, n) => Target.Flag(n, "check") != Target.Flag(w, "check"));
        if (kind == "wpf" && tr.Out.TryGetValue("tick", out var tk) && tk is Dictionary<string, object> tickRow)
            tickRow["click_event_heard"] = I(t.Read(), "checkClicks") > 0;

        if (t["pointer-only"] is { } po)
        {
            if (Pat<UIA.IUIAutomationInvokePattern>(po, Uia.Pattern.Invoke) is { } inv)
                tr.Go("press_pointer_only", () => Err(() => inv.Invoke()) is var e && e.Length > 0 ? e : "offers a press",
                    (w, n) => I(n, "pointerOnly") == I(w, "pointerOnly") + 1, 0.6);
            else tr.Skip("press_pointer_only", "offers no press");
        }

        foreach (var (id, key, prefix) in new[] { ("field", "field", "f"), ("textview", "textView", "tv") })
        {
            if (t[id] is not { } el) continue;
            var want = $"{prefix}-{cond}";
            var name = id == "field" ? "set_field" : "set_textview";
            tr.Go(name, () => Err(() => Pat<UIA.IUIAutomationValuePattern>(el, Uia.Pattern.Value)!.SetValue(want)),
                (_, _) => Uia.Str(el, Uia.Prop.ValueValue, cached: false) == want);
            if (tr.Out[name] is Dictionary<string, object> row)
            {
                var told = false;
                for (var i = 0; i < 20 && !told; i++) { told = S(t.Read(), key) == want; if (!told) Thread.Sleep(30); }
                row["app_was_told"] = told;
            }
        }

        if (kind == "forms")
        {
            var ins = $"INS-{cond}-";
            var tv = (IntPtr)t.Read()["textviewHwnd"].GetInt64();
            tr.Go("insert_at_caret", () =>
            {
                Native.SendMessage(tv, Native.EM_SETSEL, IntPtr.Zero, IntPtr.Zero);
                Native.SendMessage(tv, Native.EM_REPLACESEL, (IntPtr)1, ins);
                return "EM_REPLACESEL";
            }, (_, n) => S(n, "textView").StartsWith(ins));
        }
        else tr.Skip("insert_at_caret", "UI Automation has no insert; only the field's own messages (Win32) do");

        if (t["table"] is { } table)
        {
            var idx = cond switch { "back" => 1, "minimized" => 2, _ => 4 };
            var cond2 = Uia.Auto.CreateOrCondition(
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.ListItem),
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.DataItem));
            var rows = Uia.Items(table.FindAll(UIA.TreeScope.TreeScope_Descendants, cond2)).ToList();
            if (rows.Count > idx)
                tr.Go("select_row", () => Err(() => Pat<UIA.IUIAutomationSelectionItemPattern>(rows[idx], Uia.Pattern.SelectionItem)!.Select()),
                    (_, n) => I(n, "selectedRow") == idx);
            else tr.Skip("select_row", $"rows not listed ({rows.Count})");
        }

        if (t["popup"] is { } popup)
        {
            var want = S(t.Read(), "popup") == "Two" ? "Three" : "Two";
            tr.Go("popup_pick", () =>
            {
                var byName = Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, want);
                var item = popup.FindFirst(UIA.TreeScope.TreeScope_Descendants, byName);
                if (item != null)
                    return "without opening: " + (Err(() => Pat<UIA.IUIAutomationSelectionItemPattern>(item, Uia.Pattern.SelectionItem)!.Select()) is var e && e.Length > 0 ? e : "ok");
                var ec = Pat<UIA.IUIAutomationExpandCollapsePattern>(popup, Uia.Pattern.ExpandCollapse);
                if (ec == null) return "no item and no way to open it";
                var open = Err(() => ec.Expand());
                Thread.Sleep(300);
                item = popup.FindFirst(UIA.TreeScope.TreeScope_Descendants, byName);
                var pick = item == null ? "no item after opening" : Err(() => Pat<UIA.IUIAutomationSelectionItemPattern>(item, Uia.Pattern.SelectionItem)!.Select());
                Err(() => ec.Collapse());
                return $"opened first ({(open.Length > 0 ? open : "ok")}); pick: {(pick.Length > 0 ? pick : "ok")}";
            }, (_, n) => S(n, "popup") == want);
            if (tr.Out["popup_pick"] is Dictionary<string, object> row)
                row["reads_back"] = Uia.Str(popup, Uia.Prop.ValueValue, cached: false) == want
                                    || (popup.CurrentName ?? "") == want;
        }

        // A command by its place in the menu bar.
        if (kind == "forms")
        {
            tr.Go("menu_uia", () =>
            {
                var top = Uia.FromHandle(t.Hwnd).FindFirst(UIA.TreeScope.TreeScope_Descendants,
                    Uia.Auto.CreateAndCondition(Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem),
                        Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, "Fixture")));
                if (top == null) return "no menu item “Fixture”";
                var open = Err(() => Pat<UIA.IUIAutomationExpandCollapsePattern>(top, Uia.Pattern.ExpandCollapse)!.Expand());
                Thread.Sleep(300);
                foreach (var m in OpenMenus((uint)t.Proc.Id))
                {
                    var bump = Uia.FromHandle(m).FindFirst(UIA.TreeScope.TreeScope_Descendants,
                        Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem));
                    if (bump != null) return "opened (" + (open.Length > 0 ? open : "ok") + "); pick: " +
                                             (Err(() => Pat<UIA.IUIAutomationInvokePattern>(bump, Uia.Pattern.Invoke)!.Invoke()) is var e && e.Length > 0 ? e : "ok");
                }
                return "opened (" + (open.Length > 0 ? open : "ok") + ") but no menu showed";
            }, (w, n) => I(n, "menu") == I(w, "menu") + 1);
            if (OpenMenus((uint)t.Proc.Id).Any()) Native.PostMessage(t.Hwnd, 0x001F /* WM_CANCELMODE */, IntPtr.Zero, IntPtr.Zero);

            tr.Go("menu_by_message", () =>
            {
                var bar = Native.GetMenu(t.Hwnd);
                for (var i = 0; i < Native.GetMenuItemCount(bar); i++)
                {
                    var sub = Native.GetSubMenu(bar, i);
                    for (var j = 0; j < Native.GetMenuItemCount(sub); j++)
                    {
                        var sb = new System.Text.StringBuilder(128);
                        Native.GetMenuString(sub, (uint)j, sb, sb.Capacity, 0x400 /* MF_BYPOSITION */);
                        if (!sb.ToString().Replace("&", "").StartsWith("Bump")) continue;
                        Native.PostMessage(t.Hwnd, Native.WM_COMMAND, (IntPtr)Native.GetMenuItemID(sub, j), IntPtr.Zero);
                        return "WM_COMMAND";
                    }
                }
                return "not found";
            }, (w, n) => I(n, "menu") == I(w, "menu") + 1);
        }
        else if (kind == "wpf")
        {
            tr.Go("menu_uia", () =>
            {
                var top = Uia.FromHandle(t.Hwnd).FindFirst(UIA.TreeScope.TreeScope_Descendants,
                    Uia.Auto.CreateAndCondition(Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem),
                        Uia.Auto.CreatePropertyCondition(Uia.Prop.Name, "Fixture")));
                if (top == null) return "no menu item “Fixture”";
                var ec = Pat<UIA.IUIAutomationExpandCollapsePattern>(top, Uia.Pattern.ExpandCollapse);
                var open = ec == null ? "can't open" : Err(() => ec.Expand());
                Thread.Sleep(300);
                var bump = top.FindFirst(UIA.TreeScope.TreeScope_Descendants, Uia.Auto.CreatePropertyCondition(Uia.Prop.AutomationId, "menu-bump"));
                if (bump == null) { if (ec != null) Err(() => ec.Collapse()); return $"opened ({open}) but no item"; }
                return "opened (" + (open.Length > 0 ? open : "ok") + "); pick: " +
                       (Err(() => Pat<UIA.IUIAutomationInvokePattern>(bump, Uia.Pattern.Invoke)!.Invoke()) is var e && e.Length > 0 ? e : "ok");
            }, (w, n) => I(n, "menu") == I(w, "menu") + 1);
        }

        // Keys posted to the program alone (not to whatever is in front).
        var keyTo = KeyTarget(t, kind);
        var typed = $"k{cond[0]}z";
        tr.Go("keys_to_app", () =>
        {
            foreach (var ch in typed) Native.PostMessage(keyTo, Native.WM_CHAR, (IntPtr)ch, (IntPtr)1);
            return "WM_CHAR";
        }, (_, n) => S(n, "field").Contains(typed));
        tr.Go("shortcut_to_app", () =>
        {
            foreach (var vk in new[] { 0x11, 0x10, 0x42 }) Native.PostMessage(keyTo, Native.WM_KEYDOWN, (IntPtr)vk, (IntPtr)1);
            foreach (var vk in new[] { 0x42, 0x10, 0x11 }) Native.PostMessage(keyTo, Native.WM_KEYUP, (IntPtr)vk, unchecked((IntPtr)0xC0000001));
            return "WM_KEYDOWN Ctrl+Shift+B";
        }, (w, n) => I(n, "menu") == I(w, "menu") + 1, 0.8);

        // A click posted to the program alone: the pointer doesn't move.
        foreach (var (id, key, name) in new[] { ("button", "button", "click_to_app"), ("pointer-only", "pointerOnly", "click_to_app_pointer_only") })
        {
            if (!points.TryGetValue(id, out var p)) { tr.Skip(name, "no place"); continue; }
            tr.Go(name, () => { PostClick(p.Hwnd, p.X, p.Y); return "WM_LBUTTONDOWN/UP"; },
                (w, n) => I(n, key) == I(w, key) + 1, 0.8);
        }

        if (!front)
        {
            // Does giving a field focus through UI Automation pull the window to the front?
            if (t["field"] is { } f)
                tr.Go("focus_field_uia", () => Err(() => f.SetFocus()), (_, _) => Uia.Bool(f, Uia.Prop.HasKeyboardFocus, cached: false), 0.6);
            return tr.Out;
        }

        // Real input: only with the fixture in front, checked right before.
        string Guarded(Func<string> body) => Front.IsFront(t.Hwnd) ? body() : "not sent: the fixture isn't in front";
        if (t["field"] is { } field)
        {
            var typed2 = $"y{cond[0]}w";
            tr.Go("type_sendinput", () =>
            {
                Err(() => field.SetFocus());
                Thread.Sleep(150);
                return Guarded(() => { Native.TypeText(typed2); return "SendInput"; });
            }, (_, n) => S(n, "field").Contains(typed2));
        }
        tr.Go("shortcut_sendinput", () => Guarded(() => { Native.Chord(0x11, 0x10, 0x42); return "SendInput Ctrl+Shift+B"; }),
            (w, n) => I(n, "menu") == I(w, "menu") + 1);
        if (t["pointer-only"] is { } target && Uia.Rect(target, cached: false) is { } rect)
        {
            var pt = new Native.POINT { X = (int)(rect.X + rect.W / 2), Y = (int)(rect.Y + rect.H / 2) };
            var hit = Native.GetAncestor(Native.WindowFromPoint(pt), 2 /* GA_ROOT */);
            // Chromium puts its content in a top-level window of its own: the same program is enough.
            if (hit == t.Hwnd || Native.Pid(hit) == Native.Pid(t.Hwnd))
                tr.Go("click_with_pointer", () => Guarded(() =>
                {
                    Native.GetCursorPos(out var home);
                    Native.SetCursorPos(pt.X, pt.Y);
                    Thread.Sleep(40);
                    Native.ClickHere();
                    Thread.Sleep(40);
                    Native.SetCursorPos(home.X, home.Y);
                    return "target checked first; pointer put back";
                }), (w, n) => I(n, "pointerOnly") == I(w, "pointerOnly") + 1);
            else tr.Skip("click_with_pointer", $"not tried: something else is at that point ({Native.ClassName(hit)})");
        }
        return tr.Out;
    }

    const string WebPage = """
        <!doctype html><html><head><meta charset="utf-8"><title>FX {}</title></head>
        <body style="font:14px 'Segoe UI';margin:12px">
        <button id="button">Press me</button>
        <label><input type="checkbox" id="check"> Allow</label>
        <div id="pointer-only" style="display:inline-block;width:110px;height:26px;border:1px solid #888;background:#ddd;text-align:center;line-height:26px">Pointer only</div>
        <p><input id="field" aria-label="Message" autofocus style="width:250px">
        <select id="popup" aria-label="Choice"><option>One</option><option>Two</option><option>Three</option></select></p>
        <p><textarea id="textview" aria-label="Notes" rows="3" cols="50"></textarea></p>
        <select id="table" size="8" aria-label="Rows" style="width:300px"></select>
        <script>
        const s = {button:0, check:false, pointerOnly:0, field:"", textView:"", popup:"One", selectedRow:-1, menu:0, ready:true};
        const w = () => { document.title = "FX " + JSON.stringify(s); };
        const t = document.getElementById("table");
        for (let i = 0; i < 40; i++) { const o = document.createElement("option"); o.textContent = "Row " + i; t.appendChild(o); }
        t.addEventListener("change", () => { s.selectedRow = t.selectedIndex; w(); });
        document.getElementById("button").addEventListener("click", () => { s.button++; w(); });
        document.getElementById("check").addEventListener("change", e => { s.check = e.target.checked; w(); });
        document.getElementById("pointer-only").addEventListener("mousedown", () => { s.pointerOnly++; w(); });
        document.getElementById("field").addEventListener("input", e => { s.field = e.target.value; w(); });
        document.getElementById("textview").addEventListener("input", e => { s.textView = e.target.value; w(); });
        document.getElementById("popup").addEventListener("change", e => { s.popup = e.target.value; w(); });
        document.addEventListener("keydown", e => {
          if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "b") { s.menu++; w(); e.preventDefault(); }
        });
        w();
        </script></body></html>
        """;
}
