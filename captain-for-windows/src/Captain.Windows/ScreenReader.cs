// What the ask reads from the screen: the front window's text (what's on screen first), the selection, what's
// under the pointer, a screenshot, and OCR when the app doesn't share its text. Port of ScreenReader.swift's ask
// side, with the Mac's limits. Runs on an MTA thread (UI Automation's client side); the clipboard round trip for
// the copy fallback is the caller's (it needs an STA thread).
//
// Like the Mac's ask: no never-list here (that is the hands' rule, W2). A password field's value is never read:
// UI Automation marks it (IsPassword), and its text, selection and value are skipped.

using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Text;
using Captain.Core;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows;

public sealed class CaptureOptions
{
    public bool WindowText = true, Pointer = true, CopyFallback = true, OcrFallback = true;
    /// off | window | screen
    public string Screenshot = "off";
    /// The whole screen, taken by the caller before its own window showed.
    public Bitmap? ScreenPicture;
    /// The copy fallback: presses Ctrl+C in the app and gives back what it copied (the clipboard put back as it
    /// was), or null. Called only when the app can't report a selection at all.
    public Func<string?>? CopySelection;
    public uint OwnPid = (uint)Environment.ProcessId;
}

public static class ScreenReader
{
    // The Mac's limits (ScreenReader.swift TextWalker).
    public const int OnScreenCap = 40_000, MoreCap = 60_000, MaxNodes = 9_000, MaxDepth = 120;
    public static readonly TimeSpan Budget = TimeSpan.FromSeconds(1.6);
    const int PointerTextCap = 600, NearCap = 1_200, TerminalTail = 3_000, OcrBelow = 120, OcrBetterBy = 40;
    const int ShotLongSide = 1_600;

    const int HeadingLevelProp = 30173, HeadingNone = 80050;

    static readonly HashSet<uint> Woken = new();

    static readonly HashSet<string> Browsers = new(StringComparer.OrdinalIgnoreCase)
    { "msedge.exe", "chrome.exe", "firefox.exe", "brave.exe", "vivaldi.exe", "opera.exe", "arc.exe" };

    static readonly HashSet<string> TerminalClasses = new()
    { "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "TermControl", "PseudoConsoleWindow" };

    // ── Which app ──

    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool QueryFullProcessImageName(IntPtr h, uint flags, StringBuilder sb, ref uint size);

    public static string ProgramPath(uint pid)
    {
        var h = OpenProcess(0x1000 /* PROCESS_QUERY_LIMITED_INFORMATION */, false, pid);
        if (h == IntPtr.Zero) return "";
        try
        {
            var sb = new StringBuilder(1024);
            var n = (uint)sb.Capacity;
            return QueryFullProcessImageName(h, 0, sb, ref n) ? sb.ToString() : "";
        }
        finally { CloseHandle(h); }
    }

    /// The app behind a window: its name as a person says it, its program file, its process. A Store app's frame
    /// (ApplicationFrameHost) stands for the app inside it.
    public static (string Name, string Id, uint Pid) Identify(IntPtr hwnd)
    {
        var pid = Native.Pid(hwnd);
        var path = ProgramPath(pid);
        if (Path.GetFileName(path).Equals("ApplicationFrameHost.exe", StringComparison.OrdinalIgnoreCase))
        {
            foreach (var child in Native.Children(hwnd))
                if (Native.ClassName(child) == "Windows.UI.Core.CoreWindow" && Native.Pid(child) != pid)
                {
                    pid = Native.Pid(child);
                    path = ProgramPath(pid);
                    break;
                }
        }
        return (NameOf(pid, path), Path.GetFileName(path), pid);
    }

    /// An app's name as a person says it: its program's description ("Microsoft Edge"), else its file's name.
    public static string NameOf(uint pid, string? path = null)
    {
        path ??= ProgramPath(pid);
        var name = "";
        try { if (path.Length > 0) name = FileVersionInfo.GetVersionInfo(path).FileDescription?.Trim() ?? ""; } catch { }
        if (name.Length == 0 || name.Contains(".exe", StringComparison.OrdinalIgnoreCase))
            name = path.Length > 0 ? Path.GetFileNameWithoutExtension(path) : "";
        if (name.Length == 0)
            try { name = Process.GetProcessById((int)pid).ProcessName; } catch { }
        return name;
    }

    // ── The whole read ──

    public static ScreenCapture Read(IntPtr hwnd, Native.POINT pointer, CaptureOptions opt)
    {
        var c = new ScreenCapture { CapturedAt = DateTimeOffset.Now };
        var clock = Stopwatch.StartNew();
        if (hwnd == IntPtr.Zero || !Native.IsWindow(hwnd))
        {
            c.Notes.Add("No window was in front to read.");
            c.TextFrom = "none";
            return c;
        }
        var (name, id, pid) = Identify(hwnd);
        c.AppName = name;
        c.AppId = id;
        c.Pid = (int)pid;
        c.Hwnd = hwnd;
        c.WindowTitle = Native.WindowTitle(hwnd);
        c.Timings["identify"] = Ms(clock);

        // Chromium builds its pages' tree only once asked as a screen reader asks: once per process.
        var woke = false;
        if (Native.ClassName(hwnd) == "Chrome_WidgetWin_1")
        {
            bool first;
            lock (Woken) first = Woken.Add(pid);
            woke = first && Web.Wake(hwnd) > 0;
            if (woke) Thread.Sleep(450);
        }
        c.Timings["wake"] = Ms(clock);

        UIA.IUIAutomationElement? window = null;
        try { window = Uia.FromHandle(hwnd); } catch { }

        var walk = new TextWalk(hwnd, Browsers.Contains(id));
        if (window != null) walk.Run(window);
        // A page just woken can take a moment more to come (Chrome's, through its bridge, more than Edge's): looked
        // for again while there's time, before falling back to reading the picture.
        for (var again = 0; window != null && woke && walk.IsBrowser && !walk.SawPage && again < 3 && clock.ElapsedMilliseconds < 1100; again++)
        {
            Thread.Sleep(250);
            walk = new TextWalk(hwnd, true);
            walk.Run(window);
        }
        c.Url = walk.Url;
        if (opt.WindowText)
        {
            c.VisibleText = walk.OnScreen;
            c.MoreText = walk.More;
            c.TextFrom = "accessibility";
        }
        c.Timings["text"] = Ms(clock);

        // The selection: what the app reports, else (if it can't report one at all) what Ctrl+C copies.
        var (sel, canReport) = window == null ? ("", false) : Selection(window, pid, walk.Documents);
        c.Selection = sel;
        if (sel.Length > 0) c.SelectionFrom = "accessibility";
        else if (!canReport && opt.CopyFallback && opt.CopySelection != null && Native.GetForegroundWindow() == hwnd)
        {
            var copied = opt.CopySelection()?.Trim('\r', '\n') ?? "";
            if (copied.Length > 0) { c.Selection = copied; c.SelectionFrom = "copy"; }
        }
        c.Timings["selection"] = Ms(clock);

        if (opt.Pointer) c.Pointer = Pointer(pointer, opt.OwnPid, c.AppName);
        c.Timings["pointer"] = Ms(clock);

        // The picture: the front window (even where it's covered), or the screen the caller took.
        Bitmap? windowPicture = null;
        if (opt.Screenshot == "window") windowPicture = Ocr.Capture(hwnd);
        var shot = opt.Screenshot == "screen" ? opt.ScreenPicture : windowPicture;
        if (shot != null)
        {
            (c.Screenshot, c.ShotWidth, c.ShotHeight) = Png(shot, ShotLongSide);
        }
        c.Timings["screenshot"] = Ms(clock);

        // Little or no text, or a page the browser doesn't share: read the picture.
        var chars = c.VisibleText.Length + c.MoreText.Length;
        var pageUnread = walk.IsBrowser && !walk.SawPage;
        if (opt.WindowText && opt.OcrFallback && (chars < OcrBelow || pageUnread))
        {
            windowPicture ??= Ocr.Capture(hwnd);
            if (windowPicture != null)
            {
                try
                {
                    var dpi = Native.GetDpiForWindow(hwnd);
                    var by = dpi < 120 ? 2.0 : 1.0;
                    var most = Ocr.MaxDimension;
                    by = Math.Min(by, (double)most / Math.Max(windowPicture.Width, windowPicture.Height));
                    using var scaled = Math.Abs(by - 1) > 0.01 ? Ocr.Scale(windowPicture, by) : null;
                    var read = Ocr.Read(scaled ?? windowPicture, null);
                    c.Timings["ocr_ms"] = read.Ms;
                    if (read.Text.Length > chars + OcrBetterBy)
                    {
                        c.VisibleText = read.Text.Length > OnScreenCap ? read.Text[..OnScreenCap] + "\n…" : read.Text;
                        c.MoreText = "";
                        c.TextFrom = "ocr";
                        if (pageUnread) c.Notes.Add($"{c.AppName} doesn't share the page's text with other apps, so it was read off the screen (OCR).");
                    }
                }
                catch (Exception e) { c.Notes.Add("OCR failed: " + e.Message); }
            }
        }
        if (!opt.WindowText) c.TextFrom = "none";
        windowPicture?.Dispose();
        c.Timings["total"] = Ms(clock);
        return c;
    }

    static int Ms(Stopwatch sw) => (int)sw.ElapsedMilliseconds;

    // ── The selection ──

    static (string Text, bool CanReport) Selection(UIA.IUIAutomationElement window, uint pid, List<UIA.IUIAutomationElement> documents)
    {
        try
        {
            var focused = Uia.Auto.GetFocusedElement();
            if (focused != null && (uint)focused.CurrentProcessId == pid)
            {
                if (focused.CurrentIsPassword != 0) return ("", true);   // never a password's
                var walker = Uia.Auto.ControlViewWalker;
                var el = focused;
                for (var i = 0; el != null && i < 14; i++)
                {
                    if (SelectionOf(el) is { } s) return (s, true);
                    if (Uia.Auto.CompareElements(el, window) != 0) break;
                    el = walker.GetParentElement(el);
                }
            }
        }
        catch { }
        // Focus is elsewhere in the window (a toolbar): a document's own selection still counts.
        foreach (var d in documents)
            if (SelectionOf(d) is { Length: > 0 } s) return (s, true);
        return ("", documents.Count > 0);
    }

    static string? SelectionOf(UIA.IUIAutomationElement el)
    {
        try
        {
            if (el.GetCurrentPropertyValue(Uia.Prop.IsTextAvailable) is not true) return null;
            if (el.GetCurrentPattern(Uia.Pattern.Text) is not UIA.IUIAutomationTextPattern tp) return null;
            var ranges = tp.GetSelection();
            if (ranges == null) return "";
            var parts = new List<string>();
            for (var i = 0; i < ranges.Length; i++)
            {
                var t = ranges.GetElement(i).GetText(200_000) ?? "";
                if (t.Length > 0) parts.Add(t);
            }
            return string.Join("\n", parts).Replace("\r\n", "\n").Replace('\r', '\n').Trim('\n');
        }
        catch { return null; }
    }

    // ── Under the pointer ──

    static string Role(UIA.IUIAutomationElement el)
    {
        int type;
        try { type = el.CurrentControlType; } catch { return ""; }
        try
        {
            if (type == Uia.Type.Text && el.GetCurrentPropertyValue(HeadingLevelProp) is int h && h > HeadingNone) return "heading";
        }
        catch { }
        return type switch
        {
            Uia.Type.Text => "text", Uia.Type.Edit => "text field", Uia.Type.Button or Uia.Type.SplitButton => "button",
            Uia.Type.Hyperlink => "link", Uia.Type.Image => "picture", Uia.Type.DataItem or Uia.Type.ListItem or Uia.Type.TreeItem => "row",
            Uia.Type.CheckBox => "checkbox", Uia.Type.RadioButton or Uia.Type.ComboBox => "option", Uia.Type.TabItem => "tab",
            // A web page is a page (as on the Mac); another app's document is a document.
            Uia.Type.MenuItem => "menu item",
            Uia.Type.Document => (el.CurrentFrameworkId ?? "") is "Chrome" or "Gecko" ? "page" : "document",
            _ => Uia.Word(type),
        };
    }

    public static PointerInfo? Pointer(Native.POINT pt, uint ownPid, string appName)
    {
        try
        {
            var under = Native.WindowFromPoint(pt);
            if (under != IntPtr.Zero && Native.Pid(under) == ownPid) return null;   // over Captain's own window
            var el = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = pt.X, y = pt.Y });
            if (el == null || (uint)el.CurrentProcessId == ownPid) return null;
            var p = new PointerInfo { X = pt.X, Y = pt.Y, Role = Role(el) };
            var other = NameOf((uint)el.CurrentProcessId);
            p.App = other.Length > 0 ? other : appName;

            // Its text: its own name or value, else its parents' (five up at most).
            var walker = Uia.Auto.ControlViewWalker;
            var cur = el;
            UIA.IUIAutomationElement? doc = null;
            for (var i = 0; cur != null && i <= 5; i++)
            {
                if (cur.CurrentIsPassword != 0) break;
                var label = (cur.CurrentName ?? "").Trim();
                if (label.Length == 0 && cur.GetCurrentPropertyValue(Uia.Prop.IsValueAvailable) is true)
                    label = (cur.GetCurrentPropertyValue(Uia.Prop.ValueValue) as string ?? "").Trim();
                if (label.Length > 0) { p.Text = Cut(label, PointerTextCap); break; }
                cur = walker.GetParentElement(cur);
            }
            // Around it: the line under the pointer and the lines on either side (a page's paragraph).
            cur = el;
            for (var i = 0; cur != null && i < 30 && doc == null; i++)
            {
                if (cur.CurrentIsPassword != 0) return p;
                if (cur.GetCurrentPropertyValue(Uia.Prop.IsTextAvailable) is true) doc = cur;
                else cur = walker.GetParentElement(cur);
            }
            if (doc?.GetCurrentPattern(Uia.Pattern.Text) is UIA.IUIAutomationTextPattern tp)
            {
                var range = tp.RangeFromPoint(new UIA.tagPOINT { x = pt.X, y = pt.Y });
                var web = doc.CurrentFrameworkId == "Chrome";
                if (web) range.ExpandToEnclosingUnit(UIA.TextUnit.TextUnit_Paragraph);
                else
                {
                    range.ExpandToEnclosingUnit(UIA.TextUnit.TextUnit_Line);
                    range.MoveEndpointByUnit(UIA.TextPatternRangeEndpoint.TextPatternRangeEndpoint_Start, UIA.TextUnit.TextUnit_Line, -1);
                    range.MoveEndpointByUnit(UIA.TextPatternRangeEndpoint.TextPatternRangeEndpoint_End, UIA.TextUnit.TextUnit_Line, 1);
                }
                var near = (range.GetText(NearCap * 2) ?? "").Replace("\r\n", "\n").Replace('\r', '\n').Trim();
                p.Near = Cut(near, NearCap);
                if (p.Text.Length == 0 || p.Text == (doc.CurrentName ?? "").Trim()) p.Text = "";
            }
            return p.Text.Length == 0 && p.Near.Length == 0 && p.Role.Length == 0 ? null : p;
        }
        catch { return null; }
    }

    static string Cut(string s, int n) => s.Length > n ? s[..n] + "…" : s;

    // ── Pictures ──

    /// A PNG no longer than *longSide* on its long side.
    public static (byte[] Png, int W, int H) Png(Bitmap bmp, int longSide)
    {
        var by = Math.Min(1.0, (double)longSide / Math.Max(bmp.Width, bmp.Height));
        using var small = by < 0.999 ? Ocr.Scale(bmp, by) : null;
        var use = small ?? bmp;
        using var ms = new MemoryStream();
        use.Save(ms, ImageFormat.Png);
        return (ms.ToArray(), use.Width, use.Height);
    }

    /// The monitor under the pointer, as it is now (taken before Captain's own window shows).
    public static Bitmap? ScreenUnder(Native.POINT pt)
    {
        try
        {
            var screen = System.Windows.Forms.Screen.FromPoint(new Point(pt.X, pt.Y)).Bounds;
            var bmp = new Bitmap(screen.Width, screen.Height, PixelFormat.Format32bppArgb);
            using var g = Graphics.FromImage(bmp);
            g.CopyFromScreen(screen.Left, screen.Top, 0, 0, screen.Size, CopyPixelOperation.SourceCopy);
            return bmp;
        }
        catch { return null; }
    }

    // ── The window's text ──

    sealed class TextWalk
    {
        readonly IntPtr _hwnd;
        public readonly bool IsBrowser;
        readonly Native.RECT _area;
        readonly Stopwatch _clock = Stopwatch.StartNew();
        public int Nodes;
        public bool HitLimit;
        public string Url = "";
        public bool SawPage;
        public readonly List<UIA.IUIAutomationElement> Documents = new();

        readonly ScreenText _on = new(OnScreenCap), _more = new(MoreCap);
        public string OnScreen => _on.Text;
        public string More => _more.Text;

        public TextWalk(IntPtr hwnd, bool browser)
        {
            _hwnd = hwnd;
            IsBrowser = browser;
            Native.GetWindowRect(hwnd, out var r);
            var v = System.Windows.Forms.SystemInformation.VirtualScreen;
            _area = new Native.RECT
            {
                Left = Math.Max(r.Left, v.Left), Top = Math.Max(r.Top, v.Top),
                Right = Math.Min(r.Right, v.Right), Bottom = Math.Min(r.Bottom, v.Bottom),
            };
        }

        static readonly int[] Props =
        {
            Uia.Prop.ControlType, Uia.Prop.Name, Uia.Prop.BoundingRectangle, Uia.Prop.IsOffscreen, Uia.Prop.IsPassword,
            Uia.Prop.ValueValue, Uia.Prop.IsValueAvailable, Uia.Prop.IsTextAvailable, Uia.Prop.ClassName, Uia.Prop.FrameworkId,
            Uia.Prop.SelectionItemIsSelected,
        };

        public void Run(UIA.IUIAutomationElement window)
        {
            var req = Uia.Auto.CreateCacheRequest();
            foreach (var p in Props) req.AddProperty(p);
            try { req.AddProperty(HeadingLevelProp); } catch { }
            req.TreeFilter = Uia.Auto.ControlViewCondition;
            UIA.IUIAutomationElement root;
            Func<UIA.IUIAutomationElement, IEnumerable<UIA.IUIAutomationElement>> kids;
            try
            {
                req.TreeScope = UIA.TreeScope.TreeScope_Subtree;
                root = window.BuildUpdatedCache(req);
                kids = el => { try { return Uia.Items(el.GetCachedChildren()); } catch { return []; } };
            }
            catch
            {
                // Too big or too slow in one call: level by level, within the time.
                req.TreeScope = UIA.TreeScope.TreeScope_Element;
                try { root = window.BuildUpdatedCache(req); } catch { return; }
                kids = el =>
                {
                    try { return Uia.Items(el.FindAllBuildCache(UIA.TreeScope.TreeScope_Children, Uia.Auto.ControlViewCondition, req)); }
                    catch { return []; }
                };
            }
            Visit(root, 0, kids);
        }

        bool OutOfRoom => Nodes >= MaxNodes || _clock.Elapsed > Budget;

        void Visit(UIA.IUIAutomationElement el, int depth, Func<UIA.IUIAutomationElement, IEnumerable<UIA.IUIAutomationElement>> kids)
        {
            if (OutOfRoom) { HitLimit = true; return; }
            Nodes++;
            var type = Uia.Int(el, Uia.Prop.ControlType);
            if (Uia.Bool(el, Uia.Prop.IsPassword)) return;
            switch (type)
            {
                // Not what the window says: menus, scroll bars, the title bar's buttons, tips.
                case Uia.Type.Menu or Uia.Type.MenuBar or Uia.Type.MenuItem or Uia.Type.ScrollBar or Uia.Type.Thumb
                    or Uia.Type.TitleBar or Uia.Type.ToolTip or Uia.Type.ProgressBar or Uia.Type.Separator or Uia.Type.Image:
                    return;
            }
            var name = Uia.Str(el, Uia.Prop.Name).Trim();
            var rect = Uia.Rect(el);
            var on = !Uia.Bool(el, Uia.Prop.IsOffscreen) && rect is { } r && Intersects(r);

            // The browser's address bar: the page's address, not its text (it has a text pattern too, so first).
            if (type == Uia.Type.Edit && IsBrowser && Url.Length == 0 && LooksLikeAddress(name, Uia.Str(el, Uia.Prop.ValueValue)) is { } url)
            {
                Url = url;
                return;
            }
            // A web page is read part by part, as the Mac reads one, so its headings stay headings (the parts are in
            // the cache already); its text pattern is kept for the selection.
            // In a browser a document is its page (Chrome's comes through its accessibility bridge without the
            // "Chrome" framework name Edge's has).
            var webPage = type == Uia.Type.Document && (IsBrowser || Uia.Str(el, Uia.Prop.FrameworkId) is "Chrome" or "Gecko");
            if (webPage) SawPage = true;
            // A document or a long field: its text through the text pattern (what's visible on screen, the rest
            // not); its children say the same again, so they aren't read.
            if (type is Uia.Type.Document or Uia.Type.Edit && Uia.Bool(el, Uia.Prop.IsTextAvailable))
            {
                Documents.Add(el);
                if (!webPage && Document(el, on)) return;
            }

            // A tab that isn't the one showing: another document's name, not what's on screen. The one showing is the
            // window's title already (a browser's adds its memory use), so as on the Mac a tab's title isn't read.
            if (type == Uia.Type.TabItem && !Selected(el)) return;

            // Buttons, check boxes and options say what they do, not what the window shows; as on the Mac, their
            // titles aren't read (a web page's button still has its words as text inside it).
            var piece = type switch
            {
                Uia.Type.Text or Uia.Type.Hyperlink or Uia.Type.ListItem or Uia.Type.TreeItem
                    or Uia.Type.DataItem or Uia.Type.HeaderItem or Uia.Type.Calendar => name,
                Uia.Type.Edit or Uia.Type.ComboBox or Uia.Type.Spinner or Uia.Type.Slider =>
                    Uia.Bool(el, Uia.Prop.IsValueAvailable) ? Uia.Str(el, Uia.Prop.ValueValue).Trim() : "",
                Uia.Type.Document => webPage ? "" : name,   // a page's name is the window's title
                _ => "",   // containers: their names are labels for what's inside
            };
            if (piece.Length > 0)
            {
                // A heading with a name: its words are inside it again, so it's read once, as a heading.
                var heading = type == Uia.Type.Text && Uia.Int(el, HeadingLevelProp) > HeadingNone;
                (on ? _on : _more).Add(piece, rect, heading);
                if (heading) return;
            }
            if (depth >= MaxDepth) return;
            foreach (var k in kids(el)) Visit(k, depth + 1, kids);
        }

        static bool Selected(UIA.IUIAutomationElement el) => Uia.Bool(el, Uia.Prop.SelectionItemIsSelected);

        bool Intersects((double X, double Y, double W, double H) r) =>
            r.X < _area.Right && r.X + r.W > _area.Left && r.Y < _area.Bottom && r.Y + r.H > _area.Top;

        /// True when the text pattern gave the text (whether or not there was any).
        bool Document(UIA.IUIAutomationElement el, bool on)
        {
            try
            {
                if (el.GetCurrentPattern(Uia.Pattern.Text) is not UIA.IUIAutomationTextPattern tp) return false;
                var whole = Clean(tp.DocumentRange.GetText(OnScreenCap + MoreCap) ?? "");
                if (whole.Trim().Length == 0) return true;
                if (!on) { _more.Block(whole); return true; }
                var visible = "";
                try
                {
                    var ranges = tp.GetVisibleRanges();
                    var parts = new List<string>();
                    for (var i = 0; ranges != null && i < ranges.Length; i++) parts.Add(Clean(ranges.GetElement(i).GetText(OnScreenCap) ?? ""));
                    visible = string.Join("\n", parts.Where(p => p.Length > 0));
                }
                catch { }
                if (visible.Trim().Length == 0 && TerminalClasses.Contains(Uia.Str(el, Uia.Prop.ClassName)))
                    visible = whole.Length > TerminalTail ? whole[^TerminalTail..] : whole;
                if (visible.Trim().Length == 0 || visible.Length >= whole.Length)
                {
                    _on.Block(visible.Trim().Length == 0 ? whole : visible);
                    return true;
                }
                var at = whole.IndexOf(visible, StringComparison.Ordinal);
                _on.Block(visible);
                if (at < 0) _more.Block(whole);
                else
                {
                    var before = whole[..at].TrimEnd();
                    var after = whole[(at + visible.Length)..].TrimStart();
                    _more.Block(before.Length > 0 && after.Length > 0 ? before + "\n\n…\n\n" + after : before + after);
                }
                return true;
            }
            catch { return false; }
        }

        static string Clean(string s) => s.Replace("\r\n", "\n").Replace('\r', '\n').Replace("\uFFFC", "");

        /// The address bar's text as a web address: http(s) only, as on the Mac.
        static string? LooksLikeAddress(string name, string value)
        {
            var v = value.Trim();
            if (v.Length == 0 || v.Contains(' ')) return null;
            if (v.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || v.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
                return v;
            var n = name.ToLowerInvariant();
            if (!(n.Contains("address") || n.Contains("location") || n.Contains("url"))) return null;
            if (!v.Contains('.') && !v.StartsWith("localhost", StringComparison.OrdinalIgnoreCase)) return null;
            // Chromium leaves out the scheme while it shows a page: a local address is plain http, the rest https.
            var host = v.Split('/', ':')[0];
            var local = host == "localhost" || System.Net.IPAddress.TryParse(host, out _);
            return (local ? "http://" : "https://") + v;
        }
    }
}
