// A window as an outline of things an agent can point at (the Mac's Elements.swift): each control with a ref ("e12")
// that lasts from one look to the next for as long as the app keeps the control, its kind, label, value and state;
// what's on screen first. One UI Automation call reads the whole window (W0: the fast way).

using Captain.Core.Hands;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed class Item
{
    public enum Kinds { Control, Container, Text }
    public Kinds Kind;
    public string Ref = "";
    public int Type;
    public string Label = "";
    public string LabelFrom = "";
    public string Value = "";
    public (double X, double Y, double W, double H)? Rect;
    public int Depth;
    public bool Enabled = true, Focused, Selected, Secret, OffScreen, InWeb, Plain;
    public bool Invoke, Toggle, HasValue, ValueReadOnly, SelectionItem, ExpandCollapse, Scroll, RangeValue, Text, Legacy;
    public string LegacyAction = "";
    public int ToggleState, ExpandState = 3;
    public string Path = "";
    public string Note = "";
    public string Beside = "";
    public string RuntimeId = "";
    public string AutomationId = "", ClassName = "", Framework = "", Accelerator = "";
    public IntPtr Hwnd;
    public required UIA.IUIAutomationElement Ui;

    public string Word => Plain ? Type switch { Uia.Type.Text => "text", Uia.Type.Image => "picture", _ => "item" }
        : Type == Uia.Type.Edit ? (Secret ? "secret field" : "text field") : Uia.Word(Type);

    /// It takes a press without the pointer.
    public bool TakesPress => Invoke || Toggle || SelectionItem || ExpandCollapse || LegacyAction.Length > 0;

    public bool Texty => Type is Uia.Type.Edit or Uia.Type.ComboBox && (HasValue || Text) || Type == Uia.Type.Document && HasValue;

    public (int X, int Y)? Middle => Rect is { } r ? ((int)(r.X + r.W / 2), (int)(r.Y + r.H / 2)) : null;
}

/// Refs that last: an element keeps its ref for as long as the app keeps the element (its runtime id).
public sealed class RefTable
{
    public sealed record Entry(UIA.IUIAutomationElement Ui, int Pid, int Type, string Word, string Label, string Path, bool Secret,
        bool InWeb, IntPtr Window, string RuntimeId, bool Texty);

    readonly Dictionary<string, string> _byId = new();
    public readonly Dictionary<string, Entry> Entries = new();
    int _next = 1;

    public string Ref(Item e, int pid, IntPtr window)
    {
        var key = pid + ":" + e.RuntimeId;
        if (e.RuntimeId.Length == 0 || !_byId.TryGetValue(key, out var r))
        {
            r = "e" + _next++;
            if (e.RuntimeId.Length > 0) _byId[key] = r;
        }
        Entries[r] = new Entry(e.Ui, pid, e.Type, e.Word, e.Label, e.Path, e.Secret, e.InWeb, window, e.RuntimeId, e.Texty);
        return r;
    }

    /// The ref's element was replaced by the app: point the ref at the new one.
    public void Rebind(string r, Item e, int pid, IntPtr window)
    {
        if (Entries.TryGetValue(r, out var old)) _byId.Remove(old.Pid + ":" + old.RuntimeId);
        if (e.RuntimeId.Length > 0) _byId[pid + ":" + e.RuntimeId] = r;
        Entries[r] = new Entry(e.Ui, pid, e.Type, e.Word, e.Label, e.Path, e.Secret, e.InWeb, window, e.RuntimeId, e.Texty);
    }
}

public sealed class Outline
{
    public readonly List<Item> Items = new();
    public int Nodes;
    public bool HitDeadline;
    /// Controls off screen that weren't listed (all=false).
    public int Deferred;
    public bool SawWeb;
    readonly bool _all;
    readonly double _budget;
    readonly int _maxNodes;
    readonly System.Diagnostics.Stopwatch _clock = new();
    bool _minimized;
    /// The window read: another top-level window met inside it (a dialog it owns) is a window of its own.
    IntPtr _window;

    public const int RuntimeIdProp = 30000, AcceleratorKeyProp = 30006, ExpandStateProp = 30070;

    Outline(bool all, double budget, int maxNodes)
    {
        _all = all;
        _budget = budget;
        _maxNodes = maxNodes;
    }

    static UIA.IUIAutomationCacheRequest Request()
    {
        var req = Uia.WalkRequest(UIA.TreeScope.TreeScope_Subtree);
        req.AddProperty(RuntimeIdProp);
        req.AddProperty(AcceleratorKeyProp);
        req.AddProperty(ExpandStateProp);
        return req;
    }

    /// Read *root* (a window, or a part of one). Call on an MTA thread.
    public static Outline Walk(UIA.IUIAutomationElement root, IntPtr window, bool all = false, double budget = 4.0, int maxNodes = 8000,
        bool minimized = false)
    {
        var o = new Outline(all, budget, maxNodes) { _minimized = minimized, _window = window };
        o._clock.Restart();
        UIA.IUIAutomationElement cached;
        try { cached = root.BuildUpdatedCache(Request()); }
        catch (Exception e) { throw new Fail("look_again", "The window couldn't be read (" + e.Message.Split('\n')[0] + "). Look again."); }
        var top = Read(cached, 0, false, "");
        o.Visit(cached, top, 0, false, "", null, isRoot: true);
        o.NameByNeighbours();
        return o;
    }

    bool OutOfTime => _clock.Elapsed.TotalSeconds > _budget || Nodes >= _maxNodes;

    static IEnumerable<UIA.IUIAutomationElement> Kids(UIA.IUIAutomationElement el)
    {
        try { return Uia.Items(el.GetCachedChildren()).ToList(); }
        catch { return Enumerable.Empty<UIA.IUIAutomationElement>(); }
    }

    static readonly HashSet<int> Skipped = new() { Uia.Type.ScrollBar, Uia.Type.Thumb, Uia.Type.Separator, Uia.Type.ToolTip };
    static readonly HashSet<int> Rowed = new() { Uia.Type.List, Uia.Type.Tree, Uia.Type.Table, Uia.Type.DataGrid };
    static readonly HashSet<int> AlwaysShown = new()
    {
        Uia.Type.List, Uia.Type.Tree, Uia.Type.Table, Uia.Type.DataGrid, Uia.Type.Tab, Uia.Type.ToolBar, Uia.Type.MenuBar,
        Uia.Type.StatusBar, Uia.Type.Document, Uia.Type.Window,
    };

    /// *owner*: the control the walk is inside (its texts are its label, not lines of their own).
    void Visit(UIA.IUIAutomationElement el, Item e, int depth, bool inWeb, string path, Item? owner, bool isRoot = false)
    {
        if (OutOfTime) { HitDeadline = true; return; }
        Nodes++;
        if (Skipped.Contains(e.Type)) return;
        // A dialog the window owns shows in its tree, yet it is a window of its own (looked at, and worked, as one).
        if (!isRoot && e.Type == Uia.Type.Window && e.Hwnd != IntPtr.Zero && e.Hwnd != _window && Native.Root(e.Hwnd) == e.Hwnd) return;
        if (e.Type == Uia.Type.Document && (e.Framework is "Chrome" or "Gecko")) { inWeb = true; SawWeb = true; }
        e.InWeb = inWeb;
        if (_minimized) e.OffScreen = false;
        var kids = e.Type == Uia.Type.Menu ? new List<UIA.IUIAutomationElement>() : Kids(el).ToList();
        // A tab that isn't the one shown: listed, but what is under it isn't (W1: Notepad's other tabs).
        var unselectedTab = e.Type == Uia.Type.TabItem && e.SelectionItem && !e.Selected;

        if (isRoot)
        {
            foreach (var k in kids) Visit(k, Read(k, depth, inWeb, path), depth, inWeb, path, null);
            return;
        }
        if (e.Kind == Item.Kinds.Text)
        {
            // A window of its own that says it is text yet holds things: a host (WPF's WebView2 sits in a Win32
            // "Static", and the page is under it). What it holds is read; it adds no line of its own.
            if (e.Hwnd != IntPtr.Zero && e.Hwnd != _window && kids.Count > 0)
            {
                foreach (var k in kids) Visit(k, Read(k, depth, inWeb, path), depth, inWeb, path, null);
                return;
            }
            if (owner != null)
            {
                if (owner.Label.Length == 0 && e.Label.Length > 0) { owner.Label = e.Label; owner.LabelFrom = "contents"; }
                else if (e.Label.Length > 0 && e.Label != owner.Label && owner.Note.Length < 120 && !owner.Note.Contains(e.Label))
                    owner.Note = owner.Note.Length == 0 ? e.Label : owner.Note + " · " + e.Label;
                return;
            }
            if (e.Label.Length == 0) return;
            if (e.OffScreen && !_all) return;
            e.Depth = depth;
            e.Path = path;
            Items.Add(e);
            return;
        }
        if (e.Kind == Item.Kinds.Control)
        {
            if (e.OffScreen && !_all)
            {
                Deferred++;
                return;
            }
            e.Depth = depth;
            e.Path = path;
            Items.Add(e);
            if (unselectedTab || e.Type == Uia.Type.MenuItem && e.ExpandState == 0) return;
            var inside = depth + 1;
            foreach (var k in kids)
            {
                var ki = Read(k, inside, inWeb, path);
                // Texts inside a control are its words (its label when it has none); controls inside it are lines.
                Visit(k, ki, inside, inWeb, path, ki.Kind == Item.Kinds.Control ? null : e);
            }
            return;
        }
        // A container: shown when it is a list, a table, a toolbar … or has a name; otherwise only what is in it.
        var shown = AlwaysShown.Contains(e.Type) || e.Label.Length > 0 && e.Type is Uia.Type.Group or Uia.Type.Pane or Uia.Type.Custom;
        if (e.Type == Uia.Type.TitleBar) shown = false;
        var childDepth = depth;
        var childPath = path;
        if (shown)
        {
            e.Depth = depth;
            e.Path = path;
            if (Rowed.Contains(e.Type))
            {
                var on = kids.Count(k => !Uia.Bool(k, Uia.Prop.IsOffscreen));
                if (kids.Count >= 20) e.Note = $"{kids.Count} rows, {on} on screen";
                // A list that draws only the rows on screen: how many there are, counted through the list itself, else
                // from how much of it shows.
                try
                {
                    if (on > 0 && e.Ui.GetCurrentPropertyValue(30058 /* VerticallyScrollable */) is true
                        && e.Ui.GetCurrentPropertyValue(30056 /* VerticalViewSize */) is double view && view is > 0 and < 100)
                    {
                        var all = (int)Math.Round(on * 100 / view);
                        if (all > kids.Count)
                            e.Note = RowsOf(e.Ui) is { } n && n > kids.Count
                                ? $"{n} rows, {on} on screen (the others are drawn as they are scrolled to)"
                                : $"about {all} rows, {on} on screen (the others are drawn as they are scrolled to)";
                    }
                }
                catch { }
            }
            Items.Add(e);
            childDepth = depth + 1;
            childPath = (path.Length > 0 ? path + " › " : "") + e.Word + (e.Label.Length > 0 ? " “" + OutlineText.Cut(e.Label, 40) + "”" : "");
        }
        foreach (var k in kids) Visit(k, Read(k, childDepth, inWeb, childPath), childDepth, inWeb, childPath, owner);
    }

    /// How many rows a list holds, drawn or not, through its item container (null: it has none, or more than can be
    /// counted at once). Each step is a call into the app, so it stops at a cap and after a moment.
    static int? RowsOf(UIA.IUIAutomationElement list, int cap = 3000)
    {
        try
        {
            if (list.GetCurrentPattern(10019 /* ItemContainer */) is not UIA.IUIAutomationItemContainerPattern ic) return null;
            var until = DateTime.Now.AddMilliseconds(300);
            UIA.IUIAutomationElement? at = null;
            for (var n = 0; n < cap && DateTime.Now < until; n++)
            {
                at = ic.FindItemByProperty(at!, 0 /* any item */, null!);
                if (at == null) return n;
            }
        }
        catch { }
        return null;
    }

    static string RuntimeIdOf(UIA.IUIAutomationElement el)
    {
        try
        {
            var v = el.GetCachedPropertyValue(RuntimeIdProp);
            return v is int[] ids ? string.Join(".", ids) : "";
        }
        catch { return ""; }
    }

    static Item Read(UIA.IUIAutomationElement el, int depth, bool inWeb, string path)
    {
        var type = Uia.Int(el, Uia.Prop.ControlType);
        var e = new Item
        {
            Ui = el,
            Type = type,
            Depth = depth,
            InWeb = inWeb,
            Path = path,
            Label = Clean(Uia.Str(el, Uia.Prop.Name)),
            Enabled = Uia.Bool(el, Uia.Prop.IsEnabled),
            Focused = Uia.Bool(el, Uia.Prop.HasKeyboardFocus),
            OffScreen = Uia.Bool(el, Uia.Prop.IsOffscreen),
            Secret = Uia.Bool(el, Uia.Prop.IsPassword),
            Framework = Uia.Str(el, Uia.Prop.FrameworkId),
            AutomationId = Uia.Str(el, Uia.Prop.AutomationId),
            ClassName = Uia.Str(el, Uia.Prop.ClassName),
            Hwnd = (IntPtr)Uia.Int(el, Uia.Prop.NativeWindowHandle),
            Rect = Uia.Rect(el),
            Invoke = Uia.Bool(el, Uia.Prop.IsInvokeAvailable),
            Toggle = Uia.Bool(el, Uia.Prop.IsToggleAvailable),
            HasValue = Uia.Bool(el, Uia.Prop.IsValueAvailable),
            SelectionItem = Uia.Bool(el, Uia.Prop.IsSelectionItemAvailable),
            ExpandCollapse = Uia.Bool(el, Uia.Prop.IsExpandCollapseAvailable),
            Scroll = Uia.Bool(el, Uia.Prop.IsScrollAvailable),
            RangeValue = Uia.Bool(el, Uia.Prop.IsRangeValueAvailable),
            Text = Uia.Bool(el, Uia.Prop.IsTextAvailable),
            Legacy = Uia.Bool(el, Uia.Prop.IsLegacyAvailable),
            RuntimeId = RuntimeIdOf(el),
            Accelerator = Uia.Str(el, AcceleratorKeyProp),
        };
        if (e.Label.Length > 0) e.LabelFrom = "own";
        if (e.HasValue)
        {
            e.ValueReadOnly = Uia.Bool(el, Uia.Prop.ValueIsReadOnly);
            if (!e.Secret) e.Value = Clean(Uia.Str(el, Uia.Prop.ValueValue));
        }
        if (e.Toggle) e.ToggleState = Uia.Int(el, Uia.Prop.ToggleState);
        if (e.SelectionItem) e.Selected = Uia.Bool(el, Uia.Prop.SelectionItemIsSelected);
        if (e.ExpandCollapse) e.ExpandState = Uia.Int(el, ExpandStateProp);
        // WPF and XAML have no default action of their own (Windows makes one up from their patterns).
        if (e.Legacy && e.Framework is not ("WPF" or "XAML" or "DirectUI")) e.LegacyAction = Uia.Str(el, Uia.Prop.LegacyDefaultAction);
        if (e.Label.Length == 0)
        {
            try
            {
                if (el.GetCachedPropertyValue(Uia.Prop.LabeledBy) is UIA.IUIAutomationElement by)
                {
                    var name = Clean(by.CurrentName ?? "");
                    if (name.Length > 0) { e.Label = name; e.LabelFrom = "labelled-by"; }
                }
            }
            catch { }
        }
        if (e.Label.Length == 0)
        {
            var help = Clean(Uia.Str(el, Uia.Prop.HelpText));
            if (help.Length > 0) { e.Label = help; e.LabelFrom = "help"; }
        }
        // A combo box's value is what it shows; its name is what it is for.
        if (Uia.ControlTypes.Contains(type)) e.Kind = Item.Kinds.Control;
        else if (type is Uia.Type.Text or Uia.Type.Image && !(e.Invoke || e.Toggle)) e.Kind = Item.Kinds.Text;
        else if (e.Invoke || e.Toggle || e.SelectionItem) { e.Kind = Item.Kinds.Control; e.Plain = true; }
        else e.Kind = Item.Kinds.Container;
        // A web page's text fields that say nothing of their kind are fields all the same.
        if (type == Uia.Type.Document && e.HasValue && !e.ValueReadOnly && !inWeb) e.Kind = Item.Kinds.Control;
        return e;
    }

    static string Clean(string s) => s.Replace('\u00A0', ' ').Replace("\uFFFC", "").Trim();

    /// A control with no name: the text next to it, as a hint (never its label).
    void NameByNeighbours()
    {
        var texts = Items.Where(e => e.Kind == Item.Kinds.Text && !e.OffScreen && e.Label.Length > 0 && e.Rect != null).ToList();
        if (texts.Count == 0) return;
        foreach (var c in Items.Where(e => e.Kind == Item.Kinds.Control && e.Label.Length == 0 && !e.OffScreen && e.Rect != null))
        {
            var (x, y, _, h) = c.Rect!.Value;
            var best = texts.Where(t => Math.Abs(t.Rect!.Value.Y + t.Rect.Value.H / 2 - (y + h / 2)) < h && t.Rect.Value.X + t.Rect.Value.W <= x + 4)
                .OrderBy(t => x - (t.Rect!.Value.X + t.Rect.Value.W)).FirstOrDefault()
                ?? texts.Where(t => t.Rect!.Value.Y + t.Rect.Value.H <= y + 2 && y - (t.Rect.Value.Y + t.Rect.Value.H) < 40 && Math.Abs(t.Rect.Value.X - x) < 60)
                    .OrderBy(t => y - t.Rect!.Value.Y).FirstOrDefault();
            if (best != null) c.Beside = best.Label;
        }
    }

    /// Give every control its ref (after the walk: labels are final by then).
    public void AssignRefs(RefTable table, int pid, IntPtr window)
    {
        foreach (var e in Items.Where(e => e.Kind == Item.Kinds.Control)) e.Ref = table.Ref(e, pid, window);
    }

    // ── The outline, as an agent reads it ──

    public static string Line(Item e)
    {
        switch (e.Kind)
        {
            case Item.Kinds.Text:
                return "“" + OutlineText.Cut(e.Label, 160) + "”";
            case Item.Kinds.Container:
                var c = e.Word;
                if (e.Label.Length > 0) c += " “" + OutlineText.Cut(e.Label, 80) + "”";
                if (e.Note.Length > 0) c += " — " + e.Note;
                return c;
        }
        var line = (e.Ref.Length > 0 ? $"[{e.Ref}] " : "") + e.Word;
        if (e.Label.Length > 0) line += " “" + OutlineText.Cut(e.Label, 100) + "”";
        if (e.Note.Length > 0) line += " — " + OutlineText.Cut(e.Note, 120);
        var states = new List<string>();
        if (e.Label.Length == 0 && e.Beside.Length > 0) states.Add("no name; beside “" + OutlineText.Cut(e.Beside, 40) + "”");
        if (e.Focused) states.Add("focused");
        if (e.Selected) states.Add("selected");
        if (!e.Enabled) states.Add("off");
        if (e.Toggle) states.Add(e.ToggleState == 1 ? "on" : e.ToggleState == 2 ? "mixed" : "not on");
        else if (e.Value.Length > 0 && !e.Secret && e.Value != e.Label)
            line += e.Value.Length > 80 ? $" — {e.Value.Length} characters" : " = “" + e.Value.Replace("\n", " ⏎ ") + "”";
        if (e.ExpandCollapse && e.Type is Uia.Type.ComboBox or Uia.Type.MenuItem or Uia.Type.TreeItem or Uia.Type.SplitButton)
        {
            if (e.ExpandState == 1) states.Add("open");
        }
        if (e.Accelerator.Length > 0 && e.Type == Uia.Type.MenuItem) states.Add(e.Accelerator);
        // It says it is a button, yet takes no press: only the pointer works it.
        if (e.Enabled && !e.Plain && Uia.PressyTypes.Contains(e.Type) && !e.TakesPress) states.Add("needs the pointer");
        if (e.OffScreen) states.Add("off screen");
        if (states.Count > 0) line += " (" + string.Join(", ", states) + ")";
        return line;
    }

    public List<string> Lines(int maxChars = 60_000)
    {
        var outList = new List<string>();
        var size = 0;
        foreach (var e in Items)
        {
            var line = new string(' ', Math.Min(e.Depth, 14)) + Line(e);
            size += line.Length + 1;
            if (size > maxChars) { outList.Add("…"); break; }
            outList.Add(line);
        }
        return outList;
    }
}
