// A window as an outline of things an agent can point at, as on the Mac (Elements.swift): each control with a
// short ref ("e12"), its kind, label, value and state. Two ways to read the tree, so W0 can time both:
//   by level   one call per element for its children (with their properties cached on the way)
//   one call   the whole subtree with its properties in a single request

using UIA = Interop.UIAutomationClient;

namespace Captain.Windows;

public sealed class Element
{
    public enum Kinds { Control, Container, Text }
    public Kinds Kind;
    public string Ref = "";
    public int Type;
    public string Label = "";
    public string LabelFrom = "";       // own | labelled-by | help | ""
    public string Value = "";
    public (double X, double Y, double W, double H)? Rect;
    public int Depth;
    public bool Enabled = true, Focused, Selected, Secret, OffScreen, InWeb, Plain;
    public bool Invoke, Toggle, HasValue, ValueReadOnly, SelectionItem, ExpandCollapse, Scroll, RangeValue, Text;
    public string LegacyAction = "";
    public int ToggleState;
    public string Framework = "";
    public string AutomationId = "";
    public string ClassName = "";
    public IntPtr Hwnd;
    public string Note = "";
    public required UIA.IUIAutomationElement Ui;

    public string Word => Secret && Type == Uia.Type.Edit ? "secret field" : Uia.Word(Type);

    /// It takes a press without the pointer: Invoke, Toggle, SelectionItem or ExpandCollapse.
    public bool TakesPress => Invoke || Toggle || SelectionItem || ExpandCollapse;
}

public sealed class Walker
{
    public readonly List<Element> Elements = new();
    public int Nodes;
    public bool HitDeadline;
    public string Error = "";
    public readonly Dictionary<string, int> Frameworks = new();
    public readonly List<(int Rows, int OnScreen)> LongLists = new();
    public int WebAreas;

    readonly double _budget;
    readonly int _maxNodes;
    readonly System.Diagnostics.Stopwatch _clock = new();

    public Walker(double budgetSeconds = 4.0, int maxNodes = 8000)
    {
        _budget = budgetSeconds;
        _maxNodes = maxNodes;
    }

    bool OutOfTime => _clock.Elapsed.TotalSeconds > _budget || Nodes >= _maxNodes;

    public void WalkByLevel(UIA.IUIAutomationElement window)
    {
        _clock.Restart();
        var req = Uia.WalkRequest(UIA.TreeScope.TreeScope_Element);
        UIA.IUIAutomationElement root;
        try { root = window.BuildUpdatedCache(req); }
        catch (Exception e) { Error = e.Message; return; }
        Visit(root, 0, false, el =>
        {
            try { return Uia.Items(el.FindAllBuildCache(UIA.TreeScope.TreeScope_Children, Uia.Auto.ControlViewCondition, req)); }
            catch { return Enumerable.Empty<UIA.IUIAutomationElement>(); }
        });
    }

    public void WalkOneCall(UIA.IUIAutomationElement window)
    {
        _clock.Restart();
        var req = Uia.WalkRequest(UIA.TreeScope.TreeScope_Subtree);
        UIA.IUIAutomationElement root;
        try { root = window.BuildUpdatedCache(req); }
        catch (Exception e) { Error = e.Message; return; }
        Visit(root, 0, false, el =>
        {
            try { return Uia.Items(el.GetCachedChildren()); }
            catch { return Enumerable.Empty<UIA.IUIAutomationElement>(); }
        });
    }

    void Visit(UIA.IUIAutomationElement el, int depth, bool inWeb, Func<UIA.IUIAutomationElement, IEnumerable<UIA.IUIAutomationElement>> children)
    {
        if (OutOfTime) { HitDeadline = true; return; }
        Nodes++;
        var e = Read(el, depth, inWeb);
        Frameworks[e.Framework.Length == 0 ? "(none)" : e.Framework] = Frameworks.GetValueOrDefault(e.Framework.Length == 0 ? "(none)" : e.Framework) + 1;
        if (e.Type == Uia.Type.Document && e.Framework == "Chrome") { WebAreas++; inWeb = true; e.InWeb = true; }
        Elements.Add(e);
        if (e.Type == Uia.Type.Menu) return;   // a menu's items are read when it opens
        if (depth > 80) return;
        var kids = children(el).ToList();
        if (kids.Count >= 30 && (e.Type is Uia.Type.List or Uia.Type.DataGrid or Uia.Type.Table or Uia.Type.Tree))
        {
            var on = 0;
            foreach (var k in kids) if (!Uia.Bool(k, Uia.Prop.IsOffscreen)) on++;
            LongLists.Add((kids.Count, on));
            e.Note = $"{kids.Count} rows, {on} on screen";
        }
        foreach (var k in kids) Visit(k, depth + 1, inWeb, children);
    }

    static Element Read(UIA.IUIAutomationElement el, int depth, bool inWeb)
    {
        var type = Uia.Int(el, Uia.Prop.ControlType);
        var e = new Element
        {
            Ui = el,
            Type = type,
            Depth = depth,
            InWeb = inWeb,
            Label = Uia.Str(el, Uia.Prop.Name).Trim(),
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
        };
        if (e.Label.Length > 0) e.LabelFrom = "own";
        if (e.HasValue)
        {
            e.ValueReadOnly = Uia.Bool(el, Uia.Prop.ValueIsReadOnly);
            if (!e.Secret) e.Value = Uia.Str(el, Uia.Prop.ValueValue);
        }
        if (e.Toggle) e.ToggleState = Uia.Int(el, Uia.Prop.ToggleState);
        if (e.SelectionItem) e.Selected = Uia.Bool(el, Uia.Prop.SelectionItemIsSelected);
        if (Uia.Bool(el, Uia.Prop.IsLegacyAvailable)) e.LegacyAction = Uia.Str(el, Uia.Prop.LegacyDefaultAction);
        if (e.Label.Length == 0)
        {
            try
            {
                if (el.GetCachedPropertyValue(Uia.Prop.LabeledBy) is UIA.IUIAutomationElement by)
                {
                    var name = (by.CurrentName ?? "").Trim();
                    if (name.Length > 0) { e.Label = name; e.LabelFrom = "labelled-by"; }
                }
            }
            catch { }
        }
        if (e.Label.Length == 0)
        {
            var help = Uia.Str(el, Uia.Prop.HelpText).Trim();
            if (help.Length > 0) { e.Label = help; e.LabelFrom = "help"; }
        }

        if (Uia.ControlTypes.Contains(type)) e.Kind = Element.Kinds.Control;
        else if (type is Uia.Type.Text or Uia.Type.Image && !e.TakesPress) e.Kind = Element.Kinds.Text;
        else if (e.Invoke || e.Toggle || e.SelectionItem) { e.Kind = Element.Kinds.Control; e.Plain = true; }
        else e.Kind = Element.Kinds.Container;
        return e;
    }

    public void AssignRefs()
    {
        var n = 1;
        foreach (var e in Elements) if (e.Kind == Element.Kinds.Control) e.Ref = "e" + n++;
    }

    // ── The outline, as an agent reads it ──

    static string Cut(string s, int n)
    {
        var one = s.Replace("\r", "").Replace("\n", " ");
        return one.Length > n ? one[..n] + "…" : one;
    }

    public static string Line(Element e)
    {
        switch (e.Kind)
        {
            case Element.Kinds.Text:
                return e.Label.Length > 0 ? "“" + Cut(e.Label, 160) + "”" : e.Word;
            case Element.Kinds.Container:
                var c = e.Word;
                if (e.Label.Length > 0) c += " “" + Cut(e.Label, 80) + "”";
                if (e.Note.Length > 0) c += " — " + e.Note;
                return c;
        }
        var line = $"[{e.Ref}] {e.Word}";
        if (e.Label.Length > 0) line += " “" + Cut(e.Label, 100) + "”";
        var states = new List<string>();
        if (e.Focused) states.Add("focused");
        if (e.Selected) states.Add("selected");
        if (!e.Enabled) states.Add("off");
        if (e.Toggle) states.Add(e.ToggleState == 1 ? "on" : e.ToggleState == 2 ? "mixed" : "not on");
        else if (e.Value.Length > 0)
            line += e.Value.Length > 80 ? $" — {e.Value.Length} characters" : " = “" + e.Value.Replace("\n", " ⏎ ") + "”";
        if (e.Enabled && !e.Plain && Uia.PressyTypes.Contains(e.Type) && !e.TakesPress)
            states.Add(e.LegacyAction.Length > 0 ? "default action only" : "needs the pointer");
        if (e.OffScreen) states.Add("off screen");
        if (states.Count > 0) line += " (" + string.Join(", ", states) + ")";
        return line;
    }

    public string Outline(int maxChars = 60_000)
    {
        var sb = new System.Text.StringBuilder();
        foreach (var e in Elements)
        {
            var line = new string(' ', Math.Min(e.Depth, 14)) + Line(e);
            if (sb.Length + line.Length + 1 > maxChars) { sb.Append('…'); break; }
            sb.Append(line).Append('\n');
        }
        return sb.ToString().TrimEnd('\n');
    }

    // ── What the probe counts (numbers only, never text) ──

    public Dictionary<string, object> Stats()
    {
        var ctl = Elements.Where(e => e.Kind == Element.Kinds.Control && !e.Plain).ToList();
        bool Labelled(Element e) => e.Label.Length > 0 || (e.Type is Uia.Type.Edit or Uia.Type.ComboBox && e.Value.Length > 0);
        var labelled = ctl.Count(Labelled);
        var from = ctl.Where(e => e.LabelFrom.Length > 0).GroupBy(e => e.LabelFrom).ToDictionary(g => g.Key, g => g.Count());
        var bare = ctl.Where(e => !Labelled(e)).GroupBy(e => e.Word).ToDictionary(g => g.Key, g => g.Count());
        var byKind = ctl.GroupBy(e => e.Word).ToDictionary(g => g.Key, g => g.Count());
        var pressy = ctl.Where(e => Uia.PressyTypes.Contains(e.Type)).ToList();
        var instead = pressy.Where(e => !e.TakesPress)
            .GroupBy(e => e.Word + ": " + (e.LegacyAction.Length > 0 ? "default action" : e.Scroll ? "scroll" : "nothing"))
            .ToDictionary(g => g.Key, g => g.Count());
        var fields = ctl.Where(e => e.HasValue && e.Type is Uia.Type.Edit or Uia.Type.ComboBox or Uia.Type.Document or Uia.Type.Spinner).ToList();
        var others = Elements.Where(e => e.Plain).ToList();
        return new Dictionary<string, object>
        {
            ["nodes"] = Nodes,
            ["controls"] = ctl.Count,
            ["labelled"] = labelled,
            ["labelled_pct"] = ctl.Count == 0 ? 0 : (int)Math.Round(100.0 * labelled / ctl.Count),
            ["label_from"] = from,
            ["unlabelled_by_kind"] = bare,
            ["controls_by_kind"] = byKind,
            ["text_lines"] = Elements.Count(e => e.Kind == Element.Kinds.Text),
            ["off_screen"] = Elements.Count(e => e.OffScreen),
            ["press_kind"] = pressy.Count,
            ["press_kind_take_press"] = pressy.Count(e => e.TakesPress),
            ["press_kind_default_action_only"] = pressy.Count(e => !e.TakesPress && e.LegacyAction.Length > 0),
            ["no_press_take"] = instead,
            ["fields"] = fields.Count,
            ["fields_settable"] = fields.Count(e => !e.ValueReadOnly),
            ["other_take_press"] = others.Count,
            ["secret_fields"] = ctl.Count(e => e.Secret),
            ["with_own_hwnd"] = Elements.Count(e => e.Hwnd != IntPtr.Zero),
            ["frameworks"] = Frameworks,
            ["web_areas"] = WebAreas,
            ["long_lists"] = LongLists.Select(l => new Dictionary<string, int> { ["rows"] = l.Rows, ["on_screen"] = l.OnScreen }).ToList(),
            ["hit_deadline"] = HitDeadline,
            ["outline_chars"] = Outline().Length,
        };
    }
}
