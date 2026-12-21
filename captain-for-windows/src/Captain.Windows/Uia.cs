// UI Automation through its COM interface. One client object for the process; every call has a time limit, so
// an app that doesn't answer can't hold Captain up.

using UIA = Interop.UIAutomationClient;

namespace Captain.Windows;

public static class Uia
{
    static UIA.IUIAutomation? _auto;

    /// The client. Make it on the thread that uses it (an MTA thread: UI Automation clients shouldn't be STA).
    public static UIA.IUIAutomation Auto
    {
        get
        {
            if (_auto != null) return _auto;
            var a = new UIA.CUIAutomation8();
            if (a is UIA.IUIAutomation2 a2)
            {
                a2.ConnectionTimeout = 2000;
                a2.TransactionTimeout = 2000;
            }
            _auto = a;
            return a;
        }
    }

    public static UIA.IUIAutomationElement FromHandle(IntPtr hwnd) => Auto.ElementFromHandle(hwnd);

    public static class Prop
    {
        public const int BoundingRectangle = 30001, ProcessId = 30002, ControlType = 30003, LocalizedControlType = 30004,
            Name = 30005, HasKeyboardFocus = 30008, IsKeyboardFocusable = 30009, IsEnabled = 30010, AutomationId = 30011,
            ClassName = 30012, HelpText = 30013, LabeledBy = 30018, IsPassword = 30019, NativeWindowHandle = 30020,
            IsOffscreen = 30022, FrameworkId = 30024,
            IsExpandCollapseAvailable = 30028, IsInvokeAvailable = 30031, IsRangeValueAvailable = 30033,
            IsScrollAvailable = 30034, IsSelectionItemAvailable = 30036, IsTextAvailable = 30040,
            IsToggleAvailable = 30041, IsValueAvailable = 30043, IsLegacyAvailable = 30090,
            ValueValue = 30045, ValueIsReadOnly = 30046, ExpandCollapseState = 30070, SelectionItemIsSelected = 30079,
            ToggleState = 30086, LegacyDefaultAction = 30100;
    }

    public static class Pattern
    {
        public const int Invoke = 10000, Selection = 10001, Value = 10002, RangeValue = 10003, Scroll = 10004,
            ExpandCollapse = 10005, Window = 10009, SelectionItem = 10010, Text = 10014, Toggle = 10015,
            ScrollItem = 10017, LegacyIAccessible = 10018;
    }

    public static class Type
    {
        public const int Button = 50000, Calendar = 50001, CheckBox = 50002, ComboBox = 50003, Edit = 50004,
            Hyperlink = 50005, Image = 50006, ListItem = 50007, List = 50008, Menu = 50009, MenuBar = 50010,
            MenuItem = 50011, ProgressBar = 50012, RadioButton = 50013, ScrollBar = 50014, Slider = 50015,
            Spinner = 50016, StatusBar = 50017, Tab = 50018, TabItem = 50019, Text = 50020, ToolBar = 50021,
            ToolTip = 50022, Tree = 50023, TreeItem = 50024, Custom = 50025, Group = 50026, Thumb = 50027,
            DataGrid = 50028, DataItem = 50029, Document = 50030, SplitButton = 50031, Window = 50032, Pane = 50033,
            Header = 50034, HeaderItem = 50035, Table = 50036, TitleBar = 50037, Separator = 50038,
            SemanticZoom = 50039, AppBar = 50040;
    }

    /// A control type as the outline names it (the Mac app's words where there is one).
    public static string Word(int type) => type switch
    {
        Type.Button => "button", Type.Calendar => "calendar", Type.CheckBox => "checkbox", Type.ComboBox => "combo box",
        Type.Edit => "field", Type.Hyperlink => "link", Type.Image => "picture", Type.ListItem => "item",
        Type.List => "list", Type.Menu => "menu", Type.MenuBar => "menu bar", Type.MenuItem => "menu item",
        Type.ProgressBar => "progress", Type.RadioButton => "radio button", Type.ScrollBar => "scroll bar",
        Type.Slider => "slider", Type.Spinner => "stepper", Type.StatusBar => "status bar", Type.Tab => "tabs",
        Type.TabItem => "tab", Type.Text => "text", Type.ToolBar => "toolbar", Type.ToolTip => "tip",
        Type.Tree => "outline", Type.TreeItem => "outline row", Type.Custom => "custom", Type.Group => "group",
        Type.Thumb => "thumb", Type.DataGrid => "table", Type.DataItem => "row", Type.Document => "document",
        Type.SplitButton => "split button", Type.Window => "window", Type.Pane => "area", Type.Header => "header",
        Type.HeaderItem => "column", Type.Table => "table", Type.TitleBar => "title bar", Type.Separator => "separator",
        Type.SemanticZoom => "zoom", Type.AppBar => "app bar", _ => "element",
    };

    /// Things a person points at and works.
    public static readonly HashSet<int> ControlTypes = new()
    {
        Type.Button, Type.CheckBox, Type.ComboBox, Type.Edit, Type.Hyperlink, Type.ListItem, Type.MenuItem,
        Type.RadioButton, Type.Slider, Type.Spinner, Type.TabItem, Type.TreeItem, Type.DataItem, Type.SplitButton,
        Type.HeaderItem, Type.Calendar,
    };

    /// The kinds that say "press me": the ones that should take Invoke, Toggle, SelectionItem or ExpandCollapse.
    public static readonly HashSet<int> PressyTypes = new()
    {
        Type.Button, Type.CheckBox, Type.RadioButton, Type.MenuItem, Type.Hyperlink, Type.TabItem, Type.SplitButton,
        Type.ListItem, Type.TreeItem, Type.DataItem, Type.HeaderItem,
    };

    public static readonly HashSet<int> ContainerTypes = new()
    {
        Type.Window, Type.Pane, Type.Group, Type.List, Type.Tree, Type.Tab, Type.Table, Type.DataGrid, Type.ToolBar,
        Type.MenuBar, Type.Menu, Type.StatusBar, Type.TitleBar, Type.Header, Type.Custom, Type.Document,
        Type.AppBar, Type.SemanticZoom,
    };

    public static int[] WalkProps =
    {
        Prop.ControlType, Prop.Name, Prop.BoundingRectangle, Prop.IsEnabled, Prop.HasKeyboardFocus, Prop.IsOffscreen,
        Prop.AutomationId, Prop.ClassName, Prop.FrameworkId, Prop.IsPassword, Prop.NativeWindowHandle,
        Prop.IsInvokeAvailable, Prop.IsToggleAvailable, Prop.IsValueAvailable, Prop.IsSelectionItemAvailable,
        Prop.IsExpandCollapseAvailable, Prop.IsScrollAvailable, Prop.IsRangeValueAvailable, Prop.IsTextAvailable,
        Prop.IsLegacyAvailable, Prop.ValueValue, Prop.ValueIsReadOnly, Prop.ToggleState, Prop.SelectionItemIsSelected,
        Prop.LegacyDefaultAction, Prop.HelpText,
    };

    public static UIA.IUIAutomationCacheRequest WalkRequest(UIA.TreeScope scope)
    {
        var req = Auto.CreateCacheRequest();
        foreach (var p in WalkProps) req.AddProperty(p);
        req.AddProperty(Prop.LabeledBy);
        req.TreeScope = scope;
        req.TreeFilter = Auto.ControlViewCondition;
        return req;
    }

    // Reading a cached property: UI Automation answers "not supported" with a sentinel object, never null.
    static bool Missing(object? v) => v == null || v == Auto.ReservedNotSupportedValue || v == Auto.ReservedMixedAttributeValue;

    public static string Str(UIA.IUIAutomationElement e, int prop, bool cached = true)
    {
        try
        {
            var v = cached ? e.GetCachedPropertyValue(prop) : e.GetCurrentPropertyValue(prop);
            return Missing(v) ? "" : v?.ToString() ?? "";
        }
        catch { return ""; }
    }

    public static bool Bool(UIA.IUIAutomationElement e, int prop, bool cached = true)
    {
        try
        {
            var v = cached ? e.GetCachedPropertyValue(prop) : e.GetCurrentPropertyValue(prop);
            return !Missing(v) && v is bool b && b;
        }
        catch { return false; }
    }

    public static int Int(UIA.IUIAutomationElement e, int prop, bool cached = true)
    {
        try
        {
            var v = cached ? e.GetCachedPropertyValue(prop) : e.GetCurrentPropertyValue(prop);
            return Missing(v) ? 0 : Convert.ToInt32(v);
        }
        catch { return 0; }
    }

    /// Screen pixels: left, top, width, height.
    public static (double X, double Y, double W, double H)? Rect(UIA.IUIAutomationElement e, bool cached = true)
    {
        try
        {
            var v = cached ? e.GetCachedPropertyValue(Prop.BoundingRectangle) : e.GetCurrentPropertyValue(Prop.BoundingRectangle);
            if (Missing(v) || v is not double[] d || d.Length < 4 || d[2] <= 0 || d[3] <= 0) return null;
            return (d[0], d[1], d[2], d[3]);
        }
        catch { return null; }
    }

    public static IEnumerable<UIA.IUIAutomationElement> Items(UIA.IUIAutomationElementArray? arr)
    {
        if (arr == null) yield break;
        for (var i = 0; i < arr.Length; i++) yield return arr.GetElement(i);
    }

    /// Runs *body* on an MTA thread of its own and waits for it.
    public static T OnMta<T>(Func<T> body)
    {
        T result = default!;
        Exception? error = null;
        var t = new Thread(() => { try { result = body(); } catch (Exception e) { error = e; } });
        t.SetApartmentState(ApartmentState.MTA);
        t.IsBackground = true;
        t.Start();
        t.Join();
        if (error != null) throw new Exception(error.Message, error);
        return result;
    }
}
