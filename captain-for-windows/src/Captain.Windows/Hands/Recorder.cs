// Recordings (the Mac's Recorder.swift, hands plan H7a; W5): show a process once, an agent does it again.
//
// While the person records, this notes what they do in their apps as steps an agent can follow later with the `mac`
// tool: an app brought up, a press on a button, a tick, what a field read when they left it, a choice in a drop-down,
// a menu command, a shortcut. Each step names what it was done to the way the window's outline names it (Outline.cs:
// its kind, its name, what it sits in), so the agent finds it again by name, not by place.
//
// What it never keeps:
//   · keystrokes: a key that types a character is only "something was typed" from the hook on (RecKey.Reduce), and a
//     field is read once, when the person leaves it;
//   · anything of a key while the keyboard is in a secret field (requirement 3: a keyboard hook sees a password's keys
//     too). The hook drops the key itself and passes on only that one was pressed; before it uses any key the recorder
//     looks at the focus again, and a secret field gives a step that says only that something was typed. A field
//     counts as secret when Windows says so (IsPassword), when it was secret at any moment of this recording, or
//     when its name says so (password, PIN, code…);
//   · what an app that runs commands shows (a terminal's window is its whole screen, not a field): typing there
//     becomes a step for the person to write;
//   · anything in an app no agent may use (password managers, Windows' own prompts and Settings, this app): those
//     steps are left out and counted;
//   · anything at all until the person presses Record, or after Stop.
// Nothing leaves the PC while recording: the steps go to the deck only when the person has looked them over and
// pressed Save.
//
// Every method that reads a window runs on an MTA thread (the hooks' worker, or the self-test's).

using System.Runtime.InteropServices;
using Captain.Core.Hands;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

/// What the person's mouse and keyboard did, as the recorder takes it.
public abstract record RecInput
{
    public sealed record Down(int X, int Y, int Count = 1) : RecInput;
    public sealed record Up(int X, int Y) : RecInput;
    public sealed record Key(RecKey K) : RecInput;
    public sealed record Front(IntPtr Window) : RecInput;

    /// A mouse event as the hook sees it: null for one Captain made itself, or for another button than the left.
    public static RecInput? Mouse(int message, int x, int y, IntPtr extra, int count = 1) =>
        extra == Native.OwnInputTag ? null : message switch { 0x201 => new Down(x, y, count), 0x202 => new Up(x, y), _ => null };
}

public sealed class Recorder
{
    public static Recorder Shared { get; } = new();

    readonly object _mu = new();
    readonly List<RecStep> _steps = new();
    readonly Dictionary<string, int> _left = new();

    public bool On { get; private set; }
    /// The recording holds as many steps as it may: what was done after that isn't in it.
    public bool Full { get; private set; }
    public DateTime StartedAt { get; private set; } = DateTime.Now;
    /// A step was noted, or the recording began or ended (raised on the recorder's threads).
    public event Action? Changed;

    /// Whether the person lets agents into apps that run commands (a recording of what no agent may do is no use).
    public Func<bool> TerminalsOn = () => true;

    volatile bool _secretFocus;

    /// The keyboard is in a secret field right now (the hook drops every key while it is).
    public bool SecretFocus { get => _secretFocus; private set => _secretFocus = value; }

    public List<RecStep> Steps { get { lock (_mu) return _steps.Select(s => s.Copy()).ToList(); } }
    /// App → how many things done there were left out (apps no agent may use).
    public Dictionary<string, int> Left { get { lock (_mu) return new(_left); } }

    sealed record Where(string App, string Bundle, string Window);
    sealed record Target(string Role = "", string Name = "", string Inside = "", string Near = "");

    /// What a press was on: the control, named as the outline names it.
    sealed record Found(UIA.IUIAutomationElement El, string Id, int Type, string Value, bool Secure, Target Target, bool Texty,
        int ToggleState, bool Toggle, bool Rich);

    /// The field the person is in: read when they leave it.
    sealed class Field
    {
        public required UIA.IUIAutomationElement El;
        public required string Id;
        public required int Pid;
        public string? Before;          // null: not known (they were already typing when it was noticed)
        public bool Typed;
        public string? Seen;            // what it read a moment after the last key (it may be gone when they leave)
        public bool Secure;
        public int? Length;             // a secret field: how many characters it held, where Windows says (never which)
        public bool Rich;
        public required Where At;
        public required Target Target;
    }

    /// A drop-down they opened: what it reads afterwards says what they chose.
    sealed class Popup
    {
        public required UIA.IUIAutomationElement El;
        public required string Id;
        public required int Pid;
        public string? Before;          // null: not known (found with the keyboard)
        public string? Chosen;
        public List<string>? Options;   // read while its list was open
        public bool Touched;
        public required Where At;
        public required Target Target;
    }

    /// A menu item, read while its menu is open.
    sealed record Choice(List<string> Titles, bool InBar, bool Opens, UIA.IUIAutomationElement? Combo, int Pid);

    /// The menu item the mouse went down on: chosen when it comes up over it.
    sealed record Hot((double X, double Y, double W, double H)? Rect, DateTime At, Choice? Choice);

    Field? _field;
    Popup? _popup;
    Hot? _hot;
    (string Id, (double X, double Y, double W, double H)? Rect, DateTime At, int Index)? _lastPress;
    (Where At, int Count, bool Commands)? _loose;
    (int Pid, List<string> Titles, DateTime At)? _menuTrail;
    (int Index, DateTime At)? _altKey;
    (string Id, DateTime At)? _notAField;
    string _lastApp = "";
    string _lastSkipped = "";
    int _counter;
    // Fields that were secret at some moment of this recording, by element and by name.
    readonly HashSet<string> _secretIds = new();
    readonly HashSet<string> _secretNames = new();
    RecordHooks? _hooks;

    static readonly int Own = Environment.ProcessId;

    /// Captain's own window is in front (or under the point): nothing of it is read. UI Automation would ask this
    /// app's own UI thread, which may be waiting for the recorder to stop.
    static bool OwnFront() => Native.Pid(Native.Root(Native.GetForegroundWindow())) == (uint)Own;

    static bool OwnAt(int x, int y) => Native.Pid(Native.Root(Native.WindowFromPoint(new Native.POINT { X = x, Y = y }))) == (uint)Own;

    // ── Record, stop ──

    /// *listen*: follow the person's mouse and keyboard (the self-test feeds its own instead).
    public void Start(bool listen = true)
    {
        lock (_mu)
        {
            if (On) return;
            ResetLocked();
            StartedAt = DateTime.Now;
            On = true;
        }
        if (listen) _hooks = RecordHooks.Start(this);
        Changed?.Invoke();
    }

    void ResetLocked()
    {
        _steps.Clear();
        _left.Clear();
        Full = false;
        _secretIds.Clear();
        _secretNames.Clear();
        _field = null;
        _popup = null;
        _hot = null;
        _lastPress = null;
        _loose = null;
        _menuTrail = null;
        _altKey = null;
        _notAField = null;
        _lastApp = "";
        _lastSkipped = "";
        _counter = 0;
        SecretFocus = false;
    }

    /// Stop, with what the person was in the middle of (a field, a drop-down) noted first.
    public List<RecStep> Stop()
    {
        var hooks = _hooks;
        _hooks = null;
        hooks?.Dispose();                // its worker is done before the last field is read
        var was = false;
        OnMta(() =>
        {
            lock (_mu)
            {
                if (!On) return;
                was = true;
                Settle();
                On = false;
                _field = null;
                _popup = null;
                _hot = null;
                SecretFocus = false;
            }
        });
        if (was) Changed?.Invoke();
        return Steps;
    }

    public void Discard()
    {
        Stop();
        lock (_mu) ResetLocked();
        Changed?.Invoke();
    }

    static void OnMta(Action body)
    {
        if (Thread.CurrentThread.GetApartmentState() == ApartmentState.MTA) body();
        else Uia.OnMta(() => { body(); return 0; });
    }

    // ── What the person does ──

    /// Every input as it is taken in (the self-test looks at what the hooks pass on).
    public event Action<RecInput>? Fed;

    /// An input as the hooks pass it (the self-test feeds its own).
    public void Feed(RecInput input)
    {
        Fed?.Invoke(input);
        switch (input)
        {
            case RecInput.Down d: Clicked(d.X, d.Y, d.Count); break;
            case RecInput.Up u: Released(u.X, u.Y); break;
            case RecInput.Key k: Keyed(k.K); break;
            case RecInput.Front f: Switched(Apps.PidOf(Native.Root(f.Window))); break;
        }
    }

    /// The mouse went down at a point of the screen.
    public void Clicked(int x, int y, int count = 1)
    {
        if (OwnAt(x, y)) return;         // this app's own windows are never recorded
        lock (_mu)
        {
            if (!On) return;
            UIA.IUIAutomationElement hit;
            try { hit = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = x, y = y }); }
            catch { return; }
            if (hit == null) return;
            ActedLocked(hit, count, new Native.POINT { X = x, Y = y });
        }
        Changed?.Invoke();
    }

    /// The mouse came up: over a menu item it went down on, that item is what was chosen.
    public void Released(int x, int y)
    {
        lock (_mu)
        {
            // A drop-down just opened: its list is there to read now.
            if (On && _popup is { Options: null } open && OptionsOf(open.El) is { Count: > 0 } offered) open.Options = offered;
            if (!On || _hot is not { } h) return;
            _hot = null;
            if ((DateTime.Now - h.At).TotalSeconds > 30) return;
            if (h.Rect is { } r && x >= r.X && x < r.X + r.W && y >= r.Y && y < r.Y + r.H)
            {
                if (h.Choice != null) Commit(h.Choice);
            }
            else
            {
                // Down on a menu's name, up on one of its items: that item.
                try
                {
                    var el = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = x, y = y });
                    if (MenuOf(el) is { Type: Uia.Type.MenuItem } m && MenuChoice(m.El) is { } c) Commit(c);
                }
                catch { }
            }
        }
        Changed?.Invoke();
    }

    /// A press of the mouse on *raw* (or on the control it is part of).
    public void Acted(UIA.IUIAutomationElement raw, int count = 1, Native.POINT? at = null)
    {
        lock (_mu)
        {
            if (!On) return;
            ActedLocked(raw, count, at);
        }
        Changed?.Invoke();
    }

    static readonly HashSet<string> ShellClasses = new()
    {
        "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow", "TopLevelWindowForOverflowXamlIsland", "Progman",
        "WorkerW", "XamlExplorerHostIslandWindow",
    };

    static readonly HashSet<string> StartAndSearch = new(StringComparer.OrdinalIgnoreCase)
    {
        "searchhost.exe", "searchapp.exe", "startmenuexperiencehost.exe", "shellexperiencehost.exe",
    };

    void ActedLocked(UIA.IUIAutomationElement raw, int count, Native.POINT? pt)
    {
        int pid;
        try { pid = Uia.Int(raw, Uia.Prop.ProcessId, cached: false); }
        catch { return; }
        if (pid == Own || pid <= 0 || Apps.Of(pid) is not { } app) return;   // this app's own windows are never recorded
        var win = WindowAt(raw, pt, pid);
        // The taskbar, the desktop, Start and its search: the app they bring up is noted with the first step in it.
        if (win != IntPtr.Zero && ShellClasses.Contains(Native.ClassName(win)) || StartAndSearch.Contains(app.Exe))
        {
            Settle();
            return;
        }
        if (SkipsLocked(app.Facts(win), app.Name, app.Key))
        {
            Settle();
            return;
        }
        // Menus: an item is chosen when the mouse comes up over it (Released); a menu's own background is nothing.
        if (MenuOf(raw) is { } menu)
        {
            if (menu.Type == Uia.Type.MenuItem) _hot = new Hot(Uia.Rect(menu.El, cached: false), DateTime.Now, MenuChoice(menu.El));
            return;
        }
        // An item in a drop-down's list: that drop-down's choice.
        if (ComboItem(raw) is { } pick)
        {
            if (_popup != null && SameId(_popup.Id, pick.ComboId))
            {
                _popup.Chosen = pick.Item;
                return;                  // noted when what the drop-down reads has settled
            }
            Settle();
            var (pat, pf) = Describe(pick.Combo, app, null);
            if (pf != null && pf.Value != pick.Item)
                Add(Step("select", pat, pf.Target, s => { s.Value = pick.Item; s.Options = OptionsOf(pick.Combo); }));
            return;
        }
        // The same thing clicked again at once: a double-click of the step just noted.
        if (count >= 2 && _lastPress is { } last && (DateTime.Now - last.At).TotalSeconds < 0.9 && last.Index < _steps.Count
            && _steps[last.Index].Kind == "press" && SameControl(last.Id, last.Rect, raw, pt))
        {
            _steps[last.Index].Double = true;
            return;
        }
        var (where, found) = Describe(raw, app, pt);
        if (found == null)
        {
            // Nothing there has a name (a canvas, a picture of a window): the person says it in words.
            Settle();
            Add(new RecStep
            {
                Id = NextId(), Kind = "do", App = where.App, Fill = true,
                Hint = $"You clicked in {where.App}{(where.Window.Length == 0 ? "" : $", window “{OutlineText.Cut(where.Window, 60)}”,")} where nothing has a name.",
            });
            return;
        }
        var t = found.Target;
        // A click into the field they are already in is part of typing there.
        if (_field != null && SameId(_field.Id, found.Id)) return;
        Settle();
        if (found.Type == Uia.Type.ComboBox)
        {
            _popup = new Popup { El = found.El, Id = found.Id, Pid = pid, Before = ReadChoice(found.El), At = where, Target = t };
            return;
        }
        if (found.Texty)
        {
            // A terminal's window is its whole screen, prompt and output: it is never read as a field.
            if (NeverList.RunsCommands(app.Facts(win))) return;
            _field = new Field
            {
                El = found.El, Id = found.Id, Pid = pid, Before = found.Secure ? "" : ReadText(found.El), Secure = found.Secure,
                Length = found.Secure ? LengthOf(found.El) : null, Rich = found.Rich, At = where, Target = t,
            };
            return;
        }
        if (found.Type == Uia.Type.CheckBox || found.Toggle && found.Type is not (Uia.Type.Button or Uia.Type.MenuItem or Uia.Type.TreeItem))
        {
            // The mouse is down, the box turns when it comes up: what it will read, checked again a moment later.
            var was = found.ToggleState == 1;
            var index = Add(Step("tick", where, t, s => s.Checked = !was));
            var el = found.El;
            _ = Task.Run(async () =>
            {
                await Task.Delay(500);
                var now = -1;
                try { now = Uia.Int(el, Uia.Prop.ToggleState, cached: false); } catch { }
                lock (_mu)
                {
                    if (now < 0 || index is not { } i || i >= _steps.Count || _steps[i].Kind != "tick") return;
                    _steps[i].Checked = now == 1;
                }
                Changed?.Invoke();
            });
            return;
        }
        if (found.Type is Uia.Type.Slider or Uia.Type.Spinner)
        {
            Add(new RecStep
            {
                Id = NextId(), Kind = "do", App = where.App, Fill = true,
                Hint = $"You moved {RecStep.TargetOf(t.Role, t.Name, t.Near)} in {where.App}: say what to set it to.",
            });
            return;
        }
        if (Add(Step("press", where, t)) is { } at) _lastPress = (found.Id, Uia.Rect(found.El, cached: false), DateTime.Now, at);
    }

    /// A menu item was chosen (the mouse came up over it, or Enter while it was the one lit).
    public void Chose(UIA.IUIAutomationElement item)
    {
        lock (_mu)
        {
            if (!On) return;
            if (MenuChoice(item) is { } c) Commit(c);
        }
        Changed?.Invoke();
    }

    /// A menu item as it reads while its menu is open: its title, the titles above it, whether it opens a menu
    /// itself, and the drop-down it is an item of.
    Choice? MenuChoice(UIA.IUIAutomationElement el)
    {
        try
        {
            var pid = Uia.Int(el, Uia.Prop.ProcessId, cached: false);
            if (pid == Own || pid <= 0 || el.CurrentControlType != Uia.Type.MenuItem) return null;
            if (el.GetCurrentPropertyValue(Uia.Prop.IsEnabled) is false) return null;
            var title = MenuTitle(el.CurrentName);
            if (title.Length == 0) return null;
            var opens = el.GetCurrentPattern(Uia.Pattern.ExpandCollapse) is UIA.IUIAutomationExpandCollapsePattern ec
                        && ec.CurrentExpandCollapseState != UIA.ExpandCollapseState.ExpandCollapseState_LeafNode;
            var titles = new List<string> { title };
            var inBar = false;
            UIA.IUIAutomationElement? combo = null;
            var walker = Uia.Auto.ControlViewWalker;
            var cur = walker.GetParentElement(el);
            for (var hops = 0; cur != null && hops < 12; hops++)
            {
                var type = cur.CurrentControlType;
                if (type == Uia.Type.MenuBar)
                {
                    inBar = true;
                    break;
                }
                if (type == Uia.Type.MenuItem) titles.Insert(0, MenuTitle(cur.CurrentName));
                else if (type == Uia.Type.ComboBox)
                {
                    combo = cur;
                    break;
                }
                else if (type != Uia.Type.Menu) break;
                cur = walker.GetParentElement(cur);
            }
            titles.RemoveAll(x => x.Length == 0);
            return new Choice(titles, inBar || titles.Count > 1, opens, combo, pid);
        }
        catch { return null; }
    }

    static string MenuTitle(string? name)
    {
        var s = (name ?? "").Split('\t')[0].Trim();
        return s.Replace("&&", "\u0001").Replace("&", "").Replace("\u0001", "&");
    }

    void Commit(Choice c)
    {
        if (c.Opens)
        {
            _menuTrail = (c.Pid, c.Titles, DateTime.Now);       // opening a menu chooses nothing
            return;
        }
        if (c.Combo != null)
        {
            var id = IdOf(c.Combo);
            if (_popup != null && SameId(_popup.Id, id))
            {
                _popup.Chosen = c.Titles[^1];
                return;
            }
        }
        var path = c.Titles;
        if (!c.InBar && _menuTrail is { } trail && trail.Pid == c.Pid && (DateTime.Now - trail.At).TotalSeconds < 30)
            path = trail.Titles.Concat(c.Titles).ToList();      // a menu that doesn't say what it hangs from: the one opened
        _menuTrail = null;
        Settle();
        var at = Place(c.Pid);
        if (path.Count >= 2 || c.InBar)
        {
            // Alt and a letter opened this menu: the command says it all.
            if (_altKey is { } alt && alt.Index == _steps.Count - 1 && (DateTime.Now - alt.At).TotalSeconds < 15 && _steps[alt.Index].App == at.App)
                _steps.RemoveAt(alt.Index);
            Add(Step("menu", at, new Target(), s => s.Path = string.Join(" › ", path)));
        }
        else Add(Step("press", at, new Target("menu item", path[^1], "menu")));
        _altKey = null;
    }

    /// A key went down. *pid*: whose it is (the app with the keyboard, unless the test says).
    public void Keyed(RecKey k, int? pid = null)
    {
        lock (_mu)
        {
            if (!On) return;
            KeyedLocked(k, pid);
        }
        Changed?.Invoke();
    }

    void KeyedLocked(RecKey k, int? given)
    {
        if (given == null && OwnFront())
        {
            // A key in Captain's own window: never recorded, and it ends what the person was doing elsewhere.
            if (_field != null || _popup != null || _loose != null) Settle();
            SecretFocus = false;
            return;
        }
        var focus = Focus();
        SecretFocus = focus is { Secret: true };
        // Inside an open menu the keys steer the menu: Enter or Space chooses the item lit.
        if (focus is { Type: Uia.Type.MenuItem } m && m.Pid != Own && (given == null || given == m.Pid))
        {
            if (!k.Secret && k.Vk is 0x0D or 0x20 && MenuChoice(m.El) is { } c) Commit(c);
            return;
        }
        var pid = given ?? focus?.Pid ?? Apps.PidOf(Native.Root(Native.GetForegroundWindow()));
        if (pid == Own)
        {
            if (_field != null || _popup != null || _loose != null) Settle();
            return;
        }
        if (Apps.Of(pid) is not { } app) return;
        // The field noted is in another app than the one typed into now: it is done with.
        if (_field != null && _field.Pid != pid) Settle();
        var win = WindowOf(pid);
        var facts = app.Facts(win);
        if (NeverList.Why(facts, TerminalsOn()) != null)
        {
            // Typing in an app no agent may use: one thing left out, not one per key.
            if (_field != null || _popup != null || _loose != null) Settle();
            if (_lastSkipped != app.Key)
            {
                _lastSkipped = app.Key;
                _left[app.Name] = _left.GetValueOrDefault(app.Name) + 1;
            }
            return;
        }
        _lastSkipped = "";
        var mine = focus is { } fo && fo.Pid == pid ? fo : ((UIA.IUIAutomationElement El, int Pid, int Type, bool Secret, string Id)?)null;
        // The keyboard is in a secret field (the hook said so, or it is now): nothing of the key is used, only that
        // something was typed there. Not even Enter is a step: the person adds it in words if it was one.
        if (k.Secret || mine is { Secret: true })
        {
            if (_field is not { Secure: true }) AdoptFocused(pid, mine);
            if (_field is { Secure: true }) _field.Typed = true;
            return;
        }
        if (NeverList.RunsCommands(facts))
        {
            // An app that runs commands: every key there is part of a command (Ctrl+C and Enter too).
            SettleField();
            SettlePopup();
            var place = _loose is { } l && l.At.Bundle == app.Key ? l.At : Place(pid);
            _loose = (place, (_loose?.Count ?? 0) + 1, true);
            return;
        }
        var name = k.Name;
        if (k.Ctrl || k.Alt)
        {
            if (name == null) return;
            if (k.Alt && !k.Ctrl && name is "tab" or "esc" || k.Ctrl && !k.Alt && name == "esc") return;   // windows and Start
            // Cut, copy, paste, undo and select-all inside a field are part of what it ends up reading — and so is every
            // shortcut that edits or moves about in the text.
            if (_field == null && k.Ctrl && !k.Alt && !k.Shift && name is "v" or "x" or "z" or "a" or "c" or "y") AdoptFocused(pid, mine);
            if (_field != null)
            {
                var edit = Recording.Editing(k.Ctrl, k.Alt, k.Shift, name, _field.Rich);
                if (edit.Yes)
                {
                    if (edit.Changes) TouchField();
                    return;
                }
            }
            Settle();
            var i = Add(Step("key", Place(pid), new Target(), s => s.Key = k.Words));
            _altKey = k.Alt && !k.Ctrl && i is { } ix ? (ix, DateTime.Now) : null;
            return;
        }
        switch (name)
        {
            case "enter":
            {
                if (_field == null) AdoptFocused(pid, mine);
                var f = _field;
                Settle();
                Add(Step("key", f?.At ?? Place(pid), f?.Target ?? new Target(), s => s.Key = "enter"));
                break;
            }
            case "esc":
                Settle();
                Add(Step("key", Place(pid), new Target(), s => s.Key = "esc"));
                break;
            case "tab":
                Settle();                // on to the next field
                break;
            case "up" or "down" or "left" or "right" or "home" or "end" or "pageup" or "pagedown":
                // Moving about: nothing to note — except in a drop-down, where it chooses.
                if (_popup == null && _field == null && mine is { Type: Uia.Type.ComboBox }) AdoptFocused(pid, mine);
                if (_popup != null) _popup.Touched = true;
                break;
            case "insert":
                break;
            case { } fk when fk.Length > 1 && fk[0] == 'f' && char.IsDigit(fk[1]):
                Settle();
                Add(Step("key", Place(pid), new Target(), s => s.Key = fk));
                break;
            default:
                // A character (its name is never known), Space, Backspace, Delete.
                if (_field == null && _popup == null) AdoptFocused(pid, mine);
                if (_field != null) TouchField();
                else if (_popup != null) _popup.Touched = true;        // a drop-down picks by the first letter
                else if (_loose == null && name is "backspace" or "delete" or "space")
                {
                    // Delete or Space on something that isn't a field (a row, a file): a step of its own.
                    Settle();
                    Add(Step("key", Place(pid), new Target(), s => s.Key = name));
                }
                else
                {
                    // Typing with no field to read (a space between two words is part of it).
                    var place = _loose is { } l && l.At.Bundle == app.Key ? l.At : Place(pid);
                    _loose = (place, (_loose?.Count ?? 0) + 1, false);
                }
                break;
        }
    }

    /// Another app came to the front (a click, Alt+Tab, the taskbar): what the person was in the middle of in the app
    /// before it is noted now, not credited to this one.
    public void Switched(int pid)
    {
        lock (_mu)
        {
            if (!On) return;
            if (_field != null && _field.Pid != pid || _popup != null && _popup.Pid != pid || _loose != null) Settle();
        }
        Changed?.Invoke();
    }

    /// The keyboard's focus, read again while nothing happens: the hook needs to know a secret field at once.
    internal void WatchFocus()
    {
        lock (_mu)
        {
            if (!On) return;
            SecretFocus = !OwnFront() && Focus() is { Secret: true };
        }
    }

    /// An app no agent may use: what is done there is left out, and counted.
    public bool Skips(WindowFacts facts, string name)
    {
        lock (_mu) return SkipsLocked(facts, name, facts.Exe);
    }

    bool SkipsLocked(WindowFacts facts, string name, string key)
    {
        if (NeverList.Why(facts, TerminalsOn()) == null)
        {
            _lastSkipped = "";
            return false;
        }
        _left[name] = _left.GetValueOrDefault(name) + 1;
        _lastSkipped = key;
        return true;
    }

    // ── Kept for the next step ──

    /// What the person was in the middle of becomes a step, before the next one.
    void Settle()
    {
        SettleField();
        SettlePopup();
        if (_loose is { } l)
        {
            _loose = null;
            Add(new RecStep
            {
                Id = NextId(), Kind = "do", App = l.At.App, Fill = true,
                Hint = l.Commands
                    ? $"You typed in {l.At.App}, an app that runs commands: what its window shows isn't read while recording. Say what to run."
                    : $"You typed on the keyboard in {l.At.App}, outside a field: say what to type.",
            });
        }
    }

    void SettleField()
    {
        if (_field is not { } f) return;
        _field = null;
        // Secret when it was noticed, or secret now (a field can be switched to hide its text).
        if (f.Secure || Uia.Bool(f.El, Uia.Prop.IsPassword, cached: false))
        {
            // What it holds is never read: that something was typed is told by a key, or by how much it holds where
            // Windows says that.
            var now = LengthOf(f.El);
            var changed = f.Length != null && now != null && f.Length != now;
            if (f.Typed || changed) Add(Step("type", f.At, f.Target with { Role = "secret field" }, s => s.Secret = true));
            return;
        }
        var text = ReadText(f.El) ?? f.Seen;
        if (text == null)
        {
            if (f.Typed)
                Add(new RecStep
                {
                    Id = NextId(), Kind = "do", App = f.At.App, Fill = true,
                    Hint = $"You typed into {RecStep.TargetOf(f.Target.Role, f.Target.Name, f.Target.Near)}, and it was gone before it could be read: say what to type.",
                });
            return;
        }
        var changedText = f.Before != null ? f.Before != text : f.Typed;
        if (!changedText) return;
        if (text.Length > Recording.MaxValue)
        {
            Add(new RecStep
            {
                Id = NextId(), Kind = "do", App = f.At.App, Fill = true,
                Hint = $"You wrote a long text into {RecStep.TargetOf(f.Target.Role, f.Target.Name, f.Target.Near)}: say what to write.",
            });
            return;
        }
        Add(Step("type", f.At, f.Target, s => s.Value = text));
    }

    void SettlePopup()
    {
        if (_popup is not { } p) return;
        _popup = null;
        var now = ReadChoice(p.El);
        if (p.Before == null && !p.Touched && p.Chosen == null) return;
        var value = now.Length > 0 && now != p.Before ? now : p.Chosen ?? "";
        if (value.Length == 0 || value == p.Before) return;
        Add(Step("select", p.At, p.Target, s =>
        {
            s.Value = value;
            s.Options = p.Options ?? OptionsOf(p.El);
        }));
    }

    /// A key in the field: it is read a moment later, in case it is gone when they leave it.
    void TouchField()
    {
        if (_field is not { } f) return;
        f.Typed = true;
        if (f.Secure) return;
        _ = Task.Run(async () =>
        {
            await Task.Delay(90);
            var v = ReadText(f.El);
            lock (_mu)
                if (_field == f && v != null) f.Seen = v;
        });
    }

    /// The person is typing with nothing noted as their field: the focused thing, if it is one.
    void AdoptFocused(int pid, (UIA.IUIAutomationElement El, int Pid, int Type, bool Secret, string Id)? focus)
    {
        if (focus is not { } f || f.Pid != pid || f.Type is not (Uia.Type.Edit or Uia.Type.Document or Uia.Type.ComboBox)) return;
        if (Apps.Of(pid) is not { } app || NeverList.RunsCommands(app.Facts(WindowOf(pid)))) return;
        // A field that couldn't be named a moment ago isn't asked about again on every key.
        if (_notAField is { } no && no.Id == f.Id && (DateTime.Now - no.At).TotalSeconds < 5) return;
        var (at, found) = Describe(f.El, app, null);
        if (found == null || !found.Texty && found.Type != Uia.Type.ComboBox)
        {
            _notAField = (f.Id, DateTime.Now);
            return;
        }
        SettlePopup();
        if (found.Type == Uia.Type.ComboBox)
        {
            _popup = new Popup { El = found.El, Id = found.Id, Pid = pid, Before = null, Touched = true, At = at, Target = found.Target };
            return;
        }
        // What it read before they began isn't known: a key may already be in it.
        _field = new Field
        {
            El = found.El, Id = found.Id, Pid = pid, Before = null, Secure = found.Secure || f.Secret,
            Length = found.Secure || f.Secret ? LengthOf(found.El) : null, Rich = found.Rich, At = at,
            Target = found.Secure || f.Secret ? found.Target with { Role = "secret field" } : found.Target,
        };
    }

    // ── A step ──

    string NextId() => "s" + ++_counter;

    RecStep Step(string kind, Where at, Target t, Action<RecStep>? more = null)
    {
        var s = new RecStep
        {
            Id = NextId(), Kind = kind, App = at.App, Bundle = at.Bundle, Window = at.Window, Role = t.Role, Name = t.Name,
            Inside = t.Inside, Near = t.Near,
        };
        more?.Invoke(s);
        return s;
    }

    /// Adds the step — after "open <app>" when it is the first one in another app. Its index.
    int? Add(RecStep s)
    {
        if (_steps.Count >= Recording.MaxSteps)
        {
            Full = true;
            return null;
        }
        if (s.Kind != "do" && s.App.Length > 0 && s.App != _lastApp)
        {
            _lastApp = s.App;
            _steps.Add(new RecStep { Id = s.Id, Kind = "open", App = s.App, Bundle = s.Bundle });
            s.Id = NextId();             // the ids run in the order of the steps
        }
        _steps.Add(s);
        return _steps.Count - 1;
    }

    // ── Where a thing is, and what it is ──

    /// The app's window the person works in: the one in front, else its first.
    static IntPtr WindowOf(int pid)
    {
        var fg = Native.Root(Native.GetForegroundWindow());
        return fg != IntPtr.Zero && Apps.PidOf(fg) == pid ? fg : Apps.WindowsOf(pid).FirstOrDefault();
    }

    static Where Place(int pid)
    {
        var app = Apps.Of(pid);
        var win = WindowOf(pid);
        return new Where(app?.Name ?? "an app", app?.Key ?? "", win == IntPtr.Zero ? "" : Title(win));
    }

    /// A window's title — for a pop-up or a menu that has none, its owner's.
    static string Title(IntPtr win)
    {
        for (var i = 0; win != IntPtr.Zero && i < 5; i++)
        {
            var t = Native.WindowTitle(win);
            if (t.Length > 0) return OutlineText.Cut(t, 200);
            win = Native.GetWindow(win, 4 /* GW_OWNER */);
        }
        return "";
    }

    /// The top-level window *raw* is in: the one under the point it was pressed at, else its own.
    static IntPtr WindowAt(UIA.IUIAutomationElement raw, Native.POINT? pt, int pid)
    {
        if (pt is { } p)
        {
            var under = Native.Root(Native.WindowFromPoint(p));
            if (under != IntPtr.Zero && Apps.PidOf(under) == pid) return under;
        }
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = raw;
            for (var i = 0; cur != null && i < 80; i++)
            {
                var h = (IntPtr)Uia.Int(cur, Uia.Prop.NativeWindowHandle, cached: false);
                if (h != IntPtr.Zero && Native.ClassName(h) != "#32769") return Native.Root(h);
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return IntPtr.Zero;
    }

    /// Where *raw* is and what it is, named as the window's outline names it: the control at that place (the button
    /// a picture or a text is part of), or null when nothing there has a name.
    (Where, Found?) Describe(UIA.IUIAutomationElement raw, RunningApp app, Native.POINT? pt)
    {
        var at = new Where(app.Name, app.Key, "");
        var win = WindowAt(raw, pt, app.Pid);
        if (win == IntPtr.Zero) return (at, Plain(raw));
        at = at with { Window = Title(win) };
        Outline o;
        try { o = Outline.Walk(Uia.FromHandle(win), win, all: false, budget: 1.0, maxNodes: 8000); }
        catch { return (at, Plain(raw)); }
        // Every secret field this window shows now is remembered: shown in the clear later, it is still one.
        foreach (var e in o.Items.Where(e => e.Secret))
        {
            if (e.RuntimeId.Length > 0 && _secretIds.Count < 200) _secretIds.Add(e.RuntimeId);
            foreach (var n in new[] { e.Label, e.Beside }.Where(n => n.Length > 0)) _secretNames.Add(SecretKey(at.Bundle, n));
        }
        var chain = Chain(raw, 8);
        foreach (var (_, id) in chain)
        {
            if (id.Length == 0) continue;
            if (o.Items.FirstOrDefault(i => i.Kind == Item.Kinds.Control && i.RuntimeId == id) is { } e) return (at, FoundOf(e, at));
        }
        // Not a control in the outline: a text with words of its own still says what was clicked.
        if (chain.Count > 0 && chain[0].Id.Length > 0
            && o.Items.FirstOrDefault(i => i.Kind == Item.Kinds.Text && i.RuntimeId == chain[0].Id && i.Label.Length > 0) is { } t)
            return (at, new Found(t.Ui, t.RuntimeId, t.Type, "", false, new Target(t.Word, OutlineText.Cut(t.Label, 160), OutlineText.Cut(t.Path, 160)),
                false, 0, false, false));
        return (at, null);
    }

    Found FoundOf(Item e, Where at)
    {
        var name = e.Label;
        var near = e.Label.Length == 0 ? e.Beside : "";
        // A drop-down named by what it shows right now has no name that lasts: the text beside it says which.
        if (e.Type == Uia.Type.ComboBox && name.Length > 0 && name == e.Value)
        {
            name = "";
            near = e.Beside;
        }
        var texty = e.Type is Uia.Type.Edit || e.Type == Uia.Type.Document && (e.HasValue || e.Text) && !e.ValueReadOnly;
        // Only a field can be secret (a box "Remember password" is a box).
        var secret = texty && (e.Secret || _secretIds.Contains(e.RuntimeId)
                               || new[] { e.Label, e.Beside }.Any(n => n.Length > 0 && (_secretNames.Contains(SecretKey(at.Bundle, n)) || Recording.SoundsSecret(n))));
        var role = e.Type == Uia.Type.Edit ? secret ? "secret field" : "text field" : e.Word;
        var rich = e.Type == Uia.Type.Document || e.ClassName.Contains("RichEdit", StringComparison.OrdinalIgnoreCase);
        var t = new Target(role, OutlineText.Cut(name, 160), OutlineText.Cut(e.Path, 160), OutlineText.Cut(near, 160));
        return new Found(e.Ui, e.RuntimeId, e.Type, secret ? "" : e.Value, secret, t, texty, e.ToggleState, e.Toggle, rich);
    }

    /// Not in a window (a menu of the taskbar's): by its own words.
    static Found? Plain(UIA.IUIAutomationElement el)
    {
        try
        {
            var type = el.CurrentControlType;
            var label = (el.CurrentName ?? "").Trim();
            if (label.Length == 0) return null;
            var secret = Uia.Bool(el, Uia.Prop.IsPassword, cached: false) || type == Uia.Type.Edit && Recording.SoundsSecret(label);
            var word = type == Uia.Type.Edit ? secret ? "secret field" : "text field" : Uia.Word(type);
            return new Found(el, IdOf(el), type, "", secret, new Target(word, OutlineText.Cut(label, 160)), type == Uia.Type.Edit, 0, false, false);
        }
        catch { return null; }
    }

    /// The element and what holds it, up to *hops*, each with its runtime id.
    static List<(UIA.IUIAutomationElement El, string Id)> Chain(UIA.IUIAutomationElement raw, int hops)
    {
        var list = new List<(UIA.IUIAutomationElement, string)>();
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = raw;
            for (var i = 0; cur != null && i < hops; i++)
            {
                if (cur.CurrentControlType == Uia.Type.Window && i > 0) break;
                list.Add((cur, IdOf(cur)));
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return list;
    }

    static string IdOf(UIA.IUIAutomationElement el)
    {
        try { return el.GetCurrentPropertyValue(Outline.RuntimeIdProp) is int[] ids ? string.Join(".", ids) : ""; }
        catch { return ""; }
    }

    static bool SameId(string a, string b) => a.Length > 0 && a == b;

    /// Is *raw* the thing the step for *id* was about (the same element, or the same place)?
    static bool SameControl(string id, (double X, double Y, double W, double H)? rect, UIA.IUIAutomationElement raw, Native.POINT? pt)
    {
        if (Chain(raw, 4).Any(c => SameId(c.Id, id))) return true;
        return pt is { } p && rect is { } r && p.X >= r.X && p.X < r.X + r.W && p.Y >= r.Y && p.Y < r.Y + r.H;
    }

    /// The menu, menu bar or menu item *raw* is part of.
    static (UIA.IUIAutomationElement El, int Type)? MenuOf(UIA.IUIAutomationElement raw)
    {
        foreach (var (el, _) in Chain(raw, 3))
        {
            try
            {
                var type = el.CurrentControlType;
                if (type is Uia.Type.MenuItem or Uia.Type.Menu or Uia.Type.MenuBar) return (el, type);
            }
            catch { }
        }
        return null;
    }

    /// An item in a drop-down's list: the drop-down, its id, and the item's words.
    static (UIA.IUIAutomationElement Combo, string ComboId, string Item)? ComboItem(UIA.IUIAutomationElement raw)
    {
        var chain = Chain(raw, 5);
        var item = chain.FirstOrDefault(c => Safe(() => c.El.CurrentControlType) == Uia.Type.ListItem);
        if (item.El == null) return null;
        var combo = chain.SkipWhile(c => c.El != item.El).FirstOrDefault(c => Safe(() => c.El.CurrentControlType) == Uia.Type.ComboBox);
        if (combo.El == null) return null;
        var words = Safe(() => item.El.CurrentName ?? "")?.Trim() ?? "";
        return words.Length == 0 ? null : (combo.El, combo.Id, words);
    }

    static T? Safe<T>(Func<T> f)
    {
        try { return f(); }
        catch { return default; }
    }

    /// The element with the keyboard focus, its app, its kind, whether it is a secret field.
    (UIA.IUIAutomationElement El, int Pid, int Type, bool Secret, string Id)? Focus()
    {
        try
        {
            var el = Uia.Auto.GetFocusedElement();
            if (el == null) return null;
            var pid = Uia.Int(el, Uia.Prop.ProcessId, cached: false);
            var type = el.CurrentControlType;
            var id = IdOf(el);
            var secret = false;
            if (type is Uia.Type.Edit or Uia.Type.Document or Uia.Type.ComboBox || Uia.Bool(el, Uia.Prop.IsPassword, cached: false))
            {
                var names = new List<string> { (el.CurrentName ?? "").Trim() };
                try
                {
                    if (el.GetCurrentPropertyValue(Uia.Prop.LabeledBy) is UIA.IUIAutomationElement by) names.Add((by.CurrentName ?? "").Trim());
                }
                catch { }
                var key = Apps.Of(pid)?.Key ?? "";
                secret = Uia.Bool(el, Uia.Prop.IsPassword, cached: false) || SameIdIn(_secretIds, id)
                         || type != Uia.Type.ComboBox && names.Any(n => n.Length > 0 && (_secretNames.Contains(SecretKey(key, n)) || Recording.SoundsSecret(n)));
            }
            return (el, pid, type, secret, id);
        }
        catch { return null; }
    }

    static bool SameIdIn(HashSet<string> ids, string id) => id.Length > 0 && ids.Contains(id);

    static string SecretKey(string bundle, string name) => bundle + "\n" + name.ToLowerInvariant();

    // ── Reading a field, a drop-down ──

    /// What a field reads now (null when it can't be read, or is a secret field: those are never read).
    static string? ReadText(UIA.IUIAutomationElement el)
    {
        try
        {
            if (Uia.Bool(el, Uia.Prop.IsPassword, cached: false)) return null;
            if (el.GetCurrentPattern(Uia.Pattern.Value) is UIA.IUIAutomationValuePattern v) return Norm(v.CurrentValue ?? "");
            if (el.GetCurrentPattern(Uia.Pattern.Text) is UIA.IUIAutomationTextPattern t) return Norm(t.DocumentRange.GetText(Recording.MaxValue + 1) ?? "");
        }
        catch { }
        return null;
    }

    static string Norm(string s) => s.Replace("\r\n", "\n").Replace('\r', '\n');

    /// What a drop-down shows now.
    static string ReadChoice(UIA.IUIAutomationElement combo)
    {
        try
        {
            if (combo.GetCurrentPattern(Uia.Pattern.Value) is UIA.IUIAutomationValuePattern v && (v.CurrentValue ?? "").Trim() is { Length: > 0 } s) return s;
            if (combo.GetCurrentPattern(Uia.Pattern.Selection) is UIA.IUIAutomationSelectionPattern sel)
                return Uia.Items(sel.GetCurrentSelection()).Select(e => (e.CurrentName ?? "").Trim()).FirstOrDefault(n => n.Length > 0) ?? "";
        }
        catch { }
        return "";
    }

    /// What a drop-down offers (its list's items), when it says — a closed one through the items it keeps
    /// (ItemContainer), without opening it.
    static List<string> OptionsOf(UIA.IUIAutomationElement combo)
    {
        var list = new List<string>();
        void Take(UIA.IUIAutomationElement item)
        {
            var t = (item.CurrentName ?? "").Trim();
            if (t.Length > 0 && !list.Contains(t)) list.Add(t);
        }
        try
        {
            var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.ListItem);
            foreach (var item in Uia.Items(combo.FindAll(UIA.TreeScope.TreeScope_Descendants, cond)))
            {
                Take(item);
                if (list.Count >= 60) return list;
            }
        }
        catch { }
        if (list.Count > 0) return list;
        try
        {
            if (combo.GetCurrentPattern(10019 /* ItemContainer */) is UIA.IUIAutomationItemContainerPattern ic)
            {
                UIA.IUIAutomationElement? cur = null;
                for (var i = 0; i < 60; i++)
                {
                    cur = ic.FindItemByProperty(cur!, 0, null);
                    if (cur == null) break;
                    Take(cur);
                }
            }
        }
        catch { }
        return list;
    }

    [DllImport("user32.dll")]
    static extern IntPtr SendMessageTimeout(IntPtr hwnd, uint msg, IntPtr w, IntPtr l, uint flags, uint timeout, out IntPtr result);

    /// How many characters a secret field holds, where Windows says (a classic edit box): never which.
    static int? LengthOf(UIA.IUIAutomationElement el)
    {
        try
        {
            var h = (IntPtr)Uia.Int(el, Uia.Prop.NativeWindowHandle, cached: false);
            if (h == IntPtr.Zero || !Native.ClassName(h).Contains("edit", StringComparison.OrdinalIgnoreCase)) return null;
            return SendMessageTimeout(h, 0x000E /* WM_GETTEXTLENGTH */, IntPtr.Zero, IntPtr.Zero, 0x2 /* SMTO_ABORTIFHUNG */, 300, out var n) != IntPtr.Zero
                ? (int)n : null;
        }
        catch { return null; }
    }
}
