// The acts. Each tries the gentlest way that works and says which it used (the Mac's ActKinds.swift):
//   1. ask the element through UI Automation (Invoke, Toggle, Value, SelectionItem, ExpandCollapse): no pointer;
//   2. a classic menu's own command (WM_COMMAND), which never moves the window (W0);
//   3. keys or a real click, which need the window in front and are checked before they go.
// Text: the field's own value first (on Windows that is the app's own setter, so the app is told), then typing.

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Captain.Core.Hands;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    static JsonObject Quiet => new() { ["quiet"] = true };

    static Fail SecretFail(string d) => new("secret", $"{d} is a secret field: an agent never types into one. Ask the person to fill it, then go on.");

    // ── press ──

    static readonly Dictionary<string, string> HowWords = new()
    {
        ["press"] = "invoke", ["open"] = "expand", ["expand"] = "expand", ["show menu"] = "expand", ["menu"] = "expand",
        ["close"] = "collapse", ["collapse"] = "collapse", ["toggle"] = "toggle", ["select"] = "select", ["pick"] = "select",
        ["default"] = "default",
    };

    async Task<JsonObject> Press(JsonObject req)
    {
        var times = J.B(req, "double") == true ? 2 : 1;
        // A text read off a picture, a point in a picture: pressed by picture.
        if (J.S(req, "ref") is { } tr && IsSeenRef(tr)) return await PressSeen(tr, times);
        if (req["at"] != null) return await PressAt(req);
        RefTable.Entry e;
        try { (_, e) = TargetElement(req); }
        catch (Fail f) when (f.Code == "not_found" && f.Say.StartsWith("Nothing in") && J.S(req, "find") is { Length: > 0 })
        {
            // The outline has no such thing: a picture of the window may read it.
            if (await PressText(req) is { } byText) return byText;
            throw;
        }
        var t = AppOf(e.Pid);
        var win = e.Window;
        var d = Desc(e);
        if (IsOff(e.Ui)) throw new Fail("off", $"{d} is off (greyed out).");
        string? way = null;
        if (J.S(req, "how")?.ToLowerInvariant() is { } how && how != "press")
        {
            if (!HowWords.TryGetValue(how, out way))
                throw new Fail("bad_request", "how can be: " + string.Join(", ", HowWords.Keys.OrderBy(k => k)) + ".");
            var takes = Takes(e.Ui);
            var need = way switch { "invoke" => "press", "expand" or "collapse" => "open", "toggle" => "toggle", "select" => "select", _ => "default" };
            if (!takes.Contains(need))
                throw new Fail("cant", $"{d} doesn't take “{how}”." + (takes.Count == 0 ? "" : $" It takes: {string.Join(", ", takes)}."));
        }
        await Confirm(t, win, times > 1 ? $"double-click {d}" : $"press {d}", RiskOfPressing(e));
        return await WithEffects(t, win, e, async () =>
        {
            if (times > 1)
            {
                await PointerClick(t, e, win, 2);
                return new Done($"Double-clicked {d} with the pointer.", "pointer");
            }
            var el = e.Ui;
            switch (way)
            {
                case "expand":
                    Pat<UIA.IUIAutomationExpandCollapsePattern>(el, Uia.Pattern.ExpandCollapse)!.Expand();
                    return new Done($"Opened {d}.", "element");
                case "collapse":
                    Pat<UIA.IUIAutomationExpandCollapsePattern>(el, Uia.Pattern.ExpandCollapse)!.Collapse();
                    return new Done($"Closed {d}.", "element");
                case "toggle":
                    Pat<UIA.IUIAutomationTogglePattern>(el, Uia.Pattern.Toggle)!.Toggle();
                    return new Done($"Toggled {d}.", "element");
                case "select":
                    Pat<UIA.IUIAutomationSelectionItemPattern>(el, Uia.Pattern.SelectionItem)!.Select();
                    return new Done($"Selected {d}.", "element");
                case "default":
                    Pat<UIA.IUIAutomationLegacyIAccessiblePattern>(el, Uia.Pattern.LegacyIAccessible)!.DoDefaultAction();
                    return new Done($"Did the default action of {d}.", "element");
            }
            if (Pat<UIA.IUIAutomationInvokePattern>(el, Uia.Pattern.Invoke) is { } inv)
            {
                try
                {
                    inv.Invoke();
                    return new Done($"Pressed {d}.", "element");
                }
                // A press that opens something modal answers late: it was pressed all the same.
                catch (COMException x) when (IsTimeout(x)) { return new Done($"Pressed {d}; the app was slow to answer.", "element"); }
                catch (COMException) { }
            }
            if (e.Type is Uia.Type.ListItem or Uia.Type.TreeItem or Uia.Type.DataItem or Uia.Type.TabItem or Uia.Type.RadioButton
                && Pat<UIA.IUIAutomationSelectionItemPattern>(el, Uia.Pattern.SelectionItem) is { } si)
            {
                si.Select();
                return new Done($"Selected {d}.", "element");
            }
            if (Pat<UIA.IUIAutomationTogglePattern>(el, Uia.Pattern.Toggle) is { } tg)
            {
                tg.Toggle();
                return new Done($"Pressed {d}.", "element");
            }
            if (Pat<UIA.IUIAutomationExpandCollapsePattern>(el, Uia.Pattern.ExpandCollapse) is { } ec)
            {
                var open = ec.CurrentExpandCollapseState != UIA.ExpandCollapseState.ExpandCollapseState_Collapsed;
                if (open) ec.Collapse(); else ec.Expand();
                return new Done(open ? $"Closed {d}." : $"Opened {d}.", "element");
            }
            if (LegacyIsReal(el) && Pat<UIA.IUIAutomationLegacyIAccessiblePattern>(el, Uia.Pattern.LegacyIAccessible) is { } la
                && !string.IsNullOrEmpty(la.CurrentDefaultAction))
            {
                la.DoDefaultAction();
                return new Done($"Pressed {d}.", "element");
            }
            await PointerClick(t, e, win);
            return new Done($"Clicked {d} with the pointer (it takes no press).", "pointer");
        });
    }

    /// The ways an element takes, in the agent's words.
    static List<string> Takes(UIA.IUIAutomationElement el)
    {
        var list = new List<string>();
        if (Uia.Bool(el, Uia.Prop.IsInvokeAvailable, cached: false)) list.Add("press");
        if (Uia.Bool(el, Uia.Prop.IsExpandCollapseAvailable, cached: false)) list.Add("open");
        if (Uia.Bool(el, Uia.Prop.IsToggleAvailable, cached: false)) list.Add("toggle");
        if (Uia.Bool(el, Uia.Prop.IsSelectionItemAvailable, cached: false)) list.Add("select");
        if (LegacyIsReal(el) && Uia.Str(el, Uia.Prop.LegacyDefaultAction, cached: false).Length > 0) list.Add("default");
        return list;
    }

    /// A default action that is the control's own (Win32, MSAA). WPF and XAML have none of their own: Windows makes
    /// one up from their patterns, and with none of those it says “done” and does nothing.
    static bool LegacyIsReal(UIA.IUIAutomationElement el)
    {
        try { return el.CurrentFrameworkId is not ("WPF" or "XAML" or "DirectUI"); }
        catch { return true; }
    }

    /// The last step: a real click. Needs the window in front; what is at the point is checked before, the pointer and
    /// the front are put back after.
    async Task PointerClick(RunningApp t, RefTable.Entry e, IntPtr win, int times = 1)
    {
        var d = Desc(e);
        if (!AllowPointer) throw new Fail("needs_pointer", $"{d} takes no press: only a click with the pointer works it, and the pointer isn't allowed here.");
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win))
            throw new Fail("needs_window", $"Only a click reaches {d}, and its window isn't on screen: show the window first.");
        if (Pat<UIA.IUIAutomationScrollItemPattern>(e.Ui, Uia.Pattern.ScrollItem) is { } sip)
        {
            try { sip.ScrollIntoView(); await Task.Delay(150); } catch { }
        }
        if (Uia.Rect(e.Ui, cached: false) is not { } r || r.W <= 2 || r.H <= 2) throw new Fail("cant", $"{d} has no place on screen to click.");
        var pt = new Native.POINT { X = (int)(r.X + r.W / 2), Y = (int)(r.Y + r.H / 2) };
        await ClickAt(t, win, pt, d, times, hit => IsSame(hit, e.Ui));
    }

    /// Is *hit* the target, or something inside it?
    static bool IsSame(UIA.IUIAutomationElement hit, UIA.IUIAutomationElement target)
    {
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = hit;
            for (var hops = 0; cur != null && hops < 12; hops++)
            {
                if (Uia.Auto.CompareElements(cur, target) != 0) return true;
                cur = walker.GetParentElement(cur);
            }
            // Some toolkits hand back a twin of the element: the same kind in the same box.
            if (Uia.Rect(hit, cached: false) is { } a && Uia.Rect(target, cached: false) is { } b && hit.CurrentControlType == target.CurrentControlType)
                return Math.Abs(a.X - b.X) < 2 && Math.Abs(a.Y - b.Y) < 2 && Math.Abs(a.W - b.W) < 2 && Math.Abs(a.H - b.H) < 2;
        }
        catch { }
        return false;
    }

    /// A real click at a point of the screen, in *t*'s window *win*. *isTarget* says whether the thing found at that
    /// point, once the window is in front, is what was meant. *doing*: something else done with the pointer there
    /// instead of the click (the wheel, a pinch); *verb* is the word for it in what is said.
    async Task ClickAt(RunningApp t, IntPtr win, Native.POINT pt, string d, int times, Func<UIA.IUIAutomationElement, bool> isTarget,
        string verb = "clicked", Func<Native.POINT, Task>? doing = null)
    {
        var notDone = doing == null ? $"{d} wasn't clicked" : $"nothing was {verb}";
        if (!await WaitForThePerson())
            throw new Fail("interrupted", $"The person is typing or holding a mouse button, so the pointer wasn't taken and {notDone}. Try once more when they are not using it.");
        var was = Native.GetForegroundWindow();
        var wasFront = InFront(win);
        if (!wasFront)
        {
            Native.TakeFront(win);
            await Poll(1.5, () => InFront(win));
        }
        if (!InFront(win)) throw new Fail("needs_front", $"{(doing == null ? "A click reaches" : "The pointer works")} only the window in front, and “{Title(win)}” couldn't be brought there, so {notDone}.");
        await Task.Delay(150);
        async Task Back()
        {
            // The window goes back where it was, unless the person wants agents' windows in front.
            if (wasFront || Gate.Store.Front || was == IntPtr.Zero || !Native.IsWindow(was)) return;
            await Task.Delay(150);
            Native.TakeFront(was);
        }
        string? InWay()
        {
            var top = Native.Root(Native.WindowFromPoint(pt));
            if (top != IntPtr.Zero && top != KeyWindow(win) && top != win && Apps.PidOf(top) != Apps.OwnPid)
            {
                var title = Title(top);
                return title.Length > 0 ? $"the window “{title}”" : "another window";
            }
            try
            {
                var hit = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = pt.X, y = pt.Y });
                if (hit != null && !isTarget(hit)) return DescLive(hit);
            }
            catch { }
            return null;
        }
        Fail Covered(string what) => new("covered",
            $"{char.ToUpperInvariant(what[0])}{what[1..]} is over {d}, so nothing was {verb}. {(doing == null ? "Pressing it again" : "Doing it again")} would end the same: move that out of the way, or do it with keys or the menu.");
        if (InWay() is { } first)
        {
            await Back();
            throw Covered(first);
        }
        // The pointer is seen travelling there as this agent's, not jumping.
        if (Travel != null) await Travel(pt, Gate.Who, () => !Gate.Store.IsStopped(Gate.Agent) && !Gate.Paused);
        // A moment has passed: the person may have stopped the agent or taken the window.
        try { Gate.General(); }
        catch (Fail) { PointerDone?.Invoke(); await Back(); throw; }
        if (Gate.Paused)
        {
            PointerDone?.Invoke();
            await Back();
            throw new Fail("paused", $"The person is using that window themself, so {Gate.Who} is paused. Nothing was {verb}.");
        }
        if (!InFront(win) || InWay() is { } now)
        {
            PointerDone?.Invoke();
            await Back();
            throw InFront(win) ? Covered(InWay() ?? "something") : new Fail("interrupted", $"“{Title(win)}” left the front on the way, so {notDone}.");
        }
        // A key held by hand would go with the click or the wheel and make it another thing (Shift+click, Ctrl+wheel).
        if (Input.ModsHeld())
        {
            PointerDone?.Invoke();
            await Back();
            throw new Fail("interrupted", $"The person is holding a key (Ctrl, Alt, Shift or the Windows key), and with it held that would do another thing, so nothing was {verb}. Try once more when they are not using the keyboard.");
        }
        Native.GetCursorPos(out var theirs);
        InputWatch.OwnClick(true);
        try
        {
            Native.SetCursorPos(pt.X, pt.Y);
            if (doing != null)
            {
                // The window has to see the pointer come before the wheel or a pinch: a move, as a mouse makes it.
                Input.MoveTo(pt.X, pt.Y);
                await Task.Delay(60);
                await doing(pt);
            }
            else Input.Click(times);
            await Task.Delay(60);
        }
        finally
        {
            InputWatch.OwnClick(false);
            Native.SetCursorPos(theirs.X, theirs.Y);
        }
        PointerDone?.Invoke();
        await Back();
    }

    // ── tick ──

    async Task<JsonObject> Tick(JsonObject req)
    {
        var (_, e) = TargetElement(req);
        var t = AppOf(e.Pid);
        var d = Desc(e);
        var radio = e.Type == Uia.Type.RadioButton;
        if (!radio && Pat<UIA.IUIAutomationTogglePattern>(e.Ui, Uia.Pattern.Toggle) == null) throw new Fail("cant", $"{d} isn't something to tick.");
        if (IsOff(e.Ui)) throw new Fail("off", $"{d} is off (greyed out).");
        var want = J.B(req, "on") ?? true;
        bool IsOn() => StateOf(e.Ui) == 1;
        if (IsOn() == want) return new JsonObject { ["say"] = $"{d} is already {(want ? "on" : "not on")}.", ["way"] = "none" };
        if (radio && !want) throw new Fail("cant", $"{d} is a radio button: it goes off when another one of its group is chosen.");
        var win = e.Window;
        await Confirm(t, win, $"turn {d} {(want ? "on" : "off")}", Risk.Hit(e.Label) is { } w ? $"it says “{w}”" : null);
        return await WithEffects(t, win, e, async () =>
        {
            if (radio) Pat<UIA.IUIAutomationSelectionItemPattern>(e.Ui, Uia.Pattern.SelectionItem)?.Select();
            else
            {
                var tg = Pat<UIA.IUIAutomationTogglePattern>(e.Ui, Uia.Pattern.Toggle)!;
                tg.Toggle();
                // A box with three states goes through the middle one.
                if (!await Poll(0.4, () => IsOn() == want) && StateOf(e.Ui) == 2) tg.Toggle();
            }
            if (!await Poll(1.2, () => IsOn() == want))
                throw new Fail("no_effect", $"Pressed {d}, but it still reads {(want ? "not on" : "on")}.");
            return new Done($"{d} is {(want ? "on" : "not on")} now.", "element", Extra: Quiet);
        }, quiet: 0.06, most: 0.3, reportValue: false);
    }

    // ── text ──

    static string Lines(string s) => s.Replace("\r\n", "\n").Replace('\r', '\n');

    /// Make *el* the focus of its window (in front already), and say whether it took it.
    static async Task<bool> FocusOn(UIA.IUIAutomationElement el)
    {
        try { el.SetFocus(); } catch { }
        return await Poll(0.4, () =>
        {
            try
            {
                var f = Uia.Auto.GetFocusedElement();
                return f != null && IsSame(f, el);
            }
            catch { return false; }
        });
    }

    /// What has the focus in *t*, when it is in front.
    static UIA.IUIAutomationElement? FocusedIn(RunningApp t)
    {
        try
        {
            var f = Uia.Auto.GetFocusedElement();
            return f != null && f.CurrentProcessId == t.Pid ? f : null;
        }
        catch { return null; }
    }

    /// Typing that goes on only while *win* stays in front and the person lets it. The count of characters sent.
    async Task<int> TypeInto(IntPtr win, string text)
    {
        Input.NoteOwn();
        return await Input.TypePaced(text, () => Dropped?.Invoke() != true && !Gate.Paused && !Gate.Store.IsStopped(Gate.Agent) && InFront(win));
    }

    Fail StoppedTyping(int sent, int total, IntPtr win)
    {
        Gate.General();
        if (Dropped?.Invoke() == true) return new Fail("dropped", DroppedSay);
        if (!InFront(win))
            return new Fail("focus_moved", $"Typing stopped after {sent} of {total} characters: “{Title(win)}” is no longer in front, and keys go only to the window in front.");
        return new Fail("paused", $"Typing stopped after {sent} of {total} characters: the person is using that window themself.");
    }

    static readonly KeyCombo SelectAll = KeyCombo.Parse("ctrl+a", out _)!;
    static readonly KeyCombo ToEnd = KeyCombo.Parse("ctrl+end", out _)!;
    static readonly KeyCombo Del = KeyCombo.Parse("delete", out _)!;

    async Task<JsonObject> SetText(JsonObject req)
    {
        var text = J.S(req, "text") ?? throw new Fail("bad_request", "set_text needs text.");
        var mode = J.S(req, "mode") ?? "replace";
        if (mode is not ("replace" or "append" or "insert")) throw new Fail("bad_request", "mode can be replace (the default), append or insert (at the caret).");
        var (_, e) = TargetElement(req);
        var d = Desc(e);
        if (e.Secret || PasswordNow(e.Ui)) throw SecretFail(d);
        if (!Texty(e.Type) && !e.Texty) throw new Fail("cant", $"{d} isn't a text field.");
        if (IsOff(e.Ui)) throw new Fail("off", $"{d} is off (greyed out).");
        var t = AppOf(e.Pid);
        var win = e.Window;
        return await WithEffects(t, win, e, async () =>
        {
            var el = e.Ui;
            var before = ValueOf(el);
            var want = mode == "replace" ? text : mode == "append" ? before + text : null;
            bool Reached()
            {
                var now = Lines(ValueOf(el));
                return want != null ? now == Lines(want) : now != Lines(before) && now.Contains(Lines(text));
            }
            var wrote = text.Length == 0 ? $"Cleared {d}." : $"Wrote {text.Length} characters into {d}.";
            if (want != null && Lines(before) == Lines(want)) return new Done($"{d} already reads that.", "none", Extra: Quiet);
            var tried = new List<string>();

            // 1. Its own value: on Windows that is the control's own setter, so the app is told.
            if (want != null && Pat<UIA.IUIAutomationValuePattern>(el, Uia.Pattern.Value) is { } vp)
            {
                var readOnly = true;
                try { readOnly = vp.CurrentIsReadOnly != 0; } catch { }
                if (!readOnly)
                {
                    try { vp.SetValue(want); } catch (COMException) { }
                    if (await Poll(0.4, Reached)) return new Done(wrote, "element", Extra: Quiet);
                    tried.Add("setting its value");
                }
            }

            // 2. Typing, with the window in front: a line break typed is an Enter pressed.
            if (text.Contains('\n')) await Confirm(t, win, $"type text with a line break into {d}", EnterRisk(t, win, el), Use.Keys);
            await NeedFront(t, win, "Typing");
            if (!await FocusOn(el)) throw new Fail("no_focus", $"{d} didn't take the focus, so nothing was typed." + (tried.Count > 0 ? $" (Tried first: {string.Join(", ", tried)}.)" : ""));
            if (mode == "replace")
            {
                Input.Press(SelectAll);
                await Task.Delay(50);
                if (text.Length == 0) Input.Press(Del);
            }
            else if (mode == "append")
            {
                Input.Press(ToEnd);
                await Task.Delay(50);
            }
            var sent = await TypeInto(KeyWindow(win), text);
            if (sent < text.Length) throw StoppedTyping(sent, text.Length, KeyWindow(win));
            if (await Poll(0.8, Reached)) return new Done(wrote, "typing", Extra: Quiet);
            tried.Add($"typing into {t.Name}");
            throw new Fail("no_effect", $"Couldn't put text into {d}: tried {string.Join(", ", tried)}.");
        }, quiet: 0.06, most: 0.3, reportValue: false);
    }

    /// Typing into whatever has the focus in the app's window (or into *ref* / *find*, focused first).
    async Task<JsonObject> TypeText(JsonObject req)
    {
        var text = J.S(req, "text");
        if (string.IsNullOrEmpty(text)) throw new Fail("bad_request", "type needs text.");
        var tab = text.IndexOf('\t');
        if (tab >= 0 && text[tab..].IndexOfAny(new[] { '\n', '\r' }) >= 0)
            throw new Fail("bad_request", "A Tab and then an Enter in one text can't be judged in advance (the Tab moves the focus): send them as two steps.");
        RunningApp t;
        IntPtr win;
        RefTable.Entry? entry = null;
        if (req["ref"] != null || req["find"] != null)
        {
            entry = TargetElement(req).Entry;
            t = AppOf(entry.Pid);
            win = entry.Window;
            if (entry.Secret || PasswordNow(entry.Ui)) throw SecretFail(Desc(entry));
        }
        else
        {
            t = TargetApp(req);
            win = Window(t, req);
        }
        Enter(t, win, Use.Keys);
        await NeedFront(t, win, "Typing");
        if (entry != null)
        {
            bool had;
            try { had = Uia.Auto.GetFocusedElement() is { } f0 && IsSame(f0, entry.Ui); } catch { had = false; }
            if (!await FocusOn(entry.Ui)) throw new Fail("no_focus", $"{Desc(entry)} didn't take the focus, so nothing was typed.");
            // A field named that didn't have the focus: the text goes at its end, as after a click past its text.
            if (!had && (Texty(entry.Type) || entry.Texty)) Input.Press(ToEnd);
        }
        var focused = FocusedIn(t) ?? throw new Fail("no_focus", $"Nothing in {t.Name} has the focus, so there is nowhere to type. Press or focus a field first.");
        var keyWin = KeyWindow(win);
        // No field was named and a dialog with no field has the focus: keys there could only press its buttons.
        if (entry == null && NowhereToType(focused, keyWin) != null)
        {
            await Task.Delay(250);
            focused = FocusedIn(t) ?? focused;
            keyWin = KeyWindow(win);
            if (NowhereToType(focused, keyWin) is { } nowhere) throw new Fail("no_place", nowhere);
        }
        var d = DescLive(focused);
        if (PasswordNow(focused)) throw SecretFail(d);
        if (text.Contains('\n') || text.Contains('\r')) await Confirm(t, win, $"type text that presses Enter in {d}", EnterRisk(t, win, focused), Use.Keys);
        var into = entry ?? new RefTable.Entry(focused, t.Pid, TypeNow(focused), d, "", "", false, false, keyWin, RuntimeIdOf(focused), Texty(TypeNow(focused)));
        return await WithEffects(t, win, into, async () =>
        {
            var before = ValueOf(focused);
            _typedIn[t.Pid] = keyWin;
            var sent = await TypeInto(keyWin, text);
            if (sent < text.Length) throw StoppedTyping(sent, text.Length, keyWin);
            var changed = await Poll(0.5, () => ValueOf(focused) != before);
            return new Done($"Typed {text.Length} characters into {d}." + (changed ? "" : " Its text didn't change, as far as the app shows."),
                "typing", Unsure: !changed, Extra: Quiet);
        }, reportValue: false, use: Use.Keys);
    }

    // ── keys ──

    /// The longest keys are held in one step (seconds), and the most keys held together.
    public const double MaxHold = 10;
    public const int MaxHeld = 4;

    async Task<JsonObject> Keys(JsonObject req)
    {
        var list = new List<string>();
        if (J.S(req, "keys") is { } s) list = s.Split(' ', StringSplitOptions.RemoveEmptyEntries).ToList();
        else if (req["keys"] is JsonArray a) list = a.Select(x => x?.GetValue<string>() ?? "").Where(x => x.Length > 0).ToList();
        if (list.Count == 0 || list.Count > 30)
            throw new Fail("bad_request", "keys needs one to 30 keys: \"ctrl+s\", or [\"down\", \"down\", \"enter\"].");
        var combos = new List<KeyCombo>();
        foreach (var k in list)
        {
            var c = KeyCombo.Parse(k, out var why) ?? throw new Fail("bad_request", (why.Length > 0 ? why : $"“{k}” isn't a key") + ". Like: ctrl+shift+s, enter, tab, esc, down, pagedown, a.");
            if (c.Mods.HasFlag(Mods.Win))
                throw new Fail("never", "The Windows key is never pressed by an agent: what it opens (Start, Run, the system's own menus) is the PC's, not the app's.");
            if (c.Mods.HasFlag(Mods.Alt) && c.Key is "tab" or "esc" || c.Mods.HasFlag(Mods.Ctrl) && c.Key == "esc" && !c.Mods.HasFlag(Mods.Shift))
                throw new Fail("cant", $"{c.Words} switches to another window or app, and keys go only to the app being worked. Name the app or window (app, window) instead.");
            combos.Add(c);
        }
        var t = TargetApp(req);
        var win = Window(t, req);
        Enter(t, win, Use.Keys);
        // In a browser a shortcut goes on its own: what the keys after it would land on has to be checked first.
        if (combos.SkipLast(1).Any(c => c.Shortcut) && Apps.IsBrowser(t.Exe))
            throw new Fail("bad_request", "In a browser a shortcut goes on its own: where the keys after it would land has to be checked first.");
        // What Enter or Space would press is read before any key goes out. After a key that moves the focus or opens
        // something (a shortcut, Tab, an arrow, Esc) it can't be read in advance.
        var moved = false;
        foreach (var c in combos)
        {
            var presses = (c.IsReturn || c.Key == "space") && !c.Shortcut;
            if (presses && moved) throw new Fail("bad_request", "Enter or Space after a shortcut, Tab or an arrow goes in its own step: what it would press has to be read first.");
            if (!c.Printable && !presses) moved = true;
        }
        double? hold = null;
        if (req["hold"] is JsonValue)
        {
            var h = J.D(req, "hold");
            if (h is not > 0 || h > MaxHold) throw new Fail("bad_request", $"hold is how many seconds the keys stay down, up to {MaxHold:0}. For longer, hold again.");
            if (combos.Count > MaxHeld) throw new Fail("bad_request", $"With hold the keys go down together: at most {MaxHeld} of them. Keys one after another go without hold.");
            hold = h;
        }
        await NeedFront(t, win, "Keys");
        var keyWin = KeyWindow(win);
        var focused = FocusedIn(t);
        if (focused != null && combos.Any(c => c.Printable) && PasswordNow(focused)) throw SecretFail(DescLive(focused));
        var sent = string.Join(" ", combos.Select(c => c.Words));
        await Confirm(t, win, $"send {(combos.Any(c => c.Printable) ? "keys" : sent)}", RiskOfKeys(combos, t, win, focused), Use.Keys);
        var typed = combos.Count(c => c.Printable);
        var fromCmd = combos.Any(c => c.FromCmd) ? " (cmd is ctrl on Windows.)" : "";
        var log = typed == 0 ? $"Sent {sent} to {t.Name}." : $"Sent {combos.Count} keys to {t.Name}.";
        return await WithEffects(t, win, null, async () =>
        {
            _typedIn[t.Pid] = keyWin;
            Input.NoteOwn();
            if (hold is double seconds)
            {
                var down = new List<KeyCombo>();
                try
                {
                    foreach (var c in combos)
                    {
                        Input.Hold(c, true);
                        down.Add(c);
                        await Task.Delay(20);
                    }
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    while (clock.Elapsed.TotalSeconds < seconds)
                    {
                        if (Dropped?.Invoke() == true || Gate.Paused || Gate.Store.IsStopped(Gate.Agent) || !InFront(keyWin))
                        {
                            foreach (var c in Enumerable.Reverse(down)) Input.Hold(c, false);
                            down.Clear();
                            throw StoppedTyping(0, 1, keyWin) is var f && f.Code == "paused"
                                ? new Fail("paused", string.Format(CultureInfo.InvariantCulture, "The keys were let go after {0:0.0} s: the person is using that window themself.", clock.Elapsed.TotalSeconds))
                                : f;
                        }
                        await Task.Delay(40);
                    }
                    var held = clock.Elapsed.TotalSeconds.ToString("0.0", CultureInfo.InvariantCulture);
                    return new Done($"Held {string.Join(" + ", combos.Select(c => c.Words))} down for {held} s in {t.Name}.{fromCmd}", "keys",
                        Log: typed == 0 ? $"Held {sent} down for {held} s in {t.Name}." : $"Held {combos.Count} keys down for {held} s in {t.Name}.");
                }
                finally
                {
                    foreach (var c in Enumerable.Reverse(down)) Input.Hold(c, false);
                }
            }
            for (var i = 0; i < combos.Count; i++)
            {
                if (Dropped?.Invoke() == true || Gate.Paused || Gate.Store.IsStopped(Gate.Agent) || !InFront(keyWin))
                {
                    var f = StoppedTyping(i, combos.Count, keyWin);
                    throw new Fail(f.Code, f.Say.Replace("Typing stopped", "The keys stopped").Replace("characters", "keys"));
                }
                if (!Input.Press(combos[i])) throw new Fail("cant", $"“{combos[i].Words}” has no key on this keyboard.");
                await Task.Delay(30);
            }
            return new Done($"Sent {sent} to {t.Name}.{fromCmd}", "keys", Log: log);
        }, use: Use.Keys);
    }

    // ── menu ──

    static List<string> MenuPath(JsonObject req)
    {
        if (req["path"] is JsonArray a) return a.Select(x => x?.GetValue<string>()?.Trim() ?? "").Where(x => x.Length > 0).ToList();
        if (J.S(req, "path") is { } s) return s.Replace('›', '>').Split('>').Select(x => x.Trim()).Where(x => x.Length > 0).ToList();
        return new List<string>();
    }

    /// A command by its place in the window's menu bar: "File > Save As…".
    async Task<JsonObject> Menu(JsonObject req)
    {
        var t = TargetApp(req);
        var win = Window(t, req);
        var parts = MenuPath(req);
        Enter(t, win, Use.Read);
        var bar = Native.GetMenu(win);
        if (bar != IntPtr.Zero && Native.GetMenuItemCount(bar) > 0) return await ClassicMenu(t, win, bar, parts);
        return await UiaMenu(t, win, parts);
    }

    static string Listing(IEnumerable<(string Title, string Keys, bool Off)> items) =>
        string.Join(", ", items.Where(i => i.Title.Length > 0).Take(60).Select(i => i.Title + (i.Keys.Length > 0 ? $" ({i.Keys})" : "") + (i.Off ? " [off]" : "")));

    /// A classic Win32 menu: read without opening it, and its command sent as the menu would send it (WM_COMMAND).
    async Task<JsonObject> ClassicMenu(RunningApp t, IntPtr win, IntPtr bar, List<string> parts)
    {
        IEnumerable<(string, string, bool)> Level(IntPtr menu)
        {
            var n = Native.GetMenuItemCount(menu);
            for (var i = 0; i < n; i++)
            {
                var (title, keys) = MenuText(menu, i);
                yield return (title, keys, MenuItemOff(menu, i));
            }
        }
        var level = bar;
        var walked = new List<string>();
        var pos = -1;
        IntPtr parent = IntPtr.Zero;
        foreach (var name in parts)
        {
            if (level == IntPtr.Zero) break;
            var want = OutlineText.Norm(name);
            var n = Native.GetMenuItemCount(level);
            var found = -1;
            for (var i = 0; i < n && found < 0; i++)
            {
                if (OutlineText.Norm(MenuText(level, i).Title) == want) found = i;
            }
            if (found < 0)
            {
                var at = walked.Count == 0 ? $"{t.Name}'s menu bar" : $"“{string.Join(" › ", walked)}”";
                throw new Fail("not_found", $"{at} has no “{name}”. It has: {Listing(Level(level))}.");
            }
            walked.Add(MenuText(level, found).Title);
            parent = level;
            pos = found;
            level = Native.GetSubMenu(level, found);
        }
        // A menu, not a command: say what's in it.
        if (pos < 0 || level != IntPtr.Zero)
        {
            var at = walked.Count == 0 ? $"{t.Name}'s menus" : $"“{string.Join(" › ", walked)}” has";
            return new JsonObject { ["say"] = $"{at}: {Listing(Level(level == IntPtr.Zero ? bar : level))}.", ["way"] = "none" };
        }
        var path = string.Join(" › ", walked);
        if (MenuItemOff(parent, pos)) throw new Fail("off", $"“{path}” is off (greyed out) right now.");
        var id = Native.GetMenuItemID(parent, pos);
        await Confirm(t, win, $"choose “{path}” from the menu", Risk.Hit(walked[^1]) is { } w ? $"the command says “{w}”" : null);
        return await WithEffects(t, win, null, () =>
        {
            if (!Native.PostMessage(win, 0x0111 /* WM_COMMAND */, (IntPtr)(id & 0xFFFF), IntPtr.Zero))
                throw new Fail("no_effect", $"{t.Name} refused “{path}”.");
            return Task.FromResult(new Done($"Chose “{path}” from {t.Name}'s menu.", "menu"));
        });
    }

    static List<UIA.IUIAutomationElement> MenuItemsUnder(UIA.IUIAutomationElement el, UIA.TreeScope scope = UIA.TreeScope.TreeScope_Children)
    {
        try
        {
            var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem);
            return Uia.Items(el.FindAll(scope, cond)).ToList();
        }
        catch { return new(); }
    }

    /// The items of an open menu: inside the item, or in a menu window of the app's that opened for it.
    static List<UIA.IUIAutomationElement> OpenedItems(UIA.IUIAutomationElement item, int pid)
    {
        var inside = MenuItemsUnder(item);
        if (inside.Count > 0) return inside;
        foreach (var h in Native.TopWindows((uint)pid))
        {
            if (Native.ClassName(h) is not ("#32768" or "Popup") && !Native.ClassName(h).Contains("Popup", StringComparison.OrdinalIgnoreCase)) continue;
            try
            {
                var menu = Uia.FromHandle(h);
                var items = MenuItemsUnder(menu);
                if (items.Count == 0) items = MenuItemsUnder(menu, UIA.TreeScope.TreeScope_Descendants);
                if (items.Count > 0) return items;
            }
            catch { }
        }
        return new();
    }

    static (string Title, string Keys, bool Off) ItemWords(UIA.IUIAutomationElement el)
    {
        try
        {
            var keys = Uia.Str(el, Outline.AcceleratorKeyProp, cached: false);
            if (keys.Length == 0) keys = ShortcutText(el);
            return ((el.CurrentName ?? "").Trim(), keys, el.GetCurrentPropertyValue(Uia.Prop.IsEnabled) is bool b && !b);
        }
        catch { return ("", "", false); }
    }

    /// A menu item's shortcut as it is written beside it, when the item doesn't say it otherwise (WPF keeps it in a
    /// text of its own: “Ctrl+Shift+D”).
    static string ShortcutText(UIA.IUIAutomationElement el)
    {
        try
        {
            var walker = Uia.Auto.RawViewWalker;
            var c = walker.GetFirstChildElement(el);
            for (var i = 0; c != null && i < 6; i++, c = walker.GetNextSiblingElement(c))
            {
                if (c.CurrentControlType != Uia.Type.Text) continue;
                var s = (c.CurrentName ?? "").Trim();
                var looks = s.Contains('+') && !s.EndsWith("+") || System.Text.RegularExpressions.Regex.IsMatch(s, @"^F\d{1,2}$");
                if (s.Length is > 1 and < 30 && looks && KeyCombo.Parse(s, out _) is { Key.Length: > 0 }) return s;
            }
        }
        catch { }
        return "";
    }

    /// The window's own menu bar as UI Automation shows it: never the system menu in its title bar.
    static UIA.IUIAutomationElement? AppMenu(IntPtr win)
    {
        try
        {
            var root = Uia.FromHandle(win);
            var cond = Uia.Auto.CreateOrCondition(
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuBar),
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.Menu));
            var walker = Uia.Auto.ControlViewWalker;
            foreach (var el in Uia.Items(root.FindAll(UIA.TreeScope.TreeScope_Descendants, cond)))
            {
                var inTitle = false;
                var up = walker.GetParentElement(el);
                for (var i = 0; up != null && i < 4; i++, up = walker.GetParentElement(up))
                {
                    if (up.CurrentControlType == Uia.Type.TitleBar) { inTitle = true; break; }
                    if (Uia.Auto.CompareElements(up, root) != 0) break;
                }
                if (!inTitle && MenuItemsUnder(el).Count > 0) return el;
            }
        }
        catch { }
        return null;
    }

    static readonly Dictionary<IntPtr, (DateTime At, Dictionary<string, string> Keys)> ShortcutCache = new();

    /// What each shortcut of a UI Automation menu stands for ("ctrl+shift+d" → "Delete Everything"). Its items are
    /// there only while their menu is open (WPF, WinForms), so each menu opens for a moment and closes again, once
    /// for a window every ten minutes; the keyboard focus goes back where it was.
    public static Dictionary<string, string> UiaShortcuts(IntPtr win)
    {
        lock (ShortcutCache)
            if (ShortcutCache.TryGetValue(win, out var have) && (DateTime.Now - have.At).TotalMinutes < 10) return have.Keys;
        var map = new Dictionary<string, string>();
        var bar = AppMenu(win);
        var pid = Apps.PidOf(win);
        if (bar != null)
        {
            UIA.IUIAutomationElement? focus = null;
            try { focus = Uia.Auto.GetFocusedElement(); } catch { }
            void Add(UIA.IUIAutomationElement item)
            {
                var (title, keys, _) = ItemWords(item);
                if (title.Length > 0 && keys.Length > 0 && KeyCombo.Parse(keys, out _) is { } k && !map.ContainsKey(k.Words)) map[k.Words] = title;
            }
            foreach (var top in MenuItemsUnder(bar).Take(12))
            {
                Add(top);
                if (Pat<UIA.IUIAutomationExpandCollapsePattern>(top, Uia.Pattern.ExpandCollapse) is not { } ec) continue;
                try
                {
                    if (ec.CurrentExpandCollapseState == UIA.ExpandCollapseState.ExpandCollapseState_LeafNode) continue;
                    ec.Expand();
                    List<UIA.IUIAutomationElement> items = new();
                    for (var i = 0; i < 20 && items.Count == 0; i++)
                    {
                        Thread.Sleep(25);
                        items = OpenedItems(top, pid);
                    }
                    foreach (var it in items.Take(80)) Add(it);
                }
                catch { }
                finally
                {
                    try { ec.Collapse(); } catch { }
                }
            }
            try { focus?.SetFocus(); } catch { }
        }
        lock (ShortcutCache) ShortcutCache[win] = (DateTime.Now, map);
        return map;
    }

    /// A menu bar that UI Automation shows (WPF, WinUI, and Win32 apps that draw their own): its menus open as the
    /// path is walked, and close again when nothing is chosen.
    async Task<JsonObject> UiaMenu(RunningApp t, IntPtr win, List<string> parts)
    {
        var barEl = AppMenu(win);
        if (barEl == null) throw new Fail("cant", $"{t.Name}'s window “{Title(win)}” has no menu bar.");
        var level = MenuItemsUnder(barEl);
        if (level.Count == 0) level = MenuItemsUnder(barEl, UIA.TreeScope.TreeScope_Descendants);
        var opened = new List<UIA.IUIAutomationExpandCollapsePattern>();
        void CloseAll()
        {
            foreach (var ec in Enumerable.Reverse(opened))
            {
                try { ec.Collapse(); } catch { }
            }
            opened.Clear();
        }
        var walked = new List<string>();
        UIA.IUIAutomationElement? item = null;
        try
        {
            for (var i = 0; i < parts.Count; i++)
            {
                var want = OutlineText.Norm(parts[i]);
                var m = level.FirstOrDefault(x => OutlineText.Norm(ItemWords(x).Title) == want);
                if (m == null)
                {
                    var at = walked.Count == 0 ? $"{t.Name}'s menu bar" : $"“{string.Join(" › ", walked)}”";
                    throw new Fail("not_found", $"{at} has no “{parts[i]}”. It has: {Listing(level.Select(ItemWords))}.");
                }
                item = m;
                walked.Add(ItemWords(m).Title);
                level = new List<UIA.IUIAutomationElement>();
                if (Pat<UIA.IUIAutomationExpandCollapsePattern>(m, Uia.Pattern.ExpandCollapse) is { } ec
                    && ec.CurrentExpandCollapseState != UIA.ExpandCollapseState.ExpandCollapseState_LeafNode)
                {
                    if (i == parts.Count - 1 && Pat<UIA.IUIAutomationInvokePattern>(m, Uia.Pattern.Invoke) != null && MenuItemsUnder(m).Count == 0)
                        break;   // a command that says it could open: it is chosen, not opened
                    Enter(t, win, Use.Act);
                    ec.Expand();
                    opened.Add(ec);
                    var mm = m;
                    await Poll(0.8, () => OpenedItems(mm, t.Pid).Count > 0);
                    level = OpenedItems(m, t.Pid);
                }
            }
            // A menu, not a command: say what's in it.
            if (item == null || level.Count > 0)
            {
                var at = walked.Count == 0 ? $"{t.Name}'s menus" : $"“{string.Join(" › ", walked)}” has";
                var said = $"{at}: {Listing((item == null ? MenuItemsUnder(barEl) : level).Select(ItemWords))}.";
                CloseAll();
                return new JsonObject { ["say"] = said, ["way"] = "none" };
            }
        }
        catch
        {
            CloseAll();
            throw;
        }
        var path = string.Join(" › ", walked);
        var command = item!;
        if (ItemWords(command).Off)
        {
            CloseAll();
            throw new Fail("off", $"“{path}” is off (greyed out) right now.");
        }
        try { await Confirm(t, win, $"choose “{path}” from the menu", Risk.Hit(walked[^1]) is { } w ? $"the command says “{w}”" : null); }
        catch
        {
            CloseAll();
            throw;
        }
        return await WithEffects(t, win, null, () =>
        {
            try
            {
                if (Pat<UIA.IUIAutomationInvokePattern>(command, Uia.Pattern.Invoke) is { } inv) inv.Invoke();
                else if (Pat<UIA.IUIAutomationTogglePattern>(command, Uia.Pattern.Toggle) is { } tg) tg.Toggle();
                else throw new Fail("no_effect", $"{t.Name} refused “{path}”.");
            }
            catch (COMException x) when (IsTimeout(x)) { }
            catch (COMException)
            {
                CloseAll();
                throw new Fail("no_effect", $"{t.Name} refused “{path}”.");
            }
            opened.Clear();
            return Task.FromResult(new Done($"Chose “{path}” from {t.Name}'s menu.", "menu"));
        });
    }

    // ── select ──

    /// What a drop-down shows now.
    static string Shows(UIA.IUIAutomationElement el)
    {
        if (Pat<UIA.IUIAutomationValuePattern>(el, Uia.Pattern.Value) is { } vp)
        {
            try { if (vp.CurrentValue is { Length: > 0 } v) return v; } catch { }
        }
        if (Pat<UIA.IUIAutomationSelectionPattern>(el, Uia.Pattern.Selection) is { } sp)
        {
            try
            {
                var sel = sp.GetCurrentSelection();
                if (sel != null && sel.Length > 0) return sel.GetElement(0).CurrentName ?? "";
            }
            catch { }
        }
        return "";
    }

    async Task<JsonObject> Select(JsonObject req)
    {
        var (_, e) = TargetElement(req);
        var t = AppOf(e.Pid);
        var win = e.Window;
        var d = Desc(e);
        if (IsOff(e.Ui)) throw new Fail("off", $"{d} is off (greyed out).");
        if (J.S(req, "option") is { } option)
        {
            if (e.Type != Uia.Type.ComboBox && Pat<UIA.IUIAutomationExpandCollapsePattern>(e.Ui, Uia.Pattern.ExpandCollapse) == null)
                throw new Fail("cant", $"{d} has no options to choose from.");
            await Confirm(t, win, $"choose “{option}” in {d}", Risk.Hit(option) is { } w ? $"the option says “{w}”" : null);
            return await WithEffects(t, win, e, () => Pick(e, option, d), quiet: 0.06, most: 0.3, reportValue: false);
        }
        if (e.Type is Uia.Type.ListItem or Uia.Type.DataItem or Uia.Type.TreeItem
            && Pat<UIA.IUIAutomationSelectionItemPattern>(e.Ui, Uia.Pattern.SelectionItem) is { } si)
        {
            if (StateOf(e.Ui) == 1) return new JsonObject { ["say"] = $"{d} is already selected.", ["way"] = "none" };
            return await WithEffects(t, win, e, async () =>
            {
                si.Select();
                await Poll(0.4, () => StateOf(e.Ui) == 1);
                return new Done($"Selected {d}.", "element", Extra: Quiet);
            }, quiet: 0.06, most: 0.3, reportValue: false);
        }
        if (e.Type is Uia.Type.RadioButton or Uia.Type.TabItem)
        {
            if (StateOf(e.Ui) == 1) return new JsonObject { ["say"] = $"{d} is already selected.", ["way"] = "none" };
            return await Press(req);
        }
        throw new Fail("cant", $"{d} isn't a row, a tab or a drop-down. Use press.");
    }

    /// A drop-down's option. Its list may have to open for that, so it shows for a moment.
    async Task<Done> Pick(RefTable.Entry e, string option, string d)
    {
        var want = OutlineText.Norm(option);
        List<UIA.IUIAutomationElement> Options()
        {
            try
            {
                var cond = Uia.Auto.CreateOrCondition(
                    Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.ListItem),
                    Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.MenuItem));
                return Uia.Items(e.Ui.FindAll(UIA.TreeScope.TreeScope_Descendants, cond)).ToList();
            }
            catch { return new(); }
        }
        string NameOf(UIA.IUIAutomationElement x) { try { return x.CurrentName ?? ""; } catch { return ""; } }
        if (OutlineText.Norm(Shows(e.Ui)) == want) return new Done($"{d} already says “{option}”.", "none", Extra: Quiet);
        var ec = Pat<UIA.IUIAutomationExpandCollapsePattern>(e.Ui, Uia.Pattern.ExpandCollapse);
        void Close()
        {
            try { if (ec != null && ec.CurrentExpandCollapseState == UIA.ExpandCollapseState.ExpandCollapseState_Expanded) ec.Collapse(); } catch { }
        }
        var list = Options();
        if (list.Count == 0 && ec != null)
        {
            ec.Expand();
            await Poll(0.8, () => Options().Count > 0);
            list = Options();
        }
        var it = list.FirstOrDefault(x => OutlineText.Norm(NameOf(x)) == want);
        if (it == null)
        {
            var loose = list.Where(x => OutlineText.Norm(NameOf(x)).Contains(want)).ToList();
            if (loose.Count == 1) it = loose[0];
        }
        if (it == null)
        {
            Close();
            var have = string.Join(", ", list.Select(NameOf).Where(x => x.Length > 0).Take(40).Select(x => $"“{x}”"));
            throw new Fail("not_found", $"{d} has no option “{option}”." + (have.Length == 0 ? "" : $" It has: {have}."));
        }
        var chosen = NameOf(it);
        if (Pat<UIA.IUIAutomationSelectionItemPattern>(it, Uia.Pattern.SelectionItem) is { } si) si.Select();
        else Pat<UIA.IUIAutomationInvokePattern>(it, Uia.Pattern.Invoke)?.Invoke();
        var took = await Poll(0.8, () => OutlineText.Norm(Shows(e.Ui)) == OutlineText.Norm(chosen));
        Close();
        return new Done($"Chose “{chosen}” in {d}." + (took ? "" : " It doesn't show it yet."), "element", Unsure: !took, Extra: Quiet);
    }

    // ── scroll ──

    static UIA.IUIAutomationElement? ScrollAbove(UIA.IUIAutomationElement el)
    {
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = walker.GetParentElement(el);
            for (var hops = 0; cur != null && hops < 40; hops++)
            {
                if (Uia.Bool(cur, Uia.Prop.IsScrollAvailable, cached: false)) return cur;
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return null;
    }

    /// The largest thing in the window that scrolls up and down.
    static UIA.IUIAutomationElement? BiggestScroll(IntPtr win)
    {
        try
        {
            var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.IsScrollAvailable, true);
            UIA.IUIAutomationElement? best = null;
            double size = 0;
            foreach (var el in Uia.Items(Uia.FromHandle(win).FindAll(UIA.TreeScope.TreeScope_Subtree, cond)))
            {
                if (Pat<UIA.IUIAutomationScrollPattern>(el, Uia.Pattern.Scroll) is not { } sp || sp.CurrentVerticallyScrollable == 0) continue;
                if (Uia.Rect(el, cached: false) is not { } r) continue;
                if (r.W * r.H > size)
                {
                    size = r.W * r.H;
                    best = el;
                }
            }
            return best;
        }
        catch { return null; }
    }

    async Task<JsonObject> Scroll(JsonObject req)
    {
        // A point: the wheel, turned there (for what has no scroll bar to ask: a canvas, a map).
        if (req["at"] != null) return await WheelAt(req);
        var dir = J.S(req, "dir")?.ToLowerInvariant();
        RefTable.Entry? e = null;
        if (req["ref"] != null || req["find"] != null) e = TargetElement(req).Entry;
        var t = e != null ? AppOf(e.Pid) : TargetApp(req);
        var win = e?.Window ?? Window(t, req);
        if (dir == null)
        {
            if (e == null) throw new Fail("bad_request", "scroll needs a ref or find (bring that into view), or dir: up, down, left, right, top, bottom.");
            var d = Desc(e);
            return await WithEffects(t, win, null, () =>
            {
                if (Pat<UIA.IUIAutomationScrollItemPattern>(e.Ui, Uia.Pattern.ScrollItem) is { } sip)
                {
                    try
                    {
                        sip.ScrollIntoView();
                        return Task.FromResult(new Done($"Scrolled to {d}.", "element"));
                    }
                    catch (COMException) { }
                }
                throw new Fail("cant", $"{d} can't be brought into view this way: scroll what it is in (dir).");
            });
        }
        if (dir is not ("up" or "down" or "left" or "right" or "top" or "bottom")) throw new Fail("bad_request", "dir can be up, down, left, right, top or bottom.");
        var pages = Math.Clamp(J.D(req, "pages") ?? 1, 0.1, 50);
        var area = e != null ? (Uia.Bool(e.Ui, Uia.Prop.IsScrollAvailable, cached: false) ? e.Ui : ScrollAbove(e.Ui)) : BiggestScroll(win);
        return await WithEffects(t, win, null, async () =>
        {
            var sideways = dir is "left" or "right";
            if (area != null && Pat<UIA.IUIAutomationScrollPattern>(area, Uia.Pattern.Scroll) is { } sp
                && (sideways ? sp.CurrentHorizontallyScrollable : sp.CurrentVerticallyScrollable) != 0)
            {
                var was = sideways ? sp.CurrentHorizontalScrollPercent : sp.CurrentVerticalScrollPercent;
                var view = sideways ? sp.CurrentHorizontalViewSize : sp.CurrentVerticalViewSize;
                // One page, as a part of how far it scrolls.
                var step = view is > 0 and < 100 ? view / (100 - view) * 100 * 0.9 : 25;
                var v = dir switch { "top" => 0, "bottom" => 100, "up" or "left" => was - step * pages, _ => was + step * pages };
                v = Math.Clamp(v, 0, 100);
                if (Math.Abs(v - was) < 0.05)
                {
                    var edge = dir is "up" or "top" ? "top" : dir is "down" or "bottom" ? "bottom" : dir;
                    return new Done($"Already at the {edge} edge.", "none");
                }
                sp.SetScrollPercent(sideways ? v : -1, sideways ? -1 : v);
                return new Done($"Scrolled {dir}.", "element");
            }
            // Nothing to ask: page keys, with the window in front.
            var key = dir switch { "up" => "pageup", "down" => "pagedown", "top" => "ctrl+home", "bottom" => "ctrl+end", _ => null }
                ?? throw new Fail("cant", $"Nothing here scrolls {dir}.");
            await NeedFront(t, win, "Scrolling with keys");
            var combo = KeyCombo.Parse(key, out _)!;
            for (var i = 0; i < Math.Max(1, (int)Math.Round(pages)); i++)
            {
                if (!InFront(win)) throw StoppedTyping(i, (int)Math.Round(pages), win);
                Input.Press(combo);
                await Task.Delay(40);
            }
            return new Done($"Scrolled {dir} with keys sent to {t.Name}.", "keys");
        });
    }

    // ── show, open ──

    [DllImport("user32.dll")] static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint flags);
    [DllImport("user32.dll")] static extern bool GetMonitorInfo(IntPtr monitor, ref MONITORINFO info);
    [DllImport("user32.dll")] static extern bool IsZoomed(IntPtr hwnd);
    [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr hwnd, int attr, out Native.RECT value, int size);

    [StructLayout(LayoutKind.Sequential)]
    struct MONITORINFO { public int cbSize; public Native.RECT rcMonitor, rcWork; public uint dwFlags; }

    /// Bring a window back on screen (not to the front, unless asked).
    async Task<JsonObject> Show(JsonObject req)
    {
        var t = TargetApp(req);
        var front = J.B(req, "front") ?? false;
        var did = new List<string>();
        var win = Window(t, req);
        Enter(t, win, Use.Act);
        if (!Native.IsWindowVisible(win))
        {
            Native.ShowWindow(win, 8 /* SW_SHOWNA */);
            did.Add("shown");
        }
        if (Native.IsIconic(win))
        {
            Native.ShowWindow(win, 4 /* SW_SHOWNOACTIVATE: restored, not activated */);
            await Poll(1.2, () => !Native.IsIconic(win));
            await Task.Delay(300);
            did.Add("restored from the taskbar");
        }
        if (front && !InFront(win))
        {
            if (!await WaitForThePerson())
                throw new Fail("interrupted", $"The person is typing, so “{Title(win)}” wasn't brought to the front (their keys would have landed in it). Try again in a moment.");
            Native.TakeFront(win);
            await Poll(1.5, () => InFront(win));
            did.Add("in front");
        }
        if (J.S(req, "side")?.ToLowerInvariant() is { Length: > 0 } side) did.Add(await Place(win, side));
        if (!front && await BringForward(t, win)) did.Add("in front");
        var title = Title(win);
        var state = WindowState(t, win);
        return new JsonObject
        {
            ["say"] = did.Count == 0 ? $"{t.Name}'s window “{title}” is already on screen ({state})." : $"{t.Name}'s window “{title}” is on screen now ({state}).",
            ["way"] = "element",
        };
    }

    /// The window on one half of its screen, or all of it.
    static async Task<string> Place(IntPtr win, string side)
    {
        if (side is not ("left" or "right" or "full")) throw new Fail("bad_request", "side can be: left, right (that half of the screen) or full.");
        var info = new MONITORINFO { cbSize = Marshal.SizeOf<MONITORINFO>() };
        if (!GetMonitorInfo(MonitorFromWindow(win, 2 /* MONITOR_DEFAULTTONEAREST */), ref info)) throw new Fail("cant", "There is no screen to put it on.");
        var work = info.rcWork;
        if (IsZoomed(win)) Native.ShowWindow(win, 4 /* SW_SHOWNOACTIVATE */);
        var want = new Native.RECT { Left = work.Left, Top = work.Top, Right = work.Right, Bottom = work.Bottom };
        if (side != "full")
        {
            var half = (work.Right - work.Left) / 2;
            if (side == "left") want.Right = work.Left + half;
            else want.Left = work.Right - half;
        }
        // The window's rect holds an invisible border on Windows 10 and 11: the visible frame is what goes on the half.
        Native.GetWindowRect(win, out var outer);
        var frame = outer;
        if (DwmGetWindowAttribute(win, 9 /* DWMWA_EXTENDED_FRAME_BOUNDS */, out var f, Marshal.SizeOf<Native.RECT>()) == 0) frame = f;
        int l = frame.Left - outer.Left, tp = frame.Top - outer.Top, r = outer.Right - frame.Right, b = outer.Bottom - frame.Bottom;
        Native.SetWindowPos(win, IntPtr.Zero, want.Left - l, want.Top - tp, want.Width + l + r, want.Height + tp + b, 0x0014 /* SWP_NOZORDER | SWP_NOACTIVATE */);
        await Task.Delay(250);
        Native.GetWindowRect(win, out var got);
        var words = side == "full" ? "filling the screen" : $"on the {side} half of the screen";
        if (Math.Abs(got.Left + l - want.Left) > 12 || Math.Abs(got.Top + tp - want.Top) > 12) throw new Fail("cant", "That window can't be moved.");
        return Math.Abs(got.Width - (want.Width + l + r)) < 12 && Math.Abs(got.Height - (want.Height + tp + b)) < 12 ? words : words + " (it keeps its own size)";
    }

    [DllImport("shlwapi.dll", CharSet = CharSet.Unicode)]
    static extern int AssocQueryString(uint flags, uint str, string assoc, string? extra, System.Text.StringBuilder? outBuf, ref uint outLen);

    /// The program that opens files like *assoc* (".txt", "https").
    static string OpenerOf(string assoc)
    {
        uint len = 1024;
        var sb = new System.Text.StringBuilder((int)len);
        return AssocQueryString(0, 2 /* ASSOCSTR_EXECUTABLE */, assoc, "open", sb, ref len) == 0 ? sb.ToString() : "";
    }

    /// May this agent use the program at *path*? Asked before it is started.
    void AdmitProgram(string path, string fallback)
    {
        if (path.Length == 0) return;
        var exe = Path.GetFileName(path).ToLowerInvariant();
        if (Apps.Open().FirstOrDefault(a => a.Exe == exe) is { } running)
        {
            Make(running);
            return;
        }
        var name = fallback;
        try
        {
            var v = System.Diagnostics.FileVersionInfo.GetVersionInfo(path);
            if (!string.IsNullOrWhiteSpace(v.FileDescription) && v.FileDescription!.Length <= 60) name = v.FileDescription.Trim();
        }
        catch { }
        _lastApp = name;
        _lastExe = exe;
        Gate.Admit(new WindowFacts(exe, name), exe);
    }

    /// Start an app, or open a file or an address.
    async Task<JsonObject> Open(JsonObject req)
    {
        var asked = J.B(req, "front") ?? false;
        string Where(int pid) => Apps.PidOf(Native.Root(Native.GetForegroundWindow())) == pid ? "in front" : "not in front";
        if (J.S(req, "url") is { } address)
        {
            if (!Uri.TryCreate(address, UriKind.Absolute, out var url) || url.Scheme is not ("http" or "https"))
                throw new Fail("bad_request", "open takes a web address that starts with http:// or https://.");
            if (Gate.ShowsDeck(address)) throw new Fail("never", "That address is the person's Flight Deck. An agent never opens or works the deck's own pages.");
            AdmitProgram(OpenerOf("https"), "the browser");
            try { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(url.AbsoluteUri) { UseShellExecute = true }); }
            catch (Exception x) { throw new Fail("no_effect", $"Couldn't open that address: {x.Message}"); }
            return new JsonObject { ["say"] = "Opened the address in the default browser.", ["way"] = "element" };
        }
        if (J.S(req, "path") is { } given)
        {
            var full = Environment.ExpandEnvironmentVariables(given.StartsWith('~') ? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) + given[1..] : given);
            if (!File.Exists(full) && !Directory.Exists(full)) throw new Fail("not_found", $"There is no file at {given}.");
            var file = Path.GetFileName(full.TrimEnd('\\', '/'));
            var ext = Path.GetExtension(full).ToLowerInvariant();
            var isDir = Directory.Exists(full);
            InstalledApp? with = null;
            if (J.S(req, "with") is { Length: > 0 } withName)
            {
                var (fit, found) = Installed.Find(withName, Installed.All());
                if (fit != Installed.Fit.One || found[0].Exe.Length == 0) throw new Fail("not_found", $"No app “{withName}” on this PC that a file can be opened with.");
                with = found[0];
            }
            var runs = !isDir && Risk.Runnable.Contains(ext.TrimStart('.'));
            if (runs)
            {
                if (Gate.InBatch) throw new Fail("alone", $"Opening {file} runs it: that needs the person's yes, and such a step is never inside a batch.");
                if (Gate.Remote != null) throw new Fail("never", $"Opening {file} runs it: for a task that didn't start at the PC that is never done.");
                if (ext == ".exe") AdmitProgram(full, file);
                // Asked at the PC only, like an app that runs commands.
                await Gate.Yes($"open {file}", "opening that kind of file runs it", "File Explorer", "explorer.exe", file, onlyHere: true);
            }
            else if (with != null) AdmitProgram(with.Id, with.Name);
            else AdmitProgram(isDir ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe") : OpenerOf(ext), "the app that opens it");
            try
            {
                if (with != null) Installed.Start(with, full);
                else System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(full) { UseShellExecute = true });
            }
            catch (Exception x) { throw new Fail("no_effect", $"Couldn't open {file}: {x.Message}"); }
            return new JsonObject { ["say"] = $"Opened {file}.", ["way"] = "element" };
        }
        var name = J.S(req, "app");
        if (string.IsNullOrEmpty(name)) throw new Fail("bad_request", "open needs app (a name), path (a file) or url (an address).");
        if (Apps.Find(name) is { } running)
        {
            var t = Make(running);
            if (asked || Gate.Store.Front && WindowsOf(t.Pid).Count > 0) return await Show(new JsonObject { ["app"] = $"pid:{t.Pid}", ["front"] = true });
            return new JsonObject { ["say"] = $"{t.Name} is already open. Steps that name no app go to it from here on.", ["way"] = "none" };
        }
        var apps = Installed.All();
        var (fitNow, fits) = Installed.Find(name, apps);
        if (fitNow == Installed.Fit.Several)
            throw new Fail("ambiguous", $"Several apps on this PC fit “{name}”: " + string.Join(", ", fits.Select(a => $"“{a.Name}”")) + ". Name the one you mean.");
        if (fitNow == Installed.Fit.None)
        {
            var near = Installed.Near(name, apps);
            throw new Fail("not_found", $"No app “{name}” on this PC." + (near.Count == 0 ? "" : " Near it: " + string.Join(", ", near.Select(n => $"“{n}”")) + ".")
                + " apps with all=true lists what is installed.");
        }
        var app = fits[0];
        var (exe, key) = Installed.Identity(app);
        if (exe.Length > 0)
        {
            _lastApp = app.Name;
            _lastExe = exe;
            Gate.Admit(new WindowFacts(exe, app.Name), key);
        }
        var before = Apps.Open().Select(a => a.Pid).ToHashSet();
        try { Installed.Start(app); }
        catch (Exception x) { throw new Fail("no_effect", $"Couldn't open {app.Name}: {x.Message}"); }
        // A large app takes its time to its first window.
        RunningApp? started = null;
        await Poll(12, () =>
        {
            started = Apps.Open().FirstOrDefault(a => !before.Contains(a.Pid) && (exe.Length > 0 ? a.Exe == exe : OutlineText.Norm(a.Name).Contains(OutlineText.Norm(app.Name))));
            return started != null;
        });
        if (started == null)
            return new JsonObject { ["say"] = $"Started {app.Name}; it has no window yet: wait for one (wait, window=…), then name it (app).", ["way"] = "element" };
        var s = Make(started);
        if (asked || Gate.Store.Front) await BringForward(s, WindowsOf(s.Pid).FirstOrDefault());
        return new JsonObject { ["say"] = $"Started {s.Name} ({Where(s.Pid)}). Steps that name no app go to it from here on.", ["way"] = "element" };
    }

    // ── clipboard ──

    JsonObject Clipboard(JsonObject req)
    {
        if (J.S(req, "text") is { } text)
        {
            if (!Board.Set(text)) throw new Fail("no_effect", "Couldn't put that on the clipboard.");
            return new JsonObject { ["say"] = $"Put {text.Length} characters on the clipboard.", ["way"] = "element" };
        }
        // What a password manager put there is marked as not to be read.
        if (Board.Concealed()) throw new Fail("secret", "What is on the clipboard is marked as a secret: an agent never reads it.");
        var held = Board.Text() ?? "";
        if (held.Length == 0) return new JsonObject { ["say"] = "The clipboard holds no text.", ["text"] = "" };
        const int cap = 20_000;
        return new JsonObject
        {
            ["say"] = $"The clipboard holds {held.Length} characters" + (held.Length > cap ? $" (the first {cap} given)." : "."),
            ["text"] = held.Length > cap ? held[..cap] : held,
        };
    }
}
