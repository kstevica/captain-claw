// What an act lands on, read before it is done: is it something that can't be taken back? (Risk.cs in Captain.Core
// holds the words.) When it is, the person is asked first, and such a step is never inside a batch.
//
// Windows' own conventions: Enter presses the focused button, or the dialog's default one; Space presses the focused
// button; Delete outside a text field removes what is selected (in File Explorer, files); a shortcut is what the
// app's menu says it is.

using System.Runtime.InteropServices;
using System.Text;
using Captain.Core.Hands;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    /// Ask the person when *why* says the act can't be taken back.
    async Task Confirm(RunningApp t, IntPtr win, string what, string? why, Use use = Use.Act)
    {
        if (why == null) return;
        // First the rules that need no question: not the deck's pages, not while the person has the window.
        Enter(t, win, use);
        var longer = Gate.LongerStep(why, t.Name, t.Key);      // of the window just entered
        await BringForward(t, win);            // what they are asked about is what they see
        await Gate.Yes(what, why, t.Name, t.Key, $"{(long)win:x} {Native.WindowTitle(win)}", onlyHere: NeverList.Terminals.Contains(t.Exe), longer: longer);
    }

    [DllImport("user32.dll")] static extern bool IsWindowEnabled(IntPtr hwnd);
    [DllImport("user32.dll")] static extern IntPtr GetDlgItem(IntPtr dlg, int id);
    [DllImport("user32.dll")] static extern uint GetMenuState(IntPtr menu, uint item, uint flags);

    /// A dialog: a window another window owns (a message box, a confirmation, a Save As), or one Windows calls a dialog.
    static bool IsDialog(IntPtr win)
    {
        if (win == IntPtr.Zero) return false;
        if (Native.ClassName(win) == "#32770") return true;
        return Native.GetWindow(win, 4 /* GW_OWNER */) != IntPtr.Zero;
    }

    /// The words of a window's texts (a dialog's message), up to a few hundred things read.
    static string WordsIn(IntPtr win)
    {
        try
        {
            var cond = Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.Text);
            var all = Uia.FromHandle(win).FindAll(UIA.TreeScope.TreeScope_Descendants, cond);
            var parts = new List<string>();
            for (var i = 0; i < Math.Min(all.Length, 250); i++)
            {
                var name = (all.GetElement(i).CurrentName ?? "").Trim();
                if (name.Length > 0) parts.Add(name);
            }
            return string.Join(" ", parts);
        }
        catch { return ""; }
    }

    static bool Texty(int type) => type is Uia.Type.Edit or Uia.Type.Document or Uia.Type.ComboBox;

    /// Why pressing this needs the person's yes (null: it doesn't).
    static string? RiskOfPressing(UIA.IUIAutomationElement el, int type, string label, IntPtr win)
    {
        if (type == Uia.Type.Edit || type == Uia.Type.Document) return null;   // pressing a field only puts the caret in it
        var now = DescLive(el);
        var help = Uia.Str(el, Uia.Prop.HelpText, cached: false);
        foreach (var text in new[] { label, now, help })
        {
            if (Risk.Hit(text) is { } w) return $"it says “{w}”";
        }
        if (type == Uia.Type.Button && !Risk.BacksOut(label) && IsDialog(win) && Risk.Hit(WordsIn(win), Risk.DialogWords) is { } w2)
            return $"the dialog it answers speaks of “{w2}”";
        return null;
    }

    static string? RiskOfPressing(RefTable.Entry e) => RiskOfPressing(e.Ui, e.Type, e.Label, e.Window);

    /// The button Enter presses in *win* when the focus isn't on a button: a classic dialog's default one.
    static UIA.IUIAutomationElement? DefaultButton(IntPtr win)
    {
        if (win == IntPtr.Zero) return null;
        if (Native.ClassName(win) == "#32770")
        {
            var r = (long)Native.SendMessage(win, 0x0400 /* DM_GETDEFID */, IntPtr.Zero, IntPtr.Zero);
            if (((r >> 16) & 0xFFFF) != 0x534B /* DC_HASDEFID */) return null;
            var h = GetDlgItem(win, (int)(r & 0xFFFF));
            if (h == IntPtr.Zero) return null;
            try { return Uia.FromHandle(h); } catch { return null; }
        }
        if (!IsDialog(win)) return null;
        // A dialog of another kind (WPF, WinForms, a web app's) doesn't tell which button Enter presses: taken to be
        // the one that says yes to it.
        try
        {
            var buttons = Uia.Items(Uia.FromHandle(win).FindAll(UIA.TreeScope.TreeScope_Descendants,
                Uia.Auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.Button))).ToList();
            foreach (var word in Affirmative)
                if (buttons.FirstOrDefault(x => OutlineText.Norm(x.CurrentName ?? "") == word) is { } yes) return yes;
        }
        catch { }
        return null;
    }

    static readonly string[] Affirmative =
        { "ok", "yes", "delete", "remove", "erase", "clear", "discard", "continue", "confirm", "send", "save", "allow", "accept", "apply", "done", "finish" };

    static bool InWeb(UIA.IUIAutomationElement? el)
    {
        if (el == null) return false;
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = el;
            for (var hops = 0; cur != null && hops < 40; hops++)
            {
                if (cur.CurrentControlType == Uia.Type.Document && (cur.CurrentFrameworkId is "Chrome" or "Gecko")) return true;
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return false;
    }

    /// A text box that takes more than one line (Enter there is a new line, in an app that isn't for chatting).
    static bool ManyLines(UIA.IUIAutomationElement el)
    {
        try
        {
            var type = el.CurrentControlType;
            if (type == Uia.Type.Document) return true;
            if (type != Uia.Type.Edit) return false;
            // Win32: ES_MULTILINE on the control's own window.
            var h = el.CurrentNativeWindowHandle;
            if (h != IntPtr.Zero && Native.ClassName(h).Contains("Edit", StringComparison.OrdinalIgnoreCase))
                return (GetWindowLong(h, -16) & 0x0004) != 0;
            // Others: a box taller than three lines of its own text.
            var r = el.CurrentBoundingRectangle;
            return r.bottom - r.top > 70;
        }
        catch { return false; }
    }

    [DllImport("user32.dll", EntryPoint = "GetWindowLongW")] static extern int GetWindowLong(IntPtr hwnd, int index);

    /// Why an Enter sent here needs the person's yes: it presses a button that can't be taken back, or it sends what
    /// is in the box.
    string? EnterRisk(RunningApp t, IntPtr win, UIA.IUIAutomationElement? focused)
    {
        var type = focused == null ? 0 : TypeNow(focused);
        var web = InWeb(focused);
        // The focus on a button: Enter presses it.
        if (focused != null && type is Uia.Type.Button or Uia.Type.SplitButton or Uia.Type.Hyperlink or Uia.Type.MenuItem)
        {
            var label = (focused.CurrentName ?? "").Trim();
            if (RiskOfPressing(focused, type, label, KeyWindow(win)) is { } why) return $"Enter presses {DescLive(focused)}, and " + why;
            return null;
        }
        var newLine = focused != null && ManyLines(focused) && !web && !Risk.ChatApps.Contains(t.Exe);
        if (!newLine && DefaultButton(KeyWindow(win)) is { } b)
        {
            var label = (b.CurrentName ?? "").Trim();
            if (RiskOfPressing(b, Uia.Type.Button, label, KeyWindow(win)) is { } why) return $"Enter presses {DescLive(b)}, and " + why;
        }
        if (!Texty(type) || newLine) return null;
        if (Risk.ChatApps.Contains(t.Exe)) return $"Enter sends what is in the box in {t.Name}";
        Outline w;
        try { w = WalkWindow(KeyWindow(win), assign: false); } catch (Fail) { return null; }
        var send = w.Items.FirstOrDefault(e => e.Kind == Item.Kinds.Control && e.Enabled && e.Type is Uia.Type.Button or Uia.Type.Hyperlink && Risk.Sends(e.Label));
        if (send != null) return $"Enter in that box may do what {send.Word} “{OutlineText.Cut(send.Label, 40)}” does";
        return null;
    }

    /// The command a shortcut stands for in the window's classic menu bar right now ("" when it has none).
    static string CommandFor(KeyCombo c, IntPtr win)
    {
        if (c.Key.Length == 0) return "";
        var bar = Native.GetMenu(win);
        if (bar == IntPtr.Zero || Native.GetMenuItemCount(bar) == 0) return UiaShortcuts(win).GetValueOrDefault(c.Words) ?? "";
        var want = c.Words;
        var seen = 0;
        string Search(IntPtr menu, int depth)
        {
            var n = Native.GetMenuItemCount(menu);
            for (var i = 0; i < n && seen < 1500; i++)
            {
                seen++;
                var (title, keys) = MenuText(menu, i);
                if (keys.Length > 0 && KeyCombo.Parse(keys, out _) is { } k && k.Words == want) return title;
                var sub = Native.GetSubMenu(menu, i);
                if (sub != IntPtr.Zero && depth < 3 && Search(sub, depth + 1) is { Length: > 0 } hit) return hit;
            }
            return "";
        }
        return Search(bar, 0);
    }

    /// A classic menu item's title and shortcut ("&Save\tCtrl+S" → "Save", "Ctrl+S").
    static (string Title, string Keys) MenuText(IntPtr menu, int pos)
    {
        var sb = new StringBuilder(256);
        Native.GetMenuString(menu, (uint)pos, sb, sb.Capacity, 0x0400 /* MF_BYPOSITION */);
        var s = sb.ToString();
        var tab = s.IndexOf('\t');
        var title = (tab >= 0 ? s[..tab] : s).Replace("&&", "\u0001").Replace("&", "").Replace("\u0001", "&").Trim();
        var keys = tab >= 0 ? s[(tab + 1)..].Trim() : "";
        return (title, keys);
    }

    static bool MenuItemOff(IntPtr menu, int pos) => (GetMenuState(menu, (uint)pos, 0x0400) & 0x0003 /* MF_GRAYED | MF_DISABLED */) != 0;

    /// Why sending these keys needs the person's yes.
    string? RiskOfKeys(List<KeyCombo> combos, RunningApp t, IntPtr win, UIA.IUIAutomationElement? focused)
    {
        var type = focused == null ? 0 : TypeNow(focused);
        foreach (var c in combos.Where(c => !c.Printable))
        {
            var shortcut = c.Mods.HasFlag(Mods.Ctrl) || c.Mods.HasFlag(Mods.Alt);
            var key = c.Key;
            if (shortcut)
            {
                var title = CommandFor(c, KeyWindow(win));
                if (title.Length > 0)
                {
                    if (Risk.Hit(title) is { } w) return $"{c.Words} is “{title}” in {t.Name} (“{w}”)";
                    continue;
                }
                if (c.Mods == Mods.Alt && key == "f4") return "alt+f4 closes the window, and what isn't saved in it may be lost";
                if (c.Mods.HasFlag(Mods.Ctrl) && key is "delete" or "backspace" && !Texty(type)) return $"{c.Words} deletes in many apps";
                if (c.Mods.HasFlag(Mods.Ctrl) && key == "d" && t.Exe == "explorer.exe") return "ctrl+d deletes the selected files in File Explorer";
                if (c.Mods.HasFlag(Mods.Ctrl) && c.IsReturn && Texty(type)) return $"{c.Words} sends what is in the box in many apps";
            }
            else if (c.Mods.HasFlag(Mods.Shift) && key == "delete" && !Texty(type))
            {
                return "shift+delete deletes for good in File Explorer, without the Recycle Bin";
            }
            else if (c.IsReturn)
            {
                if (EnterRisk(t, win, focused) is { } why) return why;
            }
            else if (key == "space" && focused != null && type is Uia.Type.Button or Uia.Type.CheckBox or Uia.Type.Hyperlink or Uia.Type.SplitButton or Uia.Type.MenuItem)
            {
                if (RiskOfPressing(focused, type, "", KeyWindow(win)) is { } why) return $"Space presses {DescLive(focused)}, and " + why;
            }
            else if (key == "delete" && c.Mods == Mods.None && !Texty(type))
            {
                return t.Exe == "explorer.exe" ? "Delete moves the selected files to the Recycle Bin" : "Delete outside a text field removes what is selected";
            }
        }
        return null;
    }

    /// Typing with no field named, while the focus is in a dialog that has no field: what to say instead of typing.
    /// Keys there can only press its buttons, and the text meant for a field is lost. Null: there is somewhere to type.
    string? NowhereToType(UIA.IUIAutomationElement focused, IntPtr win)
    {
        if (Texty(TypeNow(focused))) return null;
        if (!IsDialog(win)) return null;
        try
        {
            var root = Uia.FromHandle(win);
            var req = Uia.WalkRequest(UIA.TreeScope.TreeScope_Subtree);
            var cached = root.BuildUpdatedCache(req);
            var buttons = new List<string>();
            var queue = new Queue<UIA.IUIAutomationElement>();
            queue.Enqueue(cached);
            var seen = 0;
            while (queue.Count > 0)
            {
                if (++seen > 250) return null;   // too much in it to be sure: typed into, as before
                var cur = queue.Dequeue();
                var type = Uia.Int(cur, Uia.Prop.ControlType);
                if (Texty(type)) return null;
                if (type == Uia.Type.Button && Uia.Str(cur, Uia.Prop.Name) is { Length: > 0 } name) buttons.Add(name);
                foreach (var k in Uia.Items(cur.GetCachedChildren())) queue.Enqueue(k);
            }
            if (buttons.Count == 0) return null;
            var says = OutlineText.Cut(WordsIn(win), 160);
            return $"The focus is in the window “{Title(win)}”, which has no place to type" + (says.Length == 0 ? "" : $" (it says: “{says}”)")
                + ". Nothing was typed: keys there could only press its buttons. Answer it first — "
                + string.Join(", ", buttons.Take(4).Select(b => $"“{b}”")) + " — then type.";
        }
        catch { return null; }
    }
}
