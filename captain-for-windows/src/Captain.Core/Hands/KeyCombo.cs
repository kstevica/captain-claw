// Keys as an agent names them ("ctrl+shift+s", "return", "down"), made into what Windows presses. An agent with Mac
// habits says cmd: on Windows that is Ctrl, and the answer says so (deck change D2). The Windows key is never
// pressed: what it opens (Run, Start, the system's own menus) isn't the app's.

namespace Captain.Core.Hands;

[Flags]
public enum Mods { None = 0, Ctrl = 1, Alt = 2, Shift = 4, Win = 8 }

public sealed record KeyCombo(Mods Mods, string Key, ushort Vk, char? Char, bool FromCmd)
{
    /// The key a named key is (virtual-key codes).
    public static readonly Dictionary<string, ushort> Named = new(StringComparer.OrdinalIgnoreCase)
    {
        ["return"] = 0x0D, ["enter"] = 0x0D, ["tab"] = 0x09, ["esc"] = 0x1B, ["escape"] = 0x1B, ["space"] = 0x20,
        ["backspace"] = 0x08, ["delete"] = 0x2E, ["del"] = 0x2E, ["forwarddelete"] = 0x2E, ["insert"] = 0x2D,
        ["up"] = 0x26, ["down"] = 0x28, ["left"] = 0x25, ["right"] = 0x27, ["home"] = 0x24, ["end"] = 0x23,
        ["pageup"] = 0x21, ["pgup"] = 0x21, ["pagedown"] = 0x22, ["pgdn"] = 0x22, ["menu"] = 0x5D, ["contextmenu"] = 0x5D,
    };

    static readonly Dictionary<string, string> Aliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["enter"] = "return", ["escape"] = "esc", ["del"] = "delete", ["forwarddelete"] = "delete", ["pgup"] = "pageup",
        ["pgdn"] = "pagedown", ["contextmenu"] = "menu", ["arrowup"] = "up", ["arrowdown"] = "down", ["arrowleft"] = "left",
        ["arrowright"] = "right",
    };

    /// No ctrl, alt or win: it types (a character) or moves (an arrow, Tab) as a plain key.
    public bool Plain => (Mods & (Mods.Ctrl | Mods.Alt | Mods.Win)) == 0;

    /// It types a character into whatever has the focus.
    public bool Printable => Plain && Char != null && Key.Length == 1;

    public bool IsReturn => Key == "return";

    /// A shortcut: ctrl or alt held.
    public bool Shortcut => (Mods & (Mods.Ctrl | Mods.Alt)) != 0;

    /// How the answer names it: the keys actually pressed ("ctrl+s").
    public string Words
    {
        get
        {
            var parts = new List<string>();
            if (Mods.HasFlag(Mods.Ctrl)) parts.Add("ctrl");
            if (Mods.HasFlag(Mods.Alt)) parts.Add("alt");
            if (Mods.HasFlag(Mods.Shift)) parts.Add("shift");
            if (Mods.HasFlag(Mods.Win)) parts.Add("win");
            parts.Add(Key);
            return string.Join("+", parts);
        }
    }

    /// One key as an agent wrote it, or null when it isn't one. *why* says what is wrong with it.
    public static KeyCombo? Parse(string raw, out string why)
    {
        why = "";
        var s = raw.Trim();
        if (s.Length == 0) { why = "an empty key"; return null; }
        // "+" alone, or a combo that ends in "+" ("ctrl++"), is the plus key.
        var parts = new List<string>();
        var plusKey = s == "+" || s.EndsWith("++");
        var held = s == "+" ? "" : plusKey ? s[..^2] : s;
        if (held.Length > 0)
        {
            foreach (var bit in held.Split('+'))
            {
                if (bit.Trim().Length == 0) { why = $"“{raw}” has an empty part"; return null; }
                parts.Add(bit.Trim());
            }
        }
        if (plusKey) parts.Add("+");
        var mods = Mods.None;
        var fromCmd = false;
        for (var i = 0; i < parts.Count - 1; i++)
        {
            switch (parts[i].ToLowerInvariant())
            {
                case "cmd": case "command": case "⌘": mods |= Mods.Ctrl; fromCmd = true; break;
                case "ctrl": case "control": case "ctl": case "⌃": mods |= Mods.Ctrl; break;
                case "alt": case "opt": case "option": case "⌥": mods |= Mods.Alt; break;
                case "shift": case "⇧": mods |= Mods.Shift; break;
                case "win": case "windows": case "super": case "meta": mods |= Mods.Win; break;
                case "fn": break;
                default: why = $"“{parts[i]}” isn't a key that is held (ctrl, alt, shift; cmd counts as ctrl)"; return null;
            }
        }
        var key = parts[^1];
        if (Aliases.TryGetValue(key, out var canon)) key = canon;
        if (Named.TryGetValue(key, out var vk))
            return new KeyCombo(mods, key.ToLowerInvariant(), vk, key.Equals("space", StringComparison.OrdinalIgnoreCase) ? ' ' : null, fromCmd);
        if (key.Length >= 2 && key.Length <= 3 && (key[0] == 'f' || key[0] == 'F') && int.TryParse(key[1..], out var fn) && fn >= 1 && fn <= 24)
            return new KeyCombo(mods, "f" + fn, (ushort)(0x70 + fn - 1), null, fromCmd);
        if (key.Length == 1)
        {
            var ch = key[0];
            ushort code = 0;
            if (ch is >= 'a' and <= 'z') code = (ushort)(0x41 + ch - 'a');
            else if (ch is >= 'A' and <= 'Z')
            {
                code = (ushort)(0x41 + ch - 'A');
                // "ctrl+S" is ctrl+s; a capital alone is typed as it is.
                if (mods != Mods.None) ch = char.ToLowerInvariant(ch);
            }
            else if (ch is >= '0' and <= '9') code = (ushort)(0x30 + ch - '0');
            return new KeyCombo(mods, ch.ToString(), code, ch, fromCmd);
        }
        why = $"“{raw}” isn't a key. Like: ctrl+shift+s, return, tab, esc, down, pagedown, f5, a";
        return null;
    }
}
