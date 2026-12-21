// A recording's steps (the Mac's RecStep in Recorder.swift, hands plan H7a; W5): show a process once, an agent does it
// again with its `mac` tool. A step names what it was done to the way the window's outline names it (its kind, its
// name, what it sits in), so the agent finds it again by name, not by place. What the deck takes of it is in
// flight_deck/mac_recordings.py; a recording made here says it is a PC's (os: "windows").
//
// What never is in a step: a keystroke (a field is read once, when the person leaves it), or what was typed into a
// secret field (only that something was).

using System.Globalization;
using System.Text.Json.Nodes;

namespace Captain.Core.Hands;

/// One step of a recording, as the person sees it and as the deck takes it.
public sealed class RecStep
{
    public string Id = "";
    public string Kind = "";        // open | press | type | select | tick | menu | key | do
    public string App = "";
    public string Bundle = "";      // the app as the hands know it (its program file, or its package and program)
    public string Window = "";
    public string Role = "";        // "button", "text field": the outline's word for it
    public string Name = "";
    public string Inside = "";      // what it sits in
    public string Near = "";        // no name of its own: the text beside it
    public string Value = "";
    public bool Secret;
    public List<string> Options = new();
    public bool Checked;
    public bool Double;
    public string Key = "";         // "ctrl+shift+s", "enter"
    public string Path = "";        // "File › Export as PDF…"
    public string Text = "";        // a step in the person's own words
    public string Note = "";        // their instruction for the step
    public string Ask = "";         // "" (the same every time) | before | during | agent
    public string Hint = "";        // what happened there, when the recorder couldn't name it (shown to the person only)
    public bool Fill;               // a step in words the person still has to write

    public RecStep Copy()
    {
        var c = (RecStep)MemberwiseClone();
        c.Options = new List<string>(Options);
        return c;
    }

    /// Its value can differ from one run to the next.
    public bool TakesValue => Kind == "type" && !Secret || Kind == "select";

    /// A step the person hasn't written yet.
    public bool Unwritten => Kind == "do" && Text.Trim().Length == 0;

    public static string TargetOf(string role, string name, string near)
    {
        if (name.Length > 0) return role.Length == 0 ? $"“{name}”" : $"the {role} “{name}”";
        if (near.Length > 0) return $"the {(role.Length == 0 ? "thing" : role)} beside “{near}”";
        return role.Length == 0 ? "the thing there" : $"the {role}";
    }

    public string Target => TargetOf(Role, Name, Near);

    /// What was done, in the words the agent will be given.
    public string Sentence => Kind switch
    {
        "do" => Text.Length == 0 ? Hint : Text,
        "open" => $"Open {App}",
        "menu" => $"Choose the menu command {Path}",
        "press" => $"{(Double ? "Double-click" : "Press")} {Target}",
        "tick" => $"{(Checked ? "Tick" : "Untick")} {Target}",
        "key" => $"Press {Key}" + (Role.Length == 0 && Name.Length == 0 ? "" : $" in {Target}"),
        "type" => Secret ? $"A secret was typed into {Target} (not recorded)" : Value.Length == 0 ? $"Clear {Target}" : $"Put “{Value}” into {Target}",
        "select" => $"Choose “{Value}” in {Target}",
        _ => "",
    };

    /// Where it was: the app, its window, what it sits in.
    public string Place => Kind is "do" or "open" || App.Length == 0 ? ""
        : App + (Window.Length == 0 || Window == App ? "" : " — " + Window) + (Inside.Length == 0 ? "" : $" ({Inside})");

    /// As the deck takes it (flight_deck/mac_recordings.py).
    public JsonObject Payload()
    {
        var o = new JsonObject { ["id"] = Id, ["kind"] = Kind };
        if (Kind == "do")
        {
            o["text"] = Text;
            return o;
        }
        o["app"] = App;
        if (Bundle.Length > 0) o["bundle"] = Bundle;
        if (Window.Length > 0) o["window"] = Window;
        if (Note.Length > 0) o["note"] = Note;
        var t = new JsonObject();
        if (Role.Length > 0) t["role"] = Role;
        if (Name.Length > 0) t["name"] = Name;
        if (Inside.Length > 0) t["in"] = Inside;
        if (Near.Length > 0) t["near"] = Near;
        if (t.Count > 0) o["target"] = t;
        switch (Kind)
        {
            case "menu": o["path"] = Path; break;
            case "key": o["key"] = Key; break;
            case "press": if (Double) o["double"] = true; break;
            case "tick": o["checked"] = Checked; break;
            case "type":
                if (Secret) o["secret"] = true;      // never a value: none was kept
                else
                {
                    o["value"] = Value;
                    if (Ask.Length > 0) o["ask"] = Ask;
                }
                break;
            case "select":
                o["value"] = Value;
                if (Options.Count > 0) o["options"] = new JsonArray(Options.Select(x => (JsonNode)x).ToArray());
                if (Ask.Length > 0) o["ask"] = Ask;
                break;
        }
        return o;
    }
}

public static class Recording
{
    /// The longest text a field's step carries; a longer one becomes a step for the person to write.
    public const int MaxValue = 2000;
    public const int MaxSteps = 300;

    /// The recording as the deck takes it. A step the recorder couldn't name and the person didn't write is left
    /// out: its hint (which quotes an app's window) is for their eyes, never the agent's.
    public static JsonObject Payload(string name, string about, IEnumerable<RecStep> steps) => new()
    {
        ["name"] = name, ["about"] = about, ["where"] = "mac", ["os"] = "windows",
        ["steps"] = new JsonArray(steps.Where(s => !s.Unwritten).Select(s => (JsonNode)s.Payload()).ToArray()),
    };

    static readonly string[] SecretPhrases =
    {
        "mot de passe", "security code", "verification code", "api key", "access key", "secret key", "one-time", "recovery code",
    };

    static readonly HashSet<string> SecretWords = new()
    {
        "password", "passcode", "passphrase", "passwort", "kennwort", "lozinka", "zaporka", "geslo", "contraseña", "senha",
        "secret", "pin", "cvv", "cvc", "otp", "token", "2fa",
    };

    /// Does a field's name say that what goes in it is a secret?
    public static bool SoundsSecret(string name)
    {
        var low = name.ToLowerInvariant();
        if (SecretPhrases.Any(low.Contains)) return true;
        var words = System.Text.RegularExpressions.Regex.Split(low, @"[^\p{L}\p{N}]+").Where(w => w.Length > 0);
        return words.Any(SecretWords.Contains);
    }

    static readonly HashSet<string> Moves = new() { "left", "right", "up", "down", "home", "end" };

    /// A shortcut that works on the text of the field the person is in (and whether it changes it): part of what the
    /// field ends up reading, not a step. *rich*: a document or rich text, where Ctrl+B is bold.
    public static (bool Yes, bool Changes) Editing(bool ctrl, bool alt, bool shift, string key, bool rich)
    {
        if (!ctrl || alt) return (false, false);
        if (Moves.Contains(key)) return (true, false);                       // by word, to the start or end (shift: selecting)
        if (shift) return key == "z" ? (true, true) : (false, false);         // redo
        if (key is "a" or "c" or "insert") return (true, false);              // select all, copy
        if (key is "v" or "x" or "z" or "y" or "backspace" or "delete") return (true, true);
        if (rich && key is "b" or "i" or "u") return (true, true);
        return (false, false);
    }

    /// A key by the name a shortcut is written with ("s", "enter", "f5"), or null for one that has none. *typed*: the
    /// character the key types on this keyboard, for one that isn't a letter or a digit.
    public static string? KeyName(int vk, char typed = '\0') => vk switch
    {
        0x0D => "enter",
        0x1B => "esc",
        0x09 => "tab",
        0x20 => "space",
        0x08 => "backspace",
        0x2E => "delete",
        0x2D => "insert",
        0x25 => "left",
        0x27 => "right",
        0x26 => "up",
        0x28 => "down",
        0x24 => "home",
        0x23 => "end",
        0x21 => "pageup",
        0x22 => "pagedown",
        >= 0x70 and <= 0x7B => "f" + (vk - 0x6F).ToString(CultureInfo.InvariantCulture),
        >= 0x41 and <= 0x5A => ((char)(vk + 32)).ToString(),
        >= 0x30 and <= 0x39 => ((char)vk).ToString(),
        _ => typed is > ' ' and < (char)127 ? char.ToLowerInvariant(typed).ToString() : null,
    };

    /// Keys with a name of their own (not a character): the recorder may know which one it was.
    public static bool Named(int vk) => vk is 0x0D or 0x1B or 0x09 or 0x20 or 0x08 or 0x2E or 0x2D or (>= 0x21 and <= 0x28) or (>= 0x70 and <= 0x7B);

    /// Shift, Ctrl, Alt and the Windows keys themselves, and the locks: never a key of their own.
    public static bool Modifier(int vk) => vk is 0x10 or 0x11 or 0x12 or (>= 0xA0 and <= 0xA5) or 0x5B or 0x5C or 0x14 or 0x90 or 0x91;

    public static bool IsOn(string value) => !(value.Length == 0 || value == "0" || value.Equals("false", StringComparison.OrdinalIgnoreCase)
                                               || value.Equals("off", StringComparison.OrdinalIgnoreCase));
}

/// A key as the recorder may know it. *Vk* is 0 for a key whose identity it never gets: a character typed (it only
/// matters that something was typed), and every key while the keyboard is in a secret field (*Secret*).
public readonly record struct RecKey(int Vk, bool Ctrl = false, bool Alt = false, bool Shift = false, bool Secret = false, char Typed = '\0')
{
    /// A key as the keyboard hook sees it, made into what the recorder may know (requirement 3: a hook sees every
    /// key, a password's too). Null for one it never hears of (a modifier alone, a Windows-key shortcut). In a secret
    /// field nothing of the key is kept; a key that types a character keeps only that one was typed.
    public static RecKey? Reduce(int vk, bool ctrl, bool alt, bool shift, bool win, bool altGr, bool secretField, char typed = '\0')
    {
        if (Recording.Modifier(vk) || win) return null;
        if (secretField) return new RecKey(0, Secret: true);
        if (altGr) ctrl = alt = false;          // AltGr types a character (@, €, { on many keyboards), it is no shortcut
        if (!ctrl && !alt && !Recording.Named(vk)) return new RecKey(0);
        return new RecKey(vk, ctrl, alt, shift, Typed: ctrl || alt ? typed : '\0');
    }

    /// The key's name, or null for a character (never known) or a key with none.
    public string? Name => Vk == 0 ? null : Recording.KeyName(Vk, Typed);

    /// "ctrl+shift+s".
    public string Words => (Ctrl ? "ctrl+" : "") + (Alt ? "alt+" : "") + (Shift ? "shift+" : "") + (Name ?? "");
}
