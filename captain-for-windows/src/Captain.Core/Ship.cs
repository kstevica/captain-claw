// Shipping (the Mac's About.swift, hands plan H8). An app that can work somebody's PC owes them two plain answers:
// which version is this, and who made it. Both are read from the app itself (the version from the build, the maker
// from its Authenticode signature as Windows sees it), never from anything the app was told.
//
// Updates: the app asks nobody on the internet. Its Flight Deck says which version it hands out (in the socket's
// welcome, and when the app asks who it is); a newer one shows as a line in the menu and in Settings › About. The
// download is the deck's own (`/fd/clip/win-app.zip` on the address the person connected to), opened in their
// browser. Nothing installs itself.

namespace Captain.Core;

public enum UpdateState { Unknown, Same, Update, Ahead }

/// What the deck said about the app it hands out, against this copy.
public sealed class Updates
{
    public const string Product = "Captain for Windows";

    public string Mine { get; }
    /// The version the deck hands out ("" = it didn't say, or hands out none).
    public string Served { get; private set; } = "";
    public UpdateState State { get; private set; } = UpdateState.Unknown;
    public bool CanDownload { get; private set; }
    /// The deck hands out a build of its own (not just a link to a release).
    public bool ServedOwn { get; private set; }
    /// The deck's copy is signed (its own word about its own file: who signed it).
    public string ServedSigned { get; private set; } = "";
    public DateTime? CheckedAt { get; private set; }
    /// The person said "Later" for this version: the menu doesn't bring it up again (Settings still shows it).
    public string Later { get; set; } = "";

    public Updates(string mine) => Mine = mine;

    /// "0.5.0" → [0, 5]; null for anything that isn't up to four dotted numbers (so "dev" is never older or newer).
    public static int[]? Key(string? version)
    {
        var v = (version ?? "").Trim();
        if (v.Length == 0) return null;
        var parts = v.Split('.');
        if (parts.Length > 4) return null;
        var o = new List<int>();
        foreach (var p in parts)
        {
            if (p.Length == 0 || p.Length > 6 || !p.All(char.IsAsciiDigit)) return null;
            o.Add(int.Parse(p, System.Globalization.CultureInfo.InvariantCulture));
        }
        while (o.Count > 1 && o[^1] == 0) o.RemoveAt(o.Count - 1);
        return o.ToArray();
    }

    /// How *mine* stands against *served*: worked out here, not taken from the deck's word.
    public static UpdateState Compare(string mine, string served)
    {
        if (Key(mine) is not { } a || Key(served) is not { } b) return UpdateState.Unknown;
        if (a.SequenceEqual(b)) return UpdateState.Same;
        for (var i = 0; i < Math.Min(a.Length, b.Length); i++)
            if (a[i] != b[i]) return a[i] < b[i] ? UpdateState.Update : UpdateState.Ahead;
        return a.Length < b.Length ? UpdateState.Update : UpdateState.Ahead;
    }

    /// The deck's note (`welcome.app`, or `win_app` of "who am I"). Only its version is taken as said.
    public void Heard(IReadOnlyDictionary<string, object?>? note)
    {
        var said = (note != null && note.TryGetValue("version", out var v) ? v as string ?? "" : "").Trim();
        Served = Key(said) == null ? "" : said[..Math.Min(20, said.Length)];
        State = Compare(Mine, Served);
        CanDownload = note != null && note.TryGetValue("download", out var d) && d is true;
        ServedOwn = note != null && note.TryGetValue("own", out var o) && o is true;
        ServedSigned = note != null && note.TryGetValue("signed", out var s) && s is string ss ? ss[..Math.Min(120, ss.Length)] : "";
        CheckedAt = DateTime.Now;
    }

    /// Another deck, or none: what the last one said is not this one's word.
    public void Forget()
    {
        Served = "";
        State = UpdateState.Unknown;
        CanDownload = false;
        ServedOwn = false;
        ServedSigned = "";
        CheckedAt = null;
    }

    /// Newer than the deck's own build: the deck is the one behind. (Ahead of a release it only links to says
    /// nothing of the deck.)
    public bool DeckBehind => State == UpdateState.Ahead && ServedOwn;

    /// Worth a line in the menu: a newer version the person hasn't put off.
    public bool Offer => State == UpdateState.Update && CanDownload && Later != Served;

    public string Line => State switch
    {
        UpdateState.Update => $"{Product} {Served} is ready — this one is {Mine}.",
        UpdateState.Ahead => ServedOwn
            ? $"This {Product} ({Mine}) is newer than your Flight Deck's copy ({Served}): some things may not work until Flight Deck is updated."
            : $"This {Product} ({Mine}) is newer than the one your Flight Deck links to ({Served}).",
        UpdateState.Same => "This is the version your Flight Deck hands out.",
        _ => Mine == "dev" ? "A development build: it isn't compared with a released version."
            : Served.Length == 0 ? "Your Flight Deck didn't say which version it hands out." : $"Your Flight Deck hands out {Served}.",
    };

    public static string StateWord(UpdateState s) => s switch
    {
        UpdateState.Same => "same",
        UpdateState.Update => "update",
        UpdateState.Ahead => "ahead",
        _ => "",
    };

    /// The deck's own download, on the address the person connected to; never an address from a message.
    public static string? DownloadUrl(string? deck)
    {
        var b = (deck ?? "").Trim().Trim('/');
        if (!Uri.TryCreate(b, UriKind.Absolute, out var u) || u.Scheme is not ("http" or "https") || u.Host.Length == 0) return null;
        return b + "/fd/clip/win-app.zip";
    }
}

/// Who signed this copy, as Windows reads its Authenticode signature.
public sealed record AppSignature(AppSignature.Kinds Kind, string Signer = "", string Issuer = "", bool Timestamped = false)
{
    public enum Kinds
    {
        /// Signed, and Windows trusts the certificate it was signed with.
        Trusted,
        /// Signed, but with a certificate Windows doesn't trust (one made for a test, or one it can't check).
        Untrusted,
        /// Signed, but the file changed since: the signature doesn't hold.
        Broken,
        None,
    }

    public static string KindWord(Kinds k) => k switch
    {
        Kinds.Trusted => "trusted",
        Kinds.Untrusted => "untrusted",
        Kinds.Broken => "broken",
        _ => "none",
    };

    /// One line a person can act on.
    public string Words => Kind switch
    {
        Kinds.Trusted => $"Signed by {(Signer.Length == 0 ? "a publisher Windows trusts" : Signer)}.",
        Kinds.Untrusted => $"Signed by {(Signer.Length == 0 ? "a certificate Windows doesn't name" : Signer)}, but Windows doesn't trust that certificate: SmartScreen and antivirus may stop it on another PC.",
        Kinds.Broken => "Its signature doesn't match the file: something changed it after it was signed. Don't use this copy.",
        _ => "Not signed: a build made on a PC, for that PC. On another PC SmartScreen warns before it opens, and antivirus may stop it.",
    };

    /// Fit to hand to someone else: a signature Windows trusts.
    public bool FitToHandOut => Kind == Kinds.Trusted;
}

/// Opening Captain at sign-in: one value under HKCU\Software\Microsoft\Windows\CurrentVersion\Run.
public static class StartAtSignIn
{
    public const string RunKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
    public const string ValueName = "Captain for Windows";

    /// What Windows runs at sign-in: this program, quoted (its path may have spaces), with nothing after it.
    public static string ValueFor(string exe) => $"\"{exe}\"";

    /// Is *value* this program? A value left by a copy somewhere else isn't: the setting shows off, and turning it on
    /// points it here.
    public static bool IsThis(string? value, string exe)
    {
        var v = (value ?? "").Trim();
        if (v.StartsWith('"'))
        {
            var end = v.IndexOf('"', 1);
            v = end > 0 ? v[1..end] : v.Trim('"');
        }
        else
        {
            var sp = v.IndexOf(".exe ", StringComparison.OrdinalIgnoreCase);
            if (sp > 0) v = v[..(sp + 4)];
        }
        if (v.Length == 0) return false;
        try { return string.Equals(Path.GetFullPath(v), Path.GetFullPath(exe), StringComparison.OrdinalIgnoreCase); }
        catch { return false; }
    }
}
