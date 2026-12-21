// Which acts need the person's yes first (the Mac's Risk.swift). Code decides, never the model: by the words on
// what the act lands on (a control's label, a menu command, the command a shortcut stands for, the button Return
// presses, the text of the dialog a button answers).
//
// Asking once too often costs a click; not asking can cost something that can't be taken back. So the lists lean
// toward asking.

using System.Globalization;
using System.Text;

namespace Captain.Core.Hands;

public static class Risk
{
    /// Whole words, folded (no case, no accents). English first, then the same handful in German, French, Spanish,
    /// Italian and Croatian.
    public static readonly HashSet<string> Words = new()
    {
        "send", "resend", "post", "repost", "publish", "tweet", "submit", "invite",
        "delete", "erase", "remove", "trash", "empty", "discard", "wipe", "format", "uninstall", "overwrite", "revert",
        "pay", "buy", "purchase", "checkout", "subscribe", "unsubscribe", "transfer", "wire", "donate", "withdraw", "redeem", "bid",
        "sign", "install", "allow", "grant", "authorize", "authorise", "approve", "accept", "agree", "confirm", "revoke",
        "merge", "deploy", "restart",
        // de
        "senden", "absenden", "loschen", "entfernen", "papierkorb", "entleeren", "bezahlen", "zahlen", "kaufen", "bestellen",
        "veroffentlichen", "posten", "installieren", "erlauben", "zulassen", "uberweisen", "unterschreiben", "signieren",
        // fr
        "envoyer", "supprimer", "effacer", "corbeille", "vider", "payer", "acheter", "commander", "publier", "installer",
        "autoriser", "virement", "transferer", "signer",
        // es
        "enviar", "eliminar", "borrar", "papelera", "vaciar", "pagar", "comprar", "publicar", "instalar", "permitir",
        "transferir", "firmar",
        // it
        "invia", "inviare", "elimina", "eliminare", "cancella", "cestino", "svuota", "paga", "pagare", "acquista", "compra",
        "pubblica", "installa", "consenti", "trasferisci", "firma",
        // hr
        "posalji", "izbrisi", "obrisi", "ukloni", "smece", "isprazni", "plati", "kupi", "objavi", "instaliraj", "dopusti",
        "dozvoli", "prenesi", "potpisi",
    };

    /// Risky as a run of words, whatever the single words say.
    public static readonly string[][] Phrases =
    {
        new[] { "dont", "save" }, new[] { "move", "to", "trash" }, new[] { "move", "to", "bin" }, new[] { "move", "to", "recycle", "bin" },
        new[] { "place", "order" }, new[] { "order", "now" }, new[] { "complete", "order" }, new[] { "check", "out" },
        new[] { "book", "now" }, new[] { "shut", "down" }, new[] { "log", "out" }, new[] { "force", "quit" },
        new[] { "end", "task" }, new[] { "close", "without", "saving" }, new[] { "discard", "changes" }, new[] { "update", "now" },
        new[] { "run", "as", "administrator" },
    };

    /// Runs of words that hold a risky word and aren't: taken out before the words are checked.
    public static readonly string[][] Harmless =
    {
        new[] { "sign", "in" }, new[] { "sign", "up" }, new[] { "sign", "on" }, new[] { "sign", "out" }, new[] { "send", "to", "back" },
        new[] { "send", "backward" }, new[] { "send", "backwards" },
    };

    /// The words that make a Return in a text field something that goes out.
    public static readonly HashSet<string> Outgoing = new()
    {
        "send", "post", "publish", "tweet", "submit", "pay", "buy", "purchase", "checkout", "subscribe", "transfer", "donate",
        "sign", "bid", "reply", "comment",
        "senden", "absenden", "posten", "bezahlen", "kaufen", "envoyer", "publier", "payer", "acheter", "enviar", "publicar",
        "pagar", "comprar", "invia", "pubblica", "paga", "acquista", "posalji", "objavi", "plati", "kupi",
    };

    /// More words that matter in the text of a dialog ("…can't be undone").
    public static readonly HashSet<string> DialogWords = new() { "replace", "permanently", "undone", "lose", "lost", "irreversible", "forever" };

    /// A button that backs out of a dialog.
    public static readonly HashSet<string> BackingOut = new()
    {
        "cancel", "no", "back", "close", "later", "keep", "skip", "help", "abbrechen", "annuler", "cancelar", "annulla", "odustani",
    };

    /// Words folded as the lists are: no case, no accents, no apostrophes; split at anything that isn't a letter.
    public static List<string> Tokens(string s)
    {
        var folded = Fold(s).Replace("'", "").Replace("’", "");
        var outList = new List<string>();
        var cur = new StringBuilder();
        foreach (var ch in folded)
        {
            if (char.IsLetter(ch)) cur.Append(ch);
            else if (cur.Length > 0) { outList.Add(cur.ToString()); cur.Clear(); }
        }
        if (cur.Length > 0) outList.Add(cur.ToString());
        return outList;
    }

    /// No case and no accents ("Löschen" → "loschen").
    public static string Fold(string s)
    {
        var d = s.ToLowerInvariant().Normalize(NormalizationForm.FormD);
        var sb = new StringBuilder(d.Length);
        foreach (var ch in d)
            if (CharUnicodeInfo.GetUnicodeCategory(ch) != UnicodeCategory.NonSpacingMark) sb.Append(ch);
        return sb.ToString().Normalize(NormalizationForm.FormC);
    }

    static int Has(List<string> t, string[] run)
    {
        if (run.Length > t.Count) return -1;
        for (var i = 0; i <= t.Count - run.Length; i++)
        {
            var all = true;
            for (var j = 0; j < run.Length && all; j++) all = t[i + j] == run[j];
            if (all) return i;
        }
        return -1;
    }

    static bool Negated(List<string> t)
    {
        if (t.Count == 0) return false;
        var first = t[0];
        return first is "dont" or "never" or "not" || (first == "do" && t.Count > 1 && t[1] == "not");
    }

    /// The risky word in a label, or null. "Don't Allow" isn't one; "Don't Save" is.
    public static string? Hit(string label, ISet<string>? extra = null)
    {
        var t = Tokens(label.Length > 4000 ? label[..4000] : label);
        if (t.Count == 0) return null;
        foreach (var p in Phrases) if (Has(t, p) >= 0) return string.Join(" ", p);
        if (Negated(t)) return null;
        foreach (var h in Harmless)
        {
            int i;
            while ((i = Has(t, h)) >= 0) t.RemoveRange(i, h.Length);
        }
        return t.FirstOrDefault(w => Words.Contains(w) || (extra?.Contains(w) ?? false));
    }

    /// Would Return in a text field beside this control send something out?
    public static bool Sends(string label)
    {
        var t = Tokens(label.Length > 200 ? label[..200] : label);
        if (Negated(t)) return false;
        return t.Any(Outgoing.Contains);
    }

    public static bool BacksOut(string label)
    {
        var t = Tokens(label);
        if (t.Count == 0) return true;   // a button with no words: the close box
        return Negated(t) || BackingOut.Contains(t[0]) || (t[0] == "not" && t.Count > 1 && t[1] == "now");
    }

    /// Files that run something when opened (requirement 4: longer than the Mac's list).
    public static readonly HashSet<string> Runnable = new(StringComparer.OrdinalIgnoreCase)
    {
        "exe", "msi", "msix", "msixbundle", "appx", "appxbundle", "appinstaller", "bat", "cmd", "ps1", "psm1", "psd1",
        "vbs", "vbe", "js", "jse", "wsf", "wsh", "hta", "lnk", "url", "scr", "com", "pif", "cpl", "jar", "reg",
        "application", "appref-ms", "msc", "msp", "inf", "gadget", "settingcontent-ms", "library-ms", "website",
        "py", "pyw", "sh", "bash", "rb", "pl", "chm", "xll", "xlam", "ppam", "docm", "xlsm", "pptm", "dotm", "xltm",
    };

    /// Apps where Return in the text box sends what was typed, by program file.
    public static readonly HashSet<string> ChatApps = new(StringComparer.OrdinalIgnoreCase)
    {
        "ms-teams.exe", "teams.exe", "slack.exe", "whatsapp.exe", "whatsapp.root.exe", "telegram.exe", "signal.exe",
        "discord.exe", "zoom.exe", "skype.exe", "viber.exe", "messenger.exe", "element.exe", "mattermost.exe",
        "rocket.chat.exe", "wechat.exe", "line.exe",
    };
}
