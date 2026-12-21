// The person's voice over Captain's (the Mac's Speech.swift): Captain listens while it says how a run ended, where the
// sound is in the person's ears, and stops when they speak. What the microphone hears is partly Captain's own line
// coming back: these rules tell whose words are whose.

using System.Globalization;
using System.Text;

namespace Captain.Core.Voice;

public static class BargeIn
{
    /// Said alone, these end what is going on (the voice; a running task).
    public static readonly HashSet<string> StopWords = new()
    {
        "stop", "cancel", "stani", "prekini", "dosta", "halt", "stopp", "abbrechen",
        "arrete", "annule", "ferma", "basta", "annulla", "detente", "cancela",
    };

    /// Said with these, a stop word is still nothing but "stop".
    public static readonly HashSet<string> Fillers = new()
    {
        "ok", "okay", "please", "it", "now", "that", "this", "captain", "molim", "sad", "to", "bitte", "jetzt", "ya",
    };

    /// A line with figures in it (numbers, money, times, file names) is read out in words nobody can foretell — "50%"
    /// comes back as "fifty percent": there, more words are needed before they count.
    public static bool Figures(string line) =>
        line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
            .Any(w => w.Trim(Punctuation).Any(c => char.IsDigit(c) || "%$€£@/\\_=+.".Contains(c)));

    static readonly char[] Punctuation = ".,;:!?\"'“”‘’()[]{}…-–—".ToCharArray();

    /// How many words in a row, none of them in the line, make the person.
    public static int Run(string spoken) => Figures(spoken) ? 4 : 2;

    /// Can a recognizer listening in *locale* ("" = this PC's) tell this line's words from the person's? Only in the
    /// line's own language: another language's words would all come back as somebody else's.
    public static bool Hears(string line, string locale)
    {
        var lang = SpokenLine.Language(line);
        if (lang == null) return false;
        return LanguageOf(locale) == lang;
    }

    /// "hr-HR" → "hr"; "" → this PC's own.
    public static string LanguageOf(string locale)
    {
        try
        {
            var c = locale.Length == 0 ? CultureInfo.CurrentUICulture : CultureInfo.GetCultureInfo(locale);
            return c.TwoLetterISOLanguageName.ToLowerInvariant();
        }
        catch (CultureNotFoundException) { return locale.Split('-', '_')[0].ToLowerInvariant(); }
    }

    /// A word as a recognizer would give it whatever its case and marks: "Arrête" is "arrete".
    public static string Fold(string w)
    {
        var d = w.Normalize(NormalizationForm.FormD);
        var o = new StringBuilder(d.Length);
        foreach (var c in d)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.NonSpacingMark) continue;
            var l = char.ToLowerInvariant(c) switch { 'đ' => 'd', 'ø' => 'o', 'ł' => 'l', 'ß' => 's', var x => x };
            if (char.IsLetterOrDigit(l)) o.Append(l);
        }
        return o.ToString();
    }

    public static List<string> Words(string s) =>
        s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(Fold).Where(w => w.Length > 0).ToList();

    /// The same word, as a recognizer would hear it twice.
    public static bool Same(string a, string b)
    {
        if (a == b) return true;
        if (a.Length < 4 || b.Length < 4) return false;
        var common = 0;
        while (common < a.Length && common < b.Length && a[common] == b[common]) common++;
        return common >= 4 && Math.Abs(a.Length - b.Length) <= 3;
    }

    /// For each word heard: is it one of Captain's own (in the line being said)?
    public static bool[] Own(IReadOnlyList<string> heard, IReadOnlyList<string> spoken) =>
        heard.Select(h => spoken.Any(s => Same(h, s))).ToArray();

    /// Where the person's words begin among those heard; null when all of them are Captain's own. One odd word alone
    /// is taken for the line misheard; a stop word, or *run* in a row, is the person.
    public static int? Start(IReadOnlyList<string> heard, IReadOnlyList<string> spoken, int run = 2)
    {
        var mine = Own(heard, spoken);
        for (var i = 0; i < heard.Count; i++)
        {
            if (mine[i]) continue;
            if (StopWords.Contains(heard[i])) return i;
            if (i + run <= heard.Count && !mine.Skip(i).Take(run).Contains(true)) return i;
        }
        return null;
    }

    /// Did the person speak, going by what was heard while *spoken* was being said?
    public static bool Person(string heard, string spoken) => Start(Words(heard), Words(spoken), Run(spoken)) != null;

    /// What the person said, without Captain's own words heard before it.
    public static string Theirs(string heard, string spoken)
    {
        var raw = heard.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Where(w => Fold(w).Length > 0).ToList();
        var i = Start(raw.Select(Fold).ToList(), Words(spoken), Run(spoken));
        return i == null ? "" : string.Join(" ", raw.Skip(i.Value));
    }

    static bool OnlyStop(IReadOnlyList<string> w) =>
        w.Count > 0 && w.Count <= 3 && w.Any(StopWords.Contains) && w.All(x => StopWords.Contains(x) || Fillers.Contains(x));

    /// "Stop", "stop it", "ok stop": nothing but that. "Don't stop" and "cancel that invoice" are not it.
    public static bool IsStop(string text) => OnlyStop(Words(text));

    /// Said over Captain's voice: "stop", with at most Captain's own words (still coming in) around it.
    public static bool StopOver(string heard, string spoken)
    {
        var h = Words(heard);
        var s = Words(spoken);
        var i = Start(h, s, Run(spoken));
        if (i == null) return false;
        return OnlyStop(h.Skip(i.Value).Where(w => !s.Any(x => Same(w, x))).ToList());
    }
}

/// Listening while Captain speaks: the microphone is on only to hear the person over it.
public sealed class OverSpeech
{
    /// The microphone was turned on for this (not by the person).
    public bool Listening { get; private set; }
    /// Captain's line the person spoke over.
    public string? Over { get; private set; }

    public void Began()
    {
        Listening = true;
        Over = null;
    }

    public void Reset()
    {
        Listening = false;
        Over = null;
    }

    /// Words heard while *saying* is being said: true when they are the person's (the voice stops).
    public bool Heard(string text, string? saying)
    {
        if (!Listening || Over != null || saying == null || !BargeIn.Person(text, saying)) return false;
        Over = saying;
        return true;
    }

    /// The voice ended: true when listening is to be dropped (nobody spoke over it).
    public bool Ended(SpeakEnd why)
    {
        if (!Listening) return false;
        if (why == SpeakEnd.Voice && Over != null) return false;
        Listening = false;
        Over = null;
        return true;
    }

    /// Listening ended with *text*: the person's own words. "" when none were theirs.
    public string Done(string text)
    {
        var over = Over;
        Listening = false;
        Over = null;
        return over == null ? "" : BargeIn.Theirs(text, over);
    }
}
