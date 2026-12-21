// What Captain says aloud (the Mac's Speech.swift, hands plan H7d): while the agent works on a task the person asked by
// voice, what it is doing (the agent's own words between its steps); when the task ends, or waits for their answer
// on the PC, one short sentence, two at most — not the whole answer: that stays in the panel. Pure text rules; the
// voice itself is Captain.Windows/Voice.

using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Captain.Core.Voice;

/// When the end of a run (or its question) is said aloud.
public static class SpeakMode
{
    public const string Never = "never", Voice = "voice", Always = "always";

    public static readonly (string Id, string Label)[] All =
    {
        (Never, "Never"), (Voice, "When I asked by voice"), (Always, "Always"),
    };

    public static bool Speaks(string mode, bool askedByVoice) => mode switch
    {
        Never => false,
        Always => true,
        _ => askedByVoice,
    };
}

/// Whose voice says it.
public static class SpeakWith
{
    public const string Deck = "deck", Pc = "pc";

    public static readonly (string Id, string Label)[] All =
    {
        (Deck, "Flight Deck's, when it has one"), (Pc, "This PC's"),
    };
}

/// When Captain listens for the task.
public static class VoiceMode
{
    public const string Off = "off", Button = "button", Auto = "auto";

    public static readonly (string Id, string Label)[] All =
    {
        (Off, "Off"), (Button, "When I hold the key or click the mic"), (Auto, "Whenever Captain opens"),
    };

    /// Captain was opened (*held*: with the held key): does it listen at once?
    public static bool Listens(string mode, bool held) => mode == Auto || (mode == Button && held);
}

/// How a line ended.
public enum SpeakEnd { Finished, Esc, Voice, Replaced, Closed, Failed }

/// What is said: plain words, one short sentence, two at most.
public static class SpokenLine
{
    public const int Limit = 110;

    static string Sub(string s, string pattern, string with, RegexOptions o = RegexOptions.None) =>
        Regex.Replace(s, pattern, with, o | RegexOptions.CultureInvariant);

    /// The text as it would be read aloud: no markup, code, tables, links or pictures.
    public static string Plain(string text)
    {
        var s = text.Replace("\r\n", "\n");
        s = Sub(s, @"```[\s\S]*?(```|$)", " ");                                   // code blocks
        s = Sub(s, @"^[ \t]*\|.*$", " ", RegexOptions.Multiline);                  // table rows
        s = Sub(s, @"!\[[^\]]*\]\([^)]*\)", " ");                                  // pictures
        s = Sub(s, @"\[([^\]]+)\]\([^)]*\)", "$1");                                // links: their words
        s = Sub(s, @"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>\n]*)?/?>", " ");            // tags (not "<2 s" … ">5 s")
        s = Sub(s, @"\b(?:https?|vfs|file)://\S+", " ");                           // bare addresses
        s = Sub(s, @"^[ \t]{0,3}#{1,6}[ \t]+", "", RegexOptions.Multiline);        // headings
        s = Sub(s, @"^[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]+", "", RegexOptions.Multiline);   // list marks
        s = Sub(s, @"^[ \t]*>+[ \t]?", "", RegexOptions.Multiline);                // quotes
        s = Sub(s, @"^[ \t]*(?:[-*_][ \t]*){3,}$", " ", RegexOptions.Multiline);   // rules
        s = Sub(s, @"(\*\*|__|~~|`)", "");
        s = Sub(s, @"(?<![\w*])\*(?=\S)|(?<=\S)\*(?![\w*])", "");                  // *emphasis*
        s = Sub(s, @"⟦([A-Za-z]+)_(\d+)(?::\d+)?⟧", "$1 $2");                      // a hidden name's token
        s = NoPictures(s);
        // A heading or a list item is its own sentence.
        s = Sub(s, @"([^\s.!?:;,…])[ \t]*\n+", "$1. ");
        return Words(s);
    }

    static string Words(string s) => string.Join(" ", s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

    /// Signs shown as pictures: ✅, and ✔︎ or 1 when a picture is asked for (✔️, 1️⃣).
    static string NoPictures(string s)
    {
        var runes = s.EnumerateRunes().ToList();
        var kept = new StringBuilder(s.Length);
        for (var i = 0; i < runes.Count; i++)
        {
            var v = runes[i].Value;
            var asPicture = i + 1 < runes.Count && runes[i + 1].Value == 0xFE0F;
            if (Picture(v) || asPicture || v is 0xFE0F or 0x200D or 0x20E3 || v is >= 0xE0020 and <= 0xE007F) continue;
            kept.Append(runes[i].ToString());
        }
        return kept.ToString();
    }

    /// Shown as a picture by itself (Unicode's Emoji_Presentation, near enough).
    static bool Picture(int v) => v is >= 0x1F000 and <= 0x1FAFF
        || v is 0x231A or 0x231B or (>= 0x23E9 and <= 0x23EC) or 0x23F0 or 0x23F3 or 0x25FD or 0x25FE or 0x2614 or 0x2615
        || v is (>= 0x2648 and <= 0x2653) or 0x267F or 0x2693 or 0x26A1 or 0x26AA or 0x26AB or 0x26BD or 0x26BE or 0x26C4
        || v is 0x26C5 or 0x26CE or 0x26D4 or 0x26EA or 0x26F2 or 0x26F3 or 0x26F5 or 0x26FA or 0x26FD or 0x2705 or 0x270A
        || v is 0x270B or 0x2728 or 0x274C or 0x274E or (>= 0x2753 and <= 0x2755) or 0x2757 or (>= 0x2795 and <= 0x2797)
        || v is 0x27B0 or 0x27BF or 0x2B1B or 0x2B1C or 0x2B50 or 0x2B55;

    /// Words that end a sentence with a dot and aren't its end.
    static readonly HashSet<string> Shortened = new(StringComparer.OrdinalIgnoreCase)
    {
        "e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "st", "no", "approx", "incl", "npr", "tj", "itd", "sl", "br",
        "z.b", "bzw", "usw", "ca",
    };

    /// The sentences of plain text: a sentence ends at . ! ? or … where the next one begins with a capital, a figure
    /// or a quote — not after a short word like "e.g." or one letter.
    public static List<string> Sentences(string s)
    {
        var o = new List<string>();
        var start = 0;
        for (var i = 0; i < s.Length; i++)
        {
            if (s[i] is not ('.' or '!' or '?' or '…')) continue;
            var end = i + 1;
            while (end < s.Length && s[end] is '.' or '!' or '?' or '…' or '"' or '\'' or '”' or '’' or ')' or '»') end++;
            if (end >= s.Length) break;
            if (!char.IsWhiteSpace(s[end])) continue;
            var next = end;
            while (next < s.Length && char.IsWhiteSpace(s[next])) next++;
            if (next >= s.Length) break;
            var c = s[next];
            if (!(char.IsUpper(c) || char.IsDigit(c) || c is '"' or '“' or '„' or '\'' or '(' or '«' or '¿' or '¡')) continue;
            if (s[i] == '.')
            {
                var w = i;
                while (w > start && !char.IsWhiteSpace(s[w - 1])) w--;
                var word = s[w..i].TrimStart('(', '"', '“');
                if (word.Length == 1 && char.IsLetter(word[0]) || Shortened.Contains(word)) continue;
            }
            Add(s[start..end]);
            start = next;
            i = next - 1;
        }
        Add(s[start..]);
        return o;

        void Add(string part)
        {
            part = part.Trim();
            if (part.Length > 0) o.Add(part);
        }
    }

    /// What is heard is for knowing how it went; the person reads the rest. No asides, and a file by its name.
    static List<string> Brief(string text)
    {
        // "Here is what changed:" before a list or a table ends there.
        var s = Plain(Sub(text, @":([*_]*)[ \t]*\r?\n", ".$1\n"));
        s = Sub(s, @"\s*\([^()]*\)", "");
        s = Sub(s, @"(?<![\w/.~])(?:~/(?:[^\s/]+/)*|/(?:[^\s/]+/)+)([^\s/]*\w[^\s/]*)/?", "$1");
        return Sentences(s).Select(x => x.EndsWith(':') ? x[..^1] + "." : x).ToList();
    }

    /// Words that turn round what was said before them: "Saved — but in another folder" isn't "Saved".
    static readonly HashSet<string> Turns = new()
    {
        "but", "except", "though", "although", "however", "yet", "only", "not", "unless", "without", "still",
        "ali", "osim", "no", "samo", "iako", "međutim", "ipak", "bez", "nego", "još",
    };

    static bool TurnsRound(string s)
    {
        var first = new string(s.SkipWhile(c => !char.IsLetter(c)).TakeWhile(char.IsLetter).ToArray());
        return Turns.Contains(first.ToLowerInvariant());
    }

    /// One sentence in *limit* characters: its first part where it has one that stands by itself, else as many words
    /// as fit.
    static string Cut(string s, int limit)
    {
        if (s.Length <= limit) return s;
        var head = s[..limit];
        var breaks = new[] { " — ", " – ", "; ", ": " }
            .Select(b => (At: head.LastIndexOf(b, StringComparison.Ordinal), Len: b.Length))
            .Where(b => b.At >= 0).OrderByDescending(b => b.At);
        foreach (var b in breaks)
            if (b.At >= 12 && !TurnsRound(s[(b.At + b.Len)..])) return head[..b.At] + ".";
        var words = head;
        var sp = words.LastIndexOf(' ');
        if (sp > limit / 2) words = words[..sp];
        return words.Trim(' ', ',', ';', ':', '–', '—', '-') + "…";
    }

    /// The beginning of *text*: one short sentence, two when both are short. A question the text ends with waits for
    /// the person, so it comes second. *Whole* when that is all of it.
    public static (string Line, bool Whole) Short(string text, int limit = Limit)
    {
        var all = Brief(text);
        if (all.Count == 0) return ("", true);
        var first = all[0];
        var line = Cut(first, limit);
        if (all.Count == 1) return (line, line == first);
        var asks = all[^1].EndsWith('?') && all[^1].Length <= 80 ? all[^1] : null;
        var second = asks ?? all[1];
        if (line == first && (line.Length + second.Length + 1 <= (asks == null ? limit : limit + 50) || TurnsRound(second)))
        {
            line += " " + (asks ?? Cut(second, Math.Max(60, limit - line.Length)));
            return (line, all.Count == 2 && !line.EndsWith('…'));
        }
        return (line, false);
    }

    /// The language a line is in ("en", "hr"), when it can be told.
    public static string? Language(string text) => text.Length < 12 ? null : Languages.Tell(text);

    /// The line for a run that ended; null when there is nothing to say.
    public static string? Done(string answer, string? error, Receipt? receipt = null)
    {
        var said = Short(answer);
        if (said.Line.Length > 0) return said.Line;
        var why = Short(error ?? "", 90).Line;
        if (why.Length > 0) return "It didn't work. " + why;
        // "Done" is said of work that was counted, or where nothing counts it.
        if (error == null && receipt is { acted: 0 }) return receipt.text + ".";
        return error == null ? "Done." : null;
    }

    /// The line for what the agent says it is doing; null when there is nothing to say aloud.
    public static string? Step(string text)
    {
        // The newest of it: what was found can be read, what is being done is for hearing.
        var all = Brief(text);
        if (all.Count == 0) return null;
        var both = string.Join(" ", all);
        var line = all.Count <= 2 && both.Length <= 70 ? both : Cut(all[^1], 80);
        return line.Any(char.IsLetter) ? line : null;
    }

    /// The line for a question waiting on the PC (its title).
    public static string Question(string title)
    {
        // A question said aloud invites a spoken yes: say how it is answered.
        var q = Short(title, 90).Line;
        return q.Length == 0 ? "Captain needs your answer on the PC." : q + " Click your answer on the PC.";
    }
}

/// Which language a line is in, from its most common words. Windows has no recognizer for that in reach of a desktop
/// app the way macOS has NLLanguageRecognizer: this knows the languages Captain is spoken to in most, and says
/// nothing when it isn't sure.
public static class Languages
{
    static readonly (string Code, HashSet<string> Words)[] Common =
    {
        ("en", Set("the and is are was were to of in on for with that this it be have has had not you your we they he she at by from or but an as do did will would can there their what which one all so if no")),
        ("hr", Set("je su sam smo ste i u na za se da ne od do iz s sa kao što to ali ili ako jer im mi ih ga li kako koji koja koje gdje još već bi biti bilo sve ovo ova taj")),
        ("de", Set("der die das und ist sind war nicht ein eine zu von mit auf für den dem des ich sie es wir ihr auch als an aus bei nach wie noch")),
        ("fr", Set("le la les et est sont un une des du de pas que qui dans pour sur avec ce cette il elle nous vous au aux par plus ne se")),
        ("es", Set("el la los las y es son un una de del en que no por para con se lo su al como más pero este esta está")),
        ("it", Set("il lo la gli le e è sono un una di del della che non per con si da in al come più ma questo questa")),
        ("pt", Set("o a os as e é são um uma de do da em que não por para com se no na ao mais mas este esta está")),
        ("nl", Set("de het een en is zijn niet van in op met voor dat die te er ook als aan bij naar maar dit wat")),
    };

    static HashSet<string> Set(string words) => new(words.Split(' '));

    public static string? Tell(string text)
    {
        var words = Regex.Matches(text.ToLower(CultureInfo.InvariantCulture), @"\p{L}+").Select(m => m.Value).ToList();
        if (words.Count < 3) return null;
        var scores = Common.Select(l => (l.Code, Hits: words.Count(l.Words.Contains))).OrderByDescending(x => x.Hits).ToList();
        var best = scores[0];
        var next = scores[1].Hits;
        // Sure enough: several of its words, a fair share of the line, and clearly more than any other language.
        if (best.Hits < 2 || best.Hits < words.Count * 0.15 || best.Hits < next * 1.5 + 1) return null;
        return best.Code;
    }
}
