// The agent's answer as Markdown: headings, lists, quotes, code and tables (as text), with inline bold, italic,
// code and links. Port of Markdown.swift (MD.blocks); the panel draws the blocks.

using System.Text.RegularExpressions;

namespace Captain.Core;

public static partial class Md
{
    public enum BlockKind { Heading, Paragraph, Item, Quote, Code, Rule }

    /// Level: a heading's 1…6. Marker: a list item's "•", "☐", "☑" or "1.". Indent: a list item's level.
    public sealed record Block(BlockKind Kind, string Text, int Level = 0, string Marker = "", int Indent = 0);

    public enum SpanKind { Plain, Bold, Italic, BoldItalic, Code, Link }

    public sealed record Span(SpanKind Kind, string Text, string Url = "");

    [GeneratedRegex(@"^[0-9]{1,3}[.)] ")] private static partial Regex Numbered();
    [GeneratedRegex(@"[|:\- ]")] private static partial Regex TableRuleChars();

    public static List<Block> Blocks(string text)
    {
        var o = new List<Block>();
        var para = new List<string>();
        var quote = new List<string>();
        List<string>? code = null;
        var table = new List<string>();

        void FlushPara() { if (para.Count > 0) { o.Add(new(BlockKind.Paragraph, string.Join("\n", para))); para.Clear(); } }
        void FlushQuote() { if (quote.Count > 0) { o.Add(new(BlockKind.Quote, string.Join("\n", quote))); quote.Clear(); } }
        void FlushTable() { if (table.Count > 0) { o.Add(new(BlockKind.Code, string.Join("\n", table))); table.Clear(); } }
        void FlushAll() { FlushPara(); FlushQuote(); FlushTable(); }

        foreach (var line in text.Replace("\r\n", "\n").Split('\n'))
        {
            var t = line.Trim(' ', '\t');
            if (code != null)
            {
                if (t.StartsWith("```")) { o.Add(new(BlockKind.Code, string.Join("\n", code))); code = null; }
                else code.Add(line);
                continue;
            }
            if (t.StartsWith("```")) { FlushAll(); code = new(); continue; }
            if (t.Length == 0) { FlushAll(); continue; }
            if (t.StartsWith('|'))
            {
                FlushPara(); FlushQuote();
                if (TableRuleChars().Replace(t, "").Length == 0) continue;   // the separator row
                table.Add(t);
                continue;
            }
            FlushTable();
            if (t is "---" or "***" or "___") { FlushAll(); o.Add(new(BlockKind.Rule, "")); continue; }
            if (t.StartsWith('#'))
            {
                var level = t.TakeWhile(ch => ch == '#').Count();
                if (level <= 6 && t.Length > level && t[level] == ' ')
                {
                    FlushAll();
                    o.Add(new(BlockKind.Heading, t[(level + 1)..], Level: level));
                    continue;
                }
            }
            if (t.StartsWith('>')) { FlushPara(); quote.Add(t[1..].Trim()); continue; }
            var indent = line.TakeWhile(ch => ch == ' ').Count() / 2;
            if (t.StartsWith("- ") || t.StartsWith("* ") || t.StartsWith("+ "))
            {
                FlushPara(); FlushQuote();
                var body = t[2..];
                var marker = "•";
                if (body.StartsWith("[ ] ")) { marker = "☐"; body = body[4..]; }
                else if (body.StartsWith("[x] ") || body.StartsWith("[X] ")) { marker = "☑"; body = body[4..]; }
                o.Add(new(BlockKind.Item, body, Marker: marker, Indent: indent));
                continue;
            }
            var m = Numbered().Match(t);
            if (m.Success)
            {
                FlushPara(); FlushQuote();
                o.Add(new(BlockKind.Item, t[m.Length..], Marker: m.Value.Trim(), Indent: indent));
                continue;
            }
            FlushQuote();
            para.Add(t);
        }
        if (code != null) o.Add(new(BlockKind.Code, string.Join("\n", code)));
        FlushAll();
        return o;
    }

    /// Inline marks: `code`, ***both***, **bold** / __bold__, *italic* / _italic_, [text](url). What doesn't close
    /// stays as it was written.
    public static List<Span> Inline(string s)
    {
        var o = new List<Span>();
        var plain = new System.Text.StringBuilder();
        void Flush() { if (plain.Length > 0) { o.Add(new(SpanKind.Plain, plain.ToString())); plain.Clear(); } }
        var i = 0;
        while (i < s.Length)
        {
            var ch = s[i];
            if (ch == '\\' && i + 1 < s.Length && "\\`*_[]()#+-.!|>".Contains(s[i + 1])) { plain.Append(s[i + 1]); i += 2; continue; }
            if (ch == '`')
            {
                var end = s.IndexOf('`', i + 1);
                if (end > i) { Flush(); o.Add(new(SpanKind.Code, s[(i + 1)..end])); i = end + 1; continue; }
            }
            if (ch == '[')
            {
                var close = s.IndexOf("](", i + 1, StringComparison.Ordinal);
                var end = close > i ? s.IndexOf(')', close + 2) : -1;
                if (close > i && end > close)
                {
                    Flush();
                    o.Add(new(SpanKind.Link, s[(i + 1)..close], s[(close + 2)..end]));
                    i = end + 1;
                    continue;
                }
            }
            if (ch is '*' or '_')
            {
                var run = 1;
                while (i + run < s.Length && s[i + run] == ch && run < 3) run++;
                var mark = new string(ch, run);
                // An opening mark is followed by a non-space; '_' inside a word (snake_case) isn't a mark.
                var opens = i + run < s.Length && !char.IsWhiteSpace(s[i + run]) && !(ch == '_' && i > 0 && char.IsLetterOrDigit(s[i - 1]));
                var end = opens ? s.IndexOf(mark, i + run, StringComparison.Ordinal) : -1;
                if (end > i + run && !char.IsWhiteSpace(s[end - 1]))
                {
                    Flush();
                    var kind = run == 3 ? SpanKind.BoldItalic : run == 2 ? SpanKind.Bold : SpanKind.Italic;
                    o.Add(new(kind, s[(i + run)..end]));
                    i = end + run;
                    continue;
                }
                plain.Append(mark);
                i += run;
                continue;
            }
            plain.Append(ch);
            i++;
        }
        Flush();
        return o;
    }
}
