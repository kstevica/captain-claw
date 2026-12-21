// The window's text in reading order, joined as the Mac's TextWalker.join does: pieces on one line joined with a
// space (none before punctuation), a blank line around a heading, the same short line twice in a row once, runs of
// spaces made one, at most one blank line in a row, a cap. A document's own text (a block) is kept as it is.

using System.Text;
using System.Text.RegularExpressions;

namespace Captain.Core;

public sealed partial class ScreenText(int cap)
{
    readonly StringBuilder _sb = new();
    (double X, double Y, double W, double H)? _last;
    bool _lastHeading;
    string _lastLine = "";
    bool _full;

    public string Text
    {
        get
        {
            var s = _sb.ToString().Trim('\n', ' ');
            return _full ? s + "\n…" : s;
        }
    }

    /// A piece of text from the window (a label, a line of a page, a heading) and where it is on screen.
    public void Add(string raw, (double X, double Y, double W, double H)? rect, bool heading = false)
    {
        if (_full) return;
        var text = Spaces().Replace(raw.Replace('\u00A0', ' ').Replace("\uFFFC", "").Replace("\r\n", "\n").Replace('\r', '\n'), " ");
        text = string.Join("\n", text.Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0));
        if (text.Length == 0) return;
        if (heading) text = "## " + text;
        if (text == _lastLine && text.Length < 200) return;   // the same label twice in a row
        if (_sb.Length == 0) Append(text);
        else if (!heading && !_lastHeading && rect is { } b && _last is { } a &&
                 Math.Abs(a.Y + a.H / 2 - (b.Y + b.H / 2)) < Math.Max(4, Math.Min(a.H, b.H) * 0.5) && b.X >= a.X)
        {
            var glue = char.IsWhiteSpace(_sb[^1]) || ".,;:!?)]}\u201D\u2019".Contains(text[0]) ? "" : " ";
            Append(glue + text);
        }
        else Append((heading || _lastHeading || _lastLine.Length == 0 ? "\n\n" : "\n") + text);
        _last = rect;
        _lastHeading = heading;
        _lastLine = text;
    }

    /// A document's or a field's text, as it is (its own lines and indents), set apart by blank lines.
    public void Block(string raw)
    {
        if (_full) return;
        var text = raw.Replace("\r\n", "\n").Replace('\r', '\n').Replace("\uFFFC", "").Trim('\n');
        if (text.Trim().Length == 0) return;
        Append((_sb.Length == 0 ? "" : "\n\n") + text);
        _last = null;
        _lastHeading = false;
        _lastLine = "";
    }

    void Append(string s)
    {
        if (_sb.Length + s.Length > cap)
        {
            _sb.Append(s.AsSpan(0, Math.Max(0, cap - _sb.Length)));
            _full = true;
            return;
        }
        _sb.Append(s);
    }

    [GeneratedRegex("[ \t]+")]
    private static partial Regex Spaces();
}
