// What the ask captures, and screen.md: what the agent reads first. Port of ScreenCapture and ScreenDoc (Mac).

using System.Globalization;

namespace Captain.Core;

public sealed class PointerInfo
{
    public string Role = "";
    public string Text = "";
    public string App = "";
    public string Near = "";      // the text around it
    public double X, Y;
}

public sealed class ScreenCapture
{
    public string AppName = "";
    public string AppId = "";          // the program file (notepad.exe), Windows' answer to a bundle id
    public int Pid;
    public IntPtr Hwnd;
    public string WindowTitle = "";
    public string Url = "";
    public string Selection = "";
    public string SelectionFrom = "";  // "accessibility" | "copy"
    public string VisibleText = "";
    public string MoreText = "";       // the rest of the window or document, not on screen
    public string TextFrom = "accessibility";   // "accessibility" | "ocr" | "none"
    public PointerInfo? Pointer;
    public byte[]? Screenshot;         // PNG
    public int ShotWidth, ShotHeight;
    public DateTimeOffset CapturedAt = DateTimeOffset.Now;
    public List<string> Notes = new();
    public Dictionary<string, int> Timings = new();

    public bool HasText => VisibleText.Length > 0 || MoreText.Length > 0;
}

public static class ScreenDoc
{
    public static string Markdown(ScreenCapture c, bool screenText, bool selection, bool pointer)
    {
        var o = new List<string>();
        var title = c.WindowTitle.Length == 0 ? c.AppName : c.WindowTitle;
        o.Add("# " + (title.Length == 0 ? "Screen" : title));
        o.Add("");
        if (c.AppName.Length > 0) o.Add($"- App: {c.AppName}" + (c.AppId.Length == 0 ? "" : $" ({c.AppId})"));
        if (c.WindowTitle.Length > 0 && c.WindowTitle != c.AppName) o.Add($"- Window: {c.WindowTitle}");
        if (c.Url.Length > 0) o.Add($"- Address: {c.Url}");
        o.Add("- Captured: " + c.CapturedAt.ToString("yyyy-MM-dd HH:mm:ss zzz", CultureInfo.InvariantCulture));
        if (screenText && c.TextFrom == "ocr") o.Add("- The text below was read from the screen image (OCR) — the app doesn't share it.");
        if (selection && c.Selection.Length > 0) o.AddRange(new[] { "", "## Selected (what I mean)", "", Quote(c.Selection) });
        if (pointer && c.Pointer is { } p && !(p.Text.Length == 0 && p.Near.Length == 0))
        {
            o.AddRange(new[] { "", "## Under the pointer", "" });
            var line = p.Role.Length == 0 ? "" : CapitalizedFirst(p.Role) + ": ";
            line += p.Text.Length == 0 ? "(no label)" : "“" + p.Text + "”";
            if (p.App.Length > 0 && p.App != c.AppName) line += " — in " + p.App;
            o.Add(line);
            if (p.Near.Length > 0) o.AddRange(new[] { "", "Around it:", "", Quote(p.Near) });
        }
        if (screenText)
        {
            if (c.VisibleText.Length > 0) o.AddRange(new[] { "", "## On screen", "", c.VisibleText });
            if (c.MoreText.Length > 0) o.AddRange(new[] { "", "## The rest of the window (not on screen)", "", c.MoreText });
            if (!c.HasText) o.AddRange(new[] { "", "(No text could be read from this window.)" });
        }
        return string.Join("\n", o) + "\n";
    }

    public static string SelectionDoc(ScreenCapture c)
    {
        var head = "# Selected in " + (c.AppName.Length == 0 ? "the app" : c.AppName);
        if (c.WindowTitle.Length > 0 && c.WindowTitle != c.AppName) head += " — " + c.WindowTitle;
        return head + "\n\n" + c.Selection + "\n";
    }

    static string Quote(string s) => string.Join("\n", s.Split('\n').Select(l => "> " + l.TrimEnd('\r')));

    static string CapitalizedFirst(string s) => s.Length == 0 ? s : char.ToUpperInvariant(s[0]) + s[1..];
}
