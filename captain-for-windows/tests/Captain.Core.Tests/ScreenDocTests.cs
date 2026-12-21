using Captain.Core;

namespace Captain.Core.Tests;

public class ScreenDocTests
{
    static ScreenCapture Sample() => new()
    {
        AppName = "Notepad",
        AppId = "notepad.exe",
        WindowTitle = "notes.txt - Notepad",
        VisibleText = "line one\nline two",
        MoreText = "line three",
        Selection = "line two",
        CapturedAt = new DateTimeOffset(2026, 12, 21, 12, 0, 0, TimeSpan.FromHours(1)),
    };

    [Fact]
    public void The_window_comes_first_then_the_selection_then_the_text()
    {
        var md = ScreenDoc.Markdown(Sample(), screenText: true, selection: true, pointer: true);
        Assert.StartsWith("# notes.txt - Notepad\n\n- App: Notepad (notepad.exe)\n- Window: notes.txt - Notepad\n- Captured: 2026-12-21 12:00:00 +01:00\n", md);
        var sel = md.IndexOf("## Selected (what I mean)", StringComparison.Ordinal);
        var on = md.IndexOf("## On screen", StringComparison.Ordinal);
        var rest = md.IndexOf("## The rest of the window (not on screen)", StringComparison.Ordinal);
        Assert.True(sel > 0 && on > sel && rest > on);
        Assert.Contains("> line two", md);
    }

    [Fact]
    public void Text_left_out_is_left_out()
    {
        var md = ScreenDoc.Markdown(Sample(), screenText: false, selection: false, pointer: false);
        Assert.DoesNotContain("line one", md);
        Assert.DoesNotContain("Selected", md);
    }

    [Fact]
    public void No_text_says_so()
    {
        var c = Sample();
        c.VisibleText = c.MoreText = "";
        Assert.Contains("(No text could be read from this window.)", ScreenDoc.Markdown(c, true, false, false));
    }

    [Fact]
    public void The_pointer_names_its_kind_and_label()
    {
        var c = Sample();
        c.Pointer = new PointerInfo { Role = "button", Text = "Save", App = "Paint", Near = "File" };
        var md = ScreenDoc.Markdown(c, false, false, true);
        Assert.Contains("## Under the pointer\n\nButton: “Save” — in Paint\n\nAround it:\n\n> File", md);
    }

    [Fact]
    public void The_selection_file_names_where_it_came_from() =>
        Assert.Equal("# Selected in Notepad — notes.txt - Notepad\n\nline two\n", ScreenDoc.SelectionDoc(Sample()));
}
