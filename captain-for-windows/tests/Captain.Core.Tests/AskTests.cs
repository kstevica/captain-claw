using System.Text;
using System.Text.Json;
using Captain.Core;

namespace Captain.Core.Tests;

public class HoldLogicTests
{
    const int RCtrl = 0xA3, C = 0x43, LShift = 0xA0;
    static TimeSpan S(double s) => TimeSpan.FromSeconds(s);

    /// The Mac's --selftest-hold cases, with a 1 s hold.
    [Fact]
    public void Only_the_key_held_alone_long_enough_asks()
    {
        var h = new HoldLogic { Key = RCtrl, Hold = S(1) };
        var log = new List<string>();

        // A tap.
        h.See(RCtrl, true, S(0));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(0.3)));
        Assert.Equal(HoldLogic.Cue.Cancelled, h.See(RCtrl, false, S(0.3)));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(2)));

        // A shortcut: the key, then C.
        h.See(RCtrl, true, S(10));
        Assert.Equal(HoldLogic.Cue.Cancelled, h.See(C, true, S(10.2)));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(11.5)));
        Assert.Equal(HoldLogic.Cue.None, h.See(RCtrl, false, S(11.6)));

        // With Shift.
        h.See(RCtrl, true, S(20));
        Assert.Equal(HoldLogic.Cue.Cancelled, h.See(LShift, true, S(20.1)));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(22)));
        h.See(RCtrl, false, S(22));

        // A long hold: auto-repeat changes nothing; it fires once, and letting go after is a release.
        Assert.Equal(HoldLogic.Cue.Started, h.See(RCtrl, true, S(30)));
        Assert.Equal(HoldLogic.Cue.None, h.See(RCtrl, true, S(30.5)));
        Assert.InRange(h.Progress(S(30.5)), 0.49, 0.51);
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(30.9)));
        Assert.Equal(HoldLogic.Cue.Fired, h.Tick(S(31)));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(32)));
        Assert.Equal(0, h.Progress(S(32)));
        Assert.Equal(HoldLogic.Cue.Released, h.See(RCtrl, false, S(33)));
    }

    [Fact]
    public void A_key_that_is_off_never_asks()
    {
        var h = new HoldLogic { Key = 0, Hold = S(1) };
        Assert.Equal(HoldLogic.Cue.None, h.See(RCtrl, true, S(0)));
        Assert.Equal(HoldLogic.Cue.None, h.Tick(S(5)));
    }
}

public class AskTests
{
    static ScreenCapture Capture() => new()
    {
        AppName = "Notepad", AppId = "Notepad.exe", WindowTitle = "notes.txt - Notepad", VisibleText = "line one\nline two",
        Selection = "line two", SelectionFrom = "accessibility",
        Pointer = new PointerInfo { Role = "text field", Text = "", Near = "line one\nline two", X = 10.7, Y = 20 },
        CapturedAt = new DateTimeOffset(2026, 12, 21, 11, 0, 0, TimeSpan.FromHours(1)),
    };

    [Fact]
    public void The_meta_is_a_screen_ask_from_a_windows_pc()
    {
        var c = Capture();
        var meta = Ask.Meta(c, Chips.For(c), "scout", "auto", "What is this?", Ask.Label("Desk-PC"));
        var json = JsonSerializer.Serialize(meta);
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        Assert.Equal("screen", r.GetProperty("kind").GetString());
        Assert.Equal("windows", r.GetProperty("os").GetString());
        Assert.Equal("Captain for Windows on Desk-PC", r.GetProperty("browser").GetString());
        Assert.Equal("2026-12-21T10:00:00Z", r.GetProperty("captured_at").GetString());
        var screen = r.GetProperty("screen");
        Assert.Equal("Notepad.exe", screen.GetProperty("bundle").GetString());
        Assert.Equal("accessibility", screen.GetProperty("text_from").GetString());
        Assert.Equal(10, screen.GetProperty("pointer").GetProperty("x").GetInt32());

        // Chips off: no screen text, no pointer.
        meta = Ask.Meta(c, new Chips(false, true, false, false), "scout", "auto", "", "x");
        var s2 = (Dictionary<string, object?>)meta["screen"]!;
        Assert.Equal("none", s2["text_from"]);
        Assert.False(s2.ContainsKey("pointer"));
    }

    [Fact]
    public void The_parts_follow_the_chips()
    {
        var c = Capture();
        var parts = Ask.Parts(c, Chips.For(c));
        Assert.Equal(new[] { "screen", "selection" }, parts.Select(p => p.Name));
        var screen = Encoding.UTF8.GetString(parts[0].Data);
        Assert.Contains("## Selected (what I mean)", screen);
        Assert.Contains("## On screen", screen);
        Assert.Contains("# Selected in Notepad — notes.txt - Notepad", Encoding.UTF8.GetString(parts[1].Data));
        parts = Ask.Parts(c, new Chips(true, false, false, false));
        Assert.Single(parts);
        Assert.DoesNotContain("Selected", Encoding.UTF8.GetString(parts[0].Data));
    }

    [Fact]
    public void A_follow_up_names_the_folder_and_sends_nothing_again()
    {
        var meta = Ask.FollowUp("scout", "And by when?", "L", "2026-12-21-notepad", "Notepad", "notes.txt");
        Assert.Equal("ask", meta["action"]);
        Assert.Equal("2026-12-21-notepad", ((Dictionary<string, object?>)meta["follow_up"]!)["folder"]);
        Assert.Equal("windows", meta["os"]);
    }

    [Fact]
    public void Words_the_panel_shows()
    {
        Assert.Equal("Handle it", Ask.Asked("", null));
        Assert.Equal("Explain", Ask.Asked("", "Explain"));
        Assert.Equal("Explain: briefly", Ask.Asked("briefly", "Explain"));
        Assert.Equal("why?", Ask.Asked("why?", null));
        Assert.Equal("999 chars", Ask.Chars(999));
        Assert.Equal("12.3k chars", Ask.Chars(12_345));
        Assert.Equal("Connect Captain to your Flight Deck first.", Ask.CantSend(false, null, null));
        Assert.Equal("Still loading your agents — try again in a moment.", Ask.CantSend(true, null, null));
    }

    [Fact]
    public void Actions_and_the_agent_by_default()
    {
        Assert.Equal(new[] { "explain", "summarize", "reply" }, Ask.Actions(null).Select(a => a.id));
        var me = new MeInfo(new DeckUser("P", "p@x"), new MeInfo.DeckName("Deck"),
            new List<Agent> { new("Ledger", "ledger", null, "stopped"), new("Scout", "scout", null, "running") },
            new MeInfo.ScreenInfo("screen-clips", new List<ScreenAction>
            {
                new("auto", "Handle it", null, null, null), new("rewrite", "Improve", null, "h", null), new("ask", "Ask", null, null, true),
            }));
        Assert.Equal(new[] { "rewrite" }, Ask.Actions(me).Select(a => a.id));
        Assert.Equal("scout", Ask.DefaultAgent(me.agents, "")!.slug);
        Assert.Equal("ledger", Ask.DefaultAgent(me.agents, "ledger")!.slug);
        Assert.Equal("scout", Ask.DefaultAgent(me.agents, "gone")!.slug);
    }
}

public class RunLogTests
{
    static RunEvent E(string kind, string text, string? tool = null, bool? narration = null) => new(kind, text, tool, narration);

    [Fact]
    public void Lines_and_the_line_for_now()
    {
        var events = new List<RunEvent>
        {
            E("status", "Sent to Scout"),
            E("status", "Calling LLM (model) · 1,000 ctx tokens…"),
            E("activity", "Running: web_search", "web_search"),
            E("activity", "Running: web_search", "web_search"),
            E("activity", "", "pdf_extract"),
            E("activity", "Reading: screen.md", "read"),
            E("status", "Looking at the deck", narration: true),
            E("said", "also the totals"),
            E("status", "\u26A1 Calling LLM (model)"),
        };
        var log = new RunLog(events, "Scout");
        Assert.Equal("Scout is writing", log.Now);
        Assert.Equal(4, log.Steps);
        Assert.Equal("Worked through 4 steps", log.Summary);
        Assert.Equal(new[] { "Sent to Scout", "Searching the web", "Reading a PDF", "Reading: screen.md", "Looking at the deck", "also the totals" },
            log.Lines.Select(l => l.Text));
        Assert.Equal(2, log.Lines[1].Times);
        Assert.Equal("Sent — waiting for Captain", new RunLog(new List<RunEvent>(), "").Now);
        Assert.Equal("Using some tool", RunLog.ToolWords("some_tool"));
    }

    [Fact]
    public void The_log_as_text()
    {
        var start = new DateTimeOffset(2026, 12, 21, 10, 0, 0, TimeSpan.Zero);
        var events = new List<RunEvent> { E("activity", "", "web_search"), E("status", "Note", narration: true) };
        var times = new List<DateTimeOffset> { start.AddSeconds(5), start.AddSeconds(65) };
        var text = RunLog.Text("What is this?", events, times, start, "Scout", "Notepad — notes.txt", "It is **this**.", null, null, false, start.AddSeconds(70));
        Assert.StartsWith("Captain for Windows: log of a run\nAgent: Scout\nAbout: Notepad — notes.txt\n", text);
        Assert.Contains(" 0:05  Searching the web (web_search)", text);
        Assert.Contains(" 1:05  Scout: Note", text);
        Assert.Contains("Last line after 1m 05s", text);
        Assert.EndsWith("Answer:\nIt is **this**.\n", text);
    }

    [Fact]
    public void A_followed_run_keeps_what_came_and_drops_what_was_sent()
    {
        var run = new RunFollow();
        var now = DateTimeOffset.Now;
        run.Apply(new RunState("thinking", new() { E("status", "a") }, 1, "It is", false, null, null, null, null, null, null, null), now);
        run.Apply(new RunState("done", new() { E("status", "b") }, 2, null, true, "It is done.", null,
            new() { new("screen.md", 10), new("reply.md", 20), new("clip.json", 5) }, null, null, null, new() { "late" }), now);
        Assert.Equal(2, run.Events.Count);
        Assert.Equal(2, run.Times.Count);
        Assert.Equal(2, run.Next);
        Assert.Equal("", run.Live);
        Assert.Equal("It is done.", run.Answer);
        Assert.Equal(new[] { "reply.md" }, run.Files.Select(f => f.path));
        Assert.True(run.Done);
        Assert.Equal(new[] { "late" }, run.Unsaid);
    }
}

public class MarkdownTests
{
    [Fact]
    public void Blocks()
    {
        var b = Md.Blocks("# Title\n\nA para\nstill it\n\n- one\n  - [x] two\n3) three\n> quoted\n\n```\ncode\n```\n---\n| a | b |\n|---|---|\n| 1 | 2 |");
        Assert.Equal(new[] { Md.BlockKind.Heading, Md.BlockKind.Paragraph, Md.BlockKind.Item, Md.BlockKind.Item, Md.BlockKind.Item,
            Md.BlockKind.Quote, Md.BlockKind.Code, Md.BlockKind.Rule, Md.BlockKind.Code }, b.Select(x => x.Kind));
        Assert.Equal("A para\nstill it", b[1].Text);
        Assert.Equal(("☑", 1, "two"), (b[3].Marker, b[3].Indent, b[3].Text));
        Assert.Equal("3)", b[4].Marker);
        Assert.Equal("| a | b |\n| 1 | 2 |", b[8].Text);   // the separator row goes
    }

    [Fact]
    public void Inline()
    {
        var s = Md.Inline("A **bold** and *it* with `x*y` and [a link](https://example.com) but snake_case_name and 2 * 3 * 4.");
        Assert.Equal(new[] { Md.SpanKind.Plain, Md.SpanKind.Bold, Md.SpanKind.Plain, Md.SpanKind.Italic, Md.SpanKind.Plain,
            Md.SpanKind.Code, Md.SpanKind.Plain, Md.SpanKind.Link, Md.SpanKind.Plain }, s.Select(x => x.Kind));
        Assert.Equal("https://example.com", s[7].Url);
        Assert.Equal(" but snake_case_name and 2 * 3 * 4.", s[8].Text);
    }
}

public class PrefsTests
{
    [Theory]
    [InlineData("localhost:25080", "http://localhost:25080")]
    [InlineData("  https://deck.example.com/// ", "https://deck.example.com")]
    [InlineData("", null)]
    [InlineData("ftp://x", null)]
    [InlineData("http://", null)]
    public void Deck_addresses_are_made_usable(string typed, string? want) => Assert.Equal(want, Prefs.CleanDeckUrl(typed));

    [Fact]
    public void Odd_settings_go_back_to_the_defaults()
    {
        var path = Path.Combine(Path.GetTempPath(), "captain-prefs-" + Guid.NewGuid() + ".json");
        try
        {
            File.WriteAllText(path, """{"HoldKey":"fn","HoldSeconds":9,"Screenshot":"all","TextSize":40,"PanelHeight":100,"DeckUrl":"nope://"}""");
            var p = Prefs.Load(path);
            Assert.Equal(("rctrl", 5.0, "off", 13.0, 360.0, Prefs.DefaultDeck), (p.HoldKey, p.HoldSeconds, p.Screenshot, p.TextSize, p.PanelHeight, p.DeckUrl));
            p.HoldKey = "rshift";
            p.Save(path);
            Assert.Equal(0xA1, Prefs.Load(path).KeyVk);
            Assert.Equal("right Shift", Prefs.Load(path).KeyShort);
        }
        finally { File.Delete(path); }
    }
}
