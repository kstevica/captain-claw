// Live view without a window or a deck (the Mac's LiveView.checks): when two pictures are one, how a frame is made,
// and the panel's line.

using Captain.Core;
using Captain.Core.Pictures;
using Xunit;

public class LiveFramesTests
{
    static Dots Page((int X, int Y)? mark = null)
    {
        var px = new byte[96 * 64 * 4];
        Array.Fill(px, (byte)240);
        if (mark is { } m)
        {
            for (var y = m.Y; y < m.Y + 12; y++)
            for (var x = m.X; x < m.X + 12; x++)
            {
                var i = (y * 96 + x) * 4;
                px[i] = px[i + 1] = px[i + 2] = 20;
            }
        }
        return new Dots(96, 64, px);
    }

    [Fact]
    public void Two_pictures_with_nothing_changed_are_the_same() => Assert.True(LiveFrames.Same(Page(), Page()));

    [Fact]
    public void A_thing_that_moved_makes_them_two()
    {
        Assert.False(LiveFrames.Same(Page(), Page((30, 20))));
        Assert.False(LiveFrames.Same(Page((30, 20)), Page((60, 20))));
    }

    [Fact]
    public void The_first_picture_is_never_the_same_as_nothing() => Assert.False(LiveFrames.Same(null, Page()));

    [Fact]
    public void A_picture_goes_with_its_number_agent_window_pace_and_how_many_are_kept()
    {
        var f = LiveFrames.Frame(4, "scout", "Board", "Level 1", 0, 20, new byte[] { 0xFF, 0xD8, 0xFF, 0xD9 });
        Assert.Equal("frame", (string?)f["type"]);
        Assert.Equal(4, (int?)f["seq"]);
        Assert.Equal("scout", (string?)f["agent"]);
        Assert.Equal("Level 1", (string?)f["window"]);
        Assert.Equal(0.0, (double?)f["every"]);
        Assert.Equal(20, (int?)f["keep"]);
        Assert.Equal("/9j/2Q==", (string?)f["image"]);
        Assert.Equal("image/jpeg", (string?)f["image_type"]);
        Assert.Null(f["same"]);
    }

    [Fact]
    public void A_picture_in_which_nothing_changed_goes_as_a_word()
    {
        var f = LiveFrames.Frame(5, "scout", "Board", "Level 1", 1, 7, null);
        Assert.True((bool?)f["same"]);
        Assert.Null(f["image"]);
        Assert.Equal(10, (int?)f["keep"]);     // a number that isn't a choice is the usual one
    }

    [Fact]
    public void A_long_name_is_cut() => Assert.Equal(120, ((string?)LiveFrames.Frame(1, "a", new string('x', 90), new string('y', 300), 1, 10, null)["window"])!.Length);

    [Fact]
    public void Every_pace_and_size_on_offer_is_one_the_deck_knows()
    {
        Assert.Contains(0.0, LiveFrames.Paces);
        Assert.All(LiveFrames.Paces, p => Assert.InRange(p, 0, 60));
        Assert.Equal(new[] { 5, 10, 20 }, LiveFrames.Keeps);
        Assert.Equal(1.0, LiveFrames.FixPace(3));
        Assert.Equal(10, LiveFrames.FixKeep(7));
    }

    [Theory]
    [InlineData("privacy")]
    [InlineData("no_pictures")]
    [InlineData("no_agent")]
    [InlineData("failed")]
    public void What_ended_it_is_said_in_words(string why) => Assert.StartsWith("Off for this run", LiveFrames.OffWords(why));

    [Fact]
    public void The_panel_line_follows_the_last_picture()
    {
        var t0 = new DateTime(2026, 1, 1, 12, 0, 0);
        var p = new LiveFrames.Progress();
        Assert.Equal("Live view: taking the first picture…", p.Words(t0));
        p = p with { Pictures = 3, SentAt = t0, TookBefore = 1.25 };
        Assert.Equal("Live view: picture 3 sent 0.8 s ago, being described… · the one before took 1.3 s", p.Words(t0.AddSeconds(0.8)));
        p = p with { DoneAt = t0.AddSeconds(1.5) };
        Assert.Equal("Live view: picture 3 sent 4.0 s ago, described 2.5 s ago · took 1.5 s", p.Words(t0.AddSeconds(4)));
        p = p with { SameAt = t0.AddSeconds(14) };
        Assert.Equal("Live view: picture 3 sent 15 s ago, described 13 s ago · took 1.5 s · nothing changed since (looked 1.0 s ago)", p.Words(t0.AddSeconds(15)));
        p = p with { SameAt = null, LetGo = "busy" };
        Assert.EndsWith("not described (the deck was still on earlier ones)", p.Words(t0.AddSeconds(2)));
        p = p with { LetGo = "idle" };
        Assert.EndsWith("held, not described: the agent isn't reading the live view (it wakes when it does)", p.Words(t0.AddSeconds(2)));
        p = p with { Off = "privacy" };
        Assert.StartsWith("Live view. Off for this run: your privacy gate is on", p.Words(t0));
    }

    [Fact]
    public void A_long_time_is_said_in_minutes()
    {
        Assert.Equal("1 min 15 s", LiveFrames.Progress.Ago(75));
        Assert.Equal("0.0 s", LiveFrames.Progress.Ago(-1));
    }

    [Fact]
    public void What_was_chosen_in_a_line()
    {
        Assert.Equal("Off.", LiveFrames.Chosen(false, 1));
        Assert.Equal("On. A picture every second while an agent works a window.", LiveFrames.Chosen(true, 1));
        Assert.Equal("On. A picture every 0.5 s while an agent works a window.", LiveFrames.Chosen(true, 0.5));
        Assert.Equal("On. A picture as fast as they are described while an agent works a window.", LiveFrames.Chosen(true, 0));
    }
}
