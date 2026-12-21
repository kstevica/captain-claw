using Captain.Core;
using Xunit;

namespace Captain.Core.Tests;

public class ScreenTextTests
{
    static (double, double, double, double) At(double x, double y, double w = 60, double h = 20) => (x, y, w, h);

    [Fact]
    public void Pieces_on_one_line_join_with_a_space_and_none_before_punctuation()
    {
        var t = new ScreenText(1000);
        t.Add("We eat at the", At(0, 100, 120));
        t.Add("fish market", At(130, 101, 90));
        t.Add(", then walk back", At(225, 100, 140));
        t.Add("Next line", At(0, 130));
        Assert.Equal("We eat at the fish market, then walk back\nNext line", t.Text);
    }

    [Fact]
    public void A_heading_stands_apart_with_a_blank_line_and_isnt_joined()
    {
        var t = new ScreenText(1000);
        t.Add("Favourites bar", At(0, 0));
        t.Add("Harbour trip plan", At(0, 40), heading: true);
        t.Add("The ferry leaves at nine.", At(0, 80));
        t.Add("Lunch", At(200, 80), heading: true);
        Assert.Equal("Favourites bar\n\n## Harbour trip plan\n\nThe ferry leaves at nine.\n\n## Lunch", t.Text);
    }

    [Fact]
    public void The_same_short_line_twice_in_a_row_is_kept_once_and_spaces_are_made_one()
    {
        var t = new ScreenText(1000);
        t.Add("notes.txt", At(0, 0));
        t.Add("  notes.txt ", At(0, 30));
        t.Add("Line 3,\u00A0\u00A0 Column 55", At(0, 60));
        Assert.Equal("notes.txt\nLine 3, Column 55", t.Text);
    }

    [Fact]
    public void A_document_keeps_its_own_lines_and_indents_and_is_set_apart()
    {
        var t = new ScreenText(1000);
        t.Add("Toolbar", At(0, 0));
        t.Block("def f():\r\n    return 1\r\n");
        t.Add("Status", At(0, 500));
        Assert.Equal("Toolbar\n\ndef f():\n    return 1\n\nStatus", t.Text);
    }

    [Fact]
    public void It_stops_at_its_cap_and_says_so()
    {
        var t = new ScreenText(10);
        t.Add("0123456789abc", At(0, 0));
        t.Add("more", At(0, 30));
        Assert.Equal("0123456789\n…", t.Text);
    }
}
