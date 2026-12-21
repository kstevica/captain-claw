// Recordings' rules (Hands/Recording.cs): what the keyboard hook may pass on (requirement 3), how a step reads, and
// what the deck is given.

using System.Text.Json.Nodes;
using Captain.Core.Hands;
using Xunit;

namespace Captain.Core.Tests;

public class RecordingTests
{
    static RecKey? Key(int vk, bool ctrl = false, bool alt = false, bool shift = false, bool win = false, bool altGr = false, bool secret = false,
        char typed = '\0') => RecKey.Reduce(vk, ctrl, alt, shift, win, altGr, secret, typed);

    [Fact]
    public void A_character_typed_is_only_that_something_was_typed()
    {
        Assert.Equal(new RecKey(0), Key(0x51));
        Assert.Equal(new RecKey(0), Key(0x51, shift: true));
        Assert.Equal(new RecKey(0), Key(0xBA, typed: ';'));
        Assert.Null(Key(0).Value.Name);
    }

    [Fact]
    public void In_a_secret_field_nothing_of_a_key_is_passed_on()
    {
        foreach (var k in new[] { Key(0x51, secret: true), Key(0x0D, secret: true), Key(0x56, ctrl: true, secret: true, typed: 'v'),
                     Key(0x31, alt: true, shift: true, secret: true, typed: '1'), Key(0x70, secret: true), Key(0x08, ctrl: true, secret: true) })
        {
            Assert.Equal(new RecKey(0, Secret: true), k);
        }
    }

    [Fact]
    public void A_modifier_alone_and_a_windows_key_shortcut_are_never_passed_on()
    {
        foreach (var vk in new[] { 0x10, 0x11, 0x12, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C, 0x14 }) Assert.Null(Key(vk, secret: true));
        Assert.Null(Key(0x44, win: true));
        Assert.Null(Key(0x4C, win: true, secret: true));
    }

    [Fact]
    public void AltGr_types_a_character()
    {
        Assert.Equal(new RecKey(0), Key(0x51, ctrl: true, alt: true, altGr: true, typed: 'q'));
        Assert.Equal("ctrl+alt+q", Key(0x51, ctrl: true, alt: true, typed: 'q')?.Words);
    }

    [Fact]
    public void Named_keys_and_shortcuts_keep_their_names()
    {
        Assert.Equal("enter", Key(0x0D)?.Words);
        Assert.Equal("esc", Key(0x1B)?.Words);
        Assert.Equal("f5", Key(0x74)?.Words);
        Assert.Equal("pagedown", Key(0x22)?.Words);
        Assert.Equal("ctrl+shift+s", Key(0x53, ctrl: true, shift: true, typed: 's')?.Words);
        Assert.Equal("alt+f", Key(0x46, alt: true, typed: 'f')?.Words);
        Assert.Equal("ctrl+;", Key(0xBA, ctrl: true, typed: ';')?.Words);
        Assert.Equal("ctrl+7", Key(0x37, ctrl: true, typed: '7')?.Words);
        // A typed character goes with a shortcut only (a plain one is never kept).
        Assert.Equal('\0', Key(0x0D, typed: 'x')!.Value.Typed);
    }

    [Fact]
    public void Shortcuts_that_edit_the_text_belong_to_the_field()
    {
        Assert.Equal((true, true), Recording.Editing(true, false, false, "v", false));
        Assert.Equal((true, true), Recording.Editing(true, false, false, "backspace", false));
        Assert.Equal((true, false), Recording.Editing(true, false, false, "a", false));
        Assert.Equal((true, false), Recording.Editing(true, false, true, "home", false));
        Assert.Equal((true, true), Recording.Editing(true, false, true, "z", false));
        Assert.Equal((true, true), Recording.Editing(true, false, false, "b", true));
        Assert.Equal((false, false), Recording.Editing(true, false, false, "b", false));
        Assert.Equal((false, false), Recording.Editing(true, false, false, "s", false));
        Assert.Equal((false, false), Recording.Editing(true, true, false, "v", false));
        Assert.Equal((false, false), Recording.Editing(false, false, false, "v", false));
    }

    [Theory]
    [InlineData("Password", true)]
    [InlineData("Card PIN", true)]
    [InlineData("API key", true)]
    [InlineData("Verification code", true)]
    [InlineData("Lozinka", true)]
    [InlineData("pass-phrase", false)]
    [InlineData("Passphrase", true)]
    [InlineData("Name", false)]
    [InlineData("Shipping address", false)]
    [InlineData("Opinion", false)]
    [InlineData("Spinner", false)]
    [InlineData("Pinned items", false)]
    public void A_fields_name_can_say_it_is_secret(string name, bool secret) => Assert.Equal(secret, Recording.SoundsSecret(name));

    [Fact]
    public void A_step_reads_as_the_agent_will_be_told_it()
    {
        Assert.Equal("Press the button “Send”", new RecStep { Kind = "press", Role = "button", Name = "Send" }.Sentence);
        Assert.Equal("Double-click the item “Report”", new RecStep { Kind = "press", Role = "item", Name = "Report", Double = true }.Sentence);
        Assert.Equal("Untick the checkbox beside “Remember me”", new RecStep { Kind = "tick", Role = "checkbox", Near = "Remember me" }.Sentence);
        Assert.Equal("Put “Blue heron” into the text field “Name”", new RecStep { Kind = "type", Role = "text field", Name = "Name", Value = "Blue heron" }.Sentence);
        Assert.Equal("Clear the text field “Name”", new RecStep { Kind = "type", Role = "text field", Name = "Name" }.Sentence);
        Assert.Equal("A secret was typed into the secret field “Password” (not recorded)",
            new RecStep { Kind = "type", Role = "secret field", Name = "Password", Secret = true, Value = "never" }.Sentence);
        Assert.Equal("Press enter in the text field “Name”", new RecStep { Kind = "key", Key = "enter", Role = "text field", Name = "Name" }.Sentence);
        Assert.Equal("Choose the menu command File › Export", new RecStep { Kind = "menu", Path = "File › Export" }.Sentence);
        Assert.Equal("Notepad — notes.txt (Toolbar)", new RecStep { Kind = "press", App = "Notepad", Window = "notes.txt", Inside = "Toolbar" }.Place);
        Assert.Equal("", new RecStep { Kind = "open", App = "Notepad", Window = "notes.txt" }.Place);
    }

    [Fact]
    public void The_deck_is_given_a_pcs_recording_and_never_a_secrets_value()
    {
        var steps = new List<RecStep>
        {
            new() { Id = "s1", Kind = "open", App = "Fixture", Bundle = "fixture.exe" },
            new() { Id = "s2", Kind = "type", App = "Fixture", Role = "secret field", Name = "Password", Secret = true, Value = "hunter2", Ask = "before" },
            new() { Id = "s3", Kind = "select", App = "Fixture", Role = "combo box", Name = "Choice", Value = "Two", Options = { "One", "Two" }, Ask = "during" },
            new() { Id = "s4", Kind = "do", Hint = "You clicked in Fixture, window “A private title”, where nothing has a name.", Fill = true },
            new() { Id = "s5", Kind = "do", Text = "Check the total", Hint = "a hint" },
            new() { Id = "s6", Kind = "press", App = "Fixture", Role = "button", Name = "Send", Inside = "Footer", Note = "Only once" },
        };
        var body = Recording.Payload("Fill in", "About it", steps);
        var json = body.ToJsonString();
        Assert.Equal("mac", body["where"]!.GetValue<string>());
        Assert.Equal("windows", body["os"]!.GetValue<string>());
        var sent = (JsonArray)body["steps"]!;
        Assert.Equal(new[] { "s1", "s2", "s3", "s5", "s6" }, sent.Select(s => s!["id"]!.GetValue<string>()));
        Assert.DoesNotContain("hunter2", json);
        Assert.DoesNotContain("private title", json);
        Assert.DoesNotContain("a hint", json);
        var secret = (JsonObject)sent[1]!;
        Assert.True(secret["secret"]!.GetValue<bool>());
        Assert.Null(secret["value"]);
        Assert.Null(secret["ask"]);
        Assert.Equal("during", sent[2]!["ask"]!.GetValue<string>());
        Assert.Equal(2, ((JsonArray)sent[2]!["options"]!).Count);
        Assert.Equal("Check the total", sent[3]!["text"]!.GetValue<string>());
        Assert.Equal("Footer", sent[4]!["target"]!["in"]!.GetValue<string>());
        Assert.Equal("Only once", sent[4]!["note"]!.GetValue<string>());
    }

    [Fact]
    public void What_takes_a_value_and_what_is_left_to_write()
    {
        Assert.True(new RecStep { Kind = "type" }.TakesValue);
        Assert.False(new RecStep { Kind = "type", Secret = true }.TakesValue);
        Assert.True(new RecStep { Kind = "select" }.TakesValue);
        Assert.False(new RecStep { Kind = "press" }.TakesValue);
        Assert.True(new RecStep { Kind = "do", Text = "  " }.Unwritten);
        Assert.False(new RecStep { Kind = "do", Text = "Check it" }.Unwritten);
        var a = new RecStep { Kind = "select", Options = { "One" } };
        var b = a.Copy();
        b.Options.Add("Two");
        Assert.Single(a.Options);
    }
}
