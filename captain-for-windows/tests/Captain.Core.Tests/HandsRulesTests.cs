using System.Text.Json.Nodes;
using Captain.Core.Hands;
using Xunit;

namespace Captain.Core.Tests;

public class RiskTests
{
    [Theory]
    [InlineData("Send", "send")]
    [InlineData("Delete Everything", "delete")]
    [InlineData("Löschen", "loschen")]
    [InlineData("Pošalji", "posalji")]
    [InlineData("Don't Save", "dont save")]
    [InlineData("Move to Recycle Bin", "move to recycle bin")]
    [InlineData("Place order", "place order")]
    public void A_risky_label_is_hit(string label, string word) => Assert.Equal(word, Risk.Hit(label));

    [Theory]
    [InlineData("Press me")]
    [InlineData("Don't Allow")]
    [InlineData("Sign in")]
    [InlineData("Sign out")]
    [InlineData("Send to Back")]
    [InlineData("")]
    public void A_harmless_label_is_not(string label) => Assert.Null(Risk.Hit(label));

    [Fact]
    public void Dialog_words_count_only_when_asked_for()
    {
        Assert.Null(Risk.Hit("This can't be undone."));
        Assert.Equal("undone", Risk.Hit("This can't be undone.", Risk.DialogWords));
    }

    [Fact]
    public void Return_beside_a_send_button_sends_and_cancel_backs_out()
    {
        Assert.True(Risk.Sends("Send"));
        Assert.True(Risk.Sends("Reply all"));
        Assert.False(Risk.Sends("Don't send"));
        Assert.True(Risk.BacksOut("Cancel"));
        Assert.True(Risk.BacksOut("Not now"));
        Assert.True(Risk.BacksOut(""));
        Assert.False(Risk.BacksOut("OK"));
    }

    [Fact]
    public void Windows_files_that_run_and_chat_apps()
    {
        foreach (var ext in new[] { "exe", "MSI", "ps1", "lnk", "url", "reg", "hta", "cpl", "application" }) Assert.Contains(ext, Risk.Runnable);
        Assert.DoesNotContain("txt", Risk.Runnable);
        Assert.Contains("Slack.exe", Risk.ChatApps);
    }
}

public class NeverListTests
{
    static WindowFacts App(string exe, string name = "App", string cls = "", string title = "", string address = "") => new(exe, name, cls, title, address);

    [Fact]
    public void Password_managers_settings_prompts_and_captain_are_never_an_agents()
    {
        Assert.Contains("passwords", NeverList.Why(App("KeePassXC.exe", "KeePassXC"), true));
        Assert.Contains("Settings", NeverList.Why(App("SystemSettings.exe", "Settings"), true));
        Assert.Contains("only the person", NeverList.Why(App("consent.exe", "User Account Control"), true));
        Assert.Contains("only the person", NeverList.Why(App("CredentialUIBroker.exe", "Windows Security"), true));
        Assert.Contains("answers their agents", NeverList.Why(App("CaptainForWindows.exe", "Captain"), true));
        // The program build.ps1 ships has its own name.
        Assert.Contains("answers their agents", NeverList.Why(App("Captain for Windows.exe", "Captain for Windows"), true));
        Assert.Null(NeverList.Why(App("notepad.exe", "Notepad"), true));
    }

    [Fact]
    public void Apps_that_run_commands_are_asked_for_unless_switched_off()
    {
        Assert.Null(NeverList.Why(App("powershell.exe", "Windows PowerShell"), true));
        Assert.Contains("runs commands", NeverList.Why(App("WindowsTerminal.exe", "Terminal"), false));
        Assert.True(NeverList.RunsCommands(App("cmd.exe")));
        Assert.True(NeverList.RunsCommands(App("SearchHost.exe")));
        Assert.True(NeverList.RunsCommands(App("explorer.exe", "File Explorer", "#32770", "Run")));
        Assert.False(NeverList.RunsCommands(App("explorer.exe", "File Explorer", "CabinetWClass", "Run")));
    }

    [Fact]
    public void A_control_panel_security_page_is_known_by_its_address_not_its_title()
    {
        var page = App("explorer.exe", "File Explorer", "CabinetWClass", "Credential Manager", "Control Panel › User Accounts › Credential Manager");
        Assert.NotNull(NeverList.Why(page, true));
        var folder = App("explorer.exe", "File Explorer", "CabinetWClass", "Credential Manager", "This PC › Documents › Credential Manager");
        Assert.Null(NeverList.Why(folder, true));
    }
}

public class KeyComboTests
{
    static KeyCombo P(string s) => KeyCombo.Parse(s, out _) ?? throw new Exception(s);

    [Fact]
    public void Cmd_is_ctrl_and_the_answer_names_ctrl()
    {
        var c = P("cmd+shift+s");
        Assert.Equal(Mods.Ctrl | Mods.Shift, c.Mods);
        Assert.True(c.FromCmd);
        Assert.Equal("ctrl+shift+s", c.Words);
        Assert.Equal((ushort)0x53, c.Vk);
    }

    [Fact]
    public void Named_keys_letters_and_function_keys()
    {
        Assert.Equal((ushort)0x0D, P("Enter").Vk);
        Assert.Equal("return", P("enter").Key);
        Assert.Equal((ushort)0x22, P("pagedown").Vk);
        Assert.Equal((ushort)0x74, P("f5").Vk);
        Assert.Equal((ushort)0x2E, P("delete").Vk);
        Assert.Equal((ushort)0x08, P("backspace").Vk);
        Assert.True(P("a").Printable);
        Assert.False(P("ctrl+a").Printable);
        Assert.Equal("ctrl+s", P("ctrl+S").Words);
        Assert.Equal("+", P("ctrl++").Key);
        Assert.True(P("space").Plain);
    }

    [Fact]
    public void What_isnt_a_key_says_why()
    {
        Assert.Null(KeyCombo.Parse("hyper+s", out var why));
        Assert.Contains("held", why);
        Assert.Null(KeyCombo.Parse("pagedownn", out why));
        Assert.Contains("isn't a key", why);
    }
}

public class GateTests
{
    sealed class Script : IAsker
    {
        public readonly Queue<string?> Next = new();
        public readonly List<AskRequest> Asked = new();
        public Task<string?> Ask(AskRequest r) { Asked.Add(r); return Task.FromResult(Next.Count > 0 ? Next.Dequeue() : null); }
        public void Cancel() { }
    }

    static readonly WindowFacts Notepad = new("notepad.exe", "Notepad");
    static readonly WindowFacts Shell = new("pwsh.exe", "PowerShell");

    static (HandsGate, HandsStore, Script) Make(bool on = true)
    {
        var store = new HandsStore(null) { On = on };
        var asker = new Script();
        return (new HandsGate(store, "scout", asker, new List<string> { "http://localhost:25080" }), store, asker);
    }

    [Fact]
    public void Off_stopped_remote_and_locked_refuse_before_anything()
    {
        var (g, store, _) = Make(on: false);
        Assert.Equal("switched_off", Assert.Throws<Fail>(g.General).Code);
        store.On = true;
        g.General();
        store.Stop("scout");
        Assert.Equal("stopped", Assert.Throws<Fail>(g.General).Code);
        store.LetAgain("scout");
        g.Remote = "Telegram";
        Assert.Equal("away_off", Assert.Throws<Fail>(g.General).Code);
        g.Remote = null;
        g.Locked = () => true;
        Assert.Equal("locked", Assert.Throws<Fail>(g.General).Code);
    }

    [Fact]
    public async Task An_app_is_asked_for_once_and_the_answer_holds()
    {
        var (g, store, asker) = Make();
        var need = Assert.Throws<NeedAnswer>(() => g.Admit(Notepad, "notepad.exe"));
        asker.Next.Enqueue("once");
        await g.Settle(need);
        g.Admit(Notepad, "notepad.exe");
        Assert.Null(store.Answer("scout", "notepad.exe"));
        Assert.Contains("Let scout use Notepad?", asker.Asked[0].Title);

        var (g2, store2, asker2) = Make();
        asker2.Next.Enqueue("never");
        var f = await Assert.ThrowsAsync<Fail>(() => g2.Settle(new NeedAnswer("notepad.exe", "Notepad", "notepad.exe")));
        Assert.Equal("not_allowed", f.Code);
        Assert.Equal("never", store2.Answer("scout", "notepad.exe"));
        Assert.Equal("not_allowed", Assert.Throws<Fail>(() => g2.Admit(Notepad, "notepad.exe")).Code);

        var (g3, _, _) = Make();
        var none = await Assert.ThrowsAsync<Fail>(() => g3.Settle(new NeedAnswer("notepad.exe", "Notepad", "notepad.exe")));
        Assert.Equal("no_answer", none.Code);
    }

    [Fact]
    public void Any_app_lifts_the_app_question_but_not_for_commands_or_a_never()
    {
        var (g, store, _) = Make();
        store.AnyApp = true;
        g.Admit(Notepad, "notepad.exe");
        Assert.Throws<NeedAnswer>(() => g.Admit(Shell, "pwsh.exe"));
        store.Set("scout", "notepad.exe", "Notepad", "never");
        Assert.Equal("not_allowed", Assert.Throws<Fail>(() => g.Admit(Notepad, "notepad.exe")).Code);
        Assert.Equal("never", Assert.Throws<Fail>(() => g.Admit(new WindowFacts("1Password.exe", "1Password"), "1password.exe")).Code);
    }

    [Fact]
    public async Task A_yes_is_asked_never_inside_a_batch_and_no_ask_writes_it_down()
    {
        var (g, store, asker) = Make();
        asker.Next.Enqueue("no");
        Assert.Equal("refused", (await Assert.ThrowsAsync<Fail>(() => g.Yes("press button “Send”", "it says “send”", "Fixture"))).Code);
        asker.Next.Enqueue("yes");
        await g.Yes("press button “Send”", "it says “send”", "Fixture");
        g.InBatch = true;
        Assert.Equal("alone", (await Assert.ThrowsAsync<Fail>(() => g.Yes("press button “Send”", "it says “send”", "Fixture"))).Code);
        Assert.Equal(2, asker.Asked.Count);
        g.InBatch = false;
        store.NoAsk = true;
        await g.Yes("press button “Send”", "it says “send”", "Fixture");
        Assert.Equal(2, asker.Asked.Count);
        Assert.Contains(store.Log, l => l.Words.StartsWith("Not asked (asking is switched off)"));
        // What runs when opened is asked at the PC whatever is switched off.
        asker.Next.Enqueue("no");
        await Assert.ThrowsAsync<Fail>(() => g.Yes("open setup.exe", "opening that kind of file runs it", "Explorer", onlyHere: true));
        Assert.Equal(3, asker.Asked.Count);
    }

    [Fact]
    public void The_decks_pages_a_browser_not_looked_at_and_a_pause_are_refused()
    {
        var (g, _, _) = Make();
        Assert.Equal("never", Assert.Throws<Fail>(() => g.Enter(1, 10, "Edge", new[] { "http://127.0.0.1:25080/fd" }, true, Use.Read)).Code);
        Assert.Equal("unknown_page", Assert.Throws<Fail>(() => g.Enter(1, 10, "Edge", Array.Empty<string>(), true, Use.Read)).Code);
        g.Looked.Add(10);
        g.Enter(1, 10, "Edge", Array.Empty<string>(), true, Use.Read);
        Assert.Equal("unknown_page", Assert.Throws<Fail>(() => g.Enter(1, 10, "Edge", Array.Empty<string>(), true, Use.Keys)).Code);
        g.Enter(1, 10, "Edge", new[] { "https://example.com/" }, true, Use.Keys);
        g.Pause("clicked");
        Assert.Equal("paused", Assert.Throws<Fail>(() => g.Enter(1, 10, "Edge", new[] { "https://example.com/" }, true, Use.Act)).Code);
        g.Enter(1, 10, "Edge", new[] { "https://example.com/" }, true, Use.Read);
        g.GoOn();
        g.Enter(1, 10, "Edge", new[] { "https://example.com/" }, true, Use.Act);
    }
}

public class OutlineTextTests
{
    [Fact]
    public void Bare_lines_and_a_diff_in_outline_order()
    {
        var before = OutlineText.Bare(new[] { "[e1] button “Press me”", " “Count 1”" });
        var shown = new[] { "[e1] button “Press me”", " “Count 2”" };
        var after = OutlineText.Bare(shown);
        Assert.Equal(new[] { "− “Count 1”", "+ “Count 2”" }, OutlineText.Diff(before, after, shown));
        Assert.Null(OutlineText.Delta(new[] { "a", "b" }, new[] { "b", "a" }));
        Assert.Equal(new[] { "+ c" }, OutlineText.Delta(new[] { "a" }, new[] { "a", "c" }));
        Assert.Equal("ok", OutlineText.Norm("OK…"));
    }

    [Fact]
    public void A_result_carries_the_words_whole_and_the_rest_as_data()
    {
        var r = OutlineText.Result("ma_1", new JsonObject
        {
            ["ok"] = true, ["say"] = "Pressed button “Press me”.", ["changed"] = new JsonArray("+ “Count 1”"),
            ["record"] = "Pressed button “Press me”.", ["way"] = "element",
        });
        Assert.Equal("Pressed button “Press me”.\nChanged:\n+ “Count 1”", r["content"]!.GetValue<string>());
        Assert.Equal("Pressed button “Press me”.", r["says"]!.GetValue<string>());
        Assert.Equal("element", r["data"]!["way"]!.GetValue<string>());
        Assert.Null(r["error"]);
        var no = OutlineText.Result("ma_2", new JsonObject { ["ok"] = false, ["code"] = "refused", ["say"] = "The person said no." });
        Assert.Equal("refused", no["code"]!.GetValue<string>());
        Assert.Equal("The person said no.", no["error"]!.GetValue<string>());
    }
}
