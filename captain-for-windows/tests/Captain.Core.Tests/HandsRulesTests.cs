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

    static readonly Longer Send = new(HandsGate.StepKey("olk.exe", "", "it says “send”"), "every step in Mail asked about for this same reason", "Steps asked about because it says “send”");

    static Task Press(HandsGate g, Longer? longer, string key = "olk.exe", bool onlyHere = false, bool always = false) =>
        g.Yes("press button “Send”", "it says “send”", "Mail", key, "Draft", onlyHere, always, longer);

    [Fact]
    public async Task A_yes_for_30_minutes_or_always_covers_one_agent_one_app_and_one_reason()
    {
        var (g, store, asker) = Make();
        var time = new DateTime(2026, 1, 1, 12, 0, 0, DateTimeKind.Utc);
        store.Now = () => time;
        asker.Next.Enqueue("half_hour");
        await Press(g, Send);
        // "Allow this once" stays last, where a hand looks for it; the question says what the longer yes covers.
        Assert.Equal(new[] { "no", "always", "half_hour", "yes" }, asker.Asked[0].Answers.Select(x => x.Id));
        Assert.Contains("cover every step in Mail asked about for this same reason, for scout only", asker.Asked[0].Says);
        await Press(g, Send, always: true);
        g.InBatch = true;
        g.Remote = "Telegram";
        await Press(g, Send);
        g.InBatch = false;
        g.Remote = null;
        Assert.Single(asker.Asked);
        Assert.Contains(store.Log, l => l.Words.StartsWith("Not asked (allowed until"));
        // Another reason, another app, another agent: asked.
        foreach (var other in new[] { Send with { Key = HandsGate.StepKey("olk.exe", "", "it says “delete”") }, Send with { Key = HandsGate.StepKey("teams.exe", "", "it says “send”") } })
        {
            asker.Next.Enqueue("no");
            Assert.Equal("refused", (await Assert.ThrowsAsync<Fail>(() => Press(g, other))).Code);
        }
        var mole = new Script();
        Assert.Equal("no_answer", (await Assert.ThrowsAsync<Fail>(() => Press(new HandsGate(store, "mole", mole), Send))).Code);
        Assert.Single(mole.Asked);
        // Half an hour later it is asked again; "always" holds until it is taken back.
        time = time.AddMinutes(31);
        asker.Next.Enqueue("always");
        await Press(g, Send);
        Assert.Equal(4, asker.Asked.Count);
        time = time.AddDays(30);
        await Press(g, Send);
        Assert.Equal(4, asker.Asked.Count);
        store.Forget(Assert.Single(store.LastingNow()));
        asker.Next.Enqueue("no");
        await Assert.ThrowsAsync<Fail>(() => Press(g, Send));
        Assert.Equal(5, asker.Asked.Count);
    }

    [Fact]
    public async Task What_runs_commands_or_is_asked_at_the_pc_only_is_allowed_once_at_most()
    {
        var (g, store, asker) = Make();
        foreach (var (key, onlyHere) in new[] { ("pwsh.exe", false), ("explorer.exe", true) })
        {
            asker.Next.Enqueue("always");
            // An answer the question didn't have is none.
            Assert.Equal("no_answer", (await Assert.ThrowsAsync<Fail>(() => Press(g, Send, key, onlyHere))).Code);
            Assert.Equal(new[] { "no", "yes" }, asker.Asked[^1].Answers.Select(x => x.Id));
            Assert.Equal("", asker.Asked[^1].Covers);
        }
        Assert.Empty(store.LastingNow());
        // Whether an agent may use such an app can be said for longer, but only at the PC: nothing about it goes out.
        await Assert.ThrowsAsync<Fail>(() => g.Settle(new NeedAnswer("pwsh.exe", "PowerShell", "pwsh.exe")));
        Assert.Equal("", asker.Asked[^1].Covers);
    }

    [Fact]
    public async Task An_app_for_30_minutes_holds_in_the_next_task_and_a_stop_ends_it()
    {
        var (g, store, asker) = Make();
        var time = new DateTime(2026, 1, 1, 12, 0, 0, DateTimeKind.Utc);
        store.Now = () => time;
        var need = new NeedAnswer("notepad.exe", "Notepad", "notepad.exe");
        asker.Next.Enqueue("half_hour");
        await g.Settle(need);
        var next = new HandsGate(store, "scout", asker);
        next.Admit(Notepad, "notepad.exe");
        Assert.True(next.MayList(Notepad, "notepad.exe"));
        // The clock set back doesn't make it longer.
        time = time.AddHours(-2);
        Assert.Throws<NeedAnswer>(() => next.Admit(Notepad, "notepad.exe"));
        time = time.AddHours(2);
        next.Admit(Notepad, "notepad.exe");
        store.Allow(new LastingYes("scout", Send.Key, "Mail", Send.Words, null));
        store.Stop("scout");
        store.LetAgain("scout");
        Assert.Throws<NeedAnswer>(() => next.Admit(Notepad, "notepad.exe"));
        Assert.Equal(Send.Key, Assert.Single(store.LastingNow()).Key);
    }

    [Fact]
    public void Always_is_kept_across_a_restart_and_30_minutes_is_not()
    {
        var file = Path.Combine(Path.GetTempPath(), $"captain-lasting-{Guid.NewGuid():N}.json");
        try
        {
            var store = new HandsStore(file);
            store.Allow(new LastingYes("scout", "a", "Mail", "w", null));
            store.Allow(new LastingYes("scout", "b", "Mail", "w", DateTime.UtcNow.AddMinutes(10)));
            Assert.Equal(2, store.LastingNow().Count);
            Assert.Equal(new LastingYes("scout", "a", "Mail", "w", null), Assert.Single(new HandsStore(file).LastingNow()));
            // A file from before longer answers.
            File.WriteAllText(file, "{\"on\": true}");
            Assert.True(new HandsStore(file).On);
            Assert.Empty(new HandsStore(file).LastingNow());
        }
        finally { File.Delete(file); }
    }

    [Fact]
    public void In_a_browser_a_longer_yes_is_for_the_one_site_shown()
    {
        var (g, _, _) = Make();
        g.Enter(1, 10, "Mail", Array.Empty<string>(), false, Use.Act);
        Assert.Equal(HandsGate.StepKey("olk.exe", "", "why"), g.LongerStep("why", "Mail", "olk.exe")?.Key);
        g.Enter(1, 10, "Edge", new[] { "https://Shop.example.com/cart" }, true, Use.Act);
        var here = g.LongerStep("why", "Edge", "msedge.exe");
        Assert.Equal(HandsGate.StepKey("msedge.exe", "shop.example.com", "why"), here?.Key);
        Assert.Contains("in Edge on shop.example.com", here?.Covers);
        g.Looked.Add(10);
        g.Enter(1, 10, "Edge", Array.Empty<string>(), true, Use.Act);
        Assert.Null(g.LongerStep("why", "Edge", "msedge.exe"));
        Assert.Equal("localhost:3000", HandsGate.Site(new[] { "http://localhost:3000/x" }));
        Assert.Null(HandsGate.Site(new[] { "https://a.example/", "https://b.example/" }));
    }

    [Fact]
    public async Task From_away_a_longer_yes_goes_out_with_what_it_covers_and_counts_from_when_it_was_given()
    {
        var (_, store, _) = Make();
        var time = new DateTime(2026, 1, 1, 12, 0, 0, DateTimeKind.Utc);
        store.Now = () => time;
        store.SetAway(true);
        var sent = new List<JsonObject>();
        var desk = new AwayDesk { Now = () => time };
        desk.Send = m => { sent.Add(m); if (m["type"]!.GetValue<string>() == "ask") desk.IsOut(m["id"]!.GetValue<string>()); };
        var g = new HandsGate(store, "scout", new AwayAsker(new Script(), desk, store));
        string[] Ids() => sent[^1]["answers"]!.AsArray().Select(a => a!["id"]!.GetValue<string>()).ToArray();

        // Nobody at the PC, no answer yet: the question stays out, with its longer answers.
        Assert.Equal("asked", (await Assert.ThrowsAsync<Fail>(() => Press(g, Send))).Code);
        Assert.Equal(new[] { "no", "yes", "half_hour", "always" }, Ids());
        Assert.Contains("every step in Mail", sent[^1]["covers"]!.GetValue<string>());
        Assert.False(desk.Answered(sent[^1]["id"]!.GetValue<string>(), "never", ""));
        Assert.True(desk.Answered(sent[^1]["id"]!.GetValue<string>(), "half_hour", "Flight Deck"));
        // The same step, five minutes after the person answered: 25 minutes are left.
        var said = time;
        time = time.AddMinutes(5);
        await Press(g, Send);
        Assert.Equal(said.AddMinutes(30), Assert.Single(store.LastingNow()).Until);

        // A step with no longer yes goes out as before, and takes none.
        Assert.Equal("asked", (await Assert.ThrowsAsync<Fail>(() => Press(g, null))).Code);
        Assert.Equal(new[] { "no", "yes" }, Ids());
        Assert.Null(sent[^1]["covers"]);
        Assert.False(desk.Answered(sent[^1]["id"]!.GetValue<string>(), "always", ""));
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
