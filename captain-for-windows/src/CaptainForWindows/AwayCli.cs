// Away mode from the command line (the Mac's AwayCLI.swift, hands plan H7b):
//
//   CaptainForWindows.exe --selftest-away [--verbose]
//
// No window is worked, nothing is clicked or typed and nothing is sent anywhere: the person at the PC is a stand-in that
// answers when told to (or never), the deck is a list that keeps what would have been sent, and the clock is turned by
// hand. It checks the switch, what an answer from away can be, that the first answer counts, that a late answer is
// kept and used once, that a question about an app that runs commands stays at the PC, that a task that didn't start
// at the PC needs the switch, and that with a remote connection (or a click on the question that didn't count) the
// question goes to the deck with away mode off. Prints a line per check and a summary; exits 1 when one fails.
//
// The person's own switches, answers and display are neither read nor changed: every store here keeps nothing (or a
// file of its own in the temp folder), and the link never holds the display.

using System.Text.Json.Nodes;
using Captain.Core.Hands;
using Captain.Windows.Hands;

namespace CaptainForWindows;

static class AwayCli
{
    static int _passed;
    static readonly List<string> Failed = new();
    static bool _verbose;

    static void Check(string name, bool pass, string note = "")
    {
        if (pass) _passed++;
        else Failed.Add(name);
        Console.WriteLine((pass ? "PASS " : "FAIL ") + name + ((!pass || _verbose) && note.Length > 0 ? " — " + note : ""));
        Console.Out.Flush();
    }

    static AskRequest App(string agent = "scout", string name = "Mail") => new("app", agent, $"Let Scout use {name}?", "It could read what is there.",
        new[] { new AskAnswer("never", "Never"), new AskAnswer("once", "Only now"), new AskAnswer("always", "Always") }, 0.25);

    static AskRequest Yes(string what = "press Send") => new("yes", "scout", $"Scout wants to {what} in Mail", "It may not be something you can take back.",
        new[] { new AskAnswer("no", "Don't"), new AskAnswer("yes", "Allow this once") }, 0.25);

    static async Task<string> Code(Func<Task> body)
    {
        try
        {
            await body();
            return "";
        }
        catch (Fail f) { return f.Code; }
        catch (NeedAnswer) { return "need_answer"; }
        catch (Exception e) { return "other: " + e.Message; }
    }

    static Task<string> Code(Action body) => Code(() =>
    {
        body();
        return Task.CompletedTask;
    });

    static JsonObject Req(params (string Key, JsonNode? Value)[] pairs)
    {
        var o = new JsonObject();
        foreach (var (k, v) in pairs) o[k] = v;
        return o;
    }

    static string S(JsonObject? o, string key) => o?[key] is JsonValue v && v.TryGetValue<string>(out var s) ? s : "";

    public static int Selftest(string[] args)
    {
        _verbose = args.Contains("--verbose");
        Run().GetAwaiter().GetResult();
        Program.Print(new Dictionary<string, object> { ["ok"] = Failed.Count == 0, ["passed"] = _passed, ["failed"] = Failed });
        return Failed.Count == 0 ? 0 : 1;
    }

    static async Task Run()
    {
        // ── The switch ──
        var store = new HandsStore(null);
        Check("away mode is off until the person turns it on", !store.Away && store.AwayUntil == null);
        store.SetAway(true);
        Check("it can't be turned on while agents can't use this PC at all", !store.Away && store.AwayUntil == null);
        store.On = true;
        store.AwayHours = 1;
        store.SetAway(true);
        var left = ((store.AwayUntil ?? DateTime.MinValue) - DateTime.UtcNow).TotalSeconds;
        Check("on, it stays on for the time the person chose", store.Away && left > 3500 && left < 3700, $"{left:0}");
        store.AwayUntil = DateTime.UtcNow.AddSeconds(-1);
        Check("past that time it is off, and says so once", !store.Away && store.AwayTick() && !store.AwayTick() && store.AwayUntil == null
            && store.Log.LastOrDefault()?.Words == "Away mode turned itself off: its time is over.");
        store.AwayHours = 0;
        store.SetAway(true);
        Check("“until I turn it off” has no end", store.Away && store.AwayUntil == DateTime.MaxValue && !store.AwayTick());
        store.SetAway(false);
        Check("off is off", !store.Away && store.AwayUntil == null && store.Log.LastOrDefault()?.Words == "Away mode is off.");
        var file = Path.Combine(Path.GetTempPath(), $"captain-away-selftest-{Environment.ProcessId}.json");
        try
        {
            var first = new HandsStore(file) { On = true, AwayHours = 4 };
            first.SetAway(true);
            var again = new HandsStore(file);
            Check("the switch and its end are kept across a restart", again.Away && again.AwayHours == 4
                && Math.Abs(((again.AwayUntil ?? DateTime.MinValue) - (first.AwayUntil ?? DateTime.MaxValue)).TotalSeconds) < 1);
            again.On = false;
            Check("the main switch off takes away mode with it, and it doesn't come back by itself",
                again.AwayUntil == null && !new HandsStore(file).Away && (again.On = true) && !again.Away);
        }
        finally { try { File.Delete(file); } catch { } }

        // ── What can be answered from away ──
        Check("an app: only now, or not now", AwayDesk.Answers("app").Select(a => a.Id).SequenceEqual(new[] { "not_now", "once" }));
        Check("something that can't be taken back: once, or don't", AwayDesk.Answers("yes").Select(a => a.Id).SequenceEqual(new[] { "no", "yes" }));
        Check("a question that says what a longer yes covers: for 30 minutes or always as well, never “Never”",
            AwayDesk.Answers("app", longer: true).Select(a => a.Id).SequenceEqual(new[] { "not_now", "once", "half_hour", "always" })
            && AwayDesk.Answers("yes", longer: true).Select(a => a.Id).SequenceEqual(new[] { "no", "yes", "half_hour", "always" }));

        // ── The questions that went out ──
        var sentLock = new object();
        var sent = new List<JsonObject>();
        List<JsonObject> Sent() { lock (sentLock) return sent.ToList(); }
        void Clear() { lock (sentLock) sent.Clear(); }
        string[] Kinds() => Sent().Select(m => S(m, "type")).ToArray();
        JsonObject Last() => Sent().LastOrDefault() ?? new JsonObject();
        string FirstId() => S(Sent().FirstOrDefault(), "id");
        var clock = DateTime.UtcNow;
        var desk = new AwayDesk();
        var acks = false;              // the stand-in deck says "it is with the person" for each question
        desk.Send = m =>
        {
            lock (sentLock) sent.Add(m);
            if (acks && S(m, "type") == "ask") desk.IsOut(S(m, "id"));
        };
        desk.Now = () => clock;
        var q = App();
        const string key = "scout\napp\nmail-key";
        desk.Open(q, key, "m1");
        var ask = Sent().FirstOrDefault() ?? new JsonObject();
        var id = S(ask, "id");
        var answerIds = (ask["answers"] as JsonArray)?.Select(a => S(a as JsonObject, "id")).ToArray() ?? Array.Empty<string>();
        Check("a question goes out with its words and the answers it can have from away",
            S(ask, "type") == "ask" && S(ask, "kind") == "app" && S(ask, "agent") == "scout" && S(ask, "title") == q.Title
            && answerIds.SequenceEqual(new[] { "not_now", "once" }) && ask["keep"]?.GetValue<int>() == 600 && id.StartsWith("q_"), ask.ToJsonString());
        desk.Open(q, key, "m1");
        Check("asked again while it is open, it doesn't go out twice", Sent().Count == 1);
        Check("“Always” from away isn't an answer to a question that doesn't offer it", ask["covers"] == null && !desk.Answered(id, "always", "Telegram") && desk.Asks[key].Answer == null);
        Check("neither is “Never”, nor a made-up one, nor an answer to a question nobody asked",
            !desk.Answered(id, "never", "") && !desk.Answered(id, "yes", "") && !desk.Answered("q_other", "once", ""));
        Check("an answer nobody is waiting for is kept", desk.Answered(id, "once", "Telegram") && desk.Asks[key].Answer == "once");
        Check("a question answered once isn't answered again", !desk.Answered(id, "not_now", "Telegram") && desk.Asks[key].Answer == "once");
        var got = desk.Take(key);
        Check("the kept answer is used once, and the deck hears it is over", got?.Answer == "once" && got?.Via == "Telegram" && desk.Take(key) == null
            && S(Last(), "type") == "ask_over" && S(Last(), "why") == "used" && S(Last(), "id") == id);
        Clear();
        desk.Open(q, key, "m1");
        var id2 = FirstId();
        Check("asked anew, it is a new question", id2 != id && id2.StartsWith("q_"));
        clock = clock.AddSeconds(601);
        desk.Sweep();
        Check("ten minutes after it was asked a question is over, and an answer to it counts for nothing",
            desk.Asks.Count == 0 && S(Last(), "why") == "expired" && !desk.Answered(id2, "once", ""));
        Clear();
        desk.Open(App("scout"), "scout\napp\nmail-key", "m1");
        desk.Open(App("mole", "Notes"), "mole\napp\nnotes-key", "m9");
        desk.Drop("scout");
        Check("stopping an agent takes back its questions, not another's", desk.Asks.Count == 1 && desk.Asks.Values.First().Agent == "mole"
            && Sent().Count(m => S(m, "why") == "stopped") == 1);
        desk.Drop(why: "away_off");
        Check("away mode off takes back all of them", desk.Asks.Count == 0);
        Clear();
        desk.Open(App("scout"), "scout\napp\nmail-key", "m1");
        desk.Open(Yes(), "scout\nyes\nm2\nw\nt", "m2");
        desk.Open(App("mole", "Notes"), "mole\napp\nnotes-key", "m2");
        var gone = FirstId();
        desk.DropOthers("scout", "m2");
        Check("the agent goes on to another step that changes something: the question its other request asked is taken back",
            desk.Asks.Count == 2 && !desk.Asks.ContainsKey("scout\napp\nmail-key") && S(Last(), "why") == "moved_on"
            && !desk.Answered(gone, "once", "Telegram"));
        var quiet = Sent().Count;
        if (desk.Asks.TryGetValue("scout\nyes\nm2\nw\nt", out var outQ)) desk.Closed(outQ.Id);
        Check("the deck's word that it doesn't have a question takes it off the list, with nothing sent back", desk.Asks.Count == 1 && Sent().Count == quiet);
        desk.Forget();
        Check("a replaced connection: nothing is out any more, nothing sent", desk.Asks.Count == 0 && Sent().Count == quiet);

        // ── Which question is which ──
        var m1 = AwayAsker.MarkOf(Req(("action", "press"), ("app", "Mail"), ("find", "Send")));
        Check("a request is the same request whatever order its arguments came in — and another with other arguments",
            m1 == AwayAsker.MarkOf(Req(("find", "Send"), ("app", "Mail"), ("action", "press")))
            && m1 != AwayAsker.MarkOf(Req(("action", "press"), ("app", "Mail"), ("find", "Delete"))) && m1.Length == 24, m1);
        var probe = new AwayAsker(new WaitAsker(), desk, store);
        probe.Step("scout", Req(("action", "press"), ("app", "Mail"), ("find", "Send")), acts: true);
        probe.About("Mail", "mail-key\nDraft A", false);
        var stepKey = probe.Key(Yes());
        probe.About("Mail", "mail-key\nDraft B", false);
        Check("the same words in another window are another question", probe.Key(Yes()) != stepKey);
        probe.About("Mail", "mail-key\nDraft A", false);
        probe.Step("scout", Req(("action", "press"), ("app", "Mail"), ("find", "Send"), ("at", new JsonArray(10, 20))), acts: true);
        Check("so is the same button asked for by a different request", probe.Key(Yes()) != stepKey);
        probe.About("Notes", "notes-key", false);
        var notesKey = probe.Key(App("scout", "Notes"));
        probe.About("Notes", "other-notes-key", false);
        Check("an app is told by its key, not its name", probe.Key(App("scout", "Notes")) != notesKey);

        // ── At the PC and away at once ──
        var here = new WaitAsker();
        var both = new AwayAsker(here, desk, store);
        var send = Req(("action", "press"), ("app", "Mail"), ("find", "Send"));
        Clear();
        both.Step("scout", Req(("action", "look"), ("app", "Mail")), acts: false);
        both.About("Mail", "mail-key", false);
        var a = await both.Ask(App());
        Check("away mode off: the question is asked at the PC and nowhere else", a == null && here.Asked.Count == 1 && Sent().Count == 0 && !both.WentOut);
        store.SetAway(true);
        desk.Reaches = () => false;
        a = await both.Ask(App());
        Check("away mode on but no deck that knows it: asked at the PC only, and the agent isn't told otherwise",
            a == null && here.Asked.Count == 2 && Sent().Count == 0 && !both.WentOut);
        desk.Reaches = () => true;
        _ = Task.Run(async () =>
        {
            await Task.Delay(50);
            desk.Answered(FirstId(), "once", "Telegram");
        });
        a = await both.Ask(App());
        Check("away mode on: the answer from away counts, and the question at the PC closes",
            a == "once" && here.Asked.Count == 3 && here.Cancelled == 1 && Kinds().SequenceEqual(new[] { "ask", "ask_over" }) && desk.Asks.Count == 0
            && store.Log.LastOrDefault()?.Words == "The person answered from away (Telegram).",
            $"{a} {string.Join(",", Kinds())} asked {here.Asked.Count} cancelled {here.Cancelled} open {desk.Asks.Count} {store.Log.LastOrDefault()?.Words}");
        Clear();
        _ = Task.Run(async () =>
        {
            await Task.Delay(50);
            here.Click("always");
        });
        a = await both.Ask(App());
        var outId = FirstId();
        Check("a click at the PC counts as before, and the phone's copy is taken back",
            a == "always" && Kinds().SequenceEqual(new[] { "ask", "ask_over" }) && S(Last(), "why") == "answered_here" && desk.Asks.Count == 0
            && !desk.Answered(outId, "once", "Telegram"));
        Clear();
        both.Step("scout", send, acts: true);
        both.About("Mail", "mail-key\nDraft C", false);
        a = await both.Ask(Yes());
        Check("sent, but the deck never said it is with the person: the agent isn't told they were asked there",
            a == null && !both.WentOut && Kinds().SequenceEqual(new[] { "ask" }) && desk.Asks.Count == 1);
        desk.Drop();
        acks = true;
        Clear();
        both.About("Mail", "mail-key\nDraft A", false);
        a = await both.Ask(Yes());
        var late = FirstId();
        Check("no answer in time: the question stays open on the phone", a == null && both.WentOut && Kinds().SequenceEqual(new[] { "ask" }) && desk.Asks.Count == 1);
        var panels = here.Asked.Count;
        Check("its answer, when it comes, is kept", desk.Answered(late, "yes", "Flight Deck"));
        both.Step("scout", Req(("action", "look"), ("app", "Mail")), acts: false);
        Check("a look in between changes nothing", desk.Asks.Count == 1);
        both.Step("scout", send, acts: true);
        a = await both.Ask(Yes());
        Check("the same step, sent again, uses it — without asking anybody again", a == "yes" && here.Asked.Count == panels && desk.Asks.Count == 0
            && store.Log.LastOrDefault()?.Words == "The person answered from away (Flight Deck).");
        both.Step("scout", send, acts: true);
        a = await both.Ask(Yes());
        Check("an answer is used once: the step sent a third time asks anew", a == null && here.Asked.Count == panels + 1 && desk.Asks.Count == 1);
        var third = desk.Asks.Values.FirstOrDefault()?.Id ?? "";
        desk.Answered(third, "yes", "Telegram");
        both.Step("scout", Req(("action", "set_text"), ("app", "Mail"), ("find", "To"), ("text", "someone else")), acts: true);
        Check("another step that changes something first: the kept yes is gone", desk.Asks.Count == 0 && S(Last(), "why") == "moved_on");
        panels = here.Asked.Count;
        both.Step("scout", send, acts: true);
        a = await both.Ask(Yes());
        Check("so the step asks anew — the yes was for what the person was shown", a == null && here.Asked.Count == panels + 1);
        desk.Drop();
        Clear();
        both.Step("scout", send, acts: true);
        _ = Task.Run(async () =>
        {
            await Task.Delay(50);
            desk.Closed(FirstId());
        });
        a = await both.Ask(Yes());
        Check("a question the deck didn't take isn't out: the agent hears no answer, not “asked on their phone”", a == null && !both.WentOut && desk.Asks.Count == 0);
        Clear();
        both.About("Command Prompt", "cmd.exe", onlyHere: true);
        a = await both.Ask(App("scout", "Command Prompt"));
        Check("a question about an app that runs commands stays at the PC", a == null && Sent().Count == 0 && !both.WentOut);
        store.SetAway(false);

        // ── Through a remote connection ──
        // Away mode off. The person sees the PC through a remote connection, whose clicks Windows passes on as a
        // program's: the question's window refuses them, and the question goes to the deck as well.
        var rSent = new List<JsonObject>();
        var rLock = new object();
        var rd = new AwayDesk { Reaches = () => true };
        rd.Send = m =>
        {
            lock (rLock) rSent.Add(m);
            if (S(m, "type") == "ask") rd.IsOut(S(m, "id"));
        };
        List<JsonObject> RAsks() { lock (rLock) return rSent.Where(m => S(m, "type") == "ask").ToList(); }
        string RLastId() => S(RAsks().LastOrDefault(), "id");
        var rStore = new HandsStore(null);
        var viewer = new RemoteViewer();
        var rAsker = new AwayAsker(viewer, rd, rStore);
        rAsker.Step("scout", Req(("action", "look"), ("app", "Mail")), acts: false);
        rAsker.About("Mail", "mail-key", false);
        a = await rAsker.Ask(App());
        Check("no remote connection and no click refused: the question stays at the PC", a == null && RAsks().Count == 0 && !rAsker.WentOut && !rd.RemoteNow());
        _ = Task.Run(async () =>
        {
            await Task.Delay(40);
            viewer.Refuse();
            await Task.Delay(40);
            rd.Answered(RLastId(), "once", "Flight Deck", away: false);
        });
        a = await rAsker.Ask(App());
        var rAsk = RAsks().LastOrDefault();
        Check("a click on it that didn't count: the question goes to the deck, marked as a remote connection's, and the window hears it is there",
            RAsks().Count == 1 && rAsk?["remote"]?.GetValue<bool>() == true && viewer.Decked == 1, $"asks {RAsks().Count} decked {viewer.Decked}");
        Check("its answer from there counts with away mode off, and the record says how it came",
            a == "once" && rStore.Log.LastOrDefault()?.Words == "The person answered remotely (Flight Deck).", $"{a} {rStore.Log.LastOrDefault()?.Words}");
        rAsker.About("Notes", "notes-key", false);
        a = await rAsker.Ask(App("scout", "Notes"));
        Check("for ten minutes after, the next question goes to the deck at once, and the agent hears the person was asked there",
            a == null && RAsks().Count == 2 && rAsker.WentOut && rAsker.Remotely);
        var later = DateTime.UtcNow.AddSeconds(AwayDesk.Keep + 5);
        rd.Now = () => later;
        rAsker.About("Paint", "paint-key", false);
        a = await rAsker.Ask(App("scout", "Paint"));
        Check("and after that, back at the PC only", a == null && RAsks().Count == 2 && !rAsker.WentOut);
        rd.RemoteConnection = () => true;
        rAsker.About("Command Prompt", "cmd.exe", onlyHere: true);
        _ = Task.Run(async () =>
        {
            await Task.Delay(40);
            rd.Answered(RLastId(), "once", "Telegram", away: false);
        });
        a = await rAsker.Ask(App("scout", "Command Prompt"));
        Check("a remote connection that says so: any question goes to the deck at once, one about an app that runs commands included",
            a == "once" && RAsks().Count == 3 && RAsks().Last()["remote"]?.GetValue<bool>() == true && S(RAsks().Last(), "title") == "Let Scout use Command Prompt?");
        rd.RemoteConnection = () => false;
        rd.Now = () => DateTime.UtcNow;
        rd.Open(App("mole", "Notes"), "mole\napp\nnotes-key", "m1");
        var awayOne = RLastId();
        rd.Open(App("mole", "Mail"), "mole\napp\nmail-key", "m1", remote: true);
        Check("with away mode off, an answer counts only for a question a remote connection sent",
            !rd.Answered(awayOne, "once", "Telegram", away: false) && rd.Asks["mole\napp\nnotes-key"].Answer == null);
        rd.Drop(why: "away_off", awayOnly: true);
        Check("away mode going off takes back its own questions, not a remote connection's",
            rd.Asks.ContainsKey("mole\napp\nmail-key") && !rd.Asks.ContainsKey("mole\napp\nnotes-key"));
        Check("what the agent is told names the remote connection, not away mode",
            HandsGate.AskedAway("whether Scout may use Mail", remote: true).StartsWith("The person is using the PC through a remote connection")
            && HandsGate.AskedInBatch(1, remote: true).StartsWith("The person is using the PC through a remote connection")
            && HandsGate.AskedAway("x").StartsWith("Away mode is on"));

        // ── With the channel ──
        var s2 = new HandsStore(null);
        using (var link = new HandsLink(s2, () => new ScriptAsker()) { KeepsAwake = false })
        {
            s2.On = true;
            s2.SetAway(true);
            await Task.Delay(100);          // the channel takes the switch in (and starts clean)
            link.Desk.Open(App(), "scout\napp\nmail-key", "m1");
            link.Desk.Open(App("mole", "Notes"), "mole\napp\nnotes-key", "m2");
            s2.Stop("scout");
            await Task.Delay(100);
            Check("stopped at the PC: that agent's question is taken back", link.Desk.Asks.Count == 1 && link.Desk.Asks.Values.First().Agent == "mole");
            s2.On = false;
            await Task.Delay(100);
            Check("the main switch off: away mode goes with it, and its questions", s2.AwayUntil == null && link.Desk.Asks.Count == 0);
            s2.On = true;
            await Task.Delay(50);
            Check("and doesn't come back by itself", !s2.Away);
        }

        // ── The gate ──
        var person = new ScriptAsker();
        var gate = new HandsGate(store, "scout", new AwayAsker(person, desk, store)) { AskTimeout = 0.2, Remote = "Telegram" };
        store.NameAgent("scout", "Scout");
        var refusal = "";
        var c = await Code(() =>
        {
            try { gate.General(); }
            catch (Fail f) { refusal = f.Say; throw; }
        });
        Check("a task from the phone, away mode off: nothing on the PC is its", c == "away_off" && refusal.Contains("Captain for Windows › Settings › Away mode"), refusal);
        gate.Remote = null;
        c = await Code(gate.General);
        Check("a task from the PC doesn't need away mode", c == "", c);
        gate.Remote = "a scheduled task";
        store.SetAway(true);
        c = await Code(gate.General);
        Check("away mode on: a scheduled task may ask", c == "", c);
        var cmd = new WindowFacts("cmd.exe", "Command Prompt");
        c = await Code(() => gate.Admit(cmd, "cmd.exe"));
        Check("an app that runs commands is never used for a task that didn't start at the PC", c == "never", c);
        gate.Remote = null;
        c = await Code(() => gate.Admit(cmd, "cmd.exe"));
        Check("for a task from the PC it is asked for like any app", c == "need_answer", c);
        store.AnyApp = true;
        gate.Remote = "Telegram";
        c = await Code(() => gate.Admit(new WindowFacts("notepad.exe", "Notepad"), "notepad.exe"));
        Check("“any app without asking” doesn't hold for a task that didn't start at the PC: it still asks app by app", c == "need_answer", c);
        store.AnyApp = false;
        var mail = new NeedAnswer("mail-key", "Mail", "olk.exe");
        person.Then("not_now");
        c = await Code(() => gate.Settle(mail));
        Check("“Not now” refuses this once and keeps nothing", c == "not_allowed" && store.Answer("scout", "mail-key") == null && !gate.Once.Contains("mail-key"), c);
        person.Then("once");
        c = await Code(() => gate.Settle(mail));
        Check("“Only now” lets it in for this task and keeps nothing", c == "" && gate.Once.Contains("mail-key") && store.Answer("scout", "mail-key") == null, c);
        person.Then((string?)null);
        c = await Code(() => gate.Settle(new NeedAnswer("notes-key", "Notes", "notes.exe")));
        Check("no answer yet in away mode: the agent hears they were asked, not that they said no", c == "asked", c);
        person.Then((string?)null);
        c = await Code(() => gate.Yes("press Send", "it sends", "Mail", "olk.exe", "Draft"));
        Check("the same for a step that can't be taken back", c == "asked", c);
        person.Then((string?)null);
        c = await Code(() => gate.Yes("run it", "it runs a command", "Command Prompt", "cmd.exe"));
        Check("a question about an app that runs commands stays at the PC, and is simply not answered", c == "no_answer", c);
        person.Then((string?)null);
        c = await Code(() => gate.Yes("open build.cmd", "opening that kind of file runs it", "File Explorer", "explorer.exe", @"C:\temp\build.cmd", onlyHere: true));
        Check("so is one about a file that runs", c == "no_answer", c);
        store.SetAway(false);
        gate.Remote = null;
        person.Then((string?)null);
        c = await Code(() => gate.Settle(new NeedAnswer("notes-key", "Notes", "notes.exe")));
        Check("away mode off: no answer is no answer, as before", c == "no_answer", c);
        Check("what the agent is told says to send the same step again, not to ask the person itself",
            HandsGate.AskedAway("whether Scout may use Mail").Contains("Send this same step again, unchanged") && HandsGate.AskedAway("x").Contains("Don't ask them the same thing yourself")
            && HandsGate.AskedInBatch(2).Contains("The 2 steps before this one were done: don't send them again")
            && HandsGate.AskedInBatch(1).Contains("The step before this one was done: don't send it again"));
        Check("the record says why a task from elsewhere was refused", Session.RecordWords["away_off"] == "Refused: the task didn't start at the PC, and away mode is off.");

        // ── Keeping the display on ──
        // Held for a moment only, and let go at once: the person's own power settings are never changed.
        var power = new AwayPower();
        power.Set(true);
        var held = power.Held;
        power.Set(false);
        Check("the display can be kept on (a power request with its reason), and let go again", held && !power.Held);
    }
}

/// The person at the PC through a remote connection, for the checks: their click on the question doesn't count
/// (Refuse), and they see when the question is on the deck as well (Decked).
sealed class RemoteViewer : IAsker, IAtPc
{
    readonly WaitAsker _pc = new();
    int _decked;

    public event Action? Refused;
    public int Decked => Volatile.Read(ref _decked);

    public Task<string?> Ask(AskRequest r) => _pc.Ask(r);
    public void Cancel() => _pc.Cancel();
    public void OnDeck() => Interlocked.Increment(ref _decked);
    public void Refuse() => Refused?.Invoke();
}
