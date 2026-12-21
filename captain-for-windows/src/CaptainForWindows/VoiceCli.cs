// The voice from the command line (the Mac's VoiceCLI.swift, hands plan H7d):
//
//   CaptainForWindows.exe --selftest-voice [--deck URL --token T --expect deck|pc [--made-in S] [--hears]] [--verbose]
//   CaptainForWindows.exe --say "A line." [--pc] [--deck URL --token T] [--volume 0.6]
//
// The self-test makes no sound and needs no microphone: everything is said at volume 0, and the person's voice is
// given as made-up sound and as the words a recognizer would have heard. It checks what is said (one or two plain
// sentences), whose words are whose when Captain's own voice comes back through the microphone, the voice itself (the
// deck's sound, whole or as it is made, Windows' own when the deck has none or is late, Esc, one line at a time) and
// listening. With --deck and --token a deck's voice and ear are used for real (checks/voice_check.py stands one up).
// It prints a JSON report on stdout (a line per check goes to stderr); exits 1 when a check fails. --say is for a
// person's ears.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using System.Windows.Threading;
using Captain.Core;
using Captain.Core.Voice;
using Captain.Windows.Voice;

namespace CaptainForWindows;

static class VoiceCli
{
    static readonly JsonArray Checks = new();
    static readonly List<string> Failed = new();
    static bool _verbose;

    static void Check(string name, bool ok, string note = "")
    {
        var c = new JsonObject { ["check"] = name, ["ok"] = ok };
        if (note.Length > 0 && (_verbose || !ok)) c["note"] = note;
        Checks.Add(c);
        if (!ok) Failed.Add(name);
        Console.Error.WriteLine((ok ? "PASS " : "FAIL ") + name + (note.Length > 0 && (!ok || _verbose) ? " — " + note : ""));
    }

    /// *body* on a thread of its own with a dispatcher, as the app's voice runs on its UI thread.
    static void OnUi(Func<Task> body)
    {
        var t = new Thread(() =>
        {
            var d = Dispatcher.CurrentDispatcher;
            SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext(d));
            d.InvokeAsync(async () =>
            {
                try { await body(); }
                catch (Exception e) { Check("the self-test ran to its end", false, e.ToString()); }
                finally { d.InvokeShutdown(); }
            });
            Dispatcher.Run();
        });
        t.SetApartmentState(ApartmentState.STA);
        t.Start();
        t.Join();
    }

    static async Task<bool> Until(double seconds, Func<bool> cond)
    {
        var end = DateTime.UtcNow.AddSeconds(seconds);
        while (DateTime.UtcNow < end)
        {
            if (cond()) return true;
            await Task.Delay(30);
        }
        return cond();
    }

    static Task Nap(double seconds) => Task.Delay(TimeSpan.FromSeconds(seconds));

    static DeckClient? DeckFrom(string[] args)
    {
        if (Program.Arg(args, "--deck") is not { } d || Program.Arg(args, "--token") is not { } t) return null;
        return new DeckClient { Base = d.TrimEnd('/'), Token = t, Version = Home.Version };
    }

    /// Silence as a deck streams it: *pieces* of *each* seconds, *gap* seconds apart. *fails*: it breaks off there.
    /// *odd*: cut in the middle of a sample. *gone*: the one listening let go of it.
    static LineSound Streamed(int pieces, double each = 0.1, double gap = 0, bool fails = false, bool odd = false,
        Action<int>? sent = null, Action? gone = null) => new LineSound.Pieces(24_000, Make(pieces, each, gap, fails, odd, sent, gone));

    static async IAsyncEnumerable<byte[]> Make(int pieces, double each, double gap, bool fails, bool odd, Action<int>? sent, Action? gone,
        [EnumeratorCancellation] CancellationToken stop = default)
    {
        var size = (int)(24_000 * each) * 2;
        try
        {
            for (var i = 0; i < pieces; i++)
            {
                if (i > 0 && gap > 0) await Task.Delay(TimeSpan.FromSeconds(gap), stop);
                stop.ThrowIfCancellationRequested();
                yield return new byte[odd ? size + (i % 2 == 0 ? 1 : -1) : size];
                sent?.Invoke(i + 1);
            }
            if (fails) throw new IOException("broke off");
        }
        finally
        {
            if (stop.IsCancellationRequested) gone?.Invoke();
        }
    }

    /// A stream that opens and sends nothing until it is let go of.
    static async IAsyncEnumerable<byte[]> Nothing(Action gone, [EnumeratorCancellation] CancellationToken stop = default)
    {
        try { await Task.Delay(Timeout.Infinite, stop); }
        finally { gone(); }
        yield break;
    }

    /// Silent mp3 (what a deck from before the streamed voice sends): frames with nothing in them, a second of it.
    static byte[] SilentMp3()
    {
        const int frame = 417;     // MPEG-1 layer III, 128 kbit/s, 44.1 kHz, one channel
        var o = new byte[frame * 40];
        for (var i = 0; i < 40; i++)
        {
            o[i * frame] = 0xFF;
            o[i * frame + 1] = 0xFB;
            o[i * frame + 2] = 0x90;
            o[i * frame + 3] = 0xC0;
        }
        return o;
    }

    /// A microphone with nobody at it: what is "said" is given by the test.
    sealed class TestMic : IMic
    {
        public Action<MicSound>? Each;
        public int Opened, Closed;
        public void Open(Action<MicSound> each) { Each = each; Opened++; }
        public void Close() { Each = null; Closed++; }

        /// *seconds* of a quiet tone, as a microphone gives it (48 kHz, floating point).
        public void Say(double seconds)
        {
            for (var n = 0; n < (int)Math.Round(seconds * 48_000 / 1024); n++)
            {
                var s = new float[1024];
                for (var i = 0; i < s.Length; i++) s[i] = 0.05f * MathF.Sin(i * 0.06f);
                Each?.Invoke(new MicSound(s, 48_000, 1));
            }
        }
    }

    /// The deck's ear, standing in: it keeps how much it was given, and says what it is told to.
    sealed class TestEar : IEar
    {
        public Action<Heard>? OnHeard { get; set; }
        public double Seconds;
        public int Finished, Cancelled;
        public string Says = "Open the report.";
        public bool Answers = true;
        readonly SynchronizationContext? _ui = SynchronizationContext.Current;
        public void Add(byte[] sound) => Seconds += sound.Length / 32_000.0;
        public void Finish()
        {
            Finished++;
            if (Answers) _ui?.Post(_ => OnHeard?.Invoke(new Heard(HeardKind.Done, Says)), null);
        }
        public void Cancel()
        {
            Cancelled++;
            OnHeard = null;
        }
    }

    // ── --say ──

    public static int Say(string[] args)
    {
        var text = Program.Arg(args, "--say") ?? "";
        var report = new Dictionary<string, object>();
        OnUi(async () =>
        {
            var sp = new Speaker { Volume = float.TryParse(Program.Arg(args, "--volume"), System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : 1 };
            var deck = DeckFrom(args);
            var here = args.Contains("--pc") || deck == null;
            sp.UseDeck = () => !here;
            if (deck != null) sp.Fetch = (t, lang, stop) => deck.SpeakAsync(t, lang, "", stop);
            var line = SpokenLine.Done(text, null) ?? "";
            sp.Say(line);
            await Until(60, () => !sp.Speaking);
            var last = sp.SaidLines.LastOrDefault();
            report["line"] = line;
            report["language"] = SpokenLine.Language(line) ?? "";
            report["through"] = last?.Through ?? "";
            report["end"] = last?.End.ToString().ToLowerInvariant() ?? "";
            report["problem"] = sp.Problem ?? "";
        });
        Program.Print(report);
        return 0;
    }

    // ── --selftest-voice ──

    public static int Selftest(string[] args)
    {
        _verbose = args.Contains("--verbose");
        OnUi(() => Run(args));
        Console.WriteLine(new JsonObject
        {
            ["ok"] = Failed.Count == 0, ["passed"] = Checks.Count - Failed.Count,
            ["failed"] = new JsonArray(Failed.Select(f => (JsonNode)f).ToArray()), ["checks"] = Checks.DeepClone(),
        }.ToJsonString(Program.Json));
        Console.Out.Flush();
        return Failed.Count == 0 ? 0 : 1;
    }

    const string Long = "I renamed the three files in the folder. The first one is now called summary. The second and the third keep their dates, with the client's name in front. "
        + "I also found two duplicates and left them where they were, because their sizes differ. Tell me whether to remove them. There is one more thing worth a look in the archive folder.";

    const string Hr = "Preimenovao sam tri datoteke u mapi. Prva se sada zove sažetak. Druga i treća zadržale su svoje datume, s imenom klijenta ispred. "
        + "Pronašao sam i dva duplikata i ostavio ih gdje su bili, jer im se veličine razlikuju. Javi mi treba li ih ukloniti. Ima još jedna stvar u arhivi koju vrijedi pogledati.";

    static async Task Run(string[] args)
    {
        // ── What is said ──
        var marked = "## Result\n\n**Done** — saved `report.md` to [the folder](vfs://files/out).\n\n```\nrm -rf build\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nSee https://example.com/x for more ✅";
        var plain = SpokenLine.Plain(marked);
        Check("markup, code, tables, addresses and pictures aren't read out",
            plain.StartsWith("Result. Done — saved report.md to the folder.", StringComparison.Ordinal) && !plain.Contains("rm -rf")
            && !new[] { "#", "*", "`", "|", "vfs:", "http", "✅" }.Any(plain.Contains), plain);
        var list = SpokenLine.Plain("Found:\n- one invoice\n- two receipts\n");
        Check("a list reads as sentences", list == "Found: one invoice. two receipts.", list);
        var token = SpokenLine.Plain("Sent to ⟦PERSON_2⟧ at ⟦ORG_7:2⟧.");
        Check("a hidden name's token is read as its words", token == "Sent to PERSON 2 at ORG 7.", token);
        var tags = SpokenLine.Plain("<b>Done</b><br/> and <span class=\"x\">saved</span>");
        Check("“<2 s” and “>5 s” are text, not a tag; a real tag isn't read out",
            SpokenLine.Plain("Pages with load time <2s: 14. Pages >5s: 3.") == "Pages with load time <2s: 14. Pages >5s: 3." && tags == "Done and saved", tags);
        var signs = SpokenLine.Plain("✔️ Saved 1️⃣ first ⚠️ check it");
        Check("signs shown as pictures aren't read out either", signs == "Saved first check it", signs);
        var marks = SpokenLine.Plain("Wrote my_file_name.txt and 2*3 is 6");
        Check("snake_case and a file name keep their marks", marks == "Wrote my_file_name.txt and 2*3 is 6", marks);

        var shortLine = SpokenLine.Short(Long);
        Check("a long answer is said as its first sentence, two when both are short",
            !shortLine.Whole && shortLine.Line == "I renamed the three files in the folder. The first one is now called summary.", shortLine.Line);
        var work = "Done — column A is copied over.\n\n**Book1 → Book2:** I selected column A in `sales-2026` (the 14-row column: header + 12 products + TOTAL), copied it, and pasted it into A1.\n\n**Verified:**\n- 14 rows";
        Check("a report is said as its outcome", SpokenLine.Done(work, null) == "Done — column A is copied over.", SpokenLine.Done(work, null) ?? "");
        var onDisk = "Both files are on disk (11,402 and 8,454 bytes): `~/Documents/Work/sales.xlsx` and /Users/ana/Notes/plan.md.";
        Check("file names are said without their folders, asides not at all",
            SpokenLine.Done(onDisk, null) == "Both files are on disk: sales.xlsx and plan.md.", SpokenLine.Done(onDisk, null) ?? "");
        var folder = SpokenLine.Done("Here is what is in `~/Work/Plans/` (4 files):\n\n| a |\n|---|\n| 1 |\n\nAll of it is from this week.", null) ?? "";
        Check("a folder is said by its name, and what introduces a table ends there", folder == "Here is what is in Plans. All of it is from this week.", folder);
        var asks = "The table is in the new document. It has six columns, every heading is bold and the totals are formulas, so they follow the numbers. Nothing is saved yet. Want me to save it, and where?";
        Check("a question at the end waits for the person, so it is said",
            SpokenLine.Done(asks, null) == "The table is in the new document. Want me to save it, and where?", SpokenLine.Done(asks, null) ?? "");
        var turned = SpokenLine.Done("The workbook is saved. But it went to another folder, because the one you named is read-only and Excel wouldn't write there at all today.", null) ?? "";
        var dash = SpokenLine.Done("The workbook is saved — but it went to another folder, because the one you named is read-only and Excel wouldn't write there.", null) ?? "";
        Check("what turns the good news round isn't left out", turned.Contains("But it went to another folder") && dash.Contains("but it went to another folder"), turned + " | " + dash);
        Check("a step is its newest sentence",
            SpokenLine.Step("Book1 is the sales file, its used range is A1 to F14 and it has formulas. Let me select column A.") == "Let me select column A."
            && SpokenLine.Step("Copied. Now pasting into A1.") == "Copied. Now pasting into A1.", SpokenLine.Step("Copied. Now pasting into A1.") ?? "");
        var brief = SpokenLine.Short("Saved. Two files changed.");
        Check("a short answer is said whole", brief.Whole && brief.Line == "Saved. Two files changed.", brief.Line);
        var one = SpokenLine.Short(string.Concat(Enumerable.Repeat("and then another thing happened ", 12)));
        Check("one endless sentence is cut at a word",
            !one.Whole && one.Line.Length <= SpokenLine.Limit + 1 && one.Line.EndsWith('…') && !one.Line.EndsWith(" …"), one.Line);
        var doneLong = SpokenLine.Done(Long, null) ?? "";
        Check("nothing is added after the beginning of a long answer", doneLong == shortLine.Line, doneLong);
        var doneHr = SpokenLine.Done(Hr, null) ?? "";
        Check("… and after another language nothing in English is added", doneHr.Length > 0 && !doneHr.Contains("Captain") && Hr.StartsWith(doneHr, StringComparison.Ordinal), doneHr);
        Check("the language of a line is told (English, Croatian), and not guessed from a word",
            SpokenLine.Language(Long) == "en" && SpokenLine.Language(Hr) == "hr" && SpokenLine.Language("OK.") == null,
            $"{SpokenLine.Language(Long) ?? "null"} {SpokenLine.Language(Hr) ?? "null"}");
        Check("a run that failed says so, shortly",
            SpokenLine.Done("", "The agent isn't running. Start it in Flight Deck.") == "It didn't work. The agent isn't running. Start it in Flight Deck.");
        Check("a run with nothing to tell says “Done.”; nothing but pictures and code says “Done.” too",
            SpokenLine.Done("", null) == "Done." && SpokenLine.Done("```\nx\n```", null) == "Done.");
        var none = new Receipt("Nothing was done on your PC", 0, 0, 0, 0);
        var some = new Receipt("On your PC: 1 action in Notepad, it showed a change", 1, 0, 1, 0);
        Check("“Done.” is never said of a run the count shows did nothing here",
            SpokenLine.Done("", null, none) == "Nothing was done on your PC." && SpokenLine.Done("", null, some) == "Done."
            && SpokenLine.Done("It is four.", null, none) == "It is four.");
        var narrated = System.Text.Json.JsonSerializer.Deserialize<List<RunEvent>>(
            """[{"kind":"status","text":"Sent to Scout"},{"kind":"status","text":"Opening Notepad.","narration":true}]""",
            new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true });
        Check("the agent's own words are told from the deck's status lines", narrated?.Select(e => e.narration == true).SequenceEqual(new[] { false, true }) == true);
        const string title = "Let Scout use Notepad?";
        Check("a question on the PC is said by its title, with how it is answered", SpokenLine.Question(title) == "Let Scout use Notepad? Click your answer on the PC.",
            SpokenLine.Question(title));

        // ── Whose words ──
        const string saying = "I renamed the three files in the folder. The first one is now called summary.";
        Check("Captain's own line coming back through the microphone isn't the person",
            !BargeIn.Person("i renamed the three files in the folder the first one is now called summary", saying)
            && !BargeIn.Person("I renamed the three", saying) && !BargeIn.Person("", saying));
        Check("one word misheard in it isn't the person either", !BargeIn.Person("i renamed the tree files in the folder", saying)
            && !BargeIn.Person("i renamed the three files in the holder the first one", saying));
        Check("a word heard a little differently is still Captain's (renamed, renaming)", !BargeIn.Person("i renaming the three filed", saying));
        Check("two words in a row that aren't in the line are the person",
            BargeIn.Person("i renamed the three wait open the second", saying) && BargeIn.Person("not that", saying));
        Check("“stop” alone is the person, in their language too",
            BargeIn.Person("i renamed the three files stop", saying) && BargeIn.Person("stani", saying) && BargeIn.Person("Arrête", saying));
        Check("“stop” that Captain itself is saying isn't the person", !BargeIn.Person("the stop was added to the route", "The stop was added to the route."));
        var theirs = BargeIn.Theirs("I renamed the three Wait, open the second one", saying);
        Check("the person's words are kept without Captain's before them",
            theirs == "Wait, open the second one" && BargeIn.Theirs("i renamed the three files", saying) == "", theirs);
        Check("“stop”, “ok stop”, “stop it” mean stop; a sentence with stop in it doesn't",
            BargeIn.IsStop("Stop.") && BargeIn.IsStop("ok stop") && BargeIn.IsStop("Stop it") && BargeIn.IsStop("Prekini")
            && !BargeIn.IsStop("stop the music and play jazz") && !BargeIn.IsStop("") && !BargeIn.IsStop("wait"));
        Check("“don't stop”, “no, don't cancel”, “cancel that invoice”, “dosta dobro” don't mean stop",
            !BargeIn.IsStop("don't stop") && !BargeIn.IsStop("No, don't cancel") && !BargeIn.IsStop("Cancel that invoice") && !BargeIn.IsStop("dosta dobro"));
        Check("“stop” over Captain's voice is “stop” even with Captain's own words still coming in after it",
            BargeIn.StopOver("i renamed the three stop files in the", saying) && BargeIn.StopOver("ok stop", saying)
            && !BargeIn.StopOver("i renamed the three wait open the second", saying) && !BargeIn.StopOver("i renamed the three files", saying));
        const string figures = "Saved 50% of report.xlsx at 12:30.";
        Check("a line with figures in it is read out in words nobody can foretell: more words are needed there",
            BargeIn.Figures(figures) && !BargeIn.Figures(saying)
            && !BargeIn.Person("saved fifty percent of report dot xlsx at twelve thirty", figures)
            && BargeIn.Person("saved fifty percent no wait not that one", figures) && BargeIn.Person("saved fifty stop", figures));
        Check("Captain's voice is listened over only in the language the deck listens in",
            BargeIn.Hears(Long, "en-US") && !BargeIn.Hears(Hr, "en-US") && BargeIn.Hears(Hr, "hr-HR") && !BargeIn.Hears("Done.", "en-US"));

        // ── Listening over Captain's voice ──
        var over = new OverSpeech();
        Check("nothing heard counts before Captain speaks", !over.Heard("wait open the second", saying) && !over.Ended(SpeakEnd.Finished) && !over.Listening);
        over.Began();
        var quiet = over.Heard("i renamed the three", saying);
        var spoke = over.Heard("i renamed the three wait open", saying);
        Check("while Captain speaks, its own words don't stop it and the person's do", over.Listening && !quiet && spoke && over.Over == saying);
        Check("… once: more words don't stop it again",
            !over.Heard("i renamed the three wait open the second", null) && !over.Heard("i renamed the three wait open the second", saying));
        var keeps = !over.Ended(SpeakEnd.Voice) && over.Listening;
        var kept = over.Done("I renamed the three wait open the second one");
        Check("stopped by the person's voice, listening goes on and their words are what is kept",
            keeps && kept == "wait open the second one" && !over.Listening && over.Over == null, kept);
        over.Began();
        over.Heard("i renamed the three", saying);
        var dropped = over.Ended(SpeakEnd.Finished);
        Check("Captain finished and nobody spoke: listening is dropped and nothing heard is used",
            dropped && !over.Listening && over.Done("i renamed the three files in the folder") == "");
        over.Began();
        over.Heard("not that one", saying);
        over.Reset();
        Check("dropped by the person (sent, closed): nothing of it is left for the next time", !over.Listening && over.Over == null && over.Done("not that one") == "");
        over.Began();
        Check("Esc while nobody spoke drops listening too", over.Ended(SpeakEnd.Esc) && !over.Listening);

        // ── When it speaks ──
        Check("it speaks when the task was asked by voice, always, or never — as set",
            SpeakMode.Speaks(SpeakMode.Voice, true) && !SpeakMode.Speaks(SpeakMode.Voice, false)
            && SpeakMode.Speaks(SpeakMode.Always, false) && !SpeakMode.Speaks(SpeakMode.Never, true));

        await TheVoice();
        await Listening(DeckFrom(args), args.Contains("--hears"));

        var fading = new Speaker { Volume = 0, Locked = () => false, WatchesEsc = false, UseDeck = () => true };
        fading.Fetch = (_, _, _) => Task.FromResult(Streamed(20));
        var unheard = fading.DyingAway;
        fading.Say("Saved.");
        await Until(3, () => fading.Through.Length > 0);
        fading.Stop();
        var fresh = fading.DyingAway;
        await Nap(0.4);
        Check("Captain knows how long its voice may hang in the room", unheard == 0 && fresh > 0.2 && fading.DyingAway == 0, $"{fresh:0.00}");

        // ── A real deck's voice (checks/voice_check.py) ──
        if (DeckFrom(args) is { } deck)
        {
            var real = new Speaker { Volume = 0, Locked = () => false, WatchesEsc = false };
            real.Fetch = (t, lang, stop) => deck.SpeakAsync(t, lang, "", stop);
            VoiceInfo? info = null;
            try { info = await deck.VoiceInfoAsync(); } catch { }
            var expect = Program.Arg(args, "--expect") ?? "deck";
            Check("the deck says whether this PC's owner has a voice there", info != null && info.connected == (expect == "deck") && info.voices.Count > 0,
                $"connected {info?.connected}");
            DateTime? realStart = null;
            real.OnStart = (_, _) => realStart = DateTime.UtcNow;
            var t2 = DateTime.UtcNow;
            real.Say("Saved. Two files changed.");
            await Until(10, () => real.Through.Length > 0);
            await Until(15, () => !real.Speaking);
            var whole = real.SaidLines.LastOrDefault();
            if (double.TryParse(Program.Arg(args, "--made-in"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var slow))
            {
                var wait = ((realStart ?? DateTime.MaxValue) - t2).TotalSeconds;
                Check("the deck's voice begins well before the line is made", wait < slow * 0.6, $"{wait:0.00} s of {slow}");
                // Stopped mid-line: the deck hears of it (voice_check.py looks).
                real.Say("This one is stopped.");
                await Until(5, () => real.Through == "deck");
                real.Stop();
                await Nap(0.3);
            }
            Check(expect == "deck" ? "the line is said in the deck's voice" : "a deck with no voice: the line is said in this PC's own",
                whole?.Through == expect && whole.End == SpeakEnd.Finished, whole == null ? "nothing" : $"{whole.Through} {whole.End} {real.Problem}");
        }
    }

    static async Task TheVoice()
    {
        var sp = new Speaker { Volume = 0, Locked = () => false, WatchesEsc = false };
        var started = new List<string>();
        var ends = new List<SpeakEnd>();
        var kinds = new List<Speaker.Kind>();
        sp.OnStart = (line, kind) =>
        {
            started.Add(line);
            kinds.Add(kind);
        };
        sp.OnEnd = (_, why) => ends.Add(why);
        var asked = 0;
        Func<CancellationToken, Task<byte[]>> deckAnswer = _ => Task.FromResult(Pcm.Silence());
        Func<LineSound>? streamed = null;
        sp.Fetch = async (_, _, stop) =>
        {
            asked++;
            if (streamed != null) return streamed();
            return new LineSound.File(await deckAnswer(stop));
        };
        var withDeck = true;
        sp.UseDeck = () => withDeck;
        string Last() => sp.SaidLines.LastOrDefault() is { } s ? $"{s.Through} {s.End}" : "nothing";

        sp.Say("Saved. Two files changed.");
        var began = await Until(3, () => started.Count > 0);
        var wasSpeaking = sp.Speaking;
        var finished = await Until(4, () => !sp.Speaking);
        Check("the deck's sound is played, and the line ends when the sound does",
            began && wasSpeaking && finished && asked == 1 && started.SequenceEqual(new[] { "Saved. Two files changed." })
            && sp.SaidLines.Last().Through == "deck" && sp.SaidLines.Last().End == SpeakEnd.Finished && ends.SequenceEqual(new[] { SpeakEnd.Finished }), Last());

        deckAnswer = _ => throw new DeckError("No voice here.", 404);
        sp.Say("Done.");
        var pcBegan = await Until(8, () => sp.Through == "pc");
        var pcDone = await Until(12, () => !sp.Speaking);
        Check("the deck has no voice: this PC's own says the line",
            pcBegan && pcDone && sp.SaidLines.Last().Through == "pc" && sp.SaidLines.Last().End == SpeakEnd.Finished && started.Last() == "Done.", Last() + " " + sp.Problem);

        deckAnswer = _ => Task.FromResult("this is no sound at all, only a page that says something went wrong on the way"u8.ToArray());
        sp.Say("Done.");
        var notSound = await Until(8, () => sp.Through == "pc");
        await Until(12, () => !sp.Speaking);
        Check("the deck answers with something that isn't sound: this PC's own voice says the line", notSound && sp.SaidLines.Last().End == SpeakEnd.Finished, Last());

        deckAnswer = _ => Task.FromResult(SilentMp3());
        sp.Say("Saved.");
        var mp3 = await Until(6, () => sp.Through.Length > 0);
        var mp3Through = sp.Through;
        await Until(6, () => !sp.Speaking);
        Check("a whole mp3, as a deck from before the streamed voice sends it, is played",
            mp3 && mp3Through == "deck" && sp.SaidLines.Last().End == SpeakEnd.Finished, Last() + " " + sp.Problem);

        var lateArrived = false;
        deckAnswer = async _ =>
        {
            await Task.Delay(1500);
            lateArrived = true;
            return Pcm.Silence(3);
        };
        sp.DeckWait = 0.3;
        var t0 = DateTime.UtcNow;
        sp.Say("Done.");
        var latePc = await Until(6, () => sp.Through == "pc");
        var waited = (DateTime.UtcNow - t0).TotalSeconds;
        await Until(12, () => !sp.Speaking);
        await Nap(1.6);
        Check("the deck is late: this PC's voice speaks instead, and the late sound is never played",
            latePc && waited < 3 && !sp.Speaking && sp.SaidLines.Last().Through == "pc", $"{Last()} after {waited:0.0} s, late {lateArrived}");
        sp.DeckWait = 6;

        const string longLine = "This is a long line that goes on for quite a while so that there is time to stop it before it comes to its end, and then a little more of it, and more.";
        deckAnswer = _ => Task.FromResult(Pcm.Silence(8));
        sp.Say(longLine);
        await Until(3, () => sp.Through == "deck" && started.LastOrDefault() == longLine);
        sp.Key(new EscWatch.Press(0x41, false, false));
        var afterOther = sp.Speaking;
        sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, true));
        var afterOurs = sp.Speaking;
        sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, true, false));
        var afterRepeat = sp.Speaking;
        var stopped = sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, false));
        Check("Esc stops the voice at once — the person's Esc, not another key, not one held down and not a key this app pressed",
            afterOther && afterOurs && afterRepeat && stopped && !sp.Speaking && sp.SaidLines.Last().End == SpeakEnd.Esc, Last());
        Check("Esc with nothing being said does nothing", !sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, false)));

        deckAnswer = _ => throw new DeckError("No voice here.", 404);
        sp.Say(longLine);
        await Until(8, () => sp.Through == "pc" && started.LastOrDefault() == longLine);
        await Nap(0.3);
        var escPc = sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, false));
        await Nap(0.4);
        Check("… this PC's own voice too", escPc && !sp.Speaking && sp.SaidLines.Last().End == SpeakEnd.Esc && sp.SaidLines.Last().Through == "pc", Last());

        deckAnswer = _ => Task.FromResult(Pcm.Silence(8));
        var before = sp.SaidLines.Count;
        sp.Say(longLine);
        await Until(3, () => sp.Through == "deck");
        deckAnswer = _ => Task.FromResult(Pcm.Silence(0.3));
        sp.Say("Saved.");
        var second = await Until(4, () => !sp.Speaking);
        Check("a new line takes the place of the one being said",
            second && sp.SaidLines.Count == before + 2 && sp.SaidLines[before].End == SpeakEnd.Replaced && sp.SaidLines[before + 1].Line == "Saved."
            && sp.SaidLines[before + 1].End == SpeakEnd.Finished, Last());

        deckAnswer = async _ =>
        {
            await Task.Delay(500);
            return Pcm.Silence(2);
        };
        var startsBefore = started.Count;
        sp.Say("Saved.");
        await Nap(0.1);
        sp.Stop();
        await Nap(1.0);
        Check("stopped while the deck was still making the sound: nothing is played afterwards",
            !sp.Speaking && started.Count == startsBefore && sp.SaidLines.Last().End == SpeakEnd.Closed && sp.SaidLines.Last().Through == "", Last());

        withDeck = false;
        var askedBefore = asked;
        sp.Say("Done.");
        await Until(8, () => sp.Through == "pc");
        await Until(12, () => !sp.Speaking);
        Check("set to this PC's voice: the deck isn't asked", asked == askedBefore && sp.SaidLines.Last().Through == "pc" && sp.SaidLines.Last().End == SpeakEnd.Finished, Last());

        sp.Say("Ovo je rečenica na jeziku za koji ovo računalo možda nema glas.", language: "zz");
        await Nap(0.2);
        Check("no voice on this PC for the line's language: it says nothing, and says why in the panel",
            Speaker.PcVoice("zz") == null && !sp.Speaking && sp.SaidLines.Last().End == SpeakEnd.Failed && (sp.Problem ?? "").Contains("no voice"), sp.Problem ?? "");
        Check("this PC has a voice for its own language", Speaker.PcVoice(null) != null && Speaker.PcVoice("en") != null,
            Speaker.PcVoice(null)?.DisplayName ?? "none");
        withDeck = true;

        // A question on the PC.
        deckAnswer = _ => Task.FromResult(Pcm.Silence(6));
        var questions = false;
        sp.SpeaksQuestions = () => questions;
        const string title = "Let Scout use Notepad?";
        var saidBefore = sp.SaidLines.Count;
        sp.Question(title);
        await Nap(0.3);
        var silent = !sp.Speaking && sp.SaidLines.Count == saidBefore;
        questions = true;
        sp.Question(title);
        var askedAloud = await Until(3, () => sp.Through == "deck" && sp.Line == SpokenLine.Question(title));
        sp.QuestionOver();
        Check("a question on the PC is said only when questions are said, and stops when it is answered",
            silent && askedAloud && !sp.Speaking && sp.SaidLines.Last().End == SpeakEnd.Closed, Last());
        sp.Question(title);
        await Until(3, () => sp.Through == "deck");
        sp.Say("Saved.");
        await Until(3, () => sp.Line == "Saved." && sp.Through == "deck");
        sp.QuestionOver();
        var keptOn = sp.Speaking;
        sp.Stop();
        Check("… and a line said since then isn't cut by that answer", keptOn);

        // The microphone is the person's; a sound that never reports its end.
        var mic = true;
        sp.MicOn = () => mic;
        var saidMic = sp.SaidLines.Count;
        sp.Say("Saved.");
        await Nap(0.3);
        Check("Captain doesn't talk while the person's microphone is on", !sp.Speaking && sp.SaidLines.Count == saidMic);
        mic = false;
        deckAnswer = _ => Task.FromResult(Pcm.Silence(3));
        sp.Slack = -2.5;
        sp.Say("Saved.");
        var cut = await Until(2, () => sp.SaidLines.Count == saidMic + 1 && !sp.Speaking);
        Check("a line whose sound doesn't report its end in time is ended anyway", cut && sp.SaidLines.Last().End == SpeakEnd.Failed, Last());
        sp.Slack = 4;
        deckAnswer = _ => Task.FromResult(Pcm.Silence(0.2));
        kinds.Clear();
        sp.Say("Saved.", Speaker.Kind.Sample);
        await Until(3, () => !sp.Speaking && kinds.Count == 1);
        sp.Question(title);
        await Until(3, () => !sp.Speaking && kinds.Count == 2);
        Check("what begins to sound says what it is: the end of a run, a question, the sample in Settings",
            kinds.SequenceEqual(new[] { Speaker.Kind.Sample, Speaker.Kind.Question }), string.Join(",", kinds));

        var isLocked = true;
        sp.Locked = () => isLocked;
        var saidLocked = sp.SaidLines.Count;
        sp.Say("Saved.");
        sp.Question(title);
        await Nap(0.3);
        Check("nothing is said aloud while the PC is locked", !sp.Speaking && sp.SaidLines.Count == saidLocked);
        isLocked = false;

        // ── The deck's voice while it is being made ──
        questions = false;
        var sent = 0;
        var gone = 0;
        streamed = () => Streamed(8, gap: 0.15, sent: n => sent = n);
        var startsNow = started.Count;
        var t1 = DateTime.UtcNow;
        sp.Say("Saved. Two files changed.");
        var early = await Until(3, () => started.Count == startsNow + 1);
        var sentThen = sent;
        var streamDone = await Until(6, () => !sp.Speaking);
        var lasted = (DateTime.UtcNow - t1).TotalSeconds;
        Check("streamed sound: the voice begins while the line is still being made, and ends when all of it was played",
            early && sentThen < 5 && streamDone && sent == 8 && sp.SaidLines.Last().Through == "deck" && sp.SaidLines.Last().End == SpeakEnd.Finished && lasted > 1.0,
            $"{Last()}, began after {sentThen} of 8 pieces, lasted {lasted:0.00} s");

        streamed = () => Streamed(6, each: 0.2, odd: true);
        t1 = DateTime.UtcNow;
        sp.Say("Saved.");
        await Until(4, () => !sp.Speaking);
        var quick = (DateTime.UtcNow - t1).TotalSeconds;
        Check("streamed sound that comes all at once, cut mid-sample, is played for as long as it lasts",
            sp.SaidLines.Last().End == SpeakEnd.Finished && sp.SaidLines.Last().Through == "deck" && quick > 1.0 && quick < 2.6, $"{Last()} {quick:0.00} s");

        streamed = () => Streamed(1, each: 0.04);
        sp.Say("Ok.");
        var tiny = await Until(3, () => !sp.Speaking);
        Check("streamed sound shorter than what is gathered first is played too",
            tiny && sp.SaidLines.Last().Through == "deck" && sp.SaidLines.Last().End == SpeakEnd.Finished, Last());

        streamed = () => Streamed(3, gap: 0.6);
        sp.Say("Saved.");
        var gaps = await Until(5, () => !sp.Speaking);
        Check("a piece that comes late is waited for, not taken for the end", gaps && sp.SaidLines.Last().End == SpeakEnd.Finished, Last());

        streamed = () => Streamed(60, gap: 0.1, sent: n => sent = n, gone: () => gone++);
        startsNow = started.Count;
        sp.Say(longLine);
        await Until(3, () => started.Count == startsNow + 1);
        var escStream = sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, false));
        await Nap(0.3);
        var sentAtStop = sent;
        await Nap(0.5);
        Check("Esc stops streamed sound at once, and the deck is let go of: no more of it is made",
            escStream && !sp.Speaking && sp.SaidLines.Last().End == SpeakEnd.Esc && gone == 1 && sent == sentAtStop && sentAtStop < 60,
            $"{Last()}, {sent} sent, gone {gone}");

        streamed = () => Streamed(3, fails: true);
        sp.Say("Saved.");
        await Until(4, () => !sp.Speaking);
        Check("streamed sound that breaks off: what came is played, the line isn't said again in another voice",
            sp.SaidLines.Last().Through == "deck" && sp.SaidLines.Last().End == SpeakEnd.Failed, Last());

        streamed = () => Streamed(0, fails: true);
        sp.Say("Done.");
        var nonePc = await Until(8, () => sp.Through == "pc");
        await Until(12, () => !sp.Speaking);
        Check("streamed sound that breaks off before it began: this PC's own voice says the line", nonePc && sp.SaidLines.Last().End == SpeakEnd.Finished, Last());

        sp.DeckWait = 0.3;
        gone = 0;
        streamed = () => new LineSound.Pieces(24_000, Nothing(() => gone++));
        sp.Say("Done.");
        var neverPc = await Until(6, () => sp.Through == "pc");
        await Until(12, () => !sp.Speaking);
        Check("a stream that opens and sends nothing: this PC's own voice after the wait, and the deck is let go of",
            neverPc && gone == 1 && sp.SaidLines.Last().End == SpeakEnd.Finished, $"{Last()}, gone {gone}");
        sp.DeckWait = 6;

        // ── What the agent is doing, said while it works ──
        Check("what the agent does is said short, as plain words; nothing but code or signs isn't said",
            SpokenLine.Step("**Opening** `Notepad` now") == "Opening Notepad now" && SpokenLine.Step("```\nx\n```") == null
            && SpokenLine.Step("— … 1.") == null && (SpokenLine.Step(Long) ?? "").Length <= 81);
        streamed = () => Streamed(8);
        sp.NewRun();
        kinds.Clear();
        var mark = sp.SaidLines.Count;
        sp.Step("Opening Notepad.");
        await Until(2, () => sp.Through == "deck");
        sp.Step("Reading the first page.");
        sp.Step("Adding the totals.");
        var first1 = sp.Line;
        var bothSaid = await Until(6, () => sp.SaidLines.Count == mark + 2 && !sp.Speaking);
        var lastTwo = sp.SaidLines.Skip(sp.SaidLines.Count - 2).ToList();
        Check("a note never cuts in: it waits for the line being said, and of several only the newest is said",
            first1 == "Opening Notepad." && bothSaid && lastTwo.Select(s => s.Line).SequenceEqual(new[] { "Opening Notepad.", "Adding the totals." })
            && lastTwo.All(s => s.End == SpeakEnd.Finished) && kinds.SequenceEqual(new[] { Speaker.Kind.Step, Speaker.Kind.Step }),
            string.Join(" | ", lastTwo.Select(s => s.Line)));

        mark = sp.SaidLines.Count;
        sp.Step("Saving the file.");
        await Until(2, () => sp.Through == "deck");
        sp.Step("Closing Notepad.");
        sp.Say("Saved. Two files changed.");
        await Until(6, () => !sp.Speaking);
        await Nap(0.3);
        Check("how the task ended is said at once, in place of a note, and no older note comes after it",
            sp.SaidLines.Count == mark + 2 && sp.SaidLines[mark].End == SpeakEnd.Replaced && sp.SaidLines[mark + 1].Line == "Saved. Two files changed."
            && sp.SaidLines[mark + 1].End == SpeakEnd.Finished && !sp.Speaking, string.Join(" | ", sp.SaidLines.Skip(mark).Select(s => s.Line)));

        sp.NewRun();
        mark = sp.SaidLines.Count;
        sp.Step("Opening Notepad.");
        await Until(2, () => sp.Through == "deck");
        sp.Step("Reading the first page.");
        sp.Key(new EscWatch.Press(EscWatch.VK_ESCAPE, false, false));
        sp.Step("Adding the totals.");
        await Nap(0.4);
        var quietNow = !sp.Speaking && sp.SaidLines.Count == mark + 1 && sp.Hushed;
        sp.Say("Saved.");
        await Until(4, () => !sp.Speaking);
        var endSaid = sp.SaidLines.Count == mark + 2 && sp.SaidLines.Last().Line == "Saved." && sp.SaidLines.Last().End == SpeakEnd.Finished;
        sp.NewRun();
        sp.Step("Opening Mail.");
        await Until(4, () => !sp.Speaking);
        Check("Esc quiets the notes for the rest of the task; its end is still said, and the next task's notes are",
            quietNow && endSaid && sp.SaidLines.Last().Line == "Opening Mail." && sp.SaidLines.Last().End == SpeakEnd.Finished,
            string.Join(" | ", sp.SaidLines.Skip(mark).Select(s => s.Line)));

        mic = true;
        mark = sp.SaidLines.Count;
        sp.Step("Opening Mail.");
        await Nap(0.2);
        mic = false;
        isLocked = true;
        sp.Step("Reading Mail.");
        await Nap(0.2);
        isLocked = false;
        Check("no note is said into the person's microphone, nor on a locked PC", sp.SaidLines.Count == mark && !sp.Speaking);
    }

    /// The person's words: the deck listens, and where it can't the person is told. *deck*: a real deck's address.
    static async Task Listening(DeckClient? deck, bool hears)
    {
        var mic = new TestMic();
        var v = new Listen(mic);
        var ends = new List<(string Text, bool Silence, bool BrokeOff)>();
        v.OnFinish = (text, silence) => ends.Add((text, silence, v.BrokeOff));
        string Note() => (ends.Count > 0 ? $"“{ends[^1].Text}” {ends[^1].Silence} {ends[^1].BrokeOff}" : "no end") + $", problem: {v.Problem ?? "none"}";

        // A deck that isn't there.
        var nobody = new DeckEar.Deck("http://127.0.0.1:9", "x", new[] { "en" });
        v.Start(nobody);
        var opened = v.Listening;
        mic.Say(0.5);
        var ended = await Until(6, () => ends.Count == 1);
        Check("a deck that can't be reached: the person is told (with Windows' own voice typing), nothing counts as said, the microphone is closed",
            opened && ended && ends[^1] == ("", false, true) && v.Problem?.Contains("didn't listen") == true && v.Problem.Contains("Win+H")
            && mic.Closed == 1 && !v.Busy, Note());

        v.Start(null);
        Check("Captain isn't connected: it says so at once, and the microphone isn't opened",
            !v.Busy && mic.Opened == 1 && v.Problem?.Contains("connect it") == true && ends.Count == 1, Note());

        // The deck's ear, standing in.
        var ears = new List<TestEar>();
        v.MakeEar = _ =>
        {
            ears.Add(new TestEar());
            return ears[^1];
        };
        v.Start(nobody);
        mic.Say(0.3);
        v.Cancel();
        await Nap(0.3);
        Check("dropped: nothing counts as said, and no one goes on listening",
            ends.Count == 1 && !v.Busy && ears[^1].Cancelled == 1 && ears[^1].Finished == 0 && mic.Each == null, Note());

        v.Start(nobody);
        mic.Say(0.6);
        v.Stop();
        var done = await Until(3, () => ends.Count == 2);
        Check("stopped: the deck gets all that was said, made what it takes (16 kHz, one channel), and its last words are what was said",
            done && ends[^1] == ("Open the report.", false, false) && Math.Abs(ears[^1].Seconds - 0.6) < 0.05 && v.Problem == null, $"{Note()}, {ears[^1].Seconds:0.00} s");

        // The held key: letting go before a word was said doesn't end it.
        v.Start(nobody);
        v.Released();
        await Nap(0.3);
        var goesOn = v.Listening;
        mic.Say(0.5);
        ears[^1].OnHeard?.Invoke(new Heard(HeardKind.Text, "Open the"));
        var live = v.Text;
        v.Released();
        await Until(3, () => ends.Count == 3);
        Check("the held key let go before a word was said: Captain goes on listening; after one, that ends it",
            goesOn && live == "Open the" && ends.Count == 3 && ends[^1].Text == "Open the report." && !v.Busy, Note());

        v.SilenceSeconds = 0.6;
        v.Start(nobody);
        mic.Say(0.4);
        ears[^1].OnHeard?.Invoke(new Heard(HeardKind.Text, "Open the report"));
        var pause = await Until(4, () => ends.Count == 4);
        Check("a pause after the words ends it", pause && ends[^1].Silence && ends[^1].Text == "Open the report." && !v.Busy, Note());
        v.SilenceSeconds = 1.8;

        v.Start(nobody);
        mic.Say(0.4);
        ears[^1].OnHeard?.Invoke(new Heard(HeardKind.Text, "Open the second"));
        ears[^1].OnHeard?.Invoke(new Heard(HeardKind.Failed, "try again"));
        await Until(2, () => ends.Count == 5);
        Check("listening that breaks off midway: the words so far stay, marked as not all, and the person is told",
            ends.Count == 5 && ends[^1] == ("Open the second", false, true) && v.Problem?.Contains("broke off") == true, Note());

        v.Tail = 0.4;
        v.Start(nobody);
        ears[^1].Answers = false;
        mic.Say(0.3);
        ears[^1].OnHeard?.Invoke(new Heard(HeardKind.Text, "Open the"));
        v.Stop();
        var tail = await Until(2, () => ends.Count == 6);
        Check("the last words that never come back: what came is used, marked as not all",
            tail && ends[^1] == ("Open the", false, true) && v.Problem?.Contains("the last words didn't come back") == true, Note());
        v.Tail = 5;

        var rest = new TestEar();
        var skipping = new Sound(rest, 0.35);
        mic.Each = skipping.Add;
        mic.Say(1);
        mic.Each = null;
        Check("the first moment after Captain's own voice isn't used", Math.Abs(rest.Seconds - 0.65) < 0.05, $"{rest.Seconds:0.00}");

        var own = DeckEar.Languages("");
        Check("the languages hinted at: the chosen one, or this PC's own, each once",
            DeckEar.Languages("hr-HR").SequenceEqual(new[] { "hr" }) && own.Count > 0 && own.Distinct().Count() == own.Count, string.Join(",", own));
        Check("Captain listens over its own voice only when the sound is in the person's ears: speakers, screens and the unknown are not",
            Pcm.InEars(3) && Pcm.InEars(5) && Pcm.InEars(6) && !Pcm.InEars(1) && !Pcm.InEars(9) && !Pcm.InEars(10) && !Pcm.InEars(null),
            "now: " + (SoundOut.FormFactor() is { } f ? (Pcm.InEars(f) ? $"in the ears ({f})" : $"speakers ({f})") : "unknown"));
        Check("the held key listens, opening Captain with a click only where that was asked for, and Off is off",
            VoiceMode.Listens(VoiceMode.Button, true) && !VoiceMode.Listens(VoiceMode.Button, false) && VoiceMode.Listens(VoiceMode.Auto, false)
            && !VoiceMode.Listens(VoiceMode.Off, true));

        // The person is done before the screen has been read (checks/voice_check.py gives a token of its own, and a
        // settings folder of its own: nothing of the person's is read or written).
        if (Home.TokenOverride != null)
        {
            var c = new Brain();
            c.Prefs.VoiceAutoSend = false;
            var ear = new TestEar();
            c.Voice.Mic = new TestMic();
            c.Voice.MakeEar = _ => ear;
            c.Phase = Phase.Capturing;
            c.Voice.Start(nobody);
            await Until(6, () => ear.OnHeard != null);
            c.Voice.Stop();
            await Until(3, () => !c.Voice.Busy);
            var before = c.Typed;
            c.CapturedForTest(new ScreenCapture());
            Check("what was said before the screen had been read is in the task box once it has",
                before.Length == 0 && c.Typed == "Open the report." && c.Phase == Phase.Compose, $"{c.Phase} “{c.Typed}”");
            c.Close();
        }

        if (deck?.Token is not { } token) return;
        var real = new DeckEar.Deck(deck.Base, token, new[] { "en" });
        v.MakeEar = d => DeckEar.Make(d);
        var was = ends.Count;
        v.Start(real);
        mic.Say(0.6);
        if (hears)
        {
            var heard = await Until(5, () => v.Text.Length > 0);
            var soFar = v.Text;
            mic.Say(0.5);
            v.Stop();
            var finished = await Until(6, () => ends.Count == was + 1);
            Check("the deck's words come while the person still speaks, then the final ones",
                heard && !soFar.EndsWith('.') && finished && ends[^1].Text.EndsWith('.') && !ends[^1].BrokeOff && v.Problem == null, soFar + " → " + Note());

            v.SilenceSeconds = 0.6;
            v.Start(real);
            mic.Say(0.4);
            var pauseReal = await Until(6, () => ends.Count == was + 2);
            Check("a pause ends it", pauseReal && ends[^1].Silence && !v.Busy, Note());
            v.SilenceSeconds = 1.8;

            v.Start(real);
            mic.Say(0.4);
            await Until(5, () => v.Text.Length > 0);
            mic.Say(3.2);          // the stand-in breaks off here
            var broke = await Until(6, () => ends.Count == was + 3);
            Check("listening that breaks off midway: the words so far stay, marked as not all, and the person is told",
                broke && ends[^1].BrokeOff && ends[^1].Text.Length > 0 && v.Problem?.Contains("broke off") == true, Note());
        }
        else
        {
            var told = await Until(6, () => ends.Count == was + 1);
            Check("a deck that can't listen: the person is told, and nothing counts as said",
                told && ends[^1] == ("", false, true) && v.Problem?.Contains("didn't listen") == true && !v.Busy, Note());
        }
    }
}
