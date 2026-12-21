// The voice's text rules (Voice/): what is said, whose words are whose, the microphone's sound. The cases are the
// Mac's VoiceCLI.swift ones.

using Captain.Core;
using Captain.Core.Voice;
using Xunit;

namespace Captain.Core.Tests;

public class VoiceTests
{
    const string Long = "I renamed the three files in the folder. The first one is now called summary. The second and the third keep their dates, with the client's name in front. "
        + "I also found two duplicates and left them where they were, because their sizes differ. Tell me whether to remove them. There is one more thing worth a look in the archive folder.";

    const string Hr = "Preimenovao sam tri datoteke u mapi. Prva se sada zove sažetak. Druga i treća zadržale su svoje datume, s imenom klijenta ispred. "
        + "Pronašao sam i dva duplikata i ostavio ih gdje su bili, jer im se veličine razlikuju. Javi mi treba li ih ukloniti. Ima još jedna stvar u arhivi koju vrijedi pogledati.";

    const string Saying = "I renamed the three files in the folder. The first one is now called summary.";

    [Fact]
    public void MarkupCodeTablesAddressesAndPicturesArentReadOut()
    {
        var marked = "## Result\n\n**Done** — saved `report.md` to [the folder](vfs://files/out).\n\n```\nrm -rf build\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nSee https://example.com/x for more ✅";
        var plain = SpokenLine.Plain(marked);
        Assert.StartsWith("Result. Done — saved report.md to the folder.", plain);
        Assert.DoesNotContain("rm -rf", plain);
        foreach (var bad in new[] { "#", "*", "`", "|", "vfs:", "http", "✅" }) Assert.DoesNotContain(bad, plain);
    }

    [Fact]
    public void PlainWords()
    {
        Assert.Equal("Found: one invoice. two receipts.", SpokenLine.Plain("Found:\n- one invoice\n- two receipts\n"));
        Assert.Equal("Sent to PERSON 2 at ORG 7.", SpokenLine.Plain("Sent to ⟦PERSON_2⟧ at ⟦ORG_7:2⟧."));
        Assert.Equal("Pages with load time <2s: 14. Pages >5s: 3.", SpokenLine.Plain("Pages with load time <2s: 14. Pages >5s: 3."));
        Assert.Equal("Done and saved", SpokenLine.Plain("<b>Done</b><br/> and <span class=\"x\">saved</span>"));
        Assert.Equal("Saved first check it", SpokenLine.Plain("✔️ Saved 1️⃣ first ⚠️ check it"));
        Assert.Equal("Wrote my_file_name.txt and 2*3 is 6", SpokenLine.Plain("Wrote my_file_name.txt and 2*3 is 6"));
    }

    [Fact]
    public void ALongAnswerIsSaidAsItsBeginning()
    {
        var s = SpokenLine.Short(Long);
        Assert.False(s.Whole);
        Assert.Equal("I renamed the three files in the folder. The first one is now called summary.", s.Line);
        Assert.Equal(s.Line, SpokenLine.Done(Long, null));
        var work = "Done — column A is copied over.\n\n**Book1 → Book2:** I selected column A in `sales-2026` (the 14-row column: header + 12 products + TOTAL), copied it, and pasted it into A1.\n\n**Verified:**\n- 14 rows";
        Assert.Equal("Done — column A is copied over.", SpokenLine.Done(work, null));
        var onDisk = "Both files are on disk (11,402 and 8,454 bytes): `~/Documents/Work/sales.xlsx` and /Users/ana/Notes/plan.md.";
        Assert.Equal("Both files are on disk: sales.xlsx and plan.md.", SpokenLine.Done(onDisk, null));
        Assert.Equal("Here is what is in Plans. All of it is from this week.",
            SpokenLine.Done("Here is what is in `~/Work/Plans/` (4 files):\n\n| a |\n|---|\n| 1 |\n\nAll of it is from this week.", null));
        var asks = "The table is in the new document. It has six columns, every heading is bold and the totals are formulas, so they follow the numbers. Nothing is saved yet. Want me to save it, and where?";
        Assert.Equal("The table is in the new document. Want me to save it, and where?", SpokenLine.Done(asks, null));
    }

    [Fact]
    public void WhatTurnsTheGoodNewsRoundIsntLeftOut()
    {
        var turned = SpokenLine.Done("The workbook is saved. But it went to another folder, because the one you named is read-only and Excel wouldn't write there at all today.", null)!;
        var dash = SpokenLine.Done("The workbook is saved — but it went to another folder, because the one you named is read-only and Excel wouldn't write there.", null)!;
        Assert.Contains("But it went to another folder", turned);
        Assert.Contains("but it went to another folder", dash);
    }

    [Fact]
    public void StepsShortAnswersAndEndlessSentences()
    {
        Assert.Equal("Let me select column A.", SpokenLine.Step("Book1 is the sales file, its used range is A1 to F14 and it has formulas. Let me select column A."));
        Assert.Equal("Copied. Now pasting into A1.", SpokenLine.Step("Copied. Now pasting into A1."));
        Assert.Equal("Opening Numbers now", SpokenLine.Step("**Opening** `Numbers` now"));
        Assert.Null(SpokenLine.Step("```\nx\n```"));
        Assert.Null(SpokenLine.Step("— … 1."));
        Assert.True((SpokenLine.Step(Long) ?? "").Length <= 81);
        var brief = SpokenLine.Short("Saved. Two files changed.");
        Assert.True(brief.Whole);
        Assert.Equal("Saved. Two files changed.", brief.Line);
        var one = SpokenLine.Short(string.Concat(Enumerable.Repeat("and then another thing happened ", 12)));
        Assert.False(one.Whole);
        Assert.True(one.Line.Length <= SpokenLine.Limit + 1);
        Assert.EndsWith("…", one.Line);
        Assert.False(one.Line.EndsWith(" …"));
    }

    [Fact]
    public void LanguagesAreTold()
    {
        var hr = SpokenLine.Done(Hr, null)!;
        Assert.NotEmpty(hr);
        Assert.DoesNotContain("Captain", hr);
        Assert.StartsWith(hr, Hr);
        Assert.Equal("en", SpokenLine.Language(Long));
        Assert.Equal("hr", SpokenLine.Language(Hr));
        Assert.Null(SpokenLine.Language("OK."));
        Assert.Equal("de", SpokenLine.Language("Die Datei ist gespeichert und der Ordner ist nicht leer."));
    }

    [Fact]
    public void RunsThatFailedOrDidNothing()
    {
        Assert.Equal("It didn't work. The agent isn't running. Start it in Flight Deck.",
            SpokenLine.Done("", "The agent isn't running. Start it in Flight Deck."));
        Assert.Equal("Done.", SpokenLine.Done("", null));
        Assert.Equal("Done.", SpokenLine.Done("```\nx\n```", null));
        var none = new Receipt("Nothing was done on your PC", 0, 0, 0, 0);
        var some = new Receipt("On your PC: 1 action in Notepad, it showed a change", 1, 0, 1, 0);
        Assert.Equal("Nothing was done on your PC.", SpokenLine.Done("", null, none));
        Assert.Equal("Done.", SpokenLine.Done("", null, some));
        Assert.Equal("It is four.", SpokenLine.Done("It is four.", null, none));
        Assert.Equal("Let Scout use Notepad? Click your answer on the PC.", SpokenLine.Question("Let Scout use Notepad?"));
    }

    [Fact]
    public void CaptainsOwnLineIsntThePerson()
    {
        Assert.False(BargeIn.Person("i renamed the three files in the folder the first one is now called summary", Saying));
        Assert.False(BargeIn.Person("I renamed the three", Saying));
        Assert.False(BargeIn.Person("", Saying));
        Assert.False(BargeIn.Person("i renamed the tree files in the folder", Saying));
        Assert.False(BargeIn.Person("i renamed the three files in the holder the first one", Saying));
        Assert.False(BargeIn.Person("i renaming the three filed", Saying));
        Assert.True(BargeIn.Person("i renamed the three wait open the second", Saying));
        Assert.True(BargeIn.Person("not that", Saying));
        Assert.True(BargeIn.Person("i renamed the three files stop", Saying));
        Assert.True(BargeIn.Person("stani", Saying));
        Assert.True(BargeIn.Person("Arrête", Saying));
        Assert.False(BargeIn.Person("the stop was added to the route", "The stop was added to the route."));
        Assert.Equal("Wait, open the second one", BargeIn.Theirs("I renamed the three Wait, open the second one", Saying));
        Assert.Equal("", BargeIn.Theirs("i renamed the three files", Saying));
    }

    [Fact]
    public void Stop()
    {
        Assert.True(BargeIn.IsStop("Stop.") && BargeIn.IsStop("ok stop") && BargeIn.IsStop("Stop it") && BargeIn.IsStop("Prekini"));
        Assert.False(BargeIn.IsStop("stop the music and play jazz") || BargeIn.IsStop("") || BargeIn.IsStop("wait"));
        Assert.False(BargeIn.IsStop("don't stop") || BargeIn.IsStop("No, don't cancel") || BargeIn.IsStop("Cancel that invoice") || BargeIn.IsStop("dosta dobro"));
        Assert.True(BargeIn.StopOver("i renamed the three stop files in the", Saying) && BargeIn.StopOver("ok stop", Saying));
        Assert.False(BargeIn.StopOver("i renamed the three wait open the second", Saying) || BargeIn.StopOver("i renamed the three files", Saying));
        var figures = "Saved 50% of report.xlsx at 12:30.";
        Assert.True(BargeIn.Figures(figures));
        Assert.False(BargeIn.Figures(Saying));
        Assert.False(BargeIn.Person("saved fifty percent of report dot xlsx at twelve thirty", figures));
        Assert.True(BargeIn.Person("saved fifty percent no wait not that one", figures));
        Assert.True(BargeIn.Person("saved fifty stop", figures));
        Assert.True(BargeIn.Hears(Long, "en-US") && !BargeIn.Hears(Hr, "en-US") && BargeIn.Hears(Hr, "hr-HR") && !BargeIn.Hears("Done.", "en-US"));
    }

    [Fact]
    public void ListeningOverCaptainsVoice()
    {
        var over = new OverSpeech();
        Assert.False(over.Heard("wait open the second", Saying) || over.Ended(SpeakEnd.Finished) || over.Listening);
        over.Began();
        Assert.False(over.Heard("i renamed the three", Saying));
        Assert.True(over.Heard("i renamed the three wait open", Saying));
        Assert.Equal(Saying, over.Over);
        Assert.False(over.Heard("i renamed the three wait open the second", null) || over.Heard("i renamed the three wait open the second", Saying));
        Assert.False(over.Ended(SpeakEnd.Voice));
        Assert.True(over.Listening);
        Assert.Equal("wait open the second one", over.Done("I renamed the three wait open the second one"));
        Assert.False(over.Listening);
        over.Began();
        over.Heard("i renamed the three", Saying);
        Assert.True(over.Ended(SpeakEnd.Finished));
        Assert.Equal("", over.Done("i renamed the three files in the folder"));
        over.Began();
        Assert.True(over.Ended(SpeakEnd.Esc) && !over.Listening);
    }

    [Fact]
    public void Modes()
    {
        Assert.True(SpeakMode.Speaks(SpeakMode.Voice, true) && !SpeakMode.Speaks(SpeakMode.Voice, false)
            && SpeakMode.Speaks(SpeakMode.Always, false) && !SpeakMode.Speaks(SpeakMode.Never, true));
        Assert.True(VoiceMode.Listens(VoiceMode.Button, true) && !VoiceMode.Listens(VoiceMode.Button, false)
            && VoiceMode.Listens(VoiceMode.Auto, false) && !VoiceMode.Listens(VoiceMode.Off, true));
        Assert.True(Pcm.InEars(3) && Pcm.InEars(5) && Pcm.InEars(6));
        Assert.False(Pcm.InEars(1) || Pcm.InEars(9) || Pcm.InEars(10) || Pcm.InEars(null) || Pcm.InEars(2));
        Assert.Equal(new[] { "hr" }, DeckEar.Languages("hr-HR"));
        var own = DeckEar.Languages("");
        Assert.NotEmpty(own);
        Assert.Equal(own.Count, own.Distinct().Count());
    }

    sealed class Kept : IEar
    {
        public Action<Heard>? OnHeard { get; set; }
        public int Bytes, Finished, Cancelled;
        public void Add(byte[] sound) => Bytes += sound.Length;
        public void Finish() => Finished++;
        public void Cancel() => Cancelled++;
    }

    static MicSound Tone(double seconds, int rate = 48_000, int channels = 1)
    {
        var o = new List<MicSound>();
        var frames = (int)(seconds * rate);
        var s = new float[frames * channels];
        for (var i = 0; i < s.Length; i++) s[i] = 0.05f * MathF.Sin(i * 0.06f);
        return new MicSound(s, rate, channels);
    }

    [Fact]
    public void TheMicrophonesSoundIsMadeWhatTheDeckTakes()
    {
        var ear = new Kept();
        var sound = new Sound(ear);
        for (var i = 0; i < 47; i++) sound.Add(Tone(1024 / 48_000.0));   // a second in the pieces a microphone gives
        Assert.InRange(ear.Bytes / 32_000.0, 0.99, 1.01);
        var stereo = new Kept();
        new Sound(stereo).Add(Tone(0.5, 44_100, 2));
        Assert.InRange(stereo.Bytes / 32_000.0, 0.49, 0.51);
        var rest = new Kept();
        var skipping = new Sound(rest, 0.35);
        for (var i = 0; i < 47; i++) skipping.Add(Tone(1024 / 48_000.0));
        Assert.InRange(rest.Bytes / 32_000.0, 0.6, 0.7);
        skipping.Finish();
        skipping.Add(Tone(0.5));
        Assert.Equal(1, rest.Finished);
        Assert.InRange(rest.Bytes / 32_000.0, 0.6, 0.7);
    }

    [Fact]
    public void Wav()
    {
        var w = Pcm.ReadWav(Pcm.Silence(0.5));
        Assert.NotNull(w);
        Assert.Equal(16_000, w!.Rate);
        Assert.Equal(0.5, w.Seconds, 3);
        Assert.Null(Pcm.ReadWav("this is no sound at all, only a page that says something went wrong on the way"u8.ToArray()));
    }
}
