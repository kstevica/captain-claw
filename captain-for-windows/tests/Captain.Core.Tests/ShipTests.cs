// Shipping (Ship.cs): versions, the deck's update note, where the download is, the words for who signed a copy, and
// the value that opens Captain at sign-in. The update cases are the Mac's ShipCLI ones.

namespace Captain.Core.Tests;

public class ShipTests
{
    static Dictionary<string, object?> Note(string version, bool download = true, bool own = false, string signed = "") =>
        new() { ["version"] = version, ["download"] = download, ["own"] = own, ["signed"] = signed };

    [Fact]
    public void AVersionIsUpToFourDottedNumbers()
    {
        Assert.Equal(new[] { 0, 5 }, Updates.Key("0.5.0"));
        Assert.Equal(new[] { 1 }, Updates.Key("1"));
        Assert.Equal(new[] { 0, 10, 2, 1 }, Updates.Key("0.10.2.1"));
        Assert.Equal(new[] { 0 }, Updates.Key("0.0"));
        foreach (var bad in new[] { "dev", "", "1.2.3.4.5", "1..2", "-1.0", "1.0-beta", "9999999", "١.٢" }) Assert.Null(Updates.Key(bad));
    }

    [Fact]
    public void OlderSameNewerByNumbersNotByLetters()
    {
        Assert.Equal(UpdateState.Update, Updates.Compare("0.9.0", "0.10.0"));
        Assert.Equal(UpdateState.Same, Updates.Compare("0.2", "0.2.0"));
        Assert.Equal(UpdateState.Ahead, Updates.Compare("1.0", "0.9.9"));
        Assert.Equal(UpdateState.Update, Updates.Compare("0.2.0", "0.2.1"));
        Assert.Equal(UpdateState.Update, Updates.Compare("0.2", "0.2.0.1"));
        Assert.Equal(UpdateState.Unknown, Updates.Compare("dev", "0.2.0"));
        Assert.Equal(UpdateState.Unknown, Updates.Compare("0.2.0", ""));
    }

    [Fact]
    public void WhatTheDeckSaidIsWorkedOutHere()
    {
        var u = new Updates("0.2.0");
        Assert.False(u.Offer);
        Assert.Equal(UpdateState.Unknown, u.State);
        u.Heard(Note("0.3.0"));
        Assert.True(u.Offer);
        Assert.Equal("Captain for Windows 0.3.0 is ready — this one is 0.2.0.", u.Line);
        u.Later = "0.3.0";
        Assert.False(u.Offer);                                               // "Later" puts that version off…
        Assert.Equal(UpdateState.Update, u.State);
        u.Heard(Note("0.3.1"));
        Assert.True(u.Offer);                                                // …and only that one
        u.Heard(Note("0.3.1", download: false));
        Assert.False(u.Offer);                                               // a deck that hands out no app offers nothing
        u.Heard(Note("0.2.0"));
        Assert.Equal(UpdateState.Same, u.State);
        u.Heard(Note("0.1.9", own: true));
        Assert.True(u.DeckBehind);
        Assert.Contains("newer than your Flight Deck's copy (0.1.9)", u.Line);
        u.Heard(Note("0.1.9"));
        Assert.False(u.DeckBehind);
        Assert.Contains("links to (0.1.9)", u.Line);
        u.Heard(Note("0.3.1", own: true, signed: "CN=Example"));
        u.Later = "";
        var offered = u.Offer;
        Assert.Equal("CN=Example", u.ServedSigned);
        u.Forget();
        Assert.True(offered);
        Assert.False(u.Offer || u.CanDownload || u.ServedOwn);
        Assert.Equal(("", UpdateState.Unknown, ""), (u.Served, u.State, u.ServedSigned));
        u.Heard(Note("<b>9.9</b>\n"));
        Assert.Equal(("", UpdateState.Unknown, false), (u.Served, u.State, u.Offer));
        u.Heard(null);
        Assert.Equal(UpdateState.Unknown, u.State);
        var dev = new Updates("dev");
        dev.Heard(Note("0.3.0"));
        Assert.False(dev.Offer);
        Assert.Contains("development build", dev.Line);
    }

    [Fact]
    public void TheDownloadIsTheDecksOwnOnTheAddressThePersonConnectedTo()
    {
        Assert.Equal("https://deck.example.com/fd/clip/win-app.zip", Updates.DownloadUrl("https://deck.example.com/"));
        Assert.Equal("http://localhost:25080/fd/clip/win-app.zip", Updates.DownloadUrl("http://localhost:25080"));
        foreach (var bad in new[] { "", "file:///C:/Windows", "javascript:alert(1)", "deck.example.com" }) Assert.Null(Updates.DownloadUrl(bad));
    }

    [Fact]
    public void TheWordsForEachKindOfSignatureSayWhatAPersonCanDo()
    {
        Assert.Equal("Signed by Example Ltd.", new AppSignature(AppSignature.Kinds.Trusted, "Example Ltd").Words);
        Assert.Contains("Windows doesn't trust that certificate", new AppSignature(AppSignature.Kinds.Untrusted, "Test").Words);
        Assert.Contains("Don't use this copy", new AppSignature(AppSignature.Kinds.Broken).Words);
        Assert.StartsWith("Not signed", new AppSignature(AppSignature.Kinds.None).Words);
        Assert.True(new AppSignature(AppSignature.Kinds.Trusted).FitToHandOut);
        Assert.False(new AppSignature(AppSignature.Kinds.Untrusted).FitToHandOut);
        Assert.Equal(new[] { "trusted", "untrusted", "broken", "none" }, Enum.GetValues<AppSignature.Kinds>().Select(AppSignature.KindWord));
    }

    [Fact]
    public void StartAtSignInRunsThisCopyAndOnlyItsValueCounts()
    {
        var exe = @"C:\Tools\Captain\Captain for Windows.exe";
        Assert.Equal("\"C:\\Tools\\Captain\\Captain for Windows.exe\"", StartAtSignIn.ValueFor(exe));
        Assert.True(StartAtSignIn.IsThis(StartAtSignIn.ValueFor(exe), exe));
        Assert.True(StartAtSignIn.IsThis("\"c:\\tools\\captain\\CAPTAIN FOR WINDOWS.exe\" --tray", exe));
        Assert.True(StartAtSignIn.IsThis(@"C:\Tools\Captain\Captain for Windows.exe --tray", exe));
        Assert.False(StartAtSignIn.IsThis("\"D:\\Old\\Captain for Windows.exe\"", exe));       // a copy somewhere else
        Assert.False(StartAtSignIn.IsThis("", exe));
        Assert.False(StartAtSignIn.IsThis(null, exe));
    }

    [Fact]
    public void StreamSettingsOutOfAnOldFileFallBackToTheUsualOnes()
    {
        var dir = Path.Combine(Path.GetTempPath(), "captain-ship-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "prefs.json");
            File.WriteAllText(path, "{\"StreamService\":\"myspace\",\"StreamSize\":\"640x480\",\"StreamFps\":25,\"StreamKbps\":7,\"StreamOverlayCorner\":\"middle\",\"StreamOverlayShare\":0.9,\"StreamServers\":null,\"UpdateLater\":null}");
            var p = Prefs.Load(path);
            Assert.Equal(("twitch", "1920x1080", 30, 6000, "bottomRight", 0.3, ""), (p.StreamService, p.StreamSize, p.StreamFps, p.StreamKbps, p.StreamOverlayCorner, p.StreamOverlayShare, p.UpdateLater));
            Assert.NotNull(p.StreamServers);
            Assert.Equal("rtmps://live.twitch.tv/app", p.StreamAddress);
            var fresh = new Prefs();
            Assert.True(fresh.StreamOverlay && fresh.StreamAppSound && fresh.StreamVoice);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void WhoAmISaysWhichAppTheDeckHandsOut()
    {
        var json = new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        const string Said = """
            {"user": {"name": "P", "email": "p@example.test"}, "deck": {"name": "Deck"}, "agents": [],
             "screen": {"folder": "screen-clips", "actions": []},
             "win_app": {"version": "0.2.0", "yours": "0.1.0", "state": "update", "signed": "Example Publisher", "download": true, "own": true}}
            """;
        var me = System.Text.Json.JsonSerializer.Deserialize<MeInfo>(Said, json)!;
        var up = new Updates("0.1.0");
        up.Heard(me.win_app!.AsNote());
        Assert.Equal(("0.2.0", UpdateState.Update, true, true, "Example Publisher"), (up.Served, up.State, up.Offer, up.ServedOwn, up.ServedSigned));

        // A deck from before W6 says nothing of it: nothing is heard, nothing offered.
        var before = System.Text.Json.JsonSerializer.Deserialize<MeInfo>(Said.Replace("win_app", "another_note"), json)!;
        Assert.Null(before.win_app);
    }
}
