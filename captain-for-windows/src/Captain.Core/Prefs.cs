// The person's settings, as on the Mac (Prefs.swift): a JSON file of their own. The token is not here: it lives in
// Credential Manager, one per Flight Deck address.

using System.Text.Json;

namespace Captain.Core;

public sealed class Prefs
{
    public const string DefaultDeck = "http://localhost:25080";

    public string DeckUrl { get; set; } = DefaultDeck;
    /// rctrl | rshift | off: the key held alone to ask. Windows can't see fn (the Mac's default).
    public string HoldKey { get; set; } = "rctrl";
    public double HoldSeconds { get; set; } = 3;
    public bool WindowText { get; set; } = true;
    public bool Pointer { get; set; } = true;
    public bool CopyFallback { get; set; } = true;
    /// off | window | screen
    public string Screenshot { get; set; } = "off";
    public bool OcrFallback { get; set; } = true;
    public double TextSize { get; set; } = 13;
    public string AgentSlug { get; set; } = "";
    public double PanelHeight { get; set; } = 560;
    /// Turbo: a short request is done the quick way by Flight Deck (mac_turbo.py), checked with Jev or not, and with a
    /// picture of the window for Jev's check (off | send | describe).
    public bool Turbo { get; set; }
    public bool TurboJev { get; set; } = true;
    public string TurboPictures { get; set; } = "off";
    /// Live view (LiveFrames.cs): pictures of the window an agent is working go to the deck as it works.
    public bool LiveView { get; set; }
    public double LiveEvery { get; set; } = 1;
    public int LiveKeep { get; set; } = 10;
    /// The voice (Voice/): when Captain listens for the task (off | button | auto), whether what was said is sent by
    /// itself, and the language it is said in ("" is this PC's).
    public string VoiceMode { get; set; } = Voice.VoiceMode.Button;
    public bool VoiceAutoSend { get; set; }
    public string VoiceLocale { get; set; } = "";
    /// When a run's end is said aloud (never | voice | always), what the agent is doing too, whose voice (deck | pc),
    /// which of the deck's voices ("" is its own default), and whether the person may speak over it.
    public string SpeakMode { get; set; } = Voice.SpeakMode.Voice;
    public bool SpeakSteps { get; set; } = true;
    public string SpeakWith { get; set; } = Voice.SpeakWith.Deck;
    public string SpeakVoice { get; set; } = "";
    public bool SpeakInterrupt { get; set; }
    /// Going live (Stream/): where the stream goes (its key is in Credential Manager), the address the person gave for
    /// each service ("" is the service's usual one)…
    public string StreamService { get; set; } = Stream.StreamService.Twitch.Id;
    public Dictionary<string, string> StreamServers { get; set; } = new();
    /// …the picture (taken when a stream begins), Captain's window on top of it, and which sounds are in it (the
    /// microphone has its own button, off when a stream begins).
    public string StreamSize { get; set; } = "1920x1080";
    public int StreamFps { get; set; } = 30;
    public int StreamKbps { get; set; } = 6000;
    public bool StreamOverlay { get; set; } = true;
    public string StreamOverlayCorner { get; set; } = Stream.StageCorner.BottomRight;
    public double StreamOverlayShare { get; set; } = 0.3;
    public bool StreamAppSound { get; set; } = true;
    public bool StreamVoice { get; set; } = true;
    /// The version the person put off with "Later": the menu doesn't bring it up again.
    public string UpdateLater { get; set; } = "";

    /// Where the chosen service takes a stream in.
    public string StreamAddress => Stream.GoLiveRules.AddressFor(Stream.StreamService.Of(StreamService), StreamServers);

    public static readonly (string Id, string Label)[] TurboPictureWays =
    {
        ("off", "Off"), ("send", "Send a picture of the window"), ("describe", "Describe it first"),
    };

    /// What a request says about Turbo (null: not asked for). A request in words, to an agent that may work this PC,
    /// is then done the quick way by Flight Deck; one that isn't a quick job goes to the agent as before. A picture is
    /// only ever asked for together with Jev's check: nothing else would look at it.
    public Dictionary<string, object?>? TurboMeta(bool hands) => TurboMetaOf(Turbo, TurboJev, TurboPictures, hands);

    public static Dictionary<string, object?>? TurboMetaOf(bool on, bool jev, string pictures, bool hands) =>
        !on || !hands ? null : new() { ["jev"] = jev, ["pictures"] = jev && TurboPictureWays.Any(w => w.Id == pictures) ? pictures : "off" };

    public static readonly (string Id, string Label, string Short, int Vk)[] Keys =
    {
        ("rctrl", "Right Ctrl", "right Ctrl", 0xA3),
        ("rshift", "Right Shift", "right Shift", 0xA1),
        ("off", "Off", "", 0),
    };

    public static readonly (string Id, string Label)[] Shots =
    {
        ("off", "Off"), ("window", "The front window"), ("screen", "The whole screen"),
    };

    public static readonly (string Label, double Size)[] TextSizes =
    {
        ("Small", 12), ("Medium", 13), ("Large", 15), ("Larger", 17),
    };

    public int KeyVk => Keys.FirstOrDefault(k => k.Id == HoldKey).Vk;

    /// "right Ctrl", or "" when the key is off.
    public string KeyShort => Keys.FirstOrDefault(k => k.Id == HoldKey).Short ?? "";

    public static double ClampHold(double s) => Math.Clamp(Math.Round(s * 2) / 2, 0.5, 5);

    public static double ClampHeight(double h) => Math.Max(360, h);

    /// An address as typed, made usable: trimmed, http:// when it has no scheme, no trailing slash, with a host.
    public static string? CleanDeckUrl(string? text)
    {
        var s = (text ?? "").Trim();
        if (s.Length == 0) return null;
        if (!s.Contains("://")) s = "http://" + s;
        s = s.TrimEnd('/');
        if (!Uri.TryCreate(s, UriKind.Absolute, out var u) || u.Host.Length == 0) return null;
        if (u.Scheme is not ("http" or "https")) return null;
        return s;
    }

    static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public static Prefs Load(string path)
    {
        try
        {
            var p = JsonSerializer.Deserialize<Prefs>(File.ReadAllText(path)) ?? new Prefs();
            p.Fix();
            return p;
        }
        catch { return new Prefs(); }
    }

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var tmp = path + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(this, Json));
        File.Move(tmp, path, true);
    }

    void Fix()
    {
        if (Keys.All(k => k.Id != HoldKey)) HoldKey = "rctrl";
        HoldSeconds = ClampHold(HoldSeconds);
        if (Shots.All(s => s.Id != Screenshot)) Screenshot = "off";
        if (TextSizes.All(t => t.Size != TextSize)) TextSize = 13;
        PanelHeight = ClampHeight(PanelHeight);
        if (TurboPictureWays.All(w => w.Id != TurboPictures)) TurboPictures = "off";
        LiveEvery = LiveFrames.FixPace(LiveEvery);
        LiveKeep = LiveFrames.FixKeep(LiveKeep);
        DeckUrl = CleanDeckUrl(DeckUrl) ?? DefaultDeck;
        if (Voice.VoiceMode.All.All(m => m.Id != VoiceMode)) VoiceMode = Voice.VoiceMode.Button;
        if (Voice.SpeakMode.All.All(m => m.Id != SpeakMode)) SpeakMode = Voice.SpeakMode.Voice;
        if (Voice.SpeakWith.All.All(m => m.Id != SpeakWith)) SpeakWith = Voice.SpeakWith.Deck;
        VoiceLocale ??= "";
        SpeakVoice ??= "";
        StreamService = Stream.StreamService.Of(StreamService).Id;
        StreamServers ??= new();
        StreamSize = Stream.Stage.SizeOf(StreamSize).Id;
        if (!Stream.Stage.Rates.Contains(StreamFps)) StreamFps = 30;
        if (!Stream.Stage.Kbps.Contains(StreamKbps)) StreamKbps = 6000;
        StreamOverlayCorner = Stream.StageCorner.Fix(StreamOverlayCorner);
        if (!Stream.Stage.Shares.Contains(StreamOverlayShare)) StreamOverlayShare = 0.3;
        UpdateLater ??= "";
    }
}
