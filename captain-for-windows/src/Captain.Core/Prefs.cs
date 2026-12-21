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
        DeckUrl = CleanDeckUrl(DeckUrl) ?? DefaultDeck;
    }
}
