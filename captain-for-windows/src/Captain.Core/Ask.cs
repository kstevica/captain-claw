// An ask as it goes to the deck: the meta, the parts, the words the panel shows for it. Port of Captain.send /
// sendFollowUp (Captain.swift); the deck reads it as Captain for Mac's, with os "windows" (D1).

using System.Globalization;
using System.Text;

namespace Captain.Core;

/// Which pieces of the capture go with the task: each is a chip the person can switch off.
public sealed record Chips(bool Screen, bool Selection, bool Pointer, bool Shot)
{
    /// Each chip is on when it has something in it (Captain.captured).
    public static Chips For(ScreenCapture c) =>
        new(c.HasText, c.Selection.Length > 0, c.Pointer is { } p && !(p.Text.Length == 0 && p.Near.Length == 0), c.Screenshot != null);
}

/// One question and its answer, kept above the next one in the panel.
public sealed record Exchange(string Asked, string Answer, bool Failed, Receipt? Receipt);

public static class Ask
{
    public const string Os = "windows";

    /// How the deck names this PC in Connections and in the agent's chat.
    public static string Label(string machine) => $"Captain for Windows on {machine}";

    /// What the agent made is news; what this app sent is not.
    public static readonly HashSet<string> SentFiles = new() { "clip.json", "screen.md", "selection.md", "screenshot.png", "recording.md" };

    /// The one-click actions when the deck names none.
    public static readonly ScreenAction[] Fallback =
    {
        new("explain", "Explain", null, null, null),
        new("summarize", "Summarize", null, null, null),
        new("reply", "Draft a reply", null, null, null),
    };

    /// The deck's actions for the screen, without the ones the panel's own box stands for (auto, ask).
    public static List<ScreenAction> Actions(MeInfo? me)
    {
        var list = me?.screen?.actions?.Where(a => a.id is not ("auto" or "ask")).ToList() ?? new();
        return list.Count > 0 ? list : Fallback.ToList();
    }

    /// The saved agent, else the first running one, else the first.
    public static Agent? DefaultAgent(IReadOnlyList<Agent> agents, string saved) =>
        agents.FirstOrDefault(a => a.slug == saved) ?? agents.FirstOrDefault(a => a.Running) ?? agents.FirstOrDefault();

    /// What the question bubble says.
    public static string Asked(string note, string? actionLabel) =>
        note.Length == 0 ? actionLabel ?? "Handle it" : actionLabel != null ? $"{actionLabel}: {note}" : note;

    /// The error for a send that can't go yet, or null.
    public static string? CantSend(bool connected, MeInfo? me, Agent? agent) =>
        !connected ? "Connect Captain to your Flight Deck first."
        : agent != null ? null
        : me == null ? "Still loading your agents — try again in a moment."
        : "You have no agents to send to.";

    public static string Iso(DateTimeOffset t) => t.UtcDateTime.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);

    public static Dictionary<string, object?> Meta(ScreenCapture c, Chips chips, string agent, string action, string note,
        string label, bool aloud = false, Dictionary<string, object?>? turbo = null)
    {
        var screen = new Dictionary<string, object?>
        {
            ["app"] = c.AppName, ["bundle"] = c.AppId, ["window"] = c.WindowTitle, ["url"] = c.Url,
            ["text_from"] = chips.Screen ? c.TextFrom : "none",
        };
        if (chips.Pointer && c.Pointer is { } p && !(p.Text.Length == 0 && p.Near.Length == 0))
            screen["pointer"] = new Dictionary<string, object?>
            {
                ["role"] = p.Role, ["text"] = p.Text, ["app"] = p.App, ["x"] = (int)p.X, ["y"] = (int)p.Y,
            };
        var meta = new Dictionary<string, object?>
        {
            ["kind"] = "screen", ["os"] = Os, ["agent"] = agent, ["action"] = action, ["note"] = note, ["browser"] = label,
            ["captured_at"] = Iso(c.CapturedAt), ["screen"] = screen, ["aloud"] = aloud,
        };
        if (turbo != null) meta["turbo"] = turbo;
        return meta;
    }

    public static List<FormPart> Parts(ScreenCapture c, Chips chips)
    {
        var parts = new List<FormPart>
        {
            new("screen", "screen.md", "text/markdown", Encoding.UTF8.GetBytes(ScreenDoc.Markdown(c, chips.Screen, chips.Selection, chips.Pointer))),
        };
        if (chips.Selection && c.Selection.Length > 0)
            parts.Add(new("selection", "selection.md", "text/markdown", Encoding.UTF8.GetBytes(ScreenDoc.SelectionDoc(c))));
        if (chips.Shot && c.Screenshot != null)
            parts.Add(new("screenshot", "screenshot.png", "image/png", c.Screenshot));
        return parts;
    }

    /// A question about what was sent before: the same folder, nothing captured again.
    public static Dictionary<string, object?> FollowUp(string agent, string note, string label, string folder, string app,
        string window, bool aloud = false, Dictionary<string, object?>? turbo = null)
    {
        var meta = new Dictionary<string, object?>
        {
            ["kind"] = "screen", ["os"] = Os, ["agent"] = agent, ["action"] = "ask", ["note"] = note, ["browser"] = label,
            ["follow_up"] = new Dictionary<string, object?> { ["folder"] = folder },
            ["screen"] = new Dictionary<string, object?> { ["app"] = app, ["window"] = window }, ["aloud"] = aloud,
        };
        if (turbo != null) meta["turbo"] = turbo;
        return meta;
    }

    /// "1,234 chars", "12.3k chars": a chip's count.
    public static string Chars(int n) => n >= 1000
        ? (n / 1000.0).ToString("0.0", CultureInfo.InvariantCulture) + "k chars"
        : n.ToString(CultureInfo.InvariantCulture) + " chars";
}
