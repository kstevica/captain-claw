// The text side of an outline (the Mac's Acts.swift): names folded for matching, lines without their refs, and what
// changed between two readings of a window.

using System.Text.Json.Nodes;

namespace Captain.Core.Hands;

public static class OutlineText
{
    /// A name as it is matched: no case, no accents, no trailing dots or ellipsis.
    public static string Norm(string s)
    {
        var t = Risk.Fold(s).Trim();
        while (t.EndsWith('…') || t.EndsWith('.')) t = t[..^1];
        return t;
    }

    public static string Cut(string s, int n)
    {
        var one = s.Replace("\r", "").Replace("\n", " ");
        return one.Length > n ? one[..n] + "…" : one;
    }

    /// Lines without their refs ("[e12] button “OK”" → "button “OK”"), trimmed: what is compared.
    public static List<string> Bare(IEnumerable<string> lines) => lines.Select(line =>
    {
        var s = line.Trim();
        if (s.StartsWith("[e"))
        {
            var close = s.IndexOf(']');
            if (close > 0) s = s[(close + 1)..].Trim();
        }
        return s;
    }).ToList();

    /// Lines that are new (+) and lines that went (−), in outline order. *shown*: the new lines as the agent reads
    /// them (with their refs), one for each of *after*.
    public static List<string> Diff(IReadOnlyList<string> before, IReadOnlyList<string> after, IReadOnlyList<string> shown)
    {
        var left = new Dictionary<string, int>();
        foreach (var l in before) left[l] = left.GetValueOrDefault(l) + 1;
        var added = new List<string>();
        for (var i = 0; i < after.Count; i++)
        {
            if (left.TryGetValue(after[i], out var n) && n > 0) left[after[i]] = n - 1;
            else added.Add("+ " + shown[i].Trim());
        }
        var now = new Dictionary<string, int>();
        foreach (var l in after) now[l] = now.GetValueOrDefault(l) + 1;
        var gone = new List<string>();
        foreach (var l in before)
        {
            if (now.TryGetValue(l, out var n) && n > 0) now[l] = n - 1;
            else gone.Add("− " + l);
        }
        return gone.Concat(added).ToList();
    }

    /// What is different between two outlines as they were shown (refs and depth count). Null when the lines that
    /// stayed came in another order: that isn't told in a few lines.
    public static List<string>? Delta(IReadOnlyList<string> before, IReadOnlyList<string> after)
    {
        var have = new Dictionary<string, int>();
        foreach (var l in before) have[l] = have.GetValueOrDefault(l) + 1;
        var added = new List<string>();
        var stayedAfter = new List<string>();
        foreach (var l in after)
        {
            if (have.TryGetValue(l, out var n) && n > 0) { have[l] = n - 1; stayedAfter.Add(l); }
            else added.Add("+ " + l.Trim());
        }
        var now = new Dictionary<string, int>();
        foreach (var l in after) now[l] = now.GetValueOrDefault(l) + 1;
        var gone = new List<string>();
        var stayedBefore = new List<string>();
        foreach (var l in before)
        {
            if (now.TryGetValue(l, out var n) && n > 0) { now[l] = n - 1; stayedBefore.Add(l); }
            else gone.Add("− " + l.Trim());
        }
        if (!stayedBefore.SequenceEqual(stayedAfter)) return null;
        return gone.Concat(added).ToList();
    }

    public static string Ago(TimeSpan s) => s.TotalSeconds < 90 ? $"{Math.Max(1, (int)s.TotalSeconds)} s ago" : $"{(int)(s.TotalSeconds / 60)} min ago";

    /// A session's answer as the deck's "result" (the Mac's HandsLink.result): the words an agent reads whole in
    /// content, the rest as data.
    public static JsonObject Result(string id, JsonObject outObj)
    {
        var ok = outObj["ok"]?.GetValue<bool>() == true;
        var msg = new JsonObject { ["type"] = "result", ["id"] = id, ["ok"] = ok };
        var data = (JsonObject)outObj.DeepClone();
        foreach (var key in new[] { "ok", "say", "record", "image", "image_type", "code", "file", "file_name" }) data.Remove(key);
        var say = outObj["say"]?.GetValue<string>() ?? "";
        var content = say;
        if (outObj["outline"]?.GetValue<string>() is { Length: > 0 } outline)
        {
            content += "\n" + outline;
            data.Remove("outline");
        }
        foreach (var key in new[] { "found", "changed" })
        {
            if (outObj[key] is JsonArray arr && arr.Count > 0)
            {
                content += "\n" + (key == "changed" ? "Changed:\n" : "") + string.Join("\n", arr.Select(x => x?.GetValue<string>() ?? ""));
                data.Remove(key);
            }
        }
        if (outObj["opened"]?.GetValue<string>() is { Length: > 0 } opened)
        {
            content += "\nOpened:\n" + opened;
            data.Remove("opened");
        }
        msg["content"] = content;
        if (!ok) msg["error"] = say.Length == 0 ? "The PC couldn't do that." : say;
        if (outObj["code"]?.GetValue<string>() is { } code) msg["code"] = code;
        if (outObj["record"]?.GetValue<string>() is { } record) msg["says"] = record;
        // A picture, and a file, ride beside the words.
        if (outObj["image"]?.GetValue<string>() is { Length: > 0 } image)
        {
            msg["image"] = image;
            msg["image_type"] = outObj["image_type"]?.GetValue<string>() ?? "image/jpeg";
        }
        if (outObj["file"]?.GetValue<string>() is { } file)
        {
            msg["file"] = file;
            msg["file_name"] = outObj["file_name"]?.GetValue<string>() ?? "file";
        }
        msg["data"] = data;
        return msg;
    }
}
