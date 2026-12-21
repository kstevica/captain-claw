// The self-test's speed part (the Mac's hands plan H6): fewer rounds and smaller answers. A second look lists only
// what is different, a batch reads its window once, a reading is used again while the app has said nothing, and every
// answer says what it cost. Also things the app makes anew (Rebuild): a ref is found again, never guessed.

using System.Text.Json.Nodes;

namespace CaptainForWindows;

sealed partial class HandsTest
{
    static int Cost(JsonObject r, string k) => (r["cost"] as JsonObject)?[k]?.GetValue<int>() ?? -1;
    static int ChangedCount(JsonObject r) => (r["changed"] as JsonArray)?.Count ?? 0;
    static bool Same(JsonObject r) => r["same"]?.GetValue<bool>() == true;

    /// The ref on the first line that holds *piece*.
    static string ERef(string piece, string lines)
    {
        foreach (var l in lines.Split('\n'))
        {
            if (!l.Contains(piece)) continue;
            var a = l.IndexOf("[e", StringComparison.Ordinal);
            var b = a < 0 ? -1 : l.IndexOf(']', a);
            if (b > a) return l[(a + 1)..b];
        }
        return "";
    }

    static JsonObject Step(string action, params (string K, JsonNode? V)[] kv)
    {
        var o = new JsonObject { ["action"] = action };
        foreach (var (k, v) in kv) o[k] = v;
        return o;
    }

    async Task Speed()
    {
        const string main = "Captain hands fixture", second = "Second window";

        // ── A second look ──
        var r = await Do("look", ("window", main), ("full", true));
        var whole = Outline(r);
        r = await Do("look", ("window", main));
        Check("H6: a second look at a window that hasn't changed says so in a line, and sends no outline",
            Ok(r) && r["outline"] == null && Same(r) && Say(r).Contains("full=true"), Why(r));
        r = await Do("set_text", ("window", main), ("find", "Name"), ("text", "Mira"));
        var toldByAct = Changed(r).Contains("Name");
        r = await Do("look", ("window", main));
        Check("…what an act answered counts as told: the look after it has nothing new", toldByAct && Ok(r) && Same(r), Changed(r) + " ⏎ " + Why(r));
        await Do("press", ("window", main), ("find", "Later"));
        await Task.Delay(1300);
        r = await Do("look", ("window", main));
        Check("…what changed without an act is listed, and the rest is left out",
            Ok(r) && r["outline"] == null && Changed(r).Contains("Done later") && ChangedCount(r) <= 3, Changed(r) + " ⏎ " + Why(r));
        r = await Do("look", ("window", main), ("all", true));
        Check("…a look that asks for more than the last one gives the window whole", Ok(r) && r["outline"] != null, Why(r));
        r = await Do("look", ("window", main), ("full", true));
        Check("…full=true gives the window whole", Ok(r) && Outline(r).Length >= whole.Length / 2, $"{Outline(r).Length} of {whole.Length}");
        _s.TurnOver();
        r = await Do("look", ("window", main));
        Check("…after the agent's turn is over, its next look gives the window whole", Ok(r) && r["outline"] != null, Why(r));

        // ── A batch answers once ──
        var o = Outline(r);
        var pressRef = ERef("button “Press me”", o);
        var tickRef = ERef("checkbox “Tick me”", o);
        var n = _fx.Int("button");
        r = await Do("batch", ("steps", new JsonArray(
            Step("press", ("ref", pressRef)), Step("tick", ("ref", tickRef), ("on", false)),
            Step("press", ("ref", pressRef)), Step("tick", ("ref", tickRef), ("on", true)))));
        var steps = r["steps"] as JsonArray ?? new JsonArray();
        Check("a batch of four steps by ref: one answer, the window read once before and once after",
            Ok(r) && await Until(() => _fx.Int("button") == n + 2) && Cost(r, "walks") <= 2 && steps.All(x => (x as JsonObject)?["changed"] == null),
            $"walks {Cost(r, "walks")}: {Why(r)}");

        // Nobody waits any more after the first step: nothing is read for an answer nobody gets.
        var asks = 0;
        _s.Dropped = () => ++asks > 1;
        r = await Do("batch", ("window", main), ("steps", new JsonArray(
            Step("set_text", ("find", "Name"), ("text", "Zora")), Step("press", ("ref", pressRef)))));
        _s.Dropped = null;
        Check("a batch that stopped because nobody waits: the window isn't read again",
            !Ok(r) && Code(r) == "dropped" && await Until(() => _fx.Str("field") == "Zora") && r["changed"] == null && Cost(r, "walks") <= 2,
            $"walks {Cost(r, "walks")}: {Why(r)}");

        // ── Things the app makes anew ──
        r = await Do("find", ("text", "Fresh"), ("kind", "button"));
        var freshRef = ERef("“Fresh”", All(r));
        r = await Do("find", ("text", "Twin"), ("kind", "button"));
        var twinRef = ERef("“Twin”", All(r));
        r = await Do("press", ("find", "Twin"), ("window", main));
        Check("two things with one name: asked, not guessed", !Ok(r) && Code(r) == "ambiguous" && _fx.Int("twins") == 0, Why(r));
        await Do("press", ("find", "Rebuild"), ("window", main));
        await Until(() => _fx.Int("rebuilds") >= 1);
        r = await _s.Run(new JsonObject { ["action"] = "press", ["ref"] = freshRef });
        Check("a replaced element is found again by kind, name and place", freshRef.Length > 0 && Ok(r) && await Until(() => _fx.Int("fresh") == 1), $"{freshRef}: {Why(r)}");
        Check("…and the answer doesn't call the whole window changed", Ok(r) && ChangedCount(r) <= 6, Changed(r));
        r = await _s.Run(new JsonObject { ["action"] = "press", ["ref"] = twinRef });
        Check("a replaced element that fits two things: look again", twinRef.Length > 0 && !Ok(r) && Code(r) == "look_again" && _fx.Int("twins") == 0, $"{twinRef}: {Why(r)}");

        // ── A window with no page: read once for a batch, and a reading used again ──
        var seconds = _fx.Int("second");
        await Do("press", ("window", main), ("find", "New window"));
        await Until(() => _fx.Int("second") > seconds);
        await Task.Delay(300);
        r = await Do("look", ("window", second), ("full", true));
        var thanksRef = ERef("button “Thanks”", Outline(r));
        n = _fx.Int("thanks");
        r = await Do("batch", ("steps", new JsonArray(
            Step("press", ("ref", thanksRef)), Step("press", ("ref", thanksRef)), Step("press", ("ref", thanksRef)))));
        Check("three steps by ref in a window with no page: it is read once, for the batch's answer",
            Ok(r) && await Until(() => _fx.Int("thanks") == n + 3) && Cost(r, "walks") == 1, $"walks {Cost(r, "walks")}: {Why(r)}");

        n = _fx.Int("thanks");
        await Do("press", ("find", "Thanks"), ("window", second));
        await Task.Delay(2300);
        r = await Do("press", ("find", "Thanks"), ("window", second));
        Check("a step by name soon after another: the reading before is used again",
            Ok(r) && await Until(() => _fx.Int("thanks") == n + 2) && Cost(r, "reused") >= 1 && Cost(r, "walks") <= 2,
            $"walks {Cost(r, "walks")}, used again {Cost(r, "reused")}: {Why(r)}");
        await Do("find", ("text", "Thanks"), ("window", second));
        r = await Do("find", ("text", "Thanks"), ("window", second));
        Check("the same search again: nothing is read", Ok(r) && r["count"]?.GetValue<int>() == 1 && Cost(r, "walks") == 0,
            $"walks {Cost(r, "walks")}, used again {Cost(r, "reused")}: {All(r)}");
        // …and never trusted to say something isn't there: a thing that turned up unannounced is found.
        await Do("press", ("find", "Note later"), ("window", second));
        await Do("find", ("text", "Thanks"), ("window", second));
        await Until(() => _fx.Int("notes") >= 1, 2);
        r = await Do("find", ("text", "Note added"), ("window", second));
        Check("a thing that turned up without a word from the app is found all the same", Ok(r) && r["count"]?.GetValue<int>() == 1, All(r));
        Check("every answer says what it cost", r["cost"] is JsonObject c && c["walks"] != null && c["walk_ms"] != null && c["reused"] != null, r["cost"]?.ToJsonString() ?? "none");
        await Do("press", ("find", "Close"), ("kind", "button"), ("window", second));
        await Task.Delay(400);
    }
}
