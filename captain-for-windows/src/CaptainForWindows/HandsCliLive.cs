// The self-test's live view part: the sender (LiveView.cs) on the drawn window, with a stand-in for the deck. A
// picture of the worked window goes out at the pace chosen, one in which nothing changed goes as a word, what changed
// goes out as a picture again, with no pace the next waits for the deck's answer, the deck's word can end it for the
// run, and nothing goes out once it isn't wanted.

using System.Text.Json.Nodes;
using Captain.Core;
using Captain.Windows.Hands;

namespace CaptainForWindows;

sealed partial class HandsTest
{
    async Task LiveViewPart()
    {
        // The canvas is opened for this, and closed again after it when it wasn't open before: the menu item toggles it.
        var opened = !_fx.Flag("canvasOpen");
        if (opened)
        {
            await Do("menu", ("path", "Fixture > Canvas"), ("window", "Captain hands fixture"));
            await Until(() => _fx.Flag("canvasOpen"));
            await Task.Delay(700);
            SendBack();
        }
        var canvas = Apps.WindowsOf(_fx.Pid).FirstOrDefault(w => Session.Title(w) == "Captain canvas");
        Check("live view: the drawn window is there to picture", canvas != IntPtr.Zero);
        if (canvas == IntPtr.Zero) return;

        var sent = new List<JsonObject>();
        var every = new List<JsonObject>();     // never cleared: the last one sent, whatever was cleared since
        var on = true;
        var pace = 0.5;
        var answer = true;
        LiveFrames.Progress? shown = null;
        using var live = new LiveView
        {
            Want = () => new LiveView.Target(Agent, canvas, "Captain.Fixture"),
            Wanted = () => on,
            Pace = () => pace,
            Keep = () => 5,
            Shows = p => shown = p,
        };
        live.Send = m =>
        {
            lock (sent)
            {
                sent.Add(m);
                every.Add(m);
            }
            if (answer)
            {
                // The stand-in deck takes each picture in a moment later, as the deck does once it is described.
                var seq = m["seq"]!.GetValue<int>();
                _ = Task.Delay(120).ContinueWith(_ => live.Heard(new JsonObject { ["type"] = "frame_ok", ["seq"] = seq, ["kept"] = true, ["ms"] = 120 }));
            }
            return true;
        };
        List<JsonObject> Sent() { lock (sent) return sent.ToList(); }
        JsonObject? Last() { lock (sent) return every.LastOrDefault(); }
        void Clear() { lock (sent) sent.Clear(); }
        static bool Picture(JsonObject m) => m["image"] != null && m["same"] == null;
        static bool Word(JsonObject m) => m["same"]?.GetValue<bool>() == true && m["image"] == null;

        live.Poke();
        await Task.Delay(2300);
        var got = Sent();
        Check("live view: a picture of the worked window goes out at the pace chosen (every 0.5 s)",
            got.Count is >= 3 and <= 6, $"{got.Count} in 2.3 s");
        var first = got.FirstOrDefault();
        var size = first == null ? (0, 0) : JpegSize(first);
        Check("…the first is the picture, at most 960 a side, with its agent, window, pace and how many are kept",
            first != null && Picture(first) && first["type"]?.GetValue<string>() == "frame" && first["agent"]?.GetValue<string>() == Agent
            && first["window"]?.GetValue<string>() == "Captain canvas" && first["every"]?.GetValue<double>() == 0.5 && first["keep"]?.GetValue<int>() == 5
            && size.Item1 is > 40 and <= 960 && size.Item2 is > 40 and <= 960,
            first == null ? "none" : $"{size.Item1}×{size.Item2} {first["window"]} {first["every"]}");
        Check("…one in which nothing changed goes as a word, with no picture", got.Skip(1).Any(Word) && got.Skip(1).All(m => Word(m) || Picture(m)),
            string.Join(", ", got.Select(m => Picture(m) ? "picture" : Word(m) ? "same" : "?")));
        Check("…and the panel's line says which picture went and that it was described",
            shown?.Words(DateTime.Now) is { } w && w.StartsWith("Live view: picture 1 sent", StringComparison.Ordinal) && w.Contains("described"),
            shown?.Words(DateTime.Now) ?? "none");

        // A change in the window: the board is shuffled from the fixture's own menu.
        Clear();
        var shuffles = _fx.Int("canvasShuffles");
        var shuffle = await Do("menu", ("path", "Fixture > Shuffle"), ("window", "Captain hands fixture"));
        await Until(() => _fx.Int("canvasShuffles") > shuffles);
        await Task.Delay(1500);
        got = Sent();
        Check("what changed in the window goes out as a picture again", got.Any(Picture),
            Why(shuffle) + " ⏎ " + string.Join(", ", got.Select(m => Picture(m) ? "picture" : "same")));
        SendBack();

        // As fast as they are described: the next waits for the deck's answer.
        answer = false;
        pace = 0;
        await Task.Delay(1200);
        Clear();
        await Task.Delay(1500);
        got = Sent();
        var waited = got.Count <= 1;
        var last = Last();
        answer = true;
        if (last != null) live.Heard(new JsonObject { ["type"] = "frame_ok", ["seq"] = last["seq"]!.GetValue<int>(), ["kept"] = true });
        await Task.Delay(800);
        Check("with no pace, the next picture waits for the deck's answer, and goes once it comes",
            waited && Sent().Count > got.Count, $"{got.Count} while unanswered, {Sent().Count} after the answer");

        // The deck's word ends it for the run (the privacy gate is on there): nothing more goes for that agent.
        answer = false;
        await Task.Delay(400);
        var mine = Last();
        if (mine != null) live.Heard(new JsonObject { ["type"] = "frame_ok", ["seq"] = mine["seq"]!.GetValue<int>(), ["kept"] = false, ["off"] = "privacy" });
        await Task.Delay(300);
        Clear();
        await Task.Delay(1000);
        Check("the deck's word ends the live view for the run, and says why",
            Sent().Count == 0 && live.Words.StartsWith("Off for this run: your privacy gate is on", StringComparison.Ordinal), $"{Sent().Count} sent; “{live.Words}”");
        live.RunOver(Agent);
        answer = true;
        await Task.Delay(800);
        Check("…and the next run starts afresh", Sent().Count > 0, $"{Sent().Count} sent");

        on = false;
        live.Poke();
        await Task.Delay(400);
        Clear();
        await Task.Delay(1200);
        Check("nothing goes out once it isn't wanted", Sent().Count == 0, $"{Sent().Count} sent");
        if (opened && _fx.Flag("canvasOpen"))
        {
            await Do("menu", ("path", "Fixture > Canvas"), ("window", "Captain hands fixture"));
            await Until(() => !_fx.Flag("canvasOpen"));
        }
    }

    /// A JPEG's width and height, from its frame header.
    static (int, int) JpegSize(JsonObject m)
    {
        try
        {
            var b = Convert.FromBase64String(m["image"]!.GetValue<string>());
            for (var i = 2; i + 9 < b.Length;)
            {
                if (b[i] != 0xFF) return (0, 0);
                var kind = b[i + 1];
                var len = (b[i + 2] << 8) | b[i + 3];
                if (kind is 0xC0 or 0xC1 or 0xC2) return ((b[i + 7] << 8) | b[i + 8], (b[i + 5] << 8) | b[i + 6]);
                i += 2 + len;
            }
        }
        catch { }
        return (0, 0);
    }
}
