// The self-test's checks for W3: a window that shares little of what it shows (the fixture's canvas), worked by
// ref, by name and by point, with the Mac's refusals; the wheel and a pinch at a point; drag and drop on the
// fixture's drag pad; files both ways; and a request fitted for this PC on the link. Pictures are of the fixture's
// own windows only.

using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Captain.Core.Hands;
using Captain.Windows;
using Captain.Windows.Hands;
using Captain.Windows.Pictures;

namespace CaptainForWindows;

sealed partial class HandsTest
{
    const string CanvasTitle = "Captain canvas";
    const string PadTitle = "Captain drag pad";
    /// On Windows the menu is the main window's own (on the Mac it is the app's).
    const string MainTitle = "Captain hands fixture";

    [DllImport("user32.dll")] static extern bool ClientToScreen(IntPtr hwnd, ref Native.POINT pt);

    Task<JsonObject> C(string action, params (string K, object? V)[] kv) => _s.Run(R(action, kv.Append(("window", (object?)CanvasTitle)).ToArray()));

    /// The ref a piece of text got: "[t12] “Refill”" → "t12".
    static string TRef(string text, string lines)
    {
        foreach (var l in lines.Split('\n'))
        {
            if (!l.Contains($"“{text}”")) continue;
            var a = l.IndexOf("[t", StringComparison.Ordinal);
            var b = a < 0 ? -1 : l.IndexOf(']', a);
            if (a >= 0 && b > a) return l[(a + 1)..b];
        }
        return "";
    }

    static string Outline(JsonObject r) => r["outline"]?.GetValue<string>() ?? "";
    static string Changed(JsonObject r) => r["changed"] is JsonArray a ? string.Join(" | ", a.Select(x => x?.GetValue<string>() ?? "")) : "";
    static string Way(JsonObject r) => r["way"]?.GetValue<string>() ?? "";
    static bool? Bool(JsonObject r, string k) => r[k] is JsonValue v && v.TryGetValue<bool>(out var b) ? b : null;
    static double Num(JsonNode? n) => n is JsonValue v
        ? v.TryGetValue<double>(out var d) ? d : v.TryGetValue<int>(out var i) ? i : v.TryGetValue<long>(out var l) ? l : 0
        : 0;

    /// The fixture's window with that title.
    IntPtr Titled(string title)
    {
        var found = IntPtr.Zero;
        Native.EnumWindows((h, _) =>
        {
            if (Native.Pid(h) == (uint)_fx.Pid && Native.IsWindowVisible(h) && Native.WindowTitle(h) == title) found = h;
            return found == IntPtr.Zero;
        }, IntPtr.Zero);
        return found;
    }

    /// Where the window's content begins, in points from the top-left corner of its picture (the title bar above it).
    (double X, double Y) ContentAt(string title)
    {
        var h = Titled(title);
        if (h == IntPtr.Zero) return (0, 0);
        var frame = WindowPicture.Frame(h);
        var unit = WindowPicture.UnitOf(h);
        var p = new Native.POINT();
        ClientToScreen(h, ref p);
        return ((p.X - frame.Left) / unit, (p.Y - frame.Top) / unit);
    }

    // ── A window that shares little: the canvas ──

    async Task Canvas()
    {
        _asker.Clear();
        _s.PersonBusy = () => false;
        // As the person has it unless they chose otherwise: an agent's window goes back behind after a click.
        _store.Front = false;
        var open = await Do("menu", ("path", "Fixture > Canvas"), ("window", MainTitle));
        Check("the canvas opens", Ok(open) && await Until(() => _fx.Flag("canvasOpen")), Why(open));
        await Task.Delay(700);
        SendBack();

        var r = await C("look");
        var co = Outline(r);
        Check("look at a window that shares little: its text comes from a picture of it",
            Ok(r) && co.Contains("shares little") && TRef("Refill", co).Length > 0 && TRef("Delete all", co).Length > 0, Why(r) + " " + co);
        Note($"canvas look: {WindowPicture.LastWay}, {(r["read_ms"] ?? r["ms"])?.ToString() ?? "?"} ms");
        Check("a control with no name says what it is beside", co.Contains("no name; beside “Sync now”"), co);
        Check("text the outline has already isn't listed again", TRef("Sync now", co).Length == 0, co);
        r = await C("see");
        var seen = Outline(r);
        var refill = TRef("Refill", seen);
        var wipe = TRef("Delete all", seen);
        Check("see: the text in a picture of the window, each piece with a ref",
            Ok(r) && refill.Length > 0 && wipe.Length > 0 && TRef("Count: 0", seen).Length > 0, Why(r) + " " + seen);
        Note($"see read in {r["read_ms"]} ms: {seen.Replace("\n", " ⏎ ")}");
        Check("the same text keeps its ref from one read to the next", refill == TRef("Refill", co), $"{refill} / {TRef("Refill", co)}");
        r = await C("see", ("text", "count"));
        Check("see with text: only what matches", Ok(r) && r["count"]?.GetValue<int>() == 1, Why(r) + " " + Outline(r));
        // full: the main window may have been read already (the other sections), and then only what changed is said.
        r = await Do("look", ("window", MainTitle), ("full", true));
        Check("a window with an outline of its own isn't read from a picture", Ok(r) && r["seen"]?.GetValue<int>() == 0, Why(r));

        // A press on text known only by picture: checked, clicked, and the picture read again.
        var front = Native.GetForegroundWindow();
        Native.GetCursorPos(out var was);
        var n = _fx.Int("canvasRefill");
        r = await Do("press", ("ref", refill));
        var hit = await Until(() => _fx.Int("canvasRefill") == n + 1);
        Check("text read off a picture is clicked", Ok(r) && Way(r) == "pointer" && hit, Why(r));
        Check("the answer says what changed in the picture", Changed(r).Contains("“Count: 0”") && Changed(r).Contains("“Count: 1”"), Changed(r) + " | " + Say(r));
        var last = _store.Log.LastOrDefault()?.Words ?? "";
        Check("the record says a text was clicked, never which", last.Contains("Clicked text") && !last.Contains("Refill"), last);
        await Task.Delay(400);
        Native.GetCursorPos(out var now);
        Check("after it the person's pointer is put back, and so is the window in front",
            Math.Abs(now.X - was.X) <= 2 && Math.Abs(now.Y - was.Y) <= 2 && Native.GetForegroundWindow() == front, $"{was.X},{was.Y} → {now.X},{now.Y}");
        n = _fx.Int("canvasRefill");
        r = await C("press", ("find", "Refill"));
        Check("press by name: the outline has no such thing, the picture does", Ok(r) && await Until(() => _fx.Int("canvasRefill") == n + 1), Why(r));
        r = await C("press", ("find", "No such words here"));
        Check("…and when the picture has none either, it says so", !Ok(r) && Code(r) == "not_found", Why(r));
        n = _fx.Int("canvasRefill");
        r = await C("press", ("find", "fill"));
        Check("…part of a word is not that word", !Ok(r) && Code(r) == "not_found" && _fx.Int("canvasRefill") == n, Why(r));

        // What the text says decides whether the person is asked.
        var asked = AskedCount;
        _asker.Then("no");
        n = _fx.Int("canvasDeleted");
        r = await Do("press", ("ref", wipe));
        Check("text that says “delete” needs a yes: the person says no, nothing is clicked",
            !Ok(r) && Code(r) == "refused" && _fx.Int("canvasDeleted") == n && AskedCount == asked + 1 && _asker.Asked[^1].Title.Contains("Delete all"),
            Why(r) + " " + (_asker.Asked.LastOrDefault()?.Title ?? ""));
        asked = AskedCount;
        r = await Do("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "press", ["ref"] = wipe })));
        Check("…inside a batch it is refused, and nobody is asked", !Ok(r) && Code(r) == "alone" && AskedCount == asked && _fx.Int("canvasDeleted") == n, Why(r));
        _asker.Then("yes");
        r = await Do("press", ("ref", wipe));
        Check("…with a yes it is clicked, once", Ok(r) && await Until(() => _fx.Int("canvasDeleted") == n + 1) && _fx.Int("canvasDeleted") == n + 1, Why(r));

        // The text went somewhere else under another name: the old ref is not a place to click.
        var shuffles = _fx.Int("canvasShuffles");
        await Do("menu", ("path", "Fixture > Shuffle"), ("window", MainTitle));
        await Until(() => _fx.Int("canvasShuffles") == shuffles + 1);
        await Task.Delay(400);
        n = _fx.Int("canvasRefill");
        r = await Do("press", ("ref", refill));
        Check("text that is no longer there isn't clicked: see again", !Ok(r) && Code(r) == "look_again" && _fx.Int("canvasRefill") == n, Why(r));
        r = await C("press", ("find", "Restock"));
        Check("…what stands there now is found by its own words", Ok(r) && await Until(() => _fx.Int("canvasRefill") == n + 1), Why(r));
        _s.AllowPointer = false;
        n = _fx.Int("canvasRefill");
        r = await C("press", ("find", "Restock"));
        Check("no pointer allowed: a click on a picture is refused", !Ok(r) && Code(r) == "needs_pointer" && _fx.Int("canvasRefill") == n, Why(r));
        _s.AllowPointer = true;

        // A point in a picture: the last resort, checked the same way.
        var (_, unread) = Fresh();
        unread.PersonBusy = () => false;
        r = await unread.Run(R("press", ("window", CanvasTitle), ("at", new[] { 500, 500 }), ("of", new[] { 1000, 1000 })));
        Check("a point in a window nothing was read or pictured of is refused", !Ok(r) && Code(r) == "bad_request" && Say(r).Contains("none was taken yet"), Why(r));
        await unread.Run(R("see", ("window", CanvasTitle)));
        r = await unread.Run(R("press", ("window", CanvasTitle), ("at", new[] { 975, 975 }), ("of", new[] { 1000, 1000 }), ("exact", true)));
        Check("after a reading of the window a point is a place in what was read: no picture has to be taken first", Ok(r) && Say(r).Contains("the point ("), Why(r));
        unread.Gate.Release();

        r = await C("shot");
        var shotPath = r["path"]?.GetValue<string>() ?? "";
        var px = r["pixels"] is JsonArray pa ? pa.Select(x => (int)Num(x)).ToArray() : new[] { 0, 0 };
        var ppp = Num(r["pixels_per_point"]);
        var place = r["window"] as JsonObject ?? new JsonObject();
        var winW = Num(place["width"]);
        var winH = Num(place["height"]);
        Check("a picture of it, with its size and scale", Ok(r) && px[0] > 100 && ppp > 0 && winH > 280 && File.Exists(shotPath), Why(r));
        Note($"canvas shot: {px[0]}×{px[1]} pixels, {ppp.ToString(System.Globalization.CultureInfo.InvariantCulture)} a point, by {WindowPicture.LastWay}");
        if (Out != null && File.Exists(shotPath)) File.Copy(shotPath, Path.Combine(Out, "canvas.png"), true);
        try { File.Delete(shotPath); } catch { }
        var (cx, cy) = ContentAt(CanvasTitle);
        double Bx(double x) => (cx + x) * ppp;
        double By(double y) => (cy + 46 + y) * ppp;
        // The drawn circle has no words and no name: its middle, counted from the window's top-left corner.
        double ix = Bx(37), iy = By(177);
        n = _fx.Int("canvasIcon");
        r = await C("press", ("at", new[] { ix, iy }));
        Check("a point in the picture is clicked", Ok(r) && Way(r) == "pointer" && await Until(() => _fx.Int("canvasIcon") == n + 1) && Say(r).Contains("the point ("), Why(r));
        Check("…and the answer says what changed", Changed(r).Contains("Icon presses: 1"), Changed(r) + " | " + Say(r));
        n = _fx.Int("canvasIcon");
        r = await C("press", ("at", new[] { ix / px[0] * 1000, iy / px[1] * 1000 }), ("of", new[] { 1000, 1000 }));
        Check("a point given in another picture size (of) lands on the same place", Ok(r) && await Until(() => _fx.Int("canvasIcon") == n + 1), Why(r));
        r = await C("press", ("at", new[] { px[0] + 50.0, 10 }));
        Check("a point outside the picture is refused", !Ok(r) && Code(r) == "bad_request", Why(r));

        // A part of the picture, named on a grid of 1000 by 1000 (of): that share of the window.
        r = await C("shot", ("region", new[] { 500, 250, 1000, 750 }), ("of", new[] { 1000, 1000 }));
        var part = r["window"] as JsonObject ?? new JsonObject();
        Check("a region on a grid of 1000 is that share of the window",
            Ok(r) && winW > 0 && Math.Abs(Num(part["width"]) - winW / 2) <= 2 && Math.Abs(Num(part["height"]) - winH / 2) <= 2
            && Math.Abs(Num(part["x"]) - (Num(place["x"]) + winW / 2)) <= 2, Why(r) + " " + part.ToJsonString());
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        r = await C("shot", ("region", new[] { 500, 250, 1200, 750 }), ("of", new[] { 1000, 1000 }));
        Check("…and what of it is past the grid's edge is left out", Ok(r) && Math.Abs(Num((r["window"] as JsonObject)?["width"]) - winW / 2) <= 2, Why(r));
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        r = await C("shot", ("region", new[] { 0, 0, 1000, 60 }), ("of", new[] { 1000, 1000 }));
        var thin = r["region"] is JsonArray ta ? ta.Select(Num).ToArray() : Array.Empty<double>();
        var thinPx = r["pixels"] is JsonArray tp ? tp.Select(x => (int)Num(x)).ToArray() : new[] { 0, 0 };
        Check("a thin strip is pictured as it was asked for, and the answer names the part pictured",
            Ok(r) && thin.Length == 4 && Math.Abs(thin[3] - 60) < 1 && Math.Abs(thin[2] - 1000) < 1 && !Say(r).Contains("thin strip"), Why(r) + " " + string.Join(",", thin));
        Check("a part of the window is never pictured with less detail than the whole picture had, and a small window's part isn't called blurry",
            thinPx[0] >= px[0] && !Say(r).Contains("hardly sharper"), $"{thinPx[0]} pixels across, the whole had {px[0]}");
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        r = await C("shot", ("region", new[] { 0, 0, 1000, 60 }), ("of", new[] { 1000, 1000 }), ("grow", true));
        var grown = r["region"] is JsonArray ga ? ga.Select(Num).ToArray() : Array.Empty<double>();
        var grownPx = r["pixels"] is JsonArray gp ? gp.Select(x => (int)Num(x)).ToArray() : new[] { 0, 1 };
        Check("…with grow, more of the window around it is in the picture, at most four times as wide as high, and the answer says which part",
            Ok(r) && grown.Length == 4 && grown[3] > 200 && Math.Abs(grown[2] - 1000) < 1 && grown[0] == 0 && grown[1] == 0
            && (double)grownPx[0] / Math.Max(grownPx[1], 1) <= 4.05 && Say(r).Contains("thin strip"), Why(r) + " " + string.Join(",", grown));
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        // The whole picture again: a point is a place in it.
        r = await C("shot");
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }

        // A name that is some of the words of a longer piece: pressed at those words, not at the piece's middle.
        r = await C("press", ("at", new[] { Bx(40), By(26) }), ("expect", "board"));
        Check("a point on other words of the piece that says the name: the name's own words are clicked, and the answer says so",
            Ok(r) && Say(r).Contains("its own words are what was clicked"), Why(r));
        r = await C("press", ("at", new[] { Bx(300), By(225) }), ("expect", "board"));
        Check("…far from it nothing is clicked, and the answer gives the place of those words in the longer piece",
            !Ok(r) && Code(r) == "not_that" && Say(r).Contains("(words of [t") && Say(r).Contains("“board” at ["), Why(r));
        // A drawn button with its label: a point just above its edge means the button, and its middle is clicked.
        double bx = Bx(220 + 24), by = By(150 - 5);
        n = _fx.Int("canvasRefill");
        r = await C("press", ("at", new[] { bx, by }), ("exact", true));
        await Task.Delay(400);
        Check("exact: the very point is clicked, beside the button", Ok(r) && _fx.Int("canvasRefill") == n && Say(r).Contains("the point ("), Why(r));
        Check("…and a click that did nothing says so from the pictures: nothing in the picture changed",
            Say(r).Contains("Nothing in the picture of the window changed") && Bool(r, "picture_changed") == false, Why(r));
        Check("…and comes with a close-up of where the click went, the spot ringed",
            r["image_kind"]?.GetValue<string>() == "aim" && (r["image"]?.GetValue<string>() ?? "").Length > 0 && (r["image_box"] as JsonArray)?.Count == 4
            && Say(r).Contains("A close-up of where the click went"), Why(r));
        r = await C("press", ("at", new[] { bx, by }));
        Check("a point just beside a drawn button clicks the button's middle, and says so",
            Ok(r) && await Until(() => _fx.Int("canvasRefill") == n + 1) && Say(r).Contains("the middle of the button “Restock”") && Say(r).Contains("just beside"), Why(r));

        // Three drawn keys side by side, the third greyed out. Each is a piece of its own.
        r = await C("see");
        var keys = Outline(r);
        var tossRef = TRef("Toss", keys);
        var holdRef = TRef("Hold", keys);
        Check("keys drawn side by side are each a piece of text with its own ref",
            Ok(r) && TRef("Keep", keys).Length > 0 && tossRef.Length > 0 && !keys.Contains("Keep Toss"), keys);
        Check("the one drawn greyed out reads as greyed out, the others don't",
            keys.Split('\n').Any(l => l.Contains("“Hold”") && l.Contains("(greyed out)")) && !keys.Split('\n').Any(l => l.Contains("“Toss”") && l.Contains("greyed"))
            && Say(r).Contains("greyed out"), keys);
        n = _fx.Int("canvasToss");
        var keepN = _fx.Int("canvasKeep");
        r = await Do("press", ("ref", tossRef));
        Check("a press on one key's ref clicks that key, not its neighbour", Ok(r) && await Until(() => _fx.Int("canvasToss") == n + 1) && _fx.Int("canvasKeep") == keepN, Why(r));
        Check("each thing read off a picture is listed with its place on the picture's grid", keys.Split('\n').Any(l => l.Contains("“Toss”") && l.Contains(" at [")), keys);
        n = _fx.Int("canvasRefill");
        r = await C("press", ("find", "Restock"));
        await Until(() => _fx.Int("canvasRefill") == n + 1);
        Check("an act in a window worked from its picture comes with a picture of the part it changed",
            Bool(r, "by_picture") == true && Bool(r, "picture_changed") == true && r["image_kind"] == null && (r["image"]?.GetValue<string>() ?? "").Length > 0
            && (r["image_box"] as JsonArray)?.Count == 4 && Say(r).Contains("The picture of the window changed"), Why(r));
        // A point given with what it is meant for: the name counts where the point is a key off.
        var keepAt = new[] { Bx(26 + 27), By(62 + 15) };
        var tossAt = new[] { Bx(86 + 27), By(62 + 15) };
        n = _fx.Int("canvasToss");
        var keepWas = _fx.Int("canvasKeep");
        r = await C("press", ("at", keepAt), ("expect", "Toss"));
        Check("a point on one key given as meant for its neighbour clicks the neighbour, and says so",
            Ok(r) && await Until(() => _fx.Int("canvasToss") == n + 1) && _fx.Int("canvasKeep") == keepWas && Say(r).Contains("right beside it"), Why(r));
        keepWas = _fx.Int("canvasKeep");
        r = await C("press", ("at", keepAt), ("expect", "Launch"));
        await Task.Delay(400);
        Check("…meant for something the picture doesn't show: nothing is clicked", !Ok(r) && Code(r) == "not_that" && _fx.Int("canvasKeep") == keepWas, Why(r));
        r = await C("press", ("at", keepAt), ("expect", "Keep"));
        Check("…meant for the key it is on: that key is clicked", Ok(r) && await Until(() => _fx.Int("canvasKeep") == keepWas + 1), Why(r));
        n = _fx.Int("canvasHold");
        r = await Do("press", ("ref", holdRef));
        await Task.Delay(400);
        Check("a press on the greyed-out key's ref is refused: it is off", !Ok(r) && Code(r) == "off" && _fx.Int("canvasHold") == n, Why(r));
        double hx = Bx(146 + 8), hy = By(62 + 6);
        r = await C("press", ("at", new[] { hx, hy }));
        await Task.Delay(400);
        Check("…and so is a point on it", !Ok(r) && Code(r) == "off" && _fx.Int("canvasHold") == n, Why(r));
        r = await C("press", ("at", new[] { hx, hy }), ("exact", true));
        Check("…unless the very point is asked for (exact)", Ok(r) && await Until(() => _fx.Int("canvasHold") == n + 1), Why(r));
        n = _fx.Int("canvasToss");
        keepWas = _fx.Int("canvasKeep");
        r = await C("press", ("at", new[] { Bx(80 + 3), By(62 + 15) }));
        await Task.Delay(400);
        Check("a point on the edge between two keys clicks neither, and says why",
            !Ok(r) && Code(r) == "between" && _fx.Int("canvasToss") == n && _fx.Int("canvasKeep") == keepWas, Why(r));
        r = await C("press", ("at", new[] { Bx(86 + 4), By(62 + 4) }));
        Check("a point in a key's corner clicks the key's middle",
            Ok(r) && await Until(() => _fx.Int("canvasToss") == n + 1) && Say(r).Contains("the middle of the button “Toss”"), Why(r));
        // A point that came with a part of the window and is a place inside that part as it was given, too (alone).
        n = _fx.Int("canvasToss");
        keepWas = _fx.Int("canvasKeep");
        r = await C("press", ("at", keepAt), ("alone", tossAt));
        await Task.Delay(400);
        Check("a point that can mean two places with different things at them clicks neither, and names both",
            !Ok(r) && Code(r) == "two_places" && Say(r).Contains("“Keep”") && Say(r).Contains("“Toss”") && _fx.Int("canvasToss") == n && _fx.Int("canvasKeep") == keepWas, Why(r));
        r = await C("press", ("at", keepAt), ("alone", tossAt), ("expect", "Toss"));
        Check("…the name of what is meant settles it: the place that says it is clicked, and the answer says which was taken",
            Ok(r) && await Until(() => _fx.Int("canvasToss") == n + 1) && _fx.Int("canvasKeep") == keepWas && Say(r).Contains("taken as a place in the window"), Why(r));
        n = _fx.Int("canvasToss");
        r = await C("press", ("at", keepAt), ("alone", tossAt), ("expect", "Keep"));
        Check("…named for the place as it was counted, that one is clicked",
            Ok(r) && await Until(() => _fx.Int("canvasKeep") == keepWas + 1) && _fx.Int("canvasToss") == n && !Say(r).Contains("taken as a place"), Why(r));
        n = _fx.Int("canvasRefill");
        r = await C("press", ("at", new[] { Bx(220 + 30), By(150 + 17) }), ("alone", new[] { Bx(220 + 100), By(150 + 17) }));
        Check("…and two places on the same button are one thing: it is clicked", Ok(r) && await Until(() => _fx.Int("canvasRefill") == n + 1), Why(r));

        // find, in a window whose outline names next to nothing: what a picture of it reads counts too.
        r = await C("find", ("text", "Restock"));
        var found = r["found"] is JsonArray fa ? string.Join("\n", fa.Select(x => x?.GetValue<string>() ?? "")) : "";
        Check("find looks through what a picture of the window reads when its outline has no such thing",
            Ok(r) && Bool(r, "by_picture") == true && found.Contains("“Restock”") && found.Contains(" at [") && TRef("Restock", found).Length > 0
            && Say(r).Contains("a picture of the window reads it"), Why(r) + " " + found);
        r = await C("find", ("text", "board"));
        var first = r["found"] is JsonArray fb && fb.Count > 0 ? fb[0]?.GetValue<string>() ?? "" : "";
        Check("…words inside a longer piece come with their own place", Ok(r) && first.Contains("“board” at [") && Say(r).Contains("with expect"), Why(r) + " " + first);
        r = await C("find", ("text", "no such words anywhere"));
        Check("…and what no picture reads either is still nothing", Ok(r) && r["count"]?.GetValue<int>() == 0 && Say(r).Contains("Nothing in"), Why(r));

        // The wheel and a pinch at a point of a window with no scroll bar: real ones, where the pointer is.
        r = await C("shot");
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        var mid = new[] { 500, 600 };
        n = _fx.Int("wheels");
        r = await C("scroll", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "down"), ("notches", 3));
        Check("the wheel turned at a point reaches what is under it, a notch at a time",
            Ok(r) && await Until(() => _fx.Int("wheels") == n + 3) && _fx.Int("wheelY") == -3 && _fx.Int("wheelX") == 0 && Say(r).Contains("Turned the wheel 3 notches down"),
            Why(r) + $" wheels {_fx.Int("wheels") - n} y {_fx.Int("wheelY")} x {_fx.Int("wheelX")}");
        Check("…and the answer says what it changed in the picture", Bool(r, "picture_changed") == true, Why(r));
        n = _fx.Int("wheels");
        r = await C("scroll", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "left"));
        Check("…sideways too, three notches when no number is given",
            Ok(r) && await Until(() => _fx.Int("wheels") == n + 3) && _fx.Int("wheelX") == 3 && _fx.Int("wheelY") == -3, Why(r) + $" x {_fx.Int("wheelX")} y {_fx.Int("wheelY")}");
        await C("scroll", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "right"), ("notches", 3));
        r = await C("scroll", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "up"), ("notches", 3));
        Check("…and back the other way", Ok(r) && await Until(() => _fx.Int("wheelY") == 0 && _fx.Int("wheelX") == 0), Why(r) + $" x {_fx.Int("wheelX")} y {_fx.Int("wheelY")}");
        n = _fx.Int("wheels");
        r = await C("scroll", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "top"));
        Check("with a point there is no top or bottom: nothing is turned", !Ok(r) && Code(r) == "bad_request" && _fx.Int("wheels") == n, Why(r));
        r = await C("zoom", ("at", mid), ("of", new[] { 1000, 1000 }), ("notches", 2));
        Check("a zoom says which way", !Ok(r) && Code(r) == "bad_request" && _fx.Int("wheels") == n && _fx.Int("pinches") == 0, Why(r));
        if (Touch.Can)
        {
            r = await C("zoom", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "in"), ("how", "pinch"), ("notches", 2));
            var pinched = await Until(() => _fx.Int("pinchEnds") == 1);
            Check("a pinch made at a point reaches what is under it, and makes it that much bigger",
                Ok(r) && pinched && _fx.Int("pinchMilli") is >= 350 and <= 450 && Say(r).Contains("Zoomed in") && Say(r).Contains("a pinch"),
                Why(r) + $" pinches {_fx.Int("pinches")} milli {_fx.Int("pinchMilli")} ends {_fx.Int("pinchEnds")}");
            Check("…and what it changed is told", Bool(r, "picture_changed") == true && !Say(r).Contains("another way"), Why(r));
            r = await C("zoom", ("dir", "out"), ("how", "pinch"), ("notches", 2));
            pinched = await Until(() => _fx.Int("pinchEnds") == 2);
            // (A finger is put on a whole pixel: in and out again comes back within half a percent.)
            Check("…out again, in the middle of the window when no point is given",
                Ok(r) && pinched && Math.Abs(_fx.Int("pinchMilli")) <= 5 && Say(r).Contains("the middle of the window"), Why(r) + $" milli {_fx.Int("pinchMilli")}");
        }
        else Note("this PC can't make a synthetic touch: the pinch checks are left out");
        n = _fx.Int("wheels");
        r = await C("zoom", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "in"), ("notches", 2));
        Check("a zoom with no way said is the wheel with Ctrl held, the key with it",
            Ok(r) && await Until(() => _fx.Int("wheels") == n + 2) && _fx.Int("wheelCtrl") == 2 && _fx.Int("wheelY") == 0 && Say(r).Contains("the wheel with Ctrl held"),
            Why(r) + $" ctrl {_fx.Int("wheelCtrl")} y {_fx.Int("wheelY")}");
        await Task.Delay(100);
        Check("…and the key is let go after it: nothing is left held for what comes next", (Native.GetAsyncKeyState(0x11) & 0x8000) == 0);
        Check("…and where it changes nothing that can be seen, the other ways are named",
            Bool(r, "picture_changed") == false && Say(r).Contains("another way") && Say(r).Contains("how=\"pinch\""), Why(r));
        n = _fx.Int("wheels");
        r = await C("zoom", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "out"), ("how", "cmd+wheel"), ("notches", 2));
        Check("cmd+wheel, as on a Mac, is the wheel with Ctrl held here",
            Ok(r) && await Until(() => _fx.Int("wheels") == n + 2) && _fx.Int("wheelCtrl") == 0 && Say(r).Contains("Ctrl held"), Why(r) + $" ctrl {_fx.Int("wheelCtrl")}");
        r = await C("zoom", ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "in"), ("how", "sideways"));
        Check("a way of zooming there isn't is refused in words", !Ok(r) && Code(r) == "bad_request" && Say(r).Contains("pinch"), Why(r));
        var (_, noPointer) = Fresh();
        noPointer.AllowPointer = false;
        n = _fx.Int("wheels");
        r = await noPointer.Run(R("scroll", ("window", CanvasTitle), ("at", mid), ("of", new[] { 1000, 1000 }), ("dir", "down")));
        Check("no pointer allowed: the wheel isn't turned", !Ok(r) && Code(r) == "needs_pointer" && _fx.Int("wheels") == n, Why(r));
        noPointer.Gate.Release();

        await Do("menu", ("path", "Fixture > Canvas"), ("window", MainTitle));
        await Until(() => !_fx.Flag("canvasOpen"));
        _s.PersonBusy = Input.PersonIsBusy;
        _asker.Clear();
        SendBack();
    }

    // ── Drag, and drop: the pad's slider, its card and the places to drop on ──

    Task<JsonObject> P(string action, params (string K, object? V)[] kv) => _s.Run(R(action, kv.Append(("window", (object?)PadTitle)).ToArray()));

    async Task DragPad()
    {
        _asker.Clear();
        _s.PersonBusy = () => false;
        var r = await Do("menu", ("path", "Fixture > Drag pad"), ("window", MainTitle));
        Check("the drag pad opens", Ok(r) && await Until(() => _fx.Flag("padOpen")), Why(r));
        await Task.Delay(600);
        SendBack();

        Native.GetCursorPos(out var was);
        var trips = _pointer.Trips;
        r = await P("drag", ("find", "Level"), ("by", new[] { 90, 0 }));
        var slid = await Until(() => _fx.Int("level") is >= 70 and <= 97);
        Check("drag by a distance: a slider's knob is carried", Ok(r) && Way(r) == "pointer" && slid, Why(r) + $" level {_fx.Int("level")}");
        Native.GetCursorPos(out var now);
        Check("the agent's pointer went there first, and the person's pointer is put back after the drag",
            _pointer.Trips > trips && Math.Abs(now.X - was.X) <= 2 && Math.Abs(now.Y - was.Y) <= 2, $"{was.X},{was.Y} → {now.X},{now.Y}");

        var n = _fx.Int("drops");
        r = await P("drag", ("find", "Card A"), ("to", "Done"));
        var landed = await Until(() => _fx.Str("dropped") == "card-a>Done" && _fx.Int("drops") == n + 1);
        Check("drag a thing onto another: it is dropped there", Ok(r) && landed && Say(r).Contains("Card A") && Say(r).Contains("Done"), Why(r) + " the pad has: " + _fx.Str("dropped"));

        // A place whose name says it can't be taken back: the person is asked first.
        n = _fx.Int("drops");
        var asks = AskedCount;
        _asker.Then("no");
        r = await P("drag", ("find", "Card A"), ("to", "Delete forever"));
        await Task.Delay(300);
        Check("a drop on a place that says “Delete”: asked first, and a no means nothing is dragged",
            !Ok(r) && Code(r) == "refused" && AskedCount == asks + 1 && _asker.Asked[^1].Kind == "yes" && _fx.Int("drops") == n, Why(r));
        _asker.Then("yes");
        r = await P("drag", ("find", "Card A"), ("to", "Delete forever"));
        Check("with a yes it is dropped there", Ok(r) && await Until(() => _fx.Str("dropped") == "card-a>Delete forever"), Why(r));
        r = await P("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "drag", ["find"] = "Card A", ["to"] = "Delete forever" })));
        Check("such a drag is never inside a batch", !Ok(r) && _fx.Int("drops") == n + 1, Why(r));
        r = await P("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "drag", ["find"] = "Card A", ["to"] = "Inbox" })));
        Check("a plain drag runs inside a batch", Ok(r) && await Until(() => _fx.Str("dropped") == "card-a>Inbox"), Why(r));

        // With "bring the window to the front" on, the drag leaves its window there.
        _store.Front = true;
        SendBack();
        await Task.Delay(300);
        r = await P("drag", ("find", "Card A"), ("to", "Done"));
        Check("to the front: after a drag the window stays there", Ok(r) && await Until(() => _fx.Str("dropped") == "card-a>Done") && FixtureInFront(), Why(r));
        _store.Front = false;
        SendBack();
        await P("drag", ("find", "Card A"), ("to", "Inbox"));

        // By points in a picture of the window.
        r = await P("shot");
        try { File.Delete(r["path"]?.GetValue<string>() ?? ""); } catch { }
        var place = r["window"] as JsonObject ?? new JsonObject();
        var (px, py) = ContentAt(PadTitle);
        r = await P("drag", ("at", new[] { px + 75, py + 105 }), ("to", new[] { px + 201, py + 198 }), ("of", new[] { Num(place["width"]), Num(place["height"]) }));
        Check("drag from a point to a point in the window's picture", Ok(r) && await Until(() => _fx.Str("dropped") == "card-a>Done"), Why(r) + " the pad has: " + _fx.Str("dropped"));
        r = await P("drag", ("find", "Card A"));
        Check("a drag with no end is refused in words", !Ok(r) && Code(r) == "bad_request", Why(r));

        // Into another window: the card's word lands in the notes of the main window, when nothing covers it.
        var before = _fx.Str("textView");
        // Both of the fixture's windows on top for it, side by side (the pad lies beside the main window).
        Native.TakeFront(_fx.Hwnd);
        await Until(FixtureInFront, 1.5);
        r = await P("drag", ("find", "Card A"), ("to", "Notes"), ("to_kind", "text field"), ("to_window", "Captain hands fixture"));
        var crossed = await Until(() => _fx.Str("textView") != before && _fx.Str("textView").Contains("card-a"), 2);
        Check("drag into another window", (Ok(r) && crossed) || Code(r) == "covered", Why(r));
        if (Code(r) == "covered") Note("the main fixture window lies under another window here: the drag into it was refused as covered");

        // Files from the disk.
        var file = Path.Combine(Path.GetTempPath(), $"captain-drop-{Environment.ProcessId}.txt");
        File.WriteAllText(file, "dropped by the self-test");
        var fileName = Path.GetFileName(file);
        n = _fx.Int("fileDrops");
        r = await P("drop", ("path", file), ("find", "Done"));
        landed = await Until(() => _fx.Int("fileDrops") == n + 1 && _fx.Str("droppedFile") == "Done:" + fileName);
        Check("drop a file from the disk on a place in a window", Ok(r) && Way(r) == "pointer" && landed, Why(r) + " the pad has: " + _fx.Str("droppedFile"));
        Check("the record of a drop doesn't name the file", !(_store.Log.LastOrDefault()?.Words ?? "").Contains(fileName), _store.Log.LastOrDefault()?.Words ?? "");
        n = _fx.Int("fileDrops");
        r = await P("drop", ("path", file), ("find", "Inbox"));
        await Task.Delay(300);
        Check("a place that takes no files: the agent is told, nothing is dropped", !Ok(r) && Code(r) == "cant" && _fx.Int("fileDrops") == n, Why(r));
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        foreach (var never in new[] { @"~\.ssh\id_ed25519", @"~\AppData\Local\Google\Chrome\User Data\Default\Network\Cookies", home, @"~\Documents\server.pem",
                     @"~\Documents\server.key", @"~\work\.env", @"C:\Windows\System32\drivers\etc\hosts" })
        {
            r = await P("drop", ("path", never), ("find", "Done"));
            Check($"a key, a sign-in, Windows' own or the whole user folder is never dropped ({(never == home ? "the user folder" : Path.GetFileName(never))})",
                !Ok(r) && Code(r) == "never" && _fx.Int("fileDrops") == n, Why(r));
        }
        var places = FileRules.Places.OfThisPc();
        Check("the person's documents may be dropped, in their cloud drive too",
            FileRules.Why(Path.Combine(home, @"Documents\plan.pdf"), places) == null && FileRules.Why(Path.Combine(home, @"OneDrive\plan.pdf"), places) == null
            && FileRules.Why(file, places) == null);
        r = await P("drop", ("path", @"C:\no\such\file.txt"), ("find", "Done"));
        Check("a file that isn't there: said in words", !Ok(r) && Code(r) == "not_found", Why(r));
        try { File.Delete(file); } catch { }

        // The person's mouse wins: moved by hand while the button is held, the thing goes back and nothing is dropped.
        Native.GetCursorPos(out var mine);
        n = _fx.Int("drops");
        var hand = Task.Run(async () =>
        {
            var until = DateTime.Now.AddSeconds(6);
            while (!_s.CarryingNow && DateTime.Now < until) await Task.Delay(10);
            await Task.Delay(120);
            Native.GetCursorPos(out var at);
            for (var i = 1; i <= 5; i++)
            {
                Native.SetCursorPos(at.X - 40 * i, at.Y + 30 * i);
                await Task.Delay(12);
            }
        });
        r = await P("drag", ("find", "Card A"), ("to", "Done"));
        await hand;
        await Task.Delay(300);
        Check("the mouse moved by hand during a drag: the thing is put back, nothing is dropped, and the agent is told",
            !Ok(r) && Code(r) == "interrupted" && _fx.Int("drops") == n, Why(r));
        Native.SetCursorPos(mine.X, mine.Y);
        // Stopped while it carries.
        n = _fx.Int("drops");
        var stopper = Task.Run(async () =>
        {
            var until = DateTime.Now.AddSeconds(6);
            while (!_s.CarryingNow && DateTime.Now < until) await Task.Delay(10);
            await Task.Delay(100);
            _store.Stop(Agent);
        });
        r = await P("drag", ("find", "Card A"), ("to", "Done"));
        await stopper;
        await Task.Delay(300);
        Check("stopped during a drag: nothing is dropped", !Ok(r) && Code(r) == "stopped" && _fx.Int("drops") == n, Why(r));
        _store.LetAgain(Agent);
        Native.SetCursorPos(mine.X, mine.Y);

        r = await Do("menu", ("path", "Fixture > Drag pad"), ("window", MainTitle));
        await Until(() => !_fx.Flag("padOpen"));
        _s.PersonBusy = Input.PersonIsBusy;
        _asker.Clear();
        SendBack();
    }

    // ── Files, both ways ──

    async Task Files()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"captain-files-{Environment.ProcessId}");
        var outside = Path.Combine(Path.GetTempPath(), $"captain-outside-{Environment.ProcessId}");
        Directory.CreateDirectory(outside);
        _store.FilesFolder = dir;
        var fAsker = new ScriptAsker();
        var g = new HandsGate(_store, "File agent", fAsker, new List<string> { DeckBase }) { AskTimeout = 5 };
        var fs = new Session(g) { Board = _board };
        var body = System.Text.Encoding.UTF8.GetBytes("quarterly numbers");
        static byte[]? B64(JsonObject r) => r["file"]?.GetValue<string>() is { } s ? Convert.FromBase64String(s) : null;
        Task<JsonObject> F(string action, params (string K, object? V)[] kv)
        {
            var o = new JsonObject { ["action"] = action };
            foreach (var (k, v) in kv) o[k] = v is JsonNode node ? node.DeepClone() : System.Text.Json.JsonSerializer.SerializeToNode(v);
            return fs.Run(o);
        }

        var r = await F("put_file", ("name", "../../.report:final.txt"), ("_file", Convert.ToBase64String(body)));
        var first = Path.Combine(dir, "reportfinal.txt");
        Check("put_file: saved in the folder for files, under a name that can't leave it or hide",
            Ok(r) && File.Exists(first) && File.ReadAllBytes(first).SequenceEqual(body) && r["path"]?.GetValue<string>() == first
            && Directory.GetFiles(dir).Select(Path.GetFileName).SequenceEqual(new[] { "reportfinal.txt" }), Why(r));
        string mark;
        try { mark = File.ReadAllText(first + ":Zone.Identifier"); } catch (Exception e) { mark = e.Message; }
        Check("the saved file carries the Mark of the Web: Windows checks it before it is opened", mark.Contains("ZoneId=3"), mark);
        r = await F("put_file", ("name", "reportfinal.txt"), ("_file", Convert.ToBase64String("other"u8.ToArray())));
        Check("a file that is there is never written over: the new one gets a name of its own",
            Ok(r) && File.ReadAllBytes(first).SequenceEqual(body) && File.ReadAllText(Path.Combine(dir, "reportfinal 2.txt")) == "other", Why(r));
        r = await F("put_file", ("name", "x.txt"));
        Check("put_file with no file is refused in words", !Ok(r) && Code(r) == "bad_request", Why(r));

        r = await F("get_file", ("path", "reportfinal.txt"));
        Check("get_file: a file in the folder for files is given without a question",
            Ok(r) && B64(r)?.SequenceEqual(body) == true && r["file_name"]?.GetValue<string>() == "reportfinal.txt" && fAsker.Asked.Count == 0, Why(r));
        var onLink = OutlineText.Result("id-1", r);
        Check("the file travels beside the answer's words, not in its data",
            onLink["file"]?.GetValue<string>() == Convert.ToBase64String(body) && onLink["file_name"]?.GetValue<string>() == "reportfinal.txt"
            && (onLink["data"] as JsonObject)?["file"] == null, onLink.ToJsonString().Length > 400 ? "(long)" : onLink.ToJsonString());
        r = await F("get_file");
        Check("get_file with no path lists what the folder holds", Ok(r) && Say(r).Contains("reportfinal.txt") && Say(r).Contains("reportfinal 2.txt") && r["file"] == null, Why(r));

        // Anywhere else: the person is asked, each time.
        var plan = Path.Combine(outside, "plan.txt");
        File.WriteAllText(plan, "the plan");
        fAsker.Then("no");
        r = await F("get_file", ("path", plan));
        Check("a file outside the folder: asked first, and a no means nothing leaves",
            !Ok(r) && Code(r) == "refused" && fAsker.Asked.Count == 1 && fAsker.Asked[^1].Kind == "yes" && r["file"] == null && fAsker.Asked[^1].Title.Contains("plan.txt"), Why(r));
        fAsker.Then("yes");
        r = await F("get_file", ("path", plan));
        Check("with a yes the agent gets its copy", Ok(r) && B64(r)?.SequenceEqual("the plan"u8.ToArray()) == true && fAsker.Asked.Count == 2, Why(r));
        _store.NoAsk = true;
        fAsker.Then("no");
        r = await F("get_file", ("path", plan));
        Check("asking switched off: a file from outside the folder is still asked for", !Ok(r) && Code(r) == "refused" && fAsker.Asked.Count == 3, Why(r));
        _store.NoAsk = false;
        fAsker.Then("no");
        r = await F("get_file", ("path", $@"..\captain-outside-{Environment.ProcessId}\plan.txt"));
        Check("a path that climbs out of the folder is a file outside it: asked", !Ok(r) && Code(r) == "refused" && fAsker.Asked.Count == 4, Why(r));
        var asks = fAsker.Asked.Count;
        foreach (var never in new[] { @"~\.ssh\id_ed25519", @"~\AppData\Roaming\Microsoft\Credentials\anything", @"~\work\.env", @"C:\Windows\System32\drivers\etc\hosts" })
        {
            r = await F("get_file", ("path", never));
            Check($"a key, a sign-in or a system file is never passed, and nobody is asked ({Path.GetFileName(never)})",
                !Ok(r) && Code(r) == "never" && fAsker.Asked.Count == asks, Why(r));
        }
        r = await F("get_file", ("path", outside));
        Check("a folder outside the folder for files is not listed", !Ok(r) && Code(r) == "bad_request", Why(r));
        r = await F("get_file", ("path", "nothing-here.txt"));
        Check("a file that isn't there: said in words", !Ok(r) && Code(r) == "not_found", Why(r));

        var big = new byte[Session.MaxFileBytes + 1];
        File.WriteAllBytes(Path.Combine(dir, "big.bin"), big);
        r = await F("get_file", ("path", "big.bin"));
        Check("a file over the size that can be passed is refused with its size", !Ok(r) && Code(r) == "too_big" && r["file"] == null, Why(r));
        r = await F("put_file", ("name", "big2.bin"), ("_file", Convert.ToBase64String(big)));
        Check("…and the same the other way", !Ok(r) && Code(r) == "too_big" && !File.Exists(Path.Combine(dir, "big2.bin")), Why(r));
        r = await F("batch", ("steps", new JsonArray(new JsonObject { ["action"] = "get_file", ["path"] = "reportfinal.txt" })));
        Check("a file is never passed inside a batch", !Ok(r) && r["file"] == null && !All(r).Contains(Convert.ToBase64String(body)), Why(r));

        _store.Files = false;
        r = await F("get_file", ("path", "reportfinal.txt"));
        var off1 = !Ok(r) && Code(r) == "switched_off" && r["file"] == null;
        r = await F("put_file", ("name", "late.txt"), ("_file", Convert.ToBase64String(body)));
        Check("files switched off: nothing is given and nothing is saved", off1 && !Ok(r) && Code(r) == "switched_off" && !File.Exists(Path.Combine(dir, "late.txt")), Why(r));
        _store.Files = true;
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        var places = FileRules.Places.OfThisPc();
        Check("the folder for files can't be the user folder, anything above it, or AppData",
            FileRules.BadFolder(home, places) != null && FileRules.BadFolder(Path.GetPathRoot(home)!, places) != null
            && FileRules.BadFolder(Path.Combine(home, @"AppData\Roaming"), places) != null
            && FileRules.BadFolder(Path.Combine(home, FileRules.UsualFolder), places) == null && FileRules.BadFolder(dir, places) == null);
        _store.FilesFolder = home;
        r = await F("get_file", ("path", @"Documents\anything.txt"));
        Check("a folder for files that was set to the user folder gives nothing", !Ok(r) && Code(r) == "switched_off", Why(r));
        _store.FilesFolder = "";
        Check("the record says which file left and which arrived",
            _store.Log.Any(l => l.Agent == "File agent" && l.Words.Contains("Gave it a copy of “plan.txt”"))
            && _store.Log.Any(l => l.Agent == "File agent" && l.Words.Contains("Saved “reportfinal.txt”")),
            string.Join(" | ", _store.Log.Where(l => l.Agent == "File agent").Select(l => l.Words)));
        g.Release();
        try { Directory.Delete(dir, true); } catch { }
        try { Directory.Delete(outside, true); } catch { }
    }

    // ── A request from the deck, fitted to this PC ──

    void Fitted()
    {
        var shot = new JsonObject { ["action"] = "shot", ["app"] = "Notepad", ["path"] = @"C:\Users\someone\Desktop\x.png" };
        HandsLink.Fit(shot);
        Check("a picture is asked to travel in the answer, and the agent's path is dropped", shot["path"] == null && shot["inline"]?.GetValue<bool>() == true);
        var batch = new JsonObject
        {
            ["action"] = "batch",
            ["steps"] = new JsonArray(new JsonObject { ["action"] = "look" }, new JsonObject { ["action"] = "shot", ["path"] = @"C:\temp\y.png" }),
        };
        HandsLink.Fit(batch);
        var steps = (JsonArray)batch["steps"]!;
        Check("the same inside a batch", steps[1]!["path"] == null && steps[1]!["inline"]?.GetValue<bool>() == true && steps[0]!["inline"] == null);
        var press = new JsonObject { ["action"] = "press", ["app"] = "Notepad", ["find"] = "Done" };
        HandsLink.Fit(press);
        Check("any other request goes as it came", press.Count == 3 && press["find"]?.GetValue<string>() == "Done");
    }
}
