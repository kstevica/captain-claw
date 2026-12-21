// The self-test's page (W4): the fixture's WebView2 page, read and worked by name like the rest of the window. A
// page inside an app (WebView2: the new Outlook, Teams and many more) builds its tree only when asked the way screen
// readers ask, and is never taken from a reading kept from before.

using System.Text.Json.Nodes;

namespace CaptainForWindows;

sealed partial class HandsTest
{
    JsonObject Page() => JsonNode.Parse(_fx.Str("web") is { Length: > 0 } s ? s : "{}") as JsonObject ?? new JsonObject();

    async Task PagePart()
    {
        const string main = "Captain hands fixture";
        var ready = await Until(() => _fx.Flag("webReady"), 10);
        Check("the page inside the window has loaded", ready, _fx.Str("webError"));
        if (!ready) return;

        var r = await Do("look", ("window", main), ("full", true));
        var o = Outline(r);
        Check("look: the page's controls are in the window's outline", Ok(r)
            && o.Contains("Web press") && o.Contains("Web tick") && o.Contains("Web input"), Why(r) + " ⏎ " + o[Math.Max(0, o.Length - 600)..]);

        r = await Do("set_text", ("window", main), ("find", "Web input"), ("text", "hello web"));
        Check("set_text reaches a field in the page", Ok(r) && await Until(() => Page()["inputNow"]?.GetValue<string>() == "hello web"),
            Why(r) + " " + Page().ToJsonString());
        var pressed = Page()["press"]?.GetValue<int>() ?? 0;
        r = await Do("press", ("window", main), ("find", "Web press"));
        Check("press by name in the page", Ok(r) && await Until(() => (Page()["press"]?.GetValue<int>() ?? 0) == pressed + 1),
            Why(r) + " " + Page().ToJsonString());
        r = await Do("tick", ("window", main), ("find", "Web tick"));
        Check("tick in the page", Ok(r) && await Until(() => Page()["tick"]?.GetValue<bool>() == true), Why(r) + " " + Page().ToJsonString());
        r = await Do("press", ("window", main), ("find", "Web press"));
        Check("a window with a page is read again each time: a page doesn't always say it changed",
            Ok(r) && r["cost"]?["reused"]?.GetValue<int>() == 0, r["cost"]?.ToJsonString() ?? "none");
    }
}
