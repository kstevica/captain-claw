using System.Net;
using System.Text;
using System.Text.Json;
using Captain.Core;

namespace Captain.Core.Tests;

public class DeckTests
{
    /// Answers each request from a table and keeps what was asked.
    sealed class Stand : HttpMessageHandler
    {
        public readonly List<(HttpRequestMessage Req, string Body)> Seen = new();
        public Func<HttpRequestMessage, (HttpStatusCode, string)> Answer = _ => (HttpStatusCode.OK, "{}");

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage req, CancellationToken ct)
        {
            var body = req.Content == null ? "" : await req.Content.ReadAsStringAsync(ct);
            Seen.Add((req, body));
            var (code, text) = Answer(req);
            return new HttpResponseMessage(code) { Content = new StringContent(text, Encoding.UTF8, "application/json") };
        }
    }

    [Fact]
    public async Task Pairing_asks_as_a_desktop_without_a_token()
    {
        var stand = new Stand { Answer = _ => (HttpStatusCode.OK, """{"pair_id":"p1","code":"ABCD","approve_path":"/fd/clip/approve/p1","expires_in":600,"interval":2}""") };
        var deck = new DeckClient(stand) { Base = "http://deck.test", Token = "old" };
        var start = await deck.PairStartAsync("Captain for Windows on PC");
        Assert.Equal("ABCD", start.code);
        var (req, body) = stand.Seen.Single();
        Assert.Equal("/fd/clip/pair", req.RequestUri!.AbsolutePath);
        Assert.Null(req.Headers.Authorization);
        using var doc = JsonDocument.Parse(body);
        Assert.Equal("desktop", doc.RootElement.GetProperty("kind").GetString());
        Assert.Equal("windows", doc.RootElement.GetProperty("os").GetString());
        Assert.Equal("Captain for Windows on PC", doc.RootElement.GetProperty("browser").GetString());
    }

    [Fact]
    public async Task Send_is_multipart_with_meta_first_and_the_token()
    {
        var stand = new Stand { Answer = _ => (HttpStatusCode.OK, """{"clip_id":"c1","folder":"screen-clips/x","vfs":"/x","agent":"scout"}""") };
        var deck = new DeckClient(stand) { Base = "http://deck.test", Token = "tok" };
        var r = await deck.SendAsync(new() { ["kind"] = "screen", ["agent"] = "scout" },
            new[] { new FormPart("screen", "screen.md", "text/markdown", Encoding.UTF8.GetBytes("# Hi\n")) });
        Assert.Equal("c1", r.clip_id);
        var (req, body) = stand.Seen.Single();
        Assert.Equal("Bearer", req.Headers.Authorization!.Scheme);
        Assert.Equal("tok", req.Headers.Authorization.Parameter);
        Assert.StartsWith("multipart/form-data", req.Content!.Headers.ContentType!.MediaType);
        Assert.True(body.IndexOf("name=meta", StringComparison.Ordinal) < body.IndexOf("name=screen", StringComparison.Ordinal));
        Assert.Contains("\"kind\":\"screen\"", body);
        Assert.Contains("# Hi", body);
    }

    [Fact]
    public async Task The_decks_own_words_come_back_as_the_error()
    {
        var stand = new Stand { Answer = _ => (HttpStatusCode.Forbidden, """{"detail":"This token was turned off."}""") };
        var deck = new DeckClient(stand) { Base = "http://deck.test", Token = "tok" };
        var e = await Assert.ThrowsAsync<DeckError>(() => deck.MeAsync());
        Assert.EndsWith("/fd/clip/me?v=0&os=windows", stand.Seen.Last().Req.RequestUri!.PathAndQuery);
        Assert.Equal("This token was turned off.", e.Message);
        Assert.Equal(403, e.Status);
    }

    [Fact]
    public async Task No_address_says_where_to_set_it()
    {
        var deck = new DeckClient(new Stand());
        var e = await Assert.ThrowsAsync<DeckError>(() => deck.MeAsync());
        Assert.Equal("Set the Flight Deck address in Settings first.", e.Message);
    }

    [Theory]
    [InlineData("""{"detail":[{"msg":"field required"}]}""", "field required")]
    [InlineData("""{"message":"busy"}""", "busy")]
    [InlineData("Bad Gateway", "Bad Gateway")]
    [InlineData("{}", null)]
    public void Detail_reads_each_shape(string body, string? want) =>
        Assert.Equal(want, DeckClient.Detail(Encoding.UTF8.GetBytes(body)));

    [Fact]
    public async Task A_run_reads_its_events_and_answer()
    {
        var stand = new Stand { Answer = _ => (HttpStatusCode.OK, """{"status":"done","events":[{"kind":"tool","text":"Reading","tool":"read"}],"next":1,"live":null,"done":true,"result":"Done.","error":null,"files":[]}""") };
        var deck = new DeckClient(stand) { Base = "http://deck.test", Token = "tok" };
        var r = await deck.RunAsync("c1", 0);
        Assert.True(r.done);
        Assert.Equal("Done.", r.result);
        Assert.Equal("read", r.events.Single().tool);
        Assert.EndsWith("/fd/clip/runs/c1", stand.Seen.Single().Req.RequestUri!.AbsolutePath);
        Assert.Equal("?since=0", stand.Seen.Single().Req.RequestUri!.Query);
    }
}
