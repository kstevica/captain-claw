// The deck's /fd/clip API: the one Captain for Chrome and Captain for Mac use, with kind "screen" for what comes
// from the PC. Port of DeckClient.swift; the words are the Mac app's.

using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Captain.Core;

public record DeckUser(string name, string email);

public record Agent(string name, string slug, string? description, string? status)
{
    [JsonIgnore] public bool Running => status == "running";
    [JsonIgnore] public bool Asleep => status == "asleep";
}

public record ScreenAction(string id, string label, string? icon, string? hint, bool? needs_text);

public record MeInfo(DeckUser user, MeInfo.DeckName deck, List<Agent> agents, MeInfo.ScreenInfo? screen, MeInfo.AppNote? win_app = null)
{
    public record DeckName(string name);
    public record ScreenInfo(string folder, List<ScreenAction> actions);
    /// The Captain for Windows this deck hands out (W6; a deck from before says nothing).
    public record AppNote(string? version, bool? download, bool? own, string? signed)
    {
        public Dictionary<string, object?> AsNote() => new()
        {
            ["version"] = version, ["download"] = download == true, ["own"] = own == true, ["signed"] = signed ?? "",
        };
    }
}

public record PairStart(string pair_id, string code, string approve_path, int expires_in, int interval);

public record PairPoll(string status, string? token, DeckUser? user);

public record SendResult(string clip_id, string folder, string vfs, string? agent);

public record RunEvent(string kind, string text, string? tool, bool? narration);

public record RunFile(string path, long size);

/// What was done on this computer, counted by the deck's code (W2 onward; an ask has none).
public record Receipt(string text, int acted, int? looked, int? changed, int? failed);

public record RunState(string status, List<RunEvent> events, int next, string? live, bool done, string? result,
    string? error, List<RunFile>? files, string? vfs, string? folder, Receipt? mac, List<string>? unsaid);

/// The deck's word on a message added to a run: "now" (passed in), "soon" (when the turn begins), "over".
public record SayResult(bool ok, string taken);

public sealed class DeckError(string message, int status) : Exception(message)
{
    public int Status { get; } = status;
}

/// One part of a multipart body.
public record FormPart(string Name, string Filename, string Type, byte[] Data);

public sealed partial class DeckClient
{
    public string Base { get; set; } = "";
    public string? Token { get; set; }
    public string Version { get; set; } = "0";
    /// Said when pairing and when asking who it is, so the deck lists this as a PC (D1).
    public string Os { get; set; } = "windows";

    readonly HttpClient _http;

    public DeckClient(HttpMessageHandler? handler = null)
    {
        _http = handler == null ? new HttpClient() : new HttpClient(handler);
        _http.Timeout = Timeout.InfiniteTimeSpan;   // each request has its own
    }

    public bool Connected => Base.Length > 0 && !string.IsNullOrEmpty(Token);

    static readonly JsonSerializerOptions Json = new() { PropertyNameCaseInsensitive = true };

    async Task<byte[]> Request(HttpMethod method, string path, HttpContent? body = null, bool auth = true, int timeoutSeconds = 60)
    {
        if (Base.Length == 0) throw new DeckError("Set the Flight Deck address in Settings first.", 0);
        if (!Uri.TryCreate(Base + path, UriKind.Absolute, out var url)) throw new DeckError("Set the Flight Deck address in Settings first.", 0);
        using var req = new HttpRequestMessage(method, url) { Content = body };
        req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
        if (auth && !string.IsNullOrEmpty(Token)) req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Token);
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));
        HttpResponseMessage resp;
        try { resp = await _http.SendAsync(req, cts.Token); }
        catch (Exception e)
        {
            throw new DeckError($"Can't reach Flight Deck at {Base} — is it running? ({e.Message})", 0);
        }
        using (resp)
        {
            var data = await resp.Content.ReadAsByteArrayAsync();
            var code = (int)resp.StatusCode;
            if (code < 200 || code >= 300) throw new DeckError(Detail(data) ?? $"Flight Deck answered {code}.", code);
            return data;
        }
    }

    /// The deck's own words for what went wrong: FastAPI's detail, or a short plain answer.
    public static string? Detail(byte[] data)
    {
        try
        {
            using var doc = JsonDocument.Parse(data);
            var root = doc.RootElement;
            if (root.ValueKind == JsonValueKind.Object)
            {
                if (root.TryGetProperty("detail", out var d))
                {
                    if (d.ValueKind == JsonValueKind.String) return d.GetString();
                    if (d.ValueKind == JsonValueKind.Array && d.GetArrayLength() > 0 &&
                        d[0].TryGetProperty("msg", out var msg) && msg.ValueKind == JsonValueKind.String) return msg.GetString();
                }
                if (root.TryGetProperty("message", out var m) && m.ValueKind == JsonValueKind.String) return m.GetString();
            }
            return null;
        }
        catch (JsonException)
        {
            var text = Encoding.UTF8.GetString(data).Trim();
            return text.Length == 0 || text.Length > 300 ? null : text;
        }
    }

    static T Parse<T>(byte[] data)
    {
        try { return JsonSerializer.Deserialize<T>(data, Json) ?? throw new JsonException(); }
        catch (JsonException)
        {
            throw new DeckError("Flight Deck answered something this app doesn't understand — is it up to date?", 0);
        }
    }

    static StringContent JsonBody(object o) => new(JsonSerializer.Serialize(o), Encoding.UTF8, "application/json");

    // ── Pairing ──

    public async Task<PairStart> PairStartAsync(string label) =>
        Parse<PairStart>(await Request(HttpMethod.Post, "/fd/clip/pair", JsonBody(new { browser = label, kind = "desktop", os = Os }), auth: false));

    public async Task<PairPoll> PairPollAsync(string id) =>
        Parse<PairPoll>(await Request(HttpMethod.Get, $"/fd/clip/pair/{Uri.EscapeDataString(id)}", auth: false));

    public async Task DisconnectAsync()
    {
        try { await Request(HttpMethod.Post, "/fd/clip/disconnect", timeoutSeconds: 10); } catch { }
    }

    // ── What the app needs ──

    /// The app's own version goes along: the deck keeps it for Connections.
    public async Task<MeInfo> MeAsync() =>
        Parse<MeInfo>(await Request(HttpMethod.Get, $"/fd/clip/me?v={Uri.EscapeDataString(Version)}&os={Uri.EscapeDataString(Os)}", timeoutSeconds: 20));

    public async Task<SendResult> SendAsync(Dictionary<string, object?> meta, IEnumerable<FormPart> parts)
    {
        var form = new MultipartFormDataContent("captain-" + Guid.NewGuid());
        var metaPart = new ByteArrayContent(JsonSerializer.SerializeToUtf8Bytes(meta));
        metaPart.Headers.ContentType = new MediaTypeHeaderValue("application/json");
        form.Add(metaPart, "meta", "meta.json");
        foreach (var p in parts)
        {
            var c = new ByteArrayContent(p.Data);
            c.Headers.ContentType = MediaTypeHeaderValue.Parse(p.Type);
            form.Add(c, p.Name, p.Filename.Replace("\"", "'"));
        }
        return Parse<SendResult>(await Request(HttpMethod.Post, "/fd/clip/send", form, timeoutSeconds: 180));
    }

    public async Task<RunState> RunAsync(string id, int since) =>
        Parse<RunState>(await Request(HttpMethod.Get, $"/fd/clip/runs/{Uri.EscapeDataString(id)}?since={since}", timeoutSeconds: 20));

    /// A message for the run that is on: it goes into the agent's turn.
    public async Task<SayResult> SayAsync(string id, string text) =>
        Parse<SayResult>(await Request(HttpMethod.Post, $"/fd/clip/runs/{Uri.EscapeDataString(id)}/say", JsonBody(new { text }), timeoutSeconds: 15));

    public async Task StopAsync(string id)
    {
        try { await Request(HttpMethod.Post, $"/fd/clip/runs/{Uri.EscapeDataString(id)}/stop", timeoutSeconds: 10); } catch { }
    }

    /// A file the agent made in the capture's folder.
    public async Task<byte[]> FileAsync(string id, string path) =>
        await Request(HttpMethod.Get, $"/fd/clip/runs/{Uri.EscapeDataString(id)}/file?path={Uri.EscapeDataString(path)}", timeoutSeconds: 120);

    public async Task NewTopicAsync(string slug) =>
        await Request(HttpMethod.Post, $"/fd/clip/agents/{Uri.EscapeDataString(slug)}/new-topic", timeoutSeconds: 40);
}
