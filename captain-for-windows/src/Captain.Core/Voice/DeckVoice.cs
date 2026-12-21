// The deck's voice for this PC's owner (mac_voice.py, the Mac's DeckClient.speak): the short line Captain says, made
// into sound with the Soniox key the deck keeps. The sound comes in pieces while it is being made; a deck from before
// that sends one sound file.

using System.Net;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;

namespace Captain.Core;

/// The sound of a line Captain says, as the deck sends it.
public abstract record LineSound
{
    /// 16-bit little-endian samples, one channel, *Rate* a second, as they come. The line's cancellation token
    /// lets the deck go: it makes no more.
    public sealed record Pieces(double Rate, IAsyncEnumerable<byte[]> Sound) : LineSound;

    /// One sound file (mp3 from a deck, or WAV).
    public sealed record File(byte[] Data) : LineSound;
}

/// The deck's voice for this PC's owner.
public sealed record VoiceInfo(bool connected, List<string> voices, string voice, bool? listens);

public sealed partial class DeckClient
{
    /// The deck at this address sends a line whole (it has no streamed voice).
    string? _wholeOnly;

    /// The line's sound as the deck makes it. A deck from before that sends it whole.
    public async Task<LineSound> SpeakAsync(string text, string? language, string voice, CancellationToken stop = default)
    {
        var line = new { text, language = language ?? "", voice };
        if (_wholeOnly != Base)
        {
            var sound = await StreamAsync("/fd/clip/speak/stream", line, stop);
            if (sound != null) return sound;
            _wholeOnly = Base;
        }
        return new LineSound.File(await Request(HttpMethod.Post, "/fd/clip/speak", JsonBody(line), timeoutSeconds: 8));
    }

    /// null: this deck has no such route.
    async Task<LineSound?> StreamAsync(string path, object line, CancellationToken stop)
    {
        if (Base.Length == 0 || !Uri.TryCreate(Base + path, UriKind.Absolute, out var url)) throw new DeckError("No Flight Deck.", 0);
        var req = new HttpRequestMessage(HttpMethod.Post, url) { Content = JsonBody(line) };
        req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("audio/pcm"));
        if (!string.IsNullOrEmpty(Token)) req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Token);
        var begin = CancellationTokenSource.CreateLinkedTokenSource(stop);
        begin.CancelAfter(TimeSpan.FromSeconds(8));
        HttpResponseMessage resp;
        try { resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, begin.Token); }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { throw; }
        catch (Exception e) { throw new DeckError($"Can't reach Flight Deck at {Base} — is it running? ({e.Message})", 0); }
        finally { begin.Dispose(); }
        var code = (int)resp.StatusCode;
        var type = resp.Content.Headers.ContentType?.MediaType ?? "";
        if (code != 200 || !type.StartsWith("audio/pcm", StringComparison.Ordinal))
        {
            byte[] said;
            try { said = await resp.Content.ReadAsByteArrayAsync(stop); }
            catch { said = Array.Empty<byte>(); }
            resp.Dispose();
            var why = Detail(said.Length > 4096 ? said[..4096] : said);
            if (code is 405 or 200 || (resp.StatusCode == HttpStatusCode.NotFound && (why == null || why == "Not Found"))) return null;
            throw new DeckError(why ?? $"Flight Deck answered {code}.", code);
        }
        var rate = double.TryParse(resp.Headers.TryGetValues("X-Audio-Rate", out var r) ? r.FirstOrDefault() : null,
            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var x) ? x : 24_000;
        // Let go of when the line is, whether or not its sound was ever read.
        stop.Register(resp.Dispose);
        return new LineSound.Pieces(rate, Read(resp, Math.Max(2, (int)(rate * 2 * 0.05))));
    }

    /// The sound as it comes, a twentieth of a second at a time. Stopped: the deck is let go of, and makes no more.
    static async IAsyncEnumerable<byte[]> Read(HttpResponseMessage resp, int piece, [EnumeratorCancellation] CancellationToken stop = default)
    {
        using (resp)
        {
            var body = await resp.Content.ReadAsStreamAsync(stop);
            await using (body)
            {
                var got = new MemoryStream(piece);
                var buf = new byte[piece];
                while (true)
                {
                    var n = await body.ReadAsync(buf, stop);
                    if (n == 0) break;
                    got.Write(buf, 0, n);
                    if (got.Length < piece) continue;
                    yield return got.ToArray();
                    got.SetLength(0);
                }
                if (got.Length > 0) yield return got.ToArray();
            }
        }
    }

    public async Task<VoiceInfo> VoiceInfoAsync() =>
        Parse<VoiceInfo>(await Request(HttpMethod.Get, "/fd/clip/voice", timeoutSeconds: 10));
}
