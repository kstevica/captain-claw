// Who turns the person's speech into text: the Flight Deck (Soniox, with the deck's own connection: no key on the PC).
// The Mac's Ear.swift, without Apple's recognizer: Windows' own can't take sound that was already recorded (it opens
// the microphone itself), so when the deck can't listen the person is told, and Windows' voice typing (Win+H) is
// theirs to use in the task box. Listen.cs opens the microphone and hands the sound to the ear.

using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;

namespace Captain.Core.Voice;

public enum HeardKind
{
    /// All the words so far.
    Text,
    /// The last words are in; nothing more comes.
    Done,
    /// It stopped by itself (the text says why; "" when there is nothing to tell the person).
    Failed,
}

public readonly record struct Heard(HeardKind Kind, string Text);

public interface IEar
{
    /// Called on the thread the ear was made on (the UI's).
    Action<Heard>? OnHeard { get; set; }
    /// 16-bit little-endian samples, one channel, 16 kHz; from the microphone's own thread, in order.
    void Add(byte[] sound);
    /// The sound ended; the last words still come.
    void Finish();
    /// Nothing more is wanted.
    void Cancel();
}

/// The Flight Deck's ear: the sound goes there as it is spoken, the words come back.
public sealed class DeckEar : IEar
{
    public sealed record Deck(string Base, string Token, IReadOnlyList<string> Languages);

    public const int Rate = 16_000;
    /// A tenth of a second goes in one message.
    const int Piece = Rate / 10 * 2;
    /// How long the deck may take to begin.
    public const double ReadyWait = 4;

    public Action<Heard>? OnHeard { get; set; }

    readonly SynchronizationContext? _ui = SynchronizationContext.Current;
    readonly ClientWebSocket _ws = new();
    readonly Channel<(byte[] Data, bool Text)> _out = Channel.CreateUnbounded<(byte[], bool)>(new() { SingleReader = true });
    readonly CancellationTokenSource _gone = new();
    readonly object _lock = new();
    readonly List<byte> _gathered = new();
    bool _ended;
    bool _ready, _over;   // the UI thread's

    public static DeckEar? Make(Deck deck, double readyWait = ReadyWait)
    {
        if (deck.Token.Length == 0 || !Uri.TryCreate(deck.Base, UriKind.Absolute, out var b)) return null;
        if (b.Scheme is not ("http" or "https")) return null;
        var u = new UriBuilder(b) { Scheme = b.Scheme == "https" ? "wss" : "ws" };
        u.Path = u.Path.TrimEnd('/') + "/fd/clip/listen/ws";
        return new DeckEar(u.Uri, deck, readyWait);
    }

    DeckEar(Uri url, Deck deck, double readyWait)
    {
        Say(new JsonObject
        {
            ["type"] = "hello", ["token"] = deck.Token, ["rate"] = Rate,
            ["languages"] = new JsonArray(deck.Languages.Select(l => (JsonNode)l).ToArray()),
        });
        _ = Run(url);
        _ = Later(readyWait, () =>
        {
            if (!_ready) End(new Heard(HeardKind.Failed, "Flight Deck took too long to answer"));
        });
    }

    /// The languages to hint at: the chosen one, else this PC's own (each once, four at most).
    public static List<string> Languages(string locale)
    {
        var from = locale.Length == 0
            ? new[] { System.Globalization.CultureInfo.CurrentUICulture.Name, System.Globalization.CultureInfo.CurrentCulture.Name }
            : new[] { locale };
        var o = new List<string>();
        foreach (var id in from)
        {
            var code = BargeIn.LanguageOf(id);
            if (code.Length is 2 or 3 && code != "iv" && !o.Contains(code)) o.Add(code);
        }
        if (o.Count == 0) o.Add("en");
        return o.Take(4).ToList();
    }

    async Task Run(Uri url)
    {
        try
        {
            await _ws.ConnectAsync(url, _gone.Token).ConfigureAwait(false);
            _ = Sending();
            var buf = new byte[16 * 1024];
            var text = new MemoryStream();
            while (true)
            {
                var r = await _ws.ReceiveAsync(buf, _gone.Token).ConfigureAwait(false);
                if (r.MessageType == WebSocketMessageType.Close) break;
                if (r.MessageType != WebSocketMessageType.Text) continue;
                text.Write(buf, 0, r.Count);
                if (!r.EndOfMessage) continue;
                var raw = Encoding.UTF8.GetString(text.ToArray());
                text.SetLength(0);
                Post(() => Got(raw));
            }
        }
        catch { }
        Post(() => End(new Heard(HeardKind.Failed, "Flight Deck doesn't answer, or needs an update for this")));
    }

    async Task Sending()
    {
        try
        {
            await foreach (var (data, isText) in _out.Reader.ReadAllAsync(_gone.Token).ConfigureAwait(false))
                await _ws.SendAsync(data, isText ? WebSocketMessageType.Text : WebSocketMessageType.Binary, true, _gone.Token).ConfigureAwait(false);
        }
        catch { }
    }

    public void Add(byte[] sound)
    {
        lock (_lock)
        {
            if (_ended) return;
            _gathered.AddRange(sound);
            while (_gathered.Count >= Piece)
            {
                _out.Writer.TryWrite((_gathered.GetRange(0, Piece).ToArray(), false));
                _gathered.RemoveRange(0, Piece);
            }
        }
    }

    public void Finish()
    {
        lock (_lock)
        {
            if (_ended) return;
            _ended = true;
            if (_gathered.Count > 0) _out.Writer.TryWrite((_gathered.ToArray(), false));
            _gathered.Clear();
            Say(new JsonObject { ["type"] = "stop" });
        }
    }

    public void Cancel()
    {
        OnHeard = null;
        Close();
    }

    void Say(JsonObject o) => _out.Writer.TryWrite((Encoding.UTF8.GetBytes(o.ToJsonString()), true));

    void Got(string raw)
    {
        if (_over) return;
        JsonObject? m;
        try { m = JsonNode.Parse(raw) as JsonObject; }
        catch (JsonException) { return; }
        if (m == null) return;
        var text = m["text"]?.GetValueKind() == JsonValueKind.String ? (string)m["text"]! : "";
        switch (m["type"]?.GetValueKind() == JsonValueKind.String ? (string)m["type"]! : "")
        {
            case "ready": _ready = true; break;
            case "text": OnHeard?.Invoke(new Heard(HeardKind.Text, text)); break;
            case "done": End(new Heard(HeardKind.Done, text)); break;
            case "error" or "denied":
                var why = m["error"]?.GetValueKind() == JsonValueKind.String ? (string)m["error"]! : "Flight Deck stopped listening";
                End(new Heard(HeardKind.Failed, why.TrimEnd('.')));
                break;
        }
    }

    void End(Heard how)
    {
        if (_over) return;
        var tell = OnHeard;
        Close();
        tell?.Invoke(how);
    }

    void Close()
    {
        _over = true;
        _ready = true;
        lock (_lock) _ended = true;
        _out.Writer.TryComplete();
        _ = Hangup();
    }

    async Task Hangup()
    {
        // Said politely where it can be; the deck drops what it was hearing either way.
        try
        {
            if (_ws.State == WebSocketState.Open)
            {
                using var t = new CancellationTokenSource(300);
                await _ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "", t.Token).ConfigureAwait(false);
            }
        }
        catch { }
        _gone.Cancel();
        try { _ws.Abort(); } catch { }
        _ws.Dispose();
    }

    void Post(Action a)
    {
        if (_ui == null) a();
        else _ui.Post(_ => a(), null);
    }

    /// *a* in *seconds*, on the thread this was made on.
    internal static async Task Later(double seconds, Action a)
    {
        await Task.Delay(TimeSpan.FromSeconds(Math.Max(0, seconds)));
        a();
    }
}

/// A piece of the microphone's sound: samples from -1 to 1, *Channels* of them interleaved, *Rate* a second.
public sealed record MicSound(float[] Samples, int Rate, int Channels)
{
    public int Frames => Channels <= 0 ? 0 : Samples.Length / Channels;
    public double Seconds => Rate <= 0 ? 0 : (double)Frames / Rate;
}

/// The microphone (the self-test gives sound of its own instead).
public interface IMic
{
    /// *each* is called from the microphone's own thread. Throws with words for the person when it can't open.
    void Open(Action<MicSound> each);
    void Close();
}

/// The microphone's sound made what the deck takes: one channel, 16 kHz, 16-bit.
public sealed class To16k
{
    double _at;         // where the next sample is, in the samples of the current piece (0: the one kept from the last)
    float _last;
    bool _hasLast;

    public byte[] Convert(MicSound s)
    {
        var mono = new float[s.Frames];
        for (var i = 0; i < mono.Length; i++)
        {
            var sum = 0f;
            for (var c = 0; c < s.Channels; c++) sum += s.Samples[i * s.Channels + c];
            mono[i] = sum / s.Channels;
        }
        if (s.Rate == DeckEar.Rate) return Pcm.ToBytes(mono);
        var buf = _hasLast ? new float[mono.Length + 1] : mono;
        if (_hasLast)
        {
            buf[0] = _last;
            Array.Copy(mono, 0, buf, 1, mono.Length);
        }
        if (buf.Length == 0) return Array.Empty<byte>();
        var step = (double)s.Rate / DeckEar.Rate;
        var o = new List<float>((int)(buf.Length / step) + 2);
        while (_at <= buf.Length - 1)
        {
            var i = (int)_at;
            var f = (float)(_at - i);
            o.Add(i + 1 < buf.Length ? buf[i] + (buf[i + 1] - buf[i]) * f : buf[i]);
            _at += step;
        }
        _at -= buf.Length - 1;
        _last = buf[^1];
        _hasLast = true;
        return Pcm.ToBytes(o.ToArray());
    }
}

/// Where the microphone's sound goes: to the deck's ear, made what it takes, without the first moment where that is
/// Captain's own voice dying away in the room.
public sealed class Sound
{
    readonly object _lock = new();
    readonly IEar _ear;
    readonly To16k _convert = new();
    double _skip;
    bool _ended;

    /// *skip*: seconds at the start that are not used.
    public Sound(IEar ear, double skip = 0)
    {
        _ear = ear;
        _skip = skip;
    }

    public void Add(MicSound raw)
    {
        lock (_lock)
        {
            if (_ended) return;
            if (_skip > 0)
            {
                _skip -= raw.Seconds;
                return;
            }
            var sound = _convert.Convert(raw);
            if (sound.Length > 0) _ear.Add(sound);
        }
    }

    public void Finish()
    {
        lock (_lock)
        {
            if (_ended) return;
            _ended = true;
            _ear.Finish();
        }
    }

    public void Cancel()
    {
        lock (_lock)
        {
            _ended = true;
            _ear.Cancel();
        }
    }
}
