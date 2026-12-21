// Live view (the Mac's LiveView.swift): while an agent's run is working a window, a picture of that window goes to
// Flight Deck every so often, over the socket this PC already holds. There the agent's own model describes each one,
// apart from the agent's turn, and the last few descriptions are what the agent reads to choose its next move in a
// window that doesn't wait for it (a game).
//
// Off unless the person switches it on (Settings › Live view). Only the window an agent is working now is pictured,
// only while its run lasts, never while the person is using the window themself, the screen is locked or the agent is
// stopped. Nothing is saved here: a picture is sent and dropped.
//
// The deck answers each picture ("frame_ok") when it has been taken in. With "as fast as they are described" the
// next is taken then; with a pace, one goes every so often, as long as no more than a few are still being described.
// A picture in which nothing changed goes as a word, with no picture.

using System.Drawing;
using System.Text.Json.Nodes;
using Captain.Core;
using Captain.Core.Pictures;
using Captain.Windows.Pictures;

namespace Captain.Windows.Hands;

public sealed class LiveView : IDisposable
{
    /// The window to picture now: whose run it is, the window, and the app's name.
    public sealed record Target(string Slug, IntPtr Win, string App);

    /// Which window to picture now (null: none), and how a message goes out (false: it didn't): the link's to say.
    public Func<Target?> Want = () => null;
    public Func<JsonObject, bool> Send = _ => false;
    public Func<bool> Wanted = () => false;
    /// The person's choices: the pace, and how many descriptions the deck keeps.
    public Func<double> Pace = () => 1;
    public Func<int> Keep = () => 10;
    /// A line for Settings: what is going out ("" when nothing is).
    public event Action<string>? Said;
    /// Where it stands, for the panel that follows the run (null: nothing is going out).
    public Action<LiveFrames.Progress?> Shows = _ => { };
    /// The picture of a window (the self-test can stand in for it).
    public Func<IntPtr, Task<Bitmap?>> Shoot = async win =>
    {
        using var pic = await WindowPicture.Take(win);
        return pic == null ? null : new Bitmap(pic.Image);
    };

    readonly object _lock = new();
    Task? _loop;
    CancellationTokenSource _stop = new();
    int _seq;
    int _pictureSeq;
    int _sent;
    readonly Dictionary<int, (DateTime At, string Slug)> _waiting = new();
    readonly Dictionary<string, string> _offFor = new();
    readonly List<double> _took = new();
    Dots? _last;
    string _lastOf = "";
    LiveFrames.Progress _progress = new();

    public string Words { get; private set; } = "";

    /// Something that decides whether pictures go has changed (the switch, the deck, what is being worked).
    public void Poke()
    {
        lock (_lock)
        {
            if (!Wanted())
            {
                SayNow("");
                return;
            }
            if (_loop != null) return;
            _progress = new LiveFrames.Progress { Pictures = _sent };
            Shows(_progress);
            var stop = _stop = new CancellationTokenSource();
            _loop = Task.Run(async () =>
            {
                try { await Run(stop.Token); }
                catch (OperationCanceledException) { }
                catch { }
                lock (_lock) _loop = null;
                SayNow("");
                Shows(null);
            });
        }
    }

    /// The deck's answer for one picture.
    public void Heard(JsonObject msg)
    {
        if (J.I(msg, "seq") is not { } n) return;
        string slug;
        lock (_lock)
        {
            if (!_waiting.Remove(n, out var was)) return;
            slug = was.Slug;
            if (J.S(msg, "off") is { Length: > 0 } off)
            {
                _offFor[slug] = off;
                _progress = _progress with { Off = off };
            }
            if (J.D(msg, "ms") is { } ms)
            {
                _took.Add(ms / 1000);
                if (_took.Count > 8) _took.RemoveAt(0);
            }
            if (n == _pictureSeq && _progress.SentAt != null)
            {
                // The last picture's answer: described (or let go) now, the time counted here, sending included.
                var kept = J.B(msg, "kept") != false;
                _progress = _progress with { DoneAt = DateTime.Now, LetGo = kept ? null : J.S(msg, "why") ?? "let go" };
            }
            if (_loop != null) Shows(_progress);
        }
        Tell(slug);
    }

    /// That agent's run is over (null: every run): the next one starts afresh.
    public void RunOver(string? slug)
    {
        lock (_lock)
        {
            if (slug != null) _offFor.Remove(slug); else _offFor.Clear();
            _last = null;
            _lastOf = "";
            _sent = 0;
            _progress = new LiveFrames.Progress();
            if (_loop != null) Shows(_progress);
        }
    }

    void SayNow(string words)
    {
        if (words == Words) return;
        Words = words;
        Said?.Invoke(words);
    }

    void Tell(string slug)
    {
        string words;
        lock (_lock)
        {
            if (_offFor.TryGetValue(slug, out var off)) words = LiveFrames.OffWords(off);
            else
            {
                var typical = _took.OrderBy(x => x).Skip(_took.Count / 2).Select(x => (double?)x).FirstOrDefault();
                words = $"Sending: {_sent} {(_sent == 1 ? "picture" : "pictures")} this run"
                        + (typical is { } t ? $", each described in about {t.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)} s" : "") + ".";
            }
        }
        SayNow(words);
    }

    async Task Run(CancellationToken stop)
    {
        while (!stop.IsCancellationRequested && Wanted())
        {
            var pace = LiveFrames.FixPace(Pace());
            var began = DateTime.Now;
            bool room;
            lock (_lock)
            {
                foreach (var k in _waiting.Where(x => (began - x.Value.At).TotalSeconds >= LiveFrames.AnswerWait).Select(x => x.Key).ToList()) _waiting.Remove(k);
                room = _waiting.Count < (pace <= 0 ? 1 : LiveFrames.WaitingMost);
            }
            if (Want() is { } t && room)
            {
                bool off;
                lock (_lock) off = _offFor.ContainsKey(t.Slug);
                if (!off) await ShootOne(t, pace);
            }
            if (pace <= 0)
            {
                // The next as soon as this one was taken in (and never more than ten a second).
                while (!stop.IsCancellationRequested && Wanted() && (DateTime.Now - began).TotalSeconds < LiveFrames.AnswerWait)
                {
                    lock (_lock) if (_waiting.Count == 0) break;
                    await Task.Delay(40, stop);
                }
                await Task.Delay(100, stop);
            }
            else
            {
                await Task.Delay(TimeSpan.FromSeconds(Math.Max(0.05, pace - (DateTime.Now - began).TotalSeconds)), stop);
            }
        }
    }

    async Task ShootOne(Target t, double pace)
    {
        if (!Native.IsWindow(t.Win) || Native.IsIconic(t.Win)) return;
        var title = Native.WindowTitle(t.Win);
        using var image = await Shoot(t.Win);
        if (image == null || image.Width < 40 || image.Height < 40) return;
        // Still the window to picture? (The run may have ended, or the person taken the window, meanwhile.)
        if (Want() is not { } now || now.Slug != t.Slug || now.Win != t.Win) return;
        var k = Math.Min(1.0, LiveFrames.Side / (double)Math.Max(image.Width, image.Height));
        using var small = k < 1 ? Images.Resized(image, k) : new Bitmap(image);
        var all = Images.ToDots(small);
        var dots = all.Shrink(new Box(0, 0, all.W, all.H), Math.Max(1, all.W / LiveFrames.CompareWidth)) ?? all;
        var of = $"{t.Slug}|{t.Win}|{title}";
        byte[]? jpeg = null;
        bool unchanged;
        lock (_lock) unchanged = of == _lastOf && LiveFrames.Same(_last, dots);
        if (!unchanged) jpeg = Images.Jpeg(small, LiveFrames.Quality);
        int seq;
        lock (_lock) seq = ++_seq;
        if (!Send(LiveFrames.Frame(seq, t.Slug, t.App, title, pace, LiveFrames.FixKeep(Keep()), jpeg))) return;
        var at = DateTime.Now;
        lock (_lock)
        {
            _waiting[seq] = (at, t.Slug);
            if (!unchanged)
            {
                _last = dots;
                _lastOf = of;
                _sent++;
                var before = _progress is { SentAt: { } s, DoneAt: { } d, LetGo: null } ? (d - s).TotalSeconds : _progress.TookBefore;
                _pictureSeq = seq;
                _progress = new LiveFrames.Progress { Pictures = _sent, SentAt = at, TookBefore = before, Off = _progress.Off };
            }
            else _progress = _progress with { SameAt = at };
            Shows(_progress);
        }
        Tell(t.Slug);
    }

    public void Dispose()
    {
        lock (_lock) _stop.Cancel();
    }
}
