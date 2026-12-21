// The stream from end to end (the Mac's StagePipe, GoLive.swift): the window's pictures and the sound in, H.264 and
// AAC made, and out to the service. One clock thread does it all at an even pace: a picture every 1/fps of a second,
// and the sound every 10 ms (as many packets as the time that passed holds, so it never drifts from the pictures).
//
// A line too slow for the stream shows as bytes waiting to be written; past three seconds of them the next pictures
// are dropped, and the first one after is one a viewer can begin with. The sound is never dropped.

using System.Diagnostics;
using System.Runtime.InteropServices;
using Captain.Core.Stream;

namespace Captain.Windows.Stream;

public sealed class StagePipe : IDisposable
{
    public const int AudioKbps = 160;

    public readonly StageMixer Mixer = new();
    readonly H264Encoder _video;
    readonly AacEncoder _sound;
    readonly RtmpConnection _rtmp;
    readonly Stage.Size _size;
    readonly int _fps, _kbps;
    readonly Canvas _canvas;
    readonly byte[] _nv12;
    readonly object _lock = new();
    readonly Stopwatch _clock = new();
    Thread? _thread;
    volatile bool _over;
    StageCapture? _capture;
    StageCapture.Shot? _still;
    long _stills;
    AppSound? _appSound;
    int _appPid;
    (byte[] Pixels, int W, int H)? _overlay;
    long _overlayNumber;
    string _corner = StageCorner.BottomRight;
    double _share = 0.3;
    byte[]? _config;
    bool _begun, _wantKey;
    long _dropped, _made, _windowPictures, _mixed, _sentPackets;
    (long Shot, long Overlay, Area Fit, Area Over)? _drawn;

    /// The service took the stream.
    public event Action? Live;
    /// It is over by itself, and why (never with the key in it).
    public event Action<string>? Ended;

    StagePipe(H264Encoder video, AacEncoder sound, StreamTarget target, Stage.Size size, int fps, int kbps, bool trustLocal)
    {
        _video = video;
        _sound = sound;
        _rtmp = new RtmpConnection(target, trustLocal);
        _size = size;
        _fps = fps;
        _kbps = kbps;
        _canvas = new Canvas(size.Width, size.Height);
        _nv12 = new byte[size.Width * size.Height * 3 / 2];
    }

    /// A pipe to *target*; null with *problem* when this PC can't make the stream.
    public static StagePipe? Make(StreamTarget target, Stage.Size size, int fps, int kbps, bool trustLocal, out string? problem)
    {
        problem = null;
        var v = H264Encoder.Make(size.Width, size.Height, fps, kbps);
        if (v == null)
        {
            problem = "Windows' H.264 encoder isn't on this PC (an N edition needs the Media Feature Pack).";
            return null;
        }
        var a = AacEncoder.Make(AudioKbps);
        if (a == null)
        {
            v.Dispose();
            problem = "Windows' AAC encoder isn't on this PC (an N edition needs the Media Feature Pack).";
            return null;
        }
        return new StagePipe(v, a, target, size, fps, kbps, trustLocal);
    }

    public long Dropped => Interlocked.Read(ref _dropped);
    public long Made => Interlocked.Read(ref _made);
    public long Sent => _rtmp.Sent;
    public long Pending => _rtmp.Pending;
    /// Pictures of the window that went into the stream.
    public long WindowPictures => Interlocked.Read(ref _windowPictures);
    public double Seconds => _clock.Elapsed.TotalSeconds;
    public bool IsLive => _rtmp.IsLive;
    public IntPtr Showing { get { lock (_lock) return _capture?.Window ?? IntPtr.Zero; } }
    public bool ShowingClosed { get { lock (_lock) return _capture?.Closed ?? false; } }
    /// Frames of the app's sound that came.
    public long AppSoundFrames { get { lock (_lock) return _appSound?.Frames ?? 0; } }

    public void Start()
    {
        _rtmp.Live += () =>
        {
            Begin();
            Live?.Invoke();
        };
        _rtmp.Ended += why =>
        {
            if (_over) return;
            _over = true;
            Ended?.Invoke(why);
        };
        _rtmp.Start();
    }

    /// *hwnd* is shown from now on (null: black), with *pid*'s sound when *appSound*; what can't be had is said.
    public string? Show(IntPtr hwnd, int pid, bool appSound)
    {
        string? problem = null;
        StageCapture? old = null, made = null;
        lock (_lock)
        {
            if (_capture?.Window == hwnd && !_capture.Closed) made = _capture;
        }
        if (made == null && hwnd != IntPtr.Zero) made = StageCapture.Open(hwnd, _fps, out problem);
        lock (_lock)
        {
            if (_capture != made)
            {
                old = _capture;
                _capture = made;
            }
        }
        old?.Dispose();
        problem ??= Hear(appSound ? pid : 0);
        return problem;
    }

    string? Hear(int pid)
    {
        AppSound? old = null, made = null;
        string? problem = null;
        lock (_lock)
        {
            if (pid == _appPid && (_appSound != null || pid == 0)) return null;
        }
        if (pid > 0) made = AppSound.Open(pid, s => Mixer.Push(StageSource.App, s), out problem);
        lock (_lock)
        {
            old = _appSound;
            _appSound = made;
            _appPid = made != null ? pid : 0;
        }
        old?.Dispose();
        Mixer.Clear(StageSource.App);
        return problem;
    }

    /// A picture to show while no window is (blue-green-red-alpha, w × h; the checks' made-up one), or none.
    public void Still(byte[]? bgra, int w, int h)
    {
        lock (_lock) _still = bgra == null ? null : new StageCapture.Shot(bgra, w * 4, new Area(0, 0, w, h), --_stills);
    }

    /// The panel's picture in a corner of the stream (blue-green-red-alpha, w × h), or none.
    public void Overlay(byte[]? bgra, int w, int h, string corner, double share)
    {
        lock (_lock)
        {
            _overlay = bgra == null || w < 2 || h < 2 ? null : (bgra, w, h);
            _overlayNumber++;
            _corner = corner;
            _share = share;
        }
    }

    public void Stop()
    {
        _over = true;
        _thread?.Join(3000);
        StageCapture? c;
        AppSound? a;
        lock (_lock)
        {
            c = _capture;
            a = _appSound;
            _capture = null;
            _appSound = null;
        }
        c?.Dispose();
        a?.Dispose();
        try { _video.Finish(); } catch { }
        try { _sound.Dispose(); } catch { }
        _rtmp.Close();
    }

    public void Dispose() => Stop();

    // ── on the clock thread ──

    void Begin()
    {
        lock (_lock)
        {
            if (_over || _thread != null) return;
            _thread = new Thread(Run) { IsBackground = true, Name = "Captain stage clock", Priority = ThreadPriority.AboveNormal };
        }
        _rtmp.Meta(Flv.Meta(_size.Width, _size.Height, _fps, _kbps, AudioKbps));
        _rtmp.Audio(Flv.AacConfig(StageMixer.Rate, 2), 0);
        _clock.Restart();
        _thread.Start();
    }

    uint Ms => (uint)_clock.ElapsedMilliseconds;

    void Run()
    {
        var timer = CreateWaitableTimerExW(IntPtr.Zero, null, HighResolution, TimerAllAccess);
        if (timer == IntPtr.Zero) timer = CreateWaitableTimerExW(IntPtr.Zero, null, 0, TimerAllAccess);
        try
        {
            long pictures = 0;
            var nextSound = 0.0;
            while (!_over)
            {
                var now = _clock.Elapsed.TotalSeconds;
                if (now >= (double)pictures / _fps)
                {
                    Picture();
                    pictures++;
                    // Far behind (the PC slept, or was busy): no catching up on pictures nobody saw.
                    if (_clock.Elapsed.TotalSeconds - (double)pictures / _fps > 1) pictures = (long)(_clock.Elapsed.TotalSeconds * _fps);
                }
                if (now >= nextSound)
                {
                    Sound();
                    nextSound = now + 0.01;
                }
                var wait = Math.Min((double)pictures / _fps, nextSound) - _clock.Elapsed.TotalSeconds;
                if (wait > 0) Sleep(timer, wait);
            }
        }
        catch (Exception e)
        {
            if (!_over)
            {
                _over = true;
                Ended?.Invoke($"The stream stopped: {e.Message.TrimEnd('.')}");
            }
        }
        finally
        {
            if (timer != IntPtr.Zero) CloseHandle(timer);
        }
    }

    static void Sleep(IntPtr timer, double seconds)
    {
        if (timer == IntPtr.Zero)
        {
            Thread.Sleep(TimeSpan.FromSeconds(seconds));
            return;
        }
        var due = -(long)(seconds * 10_000_000);      // relative, in 100 ns
        if (SetWaitableTimer(timer, ref due, 0, IntPtr.Zero, IntPtr.Zero, false)) WaitForSingleObject(timer, 1000);
        else Thread.Sleep(TimeSpan.FromSeconds(seconds));
    }

    /// The next picture of the stream. A line too slow to carry them gets fewer, then a fresh start.
    void Picture()
    {
        if (_rtmp.Pending > (long)(_kbps + AudioKbps) * 1000 / 8 * 3)
        {
            Interlocked.Increment(ref _dropped);
            _wantKey = true;
            return;
        }
        Compose();
        foreach (var f in _video.Encode(_nv12, Ms, _wantKey)) Out(f);
        _wantKey = false;
    }

    void Compose()
    {
        StageCapture.Shot? shot;
        (byte[] Pixels, int W, int H)? overlay;
        long overlayNumber;
        string corner;
        double share;
        lock (_lock)
        {
            shot = _capture?.Last ?? _still;
            overlay = _overlay;
            overlayNumber = _overlayNumber;
            corner = _corner;
            share = _share;
        }
        var fit = shot is { } s && s.Part.W >= 2 && s.Part.H >= 2 ? Stage.Fit(s.Part.W, s.Part.H, _canvas.W, _canvas.H) : Area.None;
        var over = overlay is { } o ? Stage.Overlay(o.W, o.H, _canvas.W, _canvas.H, corner, share) : Area.None;
        var now = (shot?.Number ?? 0, overlayNumber, fit, over);
        if (_drawn == now) return;              // nothing changed: the same picture again
        if (_drawn is not { } was || was.Fit != fit || was.Over != over) _canvas.Clear();
        if (shot != null && !fit.Empty)
        {
            _canvas.Draw(shot.Pixels, shot.Stride, shot.Part, fit);
            if (_drawn?.Shot != shot.Number && shot.Number > 0) Interlocked.Increment(ref _windowPictures);
        }
        if (overlay is { } ov && !over.Empty) _canvas.Draw(ov.Pixels, ov.W * 4, new Area(0, 0, ov.W, ov.H), over);
        _canvas.ToNv12(_nv12);
        _drawn = now;
    }

    void Out(H264Encoder.Frame frame)
    {
        if (frame.Key && frame.Sps != null && frame.Pps != null && Flv.AvcConfig(frame.Sps, frame.Pps) is { } c
            && (_config == null || !c.AsSpan().SequenceEqual(_config)))
        {
            _config = c;
            _rtmp.Video(c, frame.Ms);
        }
        if (_config == null || !(_begun || frame.Key)) return;
        _begun = true;
        _rtmp.Video(Flv.Video(frame.Units, frame.Key), frame.Ms);
        Interlocked.Increment(ref _made);
    }

    /// Sound goes out at its own even pace: as many packets as the time that has passed holds.
    void Sound()
    {
        var due = (long)(_clock.Elapsed.TotalSeconds * StageMixer.Rate / StageMixer.Packet);
        if (due - _mixed > 100) _mixed = due - 1;          // the PC slept: no catching up on what nobody heard
        while (_mixed < due)
        {
            _mixed++;
            foreach (var p in _sound.Encode(Mixer.Pull(StageMixer.Packet)))
            {
                _rtmp.Audio(Flv.Audio(p), (uint)(_sentPackets * StageMixer.Packet * 1000 / StageMixer.Rate));
                _sentPackets++;
            }
        }
    }

    const uint HighResolution = 0x2, TimerAllAccess = 0x1F0003;
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateWaitableTimerExW(IntPtr attrs, string? name, uint flags, uint access);
    [DllImport("kernel32.dll")] static extern bool SetWaitableTimer(IntPtr timer, ref long due, int period, IntPtr routine, IntPtr arg, bool resume);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
}
