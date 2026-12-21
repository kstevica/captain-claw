// Going live (the Mac's GoLive, GoLive.swift): a stream of the window an agent is working, with Captain's panel in
// a corner and Captain's voice, to Twitch, YouTube, Facebook or an address of the person's own. Off until the person
// starts it; the stream key is kept in Windows' Credential Manager and never shown or said.
//
// Which window: the one an agent is working, and it stays on that one between the agent's steps; the app Captain's
// panel is about when the person has chosen it since. Never anything else: a stream doesn't follow the person to
// another app by itself. Looked at again every second; the panel's picture every 0.3 s.
//
// Captain's voice comes into the stream as Windows plays it (this process's own sound, taken apart as an app's is),
// so whatever Captain says is said in the stream too, at the volume the person hears it.

using Captain.Core;
using Captain.Core.Stream;
using Captain.Windows;
using Captain.Windows.Hands;
using Captain.Windows.Stream;
using Captain.Windows.Voice;

namespace CaptainForWindows;

sealed class GoLive
{
    public enum States { Off, Starting, Live, Ending }

    public States State { get; private set; } = States.Off;
    /// Why it didn't start, or why it ended by itself.
    public string? Problem { get; private set; }
    public bool MicOn { get; private set; }
    /// How it stands, for the panel's line.
    public string Status { get; private set; } = "";
    public bool IsLive => State == States.Live;
    public bool On => State is States.Live or States.Starting;
    public event Action? Changed;

    /// The window an agent is working now…
    public Func<GoLiveRules.Target?> Working = () => null;
    /// …and the app Captain's panel is about, with when the person chose it.
    public Func<(GoLiveRules.Target Target, DateTime At)?> Picked = () => null;
    /// Captain's panel (zero while it is hidden).
    public Func<IntPtr> Panel = () => IntPtr.Zero;
    public Func<Prefs> Prefs = () => new Prefs();

    readonly SynchronizationContext _ui;
    StagePipe? _pipe;
    WaveMic? _mic;
    AppSound? _voice;
    StageCapture? _panelCapture;
    long _panelShown = -1;
    GoLiveRules.Choice _choice = new();
    System.Threading.Timer? _follow, _overlay;
    DateTime _since;
    long _lastBytes;
    double _rate;
    string _showing = "";
    int _following;

    readonly int _uiThread;

    public GoLive()
    {
        _ui = SynchronizationContext.Current ?? new SynchronizationContext();
        _uiThread = Environment.CurrentManagedThreadId;
    }

    void OnUi(Action a) => _ui.Post(_ => a(), null);

    /// What the app's windows know, asked on their own thread (the hooks above read windows' state).
    T Ask<T>(Func<T> f)
    {
        if (Environment.CurrentManagedThreadId == _uiThread) return f();
        T got = default!;
        _ui.Send(_ => got = f(), null);
        return got;
    }

    void Tell()
    {
        try { Changed?.Invoke(); } catch { }
    }

    /// Where a stream would go, as it is set now; null with what is missing, in words.
    public static (StreamTarget? Target, string? Missing) Destination(Prefs prefs)
    {
        var service = StreamService.Of(prefs.StreamService);
        var key = Secrets.Get(service.KeyName) ?? "";
        return GoLiveRules.Destination(service, prefs.StreamAddress, key);
    }

    /// The line about a stream that ended is put away.
    public void Forget()
    {
        Problem = null;
        Tell();
    }

    public void Toggle()
    {
        switch (State)
        {
            case States.Off: Start(); break;
            case States.Live or States.Starting: Stop(); break;
        }
    }

    public void Start()
    {
        if (State != States.Off) return;
        Problem = null;
        var prefs = Prefs();
        var (dest, missing) = Destination(prefs);
        if (dest == null)
        {
            Problem = missing;
            Tell();
            return;
        }
        var size = Stage.SizeOf(prefs.StreamSize);
        var p = StagePipe.Make(dest, size, prefs.StreamFps, prefs.StreamKbps, false, out var problem);
        if (p == null)
        {
            Problem = problem;
            Tell();
            return;
        }
        Run(p, dest.Host);
    }

    /// *p* is started and followed (a check hands in one of its own).
    public void Run(StagePipe p, string host)
    {
        var prefs = Prefs();
        p.Mixer.SetGain(StageSource.App, prefs.StreamAppSound ? 1 : 0);
        p.Live += () => OnUi(() => WentLive(p));
        p.Ended += why => OnUi(() => Ended(p, why));
        _pipe = p;
        State = States.Starting;
        Status = $"Connecting to {host}…";
        Tell();
        p.Start();
    }

    public void Stop()
    {
        if (State is not (States.Live or States.Starting) || _pipe is not { } p) return;
        State = States.Ending;
        Status = "Ending the stream…";
        Tidy();
        Tell();
        Task.Run(p.Stop).ContinueWith(_ => OnUi(() =>
        {
            if (_pipe == p) _pipe = null;
            State = States.Off;
            Status = "";
            Tell();
        }));
    }

    /// The person's microphone into the stream, or out of it. Only while a stream is on.
    public void ToggleMic()
    {
        if (State != States.Live || _pipe is not { } p) return;
        if (_mic != null)
        {
            _mic.Close();
            _mic = null;
            MicOn = false;
            p.Mixer.Clear(StageSource.Mic);
            Tell();
            return;
        }
        var m = new WaveMic(StageMixer.Rate);
        try
        {
            m.Open(s => p.Mixer.Push(StageSource.Mic, Pcm.Stereo48k(s.Samples, s.Samples, s.Rate)));
            _mic = m;
            MicOn = true;
        }
        catch (Exception e) { Problem = e.Message; }
        Tell();
    }

    // ── while it is on ──

    void WentLive(StagePipe p)
    {
        if (_pipe != p || State != States.Starting) return;
        State = States.Live;
        _since = DateTime.UtcNow;
        _lastBytes = 0;
        _rate = 0;
        _showing = "";
        _choice = new GoLiveRules.Choice();
        if (Prefs().StreamVoice) _voice = AppSound.Open(Environment.ProcessId, s => p.Mixer.Push(StageSource.Voice, s), out _);
        _follow = new System.Threading.Timer(_ => Follow(p), null, 0, 1000);
        _overlay = new System.Threading.Timer(_ => Overlay(p), null, 0, 300);
        Tell();
    }

    void Ended(StagePipe p, string why)
    {
        if (_pipe != p || State == States.Ending) return;
        Tidy();
        Problem = why;
        State = States.Ending;
        Tell();
        Task.Run(p.Stop).ContinueWith(_ => OnUi(() =>
        {
            if (_pipe == p) _pipe = null;
            State = States.Off;
            Status = "";
            Tell();
        }));
    }

    void Tidy()
    {
        _follow?.Dispose();
        _overlay?.Dispose();
        _follow = _overlay = null;
        _mic?.Close();
        _mic = null;
        MicOn = false;
        _voice?.Dispose();
        _voice = null;
        _panelCapture?.Dispose();
        _panelCapture = null;
        _panelShown = -1;
    }

    /// Which window is shown follows the agent (or the app in hand): looked at again every second.
    void Follow(StagePipe p)
    {
        if (Interlocked.Exchange(ref _following, 1) == 1) return;
        try
        {
            if (_pipe != p || State != States.Live) return;
            var (working, picked, prefs) = Ask(() => (Working(), Picked(), Prefs()));
            var want = GoLiveRules.Choose(working, picked, _choice);
            var win = want == null ? IntPtr.Zero : want.Window != IntPtr.Zero && Native.IsWindow(want.Window) ? want.Window : Apps.WindowsOf(want.Pid).FirstOrDefault();
            if (win != IntPtr.Zero && (Native.IsIconic(win) || !Native.IsWindowVisible(win))) win = IntPtr.Zero;
            p.Show(win, want?.Pid ?? 0, prefs.StreamAppSound);
            var showing = win == IntPtr.Zero ? "" : want!.Name;
            var bytes = p.Sent;
            var now = (bytes - _lastBytes) * 8 / 1_000_000.0;
            _lastBytes = bytes;
            _rate = _rate == 0 ? now : _rate * 0.6 + now * 0.4;
            var words = GoLiveRules.Words((DateTime.UtcNow - _since).TotalSeconds, _rate, (int)p.Dropped, showing);
            OnUi(() =>
            {
                if (_pipe != p || State != States.Live) return;
                _showing = showing;
                Status = words;
                Tell();
            });
        }
        catch { }
        finally { Interlocked.Exchange(ref _following, 0); }
    }

    /// Captain's panel in a corner of the stream, as it looks now.
    void Overlay(StagePipe p)
    {
        try
        {
            var (prefs, panelNow) = Ask(() => (Prefs(), Panel()));
            var panel = prefs.StreamOverlay ? panelNow : IntPtr.Zero;
            if (panel == IntPtr.Zero || !Native.IsWindowVisible(panel) || Native.IsIconic(panel))
            {
                if (_panelCapture != null)
                {
                    _panelCapture.Dispose();
                    _panelCapture = null;
                    _panelShown = -1;
                    p.Overlay(null, 0, 0, prefs.StreamOverlayCorner, prefs.StreamOverlayShare);
                }
                return;
            }
            if (_panelCapture == null || _panelCapture.Window != panel || _panelCapture.Closed)
            {
                _panelCapture?.Dispose();
                _panelCapture = StageCapture.Open(panel, 4, out _);
                _panelShown = -1;
            }
            if (_panelCapture?.Last is not { } shot || shot.Number == _panelShown) return;
            _panelShown = shot.Number;
            var part = shot.Part;
            var tight = new byte[part.W * part.H * 4];
            for (var y = 0; y < part.H; y++)
                Buffer.BlockCopy(shot.Pixels, (part.Y + y) * shot.Stride + part.X * 4, tight, y * part.W * 4, part.W * 4);
            p.Overlay(tight, part.W, part.H, prefs.StreamOverlayCorner, prefs.StreamOverlayShare);
        }
        catch { }
    }
}
