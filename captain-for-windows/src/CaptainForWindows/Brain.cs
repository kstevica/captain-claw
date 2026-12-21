// The ask, from the key to the answer: what was captured, the task, sending, following the run, follow-ups,
// pairing. Port of the ask side of Captain.swift; the words are the Mac app's. Lives on the UI thread: every
// change happens there and is announced with Changed.

using System.Diagnostics;
using Captain.Core;
using Captain.Windows;

namespace CaptainForWindows;

enum Phase { Idle, Capturing, Compose, Sending, Running, Finished }

sealed class Brain
{
    public readonly Prefs Prefs;
    public readonly DeckClient Deck = new();
    public readonly string Label = Ask.Label(Home.Machine);
    public readonly Foreground Front = new((uint)Environment.ProcessId);

    public event Action? Changed;
    public void Notify() => Changed?.Invoke();

    // Hooks the windows set.
    public Action<Native.POINT, bool>? ShowPanel;   // where, and whether to take the keyboard
    public Action? FocusPanel;
    public Action? HidePanel;
    public Action<string>? OpenSettings;            // the page

    public Brain()
    {
        Prefs = Prefs.Load(Home.PrefsPath);
        Deck.Version = Home.Version;
        Deck.Base = Prefs.CleanDeckUrl(Home.DeckOverride) ?? Prefs.DeckUrl;
        Deck.Token = Home.TokenOverride ?? (Deck.Base.Length > 0 ? Secrets.Get(Deck.Base) : null);
    }

    public void SavePrefs()
    {
        try { Prefs.Save(Home.PrefsPath); } catch { }
        PrefsSaved?.Invoke();
    }

    /// A setting changed (the live view starts or stops with it).
    public event Action? PrefsSaved;

    // ── Who and what to send to ──

    public MeInfo? Me;
    public string? MeError;
    public bool LoadingMe;
    public Agent? Agent;
    public List<ScreenAction> Actions = Ask.Actions(null);
    public bool Connected => Deck.Connected;

    public async Task RefreshMe()
    {
        if (!Deck.Connected) { Me = null; Notify(); return; }
        LoadingMe = true;
        Notify();
        try
        {
            var me = await Deck.MeAsync();
            Me = me;
            MeError = null;
            var saved = Agent?.slug ?? Prefs.AgentSlug;
            Agent = Ask.DefaultAgent(me.agents, saved);
            Actions = Ask.Actions(me);
        }
        catch (DeckError e) when (e.Status == 401)
        {
            // The deck forgot this PC (disconnected from Flight Deck): its token is no good any more.
            ForgetToken();
            MeError = "Flight Deck doesn't know this PC any more — connect it again.";
        }
        catch (Exception e) { MeError = e.Message; }
        finally
        {
            LoadingMe = false;
            Notify();
        }
    }

    public void Choose(Agent a)
    {
        Agent = a;
        Prefs.AgentSlug = a.slug;
        SavePrefs();
        Notify();
    }

    // ── Pairing ──

    public string ConnectState = "";     // "", asking, waiting
    public string? PairCode;
    public string? ConnectNote;          // what the Flight Deck page says in orange
    public string? ApproveUrl;
    CancellationTokenSource? _pairing;
    public Action<string>? PairCodeShown;  // for the self-test

    public async Task Connect()
    {
        var url = Prefs.CleanDeckUrl(Deck.Base);
        if (url == null) { ConnectNote = "Type the Flight Deck address first (like http://localhost:25080)."; Notify(); return; }
        _pairing?.Cancel();
        var cts = _pairing = new CancellationTokenSource();
        ConnectState = "asking";
        ConnectNote = "Asking Flight Deck…";
        PairCode = null;
        Notify();
        try
        {
            Deck.Base = url;
            var start = await Deck.PairStartAsync(Label);
            if (cts.IsCancellationRequested) return;
            PairCode = start.code;
            ConnectState = "waiting";
            ApproveUrl = url + start.approve_path;
            ConnectNote = "Approve the code in the browser window that opened.";
            Notify();
            PairCodeShown?.Invoke(start.code);
            if (!Home.NoBrowser) OpenUrl(ApproveUrl);
            var until = DateTime.UtcNow + TimeSpan.FromSeconds(Math.Max(60, start.expires_in));
            while (DateTime.UtcNow < until && !cts.IsCancellationRequested)
            {
                await Task.Delay(TimeSpan.FromSeconds(Math.Max(1, start.interval)), cts.Token);
                PairPoll poll;
                try { poll = await Deck.PairPollAsync(start.pair_id); } catch (DeckError) { continue; }
                if (poll.status == "pending") continue;
                if (poll.status == "approved" && !string.IsNullOrEmpty(poll.token))
                {
                    Deck.Token = poll.token;
                    if (!Home.NoBrowser) Secrets.Set(url, poll.token);
                    ConnectNote = null;
                    break;
                }
                ConnectNote = poll.status == "denied" ? "Turned away in Flight Deck." : "The code expired — press Connect again.";
                break;
            }
            if (!Deck.Connected && ConnectNote == "Approve the code in the browser window that opened.")
                ConnectNote = "The code expired — press Connect again.";
        }
        catch (OperationCanceledException) { return; }
        catch (Exception e) { ConnectNote = e.Message; }
        finally
        {
            if (_pairing == cts) { ConnectState = ""; PairCode = null; }
            Notify();
        }
        if (Deck.Connected) await RefreshMe();
    }

    public void CancelPairing()
    {
        _pairing?.Cancel();
        ConnectState = "";
        PairCode = null;
        ConnectNote = null;
        Notify();
    }

    public async Task Disconnect()
    {
        await Deck.DisconnectAsync();
        ForgetToken();
        Me = null;
        Agent = null;
        MeError = null;
        Notify();
    }

    void ForgetToken()
    {
        try { if (Deck.Base.Length > 0) Secrets.Delete(Deck.Base); } catch { }
        Deck.Token = null;
    }

    /// The address changed in Settings: that deck's own token, and no pairing for the old one.
    public async Task SetDeck(string text)
    {
        var url = Prefs.CleanDeckUrl(text);
        if (url == null || url == Deck.Base) return;
        _pairing?.Cancel();
        ConnectState = "";
        PairCode = null;
        ConnectNote = null;
        Prefs.DeckUrl = url;
        SavePrefs();
        Deck.Base = url;
        Deck.Token = Secrets.Get(url);
        Me = null;
        Agent = null;
        Notify();
        await RefreshMe();
    }

    public static void OpenUrl(string url)
    {
        try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
    }

    // ── The ask ──

    public Phase Phase = Phase.Idle;
    public ScreenCapture? Capture;
    public bool UseScreen, UseSelection, UsePointer, UseShot;
    public string Typed = "";   // the task box
    public string? Error;
    public string? Folder;
    public readonly List<Exchange> History = new();
    public RunFollow? Run;
    public string FollowUp = "";
    public string? Flash;
    public IntPtr SourceWindow;
    readonly List<string> _addedLate = new();
    CancellationTokenSource? _poll;

    public bool Busy => Phase is Phase.Sending or Phase.Running;

    /// The key was held (or the icon clicked): read the screen and open the panel.
    public async void Trigger(bool held)
    {
        if (Busy || Phase == Phase.Capturing)
        {
            ShowPanel?.Invoke(Cursor(), true);
            return;
        }
        var target = Front.Target();
        // A click on the tray icon took the front: give it back, so the app's selection can still be copied.
        if (!held && target != IntPtr.Zero && Native.Root(Native.GetForegroundWindow()) != target) Native.TakeFront(target);
        var pointer = Cursor();
        ResetRun();
        Capture = null;
        Typed = "";
        Error = null;
        SourceWindow = target;
        Phase = Phase.Capturing;
        // The whole screen as it is, before Captain's own window covers part of it.
        var screen = Prefs.Screenshot == "screen" ? ScreenReader.ScreenUnder(pointer) : null;
        Notify();
        ShowPanel?.Invoke(pointer, false);   // not the keyboard yet: Ctrl+C must still reach the app
        var ui = System.Windows.Threading.Dispatcher.CurrentDispatcher;
        var opt = new CaptureOptions
        {
            WindowText = Prefs.WindowText, Pointer = Prefs.Pointer, CopyFallback = Prefs.CopyFallback,
            OcrFallback = Prefs.OcrFallback, Screenshot = Prefs.Screenshot, ScreenPicture = screen,
            CopySelection = () => ui.Invoke(Clip.CopySelection),
        };
        ScreenCapture c;
        try { c = await Task.Run(() => ScreenReader.Read(target, pointer, opt)); }
        catch (Exception e)
        {
            c = new ScreenCapture { TextFrom = "none" };
            c.Notes.Add("Couldn't read the screen: " + e.Message);
        }
        finally { screen?.Dispose(); }
        Captured(c);
    }

    void Captured(ScreenCapture c)
    {
        if (Phase != Phase.Capturing) return;
        Capture = c;
        var chips = Chips.For(c);
        UseScreen = chips.Screen;
        UseSelection = chips.Selection;
        UsePointer = chips.Pointer;
        UseShot = chips.Shot;
        Phase = Phase.Compose;
        Notify();
        FocusPanel?.Invoke();
    }

    public static Native.POINT Cursor()
    {
        Native.GetCursorPos(out var p);
        return p;
    }

    public string SourceApp => Capture?.AppName is { Length: > 0 } a ? a : "the app";

    public async Task Send(string? action = null)
    {
        if (Phase != Phase.Compose || Capture is not { } cap) return;
        if (Ask.CantSend(Connected, Me, Agent) is { } why)
        {
            Error = why;
            Notify();
            if (!Connected) OpenSettings?.Invoke("deck");
            return;
        }
        var note = Typed.Trim();
        var act = action ?? "auto";
        var chips = new Chips(UseScreen, UseSelection, UsePointer, UseShot);
        var meta = Ask.Meta(cap, chips, Agent!.slug, act, note, Label, turbo: Prefs.TurboMeta(HandsOn()));
        var parts = Ask.Parts(cap, chips);
        var label = Actions.FirstOrDefault(a => a.id == act)?.label;
        Error = null;
        Phase = Phase.Sending;
        Notify();
        try
        {
            var r = await Deck.SendAsync(meta, parts);
            LastSent = meta;
            Folder = r.folder;
            History.Clear();
            Begin(r.clip_id, Ask.Asked(note, label));
        }
        catch (Exception e)
        {
            Error = e.Message;
            Phase = Phase.Compose;
            Notify();
        }
    }

    /// What went with the last send (the self-test shows it).
    public Dictionary<string, object?>? LastSent;

    /// Whether agents can use this PC (Turbo travels with a request only then), and where the live view stands: the
    /// tray app's to say.
    public Func<bool> HandsOn = () => false;
    public Func<LiveFrames.Progress?> LiveNow = () => null;

    public async Task SendFollowUp()
    {
        var note = FollowUp.Trim();
        if (note.Length == 0 || Folder == null || Agent == null || Phase != Phase.Finished || Run == null) return;
        var cap = Capture ?? new ScreenCapture();
        var meta = Ask.FollowUp(Agent.slug, note, Label, Folder, cap.AppName, cap.WindowTitle, turbo: Prefs.TurboMeta(HandsOn()));
        History.Add(new Exchange(Run.Asked, Run.Answer.Length == 0 ? Run.Error ?? "" : Run.Answer, Run.Answer.Length == 0, Run.Receipt));
        FollowUp = "";
        Phase = Phase.Sending;
        Notify();
        try
        {
            var r = await Deck.SendAsync(meta, []);
            LastSent = meta;
            Begin(r.clip_id, note);
        }
        catch (Exception e)
        {
            Run.Error = e.Message;
            Phase = Phase.Finished;
            Notify();
        }
    }

    /// What the person writes while the agent works goes into its turn: it reads it at its next step.
    public async Task AddToRun()
    {
        var text = FollowUp.Trim();
        if (text.Length == 0 || Phase != Phase.Running || Run is not { } run) return;
        if (run.StopAsked) { Say("It is stopping — send that once it has."); return; }
        FollowUp = "";
        Notify();
        try
        {
            var r = await Deck.SayAsync(run.ClipId, text);
            if (Run != run) return;
            if (r.taken == "over")
            {
                if (Phase == Phase.Running) _addedLate.Add(text);
                else NotRead([text], sends: true);
            }
        }
        catch (DeckError e)
        {
            if (Run != run) return;
            FollowUp = FollowUp.Length == 0 ? text : text + " " + FollowUp;   // nothing of theirs is lost
            Say(e.Status == 404 && e.Message == "Not Found" || e.Status == 405
                ? "Your Flight Deck needs an update to take a message while an agent works."
                : e.Message);
        }
    }

    void NotRead(List<string> texts, bool sends)
    {
        var text = string.Join("\n", texts).Trim();
        if (text.Length == 0) return;
        var typed = FollowUp.Trim();
        FollowUp = typed.Length == 0 ? text : text + "\n" + typed;
        if (sends && typed.Length == 0 && Phase == Phase.Finished && Run?.Error == null && Folder != null)
            _ = SendFollowUp();
        else Say("It ended before it read what you added — it is in the box.");
    }

    async void Say(string text)
    {
        Flash = text;
        Notify();
        await Task.Delay(4000);
        if (Flash == text) { Flash = null; Notify(); }
    }

    void Begin(string id, string asked)
    {
        _poll?.Cancel();
        var run = Run = new RunFollow { ClipId = id, Asked = asked, StartedAt = DateTimeOffset.Now };
        _addedLate.Clear();
        Phase = Phase.Running;
        Notify();
        var cts = _poll = new CancellationTokenSource();
        _ = Follow(run, cts.Token);
    }

    async Task Follow(RunFollow run, CancellationToken stop)
    {
        var misses = 0;
        while (!stop.IsCancellationRequested && Run == run)
        {
            try
            {
                var r = await Deck.RunAsync(run.ClipId, run.Next);
                if (stop.IsCancellationRequested || Run != run) return;
                misses = 0;
                run.Apply(r, DateTimeOffset.Now);
                if (r.done)
                {
                    Phase = Phase.Finished;
                    var left = run.Unsaid.Concat(_addedLate).ToList();
                    _addedLate.Clear();
                    Notify();
                    NotRead(left, sends: r.status == "done" && !run.StopAsked);
                    return;
                }
                Notify();
            }
            catch (Exception e)
            {
                if (++misses > 10)
                {
                    run.Error = e.Message;
                    Phase = Phase.Finished;
                    Notify();
                    return;
                }
            }
            try { await Task.Delay(700, stop); } catch (OperationCanceledException) { return; }
        }
    }

    public void Stop()
    {
        if (Run is not { } run) return;
        run.StopAsked = true;
        Notify();
        _ = Deck.StopAsync(run.ClipId);
    }

    void ResetRun()
    {
        _poll?.Cancel();
        _poll = null;
        Run = null;
        Folder = null;
        History.Clear();
        FollowUp = "";
        Flash = null;
        _addedLate.Clear();
    }

    /// Esc: the panel goes; the run goes on.
    public void Close() => HidePanel?.Invoke();

    // ── After the answer ──

    public bool CanPaste => Run is { Answer.Length: > 0 } && SourceWindow != IntPtr.Zero && Native.IsWindow(SourceWindow);

    public string PasteTarget => Capture?.AppName is { Length: > 0 } a ? a : "the app";

    public async Task PasteBack()
    {
        if (!CanPaste || Run == null) return;
        var text = Run.Answer;
        HidePanel?.Invoke();
        await Clip.PasteInto(SourceWindow, text);
    }

    public void CopyAnswer()
    {
        if (Run is { Answer.Length: > 0 } run) Clip.SetText(run.Answer);
    }

    public string About => Capture == null ? "" : Capture.WindowTitle.Length > 0 && Capture.WindowTitle != Capture.AppName
        ? $"{Capture.AppName} — {Capture.WindowTitle}" : Capture.AppName;

    public string LogText()
    {
        if (Run is not { } r) return "";
        return RunLog.Text(r.Asked, r.Events, r.Times, r.StartedAt, Agent?.name ?? "", About, r.Answer,
            r.Receipt?.text, r.Error, Phase == Phase.Running, DateTimeOffset.Now);
    }

    public void CopyLog() => Clip.SetText(LogText());

    public async Task NewTopic()
    {
        if (Agent == null) return;
        try { await Deck.NewTopicAsync(Agent.slug); Say($"A new topic with {Agent.name}."); }
        catch (Exception e) { Say(e.Message); }
    }

    /// A file the agent made: into Downloads\Captain, then opened.
    public async Task OpenFile(RunFile f)
    {
        if (Run == null) return;
        try
        {
            var data = await Deck.FileAsync(Run.ClipId, f.path);
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads", "Captain");
            Directory.CreateDirectory(dir);
            var name = Path.GetFileName(f.path.Replace('/', Path.DirectorySeparatorChar));
            var path = Path.Combine(dir, name.Length == 0 ? "file" : name);
            await File.WriteAllBytesAsync(path, data);
            OpenUrl(path);
        }
        catch (Exception e) { Say(e.Message); }
    }
}
