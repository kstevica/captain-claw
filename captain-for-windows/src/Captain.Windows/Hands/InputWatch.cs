// The person's own mouse and keyboard while agents can use this PC (the Mac's InputWatch, Overlay.swift): a click,
// a scroll or a key of theirs in the window an agent has pauses that agent at once; Esc twice stops every agent
// working here. Low-level hooks see every event, and Captain's own carry its mark, so the person's are told apart
// for sure. Only that something happened is used: no key is kept or passed on, so a password typed while the hook
// is on goes nowhere (requirement 3). The hooks are on only while agents can use this PC (requirement 9).

using System.Runtime.InteropServices;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public static class InputWatch
{
    delegate IntPtr HookProc(int code, IntPtr w, IntPtr l);

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr SetWindowsHookEx(int id, HookProc proc, IntPtr mod, uint thread);
    [DllImport("user32.dll")] static extern bool UnhookWindowsHookEx(IntPtr h);
    [DllImport("user32.dll")] static extern IntPtr CallNextHookEx(IntPtr h, int code, IntPtr w, IntPtr l);
    [DllImport("kernel32.dll")] static extern IntPtr GetModuleHandle(string? name);
    [DllImport("user32.dll")] static extern int GetMessage(out MSG m, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] static extern bool PostThreadMessage(uint thread, uint msg, IntPtr w, IntPtr l);

    [StructLayout(LayoutKind.Sequential)] struct MSG { public IntPtr hwnd; public uint message; public IntPtr w, l; public uint time; public Native.POINT pt; }
    [StructLayout(LayoutKind.Sequential)] struct KBD { public uint vk, scan, flags, time; public IntPtr extra; }
    [StructLayout(LayoutKind.Sequential)] struct MOUSE { public Native.POINT pt; public uint data, flags, time; public IntPtr extra; }

    const int WH_KEYBOARD_LL = 13, WH_MOUSE_LL = 14;
    const int WM_MOUSEMOVE = 0x200, WM_KEYDOWN = 0x100, WM_SYSKEYDOWN = 0x104, WM_LBUTTONDOWN = 0x201, WM_LBUTTONUP = 0x202, WM_RBUTTONDOWN = 0x204,
        WM_MBUTTONDOWN = 0x207, WM_MOUSEWHEEL = 0x20A, WM_MOUSEHWHEEL = 0x20E, WM_QUIT = 0x12;

    public enum Kind { Key, Click, Scroll }

    static readonly object Lock = new();
    static readonly List<WeakReference<HandsGate>> Gates = new();
    static Thread? _thread;
    static uint _threadId;
    static HookProc? _kbd, _mouse;   // kept alive while hooked
    static long _lastEsc;
    static long _lastTyped = long.MinValue / 2;
    static long _lastRealClick = long.MinValue / 2;
    static Native.POINT _lastRealClickAt;
    static volatile bool _ownButton;
    static volatile bool _ownTouch;
    static long _lastRealMove = long.MinValue / 2;

    /// Esc twice: every agent working here is stopped (the store stops them).
    public static event Action? EscTwice;

    public static bool On => _thread != null;

    /// Milliseconds since the person last pressed a key (Captain's own don't count).
    public static double MsSincePersonTyped => Environment.TickCount64 - Interlocked.Read(ref _lastTyped);

    /// A click of Captain's own is under way (its button down isn't the person's).
    public static bool OwnButtonDown => _ownButton;

    /// When the person last moved the mouse by hand (Environment.TickCount64): a drag of Captain's gives way to it.
    public static long LastRealMove => Interlocked.Read(ref _lastRealMove);

    /// A pinch of Captain's own is under way: the mouse events Windows makes of its touches aren't the person's.
    public static void OwnTouch(bool on) => _ownTouch = on;

    /// The person's last real left click: when, and where. A question of Captain's is answered only by one.
    public static (long At, int X, int Y) LastRealClick
    {
        get { lock (Lock) return (_lastRealClick, _lastRealClickAt.X, _lastRealClickAt.Y); }
    }

    public static void Add(HandsGate g)
    {
        lock (Lock)
        {
            Gates.RemoveAll(w => !w.TryGetTarget(out _));
            if (!Gates.Any(w => w.TryGetTarget(out var x) && x == g)) Gates.Add(new WeakReference<HandsGate>(g));
        }
    }

    /// Hooks on (agents can use this PC) or off.
    public static void Enable(bool on)
    {
        if (on == (_thread != null)) return;
        if (!on)
        {
            PostThreadMessage(_threadId, WM_QUIT, IntPtr.Zero, IntPtr.Zero);
            _thread?.Join(1000);
            _thread = null;
            return;
        }
        var ready = new ManualResetEventSlim();
        _thread = new Thread(() =>
        {
            _threadId = Native.GetCurrentThreadId();
            _kbd = KeyHook;
            _mouse = MouseHook;
            var mod = GetModuleHandle(null);
            var k = SetWindowsHookEx(WH_KEYBOARD_LL, _kbd, mod, 0);
            var m = SetWindowsHookEx(WH_MOUSE_LL, _mouse, mod, 0);
            ready.Set();
            while (GetMessage(out _, IntPtr.Zero, 0, 0) > 0) { }
            if (k != IntPtr.Zero) UnhookWindowsHookEx(k);
            if (m != IntPtr.Zero) UnhookWindowsHookEx(m);
        }) { IsBackground = true, Name = "Captain input watch" };
        _thread.Start();
        ready.Wait(2000);
    }

    /// Captain's own click goes down and up around *body*.
    public static void OwnClick(bool down) => _ownButton = down;

    static IntPtr KeyHook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0 && ((int)w == WM_KEYDOWN || (int)w == WM_SYSKEYDOWN))
        {
            var k = Marshal.PtrToStructure<KBD>(l);
            if (k.extra != Native.OwnInputTag)
            {
                Interlocked.Exchange(ref _lastTyped, Environment.TickCount64);
                var plain = (Native.GetAsyncKeyState(0x11) & 0x8000) == 0 && (Native.GetAsyncKeyState(0x12) & 0x8000) == 0
                            && (Native.GetAsyncKeyState(0x10) & 0x8000) == 0;
                // A repeat of a key held down comes as more key-downs: Esc held isn't Esc twice.
                Handle(Kind.Key, k.vk == 0x1B && plain, (k.flags & 0x80) != 0, default);
            }
        }
        return CallNextHookEx(IntPtr.Zero, code, w, l);
    }

    static IntPtr MouseHook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0)
        {
            var msg = (int)w;
            if (msg == WM_MOUSEMOVE)
            {
                var mv = Marshal.PtrToStructure<MOUSE>(l);
                // A move by hand: not Captain's own, not injected by anything.
                if (mv.extra != Native.OwnInputTag && (mv.flags & 1) == 0) Interlocked.Exchange(ref _lastRealMove, Environment.TickCount64);
                return CallNextHookEx(IntPtr.Zero, code, w, l);
            }
            if (msg is WM_LBUTTONDOWN or WM_RBUTTONDOWN or WM_MBUTTONDOWN or WM_MOUSEWHEEL or WM_MOUSEHWHEEL)
            {
                var m = Marshal.PtrToStructure<MOUSE>(l);
                // Windows makes mouse events of touches, marked as such: during Captain's own pinch they are its own.
                var fromTouch = ((long)m.extra & 0xFFFFFF00) == 0xFF515700;
                if (m.extra != Native.OwnInputTag && !(_ownTouch && fromTouch))
                {
                    if (msg == WM_LBUTTONDOWN && (m.flags & 1) == 0) lock (Lock) { _lastRealClick = Environment.TickCount64; _lastRealClickAt = m.pt; }
                    Handle(msg is WM_MOUSEWHEEL or WM_MOUSEHWHEEL ? Kind.Scroll : Kind.Click, false, false, m.pt);
                }
            }
        }
        return CallNextHookEx(IntPtr.Zero, code, w, l);
    }

    /// An event as a hook would pass it (the self-test feeds its own, as the person's hand).
    public static void Feed(Kind kind, bool esc = false, Native.POINT at = default)
    {
        if (kind == Kind.Key) Interlocked.Exchange(ref _lastTyped, Environment.TickCount64);
        Handle(kind, esc, false, at);
    }

    static long _lastKeyAt;

    static void Handle(Kind kind, bool esc, bool _, Native.POINT pt)
    {
        List<HandsGate> live;
        lock (Lock) live = Gates.Select(w => w.TryGetTarget(out var g) ? g : null).Where(g => g is { WorkingWindow: var h } && h != IntPtr.Zero).Cast<HandsGate>().ToList();
        if (kind == Kind.Key)
        {
            var now = Environment.TickCount64;
            // A key held down repeats: only a new press after a gap counts as a second Esc.
            var repeat = now - Interlocked.Exchange(ref _lastKeyAt, now) < 35;
            if (esc && !repeat)
            {
                if (now - Interlocked.Read(ref _lastEsc) < 700)
                {
                    Interlocked.Exchange(ref _lastEsc, 0);
                    EscTwice?.Invoke();
                    foreach (var g in live) g.Store.Stop(g.Agent);
                    return;
                }
                Interlocked.Exchange(ref _lastEsc, now);
            }
            else if (!esc) Interlocked.Exchange(ref _lastEsc, 0);
        }
        if (live.Count == 0) return;
        var how = kind == Kind.Key ? "typed" : kind == Kind.Scroll ? "scrolled" : "clicked";
        foreach (var g in live)
            if (!g.Paused && Touches(kind, pt, g)) g.Pause(how);
    }

    /// Is this event the person working in the window the agent has?
    static bool Touches(Kind kind, Native.POINT pt, HandsGate g)
    {
        var win = g.WorkingWindow;
        if (kind == Kind.Key)
        {
            var fg = Native.GetForegroundWindow();
            if (fg == IntPtr.Zero) return false;
            var root = Native.Root(fg);
            // The window itself, or a dialog of the same app over it.
            return root == win || (Apps.PidOf(root) == g.WorkingPid && Native.GetWindow(root, 4 /* GW_OWNER */) == win);
        }
        if (!Native.GetWindowRect(win, out var r) || pt.X < r.Left || pt.X >= r.Right || pt.Y < r.Top || pt.Y >= r.Bottom) return false;
        var under = Native.WindowFromPoint(pt);
        // The topmost window under the pointer (Captain's own frame and label let clicks through, or aren't the window).
        return under != IntPtr.Zero && Native.Root(under) == win;
    }
}
