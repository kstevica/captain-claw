// The ask key on Windows: a low-level keyboard hook feeding HoldLogic (Captain.Core), which holds the rules.
// The hook sees every key, typed passwords included: it keeps nothing but whether the chosen key is down, never
// which other key was pressed. Captain's own injected keys are ignored. It runs on a thread of its own, so a busy
// window can't slow the person's typing; the events come on that thread.

using System.Diagnostics;
using System.Runtime.InteropServices;
using Captain.Core;

namespace Captain.Windows;

public sealed class HoldKey : IDisposable
{
    readonly HoldLogic _logic = new();
    readonly Stopwatch _clock = Stopwatch.StartNew();

    /// The key to hold, as a virtual-key code (0: off).
    public int Key { get => _logic.Key; set => _logic.Key = value; }

    public TimeSpan Hold { get => _logic.Hold; set => _logic.Hold = value; }

    /// The key went down alone (true), or was let go early or spoiled by another key (false).
    public event Action<bool>? Holding;

    /// Held long enough: ask.
    public event Action? Fired;

    /// Let go after it fired.
    public event Action? Released;

    /// 0…1 while it's held.
    public double Progress => _logic.Progress(_clock.Elapsed);

    delegate IntPtr HookProc(int code, IntPtr w, IntPtr l);

    [StructLayout(LayoutKind.Sequential)]
    struct KBDLLHOOKSTRUCT { public uint vkCode, scanCode, flags, time; public IntPtr dwExtraInfo; }

    [StructLayout(LayoutKind.Sequential)]
    struct MSG { public IntPtr hwnd; public uint message; public IntPtr wParam, lParam; public uint time; public int x, y; }

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr SetWindowsHookEx(int id, HookProc proc, IntPtr mod, uint thread);
    [DllImport("user32.dll")] static extern bool UnhookWindowsHookEx(IntPtr hook);
    [DllImport("user32.dll")] static extern IntPtr CallNextHookEx(IntPtr hook, int code, IntPtr w, IntPtr l);
    [DllImport("kernel32.dll")] static extern IntPtr GetModuleHandle(string? name);
    [DllImport("user32.dll")] static extern int GetMessage(out MSG msg, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] static extern bool PostThreadMessage(uint thread, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] static extern IntPtr SetTimer(IntPtr hwnd, IntPtr id, uint ms, IntPtr proc);
    [DllImport("user32.dll")] static extern bool KillTimer(IntPtr hwnd, IntPtr id);
    [DllImport("kernel32.dll")] static extern uint GetCurrentThreadId();

    const int WH_KEYBOARD_LL = 13;
    const uint WM_KEYDOWN = 0x100, WM_SYSKEYDOWN = 0x104, WM_TIMER = 0x113, WM_QUIT = 0x12;
    const uint LLKHF_INJECTED = 0x10;

    Thread? _thread;
    uint _threadId;
    IntPtr _hook, _timer;
    HookProc? _proc;   // kept alive while hooked

    public bool Running => _thread != null;

    /// Hooks the keyboard. Only while a key is set: with the key off, nothing listens.
    public void Start()
    {
        if (_thread != null || Key == 0) return;
        var ready = new ManualResetEventSlim();
        _thread = new Thread(() =>
        {
            _threadId = GetCurrentThreadId();
            _proc = Hook;
            _hook = SetWindowsHookEx(WH_KEYBOARD_LL, _proc, GetModuleHandle(null), 0);
            ready.Set();
            while (GetMessage(out var msg, IntPtr.Zero, 0, 0) > 0)
                if (msg.message == WM_TIMER) Tick();
            StopTimer();
            if (_hook != IntPtr.Zero) UnhookWindowsHookEx(_hook);
            _hook = IntPtr.Zero;
        }) { IsBackground = true, Name = "Captain hold key" };
        _thread.Start();
        ready.Wait(2000);
    }

    public void Stop()
    {
        if (_thread == null) return;
        PostThreadMessage(_threadId, WM_QUIT, IntPtr.Zero, IntPtr.Zero);
        _thread.Join(2000);
        _thread = null;
    }

    public void Dispose() => Stop();

    IntPtr Hook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0)
        {
            var k = Marshal.PtrToStructure<KBDLLHOOKSTRUCT>(l);
            if ((k.flags & LLKHF_INJECTED) == 0) Apply(_logic.See((int)k.vkCode, (uint)w is WM_KEYDOWN or WM_SYSKEYDOWN, _clock.Elapsed));
        }
        return CallNextHookEx(_hook, code, w, l);
    }

    void Tick() => Apply(_logic.Tick(_clock.Elapsed));

    void Apply(HoldLogic.Cue cue)
    {
        switch (cue)
        {
            case HoldLogic.Cue.Started:
                if (_timer == IntPtr.Zero) _timer = SetTimer(IntPtr.Zero, IntPtr.Zero, 33, IntPtr.Zero);
                Holding?.Invoke(true);
                break;
            case HoldLogic.Cue.Cancelled:
                StopTimer();
                Holding?.Invoke(false);
                break;
            case HoldLogic.Cue.Fired:
                StopTimer();
                Fired?.Invoke();
                break;
            case HoldLogic.Cue.Released:
                Released?.Invoke();
                break;
        }
    }

    void StopTimer()
    {
        if (_timer == IntPtr.Zero) return;
        KillTimer(IntPtr.Zero, _timer);
        _timer = IntPtr.Zero;
    }
}
