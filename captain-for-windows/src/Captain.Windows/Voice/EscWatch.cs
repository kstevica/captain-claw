// Esc, while Captain speaks (the Mac's Speaker key monitors): a low-level keyboard hook that is on only while a line is
// being said. Only Esc going down is looked at, and only that it was pressed: no other key is kept or passed on
// (requirement 3). Captain's own keys carry its mark and don't count. In Captain's own windows the Esc that quiets the
// voice does only that: it doesn't also close the panel.

using System.Runtime.InteropServices;

namespace Captain.Windows.Voice;

public sealed class EscWatch : IDisposable
{
    /// A key going down, as the hook saw it (the self-test makes its own).
    public readonly record struct Press(int Vk, bool Repeat, bool Ours);

    public const int VK_ESCAPE = 0x1B;

    readonly Action<Press> _pressed;
    readonly SynchronizationContext? _ui = SynchronizationContext.Current;
    Thread? _thread;
    uint _threadId;
    IntPtr _hook;
    HookProc? _proc;
    bool _escDown;

    /// *pressed* runs on the thread this was made on.
    public EscWatch(Action<Press> pressed) => _pressed = pressed;

    public bool On => _thread != null;

    public void Start()
    {
        if (_thread != null) return;
        var ready = new ManualResetEventSlim();
        _thread = new Thread(() =>
        {
            _threadId = GetCurrentThreadId();
            _proc = Hook;
            _hook = SetWindowsHookEx(WH_KEYBOARD_LL, _proc, GetModuleHandle(null), 0);
            ready.Set();
            while (GetMessage(out _, IntPtr.Zero, 0, 0) > 0) { }
            if (_hook != IntPtr.Zero) UnhookWindowsHookEx(_hook);
            _hook = IntPtr.Zero;
        }) { IsBackground = true, Name = "Captain Esc" };
        _thread.Start();
        ready.Wait(2000);
    }

    public void Stop()
    {
        if (_thread == null) return;
        PostThreadMessage(_threadId, WM_QUIT, IntPtr.Zero, IntPtr.Zero);
        _thread.Join(2000);
        _thread = null;
        _escDown = false;
    }

    public void Dispose() => Stop();

    IntPtr Hook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0)
        {
            var vk = Marshal.ReadInt32(l);
            if (vk == VK_ESCAPE)
            {
                var down = (uint)w is WM_KEYDOWN or WM_SYSKEYDOWN;
                if (!down) _escDown = false;
                else
                {
                    var extra = Marshal.ReadIntPtr(l, 16);
                    var press = new Press(vk, _escDown, extra == Native.OwnInputTag);
                    _escDown = true;
                    if (_ui == null) _pressed(press);
                    else _ui.Post(_ => _pressed(press), null);
                    if (!press.Repeat && !press.Ours && Ours(Native.GetForegroundWindow())) return 1;
                }
            }
        }
        return CallNextHookEx(_hook, code, w, l);
    }

    static bool Ours(IntPtr window)
    {
        GetWindowThreadProcessId(window, out var pid);
        return pid == (uint)Environment.ProcessId;
    }

    delegate IntPtr HookProc(int code, IntPtr w, IntPtr l);

    [StructLayout(LayoutKind.Sequential)]
    struct MSG { public IntPtr hwnd; public uint message; public IntPtr wParam, lParam; public uint time; public int x, y; }

    const int WH_KEYBOARD_LL = 13;
    const uint WM_KEYDOWN = 0x100, WM_SYSKEYDOWN = 0x104, WM_QUIT = 0x12;

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr SetWindowsHookEx(int id, HookProc proc, IntPtr mod, uint thread);
    [DllImport("user32.dll")] static extern bool UnhookWindowsHookEx(IntPtr hook);
    [DllImport("user32.dll")] static extern IntPtr CallNextHookEx(IntPtr hook, int code, IntPtr w, IntPtr l);
    [DllImport("kernel32.dll")] static extern IntPtr GetModuleHandle(string? name);
    [DllImport("user32.dll")] static extern int GetMessage(out MSG msg, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] static extern bool PostThreadMessage(uint thread, uint msg, IntPtr w, IntPtr l);
    [DllImport("kernel32.dll")] static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
}
