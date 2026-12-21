// The person's mouse and keyboard while they record (Recorder.cs): low-level hooks and the foreground's changes, on a
// thread of their own, passed to a worker that reads the windows. A hook only queues what happened and returns at
// once — a hook that is slow makes Windows slow.
//
// Requirement 3: a keyboard hook sees every key, a password's too. While the keyboard is in a secret field (the
// recorder found one, or the focused edit box hides its text) the hook passes on nothing of the key but that one was
// pressed; a key that types a character is never passed on as that character (RecKey.Reduce). The hooks are on only
// between Record and Stop.

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

sealed class RecordHooks : IDisposable
{
    delegate IntPtr HookProc(int code, IntPtr w, IntPtr l);
    delegate void WinEventProc(IntPtr hook, uint ev, IntPtr hwnd, int obj, int child, uint thread, uint time);

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr SetWindowsHookEx(int id, HookProc proc, IntPtr mod, uint thread);
    [DllImport("user32.dll")] static extern bool UnhookWindowsHookEx(IntPtr h);
    [DllImport("user32.dll")] static extern IntPtr CallNextHookEx(IntPtr h, int code, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] static extern IntPtr SetWinEventHook(uint min, uint max, IntPtr mod, WinEventProc proc, uint pid, uint thread, uint flags);
    [DllImport("user32.dll")] static extern bool UnhookWinEvent(IntPtr h);
    [DllImport("kernel32.dll")] static extern IntPtr GetModuleHandle(string? name);
    [DllImport("user32.dll")] static extern int GetMessage(out MSG m, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] static extern bool PostThreadMessage(uint thread, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] static extern bool GetGUIThreadInfo(uint thread, ref GUITHREADINFO info);
    [DllImport("user32.dll", EntryPoint = "GetWindowLongW")] static extern int GetWindowLong(IntPtr hwnd, int index);
    [DllImport("user32.dll")] static extern uint GetDoubleClickTime();

    [StructLayout(LayoutKind.Sequential)] struct MSG { public IntPtr hwnd; public uint message; public IntPtr w, l; public uint time; public Native.POINT pt; }
    [StructLayout(LayoutKind.Sequential)] struct KBD { public uint vk, scan, flags, time; public IntPtr extra; }
    [StructLayout(LayoutKind.Sequential)] struct MOUSE { public Native.POINT pt; public uint data, flags, time; public IntPtr extra; }
    [StructLayout(LayoutKind.Sequential)]
    struct GUITHREADINFO
    {
        public int cbSize, flags;
        public IntPtr active, focus, capture, menuOwner, moveSize, caret;
        public Native.RECT caretRect;
    }

    const int WH_KEYBOARD_LL = 13, WH_MOUSE_LL = 14;
    const int WM_KEYDOWN = 0x100, WM_KEYUP = 0x101, WM_SYSKEYDOWN = 0x104, WM_SYSKEYUP = 0x105, WM_LBUTTONDOWN = 0x201, WM_LBUTTONUP = 0x202,
        WM_QUIT = 0x12;
    const uint EVENT_SYSTEM_FOREGROUND = 3, WINEVENT_OUTOFCONTEXT = 0, WINEVENT_SKIPOWNPROCESS = 2;

    readonly Recorder _rec;
    readonly BlockingCollection<RecInput> _q = new(4096);
    readonly HashSet<uint> _held = new();
    Thread? _hooks, _worker;
    uint _hooksId;
    HookProc? _kbd, _mouse;          // kept alive while hooked
    WinEventProc? _front;
    long _lastDown = long.MinValue / 2;
    Native.POINT _lastDownAt;
    int _downs;

    RecordHooks(Recorder rec) => _rec = rec;

    /// Queued without waiting; nothing is thrown back into Windows once the recording has stopped.
    void Put(RecInput x)
    {
        try { _q.TryAdd(x); }
        catch (InvalidOperationException) { }
    }

    public static RecordHooks Start(Recorder rec)
    {
        var h = new RecordHooks(rec);
        h._worker = new Thread(h.Work) { IsBackground = true, Name = "Captain recorder" };
        h._worker.SetApartmentState(ApartmentState.MTA);
        h._worker.Start();
        var ready = new ManualResetEventSlim();
        h._hooks = new Thread(() =>
        {
            h._hooksId = Native.GetCurrentThreadId();
            h._kbd = h.KeyHook;
            h._mouse = h.MouseHook;
            h._front = h.FrontHook;
            var mod = GetModuleHandle(null);
            var k = SetWindowsHookEx(WH_KEYBOARD_LL, h._kbd, mod, 0);
            var m = SetWindowsHookEx(WH_MOUSE_LL, h._mouse, mod, 0);
            var f = SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, IntPtr.Zero, h._front, 0, 0,
                WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);
            ready.Set();
            while (GetMessage(out _, IntPtr.Zero, 0, 0) > 0) { }
            if (k != IntPtr.Zero) UnhookWindowsHookEx(k);
            if (m != IntPtr.Zero) UnhookWindowsHookEx(m);
            if (f != IntPtr.Zero) UnhookWinEvent(f);
        }) { IsBackground = true, Name = "Captain recorder hooks" };
        h._hooks.Start();
        ready.Wait(2000);
        return h;
    }

    /// Hooks off, then what was queued is taken in and the worker ends.
    public void Dispose()
    {
        if (_hooks != null)
        {
            PostThreadMessage(_hooksId, WM_QUIT, IntPtr.Zero, IntPtr.Zero);
            _hooks.Join(2000);
            _hooks = null;
        }
        _q.CompleteAdding();
        _worker?.Join(5000);
        _worker = null;
    }

    void Work()
    {
        var lastWatch = 0L;
        while (!_q.IsCompleted)
        {
            RecInput? x;
            try
            {
                if (!_q.TryTake(out x, 100)) x = null;
            }
            catch (InvalidOperationException) { break; }
            try
            {
                if (x != null) _rec.Feed(x);
                else if (Environment.TickCount64 - lastWatch > 200)
                {
                    lastWatch = Environment.TickCount64;
                    _rec.WatchFocus();           // a secret field the keyboard went into is known before its first key
                }
            }
            catch { }                            // an app that answers badly doesn't end the recording
        }
    }

    static bool Down(int vk) => (Native.GetAsyncKeyState(vk) & 0x8000) != 0;

    /// The focused window of the app in front hides what is typed in it (a classic password box).
    static bool FocusHidesText()
    {
        var info = new GUITHREADINFO { cbSize = Marshal.SizeOf<GUITHREADINFO>() };
        if (!GetGUIThreadInfo(0, ref info) || info.focus == IntPtr.Zero) return false;
        return (GetWindowLong(info.focus, -16 /* GWL_STYLE */) & 0x20 /* ES_PASSWORD */) != 0
               && Native.ClassName(info.focus).Contains("edit", StringComparison.OrdinalIgnoreCase);
    }

    IntPtr KeyHook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0)
        {
            var msg = (int)w;
            var k = Marshal.PtrToStructure<KBD>(l);
            if (msg is WM_KEYUP or WM_SYSKEYUP) _held.Remove(k.vk);
            else if (msg is WM_KEYDOWN or WM_SYSKEYDOWN && k.extra != Native.OwnInputTag && _held.Add(k.vk))
            {
                var secret = _rec.SecretFocus || FocusHidesText();
                var ctrl = Down(0x11);
                var alt = Down(0x12) || (k.flags & 0x20) != 0;
                // AltGr is Right Alt with a Left Ctrl Windows adds: it types a character, it is no shortcut.
                var altGr = Down(0xA5) && Down(0xA2);
                var typed = !secret && (ctrl || alt) ? (char)(Native.MapVirtualKey(k.vk, 2 /* MAPVK_VK_TO_CHAR */) & 0x7FFF) : '\0';
                if (RecKey.Reduce((int)k.vk, ctrl, alt, Down(0x10), Down(0x5B) || Down(0x5C), altGr, secret, typed) is { } key)
                    Put(new RecInput.Key(key));
            }
        }
        return CallNextHookEx(IntPtr.Zero, code, w, l);
    }

    IntPtr MouseHook(int code, IntPtr w, IntPtr l)
    {
        if (code >= 0 && (int)w is WM_LBUTTONDOWN or WM_LBUTTONUP)
        {
            var m = Marshal.PtrToStructure<MOUSE>(l);
            var count = 1;
            if ((int)w == WM_LBUTTONDOWN && m.extra != Native.OwnInputTag)
            {
                var now = Environment.TickCount64;
                var nearX = Native.GetSystemMetrics(36 /* SM_CXDOUBLECLK */) / 2 + 1;
                var nearY = Native.GetSystemMetrics(37 /* SM_CYDOUBLECLK */) / 2 + 1;
                _downs = now - _lastDown <= GetDoubleClickTime() && Math.Abs(m.pt.X - _lastDownAt.X) <= nearX
                         && Math.Abs(m.pt.Y - _lastDownAt.Y) <= nearY ? _downs + 1 : 1;
                _lastDown = now;
                _lastDownAt = m.pt;
                count = _downs;
            }
            if (RecInput.Mouse((int)w, m.pt.X, m.pt.Y, m.extra, count) is { } x) Put(x);
        }
        return CallNextHookEx(IntPtr.Zero, code, w, l);
    }

    void FrontHook(IntPtr hook, uint ev, IntPtr hwnd, int obj, int child, uint thread, uint time)
    {
        if (hwnd != IntPtr.Zero && obj == 0) Put(new RecInput.Front(hwnd));
    }
}
