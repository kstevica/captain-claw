// Keys, text and clicks through SendInput. On Windows they reach only the window in front (requirement 1): the
// caller makes sure that is the window meant before anything goes out. Every event carries Captain's own mark, so
// the watch on the person's input (InputWatch) never takes Captain's for theirs.

using System.Runtime.InteropServices;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public static class Input
{
    [StructLayout(LayoutKind.Sequential)]
    struct INPUT { public uint type; public InputUnion u; }

    [StructLayout(LayoutKind.Explicit)]
    struct InputUnion
    {
        [FieldOffset(0)] public MOUSEINPUT mi;
        [FieldOffset(0)] public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct MOUSEINPUT { public int dx, dy; public uint mouseData, dwFlags, time; public IntPtr dwExtraInfo; }

    [StructLayout(LayoutKind.Sequential)]
    struct KEYBDINPUT { public ushort wVk, wScan; public uint dwFlags, time; public IntPtr dwExtraInfo; }

    [DllImport("user32.dll", SetLastError = true)] static extern uint SendInput(uint n, INPUT[] inputs, int size);
    [DllImport("user32.dll")] static extern uint MapVirtualKey(uint code, uint mapType);
    [DllImport("user32.dll")] static extern short VkKeyScanEx(char ch, IntPtr layout);
    [DllImport("user32.dll")] static extern IntPtr GetKeyboardLayout(uint thread);

    const uint INPUT_MOUSE = 0, INPUT_KEYBOARD = 1;
    const uint KEYEVENTF_EXTENDEDKEY = 0x1, KEYEVENTF_KEYUP = 0x2, KEYEVENTF_UNICODE = 0x4;
    const uint MOUSEEVENTF_LEFTDOWN = 0x2, MOUSEEVENTF_LEFTUP = 0x4, MOUSEEVENTF_WHEEL = 0x800, MOUSEEVENTF_HWHEEL = 0x1000;
    const uint MOUSEEVENTF_MOVE = 0x1, MOUSEEVENTF_ABSOLUTE = 0x8000, MOUSEEVENTF_VIRTUALDESK = 0x4000;

    [DllImport("user32.dll")] static extern int GetSystemMetrics(int index);

    public const ushort VK_SHIFT = 0x10, VK_CONTROL = 0x11, VK_MENU = 0x12, VK_LWIN = 0x5B, VK_RETURN = 0x0D, VK_TAB = 0x09;

    /// Captain's mark on its own input.
    public static IntPtr Mark => Native.OwnInputTag;

    static readonly HashSet<ushort> Extended = new() { 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0x6F, 0x90 };

    static uint Send(List<INPUT> list) => list.Count == 0 ? 0 : SendInput((uint)list.Count, list.ToArray(), Marshal.SizeOf<INPUT>());

    static INPUT Key(ushort vk, bool up)
    {
        var flags = up ? KEYEVENTF_KEYUP : 0;
        if (Extended.Contains(vk)) flags |= KEYEVENTF_EXTENDEDKEY;
        return new INPUT { type = INPUT_KEYBOARD, u = new InputUnion { ki = new KEYBDINPUT {
            wVk = vk, wScan = (ushort)MapVirtualKey(vk, 0), dwFlags = flags, dwExtraInfo = Mark } } };
    }

    static INPUT Unicode(char ch, bool up) => new()
    {
        type = INPUT_KEYBOARD,
        u = new InputUnion { ki = new KEYBDINPUT { wScan = ch, dwFlags = KEYEVENTF_UNICODE | (up ? KEYEVENTF_KEYUP : 0), dwExtraInfo = Mark } },
    };

    /// The key and the modifiers one combo presses (a character with no fixed key is looked up in the keyboard
    /// layout of the window in front). Null when this keyboard has no key for it.
    public static (ushort Vk, Mods Mods)? Resolve(KeyCombo c)
    {
        if (c.Vk != 0) return (c.Vk, c.Mods);
        if (c.Char is not char ch) return null;
        var layout = GetKeyboardLayout(Native.GetWindowThreadProcessId(Native.GetForegroundWindow(), out _));
        var scan = VkKeyScanEx(ch, layout);
        if (scan == -1) return null;
        var mods = c.Mods;
        var shift = (scan >> 8) & 0xFF;
        if ((shift & 1) != 0) mods |= Mods.Shift;
        if ((shift & 2) != 0) mods |= Mods.Ctrl;
        if ((shift & 4) != 0) mods |= Mods.Alt;
        return ((ushort)(scan & 0xFF), mods);
    }

    static IEnumerable<ushort> ModKeys(Mods m)
    {
        if (m.HasFlag(Mods.Ctrl)) yield return VK_CONTROL;
        if (m.HasFlag(Mods.Alt)) yield return VK_MENU;
        if (m.HasFlag(Mods.Shift)) yield return VK_SHIFT;
        if (m.HasFlag(Mods.Win)) yield return VK_LWIN;
    }

    /// Press one combo: a plain character is typed as itself; the rest go down and up by their keys.
    public static bool Press(KeyCombo c)
    {
        if (c.Printable && c.Char is char ch)
            return Send(new List<INPUT> { Unicode(ch, false), Unicode(ch, true) }) == 2;
        if (Resolve(c) is not var (vk, mods)) return false;
        var list = new List<INPUT>();
        var held = ModKeys(mods).ToList();
        foreach (var m in held) list.Add(Key(m, false));
        list.Add(Key(vk, false));
        list.Add(Key(vk, true));
        foreach (var m in Enumerable.Reverse(held)) list.Add(Key(m, true));
        return Send(list) == list.Count;
    }

    /// Down (or up) the keys of one combo, for keys held a while.
    public static void Hold(KeyCombo c, bool down)
    {
        if (Resolve(c) is not var (vk, mods)) return;
        var list = new List<INPUT>();
        var held = ModKeys(mods).ToList();
        if (down) { foreach (var m in held) list.Add(Key(m, false)); list.Add(Key(vk, false)); }
        else { list.Add(Key(vk, true)); foreach (var m in Enumerable.Reverse(held)) list.Add(Key(m, true)); }
        Send(list);
    }

    /// Text as typing, a few characters at a time, asking before each bit whether to go on (the person's Stop, their
    /// hand on the window). A line break is Return, a tab is Tab. The count of characters sent.
    public static async Task<int> TypePaced(string text, Func<bool> goOn)
    {
        var sent = 0;
        var i = 0;
        var norm = text.Replace("\r\n", "\n").Replace('\r', '\n');
        while (i < norm.Length)
        {
            if (!goOn()) return sent;
            var list = new List<INPUT>();
            var n = 0;
            for (; i < norm.Length && n < 6; i++, n++)
            {
                var ch = norm[i];
                if (ch == '\n') { list.Add(Key(VK_RETURN, false)); list.Add(Key(VK_RETURN, true)); }
                else if (ch == '\t') { list.Add(Key(VK_TAB, false)); list.Add(Key(VK_TAB, true)); }
                else if (char.IsHighSurrogate(ch) && i + 1 < norm.Length)
                {
                    list.Add(Unicode(ch, false)); list.Add(Unicode(ch, true));
                    list.Add(Unicode(norm[i + 1], false)); list.Add(Unicode(norm[i + 1], true));
                    i++;
                }
                else { list.Add(Unicode(ch, false)); list.Add(Unicode(ch, true)); }
            }
            Send(list);
            sent += n;
            await Task.Delay(n < 6 ? 10 : 14);
        }
        return sent;
    }

    /// A left click (or a double one) where the pointer is.
    public static void Click(int times = 1)
    {
        var list = new List<INPUT>();
        for (var t = 0; t < times; t++)
        {
            list.Add(new INPUT { type = INPUT_MOUSE, u = new InputUnion { mi = new MOUSEINPUT { dwFlags = MOUSEEVENTF_LEFTDOWN, dwExtraInfo = Mark } } });
            list.Add(new INPUT { type = INPUT_MOUSE, u = new InputUnion { mi = new MOUSEINPUT { dwFlags = MOUSEEVENTF_LEFTUP, dwExtraInfo = Mark } } });
        }
        Send(list);
    }

    /// The wheel where the pointer is: notches up (negative: down), or sideways.
    public static void Wheel(int notches, bool sideways = false)
    {
        Send(new List<INPUT> { new() { type = INPUT_MOUSE, u = new InputUnion { mi = new MOUSEINPUT {
            mouseData = unchecked((uint)(notches * 120)), dwFlags = sideways ? MOUSEEVENTF_HWHEEL : MOUSEEVENTF_WHEEL, dwExtraInfo = Mark } } } });
    }

    /// The pointer moved to a point of the screen (pixels), as a mouse moves it: what is under it sees it come, and
    /// with the button held, a drag goes on.
    public static void MoveTo(int x, int y)
    {
        int vx = GetSystemMetrics(76), vy = GetSystemMetrics(77), vw = Math.Max(1, GetSystemMetrics(78)), vh = Math.Max(1, GetSystemMetrics(79));
        // Rounded up: Windows rounds the way back down, so the pointer lands on the very pixel.
        var nx = (int)Math.Ceiling((x - vx) * 65536.0 / vw);
        var ny = (int)Math.Ceiling((y - vy) * 65536.0 / vh);
        Send(new List<INPUT> { new() { type = INPUT_MOUSE, u = new InputUnion { mi = new MOUSEINPUT {
            dx = nx, dy = ny, dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, dwExtraInfo = Mark } } } });
    }

    /// The left button down (or up) where the pointer is.
    public static void Button(bool down) =>
        Send(new List<INPUT> { new() { type = INPUT_MOUSE, u = new InputUnion { mi = new MOUSEINPUT {
            dwFlags = down ? MOUSEEVENTF_LEFTDOWN : MOUSEEVENTF_LEFTUP, dwExtraInfo = Mark } } } });

    /// Keys held with the wheel (Ctrl for a zoom), down or let go.
    public static void HoldMods(Mods mods, bool down)
    {
        var keys = ModKeys(mods).ToList();
        if (!down) keys.Reverse();
        Send(keys.Select(k => Key(k, !down)).ToList());
    }

    /// Is a key that changes what a click or the wheel does (Ctrl, Alt, Shift, the Windows key) held down by hand?
    public static bool ModsHeld() =>
        new[] { 0x10, 0x11, 0x12, 0x5B, 0x5C }.Any(vk => (Native.GetAsyncKeyState(vk) & 0x8000) != 0);

    /// Is the person typing, or holding a mouse button, right now? Typed within this time counts as typing.
    public const double TypingFor = 1.2;

    static long _lastOwn;
    /// Captain's own input just went out (it doesn't make the person busy).
    public static void NoteOwn() => Interlocked.Exchange(ref _lastOwn, Environment.TickCount64);

    public static bool PersonIsBusy()
    {
        var buttons = (Native.GetAsyncKeyState(0x01) & 0x8000) != 0 || (Native.GetAsyncKeyState(0x02) & 0x8000) != 0;
        if (buttons && !InputWatch.OwnButtonDown) return true;
        return InputWatch.MsSincePersonTyped < TypingFor * 1000;
    }
}
