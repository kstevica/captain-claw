// The clipboard an agent reads and fills. The PC's own, through Win32 (any thread will do); the self-test uses one of
// its own and never touches the person's.

using System.Runtime.InteropServices;

namespace Captain.Windows.Hands;

public interface IBoard
{
    /// The text on it; null when it holds none.
    string? Text();
    bool Set(string text);
    /// What is on it is marked as not to be read (a password manager put it there).
    bool Concealed();
}

public sealed class MemoryBoard : IBoard
{
    public string? Held;
    public bool Secret;
    public string? Text() => Held;
    public bool Set(string text) { Held = text; Secret = false; return true; }
    public bool Concealed() => Secret;
}

public sealed class SystemBoard : IBoard
{
    [DllImport("user32.dll", SetLastError = true)] static extern bool OpenClipboard(IntPtr owner);
    [DllImport("user32.dll")] static extern bool CloseClipboard();
    [DllImport("user32.dll")] static extern bool EmptyClipboard();
    [DllImport("user32.dll")] static extern IntPtr GetClipboardData(uint format);
    [DllImport("user32.dll")] static extern IntPtr SetClipboardData(uint format, IntPtr mem);
    [DllImport("user32.dll")] static extern bool IsClipboardFormatAvailable(uint format);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern uint RegisterClipboardFormat(string name);
    [DllImport("kernel32.dll")] static extern IntPtr GlobalLock(IntPtr mem);
    [DllImport("kernel32.dll")] static extern bool GlobalUnlock(IntPtr mem);
    [DllImport("kernel32.dll")] static extern IntPtr GlobalAlloc(uint flags, UIntPtr bytes);
    [DllImport("kernel32.dll")] static extern IntPtr GlobalFree(IntPtr mem);
    [DllImport("kernel32.dll")] static extern UIntPtr GlobalSize(IntPtr mem);

    const uint CF_UNICODETEXT = 13, GMEM_MOVEABLE = 0x0002;

    /// The marks password managers put on what they copy (Windows keeps such content out of clipboard history too).
    static readonly string[] SecretMarks = { "ExcludeClipboardContentFromMonitorProcessing", "Clipboard Viewer Ignore" };

    static bool Open()
    {
        for (var i = 0; i < 10; i++)
        {
            if (OpenClipboard(IntPtr.Zero)) return true;
            Thread.Sleep(30);
        }
        return false;
    }

    public bool Concealed()
    {
        if (SecretMarks.Any(m => IsClipboardFormatAvailable(RegisterClipboardFormat(m)))) return true;
        // "May it go in clipboard history?" answered no.
        var history = RegisterClipboardFormat("CanIncludeInClipboardHistory");
        if (!IsClipboardFormatAvailable(history) || !Open()) return false;
        try
        {
            var h = GetClipboardData(history);
            if (h == IntPtr.Zero) return false;
            var p = GlobalLock(h);
            try { return p != IntPtr.Zero && (ulong)GlobalSize(h) >= 4 && Marshal.ReadInt32(p) == 0; }
            finally { GlobalUnlock(h); }
        }
        finally { CloseClipboard(); }
    }

    public string? Text()
    {
        if (!IsClipboardFormatAvailable(CF_UNICODETEXT) || !Open()) return null;
        try
        {
            var h = GetClipboardData(CF_UNICODETEXT);
            if (h == IntPtr.Zero) return null;
            var p = GlobalLock(h);
            try { return p == IntPtr.Zero ? null : Marshal.PtrToStringUni(p); }
            finally { GlobalUnlock(h); }
        }
        finally { CloseClipboard(); }
    }

    public bool Set(string text)
    {
        if (!Open()) return false;
        try
        {
            EmptyClipboard();
            var bytes = (text.Length + 1) * 2;
            var mem = GlobalAlloc(GMEM_MOVEABLE, (UIntPtr)bytes);
            if (mem == IntPtr.Zero) return false;
            var p = GlobalLock(mem);
            Marshal.Copy(text.ToCharArray(), 0, p, text.Length);
            Marshal.WriteInt16(p, text.Length * 2, 0);
            GlobalUnlock(mem);
            if (SetClipboardData(CF_UNICODETEXT, mem) == IntPtr.Zero)
            {
                GlobalFree(mem);
                return false;
            }
            return true;
        }
        finally { CloseClipboard(); }
    }
}
