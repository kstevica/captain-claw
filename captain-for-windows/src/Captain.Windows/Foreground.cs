// Which window the person is in. A click on the tray icon makes the taskbar the front window, so the ask is about
// the last real app they were in (the Mac: "the app the person was last in" when Captain is in front). Captain's
// own windows and the shell (taskbar, Start, Alt+Tab, the desktop) never count. Hooked on the UI thread, whose
// message loop delivers the events.

using System.Runtime.InteropServices;

namespace Captain.Windows;

public sealed class Foreground : IDisposable
{
    delegate void WinEventProc(IntPtr hook, uint ev, IntPtr hwnd, int obj, int child, uint thread, uint time);

    [DllImport("user32.dll")]
    static extern IntPtr SetWinEventHook(uint min, uint max, IntPtr mod, WinEventProc proc, uint pid, uint thread, uint flags);

    [DllImport("user32.dll")] static extern bool UnhookWinEvent(IntPtr hook);

    const uint EVENT_SYSTEM_FOREGROUND = 0x0003, WINEVENT_OUTOFCONTEXT = 0;

    static readonly HashSet<string> ShellClasses = new()
    {
        "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow", "TopLevelWindowForOverflowXamlIsland",
        "Progman", "WorkerW", "Windows.UI.Core.CoreWindow", "XamlExplorerHostIslandWindow", "ForegroundStaging",
        "MultitaskingViewFrame", "TaskListThumbnailWnd", "#32768", "Xaml_WindowedPopupClass",
    };

    readonly uint _ownPid;
    readonly IntPtr _hook;
    readonly WinEventProc _proc;   // kept alive while hooked

    /// The last window the person was in that counts.
    public IntPtr Last { get; private set; }

    public Foreground(uint ownPid)
    {
        _ownPid = ownPid;
        _proc = (_, _, hwnd, _, _, _, _) => Consider(hwnd);
        _hook = SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, IntPtr.Zero, _proc, 0, 0, WINEVENT_OUTOFCONTEXT);
        Consider(Native.GetForegroundWindow());
    }

    void Consider(IntPtr hwnd)
    {
        var top = hwnd == IntPtr.Zero ? IntPtr.Zero : Native.Root(hwnd);
        if (Counts(top)) Last = top;
    }

    /// A window the ask can be about: a visible app window, not Captain's and not the shell's.
    public bool Counts(IntPtr top) =>
        top != IntPtr.Zero && Native.IsWindow(top) && Native.IsWindowVisible(top) && !Native.Cloaked(top)
        && Native.Pid(top) != _ownPid && !ShellClasses.Contains(Native.ClassName(top));

    /// The window an ask now is about: the front one if it counts, else the last one that did.
    public IntPtr Target()
    {
        var front = Native.GetForegroundWindow();
        var top = front == IntPtr.Zero ? IntPtr.Zero : Native.Root(front);
        if (Counts(top)) return Last = top;
        return Native.IsWindow(Last) && Counts(Last) ? Last : IntPtr.Zero;
    }

    public void Dispose()
    {
        if (_hook != IntPtr.Zero) UnhookWinEvent(_hook);
    }
}
