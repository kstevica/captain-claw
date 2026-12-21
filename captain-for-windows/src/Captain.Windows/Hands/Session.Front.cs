// The window an agent works in comes to the front, so the person sees what is being done (Settings › Hands, on
// unless they turn it off). Coming to the front takes the keyboard along: what the person types next would land in
// the agent's window. So it never happens in the middle of their typing or while they hold a mouse button: a step
// waits a moment for a pause, and when there is none the window stays where it is.
//
// Keys and real clicks reach only the window in front (requirement 1). A step that needs them and can't have the
// front says so in words; nothing is ever sent into whatever window happens to have the focus.

using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    /// How long a step waits for a pause in the person's typing.
    public const double WaitForPause = 1.5;

    /// Is *win* in front? A window it owns (a dialog over it) in front counts: raising *win* would put it under that.
    public static bool InFront(IntPtr win)
    {
        if (win == IntPtr.Zero) return false;
        var fg = Native.Root(Native.GetForegroundWindow());
        if (fg == IntPtr.Zero) return false;
        if (fg == win) return true;
        for (var owner = Native.GetWindow(fg, 4 /* GW_OWNER */); owner != IntPtr.Zero; owner = Native.GetWindow(owner, 4))
        {
            if (owner == win) return true;
        }
        return false;
    }

    /// The window that takes keys when *win* is in front (it, or a dialog it owns).
    static IntPtr KeyWindow(IntPtr win) => InFront(win) ? Native.Root(Native.GetForegroundWindow()) : win;

    async Task<bool> WaitForThePerson()
    {
        var until = DateTime.Now.AddSeconds(WaitForPause);
        while (PersonBusy())
        {
            if (DateTime.Now >= until) return false;
            await Task.Delay(100);
        }
        return true;
    }

    /// Bring the window a step works in to the front, when the person wants that. True: it was brought there now.
    async Task<bool> BringForward(RunningApp t, IntPtr win)
    {
        if (!Gate.Store.Front || Gate.Paused || win == IntPtr.Zero || InFront(win)) return false;
        // Not into the person's typing.
        if (!await WaitForThePerson()) return false;
        // The wait may have ended in a stop, or in the person taking the window.
        try { Gate.General(); } catch (Fail) { return false; }
        if (Gate.Paused || Dropped?.Invoke() == true) return false;
        Native.TakeFront(win);
        await Poll(1.0, () => InFront(win));
        return InFront(win);
    }

    /// Keys or a click are about to go to *win*: it is in front, or this says why not. *what*: "Keys", "Typing".
    async Task NeedFront(RunningApp t, IntPtr win, string what)
    {
        if (InFront(win)) return;
        var title = Title(win);
        if (!Gate.Store.Front)
        {
            throw new Fail("needs_front",
                $"{what} reach only the window in front, and “{title}” isn't in front. The person has switched off bringing agents' windows forward (Settings › Hands), so nothing was sent. Do it without keys (press, set_text, select, menu), or bring the window forward first (show, front=true).");
        }
        await BringForward(t, win);
        if (InFront(win)) return;
        var why = PersonBusy() ? "the person is typing or holding the mouse" : "Windows didn't let it come forward";
        throw new Fail("needs_front",
            $"{what} reach only the window in front, and “{title}” couldn't be brought there ({why}). Nothing was sent: try again in a moment.");
    }
}

/// Is the PC locked, or is a secure desktop (a UAC prompt, the sign-in screen) up? Nothing is read or worked then.
public static class Lock
{
    [System.Runtime.InteropServices.DllImport("user32.dll", SetLastError = true)]
    static extern IntPtr OpenInputDesktop(uint flags, bool inherit, uint access);

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    static extern bool CloseDesktop(IntPtr h);

    [System.Runtime.InteropServices.DllImport("user32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
    static extern bool GetUserObjectInformation(IntPtr h, int index, System.Text.StringBuilder buf, int len, out int needed);

    public static bool IsLocked()
    {
        var h = OpenInputDesktop(0, false, 0x0001 /* DESKTOP_READOBJECTS */);
        if (h == IntPtr.Zero) return true;
        try
        {
            var sb = new System.Text.StringBuilder(64);
            if (!GetUserObjectInformation(h, 2 /* UOI_NAME */, sb, sb.Capacity * 2, out _)) return false;
            return !sb.ToString().Equals("Default", StringComparison.OrdinalIgnoreCase);
        }
        finally { CloseDesktop(h); }
    }
}
