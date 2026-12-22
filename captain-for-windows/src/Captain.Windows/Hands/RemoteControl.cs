// Is this PC being used through a remote connection right now? Then the person sees Captain's questions but can't
// answer them with a click: Windows passes the clicks a remote connection brings on as injected, like a program's, and
// a question here counts only a click of the real mouse (AskWindow). So while one is open, the questions go to the
// person's Flight Deck as well (Away.cs).
//
// Two connections say so for sure: Windows' own Remote Desktop (the session is a remote one), and Chrome Remote
// Desktop, whose desktop process runs in the person's session only while somebody is connected. Others (TeamViewer,
// AnyDesk, …) keep a process running whether or not anyone is connected, so they are known only by a click of theirs on
// a question that didn't count (AwayDesk.Refused).
//
// CAPTAIN_FOR_WINDOWS_REMOTE=0 or 1 says it instead of looking (for the checks, which run whatever connection is open).

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Captain.Windows.Hands;

public static class RemoteControl
{
    [DllImport("user32.dll")] static extern int GetSystemMetrics(int index);

    const int SM_REMOTESESSION = 0x1000;
    const long CacheMs = 3000;

    static readonly object Lock = new();
    static long _at = long.MinValue / 2;
    static bool _on;

    /// A remote connection is open on this PC's session now (looked at most every few seconds).
    public static bool On()
    {
        switch (Environment.GetEnvironmentVariable("CAPTAIN_FOR_WINDOWS_REMOTE"))
        {
            case "0": return false;
            case "1": return true;
        }
        lock (Lock)
        {
            var now = Environment.TickCount64;
            if (now - _at < CacheMs) return _on;
            _at = now;
            _on = Look();
            return _on;
        }
    }

    static bool Look()
    {
        if (GetSystemMetrics(SM_REMOTESESSION) != 0) return true;
        try
        {
            var mine = Process.GetCurrentProcess().SessionId;
            var found = false;
            foreach (var p in Process.GetProcessesByName("remoting_desktop"))
            {
                using (p)
                {
                    try { found |= p.SessionId == mine; }
                    catch { }
                }
            }
            return found;
        }
        catch { return false; }
    }
}
