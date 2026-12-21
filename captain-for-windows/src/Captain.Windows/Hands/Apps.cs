// The apps a person would call open: processes with a window on screen. An app is known by its program file; a
// Store app's window belongs to ApplicationFrameHost, so its real process is read from the window it hosts
// (Settings is one: the never list has to see it as itself).

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public sealed record RunningApp(int Pid, string Exe, string Path, string Name, string Key)
{
    public WindowFacts Facts(IntPtr window = default) => window == IntPtr.Zero
        ? new WindowFacts(Exe, Name)
        : new WindowFacts(Exe, Name, Native.ClassName(window), Native.WindowTitle(window), Apps.AddressOf(window));
}

public static class Apps
{
    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool QueryFullProcessImageName(IntPtr h, int flags, StringBuilder name, ref int size);
    [DllImport("advapi32.dll", SetLastError = true)] static extern bool OpenProcessToken(IntPtr h, uint access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool GetTokenInformation(IntPtr token, int cls, out int info, int len, out int returned);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    static extern int GetPackageFamilyName(IntPtr h, ref int len, StringBuilder? name);

    const uint PROCESS_QUERY_LIMITED_INFORMATION = 0x1000, TOKEN_QUERY = 0x0008;
    const int TokenElevation = 20;

    public static readonly int OwnPid = Environment.ProcessId;

    /// The program file of a process ("" when it can't be read).
    public static string PathOf(int pid)
    {
        var h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid);
        if (h == IntPtr.Zero) return "";
        try
        {
            var sb = new StringBuilder(1024);
            var size = sb.Capacity;
            return QueryFullProcessImageName(h, 0, sb, ref size) ? sb.ToString() : "";
        }
        finally { CloseHandle(h); }
    }

    static string PackageOf(int pid)
    {
        var h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid);
        if (h == IntPtr.Zero) return "";
        try
        {
            var len = 0;
            if (GetPackageFamilyName(h, ref len, null) != 122 /* ERROR_INSUFFICIENT_BUFFER */ || len == 0) return "";
            var sb = new StringBuilder(len);
            return GetPackageFamilyName(h, ref len, sb) == 0 ? sb.ToString() : "";
        }
        finally { CloseHandle(h); }
    }

    /// Does the process run as administrator (or is it one Captain may not even ask)? Windows lets no ordinary
    /// program send it input (requirement 2).
    public static bool Elevated(int pid)
    {
        var h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid);
        if (h == IntPtr.Zero) return Marshal.GetLastWin32Error() == 5;   // access denied: a protected or elevated process
        try
        {
            if (!OpenProcessToken(h, TOKEN_QUERY, out var token)) return Marshal.GetLastWin32Error() == 5;
            try { return GetTokenInformation(token, TokenElevation, out var e, 4, out _) && e != 0; }
            finally { CloseHandle(token); }
        }
        finally { CloseHandle(h); }
    }

    public static bool SelfElevated { get; } = Elevated(OwnPid);

    static readonly Dictionary<int, RunningApp> Known = new();

    /// The app a process is; null when it is gone.
    public static RunningApp? Of(int pid)
    {
        lock (Known)
        {
            if (Known.TryGetValue(pid, out var have) && Alive(pid)) return have;
        }
        var path = PathOf(pid);
        if (path.Length == 0)
        {
            try { path = Process.GetProcessById(pid).ProcessName + ".exe"; } catch { return null; }
        }
        var exe = System.IO.Path.GetFileName(path).ToLowerInvariant();
        var name = "";
        try
        {
            var v = FileVersionInfo.GetVersionInfo(path);
            name = (v.FileDescription ?? "").Trim();
            if (name.Length == 0 || name.Length > 60) name = (v.ProductName ?? "").Trim();
        }
        catch { }
        if (name.Length == 0 || name.Length > 60) name = System.IO.Path.GetFileNameWithoutExtension(path);
        var package = PackageOf(pid);
        var app = new RunningApp(pid, exe, path, name, package.Length > 0 ? package + "!" + exe : exe);
        lock (Known) Known[pid] = app;
        return app;
    }

    static bool Alive(int pid)
    {
        try { return !Process.GetProcessById(pid).HasExited; } catch { return false; }
    }

    /// The process a top-level window is the app of: for a Store app in ApplicationFrameHost, the hosted one.
    public static int PidOf(IntPtr window)
    {
        var pid = (int)Native.Pid(window);
        if (Native.ClassName(window) != "ApplicationFrameWindow") return pid;
        foreach (var child in Native.Children(window))
        {
            if (Native.ClassName(child) != "Windows.UI.Core.CoreWindow") continue;
            var inner = (int)Native.Pid(child);
            if (inner != pid) return inner;
        }
        return pid;
    }

    static readonly HashSet<string> Shell = new()
    {
        "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW", "NotifyIconOverflowWindow",
        "TopLevelWindowForOverflowXamlIsland", "Windows.UI.Core.CoreWindow", "XamlExplorerHostIslandWindow",
        "ForegroundStaging", "MultitaskingViewFrame",
    };

    /// The windows on screen, front first, with the app each belongs to (never Captain's own).
    public static List<(IntPtr Window, int Pid)> Windows()
    {
        var list = new List<(IntPtr, int)>();
        foreach (var w in Native.TopWindows())
        {
            if (Shell.Contains(Native.ClassName(w))) continue;
            var pid = PidOf(w);
            if (pid == OwnPid) continue;
            list.Add((w, pid));
        }
        return list;
    }

    /// The top-level windows of one app, front first, minimized ones included.
    public static List<IntPtr> WindowsOf(int pid)
    {
        var list = new List<IntPtr>();
        Native.EnumWindows((h, _) =>
        {
            if (!Native.IsWindowVisible(h) || Native.GetWindow(h, 4 /* GW_OWNER */) != IntPtr.Zero && !Native.IsWindowVisible(Native.GetWindow(h, 4))) return true;
            if (Shell.Contains(Native.ClassName(h))) return true;
            // (A minimized window's rect is a small one far off screen: it counts all the same.)
            if (!Native.IsIconic(h) && (!Native.GetWindowRect(h, out var r) || r.Width < 40 || r.Height < 40)) return true;
            if (Native.Cloaked(h) && !Native.IsIconic(h)) return true;
            if (PidOf(h) == pid) list.Add(h);
            return true;
        }, IntPtr.Zero);
        return list;
    }

    /// The apps open now, in the order of their front window.
    public static List<RunningApp> Open()
    {
        var seen = new HashSet<int>();
        var list = new List<RunningApp>();
        foreach (var (_, pid) in Windows())
        {
            if (!seen.Add(pid)) continue;
            if (Of(pid) is { } app) list.Add(app);
        }
        return list;
    }

    /// The app *id* names: "pid:123", a program file ("notepad.exe", "notepad"), or a name or its start.
    public static RunningApp? Find(string id)
    {
        id = id.Trim();
        if (id.StartsWith("pid:", StringComparison.OrdinalIgnoreCase) && int.TryParse(id[4..], out var p))
            return Alive(p) ? Of(p) : null;
        var open = Open();
        var want = OutlineText.Norm(id);
        var exe = want.EndsWith(".exe") ? want : want + ".exe";
        return open.FirstOrDefault(a => a.Exe == exe)
            ?? open.FirstOrDefault(a => OutlineText.Norm(a.Name) == want)
            ?? open.FirstOrDefault(a => OutlineText.Norm(a.Name).StartsWith(want))
            ?? open.FirstOrDefault(a => want.Length >= 3 && OutlineText.Norm(a.Name).Contains(want));
    }

    // ── Where a window is ──

    static readonly HashSet<string> Browsers = new(StringComparer.OrdinalIgnoreCase)
    {
        "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe", "chromium.exe",
        "librewolf.exe", "waterfox.exe", "zen.exe", "thorium.exe",
    };

    public static bool IsBrowser(string exe) => Browsers.Contains(exe);

    /// What a window's address bar reads (a browser's page, Explorer's folder); "" when it has none. Read from the
    /// window's own controls with a short time limit.
    public static string AddressOf(IntPtr window)
    {
        try
        {
            var exe = Of(PidOf(window))?.Exe ?? "";
            if (!IsBrowser(exe) && exe != "explorer.exe") return "";
            return Uia.OnMta(() => AddressBar.Read(window, exe));
        }
        catch { return ""; }
    }
}
