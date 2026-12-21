// What is installed: the Start menu's own list of apps (the shell's Apps folder), desktop and Store apps alike, by the
// names the person sees. An app is started the way the Start menu starts it.

using System.Runtime.InteropServices;
using System.Xml.Linq;

namespace Captain.Windows.Hands;

/// *Id*: the shell's name for it (a Store app's AppUserModelID, or a program's path). *Exe*: its program file, lower
/// case, when that can be told ("" when not).
public sealed record InstalledApp(string Name, string Id, string Exe, string Key);

public static class Installed
{
    /// The most installed apps `apps` names in one answer.
    public const int Cap = 150;

    static List<InstalledApp>? _cache;
    static DateTime _at;
    static readonly object Lock = new();

    /// Entries in the Start menu that aren't apps a person starts to work in.
    static readonly string[] Junk = { "uninstall", "readme", "read me", "documentation", "release notes", "license", "website", "manual", "help and support" };

    public static List<InstalledApp> All()
    {
        lock (Lock)
        {
            if (_cache != null && (DateTime.Now - _at).TotalSeconds < 60) return _cache;
        }
        List<InstalledApp> list;
        try { list = OnSta(Read); } catch { list = new List<InstalledApp>(); }
        lock (Lock)
        {
            _cache = list;
            _at = DateTime.Now;
        }
        return list;
    }

    static T OnSta<T>(Func<T> body)
    {
        T result = default!;
        Exception? error = null;
        var t = new Thread(() => { try { result = body(); } catch (Exception e) { error = e; } });
        t.SetApartmentState(ApartmentState.STA);
        t.IsBackground = true;
        t.Start();
        if (!t.Join(TimeSpan.FromSeconds(10))) throw new TimeoutException("The Start menu's list of apps didn't answer.");
        if (error != null) throw error;
        return result;
    }

    static List<InstalledApp> Read()
    {
        var list = new List<InstalledApp>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var type = Type.GetTypeFromProgID("Shell.Application") ?? throw new InvalidOperationException("No shell.");
        dynamic shell = Activator.CreateInstance(type)!;
        dynamic folder = shell.NameSpace("shell:AppsFolder");
        dynamic items = folder.Items();
        int count = items.Count;
        for (var i = 0; i < count; i++)
        {
            dynamic item = items.Item(i);
            string name = (item.Name ?? "").ToString().Trim();
            string id = (item.Path ?? "").ToString().Trim();
            if (name.Length == 0 || id.Length == 0) continue;
            var low = name.ToLowerInvariant();
            if (Junk.Any(low.Contains) || id.StartsWith("http", StringComparison.OrdinalIgnoreCase)) continue;
            if (!seen.Add(name)) continue;
            var exe = DesktopExe(id);
            list.Add(new InstalledApp(name, id, exe, exe));
        }
        Marshal.FinalReleaseComObject(shell);
        return list.OrderBy(a => a.Name, StringComparer.OrdinalIgnoreCase).ToList();
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    static extern int SHGetKnownFolderPath(ref Guid id, uint flags, IntPtr token, out IntPtr path);

    /// A desktop program's file name from the shell's name for it: a path, perhaps one that starts with a known
    /// folder's GUID. "" for anything else (a Store app, or an app that named itself).
    static string DesktopExe(string id)
    {
        var path = id;
        if (path.StartsWith('{') && path.IndexOf('}') is var close && close > 0 && Guid.TryParse(path[..(close + 1)], out var g))
        {
            if (SHGetKnownFolderPath(ref g, 0, IntPtr.Zero, out var p) == 0)
            {
                path = Marshal.PtrToStringUni(p) + path[(close + 1)..];
                Marshal.FreeCoTaskMem(p);
            }
        }
        return path.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) ? Path.GetFileName(path).ToLowerInvariant() : "";
    }

    /// A Store app's program file, from its package's manifest ("" when it can't be told).
    public static string PackagedExe(string aumid, out string family)
    {
        family = "";
        var bang = aumid.IndexOf('!');
        if (bang <= 0) return "";
        family = aumid[..bang];
        var appId = aumid[(bang + 1)..];
        try
        {
            var pm = new global::Windows.Management.Deployment.PackageManager();
            var pkg = pm.FindPackagesForUser("", family).FirstOrDefault();
            if (pkg == null) return "";
            var manifest = Path.Combine(pkg.InstalledLocation.Path, "AppxManifest.xml");
            var doc = XDocument.Load(manifest);
            var app = doc.Descendants().FirstOrDefault(e => e.Name.LocalName == "Application" && (string?)e.Attribute("Id") == appId);
            var exe = (string?)app?.Attribute("Executable") ?? "";
            return exe.Length == 0 ? "" : Path.GetFileName(exe).ToLowerInvariant();
        }
        catch { return ""; }
    }

    /// The program file and the key an app's answers are kept by, as Apps.Of will have them once it runs.
    public static (string Exe, string Key) Identity(InstalledApp app)
    {
        if (app.Exe.Length > 0) return (app.Exe, app.Exe);
        var exe = PackagedExe(app.Id, out var family);
        if (exe.Length == 0) return ("", "");
        return (exe, family + "!" + exe);
    }

    public enum Fit { One, Several, None }

    /// The one installed app *name* stands for: its name, or enough of its name.
    public static (Fit Fit, List<InstalledApp> Apps) Find(string name, List<InstalledApp> apps)
    {
        var want = Captain.Core.Hands.OutlineText.Norm(name);
        if (want.Length == 0) return (Fit.None, new());
        string N(InstalledApp a) => Captain.Core.Hands.OutlineText.Norm(a.Name);
        var exact = apps.Where(a => N(a) == want).ToList();
        if (exact.Count >= 1) return (Fit.One, exact.Take(1).ToList());
        var starts = apps.Where(a => N(a).StartsWith(want)).ToList();
        if (starts.Count == 1) return (Fit.One, starts);
        if (starts.Count > 1) return (Fit.Several, starts.Take(8).ToList());
        if (want.Length >= 3)
        {
            var inside = apps.Where(a => N(a).Contains(want)).ToList();
            if (inside.Count == 1) return (Fit.One, inside);
            if (inside.Count > 1) return (Fit.Several, inside.Take(8).ToList());
        }
        return (Fit.None, new());
    }

    /// Names near *name*: those that share the start of a word with it.
    public static List<string> Near(string name, List<InstalledApp> apps)
    {
        var words = Captain.Core.Hands.OutlineText.Norm(name).Split(' ', StringSplitOptions.RemoveEmptyEntries).Where(w => w.Length >= 3).ToList();
        if (words.Count == 0) return new();
        return apps.Where(a =>
        {
            var theirs = Captain.Core.Hands.OutlineText.Norm(a.Name).Split(' ', StringSplitOptions.RemoveEmptyEntries);
            return theirs.Any(t => words.Any(w => t.StartsWith(w[..3])));
        }).Take(5).Select(a => a.Name).ToList();
    }

    /// Start it as the Start menu does.
    public static void Start(InstalledApp app, string? argument = null)
    {
        if (argument != null && app.Exe.Length > 0 && File.Exists(ExePath(app.Id)))
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(ExePath(app.Id)) { ArgumentList = { argument }, UseShellExecute = false });
            return;
        }
        System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("explorer.exe") { ArgumentList = { "shell:AppsFolder\\" + app.Id }, UseShellExecute = false });
    }

    static string ExePath(string id)
    {
        if (id.StartsWith('{') && id.IndexOf('}') is var close && close > 0 && Guid.TryParse(id[..(close + 1)], out var g)
            && SHGetKnownFolderPath(ref g, 0, IntPtr.Zero, out var p) == 0)
        {
            var root = Marshal.PtrToStringUni(p);
            Marshal.FreeCoTaskMem(p);
            return root + id[(close + 1)..];
        }
        return id;
    }
}
