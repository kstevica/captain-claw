// Where the app keeps its settings, and what a test run may set from outside (as Captain for Mac's
// CAPTAIN_FOR_MAC_* variables):
//   CAPTAIN_FOR_WINDOWS_HOME        the settings folder (default %APPDATA%\Captain for Windows)
//   CAPTAIN_FOR_WINDOWS_DECK        the Flight Deck address for this run only
//   CAPTAIN_FOR_WINDOWS_TOKEN       a token to use as it is; Credential Manager is never read for it
//   CAPTAIN_FOR_WINDOWS_NO_BROWSER  pairing opens no browser, and its token isn't written to Credential Manager
//   CAPTAIN_FOR_WINDOWS_VERSION_AS  a development build says it is this version (checks/ship_check.py); never in a release
//   CAPTAIN_FOR_WINDOWS_REMOTE      0 or 1: whether the PC is used through a remote connection, instead of looking

namespace CaptainForWindows;

static class Home
{
    public static string Folder
    {
        get
        {
            var env = Environment.GetEnvironmentVariable("CAPTAIN_FOR_WINDOWS_HOME");
            return string.IsNullOrWhiteSpace(env)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Captain for Windows")
                : env;
        }
    }

    public static string PrefsPath => Path.Combine(Folder, "settings.json");

    public static string? DeckOverride => Env("CAPTAIN_FOR_WINDOWS_DECK");
    public static string? TokenOverride => Env("CAPTAIN_FOR_WINDOWS_TOKEN");
    public static bool NoBrowser => Env("CAPTAIN_FOR_WINDOWS_NO_BROWSER") is "1" or "true" or "yes";

    static string? Env(string name)
    {
        var v = Environment.GetEnvironmentVariable(name);
        return string.IsNullOrWhiteSpace(v) ? null : v.Trim();
    }

    /// This copy's version, from the build: a release is built with one (build.ps1); a development build is "dev",
    /// which is never older or newer than anything.
    public static string Version
    {
        get
        {
#if DEBUG
            if (Env("CAPTAIN_FOR_WINDOWS_VERSION_AS") is { } said) return said;
            return "dev";
#else
            var v = typeof(Home).Assembly.GetName().Version;
            return v == null ? "dev" : v.Revision > 0 ? $"{v.Major}.{v.Minor}.{v.Build}.{v.Revision}" : $"{v.Major}.{v.Minor}.{v.Build}";
#endif
        }
    }

    /// When the release was built ("202612211200"; build.ps1 puts it after a + in the informational version).
    public static string Build
    {
        get
        {
            var info = typeof(Home).Assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
                .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion ?? "";
            var plus = info.IndexOf('+');
            var b = plus < 0 ? "" : info[(plus + 1)..];
            return b.Length <= 20 && b.All(char.IsAsciiLetterOrDigit) ? b : "";
        }
    }

    /// A development build (dotnet build): the command-line tools are in it, and it is never handed to anyone.
    public static bool Debug =>
#if DEBUG
        true;
#else
        false;
#endif

    /// The PC's name as the person set it ("Desk-PC"), for "Captain for Windows on Desk-PC".
    public static string Machine
    {
        get
        {
            try { var h = System.Net.Dns.GetHostName(); if (h.Length > 0) return h; } catch { }
            return Environment.MachineName;
        }
    }
}
