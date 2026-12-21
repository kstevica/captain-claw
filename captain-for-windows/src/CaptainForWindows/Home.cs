// Where the app keeps its settings, and what a test run may set from outside (as Captain for Mac's
// CAPTAIN_FOR_MAC_* variables):
//   CAPTAIN_FOR_WINDOWS_HOME        the settings folder (default %APPDATA%\Captain for Windows)
//   CAPTAIN_FOR_WINDOWS_DECK        the Flight Deck address for this run only
//   CAPTAIN_FOR_WINDOWS_TOKEN       a token to use as it is; Credential Manager is never read for it
//   CAPTAIN_FOR_WINDOWS_NO_BROWSER  pairing opens no browser, and its token isn't written to Credential Manager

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

    public static string Version
    {
        get
        {
            var v = typeof(Home).Assembly.GetName().Version;
            return v == null ? "0" : $"{v.Major}.{v.Minor}.{v.Build}";
        }
    }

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
