// Files between this PC and an agent (the Mac's Files.swift and NeverList.file, requirement 6).
//
//   put_file   a file of the agent's is saved in one folder the person chose (Downloads\Captain unless they pick
//              another). Never anywhere else, never over a file that is there, and marked as from the internet (the
//              Mark of the Web), so Windows checks it when it is opened.
//   get_file   the agent gets a copy of a file on this PC. What is in that folder it takes without a question; for a file
//              anywhere else the person is asked each time, also when the other questions are switched off.
//
// What never leaves, whatever the answers: keys and sign-ins (.ssh and the like, key and credential files), AppData as a
// whole (the Mac's Library: what apps keep for themselves, browser profiles among it), the Windows and Program Files
// folders, and the user folder as a whole.

using System.Globalization;

namespace Captain.Core.Hands;

public static class FileRules
{
    /// The places the rules are about, on this PC (the checks give their own).
    public sealed record Places(string Home, string Windows, string[] Programs, string Temp)
    {
        public static Places OfThisPc()
        {
            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            var programs = new[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
            }.Where(p => p.Length > 0).ToArray();
            return new Places(home, Environment.GetFolderPath(Environment.SpecialFolder.Windows), programs, Path.GetTempPath());
        }
    }

    public const string UsualFolder = @"Downloads\Captain";

    public static readonly HashSet<string> SecretFolders = new(StringComparer.OrdinalIgnoreCase)
    {
        ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", ".1password",
    };

    public static readonly HashSet<string> SecretNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "cookies",
        "login data", "logins.json", "key3.db", "key4.db", "local state", "credentials", "credentials.json", "htpasswd", ".htpasswd",
    };

    public static readonly HashSet<string> SecretKinds = new(StringComparer.OrdinalIgnoreCase)
    {
        "pem", "p12", "pfx", "ppk", "kdbx", "kdb", "1pux", "opvault", "agilekeychain", "ovpn", "jks", "keystore",
    };

    static string Full(string p)
    {
        var f = Path.GetFullPath(p);
        return f.Length > 3 ? f.TrimEnd('\\', '/') : f;
    }

    static bool Under(string path, string folder) =>
        folder.Length > 0 && (path.Equals(Full(folder), StringComparison.OrdinalIgnoreCase)
                              || path.StartsWith(Full(folder).TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase));

    /// Why the file (or folder) at *path* is never an agent's to take or to hand to an app (null: it may be). *size* is
    /// its size when it is a file that is there ("key" is a private key, or a Keynote file: a key is small).
    public static string? Why(string path, Places at, long? size = null)
    {
        var real = Full(path);
        var name = Path.GetFileName(real);
        var label = $"“{(name.Length > 0 ? name : real)}”";
        var home = Full(at.Home);
        // The home folder, or anything it is in.
        if (Under(home, real)) return $"{label} holds the whole user folder: an agent never handles that at once.";
        var parts = real.Split('\\', StringSplitOptions.RemoveEmptyEntries);
        var ext = Path.GetExtension(real).TrimStart('.');
        var keyFile = ext.Equals("key", StringComparison.OrdinalIgnoreCase) && (size == null || size < 64 * 1024);
        if (parts.Any(SecretFolders.Contains) || SecretNames.Contains(name) || SecretKinds.Contains(ext) || keyFile
            || name.Equals(".env", StringComparison.OrdinalIgnoreCase) || name.StartsWith(".env.", StringComparison.OrdinalIgnoreCase))
            return $"{label} looks like a key or a sign-in: an agent never handles such a file.";
        // Temporary files are nobody's.
        if (Under(real, at.Temp)) return null;
        if (Under(real, Path.Combine(home, "AppData")))
            return $"{label} is in AppData, where apps keep what is theirs (sign-ins and browser profiles among it): an agent never handles files from there.";
        if (Under(real, at.Windows) || at.Programs.Any(p => Under(real, p)))
            return $"{label} belongs to Windows or to an installed program: an agent never handles files from there.";
        if (parts.Length >= 2 && (parts[1].Equals("$Recycle.Bin", StringComparison.OrdinalIgnoreCase)
                                  || parts[1].Equals("System Volume Information", StringComparison.OrdinalIgnoreCase)))
            return $"{label} belongs to Windows: an agent never handles files from there.";
        return null;
    }

    /// Why *folder* can't be the one agents pass files through (null: it can). What is in it is an agent's for the
    /// taking, so it is never the user folder, anything it is in, or a place files are never passed from.
    public static string? BadFolder(string folder, Places at)
    {
        var real = Full(folder);
        if (Under(Full(at.Home), real)) return "Your user folder as a whole can't be it: choose a folder inside it.";
        if (Why(Path.Combine(real, "a file.txt"), at) != null) return "That folder holds what is never passed to an agent.";
        return null;
    }

    static readonly HashSet<string> Reserved = new(StringComparer.OrdinalIgnoreCase)
    {
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    };

    /// A name for a file saved here: the last part only, nothing hidden, nothing a path could be made of.
    public static string SafeName(string raw)
    {
        var name = raw.Replace('/', '\\');
        var cut = name.LastIndexOf('\\');
        if (cut >= 0) name = name[(cut + 1)..];
        name = new string(name.Where(c => c >= 32 && c != 127 && "\\/:*?\"<>|".IndexOf(c) < 0).ToArray()).Trim();
        name = name.TrimStart('.').TrimEnd('.', ' ');
        if (name.Length == 0) return "file";
        var ext = Path.GetExtension(name);
        var stem = Path.GetFileNameWithoutExtension(name);
        if (Reserved.Contains(stem)) stem = "_" + stem;
        if (stem.Length > 150) stem = stem[..150];
        if (ext.Length > 21) ext = ext[..21];
        return stem + ext;
    }

    /// *name* in *folder*, or "name 2", "name 3"…: nothing that is there is ever written over.
    public static string Unused(string name, string folder)
    {
        var ext = Path.GetExtension(name);
        var stem = Path.GetFileNameWithoutExtension(name);
        var path = Path.Combine(folder, name);
        for (var n = 2; (File.Exists(path) || Directory.Exists(path)) && n < 10_000; n++) path = Path.Combine(folder, $"{stem} {n}{ext}");
        return path;
    }

    public static string Size(long n) => n < 1024 ? $"{n} bytes"
        : (n < 1024 * 1024 ? (n / 1024.0).ToString("0.#", CultureInfo.InvariantCulture) + " KB"
            : (n / 1024.0 / 1024.0).ToString("0.#", CultureInfo.InvariantCulture) + " MB");
}
