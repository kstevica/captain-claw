// Files between this PC and an agent, both ways (FileRules in Captain.Core holds the rules, requirement 6).
//
//   put_file   a file of the agent's arrives and is saved in one folder the person chose (Downloads\Captain unless they
//              pick another). Never anywhere else, never over a file that is there, and marked as from the internet
//              (the Mark of the Web), so Windows checks it when it is opened.
//   get_file   the agent gets a copy of a file on this PC. What is in that folder it takes without a question; for a
//              file anywhere else the person is asked — also when the other questions are switched off, until they say yes for longer: a
//              copy that left can't be taken back.
//
// The file travels inside the request and its answer, so there is a size it can't be over.

using System.Text.Json.Nodes;
using Captain.Core.Hands;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    /// A file rides inside one message of the link.
    public const int MaxFileBytes = 8 * 1024 * 1024;

    /// The places the file rules are about (the self-test gives its own).
    public FileRules.Places FilePlaces = FileRules.Places.OfThisPc();

    /// A path as the person reads it: the user folder as ~.
    string Shown(string path)
    {
        var home = FilePlaces.Home.TrimEnd('\\');
        return path.StartsWith(home + "\\", StringComparison.OrdinalIgnoreCase) ? "~" + path[home.Length..]
            : path.Equals(home, StringComparison.OrdinalIgnoreCase) ? "~" : path;
    }

    static bool Inside(string path, string folder)
    {
        var a = Path.GetFullPath(path).TrimEnd('\\');
        var b = Path.GetFullPath(folder).TrimEnd('\\');
        return a.Equals(b, StringComparison.OrdinalIgnoreCase) || a.StartsWith(b + "\\", StringComparison.OrdinalIgnoreCase);
    }

    /// Where a link (a symbolic link, a junction) at *path* or on the way to it really goes.
    static string Real(string path)
    {
        try
        {
            FileSystemInfo info = Directory.Exists(path) ? new DirectoryInfo(path) : new FileInfo(path);
            if (info.Exists && info.ResolveLinkTarget(true) is { } target) return Path.GetFullPath(target.FullName);
            var parent = Path.GetDirectoryName(path);
            if (parent != null && parent != path) return Path.Combine(Real(parent), Path.GetFileName(path));
        }
        catch { }
        return path;
    }

    string FilesOn()
    {
        if (!Gate.Store.Files)
            throw new Fail("switched_off", "Passing files is switched off on this PC (Captain for Windows › Settings › Hands). Only the person turns it on.");
        if (Gate.InBatch) throw new Fail("bad_request", "A file is passed on its own, not inside a batch.");
        var folder = Gate.Store.FilesPath;
        if (FileRules.BadFolder(folder, FilePlaces) is { } why)
            throw new Fail("switched_off", $"The folder for files on this PC has to be chosen again (Captain for Windows › Settings › Hands). {why}");
        return folder;
    }

    string Listing(string folder)
    {
        var rows = new List<(string Line, DateTime When)>();
        try
        {
            foreach (var info in new DirectoryInfo(folder).EnumerateFileSystemInfos())
            {
                if ((info.Attributes & (FileAttributes.Hidden | FileAttributes.System)) != 0) continue;
                rows.Add(info is DirectoryInfo
                    ? ($"{info.Name}\\  (a folder)", info.LastWriteTime)
                    : ($"{info.Name}  ({FileRules.Size(((FileInfo)info).Length)})", info.LastWriteTime));
            }
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
        if (rows.Count == 0) return $"{Shown(folder)} is empty.";
        const int cap = 100;
        return $"{Shown(folder)} holds {rows.Count} {(rows.Count == 1 ? "thing" : "things")}, newest first{(rows.Count > cap ? $" (the first {cap}):" : ":")}\n"
               + string.Join("\n", rows.OrderByDescending(r => r.When).Take(cap).Select(r => r.Line));
    }

    // ── get_file: a copy for the agent ──

    async Task<JsonObject> GetFile(JsonObject req)
    {
        var folder = FilesOn();
        var raw = J.S(req, "path")?.Trim() ?? "";
        // No path: what is in the folder.
        if (raw.Length == 0)
            return new JsonObject { ["say"] = Directory.Exists(folder) ? Listing(folder) : $"{Shown(folder)} is empty.", ["way"] = "none" };
        var given = raw.StartsWith('~') || Path.IsPathRooted(raw) || raw.Contains('%');
        string path;
        try { path = given ? FullPath(raw) : Path.GetFullPath(Path.Combine(folder, raw)); }
        catch (Fail) { throw; }
        catch (Exception) { throw new Fail("bad_request", $"“{raw}” isn't a path."); }
        var real = Real(path);
        long? size = File.Exists(real) ? new FileInfo(real).Length : null;
        // The path as given and where it really goes: a link into AppData is AppData.
        if ((FileRules.Why(path, FilePlaces, size) ?? FileRules.Why(real, FilePlaces, size)) is { } why) throw new Fail("never", why);
        var free = Inside(path, folder) && Inside(real, Real(folder));
        if (!File.Exists(real) && !Directory.Exists(real))
            throw new Fail("not_found", $"There is no “{raw}” on this PC." + (free ? " get_file with no path lists what the Captain folder holds." : ""));
        if (Directory.Exists(real))
        {
            if (!free) throw new Fail("bad_request", $"“{Path.GetFileName(path.TrimEnd('\\'))}” is a folder: name one file in it.");
            return new JsonObject { ["say"] = Listing(real), ["way"] = "none" };
        }
        var name = Path.GetFileName(path);
        var bytes = size ?? 0;
        if (bytes > MaxFileBytes)
            throw new Fail("too_big", $"“{name}” is {FileRules.Size(bytes)}; a file passed to an agent can be {FileRules.Size(MaxFileBytes)} at most.");
        var place = Shown(Path.GetDirectoryName(path) ?? path);
        if (!free)
        {
            // A copy that left can't be taken back: asked whatever else is switched off, until the person allows it for longer.
            await Gate.Yes($"take a copy of “{name}” ({FileRules.Size(bytes)})", "the copy leaves this PC", place, always: true,
                longer: LongerCopy(path, real, place));
            // The person took their time: still the same kind of file?
            if (FileRules.Why(Real(path), FilePlaces, File.Exists(path) ? new FileInfo(path).Length : null) is { } now) throw new Fail("never", now);
        }
        byte[] data;
        try { data = await File.ReadAllBytesAsync(real); }
        catch (Exception) { throw new Fail("cant", $"“{name}” couldn't be read."); }
        if (data.Length > MaxFileBytes) throw new Fail("cant", $"“{name}” couldn't be read.");
        return new JsonObject
        {
            ["say"] = $"A copy of “{name}” ({FileRules.Size(data.Length)}) from {place}.",
            ["file"] = Convert.ToBase64String(data), ["file_name"] = name, ["way"] = "file",
            ["log"] = $"Gave it a copy of “{name}” ({FileRules.Size(data.Length)}) from {place}.",
        };
    }

    /// What a longer yes to a copy covers: the files of that one folder. Not a hidden file (settings and histories that
    /// nobody has in mind when they say "always" for a folder), nor a link to a file somewhere else: those are asked for
    /// each time.
    static Longer? LongerCopy(string path, string real, string place)
    {
        try
        {
            var folder = Real(Path.GetDirectoryName(path) ?? "");
            if (folder.Length == 0 || !string.Equals(Path.GetDirectoryName(real), folder, StringComparison.OrdinalIgnoreCase)) return null;
            if (Path.GetFileName(path).StartsWith('.') || (File.GetAttributes(real) & (FileAttributes.Hidden | FileAttributes.System)) != 0) return null;
            return new Longer(HandsGate.CopyKey(folder), $"copies of files in {place} (not hidden ones, nor those in folders inside it)", "Take copies of files in this folder");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException) { return null; }
    }

    // ── put_file: a file of the agent's, saved here ──

    /// The Mark of the Web: Windows takes the file for one from the internet and checks it before it is opened.
    public const string WebMark = "[ZoneTransfer]\r\nZoneId=3\r\n";

    JsonObject PutFile(JsonObject req)
    {
        var folder = FilesOn();
        byte[] data;
        try { data = Convert.FromBase64String(J.S(req, "_file") ?? ""); }
        catch (FormatException) { data = Array.Empty<byte>(); }
        if (data.Length == 0) throw new Fail("bad_request", "No file came with the request.");
        if (data.Length > MaxFileBytes)
            throw new Fail("too_big", $"That file is {FileRules.Size(data.Length)}; a file passed to this PC can be {FileRules.Size(MaxFileBytes)} at most.");
        try { Directory.CreateDirectory(folder); }
        catch (Exception) { throw new Fail("cant", $"The folder for files on this PC ({Shown(folder)}) couldn't be made."); }
        try
        {
            if (new DriveInfo(Path.GetPathRoot(folder)!).AvailableFreeSpace < 1_000_000_000L)
                throw new Fail("cant", "This PC's disk is nearly full; the file wasn't saved.");
        }
        catch (Fail) { throw; }
        catch (Exception) { }
        var path = FileRules.Unused(FileRules.SafeName(J.S(req, "name") ?? ""), folder);
        try
        {
            using (var f = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None)) f.Write(data);
        }
        catch (Exception) { throw new Fail("cant", $"The file couldn't be saved in {Shown(folder)}."); }
        // As a download: Windows checks it before it is opened the first time.
        try { File.WriteAllText(path + ":Zone.Identifier", WebMark); }
        catch (Exception) { }
        var name = Path.GetFileName(path);
        return new JsonObject
        {
            ["say"] = $"Saved “{name}” ({FileRules.Size(data.Length)}) on the PC: {Shown(path)}. open with that path shows it to the person; drop with that path puts it into an app.",
            ["path"] = path, ["way"] = "file",
            ["log"] = $"Saved “{name}” ({FileRules.Size(data.Length)}) from it in {Shown(folder)}.",
        };
    }
}
