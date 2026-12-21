// --survey <apps.json> [--launch] [--only name,name]
// apps.json: [{"name": "Notepad", "exe": "notepad", "title": "...", "launch": "aumid:<AppUserModelID>" or a path}]
// "exe" may list several program names with | (a Store app's window belongs to ApplicationFrameHost).
// Reads each app's front window and prints counts only, never text. With --launch an app that isn't running is
// started, measured and its window closed again (closed politely; a program is never killed).

using System.Diagnostics;
using System.Text.Json;
using Captain.Windows;

namespace CaptainForWindows;

static class Survey
{
    record App(string name, string exe, string? title, string? launch, string? @class);

    static int Settle = 2500;

    public static int Run(string[] args)
    {
        var path = Program.Arg(args, "--survey") ?? "";
        var apps = JsonSerializer.Deserialize<List<App>>(File.ReadAllText(path)) ?? new();
        var only = Program.Arg(args, "--only")?.Split(',').ToHashSet(StringComparer.OrdinalIgnoreCase);
        var launch = args.Contains("--launch");
        if (int.TryParse(Program.Arg(args, "--settle-ms"), out var settle)) Settle = settle;
        var rows = new List<Dictionary<string, object>>();
        foreach (var app in apps)
        {
            if (only != null && !only.Contains(app.name)) continue;
            Console.Error.WriteLine($"survey: {app.name}");
            rows.Add(Uia.OnMta(() => One(app, launch)));
        }
        Program.Print(rows);
        return 0;
    }

    static Dictionary<string, object> One(App app, bool launch)
    {
        var row = new Dictionary<string, object> { ["app"] = app.name };
        var hwnd = Probe.FindWindow(app.exe, app.title, app.@class);
        var launched = false;
        if (hwnd == IntPtr.Zero && launch && app.launch != null)
        {
            var before = Native.TopWindows().ToHashSet();
            try
            {
                if (app.launch.StartsWith("aumid:"))
                    Process.Start(new ProcessStartInfo("explorer.exe", "shell:AppsFolder\\" + app.launch[6..]) { UseShellExecute = true });
                else
                    Process.Start(new ProcessStartInfo(app.launch) { UseShellExecute = true });
            }
            catch (Exception e) { row["state"] = "couldn't start: " + e.Message; return row; }
            var sw = Stopwatch.StartNew();
            while (sw.Elapsed.TotalSeconds < 20)
            {
                Thread.Sleep(500);
                var h = Probe.FindWindow(app.exe, app.title, app.@class);
                if (h != IntPtr.Zero && !before.Contains(h)) { hwnd = h; break; }
            }
            launched = hwnd != IntPtr.Zero;
            row["ms_to_window"] = Probe.Ms(sw);
            if (launched) Thread.Sleep(Settle);   // a new window fills in
        }
        row["launched_by_probe"] = launched;
        if (hwnd == IntPtr.Zero) { row["state"] = launch ? "no window" : "not running"; return row; }
        try
        {
            foreach (var (k, v) in Probe.Measure(hwnd)) row[k] = v;
        }
        catch (Exception e) { row["error"] = e.Message; }
        if (launched) Native.PostMessage(hwnd, Native.WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
        return row;
    }
}
