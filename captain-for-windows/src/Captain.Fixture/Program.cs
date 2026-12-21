// Captain.Fixture --kind forms|wpf|closed|hands --state <file> [--x <px> --y <px>] [--canvas]
// A window of known controls that writes down what happened to it, after every change, as JSON in <file>.
// forms: classic Win32 controls (WinForms wraps them) and a real Win32 menu bar, as older Windows apps have.
// wpf:   the same controls in WPF.
// closed: an app that doesn't share its text (drawn words, a selection Ctrl+C copies), for the ask's fallbacks.
// hands: the Mac's hands fixture for Windows: plain controls, and what the rules need (Send, a confirm, a secret);
//        a WinForms part and a page (WebView2) inside it; --canvas opens its drawn window too.
// Each shows without taking focus, so starting one never pulls the person's window from them.

using System.IO;
using System.Text.Json;

namespace Captain.Fixture;

public sealed class State
{
    readonly string _path;
    readonly Dictionary<string, object> _values = new();

    public State(string path) { _path = path; }

    public object? this[string key] => _values.GetValueOrDefault(key);

    public void Set(string key, object value) { _values[key] = value; Write(); }

    public void Bump(string key) => Set(key, Int(key) + 1);

    /// Set without writing the file: the next change writes it.
    public void Quiet(string key, object value) => _values[key] = value;

    public int Int(string key) => _values.GetValueOrDefault(key) as int? ?? 0;

    public void Write()
    {
        var tmp = _path + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(_values));
        // The test may be reading the file just then: it is put in place again a moment later.
        for (var i = 0; ; i++)
        {
            try
            {
                File.Move(tmp, _path, true);
                return;
            }
            catch (Exception e) when ((e is IOException or UnauthorizedAccessException) && i < 40) { Thread.Sleep(10); }
        }
    }
}

static class Program
{
    static string? Arg(string[] args, string name)
    {
        var i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    [STAThread]
    static int Main(string[] args)
    {
        var kind = Arg(args, "--kind") ?? "forms";
        var path = Arg(args, "--state");
        if (path == null) { Console.Error.WriteLine("--state <file> is needed"); return 2; }
        var x = int.TryParse(Arg(args, "--x"), out var px) ? px : 80;
        var y = int.TryParse(Arg(args, "--y"), out var py) ? py : 80;
        var state = new State(path);
        if (kind is "wpf" or "closed" or "hands")
        {
            var app = new System.Windows.Application();
            app.Run(kind switch
            {
                "wpf" => new WpfFixture(state, x, y),
                "hands" => new HandsFixture(state, x, y, args.Contains("--canvas")),
                _ => new ClosedFixture(state, x, y),
            });
        }
        else
        {
            System.Windows.Forms.Application.EnableVisualStyles();
            System.Windows.Forms.Application.SetHighDpiMode(System.Windows.Forms.HighDpiMode.PerMonitorV2);
            System.Windows.Forms.Application.Run(new FormsFixture(state, x, y));
        }
        return 0;
    }
}
