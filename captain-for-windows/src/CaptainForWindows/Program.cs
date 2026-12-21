// Captain for Windows. W0 (measuring before building), as the Mac app's hands plan H0:
//   --outline <target>                prints a window as an agent would read it, then its counts
//   --survey <apps.json> [--launch]   reads each app's front window and counts (numbers only, never text)
//   --hands-trial [--kinds forms,wpf,web] [--no-front]
//                                     opens fixture windows of its own and tries each way of acting on them:
//                                     behind other windows, minimized, in front
//   --ocr-trial                       how well Windows' OCR reads small text and drawn keys
//   --about                           version
// <target>: a program's name (notepad), pid:<n> or hwnd:<n>; --title <words> picks among its windows.

using System.Text.Encodings.Web;
using System.Text.Json;

namespace CaptainForWindows;

static class Program
{
    public static string? Arg(string[] args, string name)
    {
        var i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    public static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Print(object o) => Console.WriteLine(JsonSerializer.Serialize(o, Json));

    [STAThread]
    static int Main(string[] args)
    {
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        try
        {
            if (args.Contains("--outline")) return Probe.Outline(args);
            if (args.Contains("--survey")) return Survey.Run(args);
            if (args.Contains("--hands-trial")) return HandsTrial.Run(args);
            if (args.Contains("--ocr-trial")) return OcrTrial.Run(args);
            if (args.Contains("--about"))
            {
                Console.WriteLine($"Captain for Windows {typeof(Program).Assembly.GetName().Version} (W0: the probe only)");
                return 0;
            }
        }
        catch (Exception e)
        {
            Print(new Dictionary<string, object> { ["error"] = e.Message });
            return 1;
        }
        Console.WriteLine("Captain for Windows: W0 probe. Flags: --outline <target>, --survey <apps.json> [--launch], " +
                          "--hands-trial [--kinds forms,wpf,web], --ocr-trial, --about");
        return 2;
    }
}
