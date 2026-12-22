// Captain for Windows. Without flags: the tray app (TrayApp). With one, a tool that prints to the console:
//   --read [<target>] [--title <words>] [--delay <s>] [--doc] [--shot window|screen] [--png <file>]
//                                     reads the front window (or <target>'s) as an ask would, prints what it got
//   --select-text <target> --text <words> [--title <words>]
//                                     selects those words in the window's document (for the checks)
//   --close-tab <target> --tab <name> [--title <words>]
//                                     closes the one tab of that name (the checks' own file in Notepad)
//   --history-has <text>              whether the clipboard's history holds that text (yes or no, never its items)
//   --selftest "<task>" [--front <target>] [--title <words>] [--point-center] [--action <id>]
//              [--followup "<question>"] [--paste [--keep-clipboard]] [--pair] [--out <dir>]
//                                     one whole ask, driven from inside: prints JSON, keeps pictures of the panel
//   --outline <target>, --survey <apps.json> [--launch], --hands-trial [--kinds forms,wpf,web], --ocr-trial
//                                     the W0 probe (docs/captain-windows-w0.md)
//   --hands-link -deckURL <address> [--answers once,yes,none] [--off] [--ask-app] [--files <folder>] [--canvas] [--live <s>]
//                [--nobody] [--away]  the hands' channel against a deck, on the fixture (HandsCli.cs)
//   --selftest-hands [--only <parts>] every act and rule, on the fixture (HandsCli.cs)
//   --selftest-away [--verbose]       away mode's rules, with a stand-in person and deck (AwayCli.cs)
//   --selftest-voice [--deck <address> --token <t> --expect deck|pc [--made-in <s>] [--hears]] [--verbose]
//                                     the voice: what is said, whose words, the sound (at volume 0), listening (VoiceCli.cs)
//   --selftest-record [--out <recording.json>] [--verbose]
//                                     the recorder, on the fixture; --out writes a clean recording of it (RecordCli.cs)
//   --say "<line>" [--pc] [--deck <address> --token <t>] [--volume <0..1>]
//                                     says a line aloud, for a person's ears
//   --stream-test <address> [--key k] [--seconds n] [--size WxH] [--window] [--app] [--trust-local]
//                                     goes live to a server on this PC with a made-up picture and tone (StreamCli.cs)
//   --selftest-ship [--signed <exe>]  versions, the update note, the download, sign-in, signatures (ShipCli.cs)
//   --about                           version, build and who signed this copy, as JSON (any build)
// A release build refuses every tool but --about and --help (ShipCli.DevOnly).
// <target>: a program's name (notepad), pid:<n> or hwnd:<n>.

using System.Runtime.InteropServices;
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

    public static void Print(object o)
    {
        Console.WriteLine(JsonSerializer.Serialize(o, Json));
        Console.Out.Flush();
    }

    [DllImport("kernel32.dll")] static extern bool AttachConsole(int pid);
    [DllImport("kernel32.dll")] static extern IntPtr GetStdHandle(int which);

    /// A window app has no console: print to the one it was started from (unless its output goes elsewhere).
    static void Console_()
    {
        var h = GetStdHandle(-11);
        if (h == IntPtr.Zero || h == new IntPtr(-1)) AttachConsole(-1);
        Console.OutputEncoding = System.Text.Encoding.UTF8;
    }

    static readonly string[] Tools = { "--outline", "--survey", "--hands-trial", "--ocr-trial", "--about", "--read", "--select-text", "--close-tab", "--history-has", "--selftest", "--hands-link", "--selftest-hands", "--selftest-away", "--selftest-voice", "--selftest-record", "--say", "--stream-test", "--selftest-ship", "--help" };

    [STAThread]
    static int Main(string[] args)
    {
        // Captain's windows are drawn by the processor, not the graphics card. When the card's memory is full (a local
        // model loaded on it), WPF's Direct3D path draws nothing, without falling back by itself: an empty panel, a
        // white Settings window. These windows are small and mostly still, so drawing them in software costs next to
        // nothing; pictures of windows (WindowPicture) and going live don't go through WPF's drawing at all.
        System.Windows.Media.RenderOptions.ProcessRenderMode = System.Windows.Interop.RenderMode.SoftwareOnly;
        if (!args.Any(a => Tools.Contains(a))) return TrayApp.Run();
        Console_();
#if !DEBUG
        if (ShipCli.DevOnly.FirstOrDefault(args.Contains) is { } devFlag)
        {
            Console.Error.WriteLine($"{devFlag} exists only in a development build (dotnet build).");
            return 2;
        }
#endif
        try
        {
            // What a person or a release script can ask any build: its version and who signed it.
            if (args.Contains("--about")) return ShipCli.About();
            if (args.Contains("--selftest-ship")) return ShipCli.Selftest(args);
            if (args.Contains("--hands-link")) return HandsCli.Link(args);
            if (args.Contains("--selftest-hands")) return HandsCli.Selftest(args);
            if (args.Contains("--selftest-away")) return AwayCli.Selftest(args);
            if (args.Contains("--selftest-voice")) return VoiceCli.Selftest(args);
            if (args.Contains("--selftest-record")) return RecordCli.Selftest(args);
            if (args.Contains("--say")) return VoiceCli.Say(args);
            if (args.Contains("--stream-test")) return StreamCli.Test(args);
            if (args.Contains("--selftest")) return SelfTest.Run(args);
            if (args.Contains("--read")) return Debug.Read(args);
            if (args.Contains("--select-text")) return Debug.SelectText(args);
            if (args.Contains("--close-tab")) return Debug.CloseTab(args);
            if (args.Contains("--history-has")) return Debug.HistoryHas(args);
            if (args.Contains("--outline")) return Probe.Outline(args);
            if (args.Contains("--survey")) return Survey.Run(args);
            if (args.Contains("--hands-trial")) return HandsTrial.Run(args);
            if (args.Contains("--ocr-trial")) return OcrTrial.Run(args);
        }
        catch (Exception e)
        {
            Print(new Dictionary<string, object> { ["error"] = e.Message });
            return 1;
        }
        Console.WriteLine(Home.Debug
            ? "Captain for Windows. Run it without flags for the tray app. Tools: --read, --select-text, --close-tab, --history-has, --selftest, --hands-link, --selftest-hands, --selftest-away, --selftest-voice, --selftest-record, --say, " +
              "--stream-test, --selftest-ship, --outline, --survey, --hands-trial, --ocr-trial, --about (see Program.cs)."
            : "Captain for Windows. Run it without flags for the tray app; --about says its version and who signed it.");
        return 2;
    }
}
