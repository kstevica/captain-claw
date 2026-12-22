// Shipping from the command line (the Mac's ShipCLI.swift, hands plan H8; W6):
//
//   CaptainForWindows.exe --about            this copy's version, build and who signed it, as one line of JSON. Works in
//                                            any build: it reads nothing but the app itself.
//   CaptainForWindows.exe --selftest-ship [--signed <file.exe>] [--verbose]
//                                            versions, the update note, the download address, opening at sign-in and the
//                                            signature read (of this copy, and of a signed one with --signed). Opens no
//                                            window, asks no deck, changes nothing. A development build only.

using System.Text.Json;
using Captain.Core;
using Captain.Windows;

namespace CaptainForWindows;

static class ShipCli
{
    /// The app people get has no command line into the screen or into acting: a flag is something any program on the
    /// PC can pass, and the app's rights would answer it. Those tools are in a development build only.
    public static readonly string[] DevOnly =
    {
        "--outline", "--survey", "--hands-trial", "--ocr-trial", "--read", "--select-text", "--close-tab", "--history-has",
        "--selftest", "--hands-link", "--selftest-hands", "--selftest-away", "--selftest-voice", "--selftest-record", "--say",
        "--stream-test", "--selftest-ship",
    };

    public static int About()
    {
        var s = Signatures.Mine();
        var o = new SortedDictionary<string, object>
        {
            ["product"] = Updates.Product, ["version"] = Home.Version, ["build"] = Home.Build, ["debug"] = Home.Debug,
            ["signed"] = AppSignature.KindWord(s.Kind), ["signer"] = s.Signer, ["issuer"] = s.Issuer, ["timestamped"] = s.Timestamped,
            ["words"] = s.Words,
        };
        Console.WriteLine(JsonSerializer.Serialize(o, new JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        return 0;
    }

    static int _passed;
    static readonly List<string> Failed = new();
    static bool _verbose;

    static void Check(string name, bool pass, string note = "")
    {
        if (pass) _passed++;
        else Failed.Add(name);
        Console.WriteLine((pass ? "PASS " : "FAIL ") + name + ((!pass || _verbose) && note.Length > 0 ? " — " + note : ""));
        Console.Out.Flush();
    }

    public static int Selftest(string[] args)
    {
        _verbose = args.Contains("--verbose");

        // ── Versions ──
        Check("a version is up to four dotted numbers; trailing zeros don't count",
            Updates.Key("0.5.0")!.SequenceEqual(new[] { 0, 5 }) && Updates.Key("1")!.SequenceEqual(new[] { 1 }) && Updates.Key("0.0")!.SequenceEqual(new[] { 0 }));
        Check("anything else is no version: words, signs, five parts, nothing",
            Updates.Key("dev") == null && Updates.Key("") == null && Updates.Key("1.2.3.4.5") == null && Updates.Key("1..2") == null
            && Updates.Key("-1.0") == null && Updates.Key("1.0-beta") == null && Updates.Key("9999999") == null);
        Check("older, same, newer — by numbers, not by letters",
            Updates.Compare("0.9.0", "0.10.0") == UpdateState.Update && Updates.Compare("0.2", "0.2.0") == UpdateState.Same
            && Updates.Compare("1.0", "0.9.9") == UpdateState.Ahead && Updates.Compare("dev", "0.2.0") == UpdateState.Unknown);
        Check("this copy says which it is", Home.Version == "dev" || Updates.Key(Home.Version) != null, Home.Version);
        Check("its windows are drawn in software, so a graphics card full of a local model can't blank them",
            System.Windows.Media.RenderOptions.ProcessRenderMode == System.Windows.Interop.RenderMode.SoftwareOnly);

        // ── What the deck said ──
        var u = new Updates("0.2.0");
        u.Heard(new Dictionary<string, object?> { ["version"] = "0.3.0", ["state"] = "same", ["download"] = true });
        Check("a newer version is offered — worked out here, whatever the deck called it",
            u.Offer && u.State == UpdateState.Update && u.Line == "Captain for Windows 0.3.0 is ready — this one is 0.2.0.", u.Line);
        u.Later = "0.3.0";
        Check("“Later” puts that version off, and only that one", !u.Offer && u.State == UpdateState.Update);
        u.Heard(new Dictionary<string, object?> { ["version"] = "0.3.1", ["download"] = true });
        Check("the next version is offered again", u.Offer && u.Served == "0.3.1");
        u.Heard(new Dictionary<string, object?> { ["version"] = "0.1.9", ["download"] = true, ["own"] = true });
        Check("an older build of the deck's own: said, not offered — the deck is the one behind",
            !u.Offer && u.DeckBehind && u.Line.Contains("newer than your Flight Deck's copy (0.1.9)"), u.Line);
        u.Heard(new Dictionary<string, object?> { ["version"] = "<b>9.9</b>\n", ["download"] = true });
        Check("a version that isn't one is not shown and offers nothing", u.Served.Length == 0 && !u.Offer);
        var dev = new Updates("dev");
        dev.Heard(new Dictionary<string, object?> { ["version"] = "0.3.0", ["download"] = true });
        Check("a development build is offered nothing", !dev.Offer && dev.Line.Contains("development build"), dev.Line);

        // ── Where the download is ──
        Check("the download is the deck's own, on the address the person connected to",
            Updates.DownloadUrl("https://deck.example.com/") == "https://deck.example.com/fd/clip/win-app.zip"
            && Updates.DownloadUrl("http://localhost:25080") == "http://localhost:25080/fd/clip/win-app.zip");
        Check("an address that isn't a web address opens nothing",
            Updates.DownloadUrl("") == null && Updates.DownloadUrl("file:///C:/Windows") == null
            && Updates.DownloadUrl("javascript:alert(1)") == null && Updates.DownloadUrl("deck.example.com") == null);

        // ── Opening at sign-in ──
        var exe = Environment.ProcessPath ?? "";
        Check("opening at sign-in runs this copy, quoted, with nothing after it",
            StartAtSignIn.ValueFor(exe) == $"\"{exe}\"" && StartAtSignIn.IsThis(StartAtSignIn.ValueFor(exe), exe));
        Check("…and a value left by a copy somewhere else isn't this one",
            !StartAtSignIn.IsThis("\"C:\\Elsewhere\\Captain for Windows.exe\"", exe) && !StartAtSignIn.IsThis("", exe) && !StartAtSignIn.IsThis(null, exe));

        // ── Who signed it ──
        var mine = Signatures.Mine();
        Check("this copy's signature is read (a development build is normally not signed)",
            mine.Kind is AppSignature.Kinds.None or AppSignature.Kinds.Untrusted or AppSignature.Kinds.Trusted, $"{mine.Kind}: {mine.Words}");
        // Windows' own files are mostly catalogue-signed (no signature inside the file): what matters is that none of
        // them reads as broken, and that a file with no signature reads as none.
        var windows = Signatures.Read(Path.Combine(Environment.SystemDirectory, "notepad.exe"));
        Check("a file of Windows' own never reads as broken", windows.Kind != AppSignature.Kinds.Broken, $"{windows.Kind}");
        var plain = Path.Combine(Path.GetTempPath(), $"captain-ship-{Environment.ProcessId}.exe");
        try
        {
            File.WriteAllBytes(plain, new byte[] { (byte)'M', (byte)'Z', 0, 0 });
            Check("a file with no signature reads as not signed", Signatures.Read(plain).Kind == AppSignature.Kinds.None);
        }
        finally { try { File.Delete(plain); } catch { } }
        if (Program.Arg(args, "--signed") is { } signed)
        {
            var s = Signatures.Read(signed);
            Check("a signed copy names who signed it", s.Kind != AppSignature.Kinds.None && s.Signer.Length > 0, $"{s.Kind}: {s.Signer}, {s.Words}");
            // A copy changed after it was signed: one byte near the end, in a copy of its own.
            var changed = Path.Combine(Path.GetTempPath(), $"captain-ship-changed-{Environment.ProcessId}.exe");
            try
            {
                var bytes = File.ReadAllBytes(signed);
                bytes[bytes.Length / 2] ^= 0x5A;
                File.WriteAllBytes(changed, bytes);
                var c = Signatures.Read(changed);
                Check("…and a copy changed since reads as broken", c.Kind == AppSignature.Kinds.Broken, $"{c.Kind}: {c.Words}");
            }
            finally { try { File.Delete(changed); } catch { } }
        }

        Program.Print(new Dictionary<string, object> { ["ok"] = Failed.Count == 0, ["passed"] = _passed, ["failed"] = Failed });
        return Failed.Count == 0 ? 0 : 1;
    }
}
