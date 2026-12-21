// Live view (the Mac's LiveView.swift): what goes to Flight Deck while an agent's run works a window here, and the
// line the panel shows about it. No window or deck here: Captain.Windows' LiveView takes the pictures and sends them.
//
// A picture of the worked window goes every so often (or the next as soon as the deck has taken the last in). The
// deck has the agent's own model describe each one, apart from the agent's turn, and keeps the last few descriptions
// for the agent to read. A picture in which nothing changed goes as a word, with no picture.

using System.Globalization;
using System.Text.Json.Nodes;
using Captain.Core.Pictures;

namespace Captain.Core;

public static class LiveFrames
{
    /// How often a picture goes, in seconds (0: the next as soon as the last was taken in), and how many descriptions
    /// the deck keeps.
    public static readonly double[] Paces = { 0, 0.5, 1, 2, 5 };
    public static readonly int[] Keeps = { 5, 10, 20 };
    /// The picture's longer side, in pixels: enough to tell what is where. (Exact places are read off a shot.)
    public const int Side = 960;
    /// JPEG quality, out of 100.
    public const int Quality = 60;
    /// Pictures the deck hasn't answered for yet, at most.
    public const int WaitingMost = 3;
    /// A picture the deck never answered for is counted as lost after this long, in seconds.
    public const double AnswerWait = 20;
    /// Two pictures are the same when no more than this share of their blocks differ.
    public const double SameShare = 0.002;
    /// The pictures are compared at about this width.
    public const int CompareWidth = 480;

    public static double FixPace(double pace) => Paces.Contains(pace) ? pace : 1;
    public static int FixKeep(int keep) => Keeps.Contains(keep) ? keep : 10;

    /// Whether two pictures of one size count as the same picture.
    public static bool Same(Dots? a, Dots b)
    {
        if (a == null || Change.Differ(a, b) is not { } d) return false;
        return d.Count <= d.On.Length * SameShare;
    }

    /// One message for the deck: a picture, or the word that nothing changed (*jpeg* null).
    public static JsonObject Frame(int seq, string slug, string app, string window, double pace, int keep, byte[]? jpeg)
    {
        var o = new JsonObject
        {
            ["type"] = "frame", ["seq"] = seq, ["agent"] = slug, ["app"] = Cut(app, 60), ["window"] = Cut(window, 120),
            ["every"] = pace, ["keep"] = FixKeep(keep),
        };
        if (jpeg != null)
        {
            o["image"] = Convert.ToBase64String(jpeg);
            o["image_type"] = "image/jpeg";
        }
        else o["same"] = true;
        return o;
    }

    static string Cut(string s, int n) => s.Length <= n ? s : s[..n];

    public static string OffWords(string why) => why switch
    {
        "privacy" => "Off for this run: your privacy gate is on, so nothing a window shows is sent to a model on the side.",
        "no_pictures" => "Off for this run: no model of this agent sees pictures.",
        "no_agent" => "Off for this run: the agent isn't up.",
        _ => "Off for this run: its pictures couldn't be described.",
    };

    /// What the person chose, in a line (Settings' overview).
    public static string Chosen(bool on, double pace) => !on ? "Off."
        : "On. A picture " + (pace <= 0 ? "as fast as they are described" : pace == 1 ? "every second" : $"every {pace.ToString("0.#", CultureInfo.InvariantCulture)} s")
          + " while an agent works a window.";

    public static string PaceLabel(double pace) => pace <= 0 ? "As fast as they are described"
        : pace == 1 ? "Every second" : $"Every {pace.ToString("0.#", CultureInfo.InvariantCulture)} s";

    /// The last picture that went, and what became of it: the line under the run in the panel.
    public sealed record Progress
    {
        /// Pictures sent this run, the last one's time, and when the deck said it was described (null: not yet).
        public int Pictures { get; init; }
        public DateTime? SentAt { get; init; }
        public DateTime? DoneAt { get; init; }
        /// Why the deck let the last picture go without describing it ("busy", "idle").
        public string? LetGo { get; init; }
        /// How long the one before took, while this one is still out.
        public double? TookBefore { get; init; }
        /// The last look at the window in which nothing had changed (later than the last picture).
        public DateTime? SameAt { get; init; }
        /// Why the deck ended the live view for this run.
        public string? Off { get; init; }

        public static string Ago(double s)
        {
            s = Math.Max(0, s);
            if (s < 10) return s.ToString("0.0", CultureInfo.InvariantCulture) + " s";
            if (s < 60) return $"{(int)s} s";
            return $"{(int)s / 60} min {(int)s % 60} s";
        }

        public string Words(DateTime now)
        {
            if (Off != null) return "Live view. " + OffWords(Off);
            if (SentAt is not { } sent) return "Live view: taking the first picture…";
            var o = $"Live view: picture {Pictures} sent {Ago((now - sent).TotalSeconds)} ago";
            if (DoneAt is { } done)
            {
                var took = Ago((done - sent).TotalSeconds);
                o += LetGo == "idle" ? ", held, not described: the agent isn't reading the live view (it wakes when it does)"
                    : LetGo != null ? ", not described (the deck was still on earlier ones)"
                    : $", described {Ago((now - done).TotalSeconds)} ago · took {took}";
            }
            else
            {
                o += ", being described…" + (TookBefore is { } t ? $" · the one before took {Ago(t)}" : "");
            }
            if (SameAt is { } same && same > sent) o += $" · nothing changed since (looked {Ago((now - same).TotalSeconds)} ago)";
            return o;
        }
    }
}
