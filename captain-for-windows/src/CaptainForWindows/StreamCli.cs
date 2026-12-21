// Going live, from the command line, for the checks (the Mac's StreamTest, GoLiveView.swift):
//
//   CaptainForWindows.exe --stream-test <address> [--key k] [--seconds n] [--size WxH] [--window] [--app] [--trust-local]
//
// Sends a made-up moving picture and a tone made in memory (nothing is played) for some seconds, to a server on this
// PC only. With --window the picture is a window of its own, taken from the screen as any window is. With --app the
// stream is run as the app runs one (GoLive): it finds its window by itself, says how it stands, and draws a second
// small window, in place of Captain's panel, in a corner. Prints a JSON report; the stream key is never in it.

using System.Diagnostics;
using Captain.Core.Stream;
using Captain.Windows.Stream;
using Forms = System.Windows.Forms;

namespace CaptainForWindows;

static class StreamCli
{
    public static int Test(string[] args)
    {
        var seconds = double.TryParse(Program.Arg(args, "--seconds"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var s) ? s : 6;
        var target = StreamTarget.Parse(Program.Arg(args, "--stream-test"), Program.Arg(args, "--key") ?? "");
        if (target == null) return Done(new() { ["ok"] = false, ["error"] = "an address like rtmp://127.0.0.1:1935/live and --key" });
        if (!target.Local) return Done(new() { ["ok"] = false, ["error"] = "a check streams to this PC only" });
        var size = Stage.SizeOf(Program.Arg(args, "--size") ?? "1280x720");
        var pipe = StagePipe.Make(target, size, 30, 2500, args.Contains("--trust-local"), out var problem);
        if (pipe == null) return Done(new() { ["ok"] = false, ["error"] = problem ?? "no encoder" });
        Forms.Application.EnableVisualStyles();
        return args.Contains("--app") ? App(pipe, target, seconds) : Plain(pipe, seconds, args.Contains("--window"));
    }

    static int Plain(StagePipe pipe, double seconds, bool ownWindow)
    {
        var report = new Dictionary<string, object> { ["ok"] = false, ["live"] = false };
        var ui = new Forms.Form { Visible = false };
        _ = ui.Handle;
        var timers = new List<Forms.Timer>();
        Forms.Form? window = null;
        var tick = 0;
        var phase = 0.0;
        var finished = false;

        void Every(int ms, Action a)
        {
            var t = new Forms.Timer { Interval = ms };
            t.Tick += (_, _) => a();
            t.Start();
            timers.Add(t);
        }

        void Finish()
        {
            if (finished) return;
            finished = true;
            foreach (var t in timers) t.Stop();
            pipe.Stop();
            report["pictures"] = pipe.Made;
            report["dropped"] = pipe.Dropped;
            report["bytes"] = pipe.Sent;
            report["window_pictures"] = pipe.WindowPictures;
            report["ok"] = report["live"] is true && !report.ContainsKey("end") && pipe.Made > 0;
            window?.Close();
            Thread.Sleep(700);                  // what was written leaves first
            Forms.Application.ExitThread();
        }

        pipe.Ended += why => ui.BeginInvoke(() =>
        {
            report["end"] = why;
            Finish();
        });
        pipe.Live += () => ui.BeginInvoke(() =>
        {
            report["live"] = true;
            // The tone: 20 ms at a time, straight into the mix.
            Every(20, () =>
            {
                var buf = new float[960 * 2];
                for (var i = 0; i < 960; i++)
                {
                    var v = (float)Math.Sin(phase) * 0.2f;
                    phase += 2 * Math.PI * 440 / StageMixer.Rate;
                    buf[i * 2] = v;
                    buf[i * 2 + 1] = v;
                }
                pipe.Mixer.Push(StageSource.App, buf);
            });
            if (ownWindow)
            {
                window = CheckWindow("Stream check", 640, 400, System.Drawing.Color.Gray);
                window.Show();
                var w = window;
                Every(1000 / 15, () =>
                {
                    tick++;
                    w.BackColor = Hue(tick % 90 / 90.0);
                });
                var later = new Forms.Timer { Interval = 600 };
                later.Tick += (_, _) =>
                {
                    later.Stop();
                    var said = pipe.Show(w.Handle, Environment.ProcessId, appSound: false);
                    var f = Captain.Windows.Pictures.WindowPicture.Frame(w.Handle);
                    report["window"] = $"{f.Width}x{f.Height}";
                    if (said != null) report["window_error"] = said;
                };
                later.Start();
            }
            else
            {
                Every(1000 / 30, () =>
                {
                    tick++;
                    var level = (byte)(40 + tick * 3 % 200);
                    pipe.Still(Plain(640, 360, b: (byte)(255 - level), g: 60, r: level), 640, 360);
                });
            }
            var end = new Forms.Timer { Interval = (int)(seconds * 1000) };
            end.Tick += (_, _) =>
            {
                end.Stop();
                Finish();
            };
            end.Start();
        });
        pipe.Start();
        Forms.Application.Run();
        return Done(report);
    }

    static int App(StagePipe pipe, StreamTarget target, double seconds)
    {
        var ui = new Forms.Form { Visible = false };
        _ = ui.Handle;
        var main = CheckWindow("Stream check", 640, 400, System.Drawing.Color.FromArgb(230, 26, 26));
        main.Show();
        var small = CheckWindow("Stream check panel", 300, 200, System.Drawing.Color.FromArgb(26, 217, 26));
        small.FormBorderStyle = Forms.FormBorderStyle.None;
        small.TopMost = true;
        small.Location = new System.Drawing.Point(800, 200);
        small.Show();
        var live = new GoLive
        {
            Working = () => new GoLiveRules.Target(Environment.ProcessId, main.Handle, "Stream check"),
            Panel = () => small.Handle,
        };
        var statuses = new List<string>();
        var watch = new Forms.Timer { Interval = 500 };
        watch.Tick += (_, _) =>
        {
            if (live.Status.Length > 0 && (statuses.Count == 0 || statuses[^1] != live.Status)) statuses.Add(live.Status);
        };
        watch.Start();
        live.Run(pipe, target.Host);
        var report = new Dictionary<string, object>();
        var end = new Forms.Timer { Interval = (int)((seconds + 2) * 1000) };
        end.Tick += (_, _) =>
        {
            end.Stop();
            var wasLive = live.State == GoLive.States.Live;
            long pictures = pipe.Made, dropped = pipe.Dropped, bytes = pipe.Sent, fromWindow = pipe.WindowPictures;
            live.Stop();
            main.Close();
            small.Close();
            var after = new Forms.Timer { Interval = 1500 };
            after.Tick += (_, _) =>
            {
                after.Stop();
                watch.Stop();
                report["ok"] = wasLive && pictures > 0 && live.State == GoLive.States.Off;
                report["live"] = wasLive;
                report["pictures"] = pictures;
                report["dropped"] = dropped;
                report["bytes"] = bytes;
                report["window_pictures"] = fromWindow;
                report["status"] = statuses;
                report["problem"] = live.Problem ?? "";
                Forms.Application.ExitThread();
            };
            after.Start();
        };
        end.Start();
        Forms.Application.Run();
        return Done(report);
    }

    /// A plain window of the check's own, that never takes the keyboard from the person.
    static Forms.Form CheckWindow(string title, int w, int h, System.Drawing.Color colour) => new NoFocusForm
    {
        Text = title,
        StartPosition = Forms.FormStartPosition.Manual,
        Location = new System.Drawing.Point(120, 160),
        ClientSize = new System.Drawing.Size(w, h),
        BackColor = colour,
        ShowInTaskbar = false,
        FormBorderStyle = Forms.FormBorderStyle.FixedSingle,
        MaximizeBox = false,
        MinimizeBox = false,
    };

    sealed class NoFocusForm : Forms.Form
    {
        protected override bool ShowWithoutActivation => true;
    }

    static System.Drawing.Color Hue(double h)
    {
        var i = (int)(h * 6) % 6;
        var f = h * 6 - Math.Floor(h * 6);
        double v = 0.9, p = v * 0.2, q = v * (1 - 0.8 * f), t = v * (1 - 0.8 * (1 - f));
        var (r, g, b) = i switch { 0 => (v, t, p), 1 => (q, v, p), 2 => (p, v, t), 3 => (p, q, v), 4 => (t, p, v), _ => (v, p, q) };
        return System.Drawing.Color.FromArgb((int)(r * 255), (int)(g * 255), (int)(b * 255));
    }

    static byte[] Plain(int w, int h, byte b, byte g, byte r)
    {
        var o = new byte[w * h * 4];
        for (var i = 0; i < o.Length; i += 4)
        {
            o[i] = b;
            o[i + 1] = g;
            o[i + 2] = r;
            o[i + 3] = 255;
        }
        return o;
    }

    static int Done(Dictionary<string, object> report)
    {
        Program.Print(new SortedDictionary<string, object>(report));
        return report.TryGetValue("ok", out var ok) && ok is true ? 0 : 1;
    }
}
