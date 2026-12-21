// --selftest: one whole ask, driven from inside the app as a person would make it (SelfTest.swift's --selftest):
// pair if asked, bring the window in front, hold-the-key's trigger, type the task, send, follow the run to its
// answer, a follow-up, paste back (--keep-clipboard puts the person's clipboard back after). Pictures of the panel
// at each step go to --out; JSON goes to stdout. It always exits 0 once it ran: what happened is in the JSON.

using System.Windows;
using Captain.Core;
using Captain.Windows;

namespace CaptainForWindows;

static class SelfTest
{
    public static int Run(string[] args)
    {
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        Theme.Use(app);
        var code = 0;
        app.Startup += async (_, _) =>
        {
            try { await Drive(args); }
            catch (Exception e)
            {
                Program.Print(new Dictionary<string, object> { ["error"] = e.ToString() });
                code = 1;
            }
            app.Shutdown();
        };
        app.Run();
        return code;
    }

    static async Task<bool> Until(Func<bool> done, double seconds)
    {
        var end = DateTime.UtcNow + TimeSpan.FromSeconds(seconds);
        while (DateTime.UtcNow < end)
        {
            if (done()) return true;
            await Task.Delay(50);
        }
        return done();
    }

    static async Task Drive(string[] args)
    {
        var task = Program.Arg(args, "--selftest") ?? "What is this?";
        var follow = Program.Arg(args, "--followup");
        var action = Program.Arg(args, "--action");
        var outDir = Program.Arg(args, "--out") ?? Path.Combine(Path.GetTempPath(), "captain-selftest");
        Directory.CreateDirectory(outDir);
        var o = new Dictionary<string, object?>();
        var shots = new List<string>();
        string? timeout = null;

        var b = new Brain();
        var panel = new Panel(b);
        b.ShowPanel = (pt, kb) => panel.Open(pt, kb);
        b.FocusPanel = panel.TakeKeyboard;
        b.HidePanel = panel.Hide;
        b.OpenSettings = _ => { };
        void Shot(string name)
        {
            try
            {
                if (!panel.IsVisible) return;
                File.WriteAllBytes(Path.Combine(outDir, name + ".png"), panel.Picture());
                shots.Add(name + ".png");
            }
            catch (Exception e) { o["shot_error"] = e.Message; }
        }

        if (args.Contains("--pair"))
        {
            b.PairCodeShown = c => Program.Print(new Dictionary<string, object> { ["pair_code"] = c });
            var pairing = b.Connect();
            await Until(() => pairing.IsCompleted, 30);
            if (!pairing.IsCompleted) b.CancelPairing();
            o["paired"] = b.Connected;
            o["pair_note"] = b.ConnectNote;
        }
        else if (b.Connected) await b.RefreshMe();
        o["connected"] = b.Connected;
        o["me_error"] = b.MeError;
        o["agent"] = b.Agent?.name;
        o["actions"] = b.Actions.Select(a => a.id).ToList();
        o["label"] = b.Label;

        // The window the ask is about, in front; the pointer on it.
        var front = Program.Arg(args, "--front");
        IntPtr target = IntPtr.Zero;
        if (front != null)
        {
            target = Probe.FindWindow(front, Program.Arg(args, "--title"));
            o["front_found"] = target != IntPtr.Zero;
            for (var i = 0; i < 3 && !Native.TakeFront(target); i++) await Task.Delay(200);
            o["front_taken"] = Native.Root(Native.GetForegroundWindow()) == target;
            if (args.Contains("--point-center") && Native.GetWindowRect(target, out var r))
                Native.SetCursorPos(r.Left + r.Width / 2, r.Top + r.Height / 2);
            await Task.Delay(400);
        }

        b.Trigger(held: true);
        await Task.Delay(60);
        Shot("1-reading");
        if (!await Until(() => b.Phase == Phase.Compose, 15)) timeout = "capture";
        o["captured"] = b.Capture == null ? null : Debug.Describe(b.Capture);
        Shot("2-compose");

        if (timeout == null)
        {
            b.Typed = task;
            b.Notify();
            await Task.Delay(100);
            Shot("3-typed");
            await b.Send(action);
            o["send_error"] = b.Error;
            o["sent"] = b.LastSent;
            if (b.Phase == Phase.Running || await Until(() => b.Phase is Phase.Running or Phase.Finished, 20))
            {
                await Task.Delay(300);
                Shot("4-working");
                if (!await Until(() => b.Phase == Phase.Finished, 90)) timeout = "answer";
                await Task.Delay(200);
                Shot("5-answer");
            }
            else timeout ??= "send";
        }
        var run = b.Run;
        o["first_answer"] = run?.Answer;
        o["events"] = run?.Events.Count;
        o["steps"] = run == null ? 0 : new RunLog(run.Events, b.Agent?.name ?? "").Steps;
        o["log_head"] = b.LogText().Split('\n').Take(3).ToList();

        if (timeout == null && follow != null && b.Phase == Phase.Finished)
        {
            b.FollowUp = follow;
            b.Notify();
            await b.SendFollowUp();
            if (!await Until(() => b.Phase == Phase.Finished && b.Run != run, 90)) timeout = "followup";
            await Task.Delay(200);
            Shot("6-followup");
        }
        run = b.Run;
        o["answer"] = run?.Answer;
        o["error"] = run?.Error ?? b.Error;
        o["files"] = run?.Files.Select(f => f.path).ToList();
        o["history"] = b.History.Select(x => x.Asked).ToList();
        o["can_paste"] = b.CanPaste;

        if (timeout == null && args.Contains("--paste") && b.CanPaste && run != null)
        {
            // --keep-clipboard: the person's clipboard as it was afterwards, and the answer not in its history.
            var keep = args.Contains("--keep-clipboard");
            Clip.Quiet = keep;
            var kept = keep ? Clip.Keep() : null;
            await b.PasteBack();
            await Task.Delay(800);
            var text = target != IntPtr.Zero ? Debug.DocumentText(target) : "";
            o["pasted"] = text.Contains(run.Answer.Trim().Split('\n')[0], StringComparison.Ordinal);
            o["after_paste"] = text.Length > 600 ? text[..600] : text;
            if (keep) Clip.PutBack(kept);
        }

        // What the copy fallback did about the clipboard's history (Win+V), if it ran: it finishes after the capture.
        if (b.Capture?.SelectionFrom == "copy") await Until(() => Clip.LastForget.Length > 0, 5);
        o["clipboard_history"] = Clip.LastForget;
        o["shots"] = shots;
        o["out"] = outDir;
        o["timeout"] = timeout;
        panel.Hide();
        Program.Print(o);
    }
}
