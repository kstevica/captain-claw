// Drag, drop, and the wheel and a pinch at a point. Nothing an app tells UI Automation stands for "pick this up and
// let it go over there", so these are done with the real pointer: it travels to the thing as the agent's (the
// overlay pointer), the button goes down, the thing is carried in small steps, held a moment over the place, and let
// go. `drag` carries what is in a window (a slider's knob, a card, a file's icon); `drop` carries files from the
// PC's disk into a window, as a copy, never a move, from a small window of Captain's own (FileDropSource).
//
// The person's mouse wins here too: moved by hand while the button is held, the thing is carried back to where it
// was and let go there.
//
// The wheel turned at a point, and a zoom there (Ctrl+wheel, the wheel alone, or a two-finger pinch), are for what
// has no scroll bar or zoom control to ask: a canvas, a map, a picture. What an app makes of them is its own
// business; the answer says what changed in the picture.

using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Captain.Core.Hands;
using Captain.Windows.Pictures;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    /// Where a file drop begins (null: files can't be dropped here).
    public FileDropSource? DropSource = FileDropSource.Shared;
    /// The agent's pointer, put at a point at once (it goes along with a carry).
    public Action<Native.POINT>? PointerAt;

    /// One end of a drag.
    sealed class DragEnd
    {
        public RunningApp T = null!;
        public IntPtr Win;
        public Native.POINT Pt;
        /// For the answer ("button “Card A”").
        public string Name = "";
        /// For the record, which never holds what was read off a window.
        public string LogName = "";
        /// The thing there, when it is known by ref or by name.
        public UIA.IUIAutomationElement? El;
        public int Type;
        public string Label = "";
        /// Screen pixels to one unit of the request's own measure, across and down (a picture's unit; a point for a
        /// thing known by ref).
        public double Kx = 1, Ky = 1;
        /// A place reached by a distance: it may be on no window at all.
        public bool Free;
    }

    static readonly Regex RefShape = new("^[et][0-9]+$");

    [DllImport("user32.dll")] static extern IntPtr MonitorFromPoint(Native.POINT pt, uint flags);

    /// The end a request names: a point in the last picture (at), a text read off a picture (ref "t7"), or a thing in
    /// the window (ref, find).
    async Task<DragEnd> DragEndOf(JsonObject req)
    {
        if (req["at"] != null)
        {
            var t = TargetApp(req);
            var win = Window(t, req);
            Enter(t, win, Use.Read);
            var place = PicturePlace(t, win, req["at"], req["of"]);
            var p = (X: place.X, Y: place.Y);
            var at = Pair(req["at"]) ?? (0, 0);
            // A point that can mean two places: what is at both tells which, or nothing is dragged.
            if (req["alone"] != null)
            {
                (double X, double Y)? other = null;
                try
                {
                    var o = PicturePlace(t, win, req["alone"], req["of"]);
                    other = (o.X, o.Y);
                }
                catch (Fail) { }
                if (other is { } ob)
                {
                    using var read = await ReadWindow(win);
                    if (MeantAlone(req, p, ob, read).Alone)
                    {
                        p = ob;
                        at = Pair(req["alone"]) ?? at;
                    }
                }
            }
            var frame = WindowPicture.Frame(win);
            var unit = WindowPicture.UnitOf(win);
            return new DragEnd
            {
                T = t, Win = win,
                Pt = new Native.POINT { X = (int)Math.Round(frame.Left + p.X * unit), Y = (int)Math.Round(frame.Top + p.Y * unit) },
                Name = $"the point ({(int)at.X}, {(int)at.Y})", LogName = "a point", Kx = place.Kx * unit, Ky = place.Ky * unit,
            };
        }
        if (J.S(req, "ref") is { } r && IsSeenRef(r))
        {
            if (!_seenRefs.TryGetValue(r, out var entry)) throw NoSeen(r);
            var t = AppOf(entry.Pid);
            if (!Native.IsWindow(entry.Win)) throw new Fail("gone", $"The window that had {r} has closed.");
            Enter(t, entry.Win, Use.Read);
            using var read = await ReadWindow(entry.Win);
            var want = OutlineText.Norm(entry.Text);
            var same = read.Texts.Where(x => OutlineText.Norm(x.Text) == want).ToList();
            var now = same.FirstOrDefault(x => Captain.Core.Pictures.Geometry.Near(x.Box, entry.Box)) ?? (same.Count == 1 ? same[0] : null)
                ?? throw new Fail("look_again", $"{Called(entry.Text)} ({r}) is no longer where it was. See again.");
            entry.Box = now.Box;
            return new DragEnd
            {
                T = t, Win = entry.Win, Pt = OnScreen(read, now.Box.MidX, now.Box.MidY), Name = Called(now.Text, r), LogName = "a piece of text",
                Kx = read.Pic.Unit, Ky = read.Pic.Unit,
            };
        }
        var e = TargetElement(req).Entry;
        var app = AppOf(e.Pid);
        if (Pat<UIA.IUIAutomationScrollItemPattern>(e.Ui, Uia.Pattern.ScrollItem) is { } sip)
        {
            try { sip.ScrollIntoView(); await Task.Delay(150); } catch { }
        }
        var d = Desc(e);
        if (Uia.Rect(e.Ui, cached: false) is not { } box || box.W <= 2 || box.H <= 2) throw new Fail("cant", $"{d} has no place on screen.");
        var u = WindowPicture.UnitOf(e.Window);
        return new DragEnd
        {
            T = app, Win = e.Window, Pt = new Native.POINT { X = (int)(box.X + box.W / 2), Y = (int)(box.Y + box.H / 2) },
            Name = d, LogName = d, El = e.Ui, Type = e.Type, Label = e.Label, Kx = u, Ky = u,
        };
    }

    /// Where a drag ends: by=[dx, dy] from where it began, or to = a ref, a name or a point (to_app, to_window: in
    /// another window).
    async Task<DragEnd> DragTarget(JsonObject req, DragEnd a)
    {
        if (req["by"] != null)
        {
            if (Pair(req["by"]) is not { } by || Math.Abs(by.X) + Math.Abs(by.Y) < 1)
                throw new Fail("bad_request", "by is how far to drag: [dx, dy], right and down counted up.");
            var pt = new Native.POINT { X = (int)Math.Round(a.Pt.X + by.X * a.Kx), Y = (int)Math.Round(a.Pt.Y + by.Y * a.Ky) };
            if (MonitorFromPoint(pt, 0 /* MONITOR_DEFAULTTONULL */) == IntPtr.Zero) throw new Fail("bad_request", "That far is off the screen.");
            return new DragEnd { T = a.T, Win = a.Win, Pt = pt, Name = $"a place {(int)by.X}, {(int)by.Y} from there", LogName = "another place", Free = true };
        }
        var to = req["to"] ?? throw new Fail("bad_request",
            "Say where the drag ends: to (a ref, what the place is called, or a point [x, y] in the last picture) or by ([dx, dy]).");
        var r = new JsonObject();
        var other = J.S(req, "to_app") is { Length: > 0 } oa ? oa : null;
        r["app"] = other ?? $"pid:{a.T.Pid}";
        if (req["to_window"] is { } w && !(w is JsonValue v && v.TryGetValue<string>(out var ws) && ws.Length == 0))
            r["window"] = w.DeepClone();
        else if (other == null && WindowsOf(a.T.Pid).IndexOf(a.Win) is var i and >= 0)
            r["window"] = i + 1;                    // the window the drag begins in
        if (Pair(to) != null)
        {
            r["at"] = to.DeepClone();
            if ((req["to_of"] ?? req["of"]) is { } of) r["of"] = of.DeepClone();
        }
        else if (to is JsonValue tv && tv.TryGetValue<string>(out var s) && s.Trim().Length > 0)
        {
            s = s.Trim();
            if (RefShape.IsMatch(s))
            {
                r["ref"] = s;
                r.Remove("app");
                r.Remove("window");
            }
            else
            {
                r["find"] = s;
                if (req["to_kind"] is { } k) r["kind"] = k.DeepClone();
            }
        }
        else throw new Fail("bad_request", "to is a ref (“e14”), what the place is called (“Done”), or a point [x, y] in the last picture.");
        var b = await DragEndOf(r);
        AppOf(a.T.Pid);                             // the app the agent works is still the one the drag began in
        return b;
    }

    static double Hover(JsonObject req, double usual) => Math.Clamp(J.D(req, "hover") ?? usual, 0.1, 5);

    static bool OnScreenWin(IntPtr win) => win != IntPtr.Zero && Native.IsWindow(win) && Native.IsWindowVisible(win) && !Native.IsIconic(win);

    /// Why letting something go at *b* needs the person's yes.
    static string? DropRisk(DragEnd b, int? fromPid)
    {
        if (b.El != null && RiskOfPressing(b.El, b.Type, b.Label, b.Win) is { } why) return why;
        // Into a browser from somewhere else: a page may send what it is given.
        if (fromPid != b.T.Pid && Apps.IsBrowser(b.T.Exe)) return $"what is dropped on a page in {b.T.Name} may be uploaded";
        return null;
    }

    // ── drag ──

    async Task<JsonObject> Drag(JsonObject req)
    {
        if (!AllowPointer) throw new Fail("needs_pointer", "A drag is done with the pointer, and the pointer isn't allowed here.");
        var a = await DragEndOf(req);
        var b = await DragTarget(req, a);
        if (Math.Sqrt(Math.Pow(b.Pt.X - a.Pt.X, 2) + Math.Pow(b.Pt.Y - a.Pt.Y, 2)) < 3)
            throw new Fail("bad_request", "The drag would end where it begins.");
        if (!OnScreenWin(a.Win) || !OnScreenWin(b.Win)) throw new Fail("needs_window", "A drag needs its windows on screen: show them first.");
        var crosses = b.T.Pid != a.T.Pid || a.Win != b.Win;
        if (crosses) Enter(a.T, a.Win, Use.Act);
        await Confirm(b.T, b.Win, $"drag {a.Name} to {b.Name}", DropRisk(b, a.T.Pid));
        var rest = Hover(req, 0.3);
        return await WithEffects(b.T, b.Win, null, async () =>
        {
            await PointerDrag(a, b, rest);
            return new Done($"Dragged {a.Name} to {b.Name}.", "pointer", Log: $"Dragged {a.LogName} to {b.LogName}.");
        }, most: 0.8);
    }

    // ── drop ──

    public const int MaxDropFiles = 20;

    /// The files a drop names, each one there and none of them one an agent never handles.
    static List<string> DropFiles(JsonObject req)
    {
        var names = new List<string>();
        if (J.S(req, "path") is { } one && one.Trim().Length > 0) names.Add(one.Trim());
        if (req["paths"] is JsonArray many)
            foreach (var n in many)
                if (n is JsonValue v && v.TryGetValue<string>(out var s) && s.Trim().Length > 0) names.Add(s.Trim());
        if (names.Count == 0)
            throw new Fail("bad_request", "Say which file to drop: path (“~\\Documents\\plan.pdf”, or a whole path), or paths for several.");
        if (names.Count > MaxDropFiles) throw new Fail("bad_request", $"At most {MaxDropFiles} files in one drop; this names {names.Count}.");
        var places = FileRules.Places.OfThisPc();
        return names.Select(name =>
        {
            var full = FullPath(name);
            long? size = File.Exists(full) ? new FileInfo(full).Length : null;
            if (FileRules.Why(full, places, size) is { } why) throw new Fail("never", why);
            if (!File.Exists(full) && !Directory.Exists(full)) throw new Fail("not_found", $"There is no “{name}” on this PC.");
            return full;
        }).ToList();
    }

    /// A path as the agent gave it (~ for the user folder, %VARIABLES%), made whole.
    static string FullPath(string name)
    {
        var s = Environment.ExpandEnvironmentVariables(name.Trim().Trim('"'));
        if (s == "~" || s.StartsWith("~/") || s.StartsWith("~\\"))
            s = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), s.Length > 2 ? s[2..] : "");
        try { return Path.GetFullPath(s); }
        catch (Exception) { throw new Fail("bad_request", $"“{name}” isn't a path."); }
    }

    async Task<JsonObject> Drop(JsonObject req)
    {
        if (!AllowPointer) throw new Fail("needs_pointer", "A file is dropped with the pointer, and the pointer isn't allowed here.");
        var files = DropFiles(req);
        var r = (JsonObject)req.DeepClone();
        r.Remove("path");
        r.Remove("paths");
        var b = await DragEndOf(r);
        if (!OnScreenWin(b.Win)) throw new Fail("needs_window", "The window isn't on screen: show it first.");
        var what = files.Count == 1 ? $"“{Path.GetFileName(files[0].TrimEnd('\\'))}”" : $"{files.Count} files";
        await Confirm(b.T, b.Win, $"drop {what} on {b.Name}", DropRisk(b, null));
        var rest = Hover(req, 0.5);
        return await WithEffects(b.T, b.Win, null, async () =>
        {
            await PointerDrop(files, b, rest, what);
            return new Done($"Dropped {what} on {b.Name}.", "pointer",
                Log: $"Dropped {(files.Count == 1 ? "a file" : $"{files.Count} files")} on {b.LogName}.");
        }, most: 1.0);
    }

    // ── The pointer's part ──

    bool MayGoOn => !Gate.Store.IsStopped(Gate.Agent) && !Gate.Paused && Dropped?.Invoke() != true;

    /// Is *e*'s own thing (or its window) what is at its point, and not something lying over it?
    bool Holds(DragEnd e)
    {
        if (e.Free) return true;
        var top = Native.Root(Native.WindowFromPoint(e.Pt));
        if (top == IntPtr.Zero || (top != e.Win && top != KeyWindow(e.Win) && Apps.PidOf(top) != e.T.Pid)) return false;
        if (e.El == null) return true;
        try
        {
            var hit = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = e.Pt.X, y = e.Pt.Y });
            return hit != null && IsSame(hit, e.El);
        }
        catch { return false; }
    }

    static string WhatCovers(DragEnd e)
    {
        var top = Native.Root(Native.WindowFromPoint(e.Pt));
        if (top == IntPtr.Zero || Apps.PidOf(top) == e.T.Pid) return "Something else";
        var title = Title(top);
        return title.Length > 0 ? $"The window “{title}”" : Apps.Of(Apps.PidOf(top)) is { } app ? $"A window of {app.Name}" : "Another window";
    }

    /// The window in front for the pointer's work; the answer puts back the one that was — unless the person wants the
    /// agent's window in front.
    async Task<Func<Task>> FrontFor(IntPtr win, string notDone)
    {
        var was = Native.GetForegroundWindow();
        var wasFront = InFront(win);
        if (!wasFront)
        {
            Native.TakeFront(win);
            await Poll(1.5, () => InFront(win));
        }
        if (!InFront(win)) throw new Fail("needs_front", $"The pointer works only the window in front, and “{Title(win)}” couldn't be brought there, so {notDone}.");
        await Task.Delay(150);
        return async () =>
        {
            if (wasFront || Gate.Store.Front || was == IntPtr.Zero || !Native.IsWindow(was)) return;
            await Task.Delay(150);
            Native.TakeFront(was);
        };
    }

    /// Why a carry was broken off, as the answer to the agent.
    Fail Broken(string what)
    {
        try { Gate.General(); }
        catch (Fail f) { return f; }
        if (Gate.Paused) return new Fail("paused", $"The person is using that window themself, so {Gate.Who} is paused. {what}");
        return new Fail("interrupted", $"The person moved the mouse while {Gate.Who} had it. {what} Try once more when they are not using it.");
    }

    /// A carry under way: where Captain last put the pointer, and since when it has it.
    sealed class Carrying
    {
        public Native.POINT At;
        public long Since = Environment.TickCount64;
        /// The person took the mouse: it moved by hand, or isn't where Captain put it.
        public bool Taken()
        {
            if (InputWatch.LastRealMove > Since) return true;
            Native.GetCursorPos(out var now);
            return Math.Abs(now.X - At.X) > 6 || Math.Abs(now.Y - At.Y) > 6;
        }
    }

    void MoveHeld(Carrying c, int x, int y)
    {
        c.At = new Native.POINT { X = x, Y = y };
        Input.MoveTo(x, y);
        PointerAt?.Invoke(c.At);
    }

    /// Something is being carried with the button held just now (the self-test moves the mouse then, as a hand would).
    public volatile bool CarryingNow;

    /// The button is down at *from*: a first short pull (an app waits for one before it calls it a drag), the way, a
    /// moment over the place. False: the person stopped it or moved the mouse — the caller lets go.
    async Task<bool> Carry(Carrying c, Native.POINT from, Native.POINT to, double unit, double hover)
    {
        CarryingNow = true;
        try { return await CarryOn(c, from, to, unit, hover); }
        finally { CarryingNow = false; }
    }

    async Task<bool> CarryOn(Carrying c, Native.POINT from, Native.POINT to, double unit, double hover)
    {
        double len = Math.Max(1, Math.Sqrt(Math.Pow(to.X - from.X, 2) + Math.Pow(to.Y - from.Y, 2)));
        double ux = (to.X - from.X) / len, uy = (to.Y - from.Y) / len;
        // Past the distance Windows waits for before a press becomes a drag (a few pixels each way).
        var pull = Math.Max(4, Native.GetSystemMetrics(68 /* SM_CXDRAG */)) + 2;
        // Each move only when the pointer is still where Captain put it: a hand on the mouse in between wins.
        bool Step(int x, int y)
        {
            if (!MayGoOn || c.Taken()) return false;
            MoveHeld(c, x, y);
            return true;
        }
        for (var i = 1; i <= 4; i++)
        {
            var far = Math.Min(len, pull * i / 4.0 * Math.Max(1, unit));
            if (!Step((int)Math.Round(from.X + ux * far), (int)Math.Round(from.Y + uy * far))) return false;
            await Task.Delay(30);
        }
        await Task.Delay(120);
        var start = c.At;
        double rest = Math.Max(1, Math.Sqrt(Math.Pow(to.X - start.X, 2) + Math.Pow(to.Y - start.Y, 2)));
        var steps = (int)Math.Clamp(rest / (14 * Math.Max(1, unit)), 8, 60);
        for (var i = 1; i <= steps; i++)
        {
            var t = (double)i / steps;
            var ease = t < 0.5 ? 2 * t * t : 1 - Math.Pow(-2 * t + 2, 2) / 2;
            if (!Step((int)Math.Round(start.X + (to.X - start.X) * ease), (int)Math.Round(start.Y + (to.Y - start.Y) * ease))) return false;
            await Task.Delay(14);
        }
        // The place has to notice the thing over it: it moves a hair, and waits.
        foreach (var dx in new[] { 1, -1, 0 })
        {
            if (!Step(to.X + dx, to.Y)) return false;
            await Task.Delay(40);
        }
        await Task.Delay(TimeSpan.FromSeconds(hover));
        return MayGoOn && !c.Taken();
    }

    async Task PutBack(Carrying c, Native.POINT to)
    {
        var from = c.At;
        for (var i = 1; i <= 8; i++)
        {
            var t = i / 8.0;
            MoveHeld(c, (int)Math.Round(from.X + (to.X - from.X) * t), (int)Math.Round(from.Y + (to.Y - from.Y) * t));
            await Task.Delay(20);
        }
        await Task.Delay(50);
    }

    /// Button down at *a*, carried to *b*, let go. The window the drag begins in is in front for it.
    async Task PointerDrag(DragEnd a, DragEnd b, double hover)
    {
        if (!await WaitForThePerson())
            throw new Fail("interrupted", "The person is typing or holding a mouse button, so the pointer wasn't taken and nothing was dragged. Try once more when they are not using it.");
        var back = await FrontFor(a.Win, "nothing was dragged");
        if (!Holds(a))
        {
            await back();
            throw new Fail("covered", $"Something else is over {a.Name} at that point; nothing was dragged.");
        }
        if (!Holds(b))
        {
            var who = WhatCovers(b);
            await back();
            throw new Fail("covered", $"{who} is over {b.Name}, so nothing can be dropped there; nothing was dragged. Put the two windows side by side first (show with side=left and side=right).");
        }
        var went = Travel == null || await Travel(a.Pt, Gate.Who, () => MayGoOn);
        async Task<Fail> Leave(Fail f)
        {
            PointerDone?.Invoke();
            await back();
            return f;
        }
        if (!went || !MayGoOn) throw await Leave(Broken("Nothing was dragged."));
        try { Gate.General(); }
        catch (Fail f) { throw await Leave(f); }
        if (!Holds(a)) throw await Leave(new Fail("covered", $"Something else came over {a.Name}; nothing was dragged."));
        if (Input.ModsHeld())
            throw await Leave(new Fail("interrupted", "The person is holding a key (Ctrl, Alt, Shift or the Windows key), and with it held a drag does another thing, so nothing was dragged. Try once more when they are not using the keyboard."));
        Native.GetCursorPos(out var theirs);
        var c = new Carrying { At = a.Pt };
        var unit = WindowPicture.UnitOf(a.Win);
        var carried = false;
        InputWatch.OwnClick(true);
        try
        {
            Native.SetCursorPos(a.Pt.X, a.Pt.Y);
            Input.MoveTo(a.Pt.X, a.Pt.Y);
            await Task.Delay(40);
            Input.Button(true);
            await Task.Delay(200);
            carried = await Carry(c, a.Pt, b.Pt, unit, hover);
            if (!carried)
            {
                // Back to where it was, and let go there: for a knob that is its old place, for a thing picked up, no drop.
                await PutBack(c, a.Pt);
                Input.Button(false);
            }
            else
            {
                Input.Button(false);
                await Task.Delay(100);
            }
        }
        finally
        {
            InputWatch.OwnClick(false);
            // The person's pointer goes back where it was, unless they have taken it.
            if (!c.Taken()) Native.SetCursorPos(theirs.X, theirs.Y);
        }
        if (!carried) throw await Leave(Broken("It was carried back to where it was and let go there; nothing was dropped."));
        PointerAt?.Invoke(b.Pt);
        PointerDone?.Invoke();
        await back();
    }

    /// Files from the disk, carried to *b* and let go there. The app has to take them.
    async Task PointerDrop(List<string> files, DragEnd b, double hover, string what)
    {
        var source = DropSource ?? throw new Fail("cant", "Files can't be picked up here, so nothing was dropped.");
        if (!await WaitForThePerson())
            throw new Fail("interrupted", "The person is typing or holding a mouse button, so the pointer wasn't taken and nothing was dropped. Try once more when they are not using it.");
        var back = await FrontFor(b.Win, "nothing was dropped");
        if (!Holds(b))
        {
            var who = WhatCovers(b);
            await back();
            throw new Fail("covered", $"{who} is over {b.Name} at that point; nothing was dropped.");
        }
        var unit = WindowPicture.UnitOf(b.Win);
        Native.GetCursorPos(out var theirs);
        // The files are picked up beside the window, never on it.
        var frame = WindowPicture.Frame(b.Win);
        var work = WorkAreaAt(b.Pt);
        var gap = (int)Math.Round(60 * unit);
        var start = new Native.POINT
        {
            X = frame.Left - gap > work.Left + gap / 2 ? frame.Left - gap : Math.Min(work.Right - gap / 2, frame.Right + gap),
            Y = Math.Clamp(b.Pt.Y, work.Top + gap, work.Bottom - gap),
        };
        var went = Travel == null || await Travel(start, Gate.Who, () => MayGoOn);
        async Task<Fail> Leave(Fail f)
        {
            source.Hide();
            PointerDone?.Invoke();
            await back();
            return f;
        }
        if (!went || !MayGoOn) throw await Leave(Broken("Nothing was dropped."));
        try { Gate.General(); }
        catch (Fail f) { throw await Leave(f); }
        if (Input.ModsHeld())
            throw await Leave(new Fail("interrupted", "The person is holding a key (Ctrl, Alt, Shift or the Windows key), and with it held a drop does another thing, so nothing was dropped. Try once more when they are not using the keyboard."));
        source.Show(files.ToArray(), start, (int)Math.Round(56 * unit));
        await Task.Delay(120);
        var c = new Carrying { At = start };
        var carried = false;
        System.Windows.Forms.DragDropEffects? took = null;
        InputWatch.OwnClick(true);
        try
        {
            Native.SetCursorPos(start.X, start.Y);
            Input.MoveTo(start.X, start.Y);
            await Task.Delay(40);
            if (Native.Root(Native.WindowFromPoint(start)) != source.Handle)
            {
                throw await Leave(new Fail("cant", $"{what} couldn't be picked up (something lies over the place they were put); nothing was dropped."));
            }
            Input.Button(true);
            for (var i = 0; i < 20 && !source.Began; i++) await Task.Delay(15);
            if (!source.Began)
            {
                Input.Button(false);
                throw await Leave(new Fail("cant", $"{what} couldn't be picked up; nothing was dropped."));
            }
            await Task.Delay(100);
            carried = await Carry(c, start, b.Pt, unit, hover);
            source.Fade();
            if (!carried || !Holds(b))
            {
                await PutBack(c, start);
                Input.Button(false);
                await source.End(1.0);
                throw await Leave(carried ? new Fail("covered", $"Something came over {b.Name}; nothing was dropped.") : Broken("Nothing was dropped."));
            }
            Input.Button(false);
            took = await source.End(2.0);
        }
        finally
        {
            InputWatch.OwnClick(false);
            if (!c.Taken()) Native.SetCursorPos(theirs.X, theirs.Y);
        }
        source.Hide();
        PointerAt?.Invoke(b.Pt);
        PointerDone?.Invoke();
        await back();
        if (took is not { } done || done == System.Windows.Forms.DragDropEffects.None)
            throw new Fail("cant", $"{b.T.Name} didn't take {what} there; nothing was dropped. A file goes where the app shows it would take one: its window's content, a list, a field made for files.");
    }

    [StructLayout(LayoutKind.Sequential)]
    struct MonitorInfo { public int cbSize; public Native.RECT rcMonitor, rcWork; public uint dwFlags; }

    [DllImport("user32.dll", EntryPoint = "GetMonitorInfo")] static extern bool MonitorInfoOf(IntPtr monitor, ref MonitorInfo info);

    static Native.RECT WorkAreaAt(Native.POINT pt)
    {
        var mon = MonitorFromPoint(pt, 2 /* MONITOR_DEFAULTTONEAREST */);
        var mi = new MonitorInfo { cbSize = Marshal.SizeOf<MonitorInfo>() };
        return mon != IntPtr.Zero && MonitorInfoOf(mon, ref mi) ? mi.rcWork : new Native.RECT { Left = 0, Top = 0, Right = 1600, Bottom = 900 };
    }

    // ── The wheel and a pinch, at a point ──

    /// The most notches in one step: more is asked for again, after a look at what the first did.
    public const int MostNotches = 50;

    static int Notches(JsonNode? v)
    {
        double? n = null;
        try { n = v?.GetValue<double>(); } catch { }
        return n is { } d && double.IsFinite(d) ? Math.Clamp((int)Math.Round(d), 1, MostNotches) : 3;
    }

    /// How a zoom is made: a pinch, or the wheel with these keys held (none: the wheel alone). On a PC an app
    /// usually zooms with Ctrl+wheel, so that is what is used when nothing is said.
    public sealed record ZoomWay(bool Pinch, Mods Keys)
    {
        public string Words => Pinch ? "a pinch" : Keys == Mods.None ? "the wheel" : $"the wheel with {KeyName(Keys)} held";
        static string KeyName(Mods m) => m switch { Mods.Ctrl => "Ctrl", Mods.Alt => "Alt", Mods.Shift => "Shift", _ => m.ToString() };
    }

    /// how="ctrl+wheel" (also when nothing is said), "pinch", "wheel", "alt+wheel", "shift+wheel" ("cmd+wheel", as on a
    /// Mac, is Ctrl+wheel here).
    public static ZoomWay? WayOf(JsonNode? v)
    {
        if (v == null) return new ZoomWay(false, Mods.Ctrl);
        if (v is not JsonValue jv || !jv.TryGetValue<string>(out var raw)) return null;
        var s = raw.ToLowerInvariant().Replace(" ", "").Replace("-", "+");
        switch (s)
        {
            case "": return new ZoomWay(false, Mods.Ctrl);
            case "pinch" or "touch" or "gesture" or "trackpad": return new ZoomWay(true, Mods.None);
            case "wheel" or "scroll" or "mouse": return new ZoomWay(false, Mods.None);
        }
        var parts = s.Split('+');
        if (parts.Length != 2 || parts[1] is not ("wheel" or "scroll")) return null;
        Mods? key = parts[0] switch
        {
            "ctrl" or "control" or "cmd" or "command" => Mods.Ctrl,
            "alt" or "option" or "opt" => Mods.Alt,
            "shift" => Mods.Shift,
            _ => null,
        };
        return key is { } k ? new ZoomWay(false, k) : null;
    }

    /// dir="in" makes what is shown bigger, "out" smaller.
    public static bool? Into(string? v) => v?.ToLowerInvariant() switch
    {
        "in" or "closer" or "bigger" or "+" => true,
        "out" or "away" or "smaller" or "-" => false,
        _ => null,
    };

    sealed record WheelSpot(RunningApp T, IntPtr Win, double X, double Y, Read? Read, string Named);

    /// Where in the window a wheel or a pinch is made: at=[x, y] in its last picture, or (a zoom may leave it out) the
    /// middle of the window. With the window read, when it can be: what changed is told from pictures.
    async Task<WheelSpot> WheelPlace(JsonObject req, bool middleWillDo)
    {
        if (!AllowPointer) throw new Fail("needs_pointer", "The wheel and a pinch are made with the pointer, and the pointer isn't allowed here.");
        var t = TargetApp(req);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        if (!OnScreenWin(win)) throw new Fail("needs_window", "The window isn't on screen: show it first.");
        var frame = WindowPicture.Frame(win);
        var unit = WindowPicture.UnitOf(win);
        double x = frame.Width / unit / 2, y = frame.Height / unit / 2;
        var named = "the middle of the window";
        if (req["at"] != null)
        {
            var p = PicturePlace(t, win, req["at"], req["of"]);
            (x, y) = (p.X, p.Y);
            var at = Pair(req["at"]) ?? (0, 0);
            named = $"the point ({(int)at.X}, {(int)at.Y})";
        }
        else if (!middleWillDo) throw new Fail("bad_request", "Say where: at=[x, y], a point in the last picture of the window.");
        Read? read = null;
        try { read = await ReadWindow(win); }
        catch (Fail) { }
        return new WheelSpot(t, win, x, y, read, named);
    }

    /// The wheel or a pinch at a point of the window: the pointer goes there as for a click, *send* is done, and the
    /// answer says what changed in the picture.
    async Task<JsonObject> AtPoint(WheelSpot s, string verb, string say, string log, Func<Native.POINT, Task> send)
    {
        var frame = WindowPicture.Frame(s.Win);
        var unit = WindowPicture.UnitOf(s.Win);
        var pt = new Native.POINT { X = (int)Math.Round(frame.Left + s.X * unit), Y = (int)Math.Round(frame.Top + s.Y * unit) };
        try
        {
            return await WithEffects(s.T, s.Win, null, async () =>
            {
                await ClickAt(s.T, s.Win, pt, s.Named, 1, h => WindowOfElement(h) == s.Win, verb, send);
                return new Done(say, "pointer", Log: log);
            }, most: 0.8, picture: s.Read, aim: s.Read == null ? null : (s.X, s.Y));
        }
        finally { s.Read?.Dispose(); }
    }

    /// scroll at=[x, y] dir=up|down|left|right notches=n: the wheel, turned at that point.
    async Task<JsonObject> WheelAt(JsonObject req)
    {
        var dir = J.S(req, "dir")?.ToLowerInvariant() ?? "down";
        if (dir is not ("up" or "down" or "left" or "right"))
            throw new Fail("bad_request", "With a point the wheel is turned there: dir can be up, down, left or right (top and bottom go without a point).");
        var n = Notches(req["notches"] ?? req["pages"]);
        var place = await WheelPlace(req, middleWillDo: false);
        var notches = $"{n} notch{(n == 1 ? "" : "es")}";
        // Up shows what is above (as on a page); right what is to the right.
        var sign = dir is "up" or "right" ? 1 : -1;
        var sideways = dir is "left" or "right";
        return await AtPoint(place, "scrolled", $"Turned the wheel {notches} {dir} at {place.Named}.",
            $"Turned the wheel {notches} {dir} at a point of the window.", async _ =>
            {
                for (var i = 0; i < n; i++)
                {
                    Input.Wheel(sign, sideways);
                    await Task.Delay(18);
                }
            });
    }

    /// zoom dir=in|out at=[x, y] notches=n how=ctrl+wheel|pinch|wheel…: what is shown there gets bigger or smaller.
    async Task<JsonObject> Zoom(JsonObject req)
    {
        if (Into(J.S(req, "dir")) is not bool into) throw new Fail("bad_request", "zoom needs dir: in (bigger) or out (smaller).");
        var way = WayOf(req["how"] ?? req["with"]) ?? throw new Fail("bad_request",
            "how can be ctrl+wheel (what is used when nothing is said: most Windows apps zoom so), pinch (two fingers on a touch screen), wheel (the wheel alone, as a map takes it), alt+wheel or shift+wheel.");
        if (way.Pinch && !Touch.Can)
            throw new Fail("cant", "This PC can't make a pinch (Windows has no touch to send it with). Try how=\"ctrl+wheel\".");
        var n = Notches(req["notches"]);
        var place = await WheelPlace(req, middleWillDo: true);
        var word = into ? "in" : "out";
        var unit = WindowPicture.UnitOf(place.Win);
        var outObj = await AtPoint(place, "zoomed", $"Zoomed {word} at {place.Named}: {way.Words}, {n} step{(n == 1 ? "" : "s")}.",
            $"Zoomed {word} at a point of the window with {way.Words}.", async pt =>
            {
                if (way.Pinch)
                {
                    await Touch.Pinch(pt.X, pt.Y, Touch.Spread(n, into, (into ? 80 : 160) * unit));
                    return;
                }
                if (way.Keys != Mods.None) Input.HoldMods(way.Keys, true);
                try
                {
                    for (var i = 0; i < n; i++)
                    {
                        Input.Wheel(into ? 1 : -1);
                        await Task.Delay(18);
                    }
                }
                finally
                {
                    // The key that went with the wheel is let go: left held, it would go with everything next.
                    if (way.Keys != Mods.None) Input.HoldMods(way.Keys, false);
                }
            });
        // An app takes a zoom one way or another, and says nothing when it is the other.
        if (outObj["picture_changed"]?.GetValue<bool>() == false && J.S(outObj, "say") is { } said)
        {
            var others = way.Pinch ? "how=\"ctrl+wheel\" or how=\"wheel\" (the wheel alone, as a map takes it)"
                : way.Keys == Mods.None ? "how=\"ctrl+wheel\" or how=\"pinch\"" : "how=\"pinch\" or how=\"wheel\"";
            outObj["say"] = said + $" This app may zoom another way: try {others}, or its menu or keys for zooming (Ctrl+plus, Ctrl+minus).";
        }
        return outObj;
    }
}
