// Windows that share little or nothing of what they show (a canvas, a game, a remote desktop): the Mac's Seen.swift,
// PictureChange.swift and TwoPlaces.swift (hands plan H5), for Windows.
//
// The window is pictured on this PC and its text is read here (Windows' OCR). The agent gets the pieces of text as
// things to point at ([t3] “Export”), not a picture to study. A press on one is checked first: the text must still be
// at that place, the window must be the thing under the point, and what the text says decides whether the person is
// asked. Then the gentlest way that works: the control under the text when the app names one, the pointer when it
// doesn't. The answer says what changed in the picture. A point in a picture (press at=[x, y]) is the last resort,
// checked the same way.
//
// Places are in points (1/96 inch) from the window's top-left corner, as on the Mac; the screen is in pixels.

using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.Text.Json.Nodes;
using Captain.Core.Hands;
using Captain.Core.Pictures;
using Captain.Windows.Pictures;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed partial class Session
{
    /// A piece of text an agent can point at: where it was when last read.
    sealed class SeenRef
    {
        public IntPtr Win;
        public int Pid;
        public string Text = "";
        public Box Box;
        public bool Dim;
    }

    /// The last whole picture an agent was given of a window (or the last reading of it): a point is a place in it.
    sealed record Taken(double PixW, double PixH, double W, double H, DateTime At);

    /// A reading of a window: its pieces of text, in reading order, and the picture they were read off.
    sealed class Read : IDisposable
    {
        public readonly List<SeenText> Texts;
        public readonly Pic Pic;
        public readonly int Ms;

        public Read(List<SeenText> texts, Pic pic, int ms)
        {
            Texts = texts;
            Pic = pic;
            Ms = ms;
        }

        public double W => Pic.W;
        public double H => Pic.H;
        public void Dispose() => Pic.Dispose();
    }

    /// A reading kept for as long as the window looks the same (reading is the slow part of a step).
    sealed record Kept(Dots Dots, List<SeenText> Texts);

    readonly Dictionary<string, SeenRef> _seenRefs = new();
    int _nextSeen = 1;
    readonly Dictionary<IntPtr, Taken> _pictures = new();
    /// Windows an act answers for with what changed in their picture.
    readonly HashSet<IntPtr> _byPicture = new();
    readonly Dictionary<IntPtr, Kept> _keptReads = new();

    const int SeenCap = 200;
    const string PlaceNote = "Each has its place: a point on the picture's grid, 0 to 1000 across and down.";
    const string DimNote = "One marked (greyed out) is drawn faint beside others like it: it is off, and a press on it is refused.";
    /// How far from a point the thing it was said to be meant for may be, to be clicked in its place (points).
    const double ExpectReach = 90;

    static readonly HashSet<int> PressyTypes = new()
    {
        Uia.Type.Button, Uia.Type.Hyperlink, Uia.Type.MenuItem, Uia.Type.CheckBox, Uia.Type.RadioButton, Uia.Type.TabItem,
        Uia.Type.SplitButton, Uia.Type.ListItem,
    };

    static bool IsSeenRef(string r) => r.Length > 1 && r[0] == 't' && r[1..].All(char.IsAsciiDigit);

    static string Called(string text, string? r = null) =>
        text.Length == 0 ? "the drawn key or tile" + (r == null ? "" : " " + r) : $"“{OutlineText.Cut(text, 60)}”";

    static string SeenLine(string r, SeenText t, double w, double h) =>
        $"[{r}] “{OutlineText.Cut(t.Text, 160)}”" + (t.Dim ? " (greyed out)" : "") + " at " + Geometry.OnGrid(t.Box.MidX, t.Box.MidY, w, h);

    static (double X, double Y)? Pair(JsonNode? v)
    {
        if (v is not JsonArray a || a.Count != 2) return null;
        try
        {
            var x = a[0]!.GetValue<double>();
            var y = a[1]!.GetValue<double>();
            return double.IsFinite(x) && double.IsFinite(y) ? (x, y) : null;
        }
        catch { return null; }
    }

    static List<double>? Numbers(JsonNode? v)
    {
        if (v is not JsonArray a) return null;
        try { return a.Select(x => x!.GetValue<double>()).ToList(); }
        catch { return null; }
    }

    static Fail BetweenTwo((double X, double Y) at) => new("between",
        $"The point ({(int)at.X}, {(int)at.Y}) is on the edge between two drawn buttons, so which one is meant can't be told: nothing was clicked. "
        + "Press the one you mean by its ref, or give a point well inside it (a closer picture — shot with region — shows where). For that very point, exact=true.");

    static Fail OffDrawn(string text, string? r = null) => new("off",
        $"{(text.Length == 0 ? "That key" : $"“{OutlineText.Cut(text, 60)}”")}{(r == null ? "" : $" ({r})")} is drawn greyed out (faint beside the others like it), "
        + "so it is off: a press on it would do nothing. Choose one that isn't greyed out. (Not off after all? Press its point with at and exact=true.)");

    Fail NoSeen(string r)
    {
        if (int.TryParse(r[1..], out var n) && n >= 1 && n < _nextSeen)
            return new Fail("look_again", $"What {r} stood for is no longer in the window: it changed since that was read. See again.");
        return new Fail("no_ref", $"There is no {r}. Text refs come from see (and from look, in a window that shares little).");
    }

    // ── Reading a window ──

    static Dots DotsOf(Pic p) => p.Dots.Shrink(new Box(0, 0, p.Image.Width, p.Image.Height), Math.Max(1, (int)Math.Round(p.Scale))) ?? p.Dots;

    async Task<Pic> Picture(IntPtr win)
    {
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win))
            throw new Fail("needs_window", "The window isn't on screen, so there is nothing to picture: show it first.");
        var pic = await WindowPicture.Take(win) ?? throw new Fail("no_effect", "Couldn't take a picture of that window.");
        if (pic.W >= 40 && pic.H >= 40) return pic;
        pic.Dispose();
        throw new Fail("needs_window", "The window is too small to picture.");
    }

    /// Picture the window and read the text in it, here on the PC.
    async Task<Read> ReadWindow(IntPtr win)
    {
        var pic = await Picture(win);
        // What is read here is told with its place on the picture's grid, so a point given next is a place in this
        // picture when the agent was given none of the window as it is.
        if (!_pictures.TryGetValue(win, out var p) || Math.Abs(p.W - pic.W) > 2 || Math.Abs(p.H - pic.H) > 2 || (DateTime.Now - p.At).TotalSeconds > 600)
            _pictures[win] = new Taken(pic.Image.Width, pic.Image.Height, pic.W, pic.H, DateTime.Now);
        if (_keptReads.TryGetValue(win, out var k) && k.Dots.SameAs(pic.Dots)) return new Read(k.Texts.Select(x => x.Copy()).ToList(), pic, 0);
        return await Reading(win, pic);
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool ClientToScreen(IntPtr hwnd, ref Native.POINT pt);

    /// How far down the window's own content begins, in points from the top of its picture: above it is the title
    /// bar Windows draws (its title and its buttons are in the outline already). 0 when the app draws there itself.
    static double ContentTop(IntPtr win, Pic pic)
    {
        var p = new Native.POINT();
        if (!ClientToScreen(win, ref p)) return 0;
        var top = (p.Y - pic.Frame.Top) / pic.Unit;
        return top is > 4 and < 80 ? top : 0;
    }

    async Task<Read> Reading(IntPtr win, Pic pic)
    {
        var sw = Stopwatch.StartNew();
        var lines = await TextRead.Lines(pic);
        // Not the title bar's words: the title and the glyphs of its buttons.
        var top = ContentTop(win, pic);
        if (top > 0) lines = lines.Where(l => l.Box.MidY >= top).ToList();
        var texts = Geometry.ReadingOrder(Captain.Core.Pictures.Keys.Sorted(lines, pic.Dots, pic.Scale), x => x.Box);
        if (_keptReads.Count >= 4) _keptReads.Clear();
        _keptReads[win] = new Kept(pic.Dots, texts.Select(x => x.Copy()).ToList());
        return new Read(texts, pic, (int)sw.ElapsedMilliseconds);
    }

    /// Give each piece of text its ref. The same words at the same place keep the ref they had.
    List<(string Ref, SeenText Text)> Assign(List<SeenText> texts, IntPtr win, int pid)
    {
        var old = _seenRefs.Where(x => x.Value.Win == win).ToDictionary(x => x.Key, x => x.Value);
        var outList = new List<(string, SeenText)>();
        foreach (var text in texts.Take(SeenCap))
        {
            var want = OutlineText.Norm(text.Text);
            var have = old.FirstOrDefault(x => OutlineText.Norm(x.Value.Text) == want && Geometry.Near(x.Value.Box, text.Box));
            if (have.Key != null)
            {
                old.Remove(have.Key);
                have.Value.Box = text.Box;
                have.Value.Dim = text.Dim;
                outList.Add((have.Key, text));
                continue;
            }
            var r = $"t{_nextSeen++}";
            _seenRefs[r] = new SeenRef { Win = win, Pid = pid, Text = text.Text, Box = text.Box, Dim = text.Dim };
            outList.Add((r, text));
        }
        // What was there and isn't any more: its ref is forgotten (a press on it says "see again").
        foreach (var gone in old.Keys) _seenRefs.Remove(gone);
        return outList;
    }

    /// Does this window share too little of what it shows to be worked by its outline alone? (Not counting its title
    /// bar: the system menu and the minimise, maximise and close buttons every window has.)
    static bool Thin(Outline w, IntPtr win)
    {
        var p = new Native.POINT();
        var contentTop = ClientToScreen(win, ref p) ? p.Y : int.MinValue;
        var own = w.Items.Where(e => e.Kind != Item.Kinds.Container && e.Type != Uia.Type.TitleBar && !e.Path.Contains("title bar")
                                     && !(e.Rect is { } r && r.Y + r.H <= contentTop + 2)).ToList();
        var named = own.Count(e => e.Label.Length > 0);
        var words = own.Sum(e => e.Label.Length + (e.Secret ? 0 : e.Value.Length));
        return named < 4 && words < 200 && !own.Any(e => e.InWeb) && !w.HitDeadline;
    }

    /// The window's own control a piece of text sits in, when there is a small one.
    static Item? Holder(Box box, Pic pic, Outline w)
    {
        var x = pic.Frame.Left + box.MidX * pic.Unit;
        var y = pic.Frame.Top + box.MidY * pic.Unit;
        var limit = pic.Frame.Width * pic.Frame.Height * 0.25;
        return w.Items.Where(e => e.Kind == Item.Kinds.Control && e.Ref.Length > 0 && e.Rect is { } r
                                   && x >= r.X && x < r.X + r.W && y >= r.Y && y < r.Y + r.H && r.W * r.H <= limit)
            .OrderBy(e => e.Rect!.Value.W * e.Rect!.Value.H).FirstOrDefault();
    }

    /// Is this text already a line of the outline (the same words, on a thing at that place)?
    static bool InOutline(SeenText text, Pic pic, Outline w)
    {
        var x = pic.Frame.Left + text.Box.MidX * pic.Unit;
        var y = pic.Frame.Top + text.Box.MidY * pic.Unit;
        var want = OutlineText.Norm(text.Text);
        if (want.Length == 0) return false;
        var slack = 4 * pic.Unit;
        return w.Items.Any(e =>
        {
            if (e.Rect is not { } r || x < r.X - slack || x >= r.X + r.W + slack || y < r.Y - slack || y >= r.Y + r.H + slack) return false;
            var label = OutlineText.Norm(e.Label);
            var value = e.Secret ? "" : OutlineText.Norm(e.Value);
            if (label.Length > 0 && (label.Contains(want) || (want.Contains(label) && label.Length * 10 >= want.Length * 6))) return true;
            return value.Length > 0 && value.Contains(want);
        });
    }

    // ── see ──

    async Task<JsonObject> See(JsonObject req)
    {
        var t = TargetApp(req);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        await BringForward(t, win);
        // The window's own outline first: a text may sit in a control it names.
        var w = WalkWindow(win);
        using var read = await ReadWindow(win);
        _byPicture.Add(win);
        var rows = Assign(read.Texts, win, t.Pid);
        var total = rows.Count;
        if ((J.S(req, "text") ?? J.S(req, "find")) is { Length: > 0 } q)
        {
            var want = OutlineText.Norm(q);
            rows = rows.Where(r => OutlineText.Norm(r.Text.Text).Contains(want)).ToList();
        }
        var lines = rows.Select(r => SeenLine(r.Ref, r.Text, read.W, read.H)
                                     + (Holder(r.Text.Box, read.Pic, w) is { } h ? " — in " + Outline.Line(h) : "")).ToList();
        var say = $"Read from a picture of “{Title(win)}”: ";
        if (total == 0) say += "no text was found in it.";
        else if (rows.Count == total) say += $"{total} things, top to bottom. Press one by its ref. " + PlaceNote;
        else say += $"{rows.Count} of {total} pieces of text match.";
        if (total < read.Texts.Count) say += $" Only the first {total} are listed.";
        if (rows.Any(r => r.Text.Dim)) say += " " + DimNote;
        return new JsonObject { ["say"] = say, ["outline"] = string.Join("\n", lines), ["count"] = rows.Count, ["read_ms"] = read.Ms, ["by_picture"] = true };
    }

    /// For look, in a window that shares little: what a picture of it reads, beyond the outline's own lines.
    async Task<(string Note, List<string> Lines)> SeenBeyond(RunningApp t, IntPtr win, Outline w)
    {
        if (!Thin(w, win) || !Native.IsWindowVisible(win) || Native.IsIconic(win)) return ("", new List<string>());
        Read read;
        try { read = await ReadWindow(win); }
        catch (Fail) { return ("", new List<string>()); }
        using (read)
        {
            var rows = Assign(read.Texts, win, t.Pid).Where(r => !InOutline(r.Text, read.Pic, w)).ToList();
            // From here on an act in this window answers with what it changed in the picture.
            _byPicture.Add(win);
            if (rows.Count == 0) return ("", new List<string>());
            return ("This window shares little of what it shows. Read from a picture of it (a [t…] ref is pressed like any other). "
                    + PlaceNote + (rows.Any(r => r.Text.Dim) ? " " + DimNote : ""),
                rows.Select(r => SeenLine(r.Ref, r.Text, read.W, read.H)).ToList());
        }
    }

    /// find, when the outline has nothing of that name: what a picture of the window reads counts too.
    async Task<JsonObject?> FindInPicture(string q, RunningApp t, IntPtr win, int limit)
    {
        var want = OutlineText.Norm(q);
        if (want.Length == 0 || !Native.IsWindowVisible(win) || Native.IsIconic(win)) return null;
        Read read;
        try { read = await ReadWindow(win); }
        catch (Fail) { return null; }
        using (read)
        {
            var rows = Assign(read.Texts, win, t.Pid);
            var lines = new List<string>();
            var inside = false;
            foreach (var r in rows)
            {
                if (Geometry.Spot(want, r.Text) is { } s && s != r.Text.Box)
                {
                    inside = true;
                    lines.Add($"“{OutlineText.Cut(q, 60)}” at {Geometry.OnGrid(s.MidX, s.MidY, read.W, read.H)} (words of [{r.Ref}] “{OutlineText.Cut(r.Text.Text, 60)}”)");
                }
                else if (OutlineText.Norm(r.Text.Text).Contains(want)) lines.Add(SeenLine(r.Ref, r.Text, read.W, read.H));
            }
            if (lines.Count == 0) return null;
            _byPicture.Add(win);
            var n = lines.Count;
            var say = $"Nothing in the outline of “{Title(win)}” matches “{q}”, but a picture of the window reads it at {n} place{(n == 1 ? "" : "s")}"
                      + (n > limit ? $", the first {limit} shown" : "") + ". " + PlaceNote + " Press a piece by its ref.";
            if (inside) say += " Words of a longer piece have no ref of their own: press them at their point, with expect.";
            return new JsonObject { ["say"] = say, ["found"] = J.Arr(lines.Take(limit)), ["count"] = n, ["by_picture"] = true };
        }
    }

    // ── Pressing what is known by picture ──

    /// The window an element belongs to (the top-level one).
    static IntPtr WindowOfElement(UIA.IUIAutomationElement el)
    {
        try
        {
            var walker = Uia.Auto.ControlViewWalker;
            var cur = el;
            for (var hops = 0; cur != null && hops < 40; hops++)
            {
                var h = cur.CurrentNativeWindowHandle;
                if (h != IntPtr.Zero) return Native.Root(h);
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return IntPtr.Zero;
    }

    /// The app's own element at a screen point of *win* (null when it names nothing there but the window). Throws
    /// when what is at the point isn't in the window's picture: another window of the app over it.
    UIA.IUIAutomationElement? ElementAt(Native.POINT pt, RunningApp t, IntPtr win)
    {
        var top = Native.Root(Native.WindowFromPoint(pt));
        if (top != IntPtr.Zero && top != win && Apps.PidOf(top) == t.Pid && Apps.PidOf(top) != Apps.OwnPid)
            throw new Fail("covered", $"Another window of {t.Name} (“{Title(top)}”) lies over that place, and a picture of the window doesn't show it. Nothing was clicked: look at that window.");
        UIA.IUIAutomationElement? hit = null;
        try { hit = Uia.Auto.ElementFromPoint(new UIA.tagPOINT { x = pt.X, y = pt.Y }); }
        catch { }
        if (hit == null || WindowOfElement(hit) != win) return null;
        try
        {
            if (hit.CurrentControlType == Uia.Type.Window) return null;
            // A picture or a text inside a button or a link: the button is what a click presses.
            var walker = Uia.Auto.ControlViewWalker;
            var cur = walker.GetParentElement(hit);
            for (var hops = 0; cur != null && hops < 4; hops++)
            {
                var type = cur.CurrentControlType;
                if (type is Uia.Type.Window) break;
                if (PressyTypes.Contains(type) && Uia.Rect(cur, cached: false) is { } r && pt.X >= r.X && pt.X < r.X + r.W && pt.Y >= r.Y && pt.Y < r.Y + r.H)
                    return cur;
                cur = walker.GetParentElement(cur);
            }
        }
        catch { }
        return hit;
    }

    /// The words close to a point of a read window (what a click there is judged by, and what must still be there
    /// when the person has taken their time to answer).
    static List<string> WordsNear(double x, double y, Read read) =>
        read.Texts.Where(t => t.Box.Inset(-28, -28).Contains(x, y)).Select(t => OutlineText.Norm(t.Text)).OrderBy(s => s).ToList();

    Native.POINT OnScreen(Read read, double x, double y) =>
        new() { X = (int)Math.Round(read.Pic.Frame.Left + x * read.Pic.Unit), Y = (int)Math.Round(read.Pic.Frame.Top + y * read.Pic.Unit) };

    /// Click a place in *win* known by picture. (x, y) in points from the window's top-left corner. *text*: the words
    /// at that place. *also*: more words the click is judged by (the whole line a name was part of; the words close to
    /// a point, which may be on a picture beside its label).
    async Task<JsonObject> ClickPicture(RunningApp t, IntPtr win, Read read, double x, double y, string? text, IReadOnlyList<string> also,
        string named, int times = 1)
    {
        var pt = OnScreen(read, x, y);
        var hit = ElementAt(pt, t, win);
        var type = 0;
        try { type = hit?.CurrentControlType ?? 0; } catch { }
        // What the click lands on decides whether the person is asked: the words at that place and beside it, and
        // what the app says of the thing there. In a field a click only puts the caret.
        string? why = null;
        if (type is not (Uia.Type.Edit or Uia.Type.Document or Uia.Type.ComboBox))
        {
            if (text != null && Risk.Hit(text) is { } word) why = $"it says “{word}”";
            if (why == null && also.Select(a => Risk.Hit(a)).FirstOrDefault(h => h != null) is { } near) why = $"the words there say “{near}”";
            if (why == null && hit != null && PressyTypes.Contains(type))
            {
                string label;
                try { label = hit.CurrentName ?? ""; } catch { label = ""; }
                why = RiskOfPressing(hit, type, label, win);
            }
            // A question the window draws itself ("Erase everything?") and a short answer to it.
            if (why == null && text != null && text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length <= 3 && !Risk.BacksOut(text))
                foreach (var line in read.Texts.Where(l => l.Text.Contains('?')))
                    if (Risk.Hit(line.Text, Risk.DialogWords) is { } asked)
                    {
                        why = $"the window asks about “{asked}”";
                        break;
                    }
        }
        await Confirm(t, win, times > 1 ? $"double-click {named}" : $"click {named}", why);
        var now = read;
        if (why != null)
        {
            // The person took their time: the place must still hold what they said yes to.
            now = await ReadWindow(win);
            var same = Math.Abs(now.Pic.Frame.Left - read.Pic.Frame.Left) < 2 && Math.Abs(now.Pic.Frame.Top - read.Pic.Frame.Top) < 2
                       && Math.Abs(now.W - read.W) < 2 && Math.Abs(now.H - read.H) < 2;
            if (!same || !WordsNear(x, y, now).SequenceEqual(WordsNear(x, y, read)))
            {
                now.Dispose();
                throw new Fail("look_again", $"The window changed while the person was answering, so {named} wasn't clicked. See again.");
            }
            hit = ElementAt(pt, t, win);
            try { type = hit?.CurrentControlType ?? 0; } catch { type = 0; }
        }
        // The record never holds what was read off the window (it may be what a field holds). What the click changed
        // is told from pictures of the window, before and after.
        _byPicture.Add(win);
        try
        {
            return await WithEffects(t, win, null, async () =>
            {
                if (times == 1 && hit != null && PressyTypes.Contains(type) && Uia.Bool(hit, Uia.Prop.IsEnabled, cached: false)
                    && Pat<UIA.IUIAutomationInvokePattern>(hit, Uia.Pattern.Invoke) is { } inv)
                {
                    var d = DescLive(hit);
                    try
                    {
                        inv.Invoke();
                        return new Done($"Pressed {d}, which is at {named}.", "element", Log: $"Pressed {d}.");
                    }
                    catch (System.Runtime.InteropServices.COMException) { }
                }
                if (!AllowPointer)
                    throw new Fail("needs_pointer", $"{char.ToUpperInvariant(named[0])}{named[1..]} is known only by a picture of the window: only a click with the pointer reaches it, and the pointer isn't allowed here.");
                await ClickAt(t, win, pt, named, times, h => WindowOfElement(h) == win);
                var landed = hit != null && type != Uia.Type.Pane && type != Uia.Type.Custom && type != 0 ? $" It landed on {DescLive(hit)}." : "";
                return new Done($"{(times > 1 ? "Double-clicked" : "Clicked")} {named} with the pointer.{landed}", "pointer",
                    Log: text == null ? "Clicked a point in a picture of the window." : "Clicked text read off a picture of the window.");
            }, picture: now, aim: (x, y));
        }
        finally
        {
            if (now != read) now.Dispose();
        }
    }

    /// press ref=t12: the text must still be where it was read (or at the one place it is now).
    async Task<JsonObject> PressSeen(string r, int times = 1)
    {
        if (!_seenRefs.TryGetValue(r, out var entry)) throw NoSeen(r);
        var t = AppOf(entry.Pid);
        if (!Native.IsWindow(entry.Win)) throw new Fail("gone", $"The window that had {r} has closed.");
        Enter(t, entry.Win, Use.Read);
        using var read = await ReadWindow(entry.Win);
        var want = OutlineText.Norm(entry.Text);
        var same = read.Texts.Where(x => OutlineText.Norm(x.Text) == want).ToList();
        var now = same.FirstOrDefault(x => Geometry.Near(x.Box, entry.Box)) ?? (same.Count == 1 ? same[0] : null);
        if (now == null)
            throw new Fail("look_again", same.Count == 0 ? $"{Called(entry.Text)} ({r}) is no longer in the window. See again."
                : $"{Called(entry.Text)} ({r}) isn't where it was, and there are {same.Count} like it; it won't be guessed. See again.");
        entry.Box = now.Box;
        entry.Dim = now.Dim;
        if (now.Dim) throw OffDrawn(now.Text, r);
        return await ClickPicture(t, entry.Win, read, now.Box.MidX, now.Box.MidY, now.Text.Length == 0 ? null : now.Text, Array.Empty<string>(),
            Called(now.Text, r), times);
    }

    /// press find="Refill" in a window whose outline has no such thing: the text, if a picture reads it at one place.
    /// Null when a picture has no such words either.
    async Task<JsonObject?> PressText(JsonObject req)
    {
        if (J.S(req, "find") is not { Length: > 0 } q) return null;
        var t = TargetApp(req);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win)) return null;
        using var read = await ReadWindow(win);
        var want = OutlineText.Norm(q);
        // A whole piece of text, else those words in a row inside a longer one (never part of a word).
        var hits = read.Texts.Where(x => OutlineText.Norm(x.Text) == want).Select(x => (At: x, Line: x)).ToList();
        if (hits.Count == 0)
        {
            foreach (var line in read.Texts)
                if (Geometry.Spot(want, line) is { } s && s != line.Box)
                    hits.Add((new SeenText(q, s), line));
        }
        if (hits.Count == 0) return null;
        if (hits.Count > 1)
            throw new Fail("ambiguous", $"“{q}” is at {hits.Count} places in a picture of the window. see lists them with refs; press one by its ref.");
        Assign(read.Texts, win, t.Pid);
        if (hits[0].Line.Dim) throw OffDrawn(hits[0].At.Text);
        // Judged by the whole line it is part of ("Order" of "Order now").
        return await ClickPicture(t, win, read, hits[0].At.Box.MidX, hits[0].At.Box.MidY, hits[0].At.Text, new[] { hits[0].Line.Text },
            $"“{OutlineText.Cut(hits[0].At.Text, 60)}”", J.B(req, "double") == true ? 2 : 1);
    }

    /// at=[x, y] (of = the size it was read in): a place in the last picture of *win* the agent was given, in points
    /// from the window's corner, with how many points one of the picture's pixels is (across and down).
    (double X, double Y, double Kx, double Ky) PicturePlace(RunningApp t, IntPtr win, JsonNode? rawAt, JsonNode? rawOf)
    {
        if (Pair(rawAt) is not { } at)
            throw new Fail("bad_request", "at is a point in the last picture of the window: [x, y], counted in the size given with it (of), else in the picture's pixels.");
        if (!_pictures.TryGetValue(win, out var pic))
        {
            // A picture was taken, but of another window of this app (a dialog came up and took the focus, say).
            var other = WindowsOf(t.Pid).Where(x => x != win && _pictures.ContainsKey(x)).Select(x => $"“{Title(x)}”").FirstOrDefault();
            if (other != null)
                throw new Fail("bad_request", $"A point is a place in a picture of the window, and none was taken yet of “{Title(win)}”, where this goes "
                    + $"(it has the focus). The picture you have is of {other}: name that window (window=…) to press in it, or take a picture of "
                    + "this one (shot), or read it (see) and press a text by its ref.");
            throw new Fail("bad_request", "A point is a place in a picture of the window, and none was taken yet: take one (shot), or read the window (see) and press a text by its ref.");
        }
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win)) throw new Fail("needs_window", "The window isn't on screen: show it first.");
        var frame = WindowPicture.Frame(win);
        var unit = WindowPicture.UnitOf(win);
        double w = frame.Width / unit, h = frame.Height / unit;
        if (Math.Abs(w - pic.W) > 2 || Math.Abs(h - pic.H) > 2)
        {
            _pictures.Remove(win);
            throw new Fail("look_again", "The window changed size since that picture was taken, so the point may be something else now. Take another picture.");
        }
        if ((DateTime.Now - pic.At).TotalSeconds > 600)
        {
            _pictures.Remove(win);
            throw new Fail("look_again", "That picture is over ten minutes old. Take another before pointing into it.");
        }
        var of = Pair(rawOf) ?? (pic.PixW, pic.PixH);
        if (of.X <= 0 || of.Y <= 0 || at.X < 0 || at.Y < 0 || at.X > of.X || at.Y > of.Y)
            throw new Fail("bad_request", $"That point is outside the picture ({(int)of.X}×{(int)of.Y}).");
        // The size a point is counted in needn't have the window's shape (a grid of 1000 by 1000): each way has its own scale.
        return (at.X / of.X * w, at.Y / of.Y * h, w / of.X, h / of.Y);
    }

    /// What a click at a point would be on: the piece of text read there, the middle of the drawn button there.
    (SeenText? Text, (double X, double Y)? Middle) Landing(double x, double y, Read read)
    {
        var pick = Middle.Choice(x, y, read.Texts.Select(t => t.Box).ToList(), read.Pic.Dots, read.Pic.Scale);
        if (pick.Found is { } f) return (read.Texts[f.Label], (f.X, f.Y));
        return (Geometry.TextAt(x, y, read.Texts), null);
    }

    static int? WordAt(SeenText t, double x, double y)
    {
        var i = t.Words.FindIndex(w => w.Box.Inset(-3, -3).Contains(x, y));
        return i < 0 ? null : i;
    }

    /// Would a click at a and one at b be on the same thing?
    static bool SameThing((SeenText? Text, (double X, double Y)? Middle) a, (double X, double Y) pa,
        (SeenText? Text, (double X, double Y)? Middle) b, (double X, double Y) pb)
    {
        var apart = Math.Sqrt(Math.Pow(pa.X - pb.X, 2) + Math.Pow(pa.Y - pb.Y, 2));
        if (a.Middle is { } m && b.Middle is { } n) return Math.Sqrt(Math.Pow(m.X - n.X, 2) + Math.Pow(m.Y - n.Y, 2)) < 2;
        if (a.Middle != null || b.Middle != null) return false;
        if (a.Text is { } s && b.Text is { } u)
        {
            if (s.Box != u.Box) return false;
            if (s.Words.Count <= 1) return true;
            if (WordAt(s, pa.X, pa.Y) is { } i && WordAt(u, pb.X, pb.Y) is { } j) return i == j;
            return apart <= 8;
        }
        if (a.Text != null || b.Text != null) return false;
        return apart <= 8;
    }

    static string NamedLanding((SeenText? Text, (double X, double Y)? Middle) l, (double X, double Y) p)
    {
        if (l.Text is { } t && t.Text.Length > 0)
        {
            if (t.Words.Count > 1 && WordAt(t, p.X, p.Y) is { } i)
                return $"“{OutlineText.Cut(t.Words[i].Text, 40)}” (a word of “{OutlineText.Cut(t.Text, 40)}”)";
            return $"“{OutlineText.Cut(t.Text, 60)}”";
        }
        return l.Middle != null ? "a drawn button, nothing read on it" : "nothing is read there";
    }

    /// A point that came with both readings (at = counted in a pictured part, alone = as given): is the one as given
    /// the one meant? Throws when what is there can't tell.
    (bool Alone, string Note) MeantAlone(JsonObject req, (double X, double Y) pa, (double X, double Y) pb, Read read)
    {
        var a = Landing(pa.X, pa.Y, read);
        var b = Landing(pb.X, pb.Y, read);
        if (SameThing(a, pa, b, pb)) return (false, "");
        var at = Pair(req["at"]) ?? (0, 0);
        var raw = Pair(req["alone"]) ?? (0, 0);
        if (J.S(req, "expect")?.Trim() is { Length: > 0 } want)
        {
            var w = OutlineText.Norm(want);
            var spots = read.Texts.Select(t => Geometry.Spot(w, t)).OfType<Box>().ToList();
            if (spots.Count > 0)
            {
                bool Says((SeenText? Text, (double X, double Y)? Middle) l) => l.Text is { } t && Geometry.Spot(w, t) != null;
                double Far((double X, double Y) p) => spots.Min(s => Math.Sqrt(Math.Pow(s.MidX - p.X, 2) + Math.Pow(s.MidY - p.Y, 2)));
                if (Says(a) || (!Says(b) && Far(pa) <= ExpectReach)) return (false, "");
                if (Says(b) || Far(pb) <= ExpectReach)
                    return (true, $" (The point ({(int)Math.Round(raw.X)}, {(int)Math.Round(raw.Y)}) came with a region, but “{OutlineText.Cut(want, 40)}” "
                                  + "is where that point is in the whole window, not where it is in the pictured part: it was taken as "
                                  + "a place in the window. A point you have worked out for the window goes as at alone.)");
                return (false, "");
            }
        }
        static string Pt((double X, double Y) p) => $"({(int)Math.Round(p.X)}, {(int)Math.Round(p.Y)})";
        throw new Fail("two_places", $"The point {Pt(raw)} came with a region, and it is also a place inside that region on the window's own grid, "
            + "so it can mean two places, and they aren't the same thing. Nothing was clicked. "
            + $"Counted in the pictured part it is {Pt(at)} of the window: {NamedLanding(a, pa)}. "
            + $"Taken as a place in the window already it is {Pt(raw)}: {NamedLanding(b, pb)}. "
            + "Give the one you mean as at alone, without region. (A point read in a picture of a part is given as it is "
            + "counted in that picture, 0 to 1000 across it: region turns it into the window's place, so don't work "
            + "that out yourself as well. A point you have worked out for the window goes as at alone.)");
    }

    /// press at=[x, y]: a place in the last picture of the window the agent was given.
    async Task<JsonObject> PressAt(JsonObject req)
    {
        var t = TargetApp(req);
        var win = Window(t, req);
        Enter(t, win, Use.Read);
        var place = PicturePlace(t, win, req["at"], req["of"]);
        var p = (X: place.X, Y: place.Y);
        var at = Pair(req["at"]) ?? (0, 0);
        using var read = await ReadWindow(win);
        var rows = Assign(read.Texts, win, t.Pid);
        var whose = "";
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
                var which = MeantAlone(req, p, ob, read);
                if (which.Alone)
                {
                    p = ob;
                    at = Pair(req["alone"]) ?? at;
                    whose = which.Note;
                }
            }
        }
        var exact = J.B(req, "exact") == true;
        // A point on a drawn button, or a few points beside it, means the button: its middle is clicked (its very edge
        // often takes no click). exact keeps the point as given.
        SeenText? button = null;
        Fail? refused = null;
        if (!exact)
        {
            var pick = Middle.Choice(p.X, p.Y, read.Texts.Select(x => x.Box).ToList(), read.Pic.Dots, read.Pic.Scale);
            if (pick.Between) refused = BetweenTwo(at);
            else if (pick.Found is { } found)
            {
                button = read.Texts[found.Label];
                if (button.Dim) refused = OffDrawn(button.Text);
                p = (found.X, found.Y);
            }
        }
        var near = button ?? Geometry.TextAt(p.X, p.Y, read.Texts);
        // The point was given with what is written on the thing it is meant for. A point read off a picture is often a
        // key or two off; the name isn't. Where they disagree the name counts: the one thing of that name close by is
        // clicked instead, and with none close by nothing is.
        var moved = "";
        if (J.S(req, "expect")?.Trim() is { Length: > 0 } want && !exact)
        {
            var w = OutlineText.Norm(want);
            var here = near is { Text.Length: > 0 } ? near : null;
            if (here != null && Geometry.Spot(w, here) is { } s)
            {
                // The point is on the piece that says it, yet on other words of it.
                if (button == null && s != here.Box && !s.Inset(-3, -3).Contains(p.X, p.Y))
                {
                    moved = $" The point given, ({(int)at.X}, {(int)at.Y}), is on other words of “{OutlineText.Cut(here.Text, 40)}”; "
                            + $"“{OutlineText.Cut(want, 40)}” is beside them, and its own words are what was clicked.";
                    p = (s.MidX, s.MidY);
                    near = new SeenText(want, s);
                }
            }
            else
            {
                var those = rows.Select(r => (r.Ref, r.Text, Spot: Geometry.Spot(w, r.Text))).Where(x => x.Spot != null)
                    .Select(x => (x.Ref, x.Text, Box: x.Spot!.Value)).ToList();
                // What is at the point was read as something else: the name is looked for a key or two around. It wasn't
                // read at all: it may be the very thing meant, so only a next-door neighbour counts.
                var reach = here == null ? ExpectReach / 2 : ExpectReach;
                var close = those.Where(x => Math.Sqrt(Math.Pow(x.Box.MidX - p.X, 2) + Math.Pow(x.Box.MidY - p.Y, 2)) <= reach).ToList();
                var there = here != null ? $"is “{OutlineText.Cut(here.Text, 40)}”" : $"nothing reads “{OutlineText.Cut(want, 40)}”";
                if (close.Count == 1)
                {
                    var it = close[0].Text;
                    if (it.Dim) throw OffDrawn(it.Text, close[0].Ref);
                    refused = null;
                    moved = $" At the point given, ({(int)at.X}, {(int)at.Y}), {there}; “{OutlineText.Cut(want, 40)}” is right beside it ({close[0].Ref}), and that is what was clicked.";
                    p = (close[0].Box.MidX, close[0].Box.MidY);
                    var one = close[0].Box == it.Box ? it : new SeenText(want, close[0].Box);
                    near = one;
                    button = one;
                }
                else if (those.Count > 0)
                {
                    var inside = those.Any(x => x.Box != x.Text.Box);
                    var places = string.Join("; ", those.Take(4).Select(one => one.Box == one.Text.Box
                        ? SeenLine(one.Ref, one.Text, read.W, read.H)
                        : $"“{OutlineText.Cut(want, 40)}” at {Geometry.OnGrid(one.Box.MidX, one.Box.MidY, read.W, read.H)} (words of [{one.Ref}] “{OutlineText.Cut(one.Text.Text, 40)}”)"));
                    var how = inside ? "Press it at that point, with expect (words of a longer piece have no ref of their own)." : "Press it by that ref.";
                    throw new Fail("not_that", here != null
                        ? $"At ({(int)at.X}, {(int)at.Y}) {there}, so nothing was clicked. It is read here: {places}. {how}"
                        : $"What is at ({(int)at.X}, {(int)at.Y}) wasn't read, so it can't be told to be “{OutlineText.Cut(want, 40)}”, which is read here: {places}. "
                          + $"Nothing was clicked. {how} If the point is the one you mean, give it without expect.");
                }
                else if (here != null)
                {
                    throw new Fail("not_that", $"At ({(int)at.X}, {(int)at.Y}) is “{OutlineText.Cut(here.Text, 40)}”, not “{OutlineText.Cut(want, 40)}”, "
                        + "and nothing in the picture reads that: nothing was clicked. A shot shows where it is; for the point as it is, leave expect out.");
                }
                else moved = $" (“{OutlineText.Cut(want, 40)}” isn't read anywhere in the picture, so the point couldn't be checked against it.)";
            }
        }
        if (refused != null) throw refused;
        var named = near is { Text.Length: > 0 } ? Called(near.Text) : $"the point ({(int)at.X}, {(int)at.Y})";
        if (button != null) named = button.Text.Length == 0 ? $"the middle of the drawn key at ({(int)at.X}, {(int)at.Y})" : $"the middle of the button “{OutlineText.Cut(button.Text, 60)}”";
        // A point may be on a picture that has its words beside it: those words count too.
        var around = read.Texts.Where(x => x.Box.Inset(-28, -28).Contains(p.X, p.Y)).Select(x => x.Text).ToList();
        var outObj = await ClickPicture(t, win, read, p.X, p.Y, near is { Text.Length: > 0 } ? near.Text : null, around, named,
            J.B(req, "double") == true ? 2 : 1);
        var say = J.S(outObj, "say") ?? "";
        if (moved.Length > 0) say += moved;
        else if (button != null) say += $" (The point given, ({(int)at.X}, {(int)at.Y}), was on or just beside that button.)";
        if (named.StartsWith("the point (") || moved.Length > 0 || button != null) { }
        outObj["say"] = say + whose;
        return outObj;
    }

    // ── What an act changed in the picture ──

    /// A window as it was pictured right before an act.
    sealed record Watched(double W, double H, Dots Before, Change.Blocks? Moving, List<SeenText>? Texts);

    /// What an act changed in a window's picture.
    sealed class PictureSeen
    {
        public string Say = "";
        public List<string> Lines = new();
        public bool Changed;
        public Bitmap? Image;
        /// The part of the window the picture is of (points; null: all of it).
        public Box? Box;
        /// The picture shows where a click went (one that changed nothing), not what a step changed.
        public bool Aim;
    }

    const int MaxPlaces = 8;
    const double SettleFor = 1.5;
    const string AimNote = " A close-up of where the click went is attached: the ring is drawn on it around the very spot (the ring isn't in the window).";

    /// Picture *win* right before an act (*read*: a reading of it taken a moment ago, when there is one).
    async Task<Watched?> WatchPicture(IntPtr win, Read? read)
    {
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win)) return null;
        Dots? first = null;
        var frame = WindowPicture.Frame(win);
        var unit = WindowPicture.UnitOf(win);
        if (read != null && Math.Abs(read.W - frame.Width / unit) < 2 && Math.Abs(read.H - frame.Height / unit) < 2) first = DotsOf(read.Pic);
        else
        {
            using var p0 = await WindowPicture.Take(win);
            if (p0 != null) first = DotsOf(p0);
            await Task.Delay(150);
        }
        using var p1 = await WindowPicture.Take(win);
        if (p1 == null) return null;
        var before = DotsOf(p1);
        var moving = first != null && Change.Differ(first, before) is { } d ? Change.Grown(d) : null;
        if (moving?.Count == 0) moving = null;
        // The reading given, when the window still looks as it did for it; else the one kept for how it looks now.
        if (read != null && first != null && first.SameAs(before)) return new Watched(p1.W, p1.H, before, moving, read.Texts);
        if (_keptReads.TryGetValue(win, out var k) && k.Dots.SameAs(p1.Dots)) return new Watched(p1.W, p1.H, before, moving, k.Texts);
        return new Watched(p1.W, p1.H, before, moving, read?.Texts);
    }

    /// Picture *win* again once it has stopped changing, and say what differs from *w*.
    async Task<PictureSeen?> PictureAfter(Watched w, RunningApp t, IntPtr win, (double X, double Y)? aim)
    {
        if (!Native.IsWindow(win) || !Native.IsWindowVisible(win) || Native.IsIconic(win)) return null;
        try { Enter(t, win, Use.Read); }
        catch (Fail) { return null; }
        await Task.Delay(120);
        var pic = await WindowPicture.Take(win);
        if (pic == null) return null;
        try
        {
            if (Math.Abs(pic.W - w.W) >= 2 || Math.Abs(pic.H - w.H) >= 2)
                return new PictureSeen { Say = "The window changed size, so its picture can't be compared with the one before: take a shot.", Changed = true };
            var now = DotsOf(pic);
            var settled = false;
            var sw = Stopwatch.StartNew();
            while (sw.Elapsed.TotalSeconds < SettleFor)
            {
                await Task.Delay(160);
                var next = await WindowPicture.Take(win);
                if (next == null) break;
                var nd = DotsOf(next);
                if (Change.Differ(now, nd) is not { } d)
                {
                    next.Dispose();
                    break;
                }
                var still = Change.Places(d, w.Moving, nd.W, nd.H).Count == 0;
                pic.Dispose();
                pic = next;
                now = nd;
                if (still)
                {
                    settled = true;
                    break;
                }
            }
            if (Change.Differ(w.Before, now) is not { } diff) return null;
            var apart = w.Moving == null ? "" : " (What moves there by itself is left out.)";
            if (w.Moving is { } m && m.Count * 10 >= m.On.Length * 6)
                return new PictureSeen { Say = "Most of this window moves all the time, so what the step changed can't be told from pictures: take a shot.", Changed = true };
            // Dots → points in the window.
            var k = now.W / Math.Max(pic.W, 1);
            var places = Change.Places(diff, w.Moving, now.W, now.H).Select(b => new Box(b.X / k, b.Y / k, b.W / k, b.H / k)).ToList();
            // A point given from now on is a place in the window as it is now.
            _pictures[win] = new Taken(pic.Image.Width, pic.Image.Height, pic.W, pic.H, DateTime.Now);
            if (places.Count == 0)
            {
                var none = new PictureSeen
                {
                    Say = "Nothing in the picture of the window changed: the step did nothing that can be seen there, and doing it again would do the same." + apart,
                };
                // A click that did nothing was most likely beside what it was meant for: the agent is shown where it
                // went, close up, and can say how far off that is instead of guessing the whole point again.
                if (aim is { } a)
                {
                    var part = Geometry.Around(a.X, a.Y, pic.W, pic.H);
                    var s = pic.Scale;
                    var crop = Rectangle.Round(new RectangleF((float)(part.X * s), (float)(part.Y * s), (float)(part.W * s), (float)(part.H * s)));
                    using var cut = Images.Crop(pic.Image, crop);
                    none.Image = Images.Ringed(cut, a.X * s - crop.X, a.Y * s - crop.Y, s);
                    none.Box = new Box(crop.X / s, crop.Y / s, crop.Width / s, crop.Height / s);
                    none.Aim = true;
                    none.Say += AimNote;
                }
                return none;
            }
            var after = await Reading(win, pic);
            var rows = Assign(after.Texts, win, t.Pid);
            var union = places.Take(MaxPlaces).Aggregate(places[0], (acc, b) => acc.Union(b));
            var area = places.Sum(b => b.Area);
            var outSeen = new PictureSeen { Changed = true };
            double ww = pic.W, wh = pic.H;
            if (area >= ww * wh * 0.45)
            {
                // A new screen: what it reads now, whole.
                outSeen.Say = "Most of the picture changed (another screen). It reads now:";
                outSeen.Lines = rows.Take(60).Select(r => SeenLine(r.Ref, r.Text, ww, wh)).ToList();
                if (rows.Any(r => r.Text.Dim)) outSeen.Lines.Add("(" + DimNote + ")");
            }
            else
            {
                // What is read where the picture changed: a piece of text any part of which lies there.
                static bool Inside(Box box, Box place) => box.Intersect(place.Inset(-2, -2)) is { } both && both.W >= 2 && both.H >= 2;
                foreach (var place in places.Take(MaxPlaces))
                {
                    var wasThere = (w.Texts ?? new List<SeenText>()).Where(x => Inside(x.Box, place) && x.Text.Length > 0).ToList();
                    var has = rows.Where(r => Inside(r.Text.Box, place)).ToList();
                    var atGrid = Geometry.OnGrid(place.MidX, place.MidY, ww, wh);
                    var listed = string.Join("; ", has.Take(6).Select(r => SeenLine(r.Ref, r.Text, ww, wh)));
                    var old = string.Join(", ", wasThere.Take(6).Select(x => $"“{OutlineText.Cut(x.Text, 40)}”"));
                    if (has.Count == 0 && wasThere.Count == 0) outSeen.Lines.Add($"• at {atGrid}: the drawing changed (nothing is read there)");
                    else if (has.Count == 0) outSeen.Lines.Add($"• at {atGrid}: {old} was read there, nothing is now");
                    else if (w.Texts == null || wasThere.Count == 0) outSeen.Lines.Add($"• now {listed}" + (w.Texts == null ? "" : " (nothing was read there before)"));
                    else if (wasThere.Select(x => OutlineText.Norm(x.Text)).OrderBy(x => x).SequenceEqual(has.Select(r => OutlineText.Norm(r.Text.Text)).OrderBy(x => x)))
                        outSeen.Lines.Add($"• {listed}: reads the same, looks different (its colour, its face)");
                    else outSeen.Lines.Add($"• was {old}, now {listed}");
                }
                var n = places.Count;
                outSeen.Say = $"The picture of the window changed in {n} place{(n == 1 ? "" : "s")}" + (n > MaxPlaces ? $", the {MaxPlaces} largest listed" : "") + ".";
            }
            if (!settled) outSeen.Say += $" It was still changing {SettleFor.ToString("0.0", CultureInfo.InvariantCulture)} s after the step (an animation): a wait, then a shot, shows how it ends.";
            outSeen.Say += apart;
            // A picture of the part that changed, with some room around it; of the whole window when that is most of it.
            var partBox = union.Inset(-18, -18);
            if (partBox.W < 240) partBox = partBox.Inset(-(240 - partBox.W) / 2, 0);
            if (partBox.H < 160) partBox = partBox.Inset(0, -(160 - partBox.H) / 2);
            partBox = partBox.Intersect(new Box(0, 0, ww, wh)) ?? new Box(0, 0, ww, wh);
            var whole = partBox.Area >= ww * wh * 0.45;
            var sc = pic.Scale;
            Bitmap shotPart = whole ? new Bitmap(pic.Image)
                : Images.Crop(pic.Image, Rectangle.Round(new RectangleF((float)(partBox.X * sc), (float)(partBox.Y * sc), (float)(partBox.W * sc), (float)(partBox.H * sc))));
            if (!whole) outSeen.Box = partBox;
            var side = whole ? 1280.0 : 1024.0;
            var longest = Math.Max(shotPart.Width, shotPart.Height);
            if (longest > side)
            {
                var small = Images.Resized(shotPart, side / longest);
                shotPart.Dispose();
                shotPart = small;
            }
            outSeen.Image = shotPart;
            after.Dispose();
            pic = null;
            return outSeen;
        }
        finally { pic?.Dispose(); }
    }

    // ── shot ──

    /// A picture of the window, with what's needed to turn a point in it into a point on screen. marks: the refs of the
    /// things in it are drawn on it. ref: only that thing, with a little around it.
    async Task<JsonObject> Shot(JsonObject req)
    {
        RefTable.Entry? only = null;
        if (J.S(req, "ref") is { Length: > 0 } r)
        {
            if (IsSeenRef(r)) throw new Fail("bad_request", "A picture of one thing is by its element ref (e…); a text ref (t…) is pressed, or the whole window pictured.");
            only = Resolve(r);
        }
        var region = only == null ? Numbers(req["region"]) : null;
        var t = only != null ? AppOf(only.Pid) : TargetApp(req);
        var win = only?.Window ?? Window(t, req);
        Enter(t, win, Use.Read);
        await BringForward(t, win);
        if (!Native.IsWindowVisible(win) || Native.IsIconic(win)) throw new Fail("needs_window", "The window isn't on screen: there is nothing to picture.");
        var side = Math.Clamp(J.I(req, "max_side") ?? 1600, 400, 2400);
        var marks = J.B(req, "marks") == true;
        using var pic = await Picture(win);
        Box? part = null;
        double countedW = 0, countedH = 0;
        var grown = false;
        if (region != null)
        {
            if (region.Count != 4) throw new Fail("bad_request", "region is [left, top, right, bottom] in the pixels of the last picture of the window.");
            if (!_pictures.TryGetValue(win, out var taken) || Math.Abs(pic.W - taken.W) > 2 || Math.Abs(pic.H - taken.H) > 2)
                throw new Fail("look_again", "A region is a part of the last picture of the window, and there is none of the window as it is now: take a whole picture first.");
            // of: the size the region is counted in, when it isn't the picture's own pixels (a grid of 1000 by 1000).
            (countedW, countedH) = Pair(req["of"]) ?? (taken.PixW, taken.PixH);
            part = Geometry.RegionInWindow(region, countedW, countedH, pic.W, pic.H)
                   ?? throw new Fail("bad_request", $"That region is outside the picture ({(int)countedW}×{(int)countedH}) or too small: [left, top, right, bottom].");
            // A strip across the window (a row of tabs, a toolbar) is a shape many models read badly: with grow it is
            // pictured with more of the window around it, and the answer says which part that is.
            if (J.B(req, "grow") == true)
            {
                var shaped = Geometry.Shaped(part.Value, pic.W, pic.H);
                grown = shaped != part.Value;
                part = shaped;
            }
        }
        var image = new Bitmap(pic.Image);
        try
        {
            var scale = pic.Scale;
            var had = scale;
            var place = new JsonObject
            {
                ["x"] = Math.Round(pic.Frame.Left / pic.Unit, 1), ["y"] = Math.Round(pic.Frame.Top / pic.Unit, 1),
                ["width"] = Math.Round(pic.W, 1), ["height"] = Math.Round(pic.H, 1),
            };
            var said = $"A picture of “{Title(win)}”";
            var marked = 0;
            if (marks)
            {
                // The window's own things, each with its ref on it: a model that sees says the ref, not a point.
                var w = WalkWindow(win);
                var k = image.Width / (double)Math.Max(pic.Frame.Width, 1);
                var boxes = w.Items.Where(e => e.Kind == Item.Kinds.Control && e.Ref.Length > 0 && !e.OffScreen && e.Rect is { W: > 3, H: > 3 } rr
                                               && rr.X >= pic.Frame.Left - 2 && rr.Y >= pic.Frame.Top - 2 && rr.X + rr.W <= pic.Frame.Right + 2
                                               && rr.Y + rr.H <= pic.Frame.Bottom + 2 && rr.W * rr.H < pic.Frame.Width * pic.Frame.Height * 0.6)
                    .Take(150)
                    .Select(e => (e.Ref, Rectangle.Round(new RectangleF((float)((e.Rect!.Value.X - pic.Frame.Left) * k), (float)((e.Rect!.Value.Y - pic.Frame.Top) * k),
                        (float)(e.Rect!.Value.W * k), (float)(e.Rect!.Value.H * k))))).ToList();
                var drawn = Images.Marked(image, boxes, scale);
                image.Dispose();
                image = drawn;
                marked = boxes.Count;
            }
            if (only != null)
            {
                if (Uia.Rect(only.Ui, cached: false) is not { W: > 1, H: > 1 } f) throw new Fail("cant", $"{Desc(only)} has no place on screen to picture.");
                // Its place in the window's points, with a little around it.
                var box = new Box((f.X - pic.Frame.Left) / pic.Unit, (f.Y - pic.Frame.Top) / pic.Unit, f.W / pic.Unit, f.H / pic.Unit).Inset(-14, -14)
                    .Intersect(new Box(0, 0, pic.W, pic.H));
                if (box is not { } b || b.W * scale < 2 || b.H * scale < 2) throw new Fail("needs_window", $"{Desc(only)} isn't on screen: scroll it into view first.");
                var cut = Images.Crop(image, Rectangle.Round(new RectangleF((float)(b.X * scale), (float)(b.Y * scale), (float)(b.W * scale), (float)(b.H * scale))));
                image.Dispose();
                image = cut;
                place = new JsonObject
                {
                    ["x"] = Math.Round(pic.Frame.Left / pic.Unit + b.X, 1), ["y"] = Math.Round(pic.Frame.Top / pic.Unit + b.Y, 1),
                    ["width"] = Math.Round(b.W, 1), ["height"] = Math.Round(b.H, 1),
                };
                said = $"A picture of {Desc(only)}";
            }
            if (part is { } pt)
            {
                var cut = Images.Crop(image, Rectangle.Round(new RectangleF((float)(pt.X * scale), (float)(pt.Y * scale), (float)(pt.W * scale), (float)(pt.H * scale))));
                image.Dispose();
                image = cut;
                place = new JsonObject
                {
                    ["x"] = Math.Round(pic.Frame.Left / pic.Unit + pt.X, 1), ["y"] = Math.Round(pic.Frame.Top / pic.Unit + pt.Y, 1),
                    ["width"] = Math.Round(pt.W, 1), ["height"] = Math.Round(pt.H, 1),
                };
                said = $"A picture of a part of “{Title(win)}”";
            }
            // Fitted to the size asked for. A part is fitted by how much it holds, so that a wide one keeps its detail.
            var fit = part != null ? Geometry.Fit(image.Width, image.Height, side) : side / (double)Math.Max(image.Width, image.Height);
            if (fit < 1)
            {
                var small = Images.Resized(image, fit);
                image.Dispose();
                image = small;
                scale *= fit;
            }
            said += $": {image.Width}×{image.Height} pixels.";
            if (marked > 0) said += $" {marked} things in it carry their ref: act on one by that ref.";
            if (part != null) said += " A point (press at) is still a place in the whole picture, not in this one.";
            if (grown) said += " The part named was a thin strip, which reads badly, so more of the window around it is in the picture.";
            if (part != null && scale < Math.Min(side / Math.Max(pic.W, pic.H), had) * 1.2 && had > scale * 1.05)
                said += " This part is nearly as large as the window, so it is hardly sharper than the whole picture: for small things, name a smaller part.";
            // A point given later (press at=) is a place in a whole picture.
            if (only == null && part == null) _pictures[win] = new Taken(image.Width, image.Height, pic.W, pic.H, DateTime.Now);
            var outObj = new JsonObject
            {
                ["say"] = said, ["pixels"] = new JsonArray(image.Width, image.Height), ["window"] = place,
                ["pixels_per_point"] = Math.Round(scale, 3),
            };
            if (marks) outObj["marked"] = marked;
            if (part is { } pp && countedW > 0 && countedH > 0)
            {
                double kx = countedW / Math.Max(pic.W, 1), ky = countedH / Math.Max(pic.H, 1);
                static double R(double v) => Math.Round(v, 1);
                outObj["region"] = new JsonArray(R(pp.MinX * kx), R(pp.MinY * ky), R(pp.MaxX * kx), R(pp.MaxY * ky));
            }
            // For an agent on the deck the picture travels in the answer; nothing is written on this PC.
            if (J.B(req, "inline") == true)
            {
                outObj["image"] = Convert.ToBase64String(Images.Jpeg(image));
                outObj["image_type"] = "image/jpeg";
                return outObj;
            }
            var path = J.S(req, "path") is { Length: > 0 } given ? FullPath(given)
                : Path.Combine(Path.GetTempPath(), $"captain-shot-{DateTimeOffset.Now.ToUnixTimeMilliseconds()}.png");
            // Not into a place files are never passed through (AppData, Windows, a key's folder).
            if (FileRules.Why(path, FilePlaces) is { } never) throw new Fail("never", never);
            try { File.WriteAllBytes(path, Images.Png(image)); }
            catch (Exception e) { throw new Fail("no_effect", $"Couldn't save the picture: {e.Message.Split('\n')[0]}"); }
            outObj["path"] = path;
            return outObj;
        }
        finally { image.Dispose(); }
    }
}
