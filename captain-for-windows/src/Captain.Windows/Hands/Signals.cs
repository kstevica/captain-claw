// The app's own change signals, window by window (the Mac's Watch in Acts.swift): what UI Automation's events from
// a window say, counted. A reading of a window is used again for the next step only while its app has said nothing
// since (Session.KeptWalk), and only for a little while: an app that changes without a word is read again by anything
// that doesn't find what it looks for in the reading kept.
//
// The events are asked for on the window and everything in it: a part that came or went, a name, a value, a tick,
// a selection, something opened or closed, a menu, text. Each only adds one to a count; nothing in them is read.
// Asking for them is done on a thread that isn't a window's (UI Automation's own advice), and they are given up
// when the window closes, after a while unused, or with the session.

using System.Collections.Concurrent;
using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public sealed class Signals : IDisposable
{
    /// Windows watched at once; the one unused longest is let go past this.
    public const int Most = 8;

    static readonly int[] Props =
    {
        Uia.Prop.Name, Uia.Prop.ValueValue, Uia.Prop.ToggleState, Uia.Prop.SelectionItemIsSelected,
        Uia.Prop.ExpandCollapseState, Uia.Prop.IsEnabled, Uia.Prop.HasKeyboardFocus,
    };

    // Menu opened and closed, text changed, a selection redone, content loaded, layout redone, a live region,
    // a window opened inside it.
    static readonly int[] Events = { 20003, 20007, 20015, 20013, 20006, 20008, 20024, 20016 };

    sealed class Counter : UIA.IUIAutomationStructureChangedEventHandler, UIA.IUIAutomationPropertyChangedEventHandler,
        UIA.IUIAutomationEventHandler
    {
        long _ever;
        public long Ever => Interlocked.Read(ref _ever);
        public void HandleStructureChangedEvent(UIA.IUIAutomationElement sender, UIA.StructureChangeType changeType, int[] runtimeId) => Interlocked.Increment(ref _ever);
        public void HandlePropertyChangedEvent(UIA.IUIAutomationElement sender, int propertyId, object newValue) => Interlocked.Increment(ref _ever);
        public void HandleAutomationEvent(UIA.IUIAutomationElement sender, int eventId) => Interlocked.Increment(ref _ever);
    }

    sealed class Watch
    {
        public required UIA.IUIAutomationElement El;
        public required Counter Counter;
        public required List<int> Kinds;
        public DateTime Used = DateTime.Now;
    }

    readonly ConcurrentDictionary<IntPtr, Watch?> _watches = new();
    readonly object _lock = new();
    bool _gone;

    /// How many signals *win*'s app has given since it was first watched; null when it can't be watched (then
    /// nothing read of it is used again). The first call for a window starts watching it.
    public long? Ever(IntPtr win)
    {
        if (win == IntPtr.Zero || _gone) return null;
        if (_watches.TryGetValue(win, out var had))
        {
            if (had == null) return null;
            had.Used = DateTime.Now;
            return had.Counter.Ever;
        }
        var w = OffTheWindowThread(() => Start(win));
        lock (_lock)
        {
            if (_gone)
            {
                if (w != null) OffTheWindowThread(() => { Stop(w); return 0; });
                return null;
            }
            _watches[win] = w;
            if (_watches.Count > Most) LetGoOld();
        }
        return w?.Counter.Ever;
    }

    /// The count now, without starting a watch (null: not watched).
    public long? Now(IntPtr win) => _watches.TryGetValue(win, out var w) && w != null ? w.Counter.Ever : null;

    static Watch? Start(IntPtr win)
    {
        try
        {
            var el = Uia.FromHandle(win);
            var counter = new Counter();
            var kinds = new List<int>();
            var scope = UIA.TreeScope.TreeScope_Subtree;
            Uia.Auto.AddStructureChangedEventHandler(el, scope, null, counter);
            kinds.Add(0);
            Uia.Auto.AddPropertyChangedEventHandler(el, scope, null, counter, Props);
            kinds.Add(1);
            foreach (var e in Events)
            {
                Uia.Auto.AddAutomationEventHandler(e, el, scope, null, counter);
                kinds.Add(e);
            }
            return new Watch { El = el, Counter = counter, Kinds = kinds };
        }
        catch { return null; }
    }

    static void Stop(Watch w)
    {
        foreach (var k in w.Kinds)
        {
            try
            {
                if (k == 0) Uia.Auto.RemoveStructureChangedEventHandler(w.El, w.Counter);
                else if (k == 1) Uia.Auto.RemovePropertyChangedEventHandler(w.El, w.Counter);
                else Uia.Auto.RemoveAutomationEventHandler(k, w.El, w.Counter);
            }
            catch { }
        }
    }

    /// Windows that closed, and the ones unused longest past *Most*, are let go.
    void LetGoOld()
    {
        var drop = _watches.Where(x => !Native.IsWindow(x.Key)).Select(x => x.Key).ToList();
        var left = _watches.Where(x => !drop.Contains(x.Key)).OrderBy(x => x.Value?.Used ?? DateTime.MinValue).ToList();
        drop.AddRange(left.Take(Math.Max(0, left.Count - Most)).Select(x => x.Key));
        var stop = new List<Watch>();
        foreach (var k in drop)
            if (_watches.TryRemove(k, out var w) && w != null) stop.Add(w);
        if (stop.Count > 0) _ = Task.Run(() => stop.ForEach(Stop));
    }

    /// UI Automation's events are asked for and given up on a thread that isn't a window's.
    static T OffTheWindowThread<T>(Func<T> f) =>
        Thread.CurrentThread.GetApartmentState() == ApartmentState.MTA ? f() : Task.Run(f).GetAwaiter().GetResult();

    public void Dispose()
    {
        List<Watch> stop;
        lock (_lock)
        {
            _gone = true;
            stop = _watches.Values.OfType<Watch>().ToList();
            _watches.Clear();
        }
        if (stop.Count > 0) _ = Task.Run(() => stop.ForEach(Stop));
    }
}
