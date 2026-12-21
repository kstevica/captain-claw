// Keeps the display on while away mode is on, when the person asked for that (the Mac's AwayPower, Away.swift): a PC
// that turns its display off and locks itself shows its windows to nobody, agents included.
//
// A power request with a reason (PowerCreateRequest), held for as long as it is wanted and not tied to one thread, as
// SetThreadExecutionState would be. `powercfg /requests` lists it with that reason.

using System.Runtime.InteropServices;

namespace Captain.Windows.Hands;

public sealed class AwayPower
{
    public static readonly AwayPower Shared = new();
    const string Why = "Captain for Windows: away mode keeps this PC awake";

    readonly object _lock = new();
    IntPtr _request;

    /// The display is being kept on now.
    public bool Held { get; private set; }

    public void Set(bool keep)
    {
        lock (_lock)
        {
            if (keep == Held) return;
            if (keep)
            {
                var ctx = new REASON_CONTEXT { Version = 0, Flags = 1 /* POWER_REQUEST_CONTEXT_SIMPLE_STRING */, Text = Why };
                var h = PowerCreateRequest(ref ctx);
                if (h == IntPtr.Zero || h == new IntPtr(-1)) return;
                // The display stays on, and so does the PC (a display can't be on for a PC that sleeps).
                if (!PowerSetRequest(h, 0 /* PowerRequestDisplayRequired */) || !PowerSetRequest(h, 1 /* PowerRequestSystemRequired */))
                {
                    PowerClearRequest(h, 0);
                    CloseHandle(h);
                    return;
                }
                _request = h;
                Held = true;
            }
            else
            {
                PowerClearRequest(_request, 0);
                PowerClearRequest(_request, 1);
                CloseHandle(_request);
                _request = IntPtr.Zero;
                Held = false;
            }
        }
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct REASON_CONTEXT
    {
        public uint Version;
        public uint Flags;
        [MarshalAs(UnmanagedType.LPWStr)] public string Text;
    }

    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr PowerCreateRequest(ref REASON_CONTEXT context);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool PowerSetRequest(IntPtr request, int type);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool PowerClearRequest(IntPtr request, int type);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool CloseHandle(IntPtr handle);
}
