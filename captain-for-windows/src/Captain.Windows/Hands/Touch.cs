// A pinch, as two fingers on a touch screen make it: a synthetic touch device (Windows 10 1809 and later) puts two
// contacts down around a point, moves them apart (zoom in) or together (zoom out), and lifts them. An app that
// takes touch zooms there as under a hand; one that doesn't says nothing, and the answer says the picture didn't
// change.

using System.Runtime.InteropServices;

namespace Captain.Windows.Hands;

public static class Touch
{
    [StructLayout(LayoutKind.Sequential)]
    struct POINTER_INFO
    {
        public int pointerType;
        public uint pointerId, frameId, pointerFlags;
        public IntPtr sourceDevice, hwndTarget;
        public Native.POINT ptPixelLocation, ptHimetricLocation, ptPixelLocationRaw, ptHimetricLocationRaw;
        public uint dwTime, historyCount;
        public int InputData;
        public uint dwKeyStates;
        public ulong PerformanceCount;
        public int ButtonChangeType;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct POINTER_TOUCH_INFO
    {
        public POINTER_INFO pointerInfo;
        public uint touchFlags, touchMask;
        public Native.RECT rcContact, rcContactRaw;
        public uint orientation, pressure;
    }

    [StructLayout(LayoutKind.Explicit, Size = 152)]
    struct POINTER_TYPE_INFO
    {
        [FieldOffset(0)] public int type;
        [FieldOffset(8)] public POINTER_TOUCH_INFO touchInfo;
    }

    [DllImport("user32.dll", SetLastError = true)] static extern IntPtr CreateSyntheticPointerDevice(int pointerType, uint maxCount, int mode);
    [DllImport("user32.dll", SetLastError = true)] static extern bool InjectSyntheticPointerInput(IntPtr device, [In] POINTER_TYPE_INFO[] info, uint count);

    const int PT_TOUCH = 2, POINTER_FEEDBACK_NONE = 3;
    const uint FLAG_INRANGE = 0x2, FLAG_INCONTACT = 0x4, FLAG_PRIMARY = 0x2000, FLAG_DOWN = 0x10000, FLAG_UPDATE = 0x20000, FLAG_UP = 0x40000;
    const uint TOUCH_MASK_CONTACTAREA = 0x1, TOUCH_MASK_ORIENTATION = 0x2, TOUCH_MASK_PRESSURE = 0x4;

    static IntPtr _device;
    static readonly object Lock = new();

    /// Can this PC make a pinch? (False on a Windows too old for synthetic touch, or where it is turned off.)
    public static bool Can
    {
        get
        {
            lock (Lock)
            {
                if (_device == IntPtr.Zero)
                {
                    try { _device = CreateSyntheticPointerDevice(PT_TOUCH, 2, POINTER_FEEDBACK_NONE); }
                    catch (EntryPointNotFoundException) { }
                }
                return _device != IntPtr.Zero;
            }
        }
    }

    /// The fingers' distance apart, step by step: a pinch of *notches* steps, each a fifth bigger (or smaller), in four
    /// small moves. *start*: how far apart they go down.
    public static List<double> Spread(int notches, bool into, double start)
    {
        var list = new List<double> { start };
        for (var k = 1; k <= notches * 4; k++) list.Add(into ? start * (1 + 0.05 * k) : start / (1 + 0.05 * k));
        return list;
    }

    static POINTER_TYPE_INFO Contact(uint id, int x, int y, uint flags) => new()
    {
        type = PT_TOUCH,
        touchInfo = new POINTER_TOUCH_INFO
        {
            pointerInfo = new POINTER_INFO
            {
                pointerType = PT_TOUCH, pointerId = id, pointerFlags = flags | (id == 0 ? FLAG_PRIMARY : 0),
                ptPixelLocation = new Native.POINT { X = x, Y = y },
            },
            touchMask = TOUCH_MASK_CONTACTAREA | TOUCH_MASK_ORIENTATION | TOUCH_MASK_PRESSURE,
            rcContact = new Native.RECT { Left = x - 2, Top = y - 2, Right = x + 2, Bottom = y + 2 },
            orientation = 90, pressure = 32000,
        },
    };

    /// Two fingers around (x, y), apart by each distance in turn, across. False when the touches couldn't go out.
    public static async Task<bool> Pinch(int x, int y, IReadOnlyList<double> apart)
    {
        if (!Can || apart.Count < 2) return false;
        InputWatch.OwnTouch(true);
        var ok = true;
        int half = (int)Math.Round(apart[0] / 2);
        bool Send(int h, uint flags)
        {
            var two = new[] { Contact(0, x - h, y, flags), Contact(1, x + h, y, flags) };
            lock (Lock) return InjectSyntheticPointerInput(_device, two, 2);
        }
        try
        {
            ok = Send(half, FLAG_DOWN | FLAG_INRANGE | FLAG_INCONTACT);
            // Held a moment where they went down, and again where they end: what a hand does, and what an app needs
            // to see both fingers before it reads a pinch, and the last move before they lift.
            for (var i = 0; ok && i < 4; i++)
            {
                await Task.Delay(16);
                ok = Send(half, FLAG_UPDATE | FLAG_INRANGE | FLAG_INCONTACT);
            }
            for (var i = 1; ok && i < apart.Count; i++)
            {
                await Task.Delay(20);
                half = (int)Math.Round(apart[i] / 2);
                ok = Send(half, FLAG_UPDATE | FLAG_INRANGE | FLAG_INCONTACT);
            }
            for (var i = 0; ok && i < 4; i++)
            {
                await Task.Delay(16);
                ok = Send(half, FLAG_UPDATE | FLAG_INRANGE | FLAG_INCONTACT);
            }
        }
        finally
        {
            // The fingers are always lifted: left down, they would hold the screen.
            Send(half, FLAG_UP);
            await Task.Delay(60);
            InputWatch.OwnTouch(false);
        }
        return ok;
    }
}
