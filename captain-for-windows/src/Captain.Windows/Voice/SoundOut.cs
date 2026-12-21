// Where this PC's sound goes (the Mac's SoundOutput.swift). Through speakers the microphone hears Captain's own voice;
// in headphones it doesn't. Captain listens while it talks only when Windows says the default way out is headphones,
// a headset or a handset: anything else, and anything unknown, is taken for speakers.

using System.Runtime.InteropServices;
using Captain.Core.Voice;

namespace Captain.Windows.Voice;

public static class SoundOut
{
    /// The sound of this PC now reaches only whoever wears the headphones.
    public static bool InEars() => Pcm.InEars(FormFactor());

    /// The default way out's kind (EndpointFormFactor), null when Windows doesn't say.
    public static int? FormFactor()
    {
        try
        {
            var e = (IMMDeviceEnumerator)new MMDeviceEnumerator();
            try
            {
                if (e.GetDefaultAudioEndpoint(0 /* eRender */, 0 /* eConsole */, out var device) != 0 || device == null) return null;
                try
                {
                    if (device.OpenPropertyStore(0 /* STGM_READ */, out var store) != 0 || store == null) return null;
                    try
                    {
                        var key = FormFactorKey;
                        if (store.GetValue(ref key, out var v) != 0) return null;
                        return v.vt == 19 /* VT_UI4 */ ? (int)v.uintVal : null;
                    }
                    finally { Marshal.ReleaseComObject(store); }
                }
                finally { Marshal.ReleaseComObject(device); }
            }
            finally { Marshal.ReleaseComObject(e); }
        }
        catch { return null; }
    }

    static readonly PROPERTYKEY FormFactorKey = new() { fmtid = new Guid("1da5d803-d492-4edd-8c23-e0c0ffee7f0e"), pid = 0 };

    [StructLayout(LayoutKind.Sequential)]
    struct PROPERTYKEY { public Guid fmtid; public uint pid; }

    [StructLayout(LayoutKind.Explicit, Size = 24)]
    struct PROPVARIANT
    {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public uint uintVal;
    }

    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    class MMDeviceEnumerator { }

    [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator
    {
        [PreserveSig] int EnumAudioEndpoints(int flow, int mask, out IntPtr devices);
        [PreserveSig] int GetDefaultAudioEndpoint(int flow, int role, out IMMDevice device);
    }

    [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice
    {
        [PreserveSig] int Activate(ref Guid iid, int context, IntPtr parameters, out IntPtr made);
        [PreserveSig] int OpenPropertyStore(int access, out IPropertyStore store);
    }

    [ComImport, Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPropertyStore
    {
        [PreserveSig] int GetCount(out int count);
        [PreserveSig] int GetAt(int i, out PROPERTYKEY key);
        [PreserveSig] int GetValue(ref PROPERTYKEY key, out PROPVARIANT value);
    }
}
