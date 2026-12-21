// Chromium (Chrome, Edge, Electron, WebView2) builds a page's accessibility tree only once something asks for it the
// way screen readers do: an MSAA request for each page surface's client object. UI Automation's own first request
// isn't always enough (the Mac app sets AXManualAccessibility for the same reason).

using System.Runtime.InteropServices;

namespace Captain.Windows;

public static class Web
{
    [DllImport("oleacc.dll")]
    static extern int AccessibleObjectFromWindow(IntPtr hwnd, uint id, ref Guid iid, [MarshalAs(UnmanagedType.IUnknown)] out object? obj);

    static Guid IID_IAccessible = new("618736E0-3C3D-11CF-810C-00AA00389B71");
    static Guid IID_IAccessible2 = new("E89F726E-C4F4-4C19-BB19-B647D7FA8478");
    const uint OBJID_CLIENT = 0xFFFFFFFC;

    [ComImport, Guid("6D5140C1-7436-11CE-8034-00AA006009FA"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IServiceProvider
    {
        [PreserveSig] int QueryService(ref Guid service, ref Guid riid, out IntPtr obj);
    }

    /// The page surfaces under *top*.
    public static List<IntPtr> Surfaces(IntPtr top) =>
        Native.Children(top).Where(h => Native.ClassName(h) == "Chrome_RenderWidgetHostHWND").ToList();

    /// Asks each page surface for its client object; returns how many were asked.
    public static int Wake(IntPtr top)
    {
        var n = 0;
        // Chrome draws its pages without a window of their own until accessibility is on: then ask the top window.
        var surfaces = Surfaces(top);
        if (surfaces.Count == 0 && Native.ClassName(top) == "Chrome_WidgetWin_1") surfaces.Add(top);
        foreach (var h in surfaces)
        {
            if (AccessibleObjectFromWindow(h, OBJID_CLIENT, ref IID_IAccessible, out var obj) == 0) n++;
            // Screen readers then ask for IAccessible2 through IServiceProvider; Chromium takes that as one being on.
            if (obj is IServiceProvider sp)
            {
                try
                {
                    var ia2 = IID_IAccessible2;
                    var acc = IID_IAccessible;
                    if (sp.QueryService(ref acc, ref ia2, out var p) == 0 && p != IntPtr.Zero) Marshal.Release(p);
                }
                catch { }
            }
            if (obj != null) Marshal.ReleaseComObject(obj);
        }
        return n;
    }
}
