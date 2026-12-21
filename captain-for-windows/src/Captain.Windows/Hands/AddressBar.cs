// What a window's address bar says: a browser's page (whose page it is decides whether it is the person's Flight
// Deck), or Explorer's place (a Control Panel page that guards the PC is never an agent's).

using UIA = Interop.UIAutomationClient;

namespace Captain.Windows.Hands;

public static class AddressBar
{
    /// Call on an MTA thread.
    public static string Read(IntPtr window, string exe)
    {
        var root = Uia.FromHandle(window);
        var auto = Uia.Auto;
        var req = auto.CreateCacheRequest();
        foreach (var p in new[] { Uia.Prop.ControlType, Uia.Prop.Name, Uia.Prop.ValueValue, Uia.Prop.AutomationId, Uia.Prop.ClassName })
            req.AddProperty(p);
        req.TreeScope = UIA.TreeScope.TreeScope_Element;
        if (exe == "explorer.exe")
        {
            // The breadcrumb bar names the place: "Address: Control Panel\User Accounts\Credential Manager".
            var bars = root.FindAllBuildCache(UIA.TreeScope.TreeScope_Descendants,
                auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.ToolBar), req);
            foreach (var b in Uia.Items(bars))
            {
                var name = Uia.Str(b, Uia.Prop.Name);
                var i = name.IndexOf(':');
                if (i > 0 && i < 20 && name.Length > i + 1) return name[(i + 1)..].Trim().Replace("\\", " › ");
            }
            // Windows 11's own bar: a breadcrumb of items, or the address in an edit field while it is typed into.
            var crumbs = root.FindFirstBuildCache(UIA.TreeScope.TreeScope_Descendants,
                auto.CreatePropertyCondition(Uia.Prop.AutomationId, "PART_BreadcrumbBar"), req);
            if (crumbs != null)
            {
                var items = crumbs.FindAllBuildCache(UIA.TreeScope.TreeScope_Descendants,
                    auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.SplitButton), req);
                var names = Uia.Items(items).Select(e => Uia.Str(e, Uia.Prop.Name)).Where(n => n.Length > 0).ToList();
                if (names.Count > 0) return string.Join(" › ", names);
            }
            return "";
        }
        var edits = root.FindAllBuildCache(UIA.TreeScope.TreeScope_Descendants,
            auto.CreatePropertyCondition(Uia.Prop.ControlType, Uia.Type.Edit), req);
        foreach (var e in Uia.Items(edits).Take(12))
            if (LooksLikeAddress(Uia.Str(e, Uia.Prop.Name), Uia.Str(e, Uia.Prop.ValueValue)) is { } url) return url;
        return "";
    }

    /// The address bar's text as a web address: http(s) only, as on the Mac (and as the ask reads it, W1).
    public static string? LooksLikeAddress(string name, string value)
    {
        var v = value.Trim();
        if (v.Length == 0 || v.Contains(' ')) return null;
        if (v.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || v.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return v;
        var n = name.ToLowerInvariant();
        if (!(n.Contains("address") || n.Contains("location") || n.Contains("url"))) return null;
        if (!v.Contains('.') && !v.StartsWith("localhost", StringComparison.OrdinalIgnoreCase)) return null;
        // Chromium leaves out the scheme while it shows a page: a local address is plain http, the rest https.
        var host = v.Split('/', ':')[0];
        var local = host == "localhost" || System.Net.IPAddress.TryParse(host, out _);
        return (local ? "http://" : "https://") + v;
    }
}
