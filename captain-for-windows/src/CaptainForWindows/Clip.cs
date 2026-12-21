// The clipboard: the copy fallback (Ctrl+C for an app that can't report its selection, then the person's
// clipboard put back, and the copy taken out of their clipboard history) and paste-back. On the UI thread: the
// clipboard wants an STA thread.

using System.Runtime.InteropServices;
using System.Windows;
using Captain.Windows;
using WinClip = Windows.ApplicationModel.DataTransfer.Clipboard;

namespace CaptainForWindows;

static class Clip
{
    const ushort VK_CONTROL = 0x11, VK_C = 0x43, VK_V = 0x56, VK_LSHIFT = 0xA0, VK_RSHIFT = 0xA1;

    /// The checks' runs (--selftest --keep-clipboard): what's set isn't kept in the clipboard's history.
    public static bool Quiet;

    /// What the person had: each format the clipboard gives, kept as it was.
    public static DataObject? Keep()
    {
        try
        {
            var d = Retry(Clipboard.GetDataObject);
            if (d == null) return null;
            var copy = new DataObject();
            var any = false;
            foreach (var f in d.GetFormats(false))
            {
                try
                {
                    var v = d.GetData(f, false);
                    if (v == null) continue;
                    copy.SetData(f, v, false);
                    any = true;
                }
                catch { }
            }
            return any ? copy : null;
        }
        catch { return null; }
    }

    public static void PutBack(DataObject? kept)
    {
        try
        {
            if (kept == null) { Retry(() => { Clipboard.Clear(); return true; }); return; }
            // Not a new entry in the person's clipboard history: it's theirs, put back.
            kept.SetData("ExcludeClipboardContentFromMonitorProcessing", new byte[] { 0 });
            Retry(() => { Clipboard.SetDataObject(kept, true); return true; });
        }
        catch { }
    }

    /// Presses Ctrl+C in the front app and gives back what it copied (or null), the clipboard put back as it was.
    /// Waits up to 0.4 s for the copy, as on the Mac.
    public static string? CopySelection()
    {
        var kept = Keep();
        var before = Native.GetClipboardSequenceNumber();
        // A Shift still held (the ask key) would make it Ctrl+Shift+C: another command in many apps.
        foreach (var vk in new[] { VK_LSHIFT, VK_RSHIFT })
            if ((Native.GetAsyncKeyState(vk) & 0x8000) != 0) Native.KeyUp(vk);
        Native.Chord(VK_CONTROL, VK_C);
        var waited = System.Diagnostics.Stopwatch.StartNew();
        while (Native.GetClipboardSequenceNumber() == before && waited.ElapsedMilliseconds < 400) Thread.Sleep(20);
        if (Native.GetClipboardSequenceNumber() == before) return null;   // nothing was copied: nothing selected
        Thread.Sleep(30);
        string? text = null;
        var copiedAt = DateTimeOffset.Now;
        try { text = Retry(() => Clipboard.ContainsText() ? Clipboard.GetText() : null); } catch { }
        PutBack(kept);
        if (!string.IsNullOrEmpty(text)) ForgetCopied(text, copiedAt);
        return text;
    }

    /// What the last copy fallback did about the clipboard's history: forgotten, off, not found, or why it failed.
    public static string LastForget = "";

    /// Windows keeps what Ctrl+C copied in the person's clipboard history (Win+V) even once the clipboard is put
    /// back: the copy was this app's, not theirs, so it's taken out again — the newest item, with that text, from
    /// just now.
    static async void ForgetCopied(string text, DateTimeOffset copiedAt)
    {
        try
        {
            if (!WinClip.IsHistoryEnabled()) { LastForget = "off"; return; }
            for (var attempt = 0; attempt < 6; attempt++)
            {
                var r = await WinClip.GetHistoryItemsAsync();
                if (r.Status != global::Windows.ApplicationModel.DataTransfer.ClipboardHistoryItemsResultStatus.Success)
                {
                    LastForget = "failed: " + r.Status;
                    return;
                }
                foreach (var item in r.Items.Take(4))
                {
                    if (item.Timestamp < copiedAt.AddSeconds(-2)) break;
                    if (!item.Content.Contains(global::Windows.ApplicationModel.DataTransfer.StandardDataFormats.Text)) continue;
                    if (await item.Content.GetTextAsync() != text) continue;
                    LastForget = WinClip.DeleteItemFromHistory(item) ? "forgotten" : "failed: not deleted";
                    return;
                }
                await Task.Delay(150);   // the history takes the copy a moment after the clipboard does
            }
            LastForget = "not found";
        }
        catch (Exception e) { LastForget = "failed: " + e.Message; }
    }

    public static void SetText(string text)
    {
        try
        {
            if (!Quiet) { Retry(() => { Clipboard.SetText(text); return true; }); return; }
            var d = new DataObject(DataFormats.UnicodeText, text);
            d.SetData("ExcludeClipboardContentFromMonitorProcessing", new byte[] { 0 });
            Retry(() => { Clipboard.SetDataObject(d, true); return true; });
        }
        catch { }
    }

    /// Back to the app the ask came from, with *text* pasted where the person was (their clipboard keeps it,
    /// as on the Mac).
    public static async Task PasteInto(IntPtr window, string text)
    {
        SetText(text);
        Native.TakeFront(window);
        await Task.Delay(350);
        if (Native.Root(Native.GetForegroundWindow()) == window) Native.Chord(VK_CONTROL, VK_V);
    }

    /// The clipboard is shared: another program may hold it for a moment.
    static T Retry<T>(Func<T> body)
    {
        for (var i = 0; ; i++)
        {
            try { return body(); }
            catch (COMException) when (i < 8) { Thread.Sleep(25); }
            catch (ExternalException) when (i < 8) { Thread.Sleep(25); }
        }
    }
}
