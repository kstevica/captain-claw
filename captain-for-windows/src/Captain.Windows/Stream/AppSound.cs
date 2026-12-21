// One program's sound and nothing else's: Windows' process loopback (the app and the processes it started, as a
// browser's sound comes from a helper process of its own). The Mac takes the same with ScreenCaptureKit's audio.
//
// Windows has it from build 20348 (Windows 11, and Server 2022); on Windows 10 there is none, and the stream goes
// without the app's sound (Available says so before anyone asks for it). Nothing here changes what the person hears.
//
// The sound arrives as 48 kHz stereo 16-bit (Windows converts whatever the app plays), a few hundredths of a second at
// a time, on a thread of its own.

using System.Runtime.InteropServices;
using Captain.Core.Stream;

namespace Captain.Windows.Stream;

public sealed class AppSound : IDisposable
{
    /// Does this Windows take one program's sound apart?
    public static bool Available => Environment.OSVersion.Version.Build >= 20348;

    readonly int _pid;
    readonly Action<float[]> _each;
    Thread? _thread;
    volatile bool _closing;
    IntPtr _event;

    /// Frames that came, for the checks.
    public long Frames { get; private set; }
    public string? Problem { get; private set; }

    AppSound(int pid, Action<float[]> each)
    {
        _pid = pid;
        _each = each;
    }

    /// *pid*'s sound (48 kHz stereo, left, right, …) to *each*, until Dispose; null with *problem* when it can't be had.
    public static AppSound? Open(int pid, Action<float[]> each, out string? problem)
    {
        problem = null;
        if (!Available)
        {
            problem = "This Windows can't take one program's sound apart (it needs Windows 11).";
            return null;
        }
        var s = new AppSound(pid, each);
        try
        {
            // Asked from a thread of the shared apartment: Windows answers there, whatever thread asks.
            Task.Run(s.Begin).GetAwaiter().GetResult();
            return s;
        }
        catch (Exception e)
        {
            problem = $"The program's sound couldn't be had: {e.Message.TrimEnd('.')}.";
            s.Dispose();
            return null;
        }
    }

    void Begin()
    {
        var client = Activate(_pid);
        var f = new WAVEFORMATEX
        {
            wFormatTag = 1, nChannels = 2, nSamplesPerSec = StageMixer.Rate, wBitsPerSample = 16, nBlockAlign = 4,
            nAvgBytesPerSec = StageMixer.Rate * 4,
        };
        // A fifth of a second of room: the thread takes what came every 10 ms or so.
        Marshal.ThrowExceptionForHR(client.Initialize(0, LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM, 2_000_000, 0, ref f, IntPtr.Zero));
        _event = CreateEvent(IntPtr.Zero, false, false, null);
        Marshal.ThrowExceptionForHR(client.SetEventHandle(_event));
        var iid = typeof(IAudioCaptureClient).GUID;
        Marshal.ThrowExceptionForHR(client.GetService(ref iid, out var o));
        var capture = (IAudioCaptureClient)o;
        Marshal.ThrowExceptionForHR(client.Start());
        var ev = _event;
        _thread = new Thread(() => Run(client, capture, ev)) { IsBackground = true, Name = "Captain app sound" };
        _thread.Start();
    }

    void Run(IAudioClient client, IAudioCaptureClient capture, IntPtr ev)
    {
        try
        {
            while (!_closing)
            {
                WaitForSingleObject(ev, 100);
                while (!_closing && capture.GetNextPacketSize(out var n) >= 0 && n > 0)
                {
                    if (capture.GetBuffer(out var data, out var frames, out var flags, out _, out _) < 0) break;
                    var bytes = new byte[frames * 4];
                    if ((flags & SILENT) == 0 && data != IntPtr.Zero) Marshal.Copy(data, bytes, 0, bytes.Length);
                    capture.ReleaseBuffer(frames);
                    Frames += frames;
                    try { _each(Pcm.Stereo48kFromInt16(bytes, StageMixer.Rate)); } catch { }
                }
            }
        }
        catch (Exception e) { Problem = e.Message; }
        finally
        {
            try { client.Stop(); } catch { }
            Marshal.ReleaseComObject(capture);
            Marshal.ReleaseComObject(client);
            CloseHandle(ev);
        }
    }

    public void Dispose()
    {
        _closing = true;
        if (_thread == null)
        {
            if (_event != IntPtr.Zero) CloseHandle(_event);
            _event = IntPtr.Zero;
            return;
        }
        SetEvent(_event);
        _thread.Join(2000);
        _thread = null;
        _event = IntPtr.Zero;
    }

    // ── activation ──

    static IAudioClient Activate(int pid)
    {
        // AUDIOCLIENT_ACTIVATION_PARAMS: process loopback (1), of the target and the processes it started (mode 0).
        var p = Marshal.AllocHGlobal(12);
        var prop = Marshal.AllocHGlobal(24);
        try
        {
            Marshal.WriteInt32(p, 0, 1);
            Marshal.WriteInt32(p, 4, pid);
            Marshal.WriteInt32(p, 8, 0);
            for (var i = 0; i < 24; i += 8) Marshal.WriteInt64(prop, i, 0);
            Marshal.WriteInt16(prop, 0, 65);              // VT_BLOB
            Marshal.WriteInt32(prop, 8, 12);              // its size
            Marshal.WriteIntPtr(prop, 16, p);             // and where it is
            var done = new Completion();
            var iid = typeof(IAudioClient).GUID;
            Marshal.ThrowExceptionForHR(ActivateAudioInterfaceAsync("VAD\\Process_Loopback", ref iid, prop, done, out var op));
            try
            {
                if (!done.Done.Wait(5000)) throw new TimeoutException("Windows didn't answer");
                Marshal.ThrowExceptionForHR(op.GetActivateResult(out var hr, out var unk));
                Marshal.ThrowExceptionForHR(hr);
                return (IAudioClient)unk;
            }
            finally { Marshal.ReleaseComObject(op); }
        }
        finally
        {
            Marshal.FreeHGlobal(prop);
            Marshal.FreeHGlobal(p);
        }
    }

    /// Windows calls this back from a thread of its own (the class is agile: .NET's COM wrappers are).
    [ComVisible(true)]
    sealed class Completion : IActivateAudioInterfaceCompletionHandler
    {
        public readonly ManualResetEventSlim Done = new();

        public int ActivateCompleted(IActivateAudioInterfaceAsyncOperation op)
        {
            Done.Set();
            return 0;
        }
    }

    const uint LOOPBACK = 0x00020000, EVENTCALLBACK = 0x00040000, AUTOCONVERTPCM = 0x80000000;
    const uint SILENT = 0x2;

    [StructLayout(LayoutKind.Sequential, Pack = 2)]
    struct WAVEFORMATEX
    {
        public ushort wFormatTag, nChannels;
        public uint nSamplesPerSec, nAvgBytesPerSec;
        public ushort nBlockAlign, wBitsPerSample, cbSize;
    }

    [ComImport, Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioClient
    {
        [PreserveSig] int Initialize(int shareMode, uint flags, long duration, long period, ref WAVEFORMATEX format, IntPtr session);
        [PreserveSig] int GetBufferSize(out uint frames);
        [PreserveSig] int GetStreamLatency(out long latency);
        [PreserveSig] int GetCurrentPadding(out uint frames);
        [PreserveSig] int IsFormatSupported(int shareMode, IntPtr format, IntPtr closest);
        [PreserveSig] int GetMixFormat(out IntPtr format);
        [PreserveSig] int GetDevicePeriod(out long def, out long min);
        [PreserveSig] int Start();
        [PreserveSig] int Stop();
        [PreserveSig] int Reset();
        [PreserveSig] int SetEventHandle(IntPtr handle);
        [PreserveSig] int GetService(ref Guid iid, [MarshalAs(UnmanagedType.IUnknown)] out object service);
    }

    [ComImport, Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioCaptureClient
    {
        [PreserveSig] int GetBuffer(out IntPtr data, out uint frames, out uint flags, out ulong position, out ulong qpc);
        [PreserveSig] int ReleaseBuffer(uint frames);
        [PreserveSig] int GetNextPacketSize(out uint frames);
    }

    [ComImport, Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IActivateAudioInterfaceAsyncOperation
    {
        [PreserveSig] int GetActivateResult(out int result, [MarshalAs(UnmanagedType.IUnknown)] out object activated);
    }

    [ComImport, Guid("41D949AB-9862-444A-80F6-C261334DA5EB"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IActivateAudioInterfaceCompletionHandler
    {
        [PreserveSig] int ActivateCompleted(IActivateAudioInterfaceAsyncOperation op);
    }

    [DllImport("Mmdevapi.dll", ExactSpelling = true, PreserveSig = true)]
    static extern int ActivateAudioInterfaceAsync([MarshalAs(UnmanagedType.LPWStr)] string path, ref Guid iid, IntPtr parameters,
        IActivateAudioInterfaceCompletionHandler handler, out IActivateAudioInterfaceAsyncOperation op);

    [DllImport("kernel32.dll")] static extern IntPtr CreateEvent(IntPtr attrs, bool manual, bool initial, string? name);
    [DllImport("kernel32.dll")] static extern bool SetEvent(IntPtr e);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
}
