// The microphone, through Windows' wave input: the default recording device, asked for one channel at 16 kHz (what the
// deck takes; Windows converts), a tenth of a second at a time, on a thread of its own. Only open while the person is
// heard: Listen.cs closes it as soon as listening ends.

using System.Runtime.InteropServices;
using Captain.Core.Voice;

namespace Captain.Windows.Voice;

public sealed class WaveMic : IMic
{
    const int Buffers = 4;
    readonly int Rate, Bytes;

    /// The microphone at *rate* (16 kHz for the deck; 48 kHz for a stream).
    public WaveMic(int rate = 16_000)
    {
        Rate = rate;
        Bytes = rate / 10 * 2;
    }

    Thread? _thread;
    volatile bool _closing;
    IntPtr _in, _event;

    public void Open(Action<MicSound> each)
    {
        Close();
        var f = new WAVEFORMATEX { wFormatTag = 1, nChannels = 1, nSamplesPerSec = (uint)Rate, wBitsPerSample = 16, nBlockAlign = 2, nAvgBytesPerSec = (uint)Rate * 2 };
        _event = CreateEvent(IntPtr.Zero, false, false, null);
        var r = waveInOpen(out _in, WAVE_MAPPER, ref f, _event, IntPtr.Zero, CALLBACK_EVENT);
        if (r != 0)
        {
            CloseHandle(_event);
            _in = _event = IntPtr.Zero;
            throw new InvalidOperationException(r == MMSYSERR_BADDEVICEID || r == MMSYSERR_NODRIVER
                ? "No microphone found."
                : $"The microphone didn't start (Windows said {r}). Check Settings › Privacy & security › Microphone: desktop apps may use it.");
        }
        var heads = new List<IntPtr>();
        for (var i = 0; i < Buffers; i++)
        {
            var h = Marshal.AllocHGlobal(HeaderBytes);
            Marshal.StructureToPtr(new WAVEHDR { lpData = Marshal.AllocHGlobal(Bytes), dwBufferLength = (uint)Bytes }, h, false);
            waveInPrepareHeader(_in, h, HeaderSize);
            waveInAddBuffer(_in, h, HeaderSize);
            heads.Add(h);
        }
        _closing = false;
        var hin = _in;
        var ev = _event;
        _thread = new Thread(() =>
        {
            var next = 0;
            while (true)
            {
                WaitForSingleObject(ev, 200);
                while (true)
                {
                    var h = heads[next];
                    if ((Marshal.ReadInt32(h, FlagsAt) & WHDR_DONE) == 0) break;
                    var got = Marshal.ReadInt32(h, RecordedAt);
                    if (!_closing && got > 0)
                    {
                        var data = new byte[got];
                        Marshal.Copy(Marshal.ReadIntPtr(h), data, 0, got);
                        try { each(new MicSound(Pcm.ToFloats(data), Rate, 1)); } catch { }
                    }
                    if (_closing) break;
                    waveInUnprepareHeader(hin, h, HeaderSize);
                    Marshal.WriteInt32(h, FlagsAt, 0);
                    waveInPrepareHeader(hin, h, HeaderSize);
                    waveInAddBuffer(hin, h, HeaderSize);
                    next = (next + 1) % Buffers;
                }
                if (_closing) break;
            }
            waveInReset(hin);
            foreach (var h in heads)
            {
                waveInUnprepareHeader(hin, h, HeaderSize);
                Marshal.FreeHGlobal(Marshal.ReadIntPtr(h));
                Marshal.FreeHGlobal(h);
            }
            waveInClose(hin);
            CloseHandle(ev);
        }) { IsBackground = true, Name = "Captain microphone" };
        if (waveInStart(_in) != 0)
        {
            _closing = true;
            _thread.Start();
            _thread = null;
            _in = _event = IntPtr.Zero;
            throw new InvalidOperationException("The microphone didn't start. Check Settings › Privacy & security › Microphone: desktop apps may use it.");
        }
        _thread.Start();
    }

    public void Close()
    {
        if (_thread == null) return;
        _closing = true;
        SetEvent(_event);
        _thread.Join(2000);
        _thread = null;
        _in = _event = IntPtr.Zero;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 2)]
    struct WAVEFORMATEX
    {
        public ushort wFormatTag, nChannels;
        public uint nSamplesPerSec, nAvgBytesPerSec;
        public ushort nBlockAlign, wBitsPerSample, cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct WAVEHDR
    {
        public IntPtr lpData;
        public uint dwBufferLength, dwBytesRecorded;
        public IntPtr dwUser;
        public uint dwFlags, dwLoops;
        public IntPtr lpNext, reserved;
    }

    static readonly int HeaderBytes = Marshal.SizeOf<WAVEHDR>();
    static readonly uint HeaderSize = (uint)HeaderBytes;
    static readonly int FlagsAt = (int)Marshal.OffsetOf<WAVEHDR>(nameof(WAVEHDR.dwFlags));
    static readonly int RecordedAt = (int)Marshal.OffsetOf<WAVEHDR>(nameof(WAVEHDR.dwBytesRecorded));
    const int WHDR_DONE = 1, MMSYSERR_BADDEVICEID = 2, MMSYSERR_NODRIVER = 6;
    const uint WAVE_MAPPER = 0xFFFFFFFF, CALLBACK_EVENT = 0x50000;

    [DllImport("winmm.dll")] static extern int waveInOpen(out IntPtr hwi, uint device, ref WAVEFORMATEX f, IntPtr callback, IntPtr instance, uint flags);
    [DllImport("winmm.dll")] static extern int waveInPrepareHeader(IntPtr hwi, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveInUnprepareHeader(IntPtr hwi, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveInAddBuffer(IntPtr hwi, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveInStart(IntPtr hwi);
    [DllImport("winmm.dll")] static extern int waveInReset(IntPtr hwi);
    [DllImport("winmm.dll")] static extern int waveInClose(IntPtr hwi);
    [DllImport("kernel32.dll")] static extern IntPtr CreateEvent(IntPtr attrs, bool manual, bool initial, string? name);
    [DllImport("kernel32.dll")] static extern bool SetEvent(IntPtr e);
    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
}
