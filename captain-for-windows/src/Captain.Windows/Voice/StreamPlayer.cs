// Plays sound that is still arriving (the Mac's LineSound.swift): what came is played in order through Windows' wave
// output; when the next piece is late there is a short silence, and it goes on. A whole WAV file is played the same
// way, all of it handed over at once. Used on the UI thread; the volume is applied to the samples, so 0 is silent
// without touching the person's own volume.

using System.Runtime.InteropServices;
using Captain.Core.Voice;

namespace Captain.Windows.Voice;

public sealed class StreamPlayer
{
    /// This much is gathered before the first sound, so a small hitch on the way isn't heard.
    public const double Ahead = 0.12;

    /// Everything that came was played (after Finish).
    public Action? OnDone;
    public bool Started { get; private set; }
    /// Seconds of sound that came so far.
    public double Seconds { get; private set; }

    readonly int _rate, _channels;
    readonly float _volume;
    readonly List<byte> _odd = new();          // part of a sample, waiting for the rest
    readonly List<byte[]> _waiting = new();
    readonly List<IntPtr> _handed = new();     // headers handed to Windows and not yet played
    IntPtr _out;
    bool _ended, _stopped;
    DateTime _startedAt;

    StreamPlayer(int rate, int channels, float volume)
    {
        _rate = rate;
        _channels = channels;
        _volume = volume;
    }

    public static StreamPlayer? Make(double rate, float volume, int channels = 1) =>
        rate is < 8000 or > 192_000 || channels is < 1 or > 2 ? null : new StreamPlayer((int)rate, channels, Math.Clamp(volume, 0, 1));

    /// Seconds of what came that are still to be heard.
    public double Left => Started ? Math.Max(0, Seconds - (DateTime.UtcNow - _startedAt).TotalSeconds) : Seconds;

    /// The next piece. False when this PC can't play it.
    public bool Add(byte[] data)
    {
        if (_stopped || _ended) return false;
        _odd.AddRange(data);
        var block = 2 * _channels;
        var whole = _odd.Count / block * block;
        if (whole == 0) return true;
        var buf = _odd.GetRange(0, whole).ToArray();
        _odd.RemoveRange(0, whole);
        Pcm.Scale(buf, _volume);
        Seconds += (double)whole / block / _rate;
        if (Started) return Hand(buf);
        _waiting.Add(buf);
        return Seconds < Ahead || Begin();
    }

    /// No more comes. False when nothing playable ever came.
    public bool Finish()
    {
        if (_stopped || _ended) return false;
        _ended = true;
        if (!Started && (_waiting.Count == 0 || !Begin())) return false;
        Over();
        return true;
    }

    public void Stop()
    {
        if (_stopped) return;
        _stopped = true;
        _waiting.Clear();
        if (_out == IntPtr.Zero) return;
        waveOutReset(_out);
        foreach (var h in _handed) Free(h);
        _handed.Clear();
        waveOutClose(_out);
        _out = IntPtr.Zero;
    }

    bool Begin()
    {
        var f = new WAVEFORMATEX
        {
            wFormatTag = 1, nChannels = (ushort)_channels, nSamplesPerSec = (uint)_rate, wBitsPerSample = 16,
            nBlockAlign = (ushort)(2 * _channels), nAvgBytesPerSec = (uint)(_rate * 2 * _channels),
        };
        if (waveOutOpen(out _out, WAVE_MAPPER, ref f, IntPtr.Zero, IntPtr.Zero, 0) != 0)
        {
            _out = IntPtr.Zero;
            return false;
        }
        Started = true;
        _startedAt = DateTime.UtcNow;
        var first = _waiting.ToList();
        _waiting.Clear();
        foreach (var b in first)
            if (!Hand(b)) return false;
        _ = Watch();
        return true;
    }

    bool Hand(byte[] buf)
    {
        // Where the sound ran out before this piece came, the line takes that much longer.
        var behind = (DateTime.UtcNow - _startedAt).TotalSeconds - (Seconds - (double)buf.Length / (2 * _channels) / _rate);
        if (_handed.Count == 0 && behind > 0) _startedAt = _startedAt.AddSeconds(behind);
        var data = Marshal.AllocHGlobal(buf.Length);
        Marshal.Copy(buf, 0, data, buf.Length);
        var h = Marshal.AllocHGlobal(HeaderBytes);
        Marshal.StructureToPtr(new WAVEHDR { lpData = data, dwBufferLength = (uint)buf.Length }, h, false);
        if (waveOutPrepareHeader(_out, h, HeaderSize) != 0 || waveOutWrite(_out, h, HeaderSize) != 0)
        {
            waveOutUnprepareHeader(_out, h, HeaderSize);
            Marshal.FreeHGlobal(data);
            Marshal.FreeHGlobal(h);
            return false;
        }
        _handed.Add(h);
        return true;
    }

    /// What Windows has played is given back; once all of it is and nothing more comes, the line is over.
    async Task Watch()
    {
        while (!_stopped)
        {
            await Task.Delay(20);
            if (_stopped) return;
            var done = _handed.Where(h => (Marshal.ReadInt32(h, FlagsAt) & WHDR_DONE) != 0).ToList();
            foreach (var h in done)
            {
                _handed.Remove(h);
                Free(h);
            }
            if (done.Count > 0) Over();
        }
    }

    void Free(IntPtr h)
    {
        waveOutUnprepareHeader(_out, h, HeaderSize);
        Marshal.FreeHGlobal(Marshal.ReadIntPtr(h));
        Marshal.FreeHGlobal(h);
    }

    void Over()
    {
        if (!_ended || _stopped || _handed.Count > 0) return;
        Stop();
        OnDone?.Invoke();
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
    const int WHDR_DONE = 1;
    const uint WAVE_MAPPER = 0xFFFFFFFF;

    [DllImport("winmm.dll")] static extern int waveOutOpen(out IntPtr hwo, uint device, ref WAVEFORMATEX f, IntPtr callback, IntPtr instance, uint flags);
    [DllImport("winmm.dll")] static extern int waveOutPrepareHeader(IntPtr hwo, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveOutUnprepareHeader(IntPtr hwo, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveOutWrite(IntPtr hwo, IntPtr hdr, uint size);
    [DllImport("winmm.dll")] static extern int waveOutReset(IntPtr hwo);
    [DllImport("winmm.dll")] static extern int waveOutClose(IntPtr hwo);
}
