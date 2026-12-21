// H.264 and AAC through Windows' own encoders (Media Foundation's, in software: the same on every PC). The Mac
// makes the same two with VideoToolbox and AVAudioConverter (Stage.swift, StageSound.swift).

using System.Runtime.InteropServices;
using Captain.Core.Stream;

namespace Captain.Windows.Stream;

public sealed class H264Encoder : IDisposable
{
    public sealed record Frame(byte[] Units, bool Key, byte[]? Sps, byte[]? Pps, uint Ms);

    readonly MftRunner _run;
    readonly ICodecAPI? _api;
    readonly int _w, _h, _fps;
    byte[]? _sps, _pps;
    readonly object _lock = new();
    bool _done;

    public int Width => _w;
    public int Height => _h;

    H264Encoder(MftRunner run, ICodecAPI? api, int w, int h, int fps)
    {
        _run = run;
        _api = api;
        _w = w;
        _h = h;
        _fps = fps;
    }

    /// An encoder for pictures of *width* × *height* at *fps* and about *kbps*; null when Windows has none.
    public static H264Encoder? Make(int width, int height, int fps, int kbps) => MF.Shared(() => Made(width, height, fps, kbps));

    static H264Encoder? Made(int width, int height, int fps, int kbps)
    {
        try
        {
            MF.Start();
            var t = MF.Create<IMFTransform>(MF.H264EncoderClsid);
            var api = t as ICodecAPI;
            if (api != null)
            {
                MF.Set(api, MF.RateControlMode, 0u);             // a constant rate, as streaming services ask
                MF.Set(api, MF.MeanBitRate, (uint)(kbps * 1000));
                MF.Set(api, MF.GopSize, (uint)(fps * 2));        // a viewer can join every two seconds
                MF.Set(api, MF.BPictures, 0u);                   // each picture is sent as it is made
                MF.Set(api, MF.LowLatency, true);
                MF.Set(api, MF.QualityVsSpeed, 50u);
            }
            Marshal.ThrowExceptionForHR(MF.MFCreateMediaType(out var outType));
            outType.SetGUID(MF.MajorType, MF.Video);
            outType.SetGUID(MF.Subtype, MF.H264);
            outType.SetUINT32(MF.AvgBitrate, (uint)(kbps * 1000));
            outType.SetUINT64(MF.FrameSize, MF.Pair((uint)width, (uint)height));
            outType.SetUINT64(MF.FrameRate, MF.Pair((uint)fps, 1));
            outType.SetUINT64(MF.PixelAspect, MF.Pair(1, 1));
            outType.SetUINT32(MF.Interlace, 2);                  // progressive
            outType.SetUINT32(MF.Mpeg2Profile, 100);             // High
            Colour(outType);
            Marshal.ThrowExceptionForHR(t.SetOutputType(0, outType, 0));
            Marshal.ThrowExceptionForHR(MF.MFCreateMediaType(out var inType));
            inType.SetGUID(MF.MajorType, MF.Video);
            inType.SetGUID(MF.Subtype, MF.NV12);
            inType.SetUINT64(MF.FrameSize, MF.Pair((uint)width, (uint)height));
            inType.SetUINT64(MF.FrameRate, MF.Pair((uint)fps, 1));
            inType.SetUINT64(MF.PixelAspect, MF.Pair(1, 1));
            inType.SetUINT32(MF.Interlace, 2);
            Colour(inType);
            Marshal.ThrowExceptionForHR(t.SetInputType(0, inType, 0));
            Marshal.ReleaseComObject(outType);
            Marshal.ReleaseComObject(inType);
            return new H264Encoder(new MftRunner(t), api, width, height, fps);
        }
        catch { return null; }
    }

    /// The picture's colours are BT.709 in the video range (Canvas.ToNv12): the stream says so, so players show them right.
    static void Colour(IMFMediaType t)
    {
        t.SetUINT32(MF.YuvMatrix, 1);           // BT.709
        t.SetUINT32(MF.Primaries, 2);           // BT.709
        t.SetUINT32(MF.Transfer, 5);            // 709
        t.SetUINT32(MF.NominalRange, 2);        // 16–235
    }

    /// One picture (NV12, as Canvas.ToNv12 makes it) at *ms* into the stream; what the encoder has ready comes back.
    public List<Frame> Encode(byte[] nv12, uint ms, bool key = false) => MF.Shared(() => EncodeHere(nv12, ms, key))!;

    List<Frame> EncodeHere(byte[] nv12, uint ms, bool key)
    {
        lock (_lock)
        {
            if (_done) return new();
            if (key && _api != null) MF.Set(_api, MF.ForceKeyFrame, 1u);
            var s = MF.Sample(nv12, ms * 10_000L, 10_000_000L / _fps);
            try { return Out(_run.Push(s)); }
            finally { Marshal.ReleaseComObject(s); }
        }
    }

    public List<Frame> Finish() => MF.Shared(FinishHere)!;

    List<Frame> FinishHere()
    {
        lock (_lock)
        {
            if (_done) return new();
            _done = true;
            try { return Out(_run.Drain()); }
            catch { return new(); }
            finally { _run.Dispose(); }
        }
    }

    public void Dispose() => Finish();

    List<Frame> Out(List<(byte[] Data, long Time, bool Clean)> got)
    {
        var o = new List<Frame>();
        foreach (var (data, time, clean) in got)
        {
            var p = AnnexB.Split(data);
            if (p.Sps != null) _sps = p.Sps;
            if (p.Pps != null) _pps = p.Pps;
            var isKey = p.Key || clean;
            if (isKey && (_sps == null || _pps == null)) SetsFromType();
            if (p.Units.Length == 0) continue;
            o.Add(new Frame(p.Units, isKey, isKey ? _sps : null, isKey ? _pps : null, (uint)Math.Max(0, time / 10_000)));
        }
        return o;
    }

    /// Parameter sets the encoder keeps beside its pictures rather than in them: read from its output type.
    void SetsFromType()
    {
        try
        {
            if (_run.Transform.GetOutputCurrentType(0, out var t) < 0) return;
            try
            {
                if (t.GetBlobSize(MF.SequenceHeader, out var n) < 0 || n == 0) return;
                var b = new byte[n];
                if (t.GetBlob(MF.SequenceHeader, b, n, out var got) < 0) return;
                var head = AnnexB.Split(b.AsSpan(0, (int)got));
                _sps ??= head.Sps;
                _pps ??= head.Pps;
            }
            finally { Marshal.ReleaseComObject(t); }
        }
        catch { }
    }
}

public sealed class AacEncoder : IDisposable
{
    readonly MftRunner _run;
    readonly object _lock = new();
    long _frames;
    bool _done;

    AacEncoder(MftRunner run) => _run = run;

    /// AAC-LC in stereo at 48 kHz, at *kbps* (96, 128, 160 or 192: what Windows' encoder takes).
    public static AacEncoder? Make(int kbps) => MF.Shared(() => Made(kbps));

    static AacEncoder? Made(int kbps)
    {
        try
        {
            MF.Start();
            var t = MF.Create<IMFTransform>(MF.AacEncoderClsid);
            Marshal.ThrowExceptionForHR(MF.MFCreateMediaType(out var inType));
            inType.SetGUID(MF.MajorType, MF.Audio);
            inType.SetGUID(MF.Subtype, MF.Pcm);
            inType.SetUINT32(MF.AudioBits, 16);
            inType.SetUINT32(MF.AudioRate, StageMixer.Rate);
            inType.SetUINT32(MF.AudioChannels, 2);
            inType.SetUINT32(MF.AudioBlockAlign, 4);
            inType.SetUINT32(MF.AudioAvgBytes, StageMixer.Rate * 4);
            Marshal.ThrowExceptionForHR(MF.MFCreateMediaType(out var outType));
            outType.SetGUID(MF.MajorType, MF.Audio);
            outType.SetGUID(MF.Subtype, MF.Aac);
            outType.SetUINT32(MF.AudioBits, 16);
            outType.SetUINT32(MF.AudioRate, StageMixer.Rate);
            outType.SetUINT32(MF.AudioChannels, 2);
            outType.SetUINT32(MF.AudioAvgBytes, (uint)(Math.Clamp(kbps, 96, 192) / 32 * 32 * 1000 / 8));
            outType.SetUINT32(MF.AacPayload, 0);                 // raw AAC, as RTMP carries it
            outType.SetUINT32(MF.AacProfile, 0x29);
            // The encoder takes its input type first; should one ever want them the other way round, that is tried too.
            if (t.SetInputType(0, inType, 0) < 0 || t.SetOutputType(0, outType, 0) < 0)
            {
                Marshal.ThrowExceptionForHR(t.SetOutputType(0, outType, 0));
                Marshal.ThrowExceptionForHR(t.SetInputType(0, inType, 0));
            }
            Marshal.ReleaseComObject(inType);
            Marshal.ReleaseComObject(outType);
            return new AacEncoder(new MftRunner(t));
        }
        catch { return null; }
    }

    /// One packet's worth of the mix (left, right, …) in; the AAC that is ready out (none at the very start).
    public List<byte[]> Encode(ReadOnlySpan<float> stereo)
    {
        var pcm = Pcm.ToInt16(stereo);
        var n = stereo.Length / 2;
        return MF.Shared(() => EncodeHere(pcm, n))!;
    }

    List<byte[]> EncodeHere(byte[] pcm, int n)
    {
        lock (_lock)
        {
            if (_done) return new();
            var s = MF.Sample(pcm, _frames * 10_000_000L / StageMixer.Rate, n * 10_000_000L / StageMixer.Rate);
            _frames += n;
            try { return _run.Push(s).Select(x => x.Data).ToList(); }
            finally { Marshal.ReleaseComObject(s); }
        }
    }

    public void Dispose() => MF.Shared<object>(() =>
    {
        lock (_lock)
        {
            if (_done) return null;
            _done = true;
            _run.Dispose();
        }
        return null;
    });
}
