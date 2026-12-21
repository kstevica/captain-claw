// Media Foundation, as little of it as going live needs: Windows' own H.264 and AAC encoders (the Mac uses
// VideoToolbox and AVAudioConverter). Each interface lists its methods in their COM order; the ones never called
// here are placeholders that keep that order.

using System.Runtime.InteropServices;

namespace Captain.Windows.Stream;

[ComImport, Guid("2cd2d921-c447-44a7-a13c-4adabfc247e3"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMFAttributes
{
    void GetItem(); void GetItemType(); void CompareItem(); void Compare();
    [PreserveSig] int GetUINT32(in Guid key, out uint value);
    [PreserveSig] int GetUINT64(in Guid key, out ulong value);
    void GetDouble(); void GetGUID(); void GetStringLength(); void GetString(); void GetAllocatedString();
    [PreserveSig] int GetBlobSize(in Guid key, out uint size);
    [PreserveSig] int GetBlob(in Guid key, [Out] byte[] buf, uint size, out uint got);
    void GetAllocatedBlob(); void GetUnknown(); void SetItem(); void DeleteItem(); void DeleteAllItems();
    void SetUINT32(in Guid key, uint value);
    void SetUINT64(in Guid key, ulong value);
    void SetDouble();
    void SetGUID(in Guid key, in Guid value);
    void SetString(); void SetBlob(); void SetUnknown(); void LockStore(); void UnlockStore(); void GetCount(); void GetItemByIndex(); void CopyAllItems();
}

[ComImport, Guid("44ae0fa8-ea31-4109-8d2e-4cae4997c555"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMFMediaType
{
    // IMFAttributes
    void GetItem(); void GetItemType(); void CompareItem(); void Compare();
    [PreserveSig] int GetUINT32(in Guid key, out uint value);
    [PreserveSig] int GetUINT64(in Guid key, out ulong value);
    void GetDouble(); void GetGUID(); void GetStringLength(); void GetString(); void GetAllocatedString();
    [PreserveSig] int GetBlobSize(in Guid key, out uint size);
    [PreserveSig] int GetBlob(in Guid key, [Out] byte[] buf, uint size, out uint got);
    void GetAllocatedBlob(); void GetUnknown(); void SetItem(); void DeleteItem(); void DeleteAllItems();
    void SetUINT32(in Guid key, uint value);
    void SetUINT64(in Guid key, ulong value);
    void SetDouble();
    void SetGUID(in Guid key, in Guid value);
    void SetString(); void SetBlob(); void SetUnknown(); void LockStore(); void UnlockStore(); void GetCount(); void GetItemByIndex(); void CopyAllItems();
    // IMFMediaType
    void GetMajorType(); void IsCompressedFormat(); void IsEqual(); void GetRepresentation(); void FreeRepresentation();
}

[ComImport, Guid("c40a00f2-b93a-4d80-ae8c-5a1c634f58e4"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMFSample
{
    // IMFAttributes
    void GetItem(); void GetItemType(); void CompareItem(); void Compare();
    [PreserveSig] int GetUINT32(in Guid key, out uint value);
    [PreserveSig] int GetUINT64(in Guid key, out ulong value);
    void GetDouble(); void GetGUID(); void GetStringLength(); void GetString(); void GetAllocatedString();
    void GetBlobSize(); void GetBlob(); void GetAllocatedBlob(); void GetUnknown(); void SetItem(); void DeleteItem(); void DeleteAllItems();
    void SetUINT32(in Guid key, uint value);
    void SetUINT64(in Guid key, ulong value);
    void SetDouble(); void SetGUID(); void SetString(); void SetBlob(); void SetUnknown(); void LockStore(); void UnlockStore(); void GetCount(); void GetItemByIndex(); void CopyAllItems();
    // IMFSample
    void GetSampleFlags(); void SetSampleFlags();
    [PreserveSig] int GetSampleTime(out long time);
    void SetSampleTime(long time);
    void GetSampleDuration();
    void SetSampleDuration(long duration);
    void GetBufferCount(); void GetBufferByIndex();
    void ConvertToContiguousBuffer(out IMFMediaBuffer buffer);
    void AddBuffer(IMFMediaBuffer buffer);
    void RemoveBufferByIndex(); void RemoveAllBuffers();
    void GetTotalLength(out uint length);
    void CopyToBuffer();
}

[ComImport, Guid("045FA593-8799-42b8-BC8D-8968C6453507"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMFMediaBuffer
{
    void Lock(out IntPtr data, out uint max, out uint current);
    void Unlock();
    void GetCurrentLength(out uint length);
    void SetCurrentLength(uint length);
    void GetMaxLength(out uint length);
}

[StructLayout(LayoutKind.Sequential)]
public struct MftOutputStreamInfo
{
    public uint Flags, Size, Alignment;
}

[StructLayout(LayoutKind.Sequential)]
public struct MftOutputDataBuffer
{
    public uint StreamId;
    public IntPtr Sample;
    public uint Status;
    public IntPtr Events;
}

[ComImport, Guid("bf94c121-5b05-4e6f-8000-ba598961414d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMFTransform
{
    void GetStreamLimits(); void GetStreamCount(); void GetStreamIDs(); void GetInputStreamInfo();
    void GetOutputStreamInfo(uint stream, out MftOutputStreamInfo info);
    void GetAttributes(); void GetInputStreamAttributes(); void GetOutputStreamAttributes(); void DeleteInputStream(); void AddInputStreams();
    [PreserveSig] int GetInputAvailableType(uint stream, uint index, out IMFMediaType type);
    [PreserveSig] int GetOutputAvailableType(uint stream, uint index, out IMFMediaType type);
    [PreserveSig] int SetInputType(uint stream, IMFMediaType type, uint flags);
    [PreserveSig] int SetOutputType(uint stream, IMFMediaType type, uint flags);
    void GetInputCurrentType();
    [PreserveSig] int GetOutputCurrentType(uint stream, out IMFMediaType type);
    void GetInputStatus(); void GetOutputStatus(); void SetOutputBounds(); void ProcessEvent();
    [PreserveSig] int ProcessMessage(uint message, IntPtr param);
    [PreserveSig] int ProcessInput(uint stream, IMFSample sample, uint flags);
    [PreserveSig] int ProcessOutput(uint flags, uint count, [In, Out, MarshalAs(UnmanagedType.LPArray, SizeParamIndex = 1)] MftOutputDataBuffer[] buffers, out uint status);
}

[ComImport, Guid("901db4c7-31ce-41a2-85dc-8fa0bf41b8da"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ICodecAPI
{
    void IsSupported(); void IsModifiable(); void GetParameterRange(); void GetParameterValues(); void GetDefaultValue(); void GetValue();
    [PreserveSig] int SetValue(in Guid api, [MarshalAs(UnmanagedType.Struct)] ref object value);
}

public static class MF
{
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFStartup(uint version, uint flags);
    [DllImport("mfplat.dll", ExactSpelling = true)] public static extern int MFCreateMediaType(out IMFMediaType type);
    [DllImport("mfplat.dll", ExactSpelling = true)] public static extern int MFCreateSample(out IMFSample sample);
    [DllImport("mfplat.dll", ExactSpelling = true)] public static extern int MFCreateMemoryBuffer(uint size, out IMFMediaBuffer buffer);

    static readonly object Lock = new();
    static bool _started;

    /// Media Foundation is started once for the app's life (MFStartup counts its callers; nothing here stops it).
    public static void Start()
    {
        lock (Lock)
        {
            if (_started) return;
            Marshal.ThrowExceptionForHR(MFStartup(0x00020070, 0));
            _started = true;
        }
    }

    // Attributes.
    public static readonly Guid MajorType = new("48eba18e-f8c9-4687-bf11-0a74c9f96a8f");
    public static readonly Guid Subtype = new("f7e34c9a-42e8-4714-b74b-cb29d72c35e5");
    public static readonly Guid AvgBitrate = new("20332624-fb0d-4d9e-bd0d-cbf6786c102e");
    public static readonly Guid FrameSize = new("1652c33d-d6b2-4012-b834-72030849a37d");
    public static readonly Guid FrameRate = new("c459a2e8-3d2c-4e44-b132-fee5156c7bb0");
    public static readonly Guid PixelAspect = new("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6");
    public static readonly Guid Interlace = new("e2724bb8-e676-4806-b4b2-a8d6efb44ccd");
    public static readonly Guid Mpeg2Profile = new("ad76a80b-2d5c-4e0b-b375-64e520137036");
    public static readonly Guid SequenceHeader = new("3c036de7-3ad0-4c9e-9216-ee6d6ac21cb3");
    public static readonly Guid YuvMatrix = new("3e23d450-2c75-4d25-a00e-b91670d12327");
    public static readonly Guid Primaries = new("dbfbe4d7-0740-4ee0-8192-850ab0e21935");
    public static readonly Guid Transfer = new("5fb0fce9-be5c-4935-a811-ec838f8eed93");
    public static readonly Guid NominalRange = new("c21b8ee5-b956-4071-8daf-325edf5cab11");
    public static readonly Guid AudioChannels = new("37e48bf5-645e-4c5b-89de-ada9e29b696a");
    public static readonly Guid AudioRate = new("5faeeae7-0290-4c31-9e8a-c534f68d9dba");
    public static readonly Guid AudioBits = new("f2deb57f-40fa-4764-aa33-ed4f2d1ff669");
    public static readonly Guid AudioBlockAlign = new("322de230-9eeb-43bd-ab7a-ff412251541d");
    public static readonly Guid AudioAvgBytes = new("1aab75c8-cfef-451c-ab95-ac034b8e1731");
    public static readonly Guid AacPayload = new("bfbabe79-7434-4d1c-94f0-72a3b9e17188");
    public static readonly Guid AacProfile = new("7632f0e6-9538-4d61-acda-ea29c8c14456");
    public static readonly Guid CleanPoint = new("9cdf01d8-a0f0-43ba-b077-eaa06cbd728a");

    // Types.
    public static readonly Guid Video = new("73646976-0000-0010-8000-00AA00389B71");
    public static readonly Guid Audio = new("73647561-0000-0010-8000-00AA00389B71");
    public static readonly Guid H264 = new("34363248-0000-0010-8000-00AA00389B71");
    public static readonly Guid NV12 = new("3231564E-0000-0010-8000-00AA00389B71");
    public static readonly Guid Pcm = new("00000001-0000-0010-8000-00AA00389B71");
    public static readonly Guid Aac = new("00001610-0000-0010-8000-00AA00389B71");

    // Encoders: Windows' own, in software, the same on every PC.
    public static readonly Guid H264EncoderClsid = new("6ca50344-051a-4ded-9779-a43305165e35");
    public static readonly Guid AacEncoderClsid = new("93AF0C51-2275-45d2-A35B-F2BA21CAED00");

    // Codec settings.
    public static readonly Guid RateControlMode = new("1c0608e9-370c-4710-8a58-cb6181c42423");
    public static readonly Guid MeanBitRate = new("f7222374-2144-4815-b550-a37f8e12ee52");
    public static readonly Guid GopSize = new("95f31b26-95a4-41aa-9303-246a7fc6eef1");
    public static readonly Guid BPictures = new("8d390aac-dc5c-4200-b57f-814d04babab2");
    public static readonly Guid LowLatency = new("9c27891a-ed7a-40e1-88e8-b22727a024ee");
    public static readonly Guid ForceKeyFrame = new("398c1b98-8353-475a-9ef2-8f265d260345");
    public static readonly Guid QualityVsSpeed = new("98332df8-03cd-476b-89fa-3f9e442dec9f");

    public const int NeedMoreInput = unchecked((int)0xC00D6D72);
    public const int StreamChange = unchecked((int)0xC00D6D61);
    public const uint ProvidesSamples = 0x100;
    public const uint CanProvideSamples = 0x200;

    public const uint BeginStreaming = 0x10000000, StartOfStream = 0x10000003, EndOfStream = 0x10000002, Drain = 0x00000001, Flush = 0;

    public static ulong Pair(uint hi, uint lo) => (ulong)hi << 32 | lo;

    public static IMFSample Sample(ReadOnlySpan<byte> data, long time100ns, long duration100ns)
    {
        Marshal.ThrowExceptionForHR(MFCreateSample(out var s));
        Marshal.ThrowExceptionForHR(MFCreateMemoryBuffer((uint)data.Length, out var b));
        b.Lock(out var p, out _, out _);
        try
        {
            unsafe { data.CopyTo(new Span<byte>((void*)p, data.Length)); }
        }
        finally { b.Unlock(); }
        b.SetCurrentLength((uint)data.Length);
        s.AddBuffer(b);
        Marshal.ReleaseComObject(b);
        s.SetSampleTime(time100ns);
        s.SetSampleDuration(duration100ns);
        return s;
    }

    public static IMFSample EmptySample(uint size)
    {
        Marshal.ThrowExceptionForHR(MFCreateSample(out var s));
        Marshal.ThrowExceptionForHR(MFCreateMemoryBuffer(Math.Max(1, size), out var b));
        s.AddBuffer(b);
        Marshal.ReleaseComObject(b);
        return s;
    }

    public static byte[] Bytes(IMFSample s)
    {
        s.ConvertToContiguousBuffer(out var b);
        try
        {
            b.Lock(out var p, out _, out var n);
            try
            {
                var o = new byte[n];
                Marshal.Copy(p, o, 0, (int)n);
                return o;
            }
            finally { b.Unlock(); }
        }
        finally { Marshal.ReleaseComObject(b); }
    }

    /// *make* run on a thread of the shared apartment: an encoder made there may be used from any such thread (the
    /// stream's clock), where one made on a window's thread would have to be reached through that thread.
    public static T? Shared<T>(Func<T?> make) where T : class =>
        Thread.CurrentThread.GetApartmentState() == ApartmentState.MTA ? make() : Task.Run(make).GetAwaiter().GetResult();

    public static T Create<T>(Guid clsid) where T : class
    {
        var t = Type.GetTypeFromCLSID(clsid, true)!;
        return (T)Activator.CreateInstance(t)!;
    }

    /// One codec setting; false when the encoder doesn't take it.
    public static bool Set(ICodecAPI api, Guid what, uint value)
    {
        object v = value;
        return api.SetValue(what, ref v) >= 0;
    }

    public static bool Set(ICodecAPI api, Guid what, bool value)
    {
        // VARIANT_BOOL: a VT_BOOL VARIANT, which is what a bool marshals as.
        object v = value;
        return api.SetValue(what, ref v) >= 0;
    }
}

/// Runs one encoder through its steps: a picture or a packet in, whatever is ready out.
public sealed class MftRunner : IDisposable
{
    readonly IMFTransform _t;
    readonly bool _provides;
    readonly uint _size;
    bool _disposed;

    public MftRunner(IMFTransform t)
    {
        _t = t;
        t.GetOutputStreamInfo(0, out var info);
        _provides = (info.Flags & (MF.ProvidesSamples | MF.CanProvideSamples)) != 0;
        _size = Math.Max(info.Size, 1u << 20);
        Check(t.ProcessMessage(MF.BeginStreaming, IntPtr.Zero));
        Check(t.ProcessMessage(MF.StartOfStream, IntPtr.Zero));
    }

    public IMFTransform Transform => _t;

    static void Check(int hr)
    {
        if (hr < 0) Marshal.ThrowExceptionForHR(hr);
    }

    /// *sample* in, and every output that is ready (with its time and whether it is a clean point).
    public List<(byte[] Data, long Time, bool Clean)> Push(IMFSample sample)
    {
        var o = new List<(byte[], long, bool)>();
        var hr = _t.ProcessInput(0, sample, 0);
        if (hr == unchecked((int)0xC00D36B5))      // MF_E_NOTACCEPTING: take what is ready first, then again
        {
            Pull(o);
            hr = _t.ProcessInput(0, sample, 0);
        }
        Check(hr);
        Pull(o);
        return o;
    }

    /// What is still inside, at the end.
    public List<(byte[] Data, long Time, bool Clean)> Drain()
    {
        var o = new List<(byte[], long, bool)>();
        if (_t.ProcessMessage(MF.Drain, IntPtr.Zero) >= 0) Pull(o);
        return o;
    }

    void Pull(List<(byte[], long, bool)> o)
    {
        for (var guard = 0; guard < 64; guard++)
        {
            IMFSample? mine = _provides ? null : MF.EmptySample(_size);
            var buf = new MftOutputDataBuffer[1];
            buf[0].StreamId = 0;
            buf[0].Sample = mine == null ? IntPtr.Zero : Marshal.GetComInterfaceForObject(mine, typeof(IMFSample));
            try
            {
                var hr = _t.ProcessOutput(0, 1, buf, out _);
                if (hr == MF.NeedMoreInput) return;
                if (hr == MF.StreamChange)
                {
                    // The encoder asks for its output type again (it settles some of it after the first input).
                    if (_t.GetOutputAvailableType(0, 0, out var t) >= 0)
                    {
                        _t.SetOutputType(0, t, 0);
                        Marshal.ReleaseComObject(t);
                    }
                    continue;
                }
                Check(hr);
                var outPtr = buf[0].Sample;
                if (outPtr == IntPtr.Zero) return;
                var s = mine ?? (IMFSample)Marshal.GetObjectForIUnknown(outPtr);
                try
                {
                    var data = MF.Bytes(s);
                    s.GetSampleTime(out var time);
                    var clean = s.GetUINT32(MF.CleanPoint, out var c) >= 0 && c != 0;
                    if (data.Length > 0) o.Add((data, time, clean));
                }
                finally
                {
                    if (mine == null) Marshal.ReleaseComObject(s);
                }
            }
            finally
            {
                if (buf[0].Events != IntPtr.Zero) Marshal.Release(buf[0].Events);
                if (mine != null)
                {
                    if (buf[0].Sample != IntPtr.Zero) Marshal.Release(buf[0].Sample);
                    Marshal.ReleaseComObject(mine);
                }
                else if (buf[0].Sample != IntPtr.Zero) Marshal.Release(buf[0].Sample);
            }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _t.ProcessMessage(MF.EndOfStream, IntPtr.Zero); } catch { }
        try { Marshal.ReleaseComObject(_t); } catch { }
    }
}
