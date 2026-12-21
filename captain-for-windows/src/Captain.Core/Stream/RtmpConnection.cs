// One stream to a service, as the Mac's RTMPConnection (Rtmp.swift) holds it: the handshake, connect, releaseStream,
// FCPublish, createStream and publish; acknowledgements and pings answered; then pictures and sound until it ends.
//
// A thread reads what the service says and another writes what goes out, so a slow line never stops the one making
// the pictures: what waits to be written shows in Pending, and the pipe drops pictures while that is too much. The
// stream key goes out in releaseStream, FCPublish and publish only: whatever is said about the stream (End) never
// has it in it. A self-signed certificate is taken only for a server on this PC, and only when asked (the checks).

using System.Collections.Concurrent;
using System.Net.Security;
using System.Net.Sockets;
using System.Security.Cryptography;

namespace Captain.Core.Stream;

public sealed class RtmpConnection : IDisposable
{
    /// The service took the stream: pictures and sound may follow.
    public event Action? Live;
    /// It is over, and why, in words (never with the key in them).
    public event Action<string>? Ended;

    readonly StreamTarget _target;
    readonly bool _trustLocal;
    readonly object _lock = new();
    readonly BlockingCollection<byte[]> _out = new();
    readonly Rtmp.Reader _reader = new();
    readonly CancellationTokenSource _stop = new();
    TcpClient? _tcp;
    System.IO.Stream? _io;
    bool _live, _ended, _closing;
    uint _streamId;
    long _ackWindow, _got, _acked, _pending, _sent;

    public RtmpConnection(StreamTarget target, bool trustLocal = false)
    {
        _target = target;
        _trustLocal = trustLocal && target.Local;
    }

    /// Bytes handed to the line that haven't left yet: a line that is too slow shows here.
    public long Pending => Interlocked.Read(ref _pending);
    /// Bytes that left.
    public long Sent => Interlocked.Read(ref _sent);
    public bool IsLive { get { lock (_lock) return _live; } }
    public bool IsEnded { get { lock (_lock) return _ended; } }

    /// How long the service has to take the stream.
    public static TimeSpan WaitForLive = TimeSpan.FromSeconds(20);

    public void Start()
    {
        new Thread(Run) { IsBackground = true, Name = "captain rtmp read" }.Start();
    }

    /// Ends the stream the way a person's app does (FCUnpublish, deleteStream), after what was written goes out.
    public void Close()
    {
        lock (_lock)
        {
            if (_ended || _closing) return;
            _closing = true;
            if (_live)
            {
                Command("FCUnpublish", 6, Amf.Null, Amf.String(_target.Key));
                Command("deleteStream", 7, Amf.Null, Amf.Number(_streamId));
            }
            _live = false;
        }
        _out.CompleteAdding();
        // The writer ends the connection once the queue is empty; should the line be stuck, it ends anyway.
        Task.Delay(2000).ContinueWith(_ => Shut());
    }

    public void Dispose() => Close();

    /// One picture or the H.264 parameter sets (FLV video bodies), at *ms* into the stream.
    public void Video(byte[] body, uint ms) => Media(6, 9, ms, body);
    public void Audio(byte[] body, uint ms) => Media(4, 8, ms, body);
    public void Meta(byte[] body) => Media(5, 18, 0, body);

    void Media(byte csid, byte type, uint ms, byte[] body)
    {
        lock (_lock)
        {
            if (!_live || _ended || _closing) return;
            Put(csid, type, _streamId, ms, body);
        }
    }

    // ── the line ──

    void Run()
    {
        try
        {
            var tcp = new TcpClient { NoDelay = true };
            lock (_lock) _tcp = tcp;
            using (var cts = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token))
            {
                cts.CancelAfter(TimeSpan.FromSeconds(10));
                try { tcp.ConnectAsync(_target.Host.Trim('[', ']'), _target.Port, cts.Token).AsTask().GetAwaiter().GetResult(); }
                catch (OperationCanceledException) when (!_stop.IsCancellationRequested) { throw new IOException("nobody answered in 10 seconds"); }
            }
            System.IO.Stream io = tcp.GetStream();
            if (_target.Tls)
            {
                var ssl = new SslStream(io, false, (_, _, _, errors) => errors == SslPolicyErrors.None || _trustLocal);
                ssl.AuthenticateAsClient(_target.Host.Trim('[', ']'));
                io = ssl;
            }
            lock (_lock)
            {
                if (_ended) return;
                _io = io;
            }
            new Thread(Write) { IsBackground = true, Name = "captain rtmp write" }.Start();
            Task.Delay(WaitForLive, _stop.Token).ContinueWith(t =>
            {
                if (!t.IsCanceled && !IsLive && !IsEnded) End($"{_target.Host} didn't take the stream in time.");
            });
            var c1 = new byte[1 + Rtmp.HandshakeSize];
            c1[0] = 3;
            RandomNumberGenerator.Fill(c1.AsSpan(9));
            Raw(c1);
            Read(io);
        }
        catch (Exception e)
        {
            var why = e is System.Security.Authentication.AuthenticationException ? $"{_target.Host}'s certificate isn't one Windows trusts" : Says(e);
            End(IsLive || _io != null ? $"The stream stopped: {why}" : $"Couldn't reach {_target.Host}: {why}");
        }
    }

    static string Says(Exception e)
    {
        var x = e;
        while (x.InnerException != null && x is IOException or AggregateException) x = x.InnerException;
        return x.Message.TrimEnd('.');
    }

    void Read(System.IO.Stream io)
    {
        var buf = new byte[64 << 10];
        var hello = new List<byte>();
        bool answered = false, shook = false;
        while (true)
        {
            var n = io.Read(buf, 0, buf.Length);
            if (n <= 0)
            {
                if (_closing) Shut();
                else End($"{_target.Host} closed the stream.");
                return;
            }
            if (IsEnded) return;
            var data = buf.AsSpan(0, n);
            if (!shook)
            {
                hello.AddRange(data.ToArray());
                if (!answered)
                {
                    if (hello.Count < 1 + Rtmp.HandshakeSize) continue;
                    if (hello[0] != 3)
                    {
                        End($"{_target.Host} doesn't answer as a streaming service does.");
                        return;
                    }
                    Raw(hello.GetRange(1, Rtmp.HandshakeSize).ToArray());      // its own bytes back: C2
                    answered = true;
                }
                var need = 1 + 2 * Rtmp.HandshakeSize;
                if (hello.Count < need) continue;
                data = hello.Skip(need).ToArray();
                hello.Clear();
                shook = true;
                lock (_lock)
                {
                    Raw(Rtmp.SetChunkSize(Rtmp.ChunkSize));
                    Command("connect", 1, Amf.Object(
                        ("app", Amf.String(_target.App)), ("type", Amf.String("nonprivate")),
                        ("flashVer", Amf.String("FMLE/3.0 (compatible; Captain for Windows)")), ("tcUrl", Amf.String(_target.Address))));
                }
            }
            _got += data.Length;
            foreach (var m in _reader.Feed(data)) Heard(m);
            if (_reader.Broken)
            {
                End($"{_target.Host} sent something that isn't a stream's answer.");
                return;
            }
            if (_ackWindow > 0 && _got - _acked >= _ackWindow)
            {
                _acked = _got;
                lock (_lock) Put(2, 3, 0, 0, Be32((uint)_got));
            }
        }
    }

    void Heard(RtmpMessage m)
    {
        var b = m.Body;
        switch (m.Type)
        {
            case 4:                                     // a ping is answered with what it carried
                if (b.Length >= 6 && b[0] == 0 && b[1] == 6)
                    lock (_lock) Put(2, 4, 0, 0, new byte[] { 0, 7, b[2], b[3], b[4], b[5] });
                return;
            case 5:
                if (b.Length >= 4) _ackWindow = (long)b[0] << 24 | (long)b[1] << 16 | (long)b[2] << 8 | b[3];
                return;
            case 20 or 17:
                break;
            default:
                return;
        }
        var v = Amf.Decode(m.Type == 17 && b.Length > 0 ? b.AsSpan(1) : b);
        if (v.Count == 0 || v[0].AsString is not { } name) return;
        var tx = v.Count > 1 ? v[1].AsNumber ?? 0 : 0;
        var info = v.Count > 3 ? v[3].AsNamed : null;
        string Said() =>
            (info != null && info.TryGetValue("description", out var d) ? d.AsString : null)
            ?? (info != null && info.TryGetValue("code", out var c) ? c.AsString : null) ?? "no reason given";
        switch (name)
        {
            case "_result" when tx == 1:
                lock (_lock)
                {
                    Command("releaseStream", 2, Amf.Null, Amf.String(_target.Key));
                    Command("FCPublish", 3, Amf.Null, Amf.String(_target.Key));
                    Command("createStream", 4, Amf.Null);
                }
                break;
            case "_result" when tx == 4:
                lock (_lock)
                {
                    _streamId = (uint)(v.Count > 3 ? v[3].AsNumber ?? 1 : 1);
                    Put(4, 20, _streamId, 0, Body("publish", 5, Amf.Null, Amf.String(_target.Key), Amf.String("live")));
                }
                break;
            case "_error" when tx is 1 or 4 or 5:
                End($"{_target.Host} refused the stream: {Said()}");
                break;
            case "onStatus":
                var code = info != null && info.TryGetValue("code", out var cc) ? cc.AsString ?? "" : "";
                var level = info != null && info.TryGetValue("level", out var lv) ? lv.AsString ?? "" : "";
                if (code == "NetStream.Publish.Start")
                {
                    lock (_lock)
                    {
                        if (_live || _ended || _closing) return;
                        _live = true;
                    }
                    Live?.Invoke();
                }
                else if (level == "error" || new[] { "BadName", "Failed", "Rejected", "Denied", "Unpublish" }.Any(code.Contains))
                    End($"{_target.Host} refused the stream: {Said()}");
                break;
            case "close":
                End($"{_target.Host} closed the stream.");
                break;
        }
    }

    void Write()
    {
        System.IO.Stream? io;
        lock (_lock) io = _io;
        if (io == null) return;
        try
        {
            foreach (var bytes in _out.GetConsumingEnumerable())
            {
                io.Write(bytes);
                io.Flush();
                Interlocked.Add(ref _pending, -bytes.Length);
                Interlocked.Add(ref _sent, bytes.Length);
            }
            Shut();
        }
        catch (Exception e)
        {
            if (!IsEnded && !_closing) End($"The stream stopped: {Says(e)}");
        }
    }

    // ── writing (under _lock) ──

    void Raw(byte[] bytes)
    {
        if (_ended || _out.IsAddingCompleted) return;
        Interlocked.Add(ref _pending, bytes.Length);
        try { _out.Add(bytes); }
        catch (InvalidOperationException) { Interlocked.Add(ref _pending, -bytes.Length); }
    }

    void Put(byte csid, byte type, uint stream, uint time, byte[] body) =>
        Raw(Rtmp.Chunks(csid, type, stream, time, body, Rtmp.ChunkSize));

    void Command(string name, double tx, params Amf[] rest) => Put(3, 20, 0, 0, Body(name, tx, rest));

    static byte[] Body(string name, double tx, params Amf[] rest)
    {
        var o = new List<byte>(Amf.String(name).Encoded());
        o.AddRange(Amf.Number(tx).Encoded());
        foreach (var a in rest) o.AddRange(a.Encoded());
        return o.ToArray();
    }

    static byte[] Be32(uint n) => new[] { (byte)(n >> 24), (byte)(n >> 16), (byte)(n >> 8), (byte)n };

    // ── the end ──

    void End(string why)
    {
        lock (_lock)
        {
            if (_ended) return;
            _ended = true;
            _live = false;
        }
        Shut();
        if (_target.Key.Length > 0) why = why.Replace(_target.Key, "(the stream key)");
        Ended?.Invoke(why);
    }

    /// The line is closed (once): whatever waits to be written is dropped.
    void Shut()
    {
        lock (_lock)
        {
            _ended = true;
            _live = false;
        }
        try { _stop.Cancel(); } catch { }
        if (!_out.IsAddingCompleted) _out.CompleteAdding();
        try { _io?.Dispose(); } catch { }
        try { _tcp?.Dispose(); } catch { }
    }
}
