using System.Net;
using System.Net.Sockets;
using Captain.Core.Stream;

namespace Captain.Core.Tests;

/// The stream against a small stand-in service on this PC: what it is told, in what order, and what is said back.
public class RtmpConnectionTests
{
    const string Key = "live_made_up_key_123";

    sealed class Service : IDisposable
    {
        readonly TcpListener _listen = new(IPAddress.Loopback, 0);
        public readonly List<RtmpMessage> Heard = new();
        public readonly ManualResetEventSlim GotMedia = new();
        public readonly ManualResetEventSlim GotUnpublish = new();
        public int Port => ((IPEndPoint)_listen.LocalEndpoint).Port;
        readonly bool _refuse;

        public Service(bool refuse = false)
        {
            _refuse = refuse;
            _listen.Start();
            new Thread(Run) { IsBackground = true }.Start();
        }

        void Run()
        {
            try
            {
                using var c = _listen.AcceptTcpClient();
                var s = c.GetStream();
                Exactly(s, 1 + Rtmp.HandshakeSize);
                var s1 = new byte[1 + 2 * Rtmp.HandshakeSize];
                s1[0] = 3;
                s.Write(s1);
                Exactly(s, Rtmp.HandshakeSize);
                var reader = new Rtmp.Reader();
                var buf = new byte[1 << 16];
                while (true)
                {
                    var n = s.Read(buf);
                    if (n <= 0) return;
                    foreach (var m in reader.Feed(buf.AsSpan(0, n)))
                    {
                        lock (Heard) Heard.Add(m);
                        Answer(s, m);
                    }
                }
            }
            catch { }
        }

        void Answer(NetworkStream s, RtmpMessage m)
        {
            if (m.Type is 8 or 9) GotMedia.Set();
            if (m.Type != 20) return;
            var v = Amf.Decode(m.Body);
            var name = v[0].AsString;
            var tx = v[1].AsNumber ?? 0;
            if (name == "connect") Send(s, "_result", 1, Amf.Null, Amf.Object(("code", Amf.String("NetConnection.Connect.Success"))));
            if (name == "createStream") Send(s, "_result", 4, Amf.Null, Amf.Number(1));
            if (name == "publish")
                Send(s, "onStatus", 0, Amf.Null, _refuse
                    ? Amf.Object(("level", Amf.String("error")), ("code", Amf.String("NetStream.Publish.BadName")), ("description", Amf.String($"{v[3].AsString} is not a key here")))
                    : Amf.Object(("level", Amf.String("status")), ("code", Amf.String("NetStream.Publish.Start"))));
            if (name == "FCUnpublish") GotUnpublish.Set();
            _ = tx;
        }

        static void Send(NetworkStream s, string name, double tx, params Amf[] rest)
        {
            var body = new List<byte>(Amf.String(name).Encoded());
            body.AddRange(Amf.Number(tx).Encoded());
            foreach (var a in rest) body.AddRange(a.Encoded());
            s.Write(Rtmp.Chunks(3, 20, 0, 0, body.ToArray(), 128));
        }

        static void Exactly(NetworkStream s, int n)
        {
            var b = new byte[n];
            var got = 0;
            while (got < n)
            {
                var k = s.Read(b, got, n - got);
                if (k <= 0) throw new IOException("closed");
                got += k;
            }
        }

        public List<string> Commands()
        {
            lock (Heard) return Heard.Where(m => m.Type == 20).Select(m => Amf.Decode(m.Body)[0].AsString ?? "").ToList();
        }

        public void Dispose() => _listen.Stop();
    }

    [Fact]
    public void Goes_live_and_sends_pictures_and_sound_on_the_stream_it_was_given()
    {
        using var svc = new Service();
        var target = StreamTarget.Parse($"rtmp://127.0.0.1:{svc.Port}/live", Key)!;
        using var live = new ManualResetEventSlim();
        string? ended = null;
        var c = new RtmpConnection(target);
        c.Live += () => live.Set();
        c.Ended += w => ended = w;
        c.Start();
        Assert.True(live.Wait(5000), ended ?? "not live");
        c.Meta(Flv.Meta(1280, 720, 30, 2500, 160));
        c.Video(Flv.Video(new byte[] { 0, 0, 0, 2, 0x65, 0x88 }, true), 0);
        c.Audio(Flv.Audio(new byte[] { 1, 2, 3 }), 21);
        Assert.True(svc.GotMedia.Wait(5000));
        c.Close();
        Assert.True(svc.GotUnpublish.Wait(5000));
        Assert.Equal(new[] { "connect", "releaseStream", "FCPublish", "createStream", "publish", "FCUnpublish", "deleteStream" },
            svc.Commands().Where(x => x.Length > 0).Take(7));
        List<RtmpMessage> heard;
        lock (svc.Heard) heard = svc.Heard.ToList();
        Assert.Contains(heard, m => m.Type == 9 && m.Stream == 1 && m.Body[0] == 0x17);
        Assert.Contains(heard, m => m.Type == 8 && m.Stream == 1 && m.Time == 21);
        Assert.Contains(heard, m => m.Type == 18 && m.Stream == 1);
        Assert.True(c.Sent > 2 * Rtmp.HandshakeSize);
        Assert.Null(ended);
    }

    [Fact]
    public void A_refusal_is_said_without_the_key()
    {
        using var svc = new Service(refuse: true);
        var c = new RtmpConnection(StreamTarget.Parse($"rtmp://localhost:{svc.Port}/live", Key)!);
        using var done = new ManualResetEventSlim();
        string? ended = null;
        var live = false;
        c.Live += () => live = true;
        c.Ended += w => { ended = w; done.Set(); };
        c.Start();
        Assert.True(done.Wait(5000));
        Assert.False(live);
        Assert.Contains("refused the stream", ended);
        Assert.DoesNotContain(Key, ended);
        Assert.Contains("(the stream key)", ended);
    }

    [Fact]
    public void Nobody_answering_is_said()
    {
        var free = new TcpListener(IPAddress.Loopback, 0);
        free.Start();
        var port = ((IPEndPoint)free.LocalEndpoint).Port;
        free.Stop();
        var c = new RtmpConnection(StreamTarget.Parse($"rtmp://127.0.0.1:{port}/live", Key)!);
        using var done = new ManualResetEventSlim();
        string? ended = null;
        c.Ended += w => { ended = w; done.Set(); };
        c.Start();
        Assert.True(done.Wait(15000));
        Assert.StartsWith("Couldn't reach 127.0.0.1", ended);
        Assert.DoesNotContain(Key, ended);
    }
}
