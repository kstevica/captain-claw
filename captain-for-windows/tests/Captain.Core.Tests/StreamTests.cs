// Going live, the parts that need no network, screen or sound card (Stream/): RTMP's values and chunks, how H.264
// and AAC are wrapped, where a stream goes, where the window and Captain's window go in the picture, the mix, and
// which window a stream shows. The cases are the Mac's RTMP.checks, Stage.checks, StageMixer.checks and
// GoLive.checks.

using System.Buffers.Binary;
using Captain.Core.Stream;

namespace Captain.Core.Tests;

public class StreamTests
{
    // ── RTMP ──

    [Fact]
    public void ACommandsValuesAreWrittenAndReadBackTheSame()
    {
        var values = new[]
        {
            Amf.String("connect"), Amf.Number(1), Amf.Object(("app", Amf.String("live")), ("n", Amf.Number(-2.5)), ("ok", Amf.Bool(true))),
            Amf.Null, Amf.List(("width", Amf.Number(1920))), Amf.Array(Amf.Number(1), Amf.String("a")),
        };
        var bytes = values.SelectMany(v => v.Encoded()).ToArray();
        Assert.Equal(values, Amf.Decode(bytes));
        // A number is eight bytes, high byte first…
        Assert.Equal(new byte[] { 0, 0x3F, 0xF0, 0, 0, 0, 0, 0, 0 }, Amf.Number(1).Encoded());
        // …and bytes that break off give what was whole.
        Assert.Equal(values.Length - 1, Amf.Decode(bytes.AsSpan(0, bytes.Length - 3)).Count);
    }

    static byte[] SizeMessage(int n)
    {
        var b = new byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(b, (uint)n);
        return Rtmp.Chunks(2, 1, 0, 0, b, 128);
    }

    [Fact]
    public void ALongMessageGoesOutInChunksAndComesBackWholeInPiecesOfAnySize()
    {
        var body = Enumerable.Range(0, 10_000).Select(i => (byte)(i % 251)).ToArray();
        var small = new byte[] { 1, 2, 3 };
        var wire = Rtmp.Chunks(6, 9, 1, 1234, body, 4096).Concat(Rtmp.Chunks(4, 8, 1, 1250, small, 4096)).ToArray();
        var r = new Rtmp.Reader();
        var got = r.Feed(SizeMessage(4096));
        for (var at = 0; at < wire.Length; at += 777) got.AddRange(r.Feed(wire.AsSpan(at, Math.Min(777, wire.Length - at))));
        Assert.Equal(3, got.Count);
        Assert.Equal(new RtmpMessage { Type = 9, Stream = 1, Time = 1234, Body = body }, got[1]);
        Assert.Equal(small, got[2].Body);
        Assert.Equal(4096, r.ChunkSize);
        // Chunks are as large as was said.
        Assert.Equal(body.Length + 12 + 2 + small.Length + 12, wire.Length);
        Assert.Equal(Rtmp.SetChunkSize(4096), SizeMessage(4096));
    }

    [Fact]
    public void AStreamLongerThanFourAndAHalfHoursKeepsItsTime()
    {
        var body = Enumerable.Range(0, 10_000).Select(i => (byte)(i % 251)).ToArray();
        var late = Rtmp.Chunks(6, 9, 1, 0x0123_4567, body, 4096);
        var r = new Rtmp.Reader();
        r.Feed(SizeMessage(4096));
        var back = r.Feed(late);
        Assert.Single(back);
        Assert.Equal(0x0123_4567u, back[0].Time);
        Assert.Equal(body, back[0].Body);
        // Past 4 h 39 min the time takes four more bytes, in every chunk of the message.
        Assert.Equal(body.Length + 12 + 4 + 2 * 5, late.Length);
    }

    [Fact]
    public void AReaderGivenNonsenseStopsReading()
    {
        var r = new Rtmp.Reader();
        // A message said to be larger than 8 MB.
        var huge = new byte[] { 0x03, 0, 0, 0, 0xFF, 0xFF, 0xFF, 20, 0, 0, 0, 0 };
        Assert.Empty(r.Feed(huge));
        Assert.True(r.Broken);
        Assert.Empty(r.Feed(new byte[] { 0x03 }));
    }

    [Fact]
    public void AacAndH264AreAnnouncedAsTheServicesTakeThem()
    {
        Assert.Equal(new byte[] { 0xAF, 0x00, 0x11, 0x90 }, Flv.AacConfig(48000, 2));
        Assert.Equal(new byte[] { 0xAF, 0x01, 9, 8 }, Flv.Audio(new byte[] { 9, 8 }));
        byte[] sps = { 0x67, 0x64, 0x00, 0x1F, 0xAC }, pps = { 0x68, 0xEE, 0x3C };
        var cfg = Flv.AvcConfig(sps, pps);
        Assert.Equal(new byte[] { 0x17, 0, 0, 0, 0, 1, 0x64, 0x00, 0x1F, 0xFF, 0xE1, 0, 5 }.Concat(sps).Concat(new byte[] { 1, 0, 3 }).Concat(pps), cfg!);
        Assert.Null(Flv.AvcConfig(new byte[] { 0x67 }, pps));
        // A picture says whether a viewer can begin with it.
        Assert.Equal(0x17, Flv.Video(new byte[] { 0, 0, 0, 1, 0x65 }, key: true)[0]);
        Assert.Equal(0x27, Flv.Video(new byte[] { 0, 0, 0, 1, 0x41 }, key: false)[0]);
        var meta = Amf.Decode(Flv.Meta(1920, 1080, 30, 6000, 160));
        Assert.Equal(3, meta.Count);
        Assert.Equal(Amf.Number(1920), meta[2].AsNamed!["width"]);
        Assert.Equal(Amf.Number(7), meta[2].AsNamed!["videocodecid"]);
        Assert.Equal("Captain for Windows", meta[2].AsNamed!["encoder"].AsString);
    }

    [Fact]
    public void WindowsH264IsCutIntoItsPartsWithTheParameterSetsApart()
    {
        // What the encoder gives: a delimiter, the parameter sets, then the picture (a key one), with three- and
        // four-byte start codes and a zero ahead of one.
        byte[] aud = { 0x09, 0xF0 }, sps = { 0x67, 0x64, 0x00, 0x1F, 0xAC }, pps = { 0x68, 0xEE, 0x3C, 0x80 }, idr = { 0x65, 0x88, 0x84, 0x21 };
        var annexB = new byte[] { 0, 0, 0, 1 }.Concat(aud).Concat(new byte[] { 0, 0, 0, 1 }).Concat(sps).Concat(new byte[] { 0, 0, 0, 1 }).Concat(pps)
            .Concat(new byte[] { 0, 0, 0, 0, 1 }).Concat(idr).ToArray();
        var units = AnnexB.Units(annexB);
        Assert.Equal(4, units.Count);
        Assert.Equal(pps, units[2]);              // the zero ahead of the next start code is no part of it
        var pic = AnnexB.Split(annexB);
        Assert.True(pic.Key);
        Assert.Equal(sps, pic.Sps);
        Assert.Equal(pps, pic.Pps);
        Assert.Equal(new byte[] { 0, 0, 0, 4 }.Concat(idr), pic.Units);
        // A picture that isn't a key one, with a three-byte start code: just its part, behind its length.
        var p = AnnexB.Split(new byte[] { 0, 0, 1, 0x41, 0x9A, 0x02 });
        Assert.False(p.Key);
        Assert.Null(p.Sps);
        Assert.Equal(new byte[] { 0, 0, 0, 3, 0x41, 0x9A, 0x02 }, p.Units);
    }

    [Fact]
    public void AnAddressAndAKeyAreTakenApart()
    {
        var a = StreamTarget.Parse("rtmps://ingest.example.com/app", "abc_123");
        Assert.Equal(new StreamTarget(true, "ingest.example.com", 443, "app", "abc_123"), a);
        Assert.Equal("rtmps://ingest.example.com/app", a!.Address);
        // A key left empty is taken from the end of the address.
        var b = StreamTarget.Parse(" rtmp://127.0.0.1:1936/live/room/secret ", "");
        Assert.Equal(new StreamTarget(false, "127.0.0.1", 1936, "live/room", "secret", true), b);
        Assert.True(b!.Local);
        Assert.Equal("rtmp://127.0.0.1:1936/live/room", b.Address);
        // What isn't a stream's address is refused.
        Assert.Null(StreamTarget.Parse("https://example.com/app", "k"));
        Assert.Null(StreamTarget.Parse("rtmp://example.com", "k"));
        Assert.Null(StreamTarget.Parse("rtmp://example.com/app", ""));
        Assert.Null(StreamTarget.Parse("rtmp://user@example.com/app", "k"));
        Assert.Null(StreamTarget.Parse("rtmp://example.com:99999/app", "k"));
        Assert.False(StreamTarget.Parse("rtmp://example.com/app", "k")!.Local);
    }

    // ── the picture ──

    [Fact]
    public void AWindowIsFittedIntoTheStreamItsShapeKept()
    {
        Assert.Equal(new Area(0, 0, 1920, 1080), Stage.Fit(2560, 1440, 1920, 1080));
        Assert.Equal(new Area(0, 300, 1920, 480), Stage.Fit(2000, 500, 1920, 1080));          // bars above and below
        Assert.Equal(new Area(690, 0, 540, 1080), Stage.Fit(800, 1600, 1920, 1080));          // bars left and right
        var small = Stage.Fit(640, 480, 1920, 1080);                                           // made larger, never stretched
        Assert.Equal(new Area(240, 0, 1440, 1080), small);
        Assert.Equal(640.0 / 480.0, (double)small.W / small.H, 3);
        Assert.Equal(new Area(0, 656, 1080, 608), Stage.Fit(1600, 900, 1080, 1920));          // upright: in the middle
        Assert.Equal(Area.None, Stage.Fit(0, 0, 1920, 1080));
    }

    [Fact]
    public void CaptainsWindowTakesItsShareInItsCorner()
    {
        var br = Stage.Overlay(920, 600, 1920, 1080, StageCorner.BottomRight, 0.3);
        Assert.Equal(new Area(1322, 682, 576, 376), br);
        var tl = Stage.Overlay(920, 600, 1920, 1080, StageCorner.TopLeft, 0.2);
        Assert.Equal((22, 22, 384), (tl.X, tl.Y, tl.W));
        var big = Stage.Overlay(300, 200, 1920, 1080, StageCorner.TopRight, 0.4);             // never drawn larger than it is
        Assert.Equal((300, 200, 1898), (big.W, big.H, big.Right));
        var tall = Stage.Overlay(920, 2400, 1920, 1080, StageCorner.BottomLeft, 0.4);         // never over half the height
        Assert.Equal((540, 1058), (tall.H, tall.Bottom));
    }

    [Fact]
    public void SizesAndCornersOutOfAnOldFileFallBackToTheUsualOnes()
    {
        Assert.Equal("1920x1080", Stage.SizeOf("640x480").Id);
        Assert.Equal("1080x1920", Stage.SizeOf("1080x1920").Id);
        Assert.Equal(StageCorner.BottomRight, StageCorner.Fix("middle"));
        Assert.Equal(StageCorner.TopLeft, StageCorner.Fix("topLeft"));
    }

    // ── the sound ──

    static float[] Tone(int frames, float level) => Enumerable.Repeat(level, frames * 2).ToArray();

    [Fact]
    public void SourcesAreHeldBackAMomentThenMixed()
    {
        var m = new StageMixer();
        m.Push(StageSource.App, Tone(2000, 0.25f));
        Assert.All(m.Pull(1024), v => Assert.Equal(0, v));                       // just begun: held back
        m.Push(StageSource.App, Tone(4000, 0.25f));
        m.Push(StageSource.Mic, Tone(6000, 0.25f));
        Assert.All(m.Pull(1024), v => Assert.Equal(0.5, v, 4));                  // added together
        m.SetGain(StageSource.Mic, 0);
        Assert.All(m.Pull(1024), v => Assert.Equal(0.25, v, 4));                 // one turned off isn't in the mix
        m.SetGain(StageSource.Mic, 1);
        m.Pull(6000);
        Assert.All(m.Pull(1024), v => Assert.Equal(0, v));                       // ran dry: silence, no old sound
        m.Push(StageSource.App, Tone(6000, 0.9f));
        m.Push(StageSource.Mic, Tone(6000, 0.9f));
        Assert.All(m.Pull(1024), v => Assert.InRange(v, 0.8f, 0.99999f));      // loud together: inside what can be played
        Assert.Equal(0.5f, StageMixer.Soft(0.5f));
        Assert.Equal(-0.8f, StageMixer.Soft(-0.8f));
        Assert.InRange(StageMixer.Soft(-3), -1f, -0.99f);
    }

    [Fact]
    public void ASourceFarBehindLetsItsOldestGoButASpokenLineWaits()
    {
        var m = new StageMixer();
        m.Push(StageSource.App, Tone(StageMixer.Rate * 3, 0.1f));
        Assert.Equal(1, m.Waiting(StageSource.App), 2);
        m.Push(StageSource.Voice, Tone(StageMixer.Rate * 30, 0.1f));
        Assert.Equal(30, m.Waiting(StageSource.Voice), 2);
        m.Clear(StageSource.Voice);
        Assert.Equal(0, m.Waiting(StageSource.Voice));
    }

    [Fact]
    public void SoundComesToStereoAt48kWhateverShapeItCameIn()
    {
        var up = Pcm.Stereo48k(new float[] { 0, 1, 0, -1 }, new float[] { 0, 1, 0, -1 }, 24_000);
        Assert.Equal(16, up.Length);
        Assert.Equal(0.5, up[2], 4);
        Assert.Equal(1, up[4], 4);
        // Captain's voice, one channel of 16-bit samples, is heard on both sides.
        Assert.Equal(new[] { 0.5f, 0.5f, -0.5f, -0.5f }, Pcm.Stereo48kFromInt16(new byte[] { 0x00, 0x40, 0x00, 0xC0 }, 48_000));
        // What Windows' audio hands over: float, two channels, as it is…
        var floats = new byte[441 * 8];
        for (var i = 0; i < 441; i++)
        {
            BitConverter.TryWriteBytes(floats.AsSpan(i * 8), 0.25f);
            BitConverter.TryWriteBytes(floats.AsSpan(i * 8 + 4), -0.5f);
        }
        var apart = Pcm.Stereo48kFromInterleaved(floats, 2, 32, true, 48_000);
        Assert.Equal((882, 0.25f, -0.5f, -0.5f), (apart.Length, apart[0], apart[1], apart[881]));
        // …and a microphone with one channel of 16-bit samples at 44.1 kHz comes out on both sides at 48 kHz.
        var mono = new byte[441 * 2];
        for (var i = 0; i < 441; i++) BinaryPrimitives.WriteInt16LittleEndian(mono.AsSpan(i * 2), 8192);
        var both = Pcm.Stereo48kFromInterleaved(mono, 1, 16, false, 44_100);
        Assert.Equal(960, both.Length);
        Assert.Equal(0.25, both[0], 3);
        Assert.Equal(0.25, both[959], 3);
        // Five channels: the first two are kept.
        var five = new byte[10 * 5 * 2];
        for (var f = 0; f < 10; f++) BinaryPrimitives.WriteInt16LittleEndian(five.AsSpan(f * 10 + 2), 16384);
        var kept = Pcm.Stereo48kFromInterleaved(five, 5, 16, false, 48_000);
        Assert.Equal((20, 0f, 0.5f), (kept.Length, kept[0], kept[1]));
        Assert.Empty(Pcm.Stereo48kFromInterleaved(five, 5, 24, false, 48_000));
        // The mix as 16-bit samples for the AAC encoder.
        Assert.Equal(new byte[] { 0xFF, 0x7F, 0x01, 0x80, 0, 0 }, Pcm.ToInt16(new[] { 1f, -1f, 0f }));
    }

    // ── which window, and the panel's line ──

    [Fact]
    public void ThePanelsLineSaysHowLongHowFastAndWhichApp()
    {
        Assert.Equal("Live 1:15 · 5.8 Mbit/s · showing Board", GoLiveRules.Words(75, 5.83, 0, "Board"));
        Assert.Equal("Live 1:02:05 · 0.4 Mbit/s · 3 pictures dropped (slow line) · no window to show", GoLiveRules.Words(3725, 0.4, 3, ""));
        Assert.Equal("Live 0:00 · 0.0 Mbit/s · 1 picture dropped (slow line) · showing X", GoLiveRules.Words(-4, 0, 1, "X"));
    }

    [Fact]
    public void AStreamShowsTheWindowAnAgentWorksAndStaysOnIt()
    {
        var game = new GoLiveRules.Target(10, new IntPtr(100), "Board");
        var notes = new GoLiveRules.Target(20, IntPtr.Zero, "Notes");
        var t0 = new DateTime(2026, 1, 1, 10, 0, 0);
        var c = new GoLiveRules.Choice();
        Assert.Null(GoLiveRules.Choose(null, null, c));                                   // nothing chosen
        Assert.Equal(notes, GoLiveRules.Choose(null, (notes, t0), c));                    // the app in Captain's window
        Assert.Equal(game, GoLiveRules.Choose(game, (notes, t0), c));                     // the agent's window takes its place
        Assert.Equal(game, GoLiveRules.Choose(null, (notes, t0), c));                     // and stays between its steps
        Assert.Equal(game, GoLiveRules.Choose(null, null, c));
        Assert.Equal(notes, GoLiveRules.Choose(null, (notes, t0.AddSeconds(60)), c));     // until the person chooses again
    }

    [Fact]
    public void TheServicesAddressesAreOnesAStreamCanGoTo()
    {
        Assert.All(StreamService.All.Where(s => s.Server != null), s => Assert.True(StreamTarget.Parse(s.Server, "k")!.Tls));
        var fb = StreamTarget.Parse(StreamService.Facebook.Server, "FB-1-0-Ab");
        Assert.Equal(("live-api-s.facebook.com", 443, "rtmp", "FB-1-0-Ab"), (fb!.Host, fb.Port, fb.App, fb.Key));
        Assert.Equal("rtmps://live-api-s.facebook.com:443/rtmp", fb.Address);
        // Every service keeps its key under a name of its own.
        Assert.Equal(StreamService.All.Length, StreamService.All.Select(s => s.KeyName).Distinct().Count());
        Assert.Equal(StreamService.Twitch, StreamService.Of("no such"));
    }

    [Fact]
    public void WhereAStreamGoesIsSaidOrWhatIsMissing()
    {
        var own = new Dictionary<string, string> { ["youtube"] = " rtmps://b.rtmps.youtube.com/live2 " };
        Assert.Equal("rtmps://b.rtmps.youtube.com/live2", GoLiveRules.AddressFor(StreamService.YouTube, own));
        Assert.Equal(StreamService.Twitch.Server, GoLiveRules.AddressFor(StreamService.Twitch, own));
        Assert.Equal("", GoLiveRules.AddressFor(StreamService.Custom, own));
        Assert.Equal("Add the stream's address in Settings › Go live.", GoLiveRules.Destination(StreamService.Custom, "", "k").Missing);
        Assert.Equal("Add your Twitch stream key in Settings › Go live.", GoLiveRules.Destination(StreamService.Twitch, StreamService.Twitch.Server!, "").Missing);
        Assert.StartsWith("That address isn't one", GoLiveRules.Destination(StreamService.Custom, "http://x/y", "k").Missing);
        Assert.Equal("live.twitch.tv", GoLiveRules.Destination(StreamService.Twitch, StreamService.Twitch.Server!, "key").Target!.Host);
    }
}
