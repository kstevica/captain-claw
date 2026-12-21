// Going live sends its picture and sound to a streaming service the way those services take them in: RTMP, or
// RTMPS, which is the same inside TLS (the Mac's Rtmp.swift). This file is that way of talking and nothing that
// touches the network: the values the commands are written in (AMF0), how a message is cut into chunks and put
// together again, how H.264 and AAC are wrapped for it, and where a stream goes. The connection itself is in
// Captain.Windows (RtmpConnection.cs).
//
// The stream key is a secret: it goes to the service and nowhere else.

using System.Buffers.Binary;
using System.Text;

namespace Captain.Core.Stream;

// ── values ────────────────────────────────────────────────────────────

public sealed class Amf : IEquatable<Amf>
{
    public enum Kind { Number, Bool, String, Object, List, Array, Null }

    public Kind Is { get; }
    public double Num { get; }
    public bool Flag { get; }
    public string Text { get; } = "";
    /// An object's or an "ECMA array"'s named values (as onMetaData is sent).
    public IReadOnlyDictionary<string, Amf> Named { get; } = Empty;
    public IReadOnlyList<Amf> Items { get; } = System.Array.Empty<Amf>();

    static readonly SortedDictionary<string, Amf> Empty = new(StringComparer.Ordinal);

    Amf(Kind k, double n = 0, bool b = false, string? s = null, SortedDictionary<string, Amf>? o = null, List<Amf>? a = null)
    {
        Is = k;
        Num = n;
        Flag = b;
        Text = s ?? "";
        Named = o ?? Empty;
        Items = a ?? (IReadOnlyList<Amf>)System.Array.Empty<Amf>();
    }

    public static Amf Number(double n) => new(Kind.Number, n: n);
    public static Amf Bool(bool b) => new(Kind.Bool, b: b);
    public static Amf String(string s) => new(Kind.String, s: s);
    public static readonly Amf Null = new(Kind.Null);
    public static Amf Object(params (string Key, Amf Value)[] pairs) => new(Kind.Object, o: Sorted(pairs));
    public static Amf List(params (string Key, Amf Value)[] pairs) => new(Kind.List, o: Sorted(pairs));
    public static Amf Array(params Amf[] items) => new(Kind.Array, a: items.ToList());

    static SortedDictionary<string, Amf> Sorted(IEnumerable<(string Key, Amf Value)> pairs)
    {
        var d = new SortedDictionary<string, Amf>(StringComparer.Ordinal);
        foreach (var (k, v) in pairs) d[k] = v;
        return d;
    }

    public double? AsNumber => Is == Kind.Number ? Num : null;
    public string? AsString => Is == Kind.String ? Text : null;
    public IReadOnlyDictionary<string, Amf>? AsNamed => Is is Kind.Object or Kind.List ? Named : null;

    public byte[] Encoded()
    {
        var out_ = new List<byte>(32);
        Write(out_);
        return out_.ToArray();
    }

    static void Key(string k, List<byte> o)
    {
        var b = Encoding.UTF8.GetBytes(k);
        var n = Math.Min(b.Length, 0xFFFF);
        o.Add((byte)(n >> 8));
        o.Add((byte)(n & 0xFF));
        o.AddRange(b.Take(n));
    }

    void Write(List<byte> o)
    {
        switch (Is)
        {
            case Kind.Number:
                o.Add(0x00);
                Span<byte> eight = stackalloc byte[8];
                BinaryPrimitives.WriteDoubleBigEndian(eight, Num);
                o.AddRange(eight.ToArray());
                break;
            case Kind.Bool:
                o.Add(0x01);
                o.Add(Flag ? (byte)1 : (byte)0);
                break;
            case Kind.String:
                o.Add(0x02);
                Key(Text, o);
                break;
            case Kind.Object:
                o.Add(0x03);
                foreach (var (k, v) in Named)
                {
                    Key(k, o);
                    v.Write(o);
                }
                o.AddRange(new byte[] { 0, 0, 0x09 });
                break;
            case Kind.List:
                o.Add(0x08);
                U32(o, (uint)Named.Count);
                foreach (var (k, v) in Named)
                {
                    Key(k, o);
                    v.Write(o);
                }
                o.AddRange(new byte[] { 0, 0, 0x09 });
                break;
            case Kind.Array:
                o.Add(0x0A);
                U32(o, (uint)Items.Count);
                foreach (var v in Items) v.Write(o);
                break;
            default:
                o.Add(0x05);
                break;
        }
    }

    static void U32(List<byte> o, uint n)
    {
        o.Add((byte)(n >> 24));
        o.Add((byte)(n >> 16));
        o.Add((byte)(n >> 8));
        o.Add((byte)n);
    }

    /// Every value of a message's body, in order. What can't be read ends it: what was read so far is kept.
    public static List<Amf> Decode(ReadOnlySpan<byte> data)
    {
        var b = data.ToArray();
        var at = 0;
        var out_ = new List<Amf>();
        while (at < b.Length && Read(b, ref at, 0) is { } v) out_.Add(v);
        return out_;
    }

    static Amf? Read(byte[] b, ref int at, int depth)
    {
        if (depth >= 16 || at >= b.Length) return null;
        var kind = b[at++];
        switch (kind)
        {
            case 0x00:
                if (at + 8 > b.Length) return null;
                var n = BinaryPrimitives.ReadDoubleBigEndian(b.AsSpan(at, 8));
                at += 8;
                return Number(n);
            case 0x01:
                if (at >= b.Length) return null;
                return Bool(b[at++] != 0);
            case 0x02:
                {
                    if (U16(b, ref at) is not { } len || ReadText(b, ref at, len) is not { } s) return null;
                    return String(s);
                }
            case 0x03:
                return Pairs(b, ref at, depth) is { } o ? new Amf(Kind.Object, o: o) : null;
            case 0x05:
            case 0x06:
                return Null;
            case 0x08:
                if (U32r(b, ref at) == null) return null;
                return Pairs(b, ref at, depth) is { } l ? new Amf(Kind.List, o: l) : null;
            case 0x0A:
                {
                    if (U32r(b, ref at) is not { } count || count > 4096) return null;
                    var items = new List<Amf>();
                    for (var i = 0; i < count; i++)
                    {
                        if (Read(b, ref at, depth + 1) is not { } v) return null;
                        items.Add(v);
                    }
                    return new Amf(Kind.Array, a: items);
                }
            case 0x0B:
                if (at + 10 > b.Length) return null;
                at += 10;
                return Null;
            case 0x0C:
                {
                    if (U32r(b, ref at) is not { } len || ReadText(b, ref at, len) is not { } s) return null;
                    return String(s);
                }
            default:
                return null;
        }
    }

    static int? U16(byte[] b, ref int at)
    {
        if (at + 2 > b.Length) return null;
        var n = b[at] << 8 | b[at + 1];
        at += 2;
        return n;
    }

    static int? U32r(byte[] b, ref int at)
    {
        if (at + 4 > b.Length) return null;
        var n = (int)((uint)b[at] << 24 | (uint)b[at + 1] << 16 | (uint)b[at + 2] << 8 | b[at + 3]);
        at += 4;
        return n < 0 ? null : n;
    }

    static string? ReadText(byte[] b, ref int at, int n)
    {
        if (n < 0 || at + n > b.Length) return null;
        var s = Encoding.UTF8.GetString(b, at, n);
        at += n;
        return s;
    }

    static SortedDictionary<string, Amf>? Pairs(byte[] b, ref int at, int depth)
    {
        var o = new SortedDictionary<string, Amf>(StringComparer.Ordinal);
        while (true)
        {
            if (U16(b, ref at) is not { } n) return null;
            if (n == 0)
            {
                if (at >= b.Length || b[at] != 0x09) return null;
                at++;
                return o;
            }
            if (ReadText(b, ref at, n) is not { } k || Read(b, ref at, depth + 1) is not { } v) return null;
            o[k] = v;
        }
    }

    public bool Equals(Amf? other)
    {
        if (other is null || other.Is != Is) return false;
        return Is switch
        {
            Kind.Number => Num.Equals(other.Num),
            Kind.Bool => Flag == other.Flag,
            Kind.String => Text == other.Text,
            Kind.Object or Kind.List => Named.Count == other.Named.Count
                && Named.All(p => other.Named.TryGetValue(p.Key, out var v) && p.Value.Equals(v)),
            Kind.Array => Items.SequenceEqual(other.Items),
            _ => true,
        };
    }

    public override bool Equals(object? obj) => Equals(obj as Amf);
    public override int GetHashCode() => HashCode.Combine(Is, Num, Flag, Text, Named.Count, Items.Count);
    public override string ToString() => Is switch
    {
        Kind.Number => Num.ToString(System.Globalization.CultureInfo.InvariantCulture),
        Kind.Bool => Flag ? "true" : "false",
        Kind.String => $"\"{Text}\"",
        Kind.Object or Kind.List => "{" + string.Join(", ", Named.Select(p => $"{p.Key}: {p.Value}")) + "}",
        Kind.Array => "[" + string.Join(", ", Items) + "]",
        _ => "null",
    };
}

// ── messages and chunks ───────────────────────────────────────────────

public sealed class RtmpMessage : IEquatable<RtmpMessage>
{
    public byte Type { get; init; }
    public uint Stream { get; init; }
    public uint Time { get; init; }
    public byte[] Body { get; init; } = System.Array.Empty<byte>();

    public bool Equals(RtmpMessage? o) => o != null && o.Type == Type && o.Stream == Stream && o.Time == Time && o.Body.AsSpan().SequenceEqual(Body);
    public override bool Equals(object? obj) => Equals(obj as RtmpMessage);
    public override int GetHashCode() => HashCode.Combine(Type, Stream, Time, Body.Length);
}

public static class Rtmp
{
    public const int HandshakeSize = 1536;
    /// How large the chunks this side sends are (the service is told before the first large message).
    public const int ChunkSize = 4096;

    /// One message as the bytes that go out: its header, then its body in chunks of *size*.
    public static byte[] Chunks(byte csid, byte type, uint stream, uint time, ReadOnlySpan<byte> body, int size)
    {
        size = Math.Max(1, size);
        var far = time >= 0xFF_FFFF;            // past 4 h 39 min the time no longer fits in three bytes
        var t = far ? 0xFF_FFFFu : time;
        var o = new List<byte>(body.Length + 16 + body.Length / size * 5)
        {
            (byte)(csid & 0x3F),
            (byte)(t >> 16 & 0xFF), (byte)(t >> 8 & 0xFF), (byte)(t & 0xFF),
            (byte)(body.Length >> 16 & 0xFF), (byte)(body.Length >> 8 & 0xFF), (byte)(body.Length & 0xFF),
            type,
            (byte)stream, (byte)(stream >> 8), (byte)(stream >> 16), (byte)(stream >> 24),
        };
        void Long()
        {
            o.Add((byte)(time >> 24));
            o.Add((byte)(time >> 16));
            o.Add((byte)(time >> 8));
            o.Add((byte)time);
        }
        if (far) Long();
        for (var at = 0; at < body.Length; at += size)
        {
            if (at > 0)
            {
                o.Add((byte)(0xC0 | (csid & 0x3F)));
                if (far) Long();
            }
            o.AddRange(body.Slice(at, Math.Min(size, body.Length - at)).ToArray());
        }
        return o.ToArray();
    }

    /// The bytes that tell the other side how large this side's chunks are.
    public static byte[] SetChunkSize(int n)
    {
        var body = new byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(body, (uint)n);
        return Chunks(2, 1, 0, 0, body, 128);
    }

    /// What comes from the service, put together again into messages.
    public sealed class Reader
    {
        sealed class Part
        {
            public uint Time;
            public int Length;
            public byte Type;
            public uint Stream;
            public bool Far;
            public List<byte> Body = new();
        }

        readonly List<byte> _buf = new();
        readonly Dictionary<int, Part> _parts = new();
        public int ChunkSize { get; private set; } = 128;
        /// It stopped making sense: nothing more is read.
        public bool Broken { get; private set; }

        public List<RtmpMessage> Feed(ReadOnlySpan<byte> data)
        {
            var out_ = new List<RtmpMessage>();
            if (Broken) return out_;
            _buf.AddRange(data.ToArray());
            var at = 0;
            while (One(at) is { } r)
            {
                at = r.Next;
                if (r.Done is { } m)
                {
                    if (m.Type == 1 && m.Body.Length >= 4)
                    {
                        var b = m.Body;
                        var n = (b[0] & 0x7F) << 24 | b[1] << 16 | b[2] << 8 | b[3];
                        if (n >= 1) ChunkSize = n;
                    }
                    out_.Add(m);
                }
                if (Broken) break;
            }
            if (at > 0) _buf.RemoveRange(0, Math.Min(at, _buf.Count));
            return out_;
        }

        /// One chunk at *p*: where the next begins, and the message it completed (if it did). null: not all here yet.
        (int Next, RtmpMessage? Done)? One(int p)
        {
            var buf = _buf;
            if (p >= buf.Count) return null;
            var fmt = buf[p] >> 6;
            var cs = buf[p] & 0x3F;
            var at = p + 1;
            if (cs == 0)
            {
                if (at + 1 > buf.Count) return null;
                cs = 64 + buf[at];
                at += 1;
            }
            else if (cs == 1)
            {
                if (at + 2 > buf.Count) return null;
                cs = 64 + buf[at] + (buf[at + 1] << 8);
                at += 2;
            }
            var head = new[] { 11, 7, 3, 0 }[fmt];
            if (at + head > buf.Count) return null;
            _parts.TryGetValue(cs, out var known);
            // Work on a copy: a chunk not all here yet leaves what was known as it was.
            var part = known == null ? new Part() : new Part { Time = known.Time, Length = known.Length, Type = known.Type, Stream = known.Stream, Far = known.Far, Body = known.Body };
            int U24(int i) => buf[i] << 16 | buf[i + 1] << 8 | buf[i + 2];
            var stamp = 0L;
            if (fmt <= 2)
            {
                stamp = U24(at);
                part.Far = stamp == 0xFF_FFFF;
            }
            if (fmt <= 1)
            {
                part.Length = U24(at + 3);
                part.Type = buf[at + 6];
            }
            if (fmt == 0) part.Stream = (uint)(buf[at + 7] | buf[at + 8] << 8 | buf[at + 9] << 16 | buf[at + 10] << 24);
            at += head;
            if (part.Far)
            {
                if (at + 4 > buf.Count) return null;
                stamp = (long)((uint)buf[at] << 24 | (uint)buf[at + 1] << 16 | (uint)buf[at + 2] << 8 | buf[at + 3]);
                at += 4;
            }
            if (part.Length > 8 << 20)
            {
                Broken = true;
                return (buf.Count, null);
            }
            var take = Math.Min(ChunkSize, part.Length - part.Body.Count);
            if (at + take > buf.Count) return null;
            if (fmt == 0) part.Time = (uint)stamp;
            else if (fmt <= 2) part.Time = unchecked(part.Time + (uint)stamp);
            if (take > 0)
            {
                part.Body = new List<byte>(part.Body);
                part.Body.AddRange(buf.GetRange(at, take));
            }
            at += take;
            RtmpMessage? done = null;
            if (part.Body.Count >= part.Length)
            {
                done = new RtmpMessage { Type = part.Type, Stream = part.Stream, Time = part.Time, Body = part.Body.ToArray() };
                part.Body = new List<byte>();
            }
            _parts[cs] = part;
            return (at, done);
        }
    }
}

// ── H.264 and AAC, wrapped as these services take them ────────────────

public static class Flv
{
    public static readonly int[] Rates = { 96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000 };

    /// What tells a decoder how the AAC that follows is made (AAC-LC).
    public static byte[] AacConfig(int rate, int channels)
    {
        var idx = System.Array.IndexOf(Rates, rate);
        if (idx < 0) idx = 3;
        return new byte[] { 0xAF, 0x00, (byte)(2 << 3 | idx >> 1), (byte)((idx & 1) << 7 | (channels & 0x0F) << 3) };
    }

    public static byte[] Audio(ReadOnlySpan<byte> raw)
    {
        var o = new byte[raw.Length + 2];
        o[0] = 0xAF;
        o[1] = 0x01;
        raw.CopyTo(o.AsSpan(2));
        return o;
    }

    /// What tells a decoder how the H.264 that follows is made: its parameter sets.
    public static byte[]? AvcConfig(byte[] sps, byte[] pps)
    {
        if (sps.Length < 4 || sps.Length > 0xFFFF || pps.Length == 0 || pps.Length > 0xFFFF) return null;
        var o = new List<byte> { 0x17, 0x00, 0, 0, 0, 0x01, sps[1], sps[2], sps[3], 0xFF, 0xE1, (byte)(sps.Length >> 8), (byte)(sps.Length & 0xFF) };
        o.AddRange(sps);
        o.AddRange(new byte[] { 0x01, (byte)(pps.Length >> 8), (byte)(pps.Length & 0xFF) });
        o.AddRange(pps);
        return o.ToArray();
    }

    /// One picture: its parts, each behind its four-byte length.
    public static byte[] Video(ReadOnlySpan<byte> units, bool key)
    {
        var o = new byte[units.Length + 5];
        o[0] = key ? (byte)0x17 : (byte)0x27;
        o[1] = 0x01;
        units.CopyTo(o.AsSpan(5));
        return o;
    }

    public static byte[] Meta(int width, int height, int fps, int videoKbps, int audioKbps) =>
        Amf.String("@setDataFrame").Encoded().Concat(Amf.String("onMetaData").Encoded()).Concat(Amf.List(
            ("width", Amf.Number(width)), ("height", Amf.Number(height)), ("framerate", Amf.Number(fps)),
            ("videocodecid", Amf.Number(7)), ("videodatarate", Amf.Number(videoKbps)),
            ("audiocodecid", Amf.Number(10)), ("audiodatarate", Amf.Number(audioKbps)),
            ("audiosamplerate", Amf.Number(48000)), ("audiosamplesize", Amf.Number(16)), ("stereo", Amf.Bool(true)),
            ("encoder", Amf.String("Captain for Windows"))).Encoded()).ToArray();
}

/// What Windows' H.264 encoder gives (Annex B: each part behind a start code) as a stream takes it.
public static class AnnexB
{
    /// The parts of *data*, without their start codes.
    public static List<byte[]> Units(ReadOnlySpan<byte> data)
    {
        var starts = new List<(int At, int Len)>();
        for (var i = 0; i + 2 < data.Length; i++)
        {
            if (data[i] != 0 || data[i + 1] != 0) continue;
            if (data[i + 2] == 1)
            {
                starts.Add((i, 3));
                i += 2;
            }
            else if (data[i + 2] == 0 && i + 3 < data.Length && data[i + 3] == 1)
            {
                starts.Add((i, 4));
                i += 3;
            }
        }
        var out_ = new List<byte[]>();
        for (var k = 0; k < starts.Count; k++)
        {
            var from = starts[k].At + starts[k].Len;
            var to = k + 1 < starts.Count ? starts[k + 1].At : data.Length;
            // A part ends before any zeros that come ahead of the next start code: they belong to no part.
            while (to > from && data[to - 1] == 0) to--;
            if (to > from) out_.Add(data[from..to].ToArray());
        }
        if (starts.Count == 0 && data.Length > 0) out_.Add(data.ToArray());     // already one bare part
        return out_;
    }

    public static int TypeOf(byte[] unit) => unit.Length == 0 ? -1 : unit[0] & 0x1F;

    public sealed record Picture(byte[] Units, bool Key, byte[]? Sps, byte[]? Pps);

    /// One encoded picture: its parameter sets apart, the rest each behind its four-byte length. Access unit
    /// delimiters and the parameter sets themselves aren't sent as parts of a picture.
    public static Picture Split(ReadOnlySpan<byte> annexB)
    {
        byte[]? sps = null, pps = null;
        var key = false;
        using var ms = new MemoryStream();
        Span<byte> len = stackalloc byte[4];
        foreach (var u in Units(annexB))
        {
            switch (TypeOf(u))
            {
                case 7: sps ??= u; continue;
                case 8: pps ??= u; continue;
                case 9: continue;
                case 5: key = true; break;
            }
            BinaryPrimitives.WriteUInt32BigEndian(len, (uint)u.Length);
            ms.Write(len);
            ms.Write(u);
        }
        return new Picture(ms.ToArray(), key, sps, pps);
    }
}

// ── where it goes ─────────────────────────────────────────────────────

public sealed record StreamTarget(bool Tls, string Host, int Port, string App, string Key, bool PortWritten = false)
{
    /// The address without the key, as the service is told it.
    public string Address => $"{(Tls ? "rtmps" : "rtmp")}://{Host}{((Tls ? 443 : 1935) == Port && !PortWritten ? "" : $":{Port}")}/{App}";

    /// Is *Host* this PC itself?
    public bool Local => Host.ToLowerInvariant() is "localhost" or "127.0.0.1" or "::1" or "[::1]";

    /// *server* as a service gives it ("rtmps://host/app") and the stream *key*. A key that was left empty is taken
    /// from the end of the address, where some services put it.
    public static StreamTarget? Parse(string? server, string? key)
    {
        var s = (server ?? "").Trim();
        var cut = s.IndexOf("://", StringComparison.Ordinal);
        if (cut <= 0) return null;
        var scheme = s[..cut].ToLowerInvariant();
        if (scheme is not ("rtmp" or "rtmps")) return null;
        var tls = scheme == "rtmps";
        var rest = s[(cut + 3)..];
        var query = "";
        var q = rest.IndexOf('?');
        if (q >= 0)
        {
            query = rest[(q + 1)..];
            rest = rest[..q];
        }
        var slash = rest.IndexOf('/');
        var authority = slash < 0 ? rest : rest[..slash];
        var path = slash < 0 ? "" : rest[(slash + 1)..];
        if (authority.Contains('@') || authority.Length == 0) return null;
        string host;
        int? port = null;
        if (authority.StartsWith('['))
        {
            var close = authority.IndexOf(']');
            if (close < 0) return null;
            host = authority[1..close];
            var after = authority[(close + 1)..];
            if (after.StartsWith(':'))
            {
                if (!int.TryParse(after[1..], out var p)) return null;
                port = p;
            }
            else if (after.Length > 0) return null;
        }
        else
        {
            var colon = authority.LastIndexOf(':');
            host = colon < 0 ? authority : authority[..colon];
            if (colon >= 0)
            {
                if (!int.TryParse(authority[(colon + 1)..], out var p)) return null;
                port = p;
            }
        }
        if (host.Length == 0 || host.Any(c => char.IsWhiteSpace(c) || c == '/')) return null;
        path = path.Trim('/');
        var k = (key ?? "").Trim();
        if (k.Length == 0)
        {
            var last = path.LastIndexOf('/');
            if (last >= 0)
            {
                k = path[(last + 1)..];
                path = path[..last];
                if (query.Length > 0) k += "?" + query;
            }
        }
        else if (query.Length > 0) path += "?" + query;
        var portNow = port ?? (tls ? 443 : 1935);
        if (path.Length == 0 || k.Length == 0 || portNow is < 1 or > 65535) return null;
        return new StreamTarget(tls, host, portNow, path, k, port != null);
    }
}
