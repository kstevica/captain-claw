// The sound of a stream (the Mac's StageSound.swift): what the selected app plays, what Captain says for the
// agent, and, while its button is on, the person's microphone, mixed into one stereo sound at 48 kHz.
//
// Each source hands over its samples as they come; the mix is taken out at the stream's own even pace. A source
// that has just begun is held back a tenth of a second first, so a piece that comes a little late leaves no hole.

namespace Captain.Core.Stream;

public enum StageSource { App, Voice, Mic }

public sealed class StageMixer
{
    public const int Rate = 48_000;
    /// Samples in one AAC packet.
    public const int Packet = 1024;
    /// Held back before a source begins to flow.
    public const int Ahead = Rate / 10;

    sealed class Line
    {
        public float[] Samples = Array.Empty<float>();   // left, right, left, right…
        public int Count;                                 // floats in Samples that hold sound
        public int At;                                    // read up to here
        public bool Flowing;
        public float Gain = 1;
        public int Most = Rate;                           // frames kept waiting at most
    }

    readonly object _lock = new();
    readonly Dictionary<StageSource, Line> _lines = new();

    public StageMixer()
    {
        foreach (var s in Enum.GetValues<StageSource>()) _lines[s] = new Line();
        // What Captain says comes faster than it is heard: a whole line may be waiting.
        _lines[StageSource.Voice].Most = Rate * 120;
    }

    public void SetGain(StageSource source, float gain)
    {
        lock (_lock) _lines[source].Gain = gain;
    }

    /// Stereo samples (left, right, …) at 48 kHz.
    public void Push(StageSource source, ReadOnlySpan<float> stereo)
    {
        if (stereo.Length == 0) return;
        lock (_lock)
        {
            var line = _lines[source];
            if (line.At > 0 && line.At >= line.Count / 2)
            {
                Array.Copy(line.Samples, line.At, line.Samples, 0, line.Count - line.At);
                line.Count -= line.At;
                line.At = 0;
            }
            if (line.Count + stereo.Length > line.Samples.Length)
                Array.Resize(ref line.Samples, Math.Max(line.Count + stereo.Length, line.Samples.Length * 2));
            stereo.CopyTo(line.Samples.AsSpan(line.Count));
            line.Count += stereo.Length;
            var over = (line.Count - line.At) / 2 - line.Most;
            if (over > 0) line.At += over * 2;               // too far behind: the oldest is let go
        }
    }

    /// What a source still has waiting is dropped (the line it was saying was cut off).
    public void Clear(StageSource source)
    {
        lock (_lock)
        {
            var line = _lines[source];
            line.Count = 0;
            line.At = 0;
            line.Flowing = false;
        }
    }

    /// Seconds a source has waiting.
    public double Waiting(StageSource source)
    {
        lock (_lock)
        {
            var l = _lines[source];
            return (double)((l.Count - l.At) / 2) / Rate;
        }
    }

    /// The next *frames* of the mix: left, right, …
    public float[] Pull(int frames)
    {
        var o = new float[frames * 2];
        lock (_lock)
        {
            foreach (var line in _lines.Values)
            {
                var have = (line.Count - line.At) / 2;
                if (!line.Flowing)
                {
                    if (have >= Ahead) line.Flowing = true;
                    else continue;
                }
                var n = Math.Min(have, frames);
                var g = line.Gain;
                if (n > 0 && g != 0)
                    for (var i = 0; i < n * 2; i++) o[i] += line.Samples[line.At + i] * g;
                line.At += n * 2;
                if (n < frames) line.Flowing = false;        // it ran dry: held back again when it returns
            }
        }
        // Several loud sources together stay inside what can be played: bent, not cut off.
        for (var i = 0; i < o.Length; i++)
            if (Math.Abs(o[i]) > 0.8f) o[i] = Soft(o[i]);
        return o;
    }

    /// Up to 0.8 as it is; above, pressed towards 1 and never past it.
    public static float Soft(float x)
    {
        var a = Math.Abs(x);
        if (a <= 0.8f) return x;
        var y = 0.8f + 0.2f * MathF.Tanh((a - 0.8f) / 0.2f);
        return x < 0 ? -y : y;
    }
}

/// Samples, from whatever shape they come in, as stereo at 48 kHz (left, right, …).
public static class Pcm
{
    /// Two channels at *rate*: each new sample lies on the line between its two neighbours.
    public static float[] Stereo48k(ReadOnlySpan<float> left, ReadOnlySpan<float> right, double rate)
    {
        var n = Math.Min(left.Length, right.Length);
        if (n <= 0 || rate < 4000) return Array.Empty<float>();
        if (Math.Abs(rate - StageMixer.Rate) < 1)
        {
            var same = new float[n * 2];
            for (var i = 0; i < n; i++)
            {
                same[i * 2] = left[i];
                same[i * 2 + 1] = right[i];
            }
            return same;
        }
        var m = Math.Max(1, (int)Math.Round(n * StageMixer.Rate / rate, MidpointRounding.AwayFromZero));
        var o = new float[m * 2];
        var step = rate / StageMixer.Rate;
        for (var j = 0; j < m; j++)
        {
            var x = j * step;
            var i = Math.Min(n - 1, (int)x);
            var k = Math.Min(n - 1, i + 1);
            var f = (float)(x - i);
            o[j * 2] = left[i] + (left[k] - left[i]) * f;
            o[j * 2 + 1] = right[i] + (right[k] - right[i]) * f;
        }
        return o;
    }

    /// 16-bit samples of one channel, as Captain's voice comes from the deck.
    public static float[] Stereo48kFromInt16(ReadOnlySpan<byte> data, double rate)
    {
        var n = data.Length / 2;
        if (n == 0) return Array.Empty<float>();
        var mono = new float[n];
        for (var i = 0; i < n; i++) mono[i] = (short)(data[i * 2] | data[i * 2 + 1] << 8) / 32768f;
        return Stereo48k(mono, mono, rate);
    }

    /// Interleaved samples of *channels* channels (16-bit, or 32-bit float), as Windows' audio hands them over. The
    /// first two channels are kept; one channel is heard on both sides.
    public static float[] Stereo48kFromInterleaved(ReadOnlySpan<byte> data, int channels, int bits, bool isFloat, double rate)
    {
        if (channels < 1 || !(isFloat ? bits == 32 : bits is 16 or 32)) return Array.Empty<float>();
        var size = bits / 8;
        var frames = data.Length / (size * channels);
        if (frames == 0) return Array.Empty<float>();
        var l = new float[frames];
        var r = new float[frames];
        static float At(ReadOnlySpan<byte> data, int i, int bits, bool isFloat)
        {
            if (isFloat) return BitConverter.ToSingle(data.Slice(i, 4));
            if (bits == 16) return (short)(data[i] | data[i + 1] << 8) / 32768f;
            return BitConverter.ToInt32(data.Slice(i, 4)) / 2_147_483_648f;
        }
        for (var f = 0; f < frames; f++)
        {
            l[f] = At(data, f * channels * size, bits, isFloat);
            r[f] = channels > 1 ? At(data, (f * channels + 1) * size, bits, isFloat) : l[f];
        }
        return Stereo48k(l, r, rate);
    }

    /// The mix as 16-bit samples, for the AAC encoder.
    public static byte[] ToInt16(ReadOnlySpan<float> stereo)
    {
        var o = new byte[stereo.Length * 2];
        for (var i = 0; i < stereo.Length; i++)
        {
            var v = (short)Math.Clamp((int)Math.Round(stereo[i] * 32767f), short.MinValue, short.MaxValue);
            o[i * 2] = (byte)v;
            o[i * 2 + 1] = (byte)(v >> 8);
        }
        return o;
    }
}
