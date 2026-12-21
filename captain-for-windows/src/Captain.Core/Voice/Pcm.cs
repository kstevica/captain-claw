// Sound as numbers: 16-bit samples, WAV files, how loud the microphone is, and whether the sound is in the person's
// ears (the Mac's SoundOutput.swift: Captain listens while it talks only there).

namespace Captain.Core.Voice;

public static class Pcm
{
    public static byte[] ToBytes(float[] samples, float volume = 1)
    {
        var o = new byte[samples.Length * 2];
        for (var i = 0; i < samples.Length; i++)
        {
            var v = (short)Math.Clamp(MathF.Round(samples[i] * volume * 32767f), -32768, 32767);
            o[i * 2] = (byte)v;
            o[i * 2 + 1] = (byte)(v >> 8);
        }
        return o;
    }

    public static float[] ToFloats(ReadOnlySpan<byte> data)
    {
        var o = new float[data.Length / 2];
        for (var i = 0; i < o.Length; i++) o[i] = (short)(data[i * 2] | data[i * 2 + 1] << 8) / 32768f;
        return o;
    }

    /// 16-bit samples made quieter (or silent) in place.
    public static void Scale(Span<byte> data, float volume)
    {
        if (volume >= 0.999f) return;
        for (var i = 0; i + 1 < data.Length; i += 2)
        {
            var v = (short)(data[i] | data[i + 1] << 8);
            var s = (short)Math.Clamp((int)MathF.Round(v * volume), -32768, 32767);
            data[i] = (byte)s;
            data[i + 1] = (byte)(s >> 8);
        }
    }

    /// The microphone's level, 0 to 1 (−55 dB and below is nothing, −10 dB is full).
    public static float Level(MicSound s)
    {
        var n = s.Samples.Length;
        if (n == 0) return 0;
        double sum = 0;
        var count = 0;
        for (var i = 0; i < n; i += 4)
        {
            sum += s.Samples[i] * s.Samples[i];
            count++;
        }
        var rms = Math.Sqrt(sum / Math.Max(1, count));
        var db = 20 * Math.Log10(Math.Max(rms, 0.00001));
        return (float)Math.Clamp((db + 55) / 45, 0, 1);
    }

    public sealed record Wave(int Rate, int Channels, byte[] Samples)
    {
        public double Seconds => Rate <= 0 || Channels <= 0 ? 0 : Samples.Length / 2.0 / Channels / Rate;
    }

    /// A WAV file's 16-bit samples; null when it isn't one (or isn't 16-bit PCM).
    public static Wave? ReadWav(byte[] d)
    {
        if (d.Length < 44 || Tag(d, 0) != "RIFF" || Tag(d, 8) != "WAVE") return null;
        int rate = 0, channels = 0, bits = 0, format = 0;
        var at = 12;
        while (at + 8 <= d.Length)
        {
            var id = Tag(d, at);
            var size = BitConverter.ToInt32(d, at + 4);
            var body = at + 8;
            if (size < 0) return null;
            if (id == "fmt " && size >= 16 && body + 16 <= d.Length)
            {
                format = BitConverter.ToUInt16(d, body);
                channels = BitConverter.ToUInt16(d, body + 2);
                rate = BitConverter.ToInt32(d, body + 4);
                bits = BitConverter.ToUInt16(d, body + 14);
                if (format == 0xFFFE && size >= 26 && body + 26 <= d.Length) format = BitConverter.ToUInt16(d, body + 24);
            }
            else if (id == "data")
            {
                if (format != 1 || bits != 16 || channels is < 1 or > 2 || rate is < 8000 or > 192_000) return null;
                var len = Math.Min(size, d.Length - body) & ~1;
                return new Wave(rate, channels, d[body..(body + len)]);
            }
            at = body + size + (size & 1);
        }
        return null;
    }

    static string Tag(byte[] d, int at) => System.Text.Encoding.ASCII.GetString(d, at, 4);

    /// A moment of silence as a WAV file (what a deck's voice would send, here without the voice).
    public static byte[] Silence(double seconds = 0.4, int rate = 16_000)
    {
        var n = (int)(rate * seconds) * 2;
        var o = new byte[44 + n];
        void Put(int at, string s) => System.Text.Encoding.ASCII.GetBytes(s).CopyTo(o, at);
        void U32(int at, int v) => BitConverter.GetBytes(v).CopyTo(o, at);
        void U16(int at, int v) => BitConverter.GetBytes((ushort)v).CopyTo(o, at);
        Put(0, "RIFF"); U32(4, 36 + n); Put(8, "WAVEfmt ");
        U32(16, 16); U16(20, 1); U16(22, 1); U32(24, rate); U32(28, rate * 2); U16(32, 2); U16(34, 16);
        Put(36, "data"); U32(40, n);
        return o;
    }

    /// Windows' kinds of way out (EndpointFormFactor) that only the one wearing them hears: headphones, a headset,
    /// a handset. Speakers, a screen's sound, a line out and the unknown are taken for speakers.
    public static bool InEars(int? formFactor) => formFactor is 3 or 5 or 6;
}
