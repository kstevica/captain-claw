// Going live, the rules (the Mac's GoLive.swift): the services a stream can go to, which window it shows, and the
// line that says how it stands. Captain sends the window an agent is working (or the app Captain's window is
// about) to a streaming service, so people can watch an agent work or play.
//
//   picture: that one window, fitted into the size the person chose, its shape kept, with Captain's own window on
//            top in a corner when they want it. Nothing else on the screen.
//   sound:   what that app plays and what Captain says for the agent; the person's microphone only while its own
//            button is on. Every stream begins with the microphone off.
//   way out: RTMP or RTMPS to the address and stream key the person gave. The key is kept in Credential Manager and
//            goes to that service only.

using System.Globalization;

namespace Captain.Core.Stream;

public sealed record StreamService(string Id, string Label, string? Server, string KeyHelp)
{
    public static readonly StreamService Twitch = new("twitch", "Twitch", "rtmps://live.twitch.tv/app",
        "Twitch → Creator Dashboard → Settings → Stream → Primary Stream key.");
    public static readonly StreamService YouTube = new("youtube", "YouTube", "rtmps://a.rtmps.youtube.com/live2",
        "YouTube Studio → Go live → Stream → Stream key.");
    public static readonly StreamService Facebook = new("facebook", "Facebook", "rtmps://live-api-s.facebook.com:443/rtmp/",
        "Facebook → Live video → Streaming software → Stream key. Choose “Go live” there too: Facebook shows the stream only once you do.");
    public static readonly StreamService Custom = new("custom", "Another service", null,
        "The service's stream settings give an address (rtmp:// or rtmps://) and a stream key.");

    public static readonly StreamService[] All = { Twitch, YouTube, Facebook, Custom };

    public static StreamService Of(string? id) => All.FirstOrDefault(s => s.Id == id) ?? Twitch;

    /// Under this name the key is kept in Credential Manager.
    public string KeyName => $"stream key · {Id}";
}

public static class GoLiveRules
{
    /// A window a stream may show: its app's process, the window itself when it is known, and the app's name.
    public sealed record Target(int Pid, IntPtr Window, string Name);

    public sealed class Choice
    {
        public Target? Last;
        public DateTime PickedAt = DateTime.MinValue;
    }

    /// Which window a stream shows. The one an agent is working, and it stays on that one between the agent's steps;
    /// the app in Captain's window when the person has chosen it since. Never anything else: a stream doesn't follow
    /// the person to another app by itself.
    public static Target? Choose(Target? working, (Target Target, DateTime At)? picked, Choice c)
    {
        if (picked is { } p && p.At > c.PickedAt)
        {
            c.PickedAt = p.At;
            c.Last = p.Target;
        }
        if (working != null) c.Last = working;
        return c.Last;
    }

    /// The panel's line: how long, how fast, and which app.
    public static string Words(double seconds, double mbit, int dropped, string showing)
    {
        var s = Math.Max(0, (int)seconds);
        var clock = s >= 3600 ? $"{s / 3600}:{s / 60 % 60:00}:{s % 60:00}" : $"{s / 60}:{s % 60:00}";
        var o = $"Live {clock} · {mbit.ToString("0.0", CultureInfo.InvariantCulture)} Mbit/s";
        if (dropped > 0) o += $" · {dropped} picture{(dropped == 1 ? "" : "s")} dropped (slow line)";
        o += showing.Length == 0 ? " · no window to show" : $" · showing {showing}";
        return o;
    }

    /// Where the chosen service takes a stream in: the address the person gave for it, else its usual one.
    public static string AddressFor(StreamService service, IReadOnlyDictionary<string, string>? own)
    {
        var mine = (own != null && own.TryGetValue(service.Id, out var a) ? a : "").Trim();
        return mine.Length == 0 ? service.Server ?? "" : mine;
    }

    /// The address and key as they are set: what a stream would go to; null with what is missing, in words.
    public static (StreamTarget? Target, string? Missing) Destination(StreamService service, string address, string key)
    {
        if (address.Trim().Length == 0) return (null, "Add the stream's address in Settings › Go live.");
        if (StreamTarget.Parse(address, key) is { } t) return (t, null);
        return (null, key.Trim().Length == 0
            ? $"Add your {service.Label} stream key in Settings › Go live."
            : "That address isn't one a stream can go to: it begins with rtmp:// or rtmps://.");
    }
}
