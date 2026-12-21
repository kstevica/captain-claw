// A whole sound file that isn't WAV (an mp3 from a deck from before the streamed voice), played by Windows' media
// player. Its own media controls stay off: this is a line Captain says, not something the person plays.

using Windows.Media.Core;
using Windows.Media.Playback;

namespace Captain.Windows.Voice;

public sealed class FilePlayer : IDisposable
{
    readonly MediaPlayer _player;
    readonly SynchronizationContext? _ui = SynchronizationContext.Current;
    bool _over;

    /// Called once, on the thread this was made on: true when all of it was played.
    public Action<bool>? OnEnd;
    public double Seconds { get; private set; }

    FilePlayer(MediaPlayer p) => _player = p;

    /// null when it isn't sound this PC can play.
    public static async Task<FilePlayer?> Open(byte[] data, float volume, string type = "audio/mpeg")
    {
        var mp = new MediaPlayer { AutoPlay = false, Volume = Math.Clamp(volume, 0, 1), AudioCategory = MediaPlayerAudioCategory.Speech };
        mp.CommandManager.IsEnabled = false;
        var opened = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        mp.MediaOpened += (_, _) => opened.TrySetResult(true);
        mp.MediaFailed += (_, _) => opened.TrySetResult(false);
        try
        {
            var stream = new MemoryStream(data).AsRandomAccessStream();
            mp.Source = MediaSource.CreateFromStream(stream, type);
        }
        catch
        {
            mp.Dispose();
            return null;
        }
        var ok = await Task.WhenAny(opened.Task, Task.Delay(4000)) == opened.Task && opened.Task.Result;
        var seconds = ok ? mp.PlaybackSession.NaturalDuration.TotalSeconds : 0;
        if (!ok || seconds <= 0)
        {
            mp.Dispose();
            return null;
        }
        var f = new FilePlayer(mp) { Seconds = seconds };
        mp.MediaEnded += (_, _) => f.End(true);
        mp.MediaFailed += (_, _) => f.End(false);
        return f;
    }

    public void Play() => _player.Play();

    void End(bool whole)
    {
        void Tell()
        {
            if (_over) return;
            _over = true;
            OnEnd?.Invoke(whole);
        }
        if (_ui == null) Tell();
        else _ui.Post(_ => Tell(), null);
    }

    public void Stop()
    {
        _over = true;
        try { _player.Pause(); } catch { }
        Dispose();
    }

    public void Dispose()
    {
        try { _player.Dispose(); } catch { }
    }
}
