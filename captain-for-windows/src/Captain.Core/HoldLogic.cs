// When a held key asks (HoldKey.swift's rules): the key alone, held long enough. Any other key pressed meanwhile
// cancels it, so a shortcut that starts with that key never asks; letting go early cancels it too. Time is given,
// not read, so the rules are tested without a keyboard.

namespace Captain.Core;

public sealed class HoldLogic
{
    public enum Cue { None, Started, Cancelled, Fired, Released }

    public int Key { get; set; }
    public TimeSpan Hold { get; set; } = TimeSpan.FromSeconds(3);

    bool _down, _spoiled, _fired;
    TimeSpan _since;

    public bool Down => _down && !_spoiled;

    /// How far along a hold is, 0…1 (0 when none is going on).
    public double Progress(TimeSpan now) =>
        Down && Hold > TimeSpan.Zero ? Math.Clamp((now - _since) / Hold, 0, 1) : 0;

    /// A key went down or up (auto-repeat is a down while it's down).
    public Cue See(int vk, bool down, TimeSpan now)
    {
        if (Key == 0) return Cue.None;
        if (vk == Key)
        {
            if (down)
            {
                if (_down) return Cue.None;     // auto-repeat
                _down = true;
                _spoiled = false;
                _fired = false;
                _since = now;
                return Cue.Started;
            }
            var was = _down;
            var fired = _fired;
            var spoiled = _spoiled;
            _down = false;
            _fired = false;
            if (fired) return Cue.Released;     // let go after it asked: hold-to-talk would end here
            return was && !spoiled ? Cue.Cancelled : Cue.None;
        }
        // Any other key while it's held: a shortcut, not an ask.
        if (down && _down && !_spoiled)
        {
            _spoiled = true;
            return Cue.Cancelled;
        }
        return Cue.None;
    }

    /// Called on a timer while the key is down.
    public Cue Tick(TimeSpan now)
    {
        if (!_down || _spoiled || now - _since < Hold) return Cue.None;
        _spoiled = true;   // once per hold
        _fired = true;
        return Cue.Fired;
    }
}
