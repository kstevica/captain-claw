"""The scripts' narration, spoken by Soniox and laid onto the clips, as new files.

    SONIOX_KEY_FILE=/path/outside/the/repo python voice_over.py [clip ...]

A clip is a folder under .out/ (`a09-plans-limits-spend`, `05-talking-to-your-agent`);
with none, every filmed clip that has a clip.mp4 and a beats.json. Each one's
narration is the Narration column of its chapter's script.md
(docs/tutorial/user/NN-*/ or docs/tutorial/admin/NN-*/), matched to beats.json by
the beat's number. The originals are never touched: the voiced copy is
.out/voiced/<clip>.mp4, with report.txt beside them, and <clip>.lines.json:
when each line is heard, for the captions make_streams.py writes.

    python voice_over.py --lines [clip ...]

only works out that timing again for clips already voiced, from the spoken
lines kept in the cache (no Soniox call), and only where it gives the voiced
file's exact length.

Each line starts a moment after its beat. One that would run into the next
line is sped up a little (at most MAX_TEMPO, pitch kept); if it still doesn't
fit, the next line waits for it, and the report says how far the voice drifts
from the picture. When the voice outlasts the picture, the last frame is held.

VOICE picks Soniox's voice (default Adrian). Spoken lines are kept in
.out/voiced/.tts/ by voice and text, so a run again only speaks what changed.
The key is read from SONIOX_KEY_FILE and never printed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from captain_claw import soniox_api  # noqa: E402

OUT = HERE / ".out"
VOICED = OUT / "voiced"
CACHE = VOICED / ".tts"
DOCS = REPO / "docs" / "tutorial"
VOICE = os.environ.get("VOICE", "Adrian")
LEAD = 0.3          # seconds after a beat starts before its line
GAP = 0.35          # least silence between two lines
MAX_TEMPO = 1.2     # fastest a line may be sped up to fit
SLACK = 0.5         # an overrun this small just nudges the next line; more holds the picture
PARALLEL = 1        # Soniox requests at once (the account allows one for speech)
SKIP = re.compile(r"-(old|take\d+)$")


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def duration(path: Path) -> float:
    return float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)).strip())


def script_for(clip: str) -> Path | None:
    """The chapter's script.md: a09 → admin/09-*, b2b → admin/b2-*, 10b-exams → user/10-*."""
    m = re.match(r"^(a)?(\d+|b\d)[a-z]?-", clip)
    if not m:
        return None
    video = "admin" if m.group(1) or m.group(2).startswith("b") else "user"
    num = m.group(2)
    hits = sorted((DOCS / video).glob(f"{num}-*/script.md"))
    return hits[0] if hits else None


def clean(text: str) -> str:
    """A table cell as it's spoken: no markdown, no stage directions."""
    text = re.sub(r"\*\*|`", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def narration(script: Path) -> dict[str, str]:
    """Beat number → its line, from every table with a Narration column (Part A, Part B…)."""
    lines: dict[str, str] = {}
    col = None
    for row in script.read_text().splitlines():
        if not row.startswith("|"):
            col = None  # the table ended; the next one has its own header
            continue
        # Split on the table's pipes, not on an escaped one inside a cell ("Auto \\| Step by step").
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]
        if col is None:
            if "Narration" in cells:
                col = cells.index("Narration")
            continue
        if set(row.replace("|", "").strip()) <= set("-: "):
            continue
        if len(cells) > col:
            text = clean(cells[col])
            if text and text not in ("—", "-") and not text.startswith("("):
                lines[cells[0].strip("* ")] = text
    return lines


async def speak(key: str, text: str, sem: asyncio.Semaphore, cached_only: bool = False) -> Path:
    name = hashlib.sha1(f"{VOICE}\n{text}".encode()).hexdigest()[:16]
    wav = CACHE / f"{name}.wav"
    if wav.exists():
        return wav
    if cached_only:
        raise LookupError(f"a line that was never spoken: {text[:60]!r} (voice the clip again)")
    async with sem:
        for attempt in range(6):
            try:
                audio = await soniox_api.synthesize(key, text, voice=VOICE, audio_format="wav")
                break
            except soniox_api.SonioxError as exc:
                if getattr(exc, "status", 0) != 429 or attempt == 5:
                    raise
                await asyncio.sleep(2 * 2 ** attempt)  # busy: wait and ask again
    raw = CACHE / f"{name}.raw.wav"
    raw.write_bytes(audio)
    # Soniox streams WAV with a placeholder length: write it out properly.
    run("ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:a", "pcm_s16le", str(wav))
    raw.unlink()
    return wav


# Clips recorded before their script's beats were renumbered: clip beat → script #.
BEAT_IDS = {
    "17-connecting-accounts": lambda b: f"A{b}",
    "17b-connected-accounts": lambda b: "B8x" if b == "9x" else (f"B{int(b) - 1}" if b.isdigit() and int(b) > 1 else ""),
}


def beats_of(folder: Path) -> list[tuple[float, str]]:
    """(time, beat #) from beats.json, or for a montage from its parts, one beat each."""
    if (folder / "beats.json").exists():
        return [(float(b["at"]), str(b["id"])) for b in json.loads((folder / "beats.json").read_text())["beats"]]
    parts = folder / "parts.txt"
    if not parts.exists():
        return []
    out, t = [], 0.0
    for n, line in enumerate(re.findall(r"file '([^']+)'", parts.read_text()), start=1):
        out.append((t, str(n)))
        t += duration(Path(line))
    return out


def write_lines(clip: str, total: float, spans: list[tuple[float, float]], events: list[tuple[float, str]]) -> None:
    """When each line is heard in the voiced clip, for captions (make_streams.py)."""
    (VOICED / f"{clip}.lines.json").write_text(json.dumps({
        "length": round(total, 3),
        "lines": [{"start": round(s, 3), "end": round(e, 3), "text": text}
                  for (s, e), (_at, text) in zip(spans, events)],
    }, indent=1) + "\n")


async def voice_clip(key: str, clip: str, sem: asyncio.Semaphore, lines_only: bool = False) -> str:
    folder = OUT / clip
    video = folder / "clip.mp4"
    script = script_for(clip)
    beats = beats_of(folder)
    if not (video.exists() and beats and script):
        return f"{clip}: skipped (no clip, beats or script)"
    lines = narration(script)
    rename = BEAT_IDS.get(clip, lambda b: b)
    events = [(at, lines[rename(b)]) for at, b in beats if rename(b) in lines]
    if not events:
        return f"{clip}: skipped (no narration for its beats in {script.parent.name})"
    wavs = await asyncio.gather(*(speak(key, text, sem, cached_only=lines_only) for _at, text in events))
    length = duration(video)

    # Lay the lines on the output's timeline. A line that still overruns the next
    # beat after speeding up holds the picture just before that beat (holds), so
    # the voice never drifts from what's on screen.
    placed: list[tuple[float, float, Path]] = []   # start, tempo, wav
    spans: list[tuple[float, float]] = []          # when each line is heard
    holds: list[tuple[float, float]] = []          # (time in the original, seconds held)
    shift, end = 0.0, 0.0
    for i, ((at, _text), wav) in enumerate(zip(events, wavs)):
        start = at + LEAD + shift
        if placed and end + GAP > start:
            over = end + GAP - start
            if over > SLACK and at > 0:
                holds.append((at, over))
                shift += over
            start += over
        d = duration(wav)
        if i + 1 < len(events):
            room = events[i + 1][0] + LEAD + shift - GAP - start
            tempo = min(MAX_TEMPO, d / room) if 0 < room < d else 1.0
        else:
            tempo = 1.0
        placed.append((start, tempo, wav))
        end = start + d / tempo
        spans.append((start, end))
    total = max(length + shift, end + 0.8)
    tail = total - (length + shift)

    VOICED.mkdir(parents=True, exist_ok=True)
    out = VOICED / f"{clip}.mp4"
    if lines_only:
        # The timing of a clip voiced earlier: only if the voiced file is the one this
        # script and these lines make (same length), or captions would be off.
        made = duration(out) if out.exists() else 0.0
        if abs(made - total) > 0.15:
            return f"{clip}: timing NOT written (voiced clip is {made:.1f}s, the script makes {total:.1f}s: voice it again)"
        write_lines(clip, total, spans, events)
        return f"{clip}: timing of {len(spans)} lines"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    parts = []
    for n, (start, tempo, wav) in enumerate(placed, start=1):
        cmd += ["-i", str(wav)]
        speed = f"atempo={tempo:.3f}," if tempo > 1.0 else ""
        parts.append(f"[{n}:a]{speed}aresample=48000,adelay=delays={int(start * 1000)}:all=1[a{n}]")
    mix = "".join(f"[a{n}]" for n in range(1, len(placed) + 1))
    graph = ";".join(parts) + f";{mix}amix=inputs={len(placed)}:normalize=0:duration=longest[voice]"
    if holds or tail > 0.05:
        # The picture in pieces, each held at its end for as long as the voice needs.
        cuts = [0.0] + [t for t, _h in holds] + [length]
        pads = [h for _t, h in holds] + [tail if tail > 0.05 else 0.0]
        pieces = []
        for k in range(len(cuts) - 1):
            pad = f",tpad=stop_mode=clone:stop_duration={pads[k]:.3f}" if pads[k] > 0 else ""
            pieces.append(f"[0:v]trim=start={cuts[k]:.3f}:end={cuts[k + 1]:.3f},setpts=PTS-STARTPTS{pad}[v{k}]")
        graph += ";" + ";".join(pieces) + ";" + "".join(f"[v{k}]" for k in range(len(pieces))) \
            + f"concat=n={len(pieces)}:v=1:a=0[v]"
        cmd += ["-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-filter_complex", graph, "-map", "0:v", "-c:v", "copy"]
    cmd += ["-map", "[voice]", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-t", f"{total:.2f}", str(out)]
    subprocess.run(cmd, check=True)
    # A voice track that doesn't start at 0, or barely exists, is a broken file: say so.
    probe = run("ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=start_time,duration",
                "-of", "csv=p=0", str(out)).strip().split(",")
    if len(probe) < 2 or float(probe[0] or 0) > 0.5 or float(probe[1] or 0) < 1.0:
        out.unlink(missing_ok=True)
        raise RuntimeError(f"the voice track came out broken ({probe}); nothing written")
    write_lines(clip, total, spans, events)
    sped =sum(1 for _s, t, _w in placed if t > 1.0)
    held = sum(h for _t, h in holds)
    return (f"{clip}: {len(placed)} lines from {script.parent.name}, {length:.1f}s → {total:.1f}s"
            + (f", picture held {len(holds)}× ({held:.1f}s)" if holds else "")
            + (f", end held {tail:.1f}s" if tail > 0.05 else "")
            + (f", {sped} sped up" if sped else ""))


async def main() -> None:
    key_file = os.environ.get("SONIOX_KEY_FILE", "")
    if not key_file:
        sys.exit("SONIOX_KEY_FILE: a file holding the Soniox key")
    key = Path(key_file).read_text().strip()
    args = sys.argv[1:]
    lines_only = "--lines" in args
    args = [a for a in args if a != "--lines"]
    clips = args or sorted(
        p.name for p in OUT.iterdir()
        if p.is_dir() and (p / "clip.mp4").exists() and ((p / "beats.json").exists() or (p / "parts.txt").exists())
        and p.name != "voiced" and not SKIP.search(p.name))
    CACHE.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(PARALLEL)
    report = []
    for clip in clips:
        try:
            line = await voice_clip(key, clip, sem, lines_only)
        except Exception as exc:  # one clip failing doesn't stop the rest
            line = f"{clip}: FAILED ({type(exc).__name__}: {str(exc)[:200]})"
        print(line, flush=True)
        report.append(line)
    if lines_only:
        return  # the report is about voicing: leave it as it is
    # Merge into the report: a run for a few clips keeps the others' lines.
    path = VOICED / "report.txt"
    lines = {ln.split(":", 1)[0]: ln for ln in (path.read_text().splitlines() if path.exists() else []) if ln}
    lines.update({ln.split(":", 1)[0]: ln for ln in report})
    path.write_text("\n".join(lines[k] for k in sorted(lines)) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
