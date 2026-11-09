"""The voiced chapters joined into one video per series, with YouTube chapters.

    python make_streams.py [user|admin ...]      (default: both)

Takes .out/voiced/<clip>.mp4 (voice_over.py) in chapter order. Every clip is
brought to one format first, 1920×1080 at 30 fps (a phone take centred on a dark
frame), AAC 48 kHz stereo, so the joined file plays straight through. Writes:

    .out/streams/<video>.mp4        the whole series
    .out/streams/<video>.txt        the YouTube description, with a chapter list
                                    whose times come from the files themselves

A chapter recorded in several takes (02 and 02b, 17 and 17b…) is one chapter,
starting at its first take. Titles are the first line of each chapter's
synopsis.md. The voiced clips are left as they are.
"""

from __future__ import annotations

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DOCS = REPO / "docs" / "tutorial"
VOICED = HERE / ".out" / "voiced"
STREAMS = HERE / ".out" / "streams"
VF = ("scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x0a0a0b,"
      "fps=30,format=yuv420p,setsar=1")

INTRO = {
    "user": (
        "Captain: the complete guide for your team",
        "Captain gives everyone on your team AI agents that do real work: research, documents, email, "
        "calendars, scheduled jobs and more, on a deck your company runs itself. This series follows Maya, a "
        "consultant at Northwind Advisory, from her first sign-in to coding agents and custom tools. Each "
        "chapter stands on its own: jump to the one you need.",
    ),
    "admin": (
        "Captain for admins: setting up and running your team's deck",
        "Everything the person who runs a team's Captain deck does, from the first install to updates. "
        "Lena, Northwind Advisory's operations lead, sets up the models and keys, brings the team in, gives "
        "their agents a common start, connects Google, Microsoft, Telegram and shared tools, and keeps the deck "
        "safe and current. Each chapter stands on its own: jump to the one you need.",
    ),
}
OUTRO = (
    "Captain is open source: https://github.com/kstevica/captain-claw\n"
    "The people, companies and data in these videos are made up for the demo."
)


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def duration(path: Path) -> float:
    return float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)).strip())


def chapter_of(clip: str) -> tuple[str, str, tuple] | None:
    """(video, chapter folder, sort key) for a voiced clip name."""
    m = re.match(r"^(a)?(\d+|b\d)([a-z]?)-", clip)
    if not m:
        return None
    admin = bool(m.group(1)) or m.group(2).startswith("b")
    video = "admin" if admin else "user"
    num = m.group(2)
    hits = sorted((DOCS / video).glob(f"{num}-*/"))
    if not hits:
        return None
    # Bonuses (b1, b2) after the numbered chapters; a chapter's takes in order (02, 02b).
    order = (1, int(num[1:])) if num.startswith("b") else (0, int(num))
    return video, hits[0].name, (*order, m.group(3))


def title_of(folder: str, video: str) -> str:
    first = (DOCS / video / folder / "synopsis.md").read_text().splitlines()[0]
    name = re.sub(r"^#\s*(Admin\s+)?(\w+)\s*·\s*", "", first).strip()
    return f"Bonus: {name}" if re.match(r"^b\d", folder) else name


def stamp(seconds: float, long: bool) -> str:
    s = int(seconds)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if long else f"{m}:{sec:02d}"


def normalize(src: Path, dst: Path) -> Path:
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        # The voice ends with its last line: pad it with silence to exactly the picture's
        # length (and cut there), so the joined file's sound and picture stay together.
        # (-shortest with apad overshoots by seconds.)
        length = float(run("ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=duration",
                           "-of", "csv=p=0", str(src)).strip())
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-vf", VF, "-c:v", "libx264",
                        "-preset", "medium", "-crf", "20", "-r", "30",
                        "-af", f"aresample=async=1:first_pts=0,apad=whole_dur={length:.3f}",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", f"{length:.3f}",
                        "-movflags", "+faststart", str(dst)], check=True)
    return dst


def build(video: str) -> str:
    clips = []
    for path in VOICED.glob("*.mp4"):
        info = chapter_of(path.stem)
        if info and info[0] == video:
            clips.append((info[2], info[1], path))
    clips.sort()
    work = STREAMS / video
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(lambda c: normalize(c[2], work / c[2].name), clips))

    # Chapters: where each chapter's first take starts in the joined file.
    t, chapters, seen = 0.0, [], set()
    for (_key, folder, _path), part in zip(clips, parts):
        if folder not in seen:
            seen.add(folder)
            chapters.append((t, title_of(folder, video)))
        t += duration(part)
    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    out = STREAMS / f"{video}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    total = duration(out)

    long = total >= 3600
    title, intro = INTRO[video]
    lines = [title, "", intro, "", "Chapters:"]
    lines += [f"{stamp(at, long)} {name}" for at, name in chapters]
    lines += ["", OUTRO, ""]
    (STREAMS / f"{video}.txt").write_text("\n".join(lines))
    return f"{video}: {len(parts)} clips, {len(chapters)} chapters, {stamp(total, True)} → {out}"


if __name__ == "__main__":
    for video in sys.argv[1:] or ["user", "admin"]:
        print(build(video), flush=True)
