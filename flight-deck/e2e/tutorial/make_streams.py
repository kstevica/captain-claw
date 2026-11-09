"""The voiced chapters joined into one video per series, with YouTube chapters.

    python make_streams.py [user|admin ...]      (default: both)

Takes .out/voiced/<clip>.mp4 (voice_over.py) in chapter order. Every clip is
brought to one format first, 1920×1080 at 30 fps (a phone take centred on a dark
frame), AAC 48 kHz stereo, so the joined file plays straight through. Writes:

    .out/streams/<video>.mp4        the whole series
    .out/streams/<video>.txt        what YouTube needs: title options, the description
                                    (its chapter times come from the files themselves,
                                    then links and hashtags) and the tags; copied to
                                    docs/tutorial/youtube-<video>.txt
    .out/streams/<video>.srt        English captions of the narration, timed from each
                                    clip's .lines.json (voice_over.py); copied to
                                    docs/tutorial/youtube-<video>.srt

A chapter recorded in several takes (02 and 02b, 17 and 17b…) is one chapter,
starting at its first take. Titles are the first line of each chapter's
synopsis.md. The voiced clips are left as they are.
"""

from __future__ import annotations

import json
import os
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

# What YouTube uses to find a video: the title (≤100 characters, about 60 show in
# search), the description's first two lines (shown before "more", so they carry the
# words people search for), the chapters, the tags (≤500 characters) and hashtags
# (the first three show above the title; more than 15 and YouTube ignores them all).
# The other video's link: YT_USER_URL / YT_ADMIN_URL, once it's uploaded.
LINKS = (
    "▶ Try Captain\n"
    "Website: https://captain-claw.com\n"
    "Desktop app for Mac and Windows: https://captain-claw.com/download\n"
    "On a server: pip install captain-claw\n"
    "Docs: https://captain-claw.com/docs\n"
    "Source code (MIT licence): https://github.com/kstevica/captain-claw"
)
DEMO = "The people, companies and data in this video are made up for the demo."
JUMP = "Each chapter stands on its own: click a timestamp to jump to the part you need."

META = {
    "user": {
        "titles": [
            "Self-Hosted AI Agents for Your Team: Full Captain Tutorial",
            "AI Agents That Do Real Work: The Complete Captain Guide",
            "Open-Source AI Agent Platform for Teams: Captain Step by Step",
        ],
        "lead": (
            "Self-hosted AI agents for your whole team: the complete, hands-on guide to Captain, the open-source "
            "agent platform. Agents that research, write documents, handle email and calendars and run scheduled "
            "jobs, and you can check every step they took. Works with Claude, GPT, Gemini, DeepSeek, OpenRouter "
            "or 100% local models through Ollama."
        ),
        "body": (
            "Follow Maya, a consultant at Northwind Advisory, from her first sign-in to a team of agents she can "
            "rely on. She creates an agent and talks to it, lines up work in the queue, teaches it her way of "
            "working and gives it an exam on her own documents, connects Gmail, Google Calendar or Outlook, "
            "reaches her agents from Telegram, WhatsApp, her phone, Chrome and Claude Desktop, and checks every "
            "task on the Taskboard and in Activity. At the end, real coding agents like Claude Code and Codex "
            "build her a custom tool through Crew."
        ),
        "other": ("admin", "Running Captain for your team? The admin guide: {url}"),
        "hashtags": ["AIAgents", "SelfHosted", "OpenSource", "Ollama", "LocalLLM", "AIAutomation",
                     "ClaudeCode", "CaptainClaw"],
        "tags": [
            "self-hosted AI agents", "AI agents for teams", "open source AI agents", "AI agent platform",
            "AI agent tutorial", "multi-agent", "AI assistant for business", "self-hosted ChatGPT alternative",
            "Ollama", "local LLM", "Claude", "GPT", "Gemini", "DeepSeek", "AI email assistant",
            "AI automation", "Claude Code", "Codex", "MCP", "Telegram bot", "AI agents", "AI for consultants",
            "Gmail AI agent", "WhatsApp AI", "agent memory", "Captain AI agents", "Captain Claw",
        ],
    },
    "admin": {
        "titles": [
            "Set Up Self-Hosted AI Agents for Your Team: Captain Admin Guide",
            "Run Your Team's Own AI Agent Platform: The Captain Admin Tutorial",
            "Self-Hosted AI for Small Business: Users, Limits, Keys and Audit",
        ],
        "lead": (
            "Set up and run self-hosted AI agents for your whole team: the complete admin guide to Captain, the "
            "open-source agent platform. Install the deck, share your AI model keys, invite people, set usage "
            "limits and spending, connect Google Workspace, Microsoft 365, Telegram and MCP tools, and audit "
            "everything the agents do."
        ),
        "body": (
            "Lena, the operations lead at Northwind Advisory, a small consulting firm, runs the deck from the first "
            "install to the first update. She starts the deck, picks the team's models in one place, brings people "
            "in by email and looks after their accounts, sets plans and daily limits, gives every agent a common "
            "start with company archetypes, shares tools and keys, decides who may use coding agents, checks the "
            "tamper-evident audit register and updates the deck from the console. Two bonus chapters connect "
            "decks with BotPort and show the admin-only extras."
        ),
        "other": ("user", "For the people on your team, the user guide: {url}"),
        "hashtags": ["AIAgents", "SelfHosted", "AIForBusiness", "OpenSource", "SysAdmin", "Ollama",
                     "GoogleWorkspace", "CaptainClaw"],
        "tags": [
            "self-hosted AI", "AI agents for business", "deploy AI agents", "AI agent platform",
            "open source AI agents", "AI for small business", "AI admin guide", "multi-user AI",
            "AI usage limits", "Google Workspace", "Microsoft 365", "Telegram bot", "MCP server", "audit log",
            "Ollama", "Claude", "OpenAI", "self-hosted ChatGPT alternative", "AI governance", "AI cost control",
            "team AI deployment", "Google OAuth setup", "AI for consultancies", "Captain AI agents", "Captain Claw",
        ],
    },
}


def tags_length(tags: list[str]) -> int:
    """As YouTube counts the Tags box: a tag with a space is quoted, and commas count."""
    return sum(len(t) + (2 if " " in t else 0) for t in tags) + len(tags) - 1


def youtube_text(video: str, chapters: list[tuple[float, str]], total: float) -> str:
    """Title options, the description to paste (chapters included) and the tags."""
    meta = META[video]
    long = total >= 3600
    other, line = meta["other"]
    url = os.environ.get(f"YT_{other.upper()}_URL") or f"[paste the {other} video's link here]"
    description = "\n".join([
        meta["lead"], "", meta["body"], "", JUMP, "", "Chapters:",
        *(f"{stamp(at, long)} {name}" for at, name in chapters),
        "", LINKS, "", line.format(url=url), "", DEMO, "",
        " ".join(f"#{h}" for h in meta["hashtags"]),
    ])
    for title in meta["titles"]:
        assert len(title) <= 100, title
    assert len(description) <= 5000, f"{video}: description is {len(description)} characters"
    assert tags_length(meta["tags"]) <= 500, f"{video}: tags are {tags_length(meta['tags'])} characters"
    assert len(meta["hashtags"]) <= 15
    return "\n".join([
        "=== TITLE ===", meta["titles"][0], "", "Other options:", *(f"- {t}" for t in meta["titles"][1:]), "",
        "=== DESCRIPTION ===", description, "",
        "=== TAGS (the Tags box, under Show more) ===", ", ".join(meta["tags"]), "",
    ])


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


# Captions: at most two lines of LINE characters on screen at once, as the usual
# subtitle guidelines have it. A narration line that doesn't fit is cut in two, at
# the end of a sentence nearest its middle, else at a comma or colon, else at a
# space, and again until every piece fits; its time is shared out by length.
LINE = 42


def fits(text: str) -> bool:
    return len(text) <= LINE or any(
        ch == " " and i <= LINE and len(text) - i - 1 <= LINE for i, ch in enumerate(text))


def pieces(text: str) -> list[str]:
    if fits(text):
        return [text]
    for pattern in (r"(?<=[.!?…])\s+", r"(?<=[,;:])\s+", r"\s+"):
        cuts = list(re.finditer(pattern, text))
        if cuts:
            cut = min(cuts, key=lambda m: abs(m.start() - len(text) / 2))
            return pieces(text[:cut.start()]) + pieces(text[cut.end():])
    return [text]  # one very long word


def two_lines(text: str) -> str:
    """Break where both lines fit, after a full stop or comma if there's one, else nearest the middle."""
    if len(text) <= LINE or " " not in text:
        return text
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    fits = [i for i in spaces if i <= LINE and len(text) - i - 1 <= LINE] or spaces
    after_mark = [i for i in fits if text[i - 1] in ".!?,;:"]
    best = min(after_mark or fits, key=lambda i: abs(i - len(text) / 2))
    return text[:best] + "\n" + text[best + 1:]


def srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def captions(parts: list[Path], offsets: list[float]) -> str | None:
    """The whole video's narration as SRT, from each voiced clip's <clip>.lines.json."""
    cues: list[tuple[float, float, str]] = []
    missing = []
    for part, offset in zip(parts, offsets):
        timing = VOICED / f"{part.stem}.lines.json"
        if not timing.exists():
            missing.append(part.stem)
            continue
        for line in json.loads(timing.read_text())["lines"]:
            at, chunks = line["start"], pieces(line["text"])
            per_char = (line["end"] - line["start"]) / sum(len(c) for c in chunks)
            for chunk in chunks:
                cues.append((offset + at, offset + at + per_char * len(chunk), chunk))
                at += per_char * len(chunk)
    if missing:
        print(f"  no captions: no timing for {', '.join(missing)} (python voice_over.py --lines)", flush=True)
        return None
    cues.sort()
    out = []
    for n, (start, end, text) in enumerate(cues, start=1):
        if n < len(cues):
            end = min(end, cues[n][0] - 0.001)  # never two cues on screen at once
        out.append(f"{n}\n{srt_time(start)} --> {srt_time(end)}\n{two_lines(text)}\n")
    return "\n".join(out)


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
    t, chapters, seen, offsets = 0.0, [], set(), []
    for (_key, folder, _path), part in zip(clips, parts):
        if folder not in seen:
            seen.add(folder)
            chapters.append((t, title_of(folder, video)))
        offsets.append(t)
        t += duration(part)
    listing = work / "parts.txt"
    names = "".join(f"file '{p}'\n" for p in parts)
    if not listing.exists() or listing.read_text() != names:
        listing.write_text(names)
    out = STREAMS / f"{video}.mp4"
    # Join again only when a part changed (or the list did): the text alone is quick to redo.
    if not out.exists() or any(p.stat().st_mtime > out.stat().st_mtime for p in [*parts, listing]):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                        str(listing), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    total = duration(out)

    text = youtube_text(video, chapters, total)
    (STREAMS / f"{video}.txt").write_text(text)
    (DOCS / f"youtube-{video}.txt").write_text(text)
    srt = captions(parts, offsets)
    if srt:
        (STREAMS / f"{video}.srt").write_text(srt)
        (DOCS / f"youtube-{video}.srt").write_text(srt)
    return f"{video}: {len(parts)} clips, {len(chapters)} chapters, {stamp(total, True)} → {out}"


if __name__ == "__main__":
    for video in sys.argv[1:] or ["user", "admin"]:
        print(build(video), flush=True)
