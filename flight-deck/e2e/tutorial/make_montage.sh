#!/usr/bin/env bash
# Chapter 1's montage, cut from the other chapters' takes in .out/: an agent's
# answer (Ch 5), the File library (Ch 13), the Taskboard (Ch 15), the Line
# (Ch 16), the same agent on a phone (Ch 19). Six seconds each, faded, on
# 1920×1080 (the phone take centred). Writes .out/01-welcome/clip.mp4.
set -euo pipefail
OUT="$(cd "$(dirname "$0")" && pwd)/.out"
mkdir -p "$OUT/01-welcome/parts"
VF="scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x0a0a0b,fps=30,format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st=5.6:d=0.4"
i=0
: > "$OUT/01-welcome/parts.txt"
while read -r take start; do
  i=$((i + 1))
  ffmpeg -v error -y -ss "$start" -t 6 -i "$OUT/$take/clip.mp4" -vf "$VF" -an -c:v libx264 -preset medium -crf 20 "$OUT/01-welcome/parts/$i.mp4"
  echo "file '$OUT/01-welcome/parts/$i.mp4'" >> "$OUT/01-welcome/parts.txt"
done <<'TAKES'
05-talking-to-your-agent 31.4
13-files-data-folders 5.5
15-the-taskboard 9.6
16-the-line 15.9
19-captain-on-your-phone 25.5
TAKES
ffmpeg -v error -y -f concat -safe 0 -i "$OUT/01-welcome/parts.txt" -c copy "$OUT/01-welcome/clip.mp4"
echo "→ $OUT/01-welcome/clip.mp4"
