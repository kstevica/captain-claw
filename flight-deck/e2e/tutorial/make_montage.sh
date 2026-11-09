#!/usr/bin/env bash
# Chapter 1's montage, cut from the other chapters' takes in .out/. Six seconds
# each, faded, on 1920×1080 (a phone take centred).
#
#   make_montage.sh          the user video: an agent's answer (Ch 5), the File
#                            library (Ch 13), the Taskboard (Ch 15), the Line
#                            (Ch 16), the same agent on a phone (Ch 19)
#                            → .out/01-welcome/clip.mp4
#   make_montage.sh admin    the admin video: the Overview's checklist (Ch 3), a
#                            tier set published (Ch 4), an invitation (Ch 6), the
#                            team's archetypes (Ch 11), the audit register
#                            (Ch 16), an update's countdown (Ch 17)
#                            → .out/a01-what-an-admin-does/clip.mp4
set -euo pipefail
OUT="$(cd "$(dirname "$0")" && pwd)/.out"
if [ "${1:-user}" = admin ]; then
  NAME=a01-what-an-admin-does
  TAKES="a03-the-admin-console 15.5
a04-the-teams-models 34.1
a06-bringing-in-your-team 19.5
a11-archetypes 82.0
a16-audit 9.5
a17-updating-the-deck 17.0"
else
  NAME=01-welcome
  TAKES="05-talking-to-your-agent 31.4
13-files-data-folders 5.5
15-the-taskboard 9.6
16-the-line 15.9
19-captain-on-your-phone 25.5"
fi
mkdir -p "$OUT/$NAME/parts"
VF="scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x0a0a0b,fps=30,format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st=5.6:d=0.4"
i=0
: > "$OUT/$NAME/parts.txt"
while read -r take start; do
  i=$((i + 1))
  ffmpeg -nostdin -v error -y -ss "$start" -t 6 -i "$OUT/$take/clip.mp4" -vf "$VF" -an -c:v libx264 -preset medium -crf 20 "$OUT/$NAME/parts/$i.mp4"
  echo "file '$OUT/$NAME/parts/$i.mp4'" >> "$OUT/$NAME/parts.txt"
done <<< "$TAKES"
ffmpeg -v error -y -f concat -safe 0 -i "$OUT/$NAME/parts.txt" -c copy "$OUT/$NAME/clip.mp4"
echo "→ $OUT/$NAME/clip.mp4"
