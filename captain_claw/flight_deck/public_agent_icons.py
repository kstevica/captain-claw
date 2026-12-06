"""A public agent's home-screen icon: its picture as a square PNG.

A phone saving the visitor's page to its home screen takes the icon from the
page's HTML (``apple-touch-icon``, iPhone) or its install manifest (Android),
never from what the page's script sets later. So the page is served with the
agent's own: the picture its owner gave it in their deck, drawn the way the
page's avatar draws it (filling the square, on the agent's colour where it's
see-through), or its emoji on that colour.

An emoji needs a colour emoji font on the deck's machine (macOS has one; on
Linux, ``fonts-noto-color-emoji``). Without one the page draws the emoji
itself for an iPhone, and the manifest keeps the deck's icon.
"""

from __future__ import annotations

import glob
import hashlib
import io
import os
from collections import OrderedDict
from functools import lru_cache

from captain_claw.logging import get_logger

log = get_logger(__name__)

# iPhone's home screen (180), Android's launcher and splash (192, 512).
TOUCH = 180
SIZES = (TOUCH, 192, 512)
# The emoji's share of the side: inside a maskable icon's safe zone (the
# middle circle, 80% across) with its corners.
EMOJI_SHARE = 0.56
# A stored picture is a small square (the deck crops it to 192): refuse odd ones.
MAX_SIDE = 2048

_EMOJI_FONTS = (
    "/System/Library/Fonts/Apple Color Emoji.ttc",
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf",
)

_cache: OrderedDict[tuple[str, int], bytes] = OrderedDict()
_CACHE_MAX = 64


@lru_cache(maxsize=1)
def emoji_font():
    """The machine's colour emoji font at a size it draws (bitmap fonts have
    one or a few), or None."""
    from PIL import ImageFont

    found = [p for p in _EMOJI_FONTS if os.path.exists(p)]
    found += sorted(glob.glob("/usr/share/fonts/**/*[Cc]olor*[Ee]moji*.ttf", recursive=True))
    for path in found:
        for size in (160, 137, 109, 96, 64):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


def can_draw(avatar: dict) -> bool:
    """Whether :func:`render` can make this agent's icon: an image always, an
    emoji where the machine has a font for it."""
    if avatar.get("image"):
        return True
    return bool(avatar.get("emoji")) and emoji_font() is not None


def version(avatar: dict, accent: str) -> str:
    """Changes with the picture and the colour behind it (``?v=``)."""
    face = avatar.get("image") or "emoji:" + str(avatar.get("emoji") or "")
    return hashlib.sha256(f"{face}|{accent}".encode()).hexdigest()[:12]


def _rgb(accent: str) -> tuple[int, int, int]:
    a = (accent or "").lstrip("#")
    try:
        return (int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16))
    except (ValueError, IndexError):
        return (13, 148, 136)


def _mix(c: tuple[int, int, int], to: int, share: float) -> tuple[int, int, int]:
    return tuple(round(v + (to - v) * share) for v in c)  # type: ignore[return-value]


def _ground(size: int, accent: str):
    """The avatar's colour: the accent, lighter at the top left, darker at
    the bottom right (as ``.pub-avatar`` draws it)."""
    from PIL import Image

    base = _rgb(accent)
    top, bottom = _mix(base, 255, 0.10), _mix(base, 0, 0.20)
    # Top left to bottom right: the mean of a top-down and a left-right ramp.
    ramp = Image.linear_gradient("L").resize((size, size))
    diag = Image.blend(ramp, ramp.transpose(Image.Transpose.TRANSPOSE), 0.5)
    return Image.composite(Image.new("RGBA", (size, size), bottom + (255,)),
                           Image.new("RGBA", (size, size), top + (255,)), diag)


def _image_face(raw: bytes, size: int):
    from PIL import Image

    img = Image.open(io.BytesIO(raw))
    w, h = img.size
    if not w or not h or max(w, h) > MAX_SIDE:
        raise ValueError("odd picture size")
    img = img.convert("RGBA")
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _emoji_face(emoji: str, size: int):
    from PIL import Image, ImageDraw

    font = emoji_font()
    if font is None:
        raise ValueError("no emoji font")
    side = font.size * 2
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((side / 2, side / 2), emoji, font=font, anchor="mm",
                                embedded_color=True)
    box = canvas.getbbox()
    if not box:
        raise ValueError("the font has no such emoji")
    glyph = canvas.crop(box)
    target = round(size * EMOJI_SHARE)
    scale = target / max(glyph.size)
    glyph = glyph.resize((max(1, round(glyph.width * scale)), max(1, round(glyph.height * scale))),
                         Image.Resampling.LANCZOS)
    face = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    face.paste(glyph, ((size - glyph.width) // 2, (size - glyph.height) // 2), glyph)
    return face


def render(avatar: dict, raw: bytes | None, accent: str, size: int) -> bytes:
    """The icon as PNG bytes, *size* square and opaque (a home screen shows
    see-through as black). *raw*: the image's bytes for an image avatar.
    Raises ValueError when it can't be drawn."""
    if size not in SIZES:
        raise ValueError("no such size")
    key = (version(avatar, accent), size)
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return hit
    from PIL import Image

    if avatar.get("image"):
        if not raw:
            raise ValueError("no image")
        face = _image_face(raw, size)
    elif avatar.get("emoji"):
        face = _emoji_face(str(avatar["emoji"]), size)
    else:
        raise ValueError("no picture")
    icon = Image.alpha_composite(_ground(size, accent), face).convert("RGB")
    out = io.BytesIO()
    icon.save(out, format="PNG", optimize=True)
    data = out.getvalue()
    _cache[key] = data
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return data
