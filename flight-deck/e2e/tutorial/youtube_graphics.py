"""The YouTube channel's graphics, drawn in HTML and rendered at YouTube's sizes.

    python youtube_graphics.py

Writes .out/graphics/:

    banner.png             2560×1440 channel banner; everything that matters sits in
                           the 1546×423 middle that every screen shows
    avatar.png             800×800 profile picture (YouTube shows it as a circle)
    watermark.png          150×150 video watermark (transparent corners)
    thumb-user.png         1280×720 thumbnail, user video
    thumb-admin.png        1280×720 thumbnail, admin video
    check-*.png            the banner as desktop, phone and TV crop it, and the
                           avatar in its circle, to look over before uploading

Brand: the Captain Bot icon (build_support/icon.svg), Sora and Inter, the
website's dark navy with its cyan → indigo → lavender gradient; gold from the
cap for the admin video. The screenshots are cut from the joined videos
(make_streams.py), from regions with only demo data: never a deck's
"This machine" card, which shows the recording computer.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STREAMS = HERE / ".out" / "streams"
OUT = HERE / ".out" / "graphics"
SRC = OUT / "src"
ICON = (REPO / "build_support" / "icon.svg").read_text()

# (video, second, crop w:h:x:y) — regions of the 1920×1080 joined videos.
SHOTS = {
    "chat": ("user", 630, "1530:650:0:0"),         # agents on the left, an answer with a table (banner)
    "answer": ("user", 630, "880:500:650:145"),    # the answer card and the next question (thumbnail)
    "overview": ("admin", 160, "984:486:596:20"),  # the console: greeting, to-dos, four stat cards
}

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700'
         '&family=Sora:wght@700;800&display=swap" rel="stylesheet">')

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg: #090914; --text: #f4f5fb; --muted: #a3a8c3;
  --grad: linear-gradient(100deg, #67e8f9 0%, #818cf8 52%, #d8b4fe 100%);
  --gold: linear-gradient(100deg, #f8dc8a 0%, #f3cf6a 35%, #dfa93f 75%, #e9b34f 100%);
}
html, body { width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text);
  font-family: Inter, system-ui, sans-serif; -webkit-font-smoothing: antialiased; }
.display { font-family: Sora, Inter, sans-serif; }
.grad { background: var(--grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.gold { background: var(--gold); -webkit-background-clip: text; background-clip: text; color: transparent; }
.glows { position: absolute; inset: 0; pointer-events: none;
  background:
    radial-gradient(var(--g1, 900px 640px) at var(--p1, 4% -8%), rgba(34, 211, 238, 0.16), transparent 62%),
    radial-gradient(var(--g2, 900px 640px) at var(--p2, 100% 100%), rgba(167, 139, 250, 0.18), transparent 62%),
    radial-gradient(var(--g3, 700px 420px) at var(--p3, 70% 110%), rgba(249, 112, 102, 0.10), transparent 65%); }
.dots { position: absolute; inset: 0; pointer-events: none; opacity: var(--dots, 0.5);
  background-image: radial-gradient(rgba(148, 163, 184, 0.22) 1.2px, transparent 1.4px);
  background-size: var(--dot, 28px) var(--dot, 28px);
  -webkit-mask-image: radial-gradient(ellipse at 50% 50%, #000 20%, transparent 75%); }
.shot { position: absolute; border-radius: 18px; overflow: hidden; background: #0b0b12;
  border: 1.5px solid rgba(255, 255, 255, 0.14);
  box-shadow: 0 30px 80px -10px rgba(0, 0, 0, 0.75), 0 0 0 1px rgba(0, 0, 0, 0.6), 0 0 90px -20px var(--glow, rgba(129, 140, 248, 0.55)); }
.shot img { display: block; width: 100%; }
"""


def icon_svg(full_bleed: bool = False, centred: bool = False) -> str:
    svg = ICON
    if full_bleed:
        svg = svg.replace('rx="230"', 'rx="0"')
    if centred:
        # The Bot's whole height (lamp to chin) in the middle, for a round crop.
        svg = svg.replace("translate(512 622) scale(6)", "translate(512 659) scale(6)")
    return svg


def page(css: str, body: str, width: int, height: int, transparent: bool = False) -> str:
    bg = "html, body { background: transparent; }" if transparent else ""
    return (f"<!doctype html><html><head><meta charset='utf-8'>{FONTS}<style>{BASE_CSS}"
            f"html, body {{ width: {width}px; height: {height}px; }}{bg}{css}</style></head>"
            f"<body>{body}</body></html>")


def thumbnail(kind: str) -> str:
    user = kind == "user"
    shot = "answer" if user else "overview"
    accent = "grad" if user else "gold"
    badge = "Full tutorial" if user else "Admin guide"
    sub = "25 chapters · from your first sign-in to coding agents" if user else \
        "Set up and run the deck · 17 chapters"
    glow = "rgba(129, 140, 248, 0.6)" if user else "rgba(223, 169, 63, 0.5)"
    badge_bg = "var(--grad)" if user else "var(--gold)"
    shot_css = (".shot { left: 620px; top: 120px; width: 780px; transform: perspective(1600px) rotateY(-16deg) rotateX(5deg) rotateZ(-1.5deg); }"
                if user else
                ".shot { left: 600px; top: 120px; width: 800px; transform: perspective(1600px) rotateY(-16deg) rotateX(5deg) rotateZ(-1.5deg); }")
    css = f"""
    body {{ --glow: {glow}; --p1: 0% 0%; --p2: 100% 30%; --g1: 700px 520px; --g2: 760px 620px; --dots: 0.35; }}
    {shot_css}
    .fade {{ position: absolute; inset: 0; background: linear-gradient(90deg, var(--bg) 0%, rgba(9, 9, 20, 0.92) 40%, rgba(9, 9, 20, 0.15) 64%, transparent 80%); }}
    .copy {{ position: absolute; left: 64px; top: 50%; transform: translateY(-50%); width: 700px; }}
    .brand {{ display: flex; align-items: center; gap: 16px; font: 700 40px/1 Sora, sans-serif; letter-spacing: -0.02em; }}
    .brand svg {{ width: 72px; height: 72px; }}
    h1 {{ margin-top: 54px; font: 800 132px/0.94 Sora, sans-serif; letter-spacing: -0.055em; }}
    h1 span {{ display: block; font-size: 96px; letter-spacing: -0.05em; margin-top: 10px; padding-bottom: 8px; }}
    .badge {{ display: inline-block; margin-top: 40px; padding: 14px 26px 15px; border-radius: 999px; background: {badge_bg};
      color: #0b0b16; font: 800 34px/1 Sora, sans-serif; letter-spacing: -0.01em; text-transform: uppercase; }}
    .sub {{ margin-top: 22px; font: 600 26px/1.3 Inter, sans-serif; color: var(--muted); }}
    """
    body = f"""
    <div class="glows"></div><div class="dots"></div>
    <div class="shot"><img src="{shot}.png"></div>
    <div class="fade"></div>
    <div class="copy">
      <div class="brand">{icon_svg()}<span>Captain</span></div>
      <h1>AI agents<span class="{accent}">for your team</span></h1>
      <div class="badge">{badge}</div>
      <div class="sub">{sub}</div>
    </div>"""
    return page(css, body, 1280, 720)


def banner() -> str:
    # Safe area (every device): 1546×423 in the middle, x 507–2053, y 508–931.
    # Desktop shows the full width of that band; TV shows all of it.
    css = """
    body { --p1: 22% 50%; --p2: 78% 50%; --p3: 50% 90%; --g1: 1100px 700px; --g2: 1100px 700px; --g3: 900px 400px;
      --dots: 0.55; --dot: 34px; }
    .side { position: absolute; top: 470px; width: 1150px; opacity: 0.5; }
    .side.left { left: -360px; transform: perspective(2200px) rotateY(22deg) rotateZ(-2deg); --glow: rgba(34, 211, 238, 0.4); }
    .side.right { right: -300px; transform: perspective(2200px) rotateY(-22deg) rotateZ(2deg); --glow: rgba(223, 169, 63, 0.35); }
    .veil { position: absolute; inset: 0;
      background: linear-gradient(90deg, rgba(9, 9, 20, 0.2) 0%, var(--bg) 26%, var(--bg) 74%, rgba(9, 9, 20, 0.2) 100%); }
    .safe { position: absolute; left: 507px; top: 508px; width: 1546px; height: 423px;
      display: flex; align-items: center; justify-content: center; gap: 56px; }
    .safe svg { width: 220px; height: 220px; flex: none; filter: drop-shadow(0 20px 50px rgba(34, 211, 238, 0.25)); }
    h1 { font: 800 92px/1.0 Sora, sans-serif; letter-spacing: -0.05em; white-space: nowrap; }
    h1 span { display: block; padding-bottom: 6px; }
    .sub { margin-top: 24px; font: 600 33px/1.3 Inter, sans-serif; color: var(--muted); white-space: nowrap; }
    .sub b { color: var(--text); font-weight: 700; }
    """
    body = f"""
    <div class="glows"></div><div class="dots"></div>
    <div class="shot side left"><img src="chat.png"></div>
    <div class="shot side right"><img src="overview.png"></div>
    <div class="veil"></div>
    <div class="safe">
      {icon_svg()}
      <div>
        <h1>Self-hosted AI agents<span class="grad">for your whole team</span></h1>
        <div class="sub">Guides for users and admins · <b>open source</b> · captain-claw.com</div>
      </div>
    </div>"""
    return page(css, body, 2560, 1440)


def avatar() -> str:
    css = "svg { display: block; width: 800px; height: 800px; }"
    return page(css, icon_svg(full_bleed=True, centred=True), 800, 800)


def watermark() -> str:
    css = "svg { display: block; width: 150px; height: 150px; }"
    return page(css, icon_svg(), 150, 150, transparent=True)


def cut_shots() -> None:
    for name, (video, second, crop) in SHOTS.items():
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(second), "-i",
                        str(STREAMS / f"{video}.mp4"), "-frames:v", "1", "-vf", f"crop={crop}",
                        str(SRC / f"{name}.png")], check=True)


def checks() -> None:
    """The banner as each kind of screen crops it, and the avatar in its circle."""
    banner_png = OUT / "banner.png"
    for name, crop in (("desktop", "2560:423:0:508"), ("phone", "1546:423:507:508")):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(banner_png), "-vf", f"crop={crop}",
                        str(OUT / f"check-banner-{name}.png")], check=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(banner_png), "-vf", "scale=1280:-1",
                    str(OUT / "check-banner-tv.png")], check=True)


def main() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    cut_shots()
    jobs = {
        "banner": (banner(), 2560, 1440, False),
        "avatar": (avatar(), 800, 800, False),
        "watermark": (watermark(), 150, 150, True),
        "thumb-user": (thumbnail("user"), 1280, 720, False),
        "thumb-admin": (thumbnail("admin"), 1280, 720, False),
    }
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, (html, w, h, transparent) in jobs.items():
            src = SRC / f"{name}.html"
            src.write_text(html)
            tab = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
            tab.goto(src.as_uri(), wait_until="networkidle")
            tab.evaluate("document.fonts.ready")
            tab.screenshot(path=str(OUT / f"{name}.png"), omit_background=transparent)
            tab.close()
            print(f"{name}.png  {w}×{h}", flush=True)
        # The avatar as YouTube shows it: a circle.
        circle = OUT / "check-avatar-circle.html"
        circle.write_text("<body style='margin:0;background:#fff'><img src='avatar.png' "
                          "style='width:400px;height:400px;border-radius:50%;display:block'></body>")
        tab = browser.new_page(viewport={"width": 400, "height": 400})
        tab.goto(circle.as_uri(), wait_until="load")
        tab.screenshot(path=str(OUT / "check-avatar-circle.png"))
        circle.unlink()
        browser.close()
    checks()


if __name__ == "__main__":
    main()
