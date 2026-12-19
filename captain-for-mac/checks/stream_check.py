#!/usr/bin/env python3
"""Going live, end to end on this Mac: the app sends a stream, ffmpeg takes it in, ffprobe says what came.

    python3 checks/stream_check.py "$(swift build --show-bin-path)/CaptainForMac"

Needs ffmpeg and ffprobe (brew install ffmpeg). Nothing leaves the Mac and nothing is played: the picture is
made up (or, in one run, a small window of the check's own that shows for a few seconds) and the tone is made
in memory. The stream key is a made-up one.
"""
from __future__ import annotations

import json
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

KEY = "check_key_3f9a"
SECONDS = 6
results: list[dict] = []


def check(name: str, ok: bool, note: str = "") -> None:
    results.append({"check": name, "ok": bool(ok), **({"note": note} if note else {})})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(port: int, wait: float = 8.0) -> bool:
    end = time.time() + wait
    while time.time() < end:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        if str(port) in out:
            return True
        time.sleep(0.2)
    return False


def take_in(port: int, out: Path) -> subprocess.Popen:
    """ffmpeg as the service: takes one stream in and keeps it as it came."""
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-listen", "1", "-timeout", "20",
                          "-i", f"rtmp://127.0.0.1:{port}/live/{KEY}", "-c", "copy", "-f", "flv", str(out)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    listening(port)
    return p


def send(binary: str, address: str, *more: str) -> tuple[dict, str]:
    r = subprocess.run([binary, "--stream-test", address, "--key", KEY, "--seconds", str(SECONDS), *more],
                       capture_output=True, text=True, timeout=SECONDS + 45)
    try:
        return json.loads(r.stdout), r.stdout + r.stderr
    except json.JSONDecodeError:
        return {"ok": False, "error": (r.stdout + r.stderr)[-400:]}, r.stdout + r.stderr


def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {}


def pixel(path: Path, w: int, h: int, x: int, y: int, at: float = 3.0) -> tuple[int, int, int]:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    raw = r.stdout
    if len(raw) < w * h * 3:
        return (-1, -1, -1)
    i = (y * w + x) * 3
    return (raw[i], raw[i + 1], raw[i + 2])


def loudness(path: Path) -> float:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "mean_volume:" in line:
            return float(line.split("mean_volume:")[1].split("dB")[0])
    return -999.0


def streams(info: dict) -> tuple[dict, dict]:
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    return v, a


class TLSFront(threading.Thread):
    """RTMPS as a service has it: TLS in front of the same server. The certificate is one nobody signed."""

    def __init__(self, port: int, to: int, cert: Path, key: Path):
        super().__init__(daemon=True)
        self.to = to
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(cert), str(key))
        self.ctx = ctx
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(1)

    def run(self) -> None:
        try:
            raw, _ = self.sock.accept()
            tls = self.ctx.wrap_socket(raw, server_side=True)
            back = socket.create_connection(("127.0.0.1", self.to))
        except OSError:
            return

        def pump(a, b):
            try:
                while True:
                    data = a.recv(65536)
                    if not data:
                        break
                    b.sendall(data)
            except OSError:
                pass
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        t = threading.Thread(target=pump, args=(back, tls), daemon=True)
        t.start()
        pump(tls, back)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    binary = sys.argv[1]
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print(json.dumps({"ok": False, "error": "ffmpeg and ffprobe are needed (brew install ffmpeg)"}))
        return 2
    said = ""
    with tempfile.TemporaryDirectory(prefix="captain-stream-") as tmp:
        tmp = Path(tmp)

        # 1. A made-up picture and tone, as wide as the stream.
        port, out = free_port(), tmp / "plain.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live")
        said += text
        server.wait(timeout=30)
        v, a = streams(probe(out))
        check("a stream is taken in by a streaming server", report.get("ok") is True and report.get("live") is True, json.dumps(report))
        check("…as H.264 at the size and pace that were asked for",
              v.get("codec_name") == "h264" and v.get("width") == 1280 and v.get("height") == 720
              and abs(int(v.get("nb_read_packets") or 0) - SECONDS * 30) <= 24, f"{v.get('width')}x{v.get('height')}, {v.get('nb_read_packets')} pictures")
        check("…with AAC sound in stereo at 48 kHz",
              a.get("codec_name") == "aac" and a.get("sample_rate") == "48000" and a.get("channels") == 2
              and abs(int(a.get("nb_read_packets") or 0) - SECONDS * 48000 / 1024) <= 40, f"{a.get('nb_read_packets')} packets")
        vol = loudness(out)
        check("…in which the tone is heard", -30 < vol < -10, f"{vol} dB")
        r, g, b = pixel(out, 1280, 720, 640, 360)
        check("…and the picture is the one that was sent", g < 110 and (r > 30 or b > 30) and abs(r - b) > 1, f"middle is {r},{g},{b}")
        check("…no picture was dropped on a line this fast", report.get("dropped") == 0)

        # 2. An upright stream: the wide picture keeps its shape, with bars above and below.
        port, out = free_port(), tmp / "upright.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live", "--size", "1080x1920")
        said += text
        server.wait(timeout=30)
        v, _ = streams(probe(out))
        top, mid, low = pixel(out, 1080, 1920, 540, 100), pixel(out, 1080, 1920, 540, 960), pixel(out, 1080, 1920, 540, 1800)
        check("a wide picture in an upright stream keeps its shape, with dark bars above and below",
              report.get("ok") is True and v.get("width") == 1080 and v.get("height") == 1920
              and max(top) < 24 and max(low) < 24 and max(mid) > 60, f"top {top}, middle {mid}, bottom {low}")

        # 3. A window taken from the screen, as a real one is.
        port, out = free_port(), tmp / "window.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live", "--window")
        said += text
        server.wait(timeout=30)
        mid = pixel(out, 1280, 720, 640, 400, at=4.0)
        side = pixel(out, 1280, 720, 20, 400, at=4.0)
        check("a window on the screen is in the stream, fitted with bars beside it",
              report.get("ok") is True and int(report.get("window_pictures") or 0) > 10 and max(mid) > 120 and max(side) < 24,
              f"{report.get('window_pictures')} pictures of {report.get('window')}, middle {mid}, side {side}, {report.get('window_error', '')}")

        # 3b. The stream as the app runs it: it finds its window by itself, and a second small window (standing
        # in for Captain's) is drawn on top in its corner.
        port, out = free_port(), tmp / "app.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live", "--app")
        said += text
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        mid = pixel(out, 1280, 720, 500, 400, at=5.0)
        over = pixel(out, 1280, 720, 1280 - 14 - 190, 720 - 14 - 100, at=5.0)
        status = report.get("status") or []
        check("the app's own run of a stream finds the window and says how it stands",
              report.get("ok") is True and int(report.get("window_pictures") or 0) > 0 and mid[0] > 150 and mid[1] < 90
              and any("showing Stream check" in s for s in status) and any(s.startswith("Live 0:0") for s in status),
              f"middle {mid}, {status[-1:] or report}")
        check("…with the small window drawn on top in its corner", over[1] > 150 and over[0] < 110, f"corner {over}")

        # 4. The same inside TLS (rtmps), as the services ask for.
        cert, key = tmp / "c.pem", tmp / "k.pem"
        made = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                               "-days", "1", "-subj", "/CN=localhost"], capture_output=True).returncode == 0
        if made:
            port, front, out = free_port(), free_port(), tmp / "tls.flv"
            server = take_in(port, out)
            TLSFront(front, port, cert, key).start()
            report, text = send(binary, f"rtmps://127.0.0.1:{front}/live", "--trust-local")
            said += text
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
            v, a = streams(probe(out))
            check("a stream goes out inside TLS as well", report.get("ok") is True and v.get("codec_name") == "h264" and a.get("codec_name") == "aac",
                  json.dumps(report))
            # Without the word that this is a check, a certificate nobody signed is refused.
            port, front, out = free_port(), free_port(), tmp / "tls2.flv"
            server = take_in(port, out)
            TLSFront(front, port, cert, key).start()
            report, text = send(binary, f"rtmps://127.0.0.1:{front}/live")
            said += text
            server.kill()
            check("…and a certificate nobody signed is refused", report.get("ok") is False and report.get("live") is False and bool(report.get("end")),
                  str(report.get("end"))[:120])
        else:
            check("a stream goes out inside TLS as well", False, "openssl couldn't make a certificate for the check")

        # 5. Nobody there: it ends and says why.
        report, text = send(binary, f"rtmp://127.0.0.1:{free_port()}/live")
        said += text
        check("an address nobody answers at ends the stream with the reason", report.get("ok") is False and bool(report.get("end")), str(report.get("end"))[:120])
        check("the stream key is never in what the app says", KEY not in said)

    failed = [r for r in results if not r["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(results) - len(failed), "failed": failed, "checks": results}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
