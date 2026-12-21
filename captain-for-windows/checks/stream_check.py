"""Going live, end to end on this PC (W6; the Mac's ``captain-for-mac/checks/stream_check.py``): the app sends a
stream, ffmpeg takes it in as a streaming service would, ffprobe says what came.

    dotnet build captain-for-windows/CaptainForWindows.sln
    set CAPTAIN_FFMPEG_DIR=<a folder with ffmpeg.exe and ffprobe.exe>   (or have them on PATH)
    set PYTHONUTF8=1
    .venv\\Scripts\\python.exe captain-for-windows\\checks\\stream_check.py [path to CaptainForWindows.exe]

ffmpeg needs rtmp in it (``ffmpeg -protocols`` lists it). Nothing leaves the PC and nothing is played: the picture is
made up (or, in two runs, small windows of the check's own that show for a few seconds and never take the keyboard)
and the tone is made in memory. The stream key is a made-up one, and the certificate for the TLS run is made for the
check and thrown away with it (it never goes into Windows' certificate store). Captain's settings folder is the
check's own. Exit code 0 when every check passes.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE_DEFAULT = ROOT / "captain-for-windows/src/CaptainForWindows/bin/Debug/net10.0-windows10.0.22621.0/CaptainForWindows.exe"
KEY = "check_key_3f9a"
SECONDS = 6
results: list[dict] = []


def check(name: str, ok: bool, note: str = "") -> None:
    results.append({"check": name, "ok": bool(ok), **({"note": note} if note else {})})
    print(("PASS " if ok else "FAIL ") + name + (f" — {note}" if note and not ok else ""), flush=True)


def tool(name: str) -> str | None:
    own = os.environ.get("CAPTAIN_FFMPEG_DIR")
    if own and (Path(own) / f"{name}.exe").exists():
        return str(Path(own) / f"{name}.exe")
    return shutil.which(name)


FFMPEG, FFPROBE = tool("ffmpeg"), tool("ffprobe")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(port: int, wait: float = 8.0) -> bool:
    """Windows has no lsof: netstat lists who listens where."""
    end = time.time() + wait
    while time.time() < end:
        out = subprocess.run(["netstat", "-an", "-p", "TCP"], capture_output=True, text=True, errors="replace").stdout
        if any(f"127.0.0.1:{port} " in line and "LISTEN" in line for line in out.splitlines()):
            return True
        time.sleep(0.2)
    return False


def take_in(port: int, out: Path) -> subprocess.Popen:
    """ffmpeg as the service: takes one stream in and keeps it as it came."""
    p = subprocess.Popen([FFMPEG, "-loglevel", "error", "-y", "-listen", "1", "-timeout", "20",
                          "-i", f"rtmp://127.0.0.1:{port}/live/{KEY}", "-c", "copy", "-f", "flv", str(out)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    listening(port)
    return p


def done_taking(p: subprocess.Popen) -> None:
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()


def send(binary: str, address: str, *more: str) -> tuple[dict, str]:
    r = subprocess.run([binary, "--stream-test", address, "--key", KEY, "--seconds", str(SECONDS), *more],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=SECONDS + 60)
    try:
        return json.loads(r.stdout), r.stdout + r.stderr
    except json.JSONDecodeError:
        return {"ok": False, "error": (r.stdout + r.stderr)[-400:]}, r.stdout + r.stderr


def probe(path: Path) -> dict:
    r = subprocess.run([FFPROBE, "-v", "error", "-count_packets", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {}


def pixel(path: Path, w: int, h: int, x: int, y: int, at: float = 3.0) -> tuple[int, int, int]:
    r = subprocess.run([FFMPEG, "-loglevel", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    raw = r.stdout
    if len(raw) < w * h * 3:
        return (-1, -1, -1)
    i = (y * w + x) * 3
    return (raw[i], raw[i + 1], raw[i + 2])


def loudness(path: Path) -> float:
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace")
    for line in r.stderr.splitlines():
        if "mean_volume:" in line:
            return float(line.split("mean_volume:")[1].split("dB")[0])
    return -999.0


def streams(info: dict) -> tuple[dict, dict]:
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    return v, a


def certificate(cert: Path, key: Path) -> bool:
    """A certificate nobody signed, for this check only (in its own folder; never in Windows' store)."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        openssl = shutil.which("openssl")
        return bool(openssl) and subprocess.run(
            [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
             "-days", "1", "-subj", "/CN=localhost"], capture_output=True).returncode == 0
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
         .not_valid_after(now + datetime.timedelta(days=1))
         .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
         .sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    return True


class TLSFront(threading.Thread):
    """RTMPS as a service has it: TLS in front of the same server. The certificate is one nobody signed."""

    def __init__(self, port: int, to: int, cert: Path, key: Path):
        super().__init__(daemon=True)
        self.to = to
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(cert), str(key))
        self.ctx = ctx
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(1)
        self.sock.settimeout(SECONDS + 40)

    def run(self) -> None:
        try:
            raw, _ = self.sock.accept()
            tls = self.ctx.wrap_socket(raw, server_side=True)
            back = socket.create_connection(("127.0.0.1", self.to))
        except OSError:
            return
        finally:
            self.sock.close()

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


def main(binary: str) -> int:
    if not FFMPEG or not FFPROBE:
        print(json.dumps({"ok": False, "error": "ffmpeg and ffprobe are needed: on PATH, or in CAPTAIN_FFMPEG_DIR"}))
        return 2
    if not Path(binary).exists():
        print(json.dumps({"ok": False, "error": f"no app at {binary}: build it first"}))
        return 2
    said = ""
    with tempfile.TemporaryDirectory(prefix="captain-w6-stream-") as tmp:
        tmp = Path(tmp)
        # Captain's settings are the check's own: GoLive (--app) reads them.
        os.environ["CAPTAIN_FOR_WINDOWS_HOME"] = str(tmp / "home")

        # 1. A made-up picture and tone, as wide as the stream.
        port, out = free_port(), tmp / "plain.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live")
        said += text
        done_taking(server)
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
        check("…no picture was dropped on a line this fast", report.get("dropped") == 0, f"{report.get('dropped')} dropped")

        # 2. An upright stream: the wide picture keeps its shape, with bars above and below.
        port, out = free_port(), tmp / "upright.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live", "--size", "1080x1920")
        said += text
        done_taking(server)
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
        done_taking(server)
        mid = pixel(out, 1280, 720, 640, 400, at=4.0)
        side = pixel(out, 1280, 720, 20, 400, at=4.0)
        check("a window on the screen is in the stream, fitted with bars beside it",
              report.get("ok") is True and int(report.get("window_pictures") or 0) > 10 and max(mid) > 120 and max(side) < 24,
              f"{report.get('window_pictures')} pictures of {report.get('window')}, middle {mid}, side {side}, {report.get('window_error', '')}")

        # 3b. The stream as the app runs it: it finds its window by itself, and a second small window (standing in
        # for Captain's panel) is drawn on top in its corner.
        port, out = free_port(), tmp / "app.flv"
        server = take_in(port, out)
        report, text = send(binary, f"rtmp://127.0.0.1:{port}/live", "--app")
        said += text
        done_taking(server)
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
        if certificate(cert, key):
            port, front, out = free_port(), free_port(), tmp / "tls.flv"
            server = take_in(port, out)
            TLSFront(front, port, cert, key).start()
            report, text = send(binary, f"rtmps://127.0.0.1:{front}/live", "--trust-local")
            said += text
            done_taking(server)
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
                  str(report.get("end"))[:160])
        else:
            check("a stream goes out inside TLS as well", False, "no certificate could be made for the check (cryptography or openssl)")

        # 5. Nobody there: it ends and says why.
        report, text = send(binary, f"rtmp://127.0.0.1:{free_port()}/live")
        said += text
        check("an address nobody answers at ends the stream with the reason", report.get("ok") is False and bool(report.get("end")), str(report.get("end"))[:160])
        # 6. A check streams to this PC only.
        report, text = send(binary, "rtmp://live.example.com/app")
        said += text
        check("a check never streams anywhere but this PC", report.get("ok") is False and "this PC only" in str(report.get("error")), str(report)[:160])
        check("the stream key is never in what the app says", KEY not in said)

    failed = [r for r in results if not r["ok"]]
    print(json.dumps({"ok": not failed, "passed": len(results) - len(failed), "failed": failed}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(EXE_DEFAULT)))
