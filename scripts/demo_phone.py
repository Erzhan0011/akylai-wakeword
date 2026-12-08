"""Live test with a phone as the microphone (phone and PC on the same Wi-Fi).

    python scripts/demo_phone.py --model work/runs/akylai/akylai.onnx
    -> open https://<PC IP>:8443 on the phone, accept the certificate warning, tap Start.
    python scripts/demo_phone.py --save-as confusable   # recording mode: every utterance -> work/real_voices/phone_me/confusable/

The phone streams its mic to the PC; the PC runs the same WakeWordDetector as demo_mic.py.
HTTPS is needed because phone browsers only allow the mic on secure pages (self-signed cert in work/).
"""
import _common  # noqa: F401
import argparse
import json
import shutil
import socket
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from akylai import audio as A
from akylai.cfg import load_config
from akylai.config import CHUNK_SAMPLES
from akylai.detector import WakeWordDetector

CERT, KEY = Path("work/phone_cert.pem"), Path("work/phone_key.pem")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Акылай test</title><style>
body{font-family:sans-serif;margin:20px;background:#111;color:#eee}
button{font-size:1.4em;padding:14px 28px;border-radius:10px}
#bar{height:28px;background:#333;margin:18px 0;border-radius:6px;overflow:hidden}
#fill{height:100%;width:0;background:#4c8}
#hit{font-size:2.2em;height:1.4em;color:#fc4}
li{font-size:1.1em}</style></head><body>
<h2>Акылай wake word</h2><button id="b">Start</button>
<div id="bar"><div id="fill"></div></div><div>score <span id="s">-</span> / thr <span id="t">-</span></div>
<div id="hit"></div><div id="rec" style="color:#f66"></div><ol id="log"></ol>
<script>
let q = Promise.resolve(), hitTimer;
b.onclick = async () => {
  b.disabled = true;
  const stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
  const ctx = new (window.AudioContext || window.webkitAudioContext)({sampleRate: 16000});
  const src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1);
  proc.onaudioprocess = e => {
    const buf = new Float32Array(e.inputBuffer.getChannelData(0));
    q = q.then(() => fetch("/audio", {method: "POST", body: buf, headers: {"X-Rate": ctx.sampleRate}}))
         .then(r => r.json()).then(show).catch(() => {});
  };
  src.connect(proc); proc.connect(ctx.destination);
  b.textContent = "listening (" + ctx.sampleRate + " Hz)";
};
function show(r) {
  fill.style.width = (r.score * 100) + "%"; s.textContent = r.score.toFixed(3); t.textContent = r.thr;
  fill.style.background = r.score >= r.thr ? "#fc4" : "#4c8";
  if (r.saved !== undefined) rec.textContent = "● recording: " + r.saved + " clips saved";
  if (r.text !== undefined) {
    log.insertAdjacentHTML("afterbegin", "<li>" + new Date().toLocaleTimeString() + "  heard: «" + r.text + "» " + (r.fired ? "✅" : "❌ rejected") + "</li>");
  }
  if (r.fired) {
    hit.textContent = "АКЫЛАЙ! " + r.score.toFixed(3); if (navigator.vibrate) navigator.vibrate(200);
    if (r.text === undefined) log.insertAdjacentHTML("afterbegin", "<li>" + new Date().toLocaleTimeString() + "  " + r.score.toFixed(3) + "</li>");
    clearTimeout(hitTimer); hitTimer = setTimeout(() => hit.textContent = "", 1500);
  }
}
</script></body></html>"""


def make_cert():
    if CERT.exists() and KEY.exists():
        return
    exe = shutil.which("openssl") or "C:/Program Files/Git/usr/bin/openssl.exe"
    subprocess.run([exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365", "-subj", "/CN=akylai-demo",
                    "-keyout", str(KEY), "-out", str(CERT)], check=True, capture_output=True)


def lan_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("8.8.8.8", 80))          # no packet is sent; just picks the outgoing interface
        return s.getsockname()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model", default="work/runs/akylai/akylai.onnx")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--save-as", choices=["positive", "confusable"],
                    help="recording mode: save every utterance as this kind (say ONLY that kind of word)")
    ap.add_argument("--speaker", default="phone_me", help="-> work/real_voices/<speaker>/<kind>/ (never test_*)")
    args = ap.parse_args()
    settings = load_config(args.config)["detector"]
    if args.threshold is not None:
        settings["threshold"] = args.threshold
    settings["verifier"] = settings["verifier"] or args.verifier
    det = WakeWordDetector(args.model, **settings)
    thr = det.cfg["verifier_threshold"] if settings["verifier"] else det.cfg["threshold"]   # the gate that matters
    lock = threading.Lock()
    rest = [np.zeros(0, np.float32)]          # samples left over from the last POST (< one 80 ms step)
    rec = None
    if args.save_as:
        if det.vad is None:
            raise SystemExit("recording mode needs the VAD (detector.vad_threshold > 0)")
        if args.speaker.startswith("test_"):
            raise SystemExit("test_* speakers are test-only; recordings here are for training")
        out = Path("work/real_voices") / args.speaker / args.save_as
        out.mkdir(parents=True, exist_ok=True)
        rec = dict(out=out, speaking=0, quiet=0, peak=0.0, n=len(list(out.glob("*.wav"))))

    def record(ev, best):
        """Save the 2 s window at the end of every utterance (word end ~0.3 s before the window end)."""
        if ev["vad"] >= 0.5:
            rec.update(speaking=rec["speaking"] + 1, quiet=0, peak=max(rec["peak"], ev["score"]))
        elif rec["speaking"]:
            rec["quiet"] += 1
            rec["peak"] = max(rec["peak"], ev["score"])
            if rec["quiet"] == 4 and rec["speaking"] < 4:          # < 320 ms of speech: a click or breath, skip
                rec.update(speaking=0, quiet=0, peak=0.0)
            elif rec["quiet"] == 4:                                # 320 ms of silence: the utterance is over
                rec["n"] += 1
                name = f"{time.strftime('%H%M%S')}_{rec['n']:03d}_s{int(rec['peak'] * 100):02d}.wav"
                A.save(rec["out"] / name, det.buf.copy())
                print(f"\n   saved {args.save_as} #{rec['n']}: {name}")
                rec.update(speaking=0, quiet=0, peak=0.0)
        best["saved"] = rec["n"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self._send(PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            x = np.frombuffer(self.rfile.read(int(self.headers["Content-Length"])), np.float32)
            rate = int(float(self.headers.get("X-Rate", 16000)))
            if rate != 16000:                 # ponytail: linear resample, no anti-alias filter; fine for a live demo
                x = np.interp(np.arange(0, len(x), rate / 16000), np.arange(len(x)), x).astype(np.float32)
            best = dict(score=0.0, fired=False)
            with lock:
                x = np.concatenate([rest[0], x])
                n = len(x) // CHUNK_SAMPLES * CHUNK_SAMPLES
                rest[0] = x[n:]
                for i in range(0, n, CHUNK_SAMPLES):
                    ev = det.process(x[i:i + CHUNK_SAMPLES])
                    best["score"] = max(best["score"], ev["score"])
                    if rec is not None and ev["vad"] is not None:
                        record(ev, best)
                    if ev["text"] is not None:                  # verifier ran (accepted or not)
                        best["text"] = ev["text"]
                        print(f"\n   GigaAM heard: {ev['text']!r} -> {'ACCEPT' if ev['fired'] else 'reject'}")
                    if ev["fired"]:
                        best["fired"] = True
                        print(f"\n>>> АКЫЛАЙ! score={ev['score']:.3f} {ev['text'] or ''}")
            print(f"\r{best['score']:.3f} {'#' * int(best['score'] * 40):<40}", end="", flush=True)
            self._send(json.dumps(dict(best, thr=round(thr, 3))).encode(), "application/json")

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    make_cert()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(CERT, KEY)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    print(f"model={args.model} threshold={thr}")
    if rec:
        print(f"RECORDING: every utterance -> {rec['out']} as {args.save_as} ({rec['n']} already there)")
    print(f"open on the phone: https://{lan_ip()}:{args.port}  (accept the certificate warning, tap Start)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
