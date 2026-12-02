"""Live test from the microphone.

    pip install sounddevice
    python scripts/demo_mic.py --model work/runs/gru_v1/akylai.onnx
    python scripts/demo_mic.py --model work/runs/gru_v1/akylai.onnx --verifier       # with GigaAM check
    python scripts/demo_mic.py --model work/models/baseline_oww.onnx                 # old model, to compare
"""
import _common  # noqa: F401
import argparse
import queue

import numpy as np

from akylai.cfg import load_config
from akylai.config import CHUNK_SAMPLES
from akylai.detector import WakeWordDetector


def main():
    import sounddevice as sd
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--device", type=int)
    args = ap.parse_args()
    settings = load_config(args.config)["detector"]
    if args.threshold is not None:
        settings["threshold"] = args.threshold
    settings["verifier"] = settings["verifier"] or args.verifier
    det = WakeWordDetector(args.model, **settings)
    q: queue.Queue = queue.Queue()
    print(f"listening... threshold={det.cfg['threshold']} (Ctrl+C to stop)")
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=CHUNK_SAMPLES,
                        device=args.device, callback=lambda d, *_: q.put(d[:, 0].copy())):
        while True:
            ev = det.process(q.get())
            bar = "#" * int(ev["score"] * 40)
            print(f"\r{ev['score']:.3f} {bar:<40}", end="", flush=True)
            if ev["fired"]:
                print(f"\n>>> АКЫЛАЙ! score={ev['score']:.3f} {ev['text'] or ''}")


if __name__ == "__main__":
    main()
