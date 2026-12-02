"""Find what the model wrongly fires on in long audio, and turn it into new hard negatives.

    python scripts/07_mine_false_positives.py --model work/runs/gru_v1/akylai.onnx --audio-dir /data/kyrgyz_podcasts
    python scripts/07_mine_false_positives.py --model ... --audio-dir ... --gigaam      # let GigaAM judge each hit

Without --gigaam every hit is assumed to be a false alarm (only use audio that never says «акылай»).
With --gigaam each hit is transcribed: clear non-wake-word hits -> new negatives; hits that GigaAM hears
as «акылай» go to reports/mined_possible_positives/ for you to listen to (they may be real).
New negatives are added to metadata.csv (split=train, kind=confusable) -> re-run 04 and 05.
"""
import _common  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from akylai import audio as A
from akylai.config import CHUNK_SAMPLES, CLIPS_DIR, REPORTS_DIR, WINDOW_SAMPLES
from akylai.dataset import META, abs_path, load_meta, save_meta
from akylai.detector import WakeWordDetector

EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio-dir", type=Path, help="long recordings without the wake word (podcasts, TV, music)")
    ap.add_argument("--from-metadata", action="store_true", help="scan train negatives/background clips instead")
    ap.add_argument("--threshold", type=float, default=0.3, help="low on purpose: catch near-misses too")
    ap.add_argument("--max-hits", type=int, default=5000)
    ap.add_argument("--gigaam", action="store_true")
    args = ap.parse_args()

    det = WakeWordDetector(args.model, vad_threshold=0.0, verifier=False)
    ver = None
    if args.gigaam:
        from akylai.verifier import GigaAMVerifier
        ver = GigaAMVerifier()

    if args.audio_dir:
        files = [p for p in sorted(args.audio_dir.rglob("*")) if p.suffix.lower() in EXTS]
    else:
        df = load_meta()
        files = [abs_path(p) for p in df[(df.split == "train") & (df.label.isin([0, -1]))].path]

    out_neg = CLIPS_DIR / "mined"
    out_pos = REPORTS_DIR / "mined_possible_positives"
    out_pos.mkdir(parents=True, exist_ok=True)
    rows, n_pos = [], 0
    for f in tqdm(files, desc="scan"):
        try:
            x = A.load(f)
        except Exception:
            continue
        seg = 60 * 16000
        for s0 in range(0, len(x), seg):
            part = x[s0:s0 + seg]
            sc = det.clip_scores(part, use_vad=False, tail_s=0.0)
            pad = np.concatenate([np.zeros(WINDOW_SAMPLES - CHUNK_SAMPLES, np.float32), part])
            i = 0
            while i < len(sc):
                if sc[i] >= args.threshold:
                    j = i + int(np.argmax(sc[i:i + 10]))                 # local peak
                    end = WINDOW_SAMPLES + j * CHUNK_SAMPLES
                    w = pad[end - WINDOW_SAMPLES:end]
                    text, keep_neg = None, True
                    if ver is not None:
                        asr, text = ver.score(w)
                        if asr >= 0.84:
                            A.save(out_pos / f"{f.stem}_{s0 + j}.wav", w)
                            n_pos += 1
                            keep_neg = False
                        elif asr >= 0.7:
                            keep_neg = False                          # unsure -> skip
                    if keep_neg:
                        rel = f"mined/{f.stem}_{s0 // 16000}_{j}.wav"
                        A.save(CLIPS_DIR / rel, w)
                        rows.append(dict(path=rel, label=0, kind="confusable", source="mined", real=1,
                                         wake_end_ms=None, text=text, split="train", group="mined",
                                         duration_ms=len(w) // 16, mined_score=float(sc[j])))
                    i = j + 19                                         # refractory ~1.5 s
                else:
                    i += 1
            if len(rows) >= args.max_hits:
                break
        if len(rows) >= args.max_hits:
            break

    if rows:
        df = load_meta() if META.exists() else pd.DataFrame()
        save_meta(pd.concat([df, pd.DataFrame(rows)], ignore_index=True))
    print(f"new hard negatives: {len(rows)}  | possible real «акылай» to check by ear: {n_pos} -> {out_pos}")


if __name__ == "__main__":
    main()
