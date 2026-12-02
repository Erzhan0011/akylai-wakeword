"""Compare models on the held-out test set, clean and under stress ('злой тест').

    python scripts/06_evaluate.py --models work/runs/gru_v1/akylai.onnx            # + both baselines
    python scripts/06_evaluate.py --models work/runs/*/akylai.onnx --verifier      # + GigaAM second stage
    python scripts/06_evaluate.py --real-only                                       # only live recordings

For every model and condition:
  recall      share of «акылай» test clips that fire (at the model's own threshold)
  fa_conf     share of confusable words (кулай, алтынай...) that fire
  fa_neg      share of other negatives that fire
  rec@fa1%    recall when the threshold is set so that only 1% of all negatives fire (threshold-free comparison)
  fa/hour     firings per hour on a long stream of non-wake-word audio
Writes work/reports/<time>/summary.md and scores.csv.
"""
import _common  # noqa: F401
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from akylai import audio as A
from akylai.augment import Augmenter, stress_conditions
from akylai.baselines import CRNNBaseline, OWWBaseline
from akylai.cfg import load_config
from akylai.config import CHUNK_SAMPLES, MODELS_DIR, REPORTS_DIR
from akylai.dataset import abs_path, load_meta
from akylai.detector import WakeWordDetector
from akylai.metrics import auc, recall_at_fa


def load_models(paths, cfg, use_baselines, verifier):
    models = {}
    if use_baselines:
        if (MODELS_DIR / "baseline_crnn.pth").exists():
            models["baseline_crnn (колонка)"] = CRNNBaseline()
        if (MODELS_DIR / "baseline_oww.onnx").exists():
            models["baseline_oww (akylai_real)"] = OWWBaseline(vad_threshold=0)
    det_cfg = {k: v for k, v in cfg["detector"].items() if k != "verifier"}
    for p in paths:
        p = Path(p)
        name = p.parent.name if p.name == "akylai.onnx" else p.stem
        models[name] = WakeWordDetector(p, verifier=False, **det_cfg)
        if verifier is not None:
            models[name + " + GigaAM"] = WakeWordDetector(p, verifier_model=verifier, **dict(det_cfg, verifier=True))
    return models


def long_stream(df: pd.DataFrame, minutes: float, rng) -> np.ndarray:
    """Non-wake-word audio for the false-alarms-per-hour test: test negatives glued together with short gaps
    (plus any long background/negative recordings in the test split)."""
    parts, total = [], 0
    target = int(minutes * 60 * 16000)
    pool = df[(df.label == 0) | (df.label == -1)].sample(frac=1, random_state=0)
    while total < target and len(pool):
        for r in pool.itertuples():
            x = A.load(abs_path(r.path))
            gap = np.zeros(int(rng.uniform(0.1, 0.8) * 16000), np.float32)
            parts += [x, gap]
            total += len(x) + len(gap)
            if total >= target:
                break
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def model_threshold(m) -> float:
    return float(m.cfg["threshold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of stress conditions")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--max-clips", type=int, default=2000, help="per class, to bound runtime")
    ap.add_argument("--stream-minutes", type=float, default=30)
    ap.add_argument("--verifier", action="store_true", help="also evaluate the GigaAM second stage")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)

    paths = [p for pat in args.models for p in sorted(glob.glob(pat))]
    ver = None
    if args.verifier:
        from akylai.verifier import GigaAMVerifier
        ver = GigaAMVerifier(accept_score=cfg["detector"]["verifier_accept"])
    models = load_models(paths, cfg, not args.no_baselines, ver)

    df = load_meta()
    test = df[(df.split == args.split) & df.label.isin([0, 1])]
    if args.real_only:
        test = test[test.real == 1]
    parts = []
    for (lab, kind), g in test.groupby(["label", "kind"]):
        parts.append(g.sample(min(len(g), args.max_clips), random_state=0))
    test = pd.concat(parts)
    print(test.groupby(["label", "kind"]).size().to_string())
    clips = {r.path: A.load(abs_path(r.path)) for r in tqdm(test.itertuples(), total=len(test), desc="load")}

    bg_files = [str(abs_path(p)) for p in df[(df.label == -1)].path]
    conds = stress_conditions()
    if args.conditions:
        conds = {k: v for k, v in conds.items() if k in args.conditions}

    rows = []
    for cname, ccfg in conds.items():
        aug = Augmenter(ccfg, seed=123)
        aug.bg_files = [Path(p) for p in bg_files]
        if cname.startswith("background") and not aug.bg_files:
            continue
        rng = np.random.default_rng(7)
        variants = {}
        for p, x in clips.items():          # the same distorted audio for every model
            padded = np.concatenate([np.zeros(8000, np.float32), x, np.zeros(4800, np.float32)])
            variants[p] = aug.post_window(padded) if cname != "clean" else padded
        for mname, m in models.items():
            t0 = time.time()
            for r in tqdm(test.itertuples(), total=len(test), desc=f"{cname} | {mname}", leave=False):
                x = variants[r.path]
                s1 = m.clip_score(x, use_vad=True) if hasattr(m, "vad") else m.clip_score(x)
                final, text = s1, None
                if getattr(m, "verifier", None) is not None and s1 >= m.cfg["verifier_threshold"]:
                    asr, text = m.verifier.score(x)
                    final = 1.0 if asr >= m.cfg["verifier_accept"] else 0.0
                elif getattr(m, "verifier", None) is not None:
                    final = 0.0
                rows.append(dict(condition=cname, model=mname, path=r.path, label=r.label, kind=r.kind,
                                 real=r.real, score=final, stage1=s1, asr_text=text))
            print(f"  {cname:16s} {mname:32s} {time.time() - t0:6.1f}s")

    sc = pd.DataFrame(rows)
    summary = []
    for (cname, mname), g in sc.groupby(["condition", "model"], sort=False):
        m = models[mname]
        thr = 0.5 if getattr(m, "verifier", None) is not None else model_threshold(m)
        pos, neg = g[g.label == 1].score.values, g[g.label == 0].score.values
        conf = g[(g.label == 0) & (g.kind == "confusable")].score.values
        oth = g[(g.label == 0) & (g.kind != "confusable")].score.values
        summary.append(dict(condition=cname, model=mname, threshold=round(thr, 3),
                            recall=(pos >= thr).mean() if len(pos) else np.nan,
                            fa_conf=(conf >= thr).mean() if len(conf) else np.nan,
                            fa_neg=(oth >= thr).mean() if len(oth) else np.nan,
                            **{"rec@fa1%": recall_at_fa(pos, neg, 0.01)[0],
                               "rec@fa5%": recall_at_fa(pos, neg, 0.05)[0]},
                            auc=auc(pos, neg)))
    summ = pd.DataFrame(summary)

    # false alarms per hour on a long stream (clean condition, stage 1 + stage 2)
    stream = long_stream(df[df.split == args.split], args.stream_minutes, np.random.default_rng(1))
    hours = len(stream) / 16000 / 3600
    fah = {}
    if hours > 0:
        seg = 60 * 16000
        for mname, m in models.items():
            n = sum(stream_triggers(m, stream[i:i + seg]) for i in range(0, len(stream), seg))
            fah[mname] = n / hours
        summ["fa/hour"] = summ.model.map(fah).where(summ.condition == "clean")

    out = REPORTS_DIR / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    sc.to_csv(out / "scores.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    fmt = summ.copy()
    for c in ["recall", "fa_conf", "fa_neg", "rec@fa1%", "rec@fa5%", "auc"]:
        fmt[c] = (fmt[c] * 100).round(1)
    if "fa/hour" in fmt:
        fmt["fa/hour"] = fmt["fa/hour"].round(2)
    md = [f"# Evaluation {out.name}", "", f"test clips: {len(test)} | stream: {hours * 60:.1f} min", "",
          "recall / fa_* / rec@fa* / auc in %", "", fmt.to_markdown(index=False)]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print("->", out)


def stream_triggers(m, seg: np.ndarray) -> int:
    """Firings on one stream segment, with the same patience / refractory rules as the live detector.
    With a verifier, every stage-1 candidate is checked by GigaAM."""
    use_vad = hasattr(m, "vad")
    scores = m.clip_scores(seg, use_vad=use_vad, tail_s=0.0) if use_vad else m.clip_scores(seg, tail_s=0.0)
    ver = getattr(m, "verifier", None)
    gate = m.cfg["verifier_threshold"] if ver is not None else model_threshold(m)
    win = getattr(m, "BUFFER", 32000)
    pad = np.concatenate([np.zeros(win - CHUNK_SAMPLES, np.float32), seg])
    refr = int(m.cfg.get("refractory_s", 1.5) * 16000 / CHUNK_SAMPLES)
    n, run, cool = 0, 0, 0
    for i, s in enumerate(scores):
        if cool > 0:
            cool -= 1
        run = run + 1 if s >= gate else 0
        if run >= int(m.cfg.get("patience", 1)) and cool == 0:
            ok = True
            if ver is not None:
                end = win + i * CHUNK_SAMPLES
                w = pad[max(0, end - 32000):end]
                ok = ver.score(w)[0] >= m.cfg["verifier_accept"]
            n += int(ok)
            run, cool = 0, (refr if ok else 3)
    return n


if __name__ == "__main__":
    main()
