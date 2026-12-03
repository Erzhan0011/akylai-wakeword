"""Turn clips into augmented 2 s windows and then into openWakeWord features (N, 16, 96).

    python scripts/04_extract_features.py                 # train + val
    python scripts/04_extract_features.py --limit 500     # quick smoke run

Output: work/features/{train,val}_{group}.npy  (float16) for groups positive / confusable / negative / background
"""
import _common  # noqa: F401
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
from tqdm import tqdm

from akylai import audio as A
from akylai.augment import AugmentConfig, Augmenter
from akylai.cfg import load_config
from akylai.config import FEATURES_DIR, WINDOW_SAMPLES, ensure_dirs
from akylai.dataset import abs_path, load_meta
from akylai.features import FeatureExtractor

_AUG = None
_NORM = True


def _init(aug_cfg: dict, bg_files: list, seed: int, normalize: bool):
    global _AUG, _NORM
    cfg = AugmentConfig.from_dict(aug_cfg)
    _AUG = Augmenter(cfg, seed=seed + mp.current_process().pid)
    _AUG.bg_files = [Path(p) for p in bg_files] + _AUG.bg_files
    _NORM = normalize


def make_window(job) -> np.ndarray | None:
    """job = (path or None, wake_end_ms, is_positive, augment, seed)."""
    path, end_ms, is_pos, augment, seed = job
    rng = np.random.default_rng(seed)
    aug = _AUG
    if path is None:                                    # pure background window
        w = aug.background(WINDOW_SAMPLES)
        if w is None:
            return None
        w = aug.post_window(w, is_positive=False) if augment else w
    else:
        try:
            x = A.load(path)
        except Exception:
            return None
        end = None if (end_ms is None or np.isnan(end_ms)) else int(end_ms * 16)
        if end is None and not is_pos and len(x) > WINDOW_SAMPLES:
            end = int(rng.integers(WINDOW_SAMPLES, len(x) + 1))    # long negative (FLEURS ~10 s): any 2 s, not just the last
        if augment:
            factor_len = len(x)
            x = aug.pre_window(x)
            if end is not None:
                end = int(end * len(x) / max(1, factor_len))
        tail = (0, 4800) if is_pos else (0, 12000)      # positives: word ends in the last 0-300 ms
        w = A.place_in_window(x, end, tail_range=tail, rng=rng)
        if augment:
            w = aug.post_window(w, is_positive=is_pos)
    if _NORM:
        w = A.normalize_volume(w)
    return w.astype(np.float32)


def group_of(row) -> str:
    if row.label == 1:
        return "positive"
    return "confusable" if row.kind == "confusable" else "negative"


def run(split: str, jobs: list, out: Path, fe: FeatureExtractor, pool, chunk: int = 512):
    if not jobs:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16,
                                   shape=(len(jobs), 16, 96))
    n = 0
    for i in tqdm(range(0, len(jobs), chunk), desc=out.stem, unit_scale=chunk):
        wins = [w for w in pool.map(make_window, jobs[i:i + chunk], chunksize=16) if w is not None]
        if wins:
            f = fe(np.stack(wins))
            mm[n:n + len(f)] = f.astype(np.float16)
            n += len(f)
    mm.flush()
    np.save(out, np.asarray(mm[:n]))
    del mm
    out.with_suffix(".tmp.npy").unlink()
    print(f"  {out.name}: {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--limit", type=int, default=None, help="max clips per group (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()
    cfg = load_config(args.config)
    fcfg = cfg["features"]
    rounds = fcfg["rounds"]

    df = load_meta()
    noise = [str(abs_path(p)) for p in df[df.label == -1].path]
    for d in fcfg.get("extra_background_dirs", []):
        noise += [str(p) for p in Path(d).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg")]
    # long negatives (podcasts, FLEURS, MUSAN) also make good background material (TV / chatter)
    speech = [str(abs_path(p)) for p in df[(df.label == 0) & (df.duration_ms > 2500) & (df.split == "train")].path]
    # Files are picked uniformly, so 1500 speech files would drown 50 noise files (~3%).
    # Repeat the noise list until both halves are about equal -> ~50% noise, ~50% speech.
    reps = max(1, round(len(speech) / len(noise))) if noise else 1
    bg_files = noise * reps + speech
    print(f"background pool: {len(noise)} noise files (x{reps}) + {len(speech)} long speech files")
    aug_cfg = dict(cfg["augment"], rir_dirs=fcfg.get("rir_dirs", []))

    fe = FeatureExtractor()
    rng = np.random.default_rng(args.seed)
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")  # Windows has no fork
    with ctx.Pool(fcfg.get("workers", 4), initializer=_init,
                  initargs=(aug_cfg, bg_files, args.seed, fcfg["normalize_volume"])) as pool:
        for split in args.splits:
            sub = df[(df.split == split) & df.label.isin([0, 1])]
            jobs = {"positive": [], "confusable": [], "negative": [], "background": []}
            for g, part in sub.groupby(sub.apply(group_of, axis=1)):
                if args.limit:
                    part = part.sample(min(args.limit, len(part)), random_state=0)
                for r in part.itertuples():
                    if split == "train":
                        k = (rounds["positive_real"] if r.real == 1 else rounds["positive_tts"]) if g == "positive" \
                            else rounds.get(g, 1)
                    else:
                        k = 2                                    # val: 1 clean + 1 augmented copy
                    for j in range(k):
                        augment = split == "train" or j > 0
                        jobs[g].append((str(abs_path(r.path)), r.wake_end_ms, g == "positive", augment,
                                        int(rng.integers(1 << 30))))
            n_bg = fcfg["background_windows"] if split == "train" else fcfg["background_windows"] // 10
            if args.limit:
                n_bg = min(n_bg, args.limit)
            if bg_files:
                jobs["background"] = [(None, None, False, True, int(rng.integers(1 << 30))) for _ in range(n_bg)]
            for g, js in jobs.items():
                order = rng.permutation(len(js))
                run(split, [js[i] for i in order], FEATURES_DIR / f"{split}_{g}.npy", fe, pool)


if __name__ == "__main__":
    main()
