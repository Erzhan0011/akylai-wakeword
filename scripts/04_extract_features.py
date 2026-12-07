"""Turn clips into augmented 2 s windows and then into openWakeWord features (N, 16, 96).

    python scripts/04_extract_features.py                 # train + val
    python scripts/04_extract_features.py --limit 500     # quick smoke run

Output: work/features/{train,val}_{group}.npy  (float16) for groups positive / confusable / negative / background
Cache: work/features/cache/ holds each source folder's features; a rerun only computes folders whose clips or
settings changed (delete the cache folder to force a full recompute).
"""
import _common  # noqa: F401
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from tqdm import tqdm

from akylai import audio as A
from akylai.augment import AugmentConfig, Augmenter
from akylai.cfg import load_config
from akylai.config import FEATURES_DIR, WINDOW_SAMPLES, ensure_dirs
from akylai.dataset import abs_path, load_meta
from akylai.features import FeatureExtractor

_AUG = None
_NORM = True
CACHE = FEATURES_DIR / "cache"


def _init(aug_cfg: dict, bg_files: list, seed: int, normalize: bool):
    global _AUG, _NORM
    cfg = AugmentConfig.from_dict(aug_cfg)
    _AUG = Augmenter(cfg, seed=seed + mp.current_process().pid)
    _AUG.bg_files = [Path(p) for p in bg_files] + _AUG.bg_files
    _NORM = normalize


def make_window(job) -> np.ndarray | None:
    """job = (path or None, wake_end_ms, is_positive, augment, seed, fast) - fast = (p, lo, hi) or None."""
    path, end_ms, is_pos, augment, seed, fast = job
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
        if augment and fast and rng.random() < fast[0]:   # fast speech: quick «Абылай» fired v4, quick «Акылай» was missed
            n0 = len(x)
            x = resample_poly(x, 100, int(round(100 * rng.uniform(fast[1], fast[2])))).astype(np.float32)
            if end is not None:
                end = int(end * len(x) / n0)               # the word end moves with the speed-up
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


def cached(name: str, jobs: list, key: str, fe: FeatureExtractor, pool) -> np.ndarray:
    """Features of one source folder. Recomputed only when its clip list or the settings change."""
    # ponytail: keyed on paths, not audio content - if clips are rewritten under the same names (e.g. a recut),
    # delete work/features/cache/<split>__<group>__<folder>.* by hand; add file sizes to the key if that becomes common
    f, kf = CACHE / f"{name}.npy", CACHE / f"{name}.key"
    if f.exists() and kf.exists() and kf.read_text() == key:
        x = np.load(f)
        print(f"  {name}: {len(x)} (cached)")
        return x
    run("", jobs, f, fe, pool)
    if not f.exists():
        return np.zeros((0, 16, 96), np.float16)
    kf.write_text(key)
    return np.load(f)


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
    # Cache per (split, source folder, group): new data usually arrives as a new folder, so only that folder
    # is computed; the rest is reused. The key covers the clip list and every setting that changes a window.
    def fast_of(name):                                  # only that group's folders depend on it (own cache keys)
        c = fcfg.get(name)
        return (c["p"], *c["range"]) if c else None
    fast = {"confusable": fast_of("confusable_fast"), "positive": fast_of("positive_fast")}
    # per-folder settings stay out of the shared key: the copy count k is in each folder's clip list anyway
    local = ("confusable_fast", "positive_fast", "confusable_real_rounds")
    settings = json.dumps([aug_cfg, {k: v for k, v in fcfg.items() if k not in local}, args.seed, args.limit],
                          sort_keys=True, default=str)
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")  # Windows has no fork
    with ctx.Pool(fcfg.get("workers", 4), initializer=_init,
                  initargs=(aug_cfg, bg_files, args.seed, fcfg["normalize_volume"])) as pool:
        for split in args.splits:
            sub = df[(df.split == split) & df.label.isin([0, 1])]
            parts = {"positive": [], "confusable": [], "negative": [], "background": []}
            for g, part in sub.groupby(sub.apply(group_of, axis=1)):
                if args.limit:
                    part = part.sample(min(args.limit, len(part)), random_state=0)
                for folder, fpart in part.groupby(part.path.str.split(r"[\\/]", regex=True).str[0]):
                    clips = []
                    for r in fpart.sort_values("path").itertuples():
                        if split == "train":
                            k = (rounds["positive_real"] if r.real == 1 else rounds["positive_tts"]) \
                                if g == "positive" else rounds.get(g, 1)
                            if g == "confusable" and r.real == 1:      # real people's look-alikes: rare, upweight
                                k = fcfg.get("confusable_real_rounds", k)
                        else:
                            k = 2                                # val: 1 clean + 1 augmented copy
                        clips.append((r.path, None if pd.isna(r.wake_end_ms) else float(r.wake_end_ms), k))
                    gfast = fast.get(g) if split == "train" else None
                    key = hashlib.sha1((settings + json.dumps(clips) + (json.dumps(gfast) if gfast else "")).encode()).hexdigest()
                    crng = np.random.default_rng(int(key[:12], 16))
                    jobs = [(str(abs_path(p)), np.nan if e is None else e, g == "positive", split == "train" or j > 0,
                             int(crng.integers(1 << 30)), gfast) for p, e, k in clips for j in range(k)]
                    parts[g].append(cached(f"{split}__{g}__{folder}", jobs, key, fe, pool))
            n_bg = fcfg["background_windows"] if split == "train" else fcfg["background_windows"] // 10
            if args.limit:
                n_bg = min(n_bg, args.limit)
            if bg_files:
                key = hashlib.sha1(f"{settings}{n_bg}{len(bg_files)}".encode()).hexdigest()
                crng = np.random.default_rng(int(key[:12], 16))
                jobs = [(None, None, False, True, int(crng.integers(1 << 30)), None) for _ in range(n_bg)]
                parts["background"].append(cached(f"{split}__background", jobs, key, fe, pool))
            for g, ps in parts.items():
                if not ps:
                    continue
                x = np.concatenate(ps)
                np.save(FEATURES_DIR / f"{split}_{g}.npy", x[rng.permutation(len(x))])
                print(f"{split}_{g}: {len(x)}")


if __name__ == "__main__":
    main()
