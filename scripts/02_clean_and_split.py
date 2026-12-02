"""Clean the clips and split train / val / test WITHOUT the same voice landing in train and test.

    python scripts/02_clean_and_split.py                       # clean + speaker-grouped split
    python scripts/02_clean_and_split.py --gigaam-check        # + flag mislabeled clips with GigaAM (slow, GPU)
    python scripts/02_clean_and_split.py --no-speaker          # random split (fast, optimistic scores)

Steps
  1. drop broken clips: too short, silent, positives without speech energy;
  2. (optional) GigaAM transcribes clips; positives that clearly are not «акылай» and negatives that
     clearly are «акылай» are written to reports/suspect_labels.csv and dropped with --drop-suspect;
  3. speaker grouping with ECAPA voice embeddings (speechbrain) -> group ids;
  4. split by group: dataset-provided splits are kept, other clips of those voices follow them,
     the rest goes 80/10/10.
"""
import _common  # noqa: F401
import argparse
import hashlib

import numpy as np
import pandas as pd
from tqdm import tqdm

from akylai import audio as A
from akylai.config import REPORTS_DIR, ensure_dirs
from akylai.dataset import abs_path, load_meta, save_meta


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    keep, levels = [], []
    for r in tqdm(df.itertuples(), total=len(df), desc="clean"):
        try:
            x = A.load(abs_path(r.path))
        except Exception:
            keep.append(False); levels.append(None); continue
        lvl = A.rms_db(x)
        ok = len(x) >= 0.25 * 16000 or r.label == -1
        if r.label == 1:
            ok = ok and lvl > -55 and len(x) <= 4 * 16000
        keep.append(ok); levels.append(round(lvl, 1))
    df = df.assign(rms_db=levels)
    print(f"basic clean: dropped {len(df) - sum(keep)} / {len(df)}")
    return df[keep].reset_index(drop=True)


def gigaam_check(df: pd.DataFrame, limit: int | None, drop: bool) -> pd.DataFrame:
    from akylai.verifier import GigaAMVerifier
    ver = GigaAMVerifier()
    cand = df[df.label.isin([0, 1])]
    if limit:
        cand = cand.sample(min(limit, len(cand)), random_state=0)
    rows = []
    for r in tqdm(cand.itertuples(), total=len(cand), desc="gigaam"):
        s, text = ver.score(A.load(abs_path(r.path)))
        rows.append((r.Index, s, text))
    res = pd.DataFrame(rows, columns=["idx", "asr_score", "asr_text"]).set_index("idx")
    df = df.join(res)
    suspect = ((df.label == 1) & (df.asr_score < 0.5)) | ((df.label == 0) & (df.asr_score >= 0.95))
    df[suspect].to_csv(REPORTS_DIR / "suspect_labels.csv", index=False)
    print(f"GigaAM: {int(suspect.sum())} suspect labels -> reports/suspect_labels.csv")
    if drop:
        df = df[~suspect].reset_index(drop=True)
    return df


def speaker_groups(df: pd.DataFrame, threshold: float) -> list[str]:
    """Greedy leader clustering of ECAPA embeddings (cosine). Scales to 100k clips."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    embs = []
    for r in tqdm(df.itertuples(), total=len(df), desc="voices"):
        x = torch.from_numpy(A.load(abs_path(r.path)))[None]
        with torch.no_grad():
            e = enc.encode_batch(x).squeeze().cpu().numpy()
        embs.append(e / (np.linalg.norm(e) + 1e-9))
    E = np.stack(embs).astype(np.float32)
    centroids, counts, groups = [], [], []
    for e in E:
        if centroids:
            sims = np.stack(centroids) @ e
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                counts[j] += 1
                c = centroids[j] + (e - centroids[j]) / counts[j]
                centroids[j] = c / np.linalg.norm(c)
                groups.append(f"spk{j}")
                continue
        centroids.append(e); counts.append(1); groups.append(f"spk{len(centroids) - 1}")
    print(f"speaker grouping: {len(centroids)} voice groups for {len(df)} clips")
    return groups


def assign_split(group: str, val: float, test: float) -> str:
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else ("val" if h < test + val else "train")


def assign_splits(df: pd.DataFrame, val: float, test: float) -> pd.Series:
    """Keep splits that are already set; every other clip goes where its voice already is."""
    fixed = df[df.split.isin(["train", "val", "test"])]
    by_group = fixed.groupby("group").split
    straddling = int((by_group.nunique() > 1).sum())
    if straddling:
        print(f"WARNING: {straddling} voice groups are in several splits already set in metadata.csv; "
              "kept as is, scores on those voices will be optimistic")
    home = by_group.agg(lambda s: s.value_counts().index[0]).to_dict()
    return pd.Series([s if s in ("train", "val", "test") else home.get(g) or assign_split(g, val, test)
                      for s, g in zip(df.split, df.group)], index=df.index, dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gigaam-check", action="store_true")
    ap.add_argument("--gigaam-limit", type=int, default=None)
    ap.add_argument("--drop-suspect", action="store_true")
    ap.add_argument("--no-speaker", action="store_true")
    ap.add_argument("--speaker-threshold", type=float, default=0.72)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    args = ap.parse_args()
    ensure_dirs()

    df = basic_clean(load_meta())
    if args.gigaam_check:
        df = gigaam_check(df, args.gigaam_limit, args.drop_suspect)

    speech = df.label.isin([0, 1])
    if args.no_speaker:
        print("WARNING: random split - the same voice can be in train and test, scores will be optimistic")
        df.loc[speech, "group"] = df.loc[speech, "path"]
    else:
        # no dataset name in the id: the same voice can appear in several datasets
        df.loc[speech, "group"] = speaker_groups(df[speech], args.speaker_threshold)
    df.loc[~speech, "group"] = "background"

    df.loc[speech, "split"] = assign_splits(df[speech], args.val, args.test)
    df.loc[~speech, "split"] = "train"

    save_meta(df)
    print(df[speech].groupby(["split", "kind", "real"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
