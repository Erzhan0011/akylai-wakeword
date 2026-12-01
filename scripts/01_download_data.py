"""Download the wake-word datasets from Hugging Face and unpack them into wav clips + metadata.csv.

Needs a Hugging Face token with access to the (gated/private) repos:
    export HF_TOKEN=hf_xxx            # Colab: os.environ["HF_TOKEN"] = "hf_xxx"
    python scripts/01_download_data.py                       # all default datasets you have access to
    python scripts/01_download_data.py --datasets Simonlob/Wake_word_Akylai
    python scripts/01_download_data.py --local-dir /path/to/wavs --label 0 --kind negative   # add own wavs

Labels are taken from a `label` column when present; otherwise guessed from the parquet path
(positive* -> 1, negative/confusable/musan/podcast -> 0, background* -> noise pool).
"""
import _common  # noqa: F401
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from akylai import audio as A
from akylai.config import CLIPS_DIR, DATA_DIR, ensure_dirs
from akylai.dataset import META, load_meta, save_meta

DEFAULT_DATASETS = {
    # repo id                                                 : real recordings?
    "KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2": 0,   # 34.8k, mostly TTS
    "Simonlob/Wake_word_Akylai": 1,                                     # ~1.6k live voices (gated)
    "kyrgyz-ai/AkylAi_Wake_Word_V4_Dataset": 0,                         # private: confusables, podcasts, MUSAN
}
TEXT_COLS = ("text", "word", "transcript", "sentence", "phrase")


def guess_from_path(p: str):
    s = p.lower()
    if "background" in s:
        return -1, "background"
    if "confusable" in s:
        return 0, "confusable"
    if "musan" in s or "podcast" in s or "negative" in s:
        return 0, "negative"
    if "positive" in s:
        return 1, "positive"
    return None, None


def split_from_path(p: str):
    s = p.lower()
    for key, val in (("test", "test"), ("val", "val"), ("dev", "val"), ("train", "train")):
        if re.search(rf"(^|[/_\-.]){key}", s):
            return val
    return None


def unpack_parquet(pq_path: Path, repo: str, rel_name: str, real: int, rows: list, max_rows: int | None,
                   quota: dict | None = None):
    """quota: {label: clips still wanted}; rows of a label whose quota is used up are skipped."""
    pf = pq.ParquetFile(pq_path)
    cols = pf.schema_arrow.names
    audio_col = next((c for c in cols if c.lower() in ("audio", "wav", "speech")), None)
    if audio_col is None:
        print(f"  skip {rel_name}: no audio column ({cols[:8]})")
        return
    g_label, g_kind = guess_from_path(rel_name)
    hint_split = split_from_path(rel_name)
    text_col = next((c for c in cols if c.lower() in TEXT_COLS), None)
    safe_repo = repo.replace("/", "__")
    stem = re.sub(r"[^\w\-]+", "_", rel_name.rsplit(".", 1)[0])
    n = 0
    for batch in pf.iter_batches(batch_size=256):
        d = batch.to_pydict()
        for i in range(len(d[audio_col])):
            if max_rows and n >= max_rows:
                return
            if quota is not None and not any(quota.values()):
                return
            label = d["label"][i] if "label" in d and d["label"][i] is not None else g_label
            if label is None:
                continue
            label = int(label)
            if quota is not None and not quota.get(label):
                continue
            a = d[audio_col][i]
            b = a.get("bytes") if isinstance(a, dict) else a
            if not b:
                continue
            try:
                x = A.decode_bytes(b)
            except Exception:
                continue
            if quota is not None:
                quota[label] -= 1
            if label == 1:
                kind = "positive"
            elif label == -1:
                kind = "background"
            else:
                kind = "confusable" if g_kind == "confusable" else "negative"
            rel = f"{safe_repo}/{stem}/{n:07d}.wav"
            A.save(CLIPS_DIR / rel, x)
            end = d.get("wake_word_end_ms", [None] * (i + 1))[i]
            rows.append(dict(path=rel, label=label, kind=kind, source=repo, real=real,
                             wake_end_ms=end, text=(d[text_col][i] if text_col else None),
                             split=hint_split, group=None, duration_ms=int(len(x) / 16)))
            n += 1


def download_repo_balanced(repo: str, real: int, rows: list, per_class: int):
    """Download parquet files one by one until `per_class` positives and negatives are collected
    (a small balanced start for laptops, instead of the whole multi-GB snapshot)."""
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN")
    try:
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", token=token)
                       if f.endswith(".parquet"))
    except Exception as e:
        print(f"!! cannot list {repo}: {type(e).__name__}: {str(e)[:160]}")
        return
    start = len(rows)
    quota = {1: per_class, 0: per_class}
    for f in files:
        if not any(quota.values()):
            break
        print(f"{repo}: {f}  (still need {quota[1]} positive, {quota[0]} negative)")
        local = hf_hub_download(repo, f, repo_type="dataset", token=token,
                                local_dir=str(DATA_DIR / repo.replace("/", "__")))
        unpack_parquet(Path(local), repo, f, real, rows, None, quota)
    if any(quota.values()):
        print(f"!! {repo} ran out of clips: missing {quota}")
    for r in rows[start:]:      # single-split dataset -> split by voice in 02_clean_and_split.py
        r["split"] = None


def download_repo(repo: str, real: int, rows: list, max_rows: int | None):
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN")
    try:
        local = snapshot_download(repo_id=repo, repo_type="dataset", token=token,
                                  local_dir=str(DATA_DIR / repo.replace("/", "__")),
                                  allow_patterns=["*.parquet", "*.md", "*.json"])
    except Exception as e:  # gated / private / no access
        print(f"!! cannot download {repo}: {type(e).__name__}: {str(e)[:160]}")
        return
    files = sorted(Path(local).rglob("*.parquet"))
    print(f"{repo}: {len(files)} parquet files")
    start = len(rows)
    for f in tqdm(files, desc=repo.split("/")[-1]):
        unpack_parquet(f, repo, str(f.relative_to(local)), real, rows, max_rows)
    # Keep the dataset's own split only if it really has several (e.g. train + test);
    # a train-only dataset is split by voice in 02_clean_and_split.py instead.
    if len({r["split"] for r in rows[start:]} - {None}) < 2:
        for r in rows[start:]:
            r["split"] = None


def add_local(folder: Path, label: int, kind: str, real: int, rows: list):
    for p in tqdm(sorted(folder.rglob("*")), desc=folder.name):
        if p.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
            continue
        try:
            x = A.load(p)
        except Exception:
            continue
        rel = f"local__{folder.name}/{p.stem}.wav"
        A.save(CLIPS_DIR / rel, x)
        rows.append(dict(path=rel, label=label, kind=kind, source=f"local:{folder}", real=real,
                         wake_end_ms=None, text=None, split=None, group=None, duration_ms=int(len(x) / 16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    ap.add_argument("--max-rows-per-file", type=int, default=None, help="for quick tests")
    ap.add_argument("--per-class", type=int, default=None,
                    help="balanced small start: N positives + N negatives per dataset (downloads only the files needed)")
    ap.add_argument("--local-dir", type=Path, help="add a folder of your own audio files")
    ap.add_argument("--label", type=int, default=0)
    ap.add_argument("--kind", default="negative", choices=["positive", "negative", "confusable", "background"])
    ap.add_argument("--real", type=int, default=1)
    args = ap.parse_args()
    ensure_dirs()

    rows: list = []
    if args.local_dir:
        add_local(args.local_dir, args.label, args.kind, args.real, rows)
    else:
        for repo in args.datasets:
            if args.per_class:
                download_repo_balanced(repo, DEFAULT_DATASETS.get(repo, 0), rows, args.per_class)
            else:
                download_repo(repo, DEFAULT_DATASETS.get(repo, 0), rows, args.max_rows_per_file)

    new = pd.DataFrame(rows)
    if META.exists():
        old = load_meta()
        new = pd.concat([old[~old.path.isin(new.path)] if len(new) else old, new], ignore_index=True)
    save_meta(new)
    print(new.groupby(["source", "kind"]).size().to_string())
    print("metadata ->", META)


if __name__ == "__main__":
    main()
