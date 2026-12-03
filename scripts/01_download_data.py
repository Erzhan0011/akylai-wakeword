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
import time
from pathlib import Path

# huggingface_hub defaults to a 10 s read timeout, which a slow or flaky link blows through
# constantly; the retry storm that follows can even exhaust the DNS resolver.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from akylai import audio as A
from akylai.config import CLIPS_DIR, DATA_DIR, ensure_dirs
from akylai.dataset import COLUMNS, META, load_meta, save_meta

DEFAULT_DATASETS = {
    # repo id                                                 : real recordings?
    "KaniTTS-research-team/wake-word-metadata-akylai-dataset-v2": 0,   # 34.8k, mostly TTS
    "the-cramer-project/Wake_word_Akylai": 1,                   # ~1.6k live voices (gated; moved from Simonlob/)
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


def unpack_parquet(pq_path: Path, repo: str, rel_name: str, real: int, rows: list, max_rows: int | None):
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
            a = d[audio_col][i]
            b = a.get("bytes") if isinstance(a, dict) else a
            if not b:
                continue
            try:
                x = A.decode_bytes(b)
            except Exception:
                continue
            label = d["label"][i] if "label" in d and d["label"][i] is not None else g_label
            if label is None:
                continue
            label = int(label)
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


def download_repo(repo: str, real: int, rows: list, max_rows: int | None, retries: int = 6):
    """Download one dataset. Access errors are final; network errors are retried.

    snapshot_download resumes from the half-written files it left behind, so a broken
    connection must not be treated like "no access" - that throws away gigabytes.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    token = os.environ.get("HF_TOKEN")
    local = None
    for attempt in range(1, retries + 1):
        try:
            local = snapshot_download(repo_id=repo, repo_type="dataset", token=token,
                                      local_dir=str(DATA_DIR / repo.replace("/", "__")),
                                      allow_patterns=["*.parquet", "*.md", "*.json"],
                                      max_workers=4)
            break
        except (GatedRepoError, RepositoryNotFoundError) as e:  # gated / private / no access
            print(f"!! cannot download {repo}: {type(e).__name__}: {str(e)[:160]}")
            return
        except Exception as e:  # flaky network: resume what is already on disk
            print(f".. {repo}: attempt {attempt}/{retries} failed: {type(e).__name__}: {str(e)[:120]}")
            if attempt == retries:
                print(f"!! giving up on {repo}; partial files are kept, re-run to resume")
                return
            time.sleep(min(60, 5 * 2 ** (attempt - 1)))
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


def add_local(folder: Path, label: int, kind: str, real: int, rows: list, split: str | None = None):
    old = load_meta(META) if META.exists() else pd.DataFrame(columns=COLUMNS)
    for s in old[old.path.str.startswith(f"local__{folder.name}/")].source.unique():
        if Path(s.removeprefix("local:")).resolve() != folder.resolve():
            raise SystemExit(f"a different folder named '{folder.name}' was already added ({s}); "
                             "rename this one, otherwise its clips could overwrite the old ones")
    for p in tqdm(sorted(folder.rglob("*")), desc=folder.name):
        if p.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
            continue
        try:
            x = A.load(p)
        except Exception:
            continue
        rel = f"local__{folder.name}/{p.relative_to(folder).as_posix()}"     # subfolders keep names unique
        if p.suffix != ".wav":
            rel += ".wav"                                                    # 1.mp3 -> 1.mp3.wav, not 1.wav
        A.save(CLIPS_DIR / rel, x)
        rows.append(dict(path=rel, label=label, kind=kind, source=f"local:{folder}", real=real,
                         wake_end_ms=None, text=None, split=split, group=None, duration_ms=int(len(x) / 16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    ap.add_argument("--max-rows-per-file", type=int, default=None, help="for quick tests")
    ap.add_argument("--local-dir", type=Path, help="add a folder of your own audio files")
    ap.add_argument("--label", type=int, default=0)
    ap.add_argument("--kind", default="negative", choices=["positive", "negative", "confusable", "background"])
    ap.add_argument("--real", type=int, default=1)
    ap.add_argument("--split", choices=["train", "val", "test"],
                    help="put --local-dir clips straight into this split (otherwise they need 02 / a split)")
    args = ap.parse_args()
    ensure_dirs()

    rows: list = []
    if args.local_dir:
        add_local(args.local_dir, args.label, args.kind, args.real, rows, args.split)
    else:
        for repo in args.datasets:
            download_repo(repo, DEFAULT_DATASETS.get(repo, 0), rows, args.max_rows_per_file)

    new = pd.DataFrame(rows) if rows else pd.DataFrame(columns=COLUMNS)
    if META.exists():
        old = load_meta()
        new = pd.concat([old[~old.path.isin(new.path)] if len(new) else old, new], ignore_index=True)
    if new.empty:
        print("no clips were added - nothing downloaded and no existing metadata.csv")
        return
    save_meta(new)
    print(new.groupby(["source", "kind"]).size().to_string())
    print("metadata ->", META)


if __name__ == "__main__":
    main()
