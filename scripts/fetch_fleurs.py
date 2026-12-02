"""Real Kyrgyz speech (google/fleurs, ky_kg, CC-BY-4.0) -> wav files, to use as real-microphone negatives.

    python scripts/fetch_fleurs.py --n 1500                 # -> work/fleurs_ky_kg/*.wav  (downloads 2.1 GB once)
    python scripts/01_download_data.py --local-dir work/fleurs_ky_kg --label 0 --kind negative --real 1 --split train

Sentences that contain «акылай» are skipped, so every clip is a true negative.
"""
import _common  # noqa: F401
import argparse
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from akylai import audio as A
from akylai.config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    ap.add_argument("--out", default=str(ROOT / "fleurs_ky_kg"))
    args = ap.parse_args()

    path = hf_hub_download("google/fleurs", f"parquet-data/ky_kg/{args.split}-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=str(ROOT / "data" / "google__fleurs"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["audio", "transcription"], batch_size=64):
        for a, text in zip(batch.column("audio").to_pylist(), batch.column("transcription").to_pylist()):
            if n >= args.n:
                break
            if "акылай" in (text or "").lower():
                skipped += 1
                continue
            A.save(out / f"fleurs_{args.split}_{n:05d}.wav", A.decode_bytes(a["bytes"]))
            n += 1
    print(f"{n} clips -> {out} (skipped {skipped} containing «акылай»)")


if __name__ == "__main__":
    main()
