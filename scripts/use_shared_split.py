"""Put the team's shared train/val/test split in place, instead of running 02_clean_and_split.py.

    python scripts/use_shared_split.py

Why: 02_clean_and_split.py recomputes the split from the voices it happens to find on this
machine, so two people who both run it end up with different test sets and their 06_evaluate
numbers cannot be compared. The split committed in splits/metadata.csv is the one the whole
team shares - copy it in and go straight to 04_extract_features.py.

The clips themselves are not in the repository (too big); download them first with
01_download_data.py. This script tells you what is still missing and how to get it.
"""
import _common  # noqa: F401
import shutil
import sys

import pandas as pd

from akylai.config import CLIPS_DIR, REPO_ROOT, ensure_dirs
from akylai.dataset import META, load_meta

SHARED = REPO_ROOT / "splits" / "metadata.csv"
BACKUP = CLIPS_DIR / "metadata.backup.csv"

# How to produce the clips of each source again, if they are not on disk.
REFETCH = {
    "local:work/noise": "python scripts/make_noise.py && "
                        "python scripts/01_download_data.py --local-dir work/noise "
                        "--label -1 --kind background --real 0",
}


def refetch_hint(source: str) -> str:
    source = str(source)
    if source in REFETCH:
        return REFETCH[source]
    if source.startswith("words:"):
        name = source.split(":", 1)[1]
        return (f"python scripts/09_split_words.py --name {name} --url <same video> "
                f"--start <same> --minutes <same>   # must match the shared split exactly")
    if source.startswith("local:"):
        return f"re-create the folder {source.split(':', 1)[1]} and re-run 01_download_data.py --local-dir on it"
    if "/" in source:                      # looks like a Hugging Face repo id
        return f"python scripts/01_download_data.py --datasets {source}"
    return f"unknown source {source!r} - ask whoever produced it"


def counts(d: pd.DataFrame) -> pd.DataFrame:
    """rows per split x kind, with totals; empty input still gives the full frame."""
    t = (d.assign(s=d["split"].fillna("-"), k=d["kind"].fillna("-"))
          .groupby(["s", "k"]).size().unstack(fill_value=0))
    t.loc["all"] = t.sum()
    t["all"] = t.sum(axis=1)
    return t


def main() -> int:
    if not SHARED.exists():
        print(f"!! {SHARED} is missing - is this a full clone of the repository?")
        return 1
    ensure_dirs()

    if META.exists():
        shutil.copy2(META, BACKUP)
        print(f"kept your old table as {BACKUP}")
    shutil.copy2(SHARED, META)
    print(f"{SHARED} -> {META}")

    df = load_meta()
    df["found"] = [(CLIPS_DIR / p).exists() for p in df.path]
    n, found = len(df), int(df.found.sum())
    print(f"\nrows: {n} | on disk: {found} | missing: {n - found}")

    print("\nby split and kind (on disk / in the table):")
    want = counts(df)
    have = counts(df[df.found]).reindex_like(want).fillna(0).astype(int)
    print(have.astype(str) + "/" + want.astype(str))

    if found == n:
        print("\nall clips present - next: python scripts/04_extract_features.py")
        return 0

    gaps = df[~df.found].source.value_counts()
    print("\nmissing clips by source:")
    for src, cnt in gaps.items():
        print(f"  {cnt:>7} {src}")
    print(f"\nmost missing: {gaps.index[0]} ({gaps.iloc[0]} clips). Run:\n  {refetch_hint(gaps.index[0])}")
    print("then run this script again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
