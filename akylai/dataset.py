"""Metadata table helpers. One row per clip in work/clips/metadata.csv.

Columns:
  path         relative wav path inside CLIPS_DIR
  label        1 = wake word, 0 = not wake word, -1 = background-only material (noise pool)
  kind         positive | negative | confusable | background
  source       dataset name
  real         1 if a live human recording, 0 if TTS / unknown
  wake_end_ms  end of the wake word inside the clip (if known)
  text         transcript / word if known
  split        train | val | test (filled by 02_clean_and_split.py)
  group        speaker group id (filled by 02_clean_and_split.py)
  duration_ms
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from akylai.config import CLIPS_DIR

META = CLIPS_DIR / "metadata.csv"
COLUMNS = ["path", "label", "kind", "source", "real", "wake_end_ms", "text", "split", "group", "duration_ms"]


def load_meta(path: Path = META) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"text": str, "split": str, "group": str})
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df


def save_meta(df: pd.DataFrame, path: Path = META) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = COLUMNS + [c for c in df.columns if c not in COLUMNS]
    df[cols].to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def abs_path(rel: str) -> Path:
    return CLIPS_DIR / rel
