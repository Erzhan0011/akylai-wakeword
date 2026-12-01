"""Shared constants and default paths. Every path can be overridden with the AKYLAI_ROOT env var."""
from __future__ import annotations

import os
from pathlib import Path

SR = 16000                 # all audio is mono 16 kHz
CHUNK_SAMPLES = 1280       # 80 ms streaming step (same as the speaker client and openWakeWord)
WINDOW_SAMPLES = 32000     # 2.0 s analysis window -> exactly 16 openWakeWord embedding frames
N_FEATURE_FRAMES = 16
FEATURE_DIM = 96

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("AKYLAI_ROOT", REPO_ROOT / "work"))

MODELS_DIR = ROOT / "models"            # downloaded base models (features, VAD, baselines)
DATA_DIR = ROOT / "data"                # raw downloads
CLIPS_DIR = ROOT / "clips"              # cleaned wav clips + metadata.csv
FEATURES_DIR = ROOT / "features"        # augmented feature tensors (.npy)
RUNS_DIR = ROOT / "runs"                # trained models
REPORTS_DIR = ROOT / "reports"          # evaluation outputs

WAKE_WORD = "акылай"
# Spellings an ASR may produce for the wake word (Cyrillic and Latin).
WAKE_WORD_VARIANTS = ["акылай", "акылаи", "акилай", "акалай", "акылайы", "akylai", "akylay", "akilai"]

# Known hard negatives (from the openww-AkylAi training log + phonetic neighbours).
CONFUSABLE_WORDS = [
    "кулай", "алтынай", "лайк", "николай", "асылай", "ылай", "бурулай", "чолпонай", "мамай",
    "акыл", "акылдуу", "акыркы", "кылайын", "айгерим", "айпери", "айдай", "аккулай", "сулай",
    "кылай", "жылай", "ай", "акылым", "акынай", "акмарал", "акылбек", "окуй", "оо вай", "ох вай",
    "бакыт", "акыйкат", "алай", "ушундай", "мындай", "кандай", "андай", "тамаша", "салам",
    "алло", "алексей", "аким", "акыя", "кылайык", "балай", "малай", "талай",
]


def ensure_dirs() -> None:
    for d in (MODELS_DIR, DATA_DIR, CLIPS_DIR, FEATURES_DIR, RUNS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
