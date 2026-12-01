"""Second stage: GigaAM-Multilingual-v2 (speech-to-text, supports Kyrgyz) checks what was actually said.

Used in three places:
  1. detector  - after the small model fires, confirm the window really contains «акылай»
                 (kills false alarms on кулай / алтынай / лайк ...);
  2. cleaning  - find mislabeled clips in the dataset;
  3. mining    - judge false positives found on long audio (are they really not «акылай»?).

The model is big (0.8B params), so it only runs on rare events, never continuously.
"""
from __future__ import annotations

import difflib
import os
import re
import tempfile

import numpy as np

from akylai import audio as A
from akylai.config import WAKE_WORD_VARIANTS

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_LAT2CYR = str.maketrans({"a": "а", "k": "к", "y": "ы", "l": "л", "i": "и", "o": "о", "e": "е", "u": "у"})


def normalize_text(t: str) -> str:
    t = (t or "").lower().replace("ё", "е")
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def wake_word_score(text: str, variants=WAKE_WORD_VARIANTS) -> float:
    """0..1 similarity between the best-matching word (or pair of joined words) and the wake word."""
    t = normalize_text(text)
    if not t:
        return 0.0
    words = t.split()
    cands = words + ["".join(words[i:i + 2]) for i in range(len(words) - 1)]
    cands += [c.translate(_LAT2CYR) for c in cands]
    best = 0.0
    for c in cands:
        for v in variants:
            v = v.translate(_LAT2CYR)
            best = max(best, difflib.SequenceMatcher(None, c, v).ratio())
    return best


class GigaAMVerifier:
    def __init__(self, model_id: str = "ai-sage/GigaAM-Multilingual-v2", revision: str = "rnnt",
                 device: str | None = None, language: str = "ky", accept_score: float = 0.84,
                 fp16: bool | None = None):
        import torch
        from transformers import AutoModel

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        fp16 = (device == "cuda") if fp16 is None else fp16
        kw = dict(revision=revision, trust_remote_code=True, device=device)
        if fp16:
            kw["fp16_encoder"] = True
        self.model = AutoModel.from_pretrained(model_id, **kw).eval()
        self.language = language
        self.accept_score = accept_score
        self._tmp = tempfile.mkdtemp(prefix="gigaam_")

    def _run(self, path: str, language: str):
        res = self.model.transcribe(path, language=language)
        for key in ("raw", "e2e"):
            try:
                return res[key].text
            except Exception:
                continue
        return str(res)

    def transcribe(self, x: np.ndarray) -> str:
        path = os.path.join(self._tmp, "clip.wav")
        A.save(path, x)
        try:
            return self._run(path, self.language)
        except Exception:
            if self.language != "auto":          # unknown tag -> fall back to auto language detection
                self.language = "auto"
                return self._run(path, "auto")
            raise

    def score(self, x: np.ndarray) -> tuple[float, str]:
        text = self.transcribe(x)
        return wake_word_score(text), text

    def verify(self, x: np.ndarray) -> bool:
        return self.score(x)[0] >= self.accept_score
