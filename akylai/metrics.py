from __future__ import annotations

import numpy as np


def recall_at_fa(pos: np.ndarray, neg: np.ndarray, fa: float) -> tuple[float, float]:
    """Best recall with at most `fa` share of negatives firing; returns (recall, threshold)."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), float("nan")
    thr = float(np.quantile(neg, 1 - fa, method="higher"))
    return float((pos > thr).mean()), thr


def count_triggers(scores: np.ndarray, thr: float, patience: int = 1, refractory: int = 19) -> int:
    """Number of detector firings in a stream of per-80ms scores (same rules as WakeWordDetector)."""
    n, run, cool = 0, 0, 0
    for s in scores:
        if cool > 0:
            cool -= 1
        run = run + 1 if s >= thr else 0
        if run >= patience and cool == 0:
            n += 1
            run = 0
            cool = refractory
    return n


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
