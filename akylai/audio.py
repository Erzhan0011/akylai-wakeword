"""Audio I/O helpers. Internally audio is float32 in [-1, 1], mono, 16 kHz."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from akylai.config import SR, WINDOW_SAMPLES


def to_mono_16k(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def load(path: str | Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(x, sr)


def decode_bytes(b: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    return to_mono_16k(x, sr)


def save(path: str | Path, x: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1, 1), SR, subtype="PCM_16")


def to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9))


def normalize_volume(x: np.ndarray, target_db: float = -24.0, max_gain_db: float = 30.0) -> np.ndarray:
    """Loudness levelling, idea taken from the speaker client (energy normalisation before the model).

    Gain is limited so pure silence/noise is not blown up to speech level.
    """
    cur = rms_db(x)
    gain_db = np.clip(target_db - cur, -max_gain_db, max_gain_db)
    y = x * (10 ** (gain_db / 20))
    peak = np.max(np.abs(y)) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def place_in_window(x: np.ndarray, end_sample: int | None = None, window: int = WINDOW_SAMPLES,
                    tail_range: tuple[int, int] = (0, 4800), rng: np.random.Generator | None = None,
                    pad: np.ndarray | None = None) -> np.ndarray:
    """Put a clip into a fixed 2 s window so that the (wake word) end lands near the window end.

    The streaming detector sees the word at the end of its 2 s buffer at the moment it should fire,
    so training clips are aligned the same way. `end_sample` is the word end inside `x`
    (e.g. from the dataset's wake_word_end_ms); if None the clip end is used.
    `pad` is optional background audio used instead of digital silence.
    """
    rng = rng or np.random.default_rng()
    if end_sample is None or end_sample <= 0 or end_sample > len(x):
        end_sample = len(x)
    tail = int(rng.integers(tail_range[0], tail_range[1] + 1))   # time between word end and window end
    seg_end = min(len(x), end_sample + tail)
    missing_tail = end_sample + tail - seg_end                     # clip ended early -> leave a gap
    seg = x[max(0, seg_end - (window - missing_tail)):seg_end]
    out = np.zeros(window, dtype=np.float32) if pad is None else pad[:window].astype(np.float32).copy()
    if len(out) < window:
        out = np.pad(out, (window - len(out), 0))
    stop = window - missing_tail
    out[stop - len(seg):stop] += seg
    return out


def random_crop(x: np.ndarray, window: int = WINDOW_SAMPLES, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    if len(x) <= window:
        return np.pad(x, (window - len(x), 0)).astype(np.float32)
    s = int(rng.integers(0, len(x) - window + 1))
    return x[s:s + window].astype(np.float32)
