"""Generate a folder of synthetic background audio (no speech, no wake word).

KaniTTS has no background material, so without this the `background_*` conditions in
06_evaluate are skipped and 04_extract_features produces no background windows.

    python scripts/make_noise.py                                   # -> work/noise, 30 x 20 s
    python scripts/01_download_data.py --local-dir work/noise --label -1 --kind background

Kinds: white / pink / brown noise, mains hum, sparse tonal "music".
"""
import _common  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from akylai.config import ROOT, SR


def colored(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    """beta = 0 white, 1 pink, 2 brown."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / (f ** (beta / 2)), n)
    return x / (np.std(x) + 1e-9)


def hum(rng: np.random.Generator, n: int) -> np.ndarray:
    """Mains hum: 50/60 Hz plus harmonics, slow wobble, a little hiss."""
    t = np.arange(n) / SR
    base = float(rng.choice([50.0, 60.0]))
    x = np.zeros(n)
    for k in range(1, int(rng.integers(4, 9))):
        x += (1.0 / k) * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 2 * np.pi))
    x *= 1.0 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * t)
    return (x + 0.05 * colored(rng, n, 1.0)) / (np.std(x) + 1e-9)


def tonal_music(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sparse arpeggio of decaying tones - a stand-in for background music."""
    scale = np.array([0, 2, 4, 5, 7, 9, 11])
    root = rng.uniform(110, 330)
    step = int(SR * rng.uniform(0.25, 0.7))
    x = np.zeros(n)
    for s0 in range(0, n, step):
        m = min(step, n - s0)
        t = np.arange(m) / SR
        f0 = root * 2 ** ((scale[rng.integers(len(scale))] + 12 * rng.integers(0, 3)) / 12)
        note = sum(a * np.sin(2 * np.pi * f0 * h * t) for h, a in ((1, 1.0), (2, 0.4), (3, 0.2)))
        x[s0:s0 + m] += note * np.exp(-t * rng.uniform(1.5, 5.0))
    return (x + 0.03 * colored(rng, n, 1.0)) / (np.std(x) + 1e-9)


KINDS = {
    "white": lambda r, n: colored(r, n, 0.0),
    "pink": lambda r, n: colored(r, n, 1.0),
    "brown": lambda r, n: colored(r, n, 2.0),
    "hum": hum,
    "music": tonal_music,
}


def main():
    ap = argparse.ArgumentParser()
    # An absolute default keeps the output in <repo>/work/noise whatever directory you run from,
    # so every machine ends up with the same file names; the fixed seed makes the content identical too.
    ap.add_argument("--out", type=Path, default=ROOT / "noise")
    ap.add_argument("--n", type=int, default=30, help="total number of files")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0, help="fixed on purpose: the team shares one noise set")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    n = int(args.seconds * SR)
    names = list(KINDS)
    for i in range(args.n):
        kind = names[i % len(names)]
        x = KINDS[kind](rng, n).astype(np.float64)
        x = x / (np.std(x) + 1e-9) * 10 ** (rng.uniform(-30, -12) / 20)   # realistic, varied level
        peak = float(np.max(np.abs(x)))
        if peak > 0.95:
            x *= 0.95 / peak
        sf.write(args.out / f"{kind}_{i:02d}.wav", x.astype(np.float32), SR, subtype="PCM_16")
    print(f"{args.n} files x {args.seconds:g}s -> {args.out}")


if __name__ == "__main__":
    main()
