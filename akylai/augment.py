"""Waveform augmentation: makes clean dataset clips look like real-life audio on the speaker.

Recipe = openww-AkylAi "Conservative" device recipe (device colour, speaker RIR, background noise, pitch)
+ extra stress used by the organiser's test (clipping, low volume, codec/band-limit, coloured noise).
All probabilities live in AugmentConfig so they can be tuned from the YAML config.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

from akylai import audio as A
from akylai.config import SR, WINDOW_SAMPLES


@dataclass
class AugmentConfig:
    p_speed: float = 0.25            # speed/pitch change by resampling
    speed_range: tuple = (0.88, 1.12)
    p_device_color: float = 0.40     # speaker timbre: low-pass 3.5-4.5 kHz + bump at 2-3.5 kHz
    lp_cutoff_hz: tuple = (3500, 4500)
    mid_center_hz: tuple = (2000, 3500)
    mid_gain_db: tuple = (3.0, 6.0)
    p_rir: float = 0.45              # room / speaker reverberation
    rt60_range: tuple = (0.15, 0.8)
    p_background: float = 0.70       # real noise / music / speech from background folders
    snr_db: tuple = (-3.0, 20.0)
    p_colored_noise: float = 0.20
    colored_snr_db: tuple = (5.0, 30.0)
    p_bandlimit: float = 0.10        # phone/codec-like 8 kHz band limit
    p_mulaw: float = 0.05            # 8-bit quantisation
    p_clip: float = 0.08             # overdriven microphone
    gain_db: tuple = (-25.0, 6.0)    # overall level (quiet and loud speakers)
    background_dirs: list = field(default_factory=list)
    rir_dirs: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugmentConfig":
        d = dict(d or {})
        for k, v in list(d.items()):
            if isinstance(v, list) and k.endswith(("range", "_hz", "_db")):
                d[k] = tuple(v)
        return cls(**d)


def _lowpass(x, cutoff, order=4):
    return sosfilt(butter(order, cutoff, btype="low", fs=SR, output="sos"), x)


def _highpass(x, cutoff, order=2):
    return sosfilt(butter(order, cutoff, btype="high", fs=SR, output="sos"), x)


def _peaking(x, f0, gain_db, q):
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a_, -2 * np.cos(w0), 1 - alpha * a_])
    a = np.array([1 + alpha / a_, -2 * np.cos(w0), 1 - alpha / a_])
    return lfilter(b / a[0], a / a[0], x)


def synthetic_rir(rng: np.random.Generator, rt60: float) -> np.ndarray:
    n = int(SR * min(1.2, rt60 * 1.2))
    t = np.arange(n) / SR
    decay = np.exp(-6.9 * t / rt60)
    rir = rng.standard_normal(n) * decay
    rir = _lowpass(rir, rng.uniform(3000, 7500), 2)
    rir[: int(rng.integers(0, 40))] = 0
    rir[0] = 1.0
    return (rir / np.max(np.abs(rir))).astype(np.float32)


def colored_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    beta = rng.choice([0.0, 1.0, 2.0])               # white, pink, brown
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = spec / (f ** (beta / 2))
    x = np.fft.irfft(spec, n)
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ps = np.mean(signal ** 2) + 1e-10
    pn = np.mean(noise ** 2) + 1e-10
    return signal + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


class Augmenter:
    def __init__(self, cfg: AugmentConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        exts = (".wav", ".flac", ".mp3", ".ogg")
        self.bg_files = [p for d in cfg.background_dirs for p in Path(d).rglob("*") if p.suffix.lower() in exts]
        self.rir_files = [p for d in cfg.rir_dirs for p in Path(d).rglob("*") if p.suffix.lower() in exts]
        self._bg_cache: dict[Path, np.ndarray] = {}

    # ---- pieces -------------------------------------------------------------------------
    def background(self, n: int) -> np.ndarray | None:
        if not self.bg_files:
            return None
        p = self.bg_files[int(self.rng.integers(len(self.bg_files)))]
        if p not in self._bg_cache:
            try:
                x = A.load(p)
            except Exception:
                return None
            if len(self._bg_cache) > 2000:
                self._bg_cache.pop(next(iter(self._bg_cache)))
            self._bg_cache[p] = x
        x = self._bg_cache[p]
        if len(x) < n:
            x = np.tile(x, int(np.ceil(n / max(1, len(x)))))
        s = int(self.rng.integers(0, len(x) - n + 1))
        return x[s:s + n]

    def rir(self) -> np.ndarray:
        if self.rir_files and self.rng.random() < 0.5:
            r = A.load(self.rir_files[int(self.rng.integers(len(self.rir_files)))])
            if len(r):
                return r / (np.max(np.abs(r)) + 1e-9)
        return synthetic_rir(self.rng, self.rng.uniform(*self.cfg.rt60_range))

    # ---- stages -------------------------------------------------------------------------
    def pre_window(self, x: np.ndarray) -> np.ndarray:
        """Transforms that change duration -> applied before the clip is placed into the 2 s window."""
        c, r = self.cfg, self.rng
        if r.random() < c.p_speed:
            factor = r.uniform(*c.speed_range)
            up = 100
            down = int(round(up * factor))
            x = resample_poly(x, up, down).astype(np.float32)
        return x

    def post_window(self, w: np.ndarray, is_positive: bool = True) -> np.ndarray:
        """Transforms applied to the full 2 s window."""
        c, r = self.cfg, self.rng
        x = w.astype(np.float64)
        if r.random() < c.p_rir:
            rir = self.rir()
            y = fftconvolve(x, rir)[: len(x)]
            x = y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
        if r.random() < c.p_device_color:
            x = _lowpass(x, r.uniform(*c.lp_cutoff_hz), int(r.integers(2, 5)))
            x = _peaking(x, r.uniform(*c.mid_center_hz), r.uniform(*c.mid_gain_db), r.uniform(0.7, 1.5))
        speechy = np.mean(x ** 2) > 1e-8
        if r.random() < c.p_background:
            bg = self.background(len(x))
            if bg is not None:
                x = mix_at_snr(x, bg, r.uniform(*c.snr_db)) if speechy else x + bg * r.uniform(0.05, 0.6)
        if r.random() < c.p_colored_noise:
            n = colored_noise(r, len(x))
            x = mix_at_snr(x, n, r.uniform(*c.colored_snr_db)) if speechy else x + n * 10 ** (r.uniform(-60, -30) / 20)
        if r.random() < c.p_bandlimit:
            x = resample_poly(resample_poly(x, 1, 2), 2, 1)[: len(w)]
            x = _highpass(x, 300)
        peak = np.max(np.abs(x)) + 1e-9
        x = x / peak * 10 ** (r.uniform(-12, -1) / 20)                  # random peak level
        x = x * 10 ** (r.uniform(*c.gain_db) / 20)                         # quiet / loud speaker
        if r.random() < c.p_clip:
            x = np.clip(x * 10 ** (r.uniform(6, 20) / 20), -1, 1)
        if r.random() < c.p_mulaw:
            mu = 255
            yq = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu)
            yq = np.round(yq * 127) / 127
            x = np.sign(yq) * ((1 + mu) ** np.abs(yq) - 1) / mu
        return np.clip(x, -1, 1).astype(np.float32)


def stress_conditions() -> dict[str, AugmentConfig]:
    """Fixed, one-condition-at-a-time configs for the 'evil' evaluation (each with p=1 for its effect)."""
    off = dict(p_speed=0, p_device_color=0, p_rir=0, p_background=0, p_colored_noise=0,
               p_bandlimit=0, p_mulaw=0, p_clip=0, gain_db=(0.0, 0.0))
    def mk(**kw):
        d = dict(off)
        d.update(kw)
        return AugmentConfig(**d)
    return {
        "clean": mk(),
        "quiet_-25dB": mk(gain_db=(-25.0, -25.0)),
        "noise_snr10": mk(p_colored_noise=1, colored_snr_db=(10.0, 10.0)),
        "noise_snr0": mk(p_colored_noise=1, colored_snr_db=(0.0, 0.0)),
        "background_snr5": mk(p_background=1, snr_db=(5.0, 5.0)),
        "background_snr0": mk(p_background=1, snr_db=(0.0, 0.0)),
        "reverb": mk(p_rir=1, rt60_range=(0.6, 0.9)),
        "device_color": mk(p_device_color=1),
        "clipping": mk(p_clip=1),
        "phone_8k": mk(p_bandlimit=1),
        "everything": mk(p_rir=1, p_device_color=1, p_background=1, snr_db=(5.0, 5.0),
                         p_colored_noise=1, colored_snr_db=(15.0, 15.0), gain_db=(-15.0, -15.0)),
    }
