"""The full wake-word detector: VAD gate -> volume levelling -> openWakeWord features -> head -> (GigaAM check).

    det = WakeWordDetector("work/runs/gru_v1/akylai.onnx")
    for chunk in microphone_chunks_1280:              # float32 16 kHz
        ev = det.process(chunk)
        if ev["fired"]: print("Акылай!", ev)

    det.get_proba(audio_1s)        # same contract as the speaker client's get_proba(): probability for a clip
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from akylai import audio as A
from akylai.config import CHUNK_SAMPLES, MODELS_DIR, WINDOW_SAMPLES
from akylai.features import FeatureExtractor
from akylai.vad import SileroVAD

DEFAULTS = dict(threshold=0.5, vad_threshold=0.3, vad_hold_chunks=13, patience=2, refractory_s=1.5,
                verifier=False, verifier_threshold=0.2, verifier_accept=0.84)


class WakeWordDetector:
    def __init__(self, model_path: str | Path, models_dir: Path = MODELS_DIR, normalize: bool | None = None,
                 verifier_model=None, **settings):
        model_path = Path(model_path)
        meta_path = model_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.normalize = self.meta.get("normalize_volume", False) if normalize is None else normalize
        self.cfg = dict(DEFAULTS)
        if "suggested_threshold" in self.meta:
            self.cfg["threshold"] = self.meta["suggested_threshold"]
        self.cfg.update({k: v for k, v in settings.items() if v is not None})
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.head = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.head_input = self.head.get_inputs()[0].name
        self.fe = FeatureExtractor(models_dir, threads=2)
        self.vad = SileroVAD(Path(models_dir) / "silero_vad.onnx") if self.cfg["vad_threshold"] > 0 else None
        self.verifier = verifier_model
        if self.cfg["verifier"] and self.verifier is None:
            from akylai.verifier import GigaAMVerifier
            self.verifier = GigaAMVerifier(accept_score=self.cfg["verifier_accept"])
        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self):
        self.buf = np.zeros(WINDOW_SAMPLES, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.hold = 0
        self.above = 0
        self.cooldown = 0
        if self.vad:
            self.vad.reset()

    def _prep(self, w: np.ndarray) -> np.ndarray:
        return A.normalize_volume(w) if self.normalize else w

    def head_scores(self, windows: np.ndarray) -> np.ndarray:
        return self._run_head(self.fe(np.stack([self._prep(w) for w in windows])))

    def _run_head(self, feats: np.ndarray) -> np.ndarray:
        name = self.head_input
        if self.head.get_inputs()[0].shape[0] == 1:          # stock openWakeWord models: batch fixed to 1
            return np.array([float(self.head.run(None, {name: f[None]})[0].ravel()[0]) for f in feats])
        return self.head.run(None, {name: feats})[0].reshape(-1)

    def process(self, chunk: np.ndarray) -> dict:
        """Feed audio (any length, float32 or int16). Returns info for the last complete 80 ms step."""
        chunk = np.asarray(chunk)
        if chunk.dtype == np.int16:
            chunk = chunk.astype(np.float32) / 32768
        self.pending = np.concatenate([self.pending, chunk.astype(np.float32)])
        ev = dict(score=0.0, vad=None, fired=False, text=None)
        while len(self.pending) >= CHUNK_SAMPLES:
            step, self.pending = self.pending[:CHUNK_SAMPLES], self.pending[CHUNK_SAMPLES:]
            ev = self._step(step)
            if ev["fired"]:
                break
        return ev

    def _step(self, step: np.ndarray) -> dict:
        c = self.cfg
        self.buf = np.concatenate([self.buf[CHUNK_SAMPLES:], step])
        vad_p = None
        if self.vad:
            vad_p = self.vad(step)
            self.hold = c["vad_hold_chunks"] if vad_p >= c["vad_threshold"] else max(0, self.hold - 1)
        if self.cooldown > 0:
            self.cooldown -= 1
        if self.vad and self.hold == 0:
            self.above = 0
            return dict(score=0.0, vad=vad_p, fired=False, text=None)
        score = float(self.head_scores(self.buf[None])[0])
        gate = c["verifier_threshold"] if self.verifier else c["threshold"]
        self.above = self.above + 1 if score >= gate else 0
        fired, text = False, None
        if self.above >= c["patience"] and self.cooldown == 0:
            if self.verifier:
                asr_score, text = self.verifier.score(self.buf.copy())
                fired = asr_score >= c["verifier_accept"]
            else:
                fired = True
            self.above = 0
            self.cooldown = int(c["refractory_s"] * 16000 / CHUNK_SAMPLES) if fired else 3
        return dict(score=score, vad=vad_p, fired=fired, text=text)

    # ------------------------------------------------------------------ offline helpers
    def clip_scores(self, x: np.ndarray, use_vad: bool = True, tail_s: float = 0.3) -> np.ndarray:
        """Stage-1 score at every 80 ms step while streaming the clip (fast, batched)."""
        x = np.concatenate([np.zeros(WINDOW_SAMPLES - CHUNK_SAMPLES, np.float32), x.astype(np.float32),
                            np.zeros(int(tail_s * 16000), np.float32)])
        ends = np.arange(WINDOW_SAMPLES, len(x) + 1, CHUNK_SAMPLES)
        active = np.ones(len(ends), bool)
        if use_vad and self.vad:
            self.vad.reset()
            hold = 0
            for i, e in enumerate(ends):
                p = self.vad(x[e - CHUNK_SAMPLES:e])
                hold = self.cfg["vad_hold_chunks"] if p >= self.cfg["vad_threshold"] else max(0, hold - 1)
                active[i] = hold > 0
        scores = np.zeros(len(ends), np.float32)
        idx = np.where(active)[0]
        if not self.normalize and len(idx):
            # fast path: embeddings of the whole clip once; each 2 s window = 16 consecutive embeddings
            emb = self.fe.embed(self.fe.melspec(x[None]))[0]
            starts = (ends[idx] - WINDOW_SAMPLES) // CHUNK_SAMPLES
            ok = starts + 16 <= len(emb)
            feats = np.stack([emb[s:s + 16] for s in starts[ok]]).astype(np.float32)
            scores[idx[ok]] = self._run_head(feats)
            idx = idx[~ok]
        for j in range(0, len(idx), 64):
            sel = idx[j:j + 64]
            scores[sel] = self.head_scores(np.stack([x[ends[i] - WINDOW_SAMPLES:ends[i]] for i in sel]))
        return scores

    def clip_score(self, x: np.ndarray, use_vad: bool = True) -> float:
        """Max over a 'patience'-long run: the score the detector would need to fire on this clip."""
        s = self.clip_scores(x, use_vad)
        p = max(1, int(self.cfg["patience"]))
        if len(s) < p:
            return float(s.max()) if len(s) else 0.0
        runs = np.lib.stride_tricks.sliding_window_view(s, p).min(axis=1)
        return float(runs.max())

    def get_proba(self, audio: np.ndarray) -> float:
        """Drop-in for the speaker client's get_proba(): 1-D float32 16 kHz clip -> probability."""
        return self.clip_score(np.asarray(audio, np.float32), use_vad=False)
