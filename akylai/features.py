"""openWakeWord feature extractor (melspectrogram ONNX -> Google speech-embedding ONNX), self-contained.

Re-implements openwakeword.utils.AudioFeatures with onnxruntime only, so we do not depend on the
openwakeword pip package (which pins tflite-runtime and breaks on new Python versions).
A 2.0 s window (32000 samples) gives exactly 16 x 96 features, the input of the classifier head.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from akylai.config import MODELS_DIR, N_FEATURE_FRAMES, WINDOW_SAMPLES

MEL_WINDOW = 76
MEL_STEP = 8


def _session(path: Path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


class FeatureExtractor:
    def __init__(self, models_dir: Path = MODELS_DIR, threads: int = 4):
        mel, emb = Path(models_dir) / "melspectrogram.onnx", Path(models_dir) / "embedding_model.onnx"
        if not mel.exists() or not emb.exists():
            raise FileNotFoundError(f"{mel} / {emb} missing - run scripts/00_download_models.py first")
        self.mel = _session(mel, threads)
        self.emb = _session(emb, threads)

    def melspec(self, audio: np.ndarray) -> np.ndarray:
        """audio: float32 (N, T) in [-1, 1] -> (N, frames, 32)."""
        x = (np.clip(audio, -1, 1) * 32767).astype(np.int16).astype(np.float32)  # model expects int16 scale
        out = self.mel.run(None, {"input": x})[0]          # (N, 1, frames, 32)
        return out[:, 0] / 10.0 + 2.0                       # same transform as openWakeWord

    def embed(self, mels: np.ndarray, batch: int = 512) -> np.ndarray:
        """mels: (N, frames, 32) -> (N, n_windows, 96)."""
        n, frames, _ = mels.shape
        n_win = (frames - MEL_WINDOW) // MEL_STEP + 1
        idx = np.arange(n_win)[:, None] * MEL_STEP + np.arange(MEL_WINDOW)[None, :]
        windows = mels[:, idx, :].reshape(n * n_win, MEL_WINDOW, 32, 1).astype(np.float32)
        outs = [self.emb.run(None, {"input_1": windows[i:i + batch]})[0] for i in range(0, len(windows), batch)]
        return np.concatenate(outs).reshape(n, n_win, 96)

    def __call__(self, audio: np.ndarray, batch: int = 64) -> np.ndarray:
        """audio: (N, WINDOW_SAMPLES) or (WINDOW_SAMPLES,) -> (N, 16, 96) float32."""
        a = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        if a.shape[1] < WINDOW_SAMPLES:
            a = np.pad(a, ((0, 0), (WINDOW_SAMPLES - a.shape[1], 0)))
        res = []
        for i in range(0, len(a), batch):
            f = self.embed(self.melspec(a[i:i + batch]))
            res.append(f[:, -N_FEATURE_FRAMES:])
        return np.concatenate(res).astype(np.float32)
