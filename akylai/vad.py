"""Silero VAD (ONNX, the version shipped with openWakeWord) - the gating idea from the speaker client:
the wake-word model only runs while there is speech, which saves CPU and removes false alarms on noise."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from akylai.config import MODELS_DIR, SR


class SileroVAD:
    def __init__(self, path: Path = MODELS_DIR / "silero_vad.onnx", frame: int = 640):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.frame = frame
        self.sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self):
        self.h = np.zeros((2, 1, 64), np.float32)
        self.c = np.zeros((2, 1, 64), np.float32)

    def __call__(self, x: np.ndarray) -> float:
        """x: float32 chunk in [-1, 1]; returns max speech probability over its frames."""
        best = 0.0
        for i in range(0, len(x) - self.frame + 1, self.frame):
            out, self.h, self.c = self.sess.run(None, {"input": x[None, i:i + self.frame].astype(np.float32),
                                                       "sr": self.sr, "h": self.h, "c": self.c})
            best = max(best, float(out[0][0]))
        return best
