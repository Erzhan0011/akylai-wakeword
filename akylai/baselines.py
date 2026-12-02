"""The two existing AkylAI models, wrapped with the same clip_score() interface as our detector.

  CRNNBaseline : model currently on the speaker (Akylai_SS_GRun_client/wake_model, ~1 s window)
  OWWBaseline  : akylai_real.onnx from openww-AkylAi (openWakeWord head, no volume levelling)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from akylai.config import CHUNK_SAMPLES, MODELS_DIR
from akylai.detector import WakeWordDetector


def OWWBaseline(path: Path = MODELS_DIR / "baseline_oww.onnx", **kw) -> WakeWordDetector:
    return WakeWordDetector(path, normalize=False, threshold=0.5, verifier=False, **kw)


class CRNNBaseline:
    """Re-implementation of wake_model/model.py from the speaker client (same weights, same preprocessing)."""
    BUFFER = 13 * CHUNK_SAMPLES   # 13 chunks x 80 ms ~ 1.04 s, as in the client config

    def __init__(self, path: Path = MODELS_DIR / "baseline_crnn.pth"):
        import torch
        import torchaudio
        from torch import nn

        class Attention(nn.Module):
            def __init__(self, h):
                super().__init__()
                self.energy = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

            def forward(self, x):
                a = torch.softmax(self.energy(x), dim=-2)
                return (x * a).sum(dim=-2)

        class CRNN(nn.Module):
            def __init__(self, n_mels=40, ch=8, k=(5, 20), s=(2, 8), hidden=32, layers=2):
                super().__init__()
                self.conv = nn.Sequential(nn.Conv2d(1, ch, kernel_size=k, stride=s), nn.Flatten(start_dim=1, end_dim=2))
                f = (n_mels - k[0]) // s[0] + 1
                self.gru = nn.GRU(f * ch, hidden, num_layers=layers, dropout=0.1, batch_first=True)
                self.attention = Attention(hidden)
                self.classifier = nn.Linear(hidden, 2)

            def forward(self, x):
                c = self.conv(x.unsqueeze(1)).transpose(-1, -2)
                g, _ = self.gru(c)
                return self.classifier(self.attention(g))

        self.torch = torch
        self.model = CRNN()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval()
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, win_length=400,
                                                        hop_length=160, n_mels=40)
        self.cfg = {"threshold": 0.95, "patience": 1}

    def _proba(self, windows: np.ndarray) -> np.ndarray:
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(windows.astype(np.float32))
            x = x * (7.0 / (t.norm(x, dim=1, keepdim=True) + 1e-9))     # client's energy normalisation
            x = x.clamp(-1, 1)
            mel = t.log(self.mel(x).clamp(min=1e-9, max=1e9))
            return t.softmax(self.model(mel), dim=-1)[:, 1].numpy()

    def clip_scores(self, x: np.ndarray, use_vad: bool = False, tail_s: float = 0.3) -> np.ndarray:
        x = np.concatenate([np.zeros(self.BUFFER - CHUNK_SAMPLES, np.float32), x.astype(np.float32),
                            np.zeros(int(tail_s * 16000), np.float32)])
        ends = np.arange(self.BUFFER, len(x) + 1, CHUNK_SAMPLES)
        return self._proba(np.stack([x[e - self.BUFFER:e] for e in ends]))

    def clip_score(self, x: np.ndarray, use_vad: bool = False) -> float:
        s = self.clip_scores(x)
        return float(s.max()) if len(s) else 0.0

    get_proba = clip_score
