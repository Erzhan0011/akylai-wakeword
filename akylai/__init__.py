"""AkylAI wake word: unified pipeline (data -> augmentation -> training -> detector -> evaluation).

Pieces taken from:
  * Akylai_SS_GRun_client  : Silero VAD gating, volume normalisation, streaming window logic, CRNN baseline
  * openww-AkylAi          : openWakeWord features (melspectrogram + speech embedding), device augmentation recipe
  * GigaAM-Multilingual-v2 : ASR second-stage verifier, dataset cleaning, false-positive judging
"""
from akylai.config import SR, WINDOW_SAMPLES, CHUNK_SAMPLES

__all__ = ["SR", "WINDOW_SAMPLES", "CHUNK_SAMPLES"]
