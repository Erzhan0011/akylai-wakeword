"""Fast checks that do not need the datasets: python -m pytest tests -q  (after scripts/00_download_models.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from akylai import audio as A  # noqa: E402
from akylai.config import MODELS_DIR  # noqa: E402
from akylai.verifier import wake_word_score  # noqa: E402

need_models = pytest.mark.skipif(not (MODELS_DIR / "embedding_model.onnx").exists(),
                                 reason="run scripts/00_download_models.py first")


def test_text_matching():
    assert wake_word_score("Акылай, музыка кой") > 0.95
    assert wake_word_score("akylai") > 0.95
    for w in ["кулай", "алтынай", "лайк", "николай", "акыл", "акылдуу"]:
        assert wake_word_score(w) < 0.84, w


def test_place_in_window():
    x = np.ones(16000, np.float32)
    w = A.place_in_window(x, end_sample=12000, tail_range=(1600, 1600), rng=np.random.default_rng(0))
    assert len(w) == 32000
    assert w[-1600 + 1:].sum() > 0          # clip continues after the word end
    w = A.place_in_window(x, end_sample=None, tail_range=(1600, 1600), rng=np.random.default_rng(0))
    assert w[-1600:].sum() == 0 and w[-1601] == 1   # gap after clip end


@need_models
def test_features_shape():
    from akylai.features import FeatureExtractor
    f = FeatureExtractor()(np.random.uniform(-0.1, 0.1, (2, 32000)).astype(np.float32))
    assert f.shape == (2, 16, 96)


@need_models
def test_streaming_matches_offline_and_cascade():
    import torch
    from akylai import model as M
    from akylai.detector import WakeWordDetector

    tmp = Path("/tmp/akylai_test_head.onnx")
    M.export_onnx(M.build("dnn", layer_size=16, n_blocks=1), tmp, {"normalize_volume": False})
    x = np.random.default_rng(0).uniform(-0.2, 0.2, 16000 * 3).astype(np.float32)
    det = WakeWordDetector(tmp, vad_threshold=0, threshold=0.0, patience=1)
    off = det.clip_scores(x, use_vad=False, tail_s=0.0)
    det.reset()
    on = []
    for i in range(0, len(x), 1280):
        on.append(det._step(x[i:i + 1280])["score"]) if len(x[i:i + 1280]) == 1280 else None
    assert np.allclose(off[1:len(on)], on[1:], atol=1e-4)   # first window: melspec edge effect only

    class FakeVerifier:
        calls = 0
        def score(self, w):
            FakeVerifier.calls += 1
            return 0.0, "кулай"           # always rejects
    det = WakeWordDetector(tmp, vad_threshold=0, verifier_model=FakeVerifier(), verifier=True,
                           verifier_threshold=0.0, patience=1)
    fired = [det.process(x[i:i + 1280])["fired"] for i in range(0, len(x), 1280)]
    assert not any(fired) and FakeVerifier.calls > 0
