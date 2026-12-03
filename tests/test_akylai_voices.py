import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))     # for _common
spec = importlib.util.spec_from_file_location("av", Path(__file__).parent.parent / "scripts" / "akylai_voices.py")
av = importlib.util.module_from_spec(spec)
spec.loader.exec_module(av)


def _speech(s):                     # noise burst = "speech"
    return 0.3 * np.random.default_rng(0).standard_normal(int(s * 16000)).astype(np.float32)


def _sil(s):
    return np.zeros(int(s * 16000), np.float32)


def test_split_pauses_ignores_comma_pauses():
    # 3 phrases; the first has a short "comma" pause inside ("Эй, Акылай")
    x = np.concatenate([_sil(.3), _speech(.3), _sil(.15), _speech(.6), _sil(.7),
                        _speech(.9), _sil(.8), _speech(1.0), _sil(.3)])
    segs = av.split_pauses(x, 3)
    assert segs is not None and len(segs) == 3
    assert abs(len(segs[0]) / 16000 - (0.3 + 0.15 + 0.6 + 0.1)) < 0.05


def test_split_pauses_rejects_too_few_pauses():
    assert av.split_pauses(np.concatenate([_speech(1), _sil(.5), _speech(1)]), 3) is None


def test_matches_rejects_neighbour_leak_and_wrong_phrase():
    assert av.matches("тез акыл ай", "Тез, Акылай")                     # ASR word split is fine
    assert not av.matches("жардам берчи акылай акылай", "Жардам берчи, Акылай")
    assert not av.matches("кечиресиз акылай", "Акылай")
    assert not av.matches("мен бул жакта", "Угуп жатасыңбы, Акылай")
