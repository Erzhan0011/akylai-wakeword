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


def test_pieces_cut_at_pauses_and_keep_short_comma_pauses_inside():
    # "Эй, Акылай" (comma pause 150 ms stays inside) / long pause / two more phrases
    x = np.concatenate([_sil(.3), _speech(.3), _sil(.15), _speech(.6), _sil(.5),
                        _speech(.9), _sil(.4), _speech(1.0), _sil(.3)])
    segs = av.pieces(x)
    assert len(segs) == 3
    assert abs(len(segs[0]) / 16000 - (0.3 + 0.15 + 0.6 + 0.1)) < 0.05


def test_pieces_split_long_run_on_speech_again():
    # fast voice: 6 phrases with only 100 ms pauses -> one 6 s piece at 200 ms, split again
    x = np.concatenate([np.concatenate([_speech(.9), _sil(.1)]) for _ in range(6)])
    segs = av.pieces(x)
    assert len(segs) >= 2 and all(len(s) <= 4 * 16000 for s in segs)


def test_labels_by_what_was_heard():
    assert av.keep("positive", "эй акылай")
    assert av.keep("positive", "тез акыл ай")                   # ASR split the word
    assert not av.keep("positive", "акылай кечиресиз")          # wake word not at the end
    assert not av.keep("positive", "мен бул жакта")
    assert av.keep("confusable", "эй абылай")
    assert not av.keep("confusable", "эй акылай")
    assert not av.keep("negative", "")
