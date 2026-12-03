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
    assert not av.keep("positive", "эй акыл")                   # cut in the middle of the wake word
    assert av.keep("confusable", "эй абылай")
    assert not av.keep("confusable", "эй акылай")
    assert not av.keep("negative", "")


def test_word_spans_positive_ends_at_each_wake_word():
    words = "салам акылай эй акыл ай акылай кел".split()
    assert av.word_spans("positive", words, []) == [(0, 1), (2, 4), (5, 5)]      # trailing "кел" is dropped


def test_word_spans_negative_follows_the_phrases_and_survives_a_skipped_one():
    phrases = ["Эй, Абылай", "Чолпонай мектепке кетти", "Кулай", "Аким келди"]
    words = "эй абылай кулай аким келди".split()                                  # the second was never spoken
    assert av.word_spans("confusable", words, phrases) == [(0, 1), (2, 2), (3, 4)]


def test_write_batch_uses_the_cutting_that_keeps_more(tmp_path, monkeypatch):
    a, b = _speech(.5), _speech(.6)
    heard = {len(a): "эй акылай", len(b): "кел"}
    asr = type("Asr", (), {"transcribe": lambda self, seg: heard[len(seg)]})()
    monkeypatch.setattr(av, "OUT", tmp_path)
    monkeypatch.setattr(av, "_asr", lambda: asr)
    for by_words, by_pauses in (([a, a, b], [a]), ([b], [a, a, b])):
        monkeypatch.setattr(av, "pieces_by_words", lambda *_: by_words)
        monkeypatch.setattr(av, "pieces", lambda *_: by_pauses)
        assert av.write_batch("v", "positive", _speech(1), ["x"] * 5) == (2, 1)
        assert len(list((tmp_path / "positive").glob("*.wav"))) == 2
