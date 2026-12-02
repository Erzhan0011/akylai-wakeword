"""Voice leakage between splits, overwritten local clips, ignored detector settings."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from akylai import audio as A  # noqa: E402
from akylai.config import MODELS_DIR  # noqa: E402


def test_voice_stays_in_one_split():
    split = importlib.import_module("02_clean_and_split")
    # 50 voices, each recorded in two datasets; voice 0 already has a fixed test clip
    df = pd.DataFrame([dict(source=s, group=f"spk{i}", split=None) for i in range(50) for s in "AB"])
    df["split"] = df["split"].astype(object)
    df.loc[0, "split"] = "test"
    out = df.assign(split=split.assign_splits(df, 0.2, 0.2))
    assert (out.groupby("group").split.nunique() == 1).all()
    assert (out[out.group == "spk0"].split == "test").all()
    assert set(out.split) == {"train", "val", "test"}


def test_dataset_splits_are_kept_and_conflicts_reported(capsys):
    split = importlib.import_module("02_clean_and_split")
    df = pd.DataFrame(dict(group=["spk0"] * 2, split=["train", "test"]))
    assert list(split.assign_splits(df, 0.1, 0.1)) == ["train", "test"]
    assert "WARNING" in capsys.readouterr().out


def test_speaker_groups_ignore_source(monkeypatch):
    split = importlib.import_module("02_clean_and_split")
    df = pd.DataFrame(dict(path=["a.wav", "b.wav"], label=[1, 1], kind="positive", real=1,
                           source=["A", "B"], split=None, group=None))
    saved = []
    monkeypatch.setattr(split, "ensure_dirs", lambda: None)
    monkeypatch.setattr(split, "load_meta", lambda: df)
    monkeypatch.setattr(split, "basic_clean", lambda d: d)
    monkeypatch.setattr(split, "speaker_groups", lambda d, t: ["spk0", "spk0"])
    monkeypatch.setattr(split, "save_meta", saved.append)
    monkeypatch.setattr(sys, "argv", ["02"])
    split.main()
    assert saved[0].group.nunique() == 1 and saved[0].split.nunique() == 1


def test_local_clips_do_not_overwrite_each_other(tmp_path, monkeypatch):
    dl = importlib.import_module("01_download_data")
    monkeypatch.setattr(dl, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(dl, "META", tmp_path / "clips" / "metadata.csv")
    src = tmp_path / "one" / "wavs"
    for name in ("aibek/1.wav", "aigul/1.wav", "1.wav", "1.flac"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        A.save(src / name, np.zeros(1600, np.float32))
    rows = []
    dl.add_local(src, 1, "positive", 1, rows)
    assert len({r["path"] for r in rows}) == 4
    assert all((tmp_path / "clips" / r["path"]).exists() for r in rows)

    # another folder that is also called "wavs" must not replace the first one
    dl.save_meta(pd.DataFrame(rows), dl.META)
    other = tmp_path / "two" / "wavs"
    other.mkdir(parents=True)
    A.save(other / "1.wav", np.zeros(1600, np.float32))
    with pytest.raises(SystemExit):
        dl.add_local(other, 0, "negative", 1, [])
    dl.add_local(src, 1, "positive", 1, [])       # importing the same folder again is fine


@pytest.mark.skipif(not (MODELS_DIR / "embedding_model.onnx").exists(),
                    reason="run scripts/00_download_models.py first")
def test_detector_reads_config(tmp_path, monkeypatch):
    from akylai import detector as D
    from akylai import model as M
    from akylai.cfg import load_config

    head = tmp_path / "h.onnx"
    M.export_onnx(M.build("dnn", layer_size=16, n_blocks=1), head, {"suggested_threshold": 0.7})
    assert D.WakeWordDetector(head).cfg["threshold"] == 0.7              # YAML null -> model's own
    cfg = load_config()
    cfg["detector"].update(threshold=0.9, patience=5)
    monkeypatch.setattr(D, "load_config", lambda: cfg)
    det = D.WakeWordDetector(head)
    assert (det.cfg["threshold"], det.cfg["patience"]) == (0.9, 5)       # YAML wins over the model
    assert D.WakeWordDetector(head, threshold=0.3).cfg["threshold"] == 0.3   # argument wins over all
