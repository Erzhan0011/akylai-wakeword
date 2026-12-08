"""Stage + register all data (AkylAI TTS folders, real voices, look-alikes). Run from the repo root.

    .venv/Scripts/python scripts/prepare_data.py --dry-run     # only show what would happen
    .venv/Scripts/python scripts/prepare_data.py               # do it (backs up metadata.csv first)

Real recordings: work/real_voices/<person>/positive/*.ogg|wav  and  .../negative/*
People listed in TEST_PEOPLE, or in a folder named test_<name>, go to test (never trained on); everyone else to train.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [".", "scripts"]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from akylai import audio as A  # noqa: E402
from akylai.dataset import CLIPS_DIR, META  # noqa: E402

TEST_PEOPLE: set[str] = set()          # e.g. {"aibek"}: held out for an honest real-voice test
MIN_POS_S = 0.5                        # shorter "positives" are fragments like "кылай"
STAGE = Path("work/import_v3")
OLD_PREFIXES = ("local__akylai_sys_", "local__akylai_p0_")   # AkylAI clips from v2, replaced by the recut


def trim_end(x):
    """Real voice notes end with silence or room noise: cut 150 ms after the last loud part (> -10 dB)."""
    fr = 160
    nf = len(x) // fr
    rms = np.convolve(np.sqrt((x[:nf * fr].reshape(nf, fr) ** 2).mean(1)), np.ones(5) / 5, "same")
    loud = np.flatnonzero(20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12) > -10)
    return x[:min(nf, loud[-1] + 15) * fr] if len(loud) else x


def stage(src, name, min_s=0.0, trim=False):
    files = [f for f in sorted(Path(src).glob("*")) if f.suffix.lower() in (".wav", ".ogg", ".mp3", ".m4a", ".opus")]
    dst = STAGE / name
    dst.mkdir(parents=True, exist_ok=True)
    n = short = 0
    for f in files:
        x = A.load(f)
        if trim:
            x = trim_end(x)
        if len(x) < min_s * 16000:
            short += 1
            continue
        A.save(dst / (f.stem + ".wav"), x)
        n += 1
    return n, short


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    plan = []                                                   # (folder, src, label, kind, real, split, min_s, trim)
    for kind, lab in (("positive", 1), ("confusable", 0), ("negative", 0)):
        ms = MIN_POS_S if kind == "positive" else 0.0
        plan += [(f"akylai_sys3_{kind}", f"work/akylai_tts/{kind}", lab, kind, 0, "train", ms, False),
                 (f"akylai_p0a_{kind}", f"work/akylai_tts_part0/{kind}", lab, kind, 0, "train", ms, False),
                 (f"akylai_p0b_{kind}", f"work/akylai_tts_part0_2/{kind}", lab, kind, 0, "train", ms, False)]
    plan.append(("akylai_near_confusable", "work/akylai_near/confusable", 0, "confusable", 0, "train", 0.0, False))
    plan.append(("akylai_v4_positive", "work/akylai_v4/positive", 1, "positive", 0, "train", MIN_POS_S, False))
    plan.append(("akylai_v4_confusable", "work/akylai_v4/confusable", 0, "confusable", 0, "train", 0.0, False))
    plan.append(("akylai_v5_confusable", "work/akylai_v5/confusable", 0, "confusable", 0, "train", 0.0, False))
    plan.append(("akylai_aklai_positive", "work/akylai_aklai/positive", 1, "positive", 0, "train", MIN_POS_S, False))   # «аклай» = «Акылай»
    people = sorted(p for p in Path("work/real_voices").glob("*") if p.is_dir()) if Path("work/real_voices").exists() else []
    for p in people:
        split = "test" if p.name in TEST_PEOPLE or p.name.startswith("test_") else "train"   # test_<name>: never trained on
        for kind, lab in (("positive", 1), ("confusable", 0), ("negative", 0)):
            if (p / kind).exists():
                plan.append((f"real_{p.name}_{kind}", p / kind, lab, kind, 1, split, MIN_POS_S if lab else 0.0, lab == 1))

    df = pd.read_csv(META)
    old = df[df.path.str.startswith(OLD_PREFIXES)]
    print(f"metadata: {len(df)} rows; old AkylAI rows to remove: {len(old)}")
    for name, src, lab, kind, real, split, ms, trim in plan:
        n = len([f for f in Path(src).glob("*") if f.is_file()]) if Path(src).exists() else 0
        print(f"  {name:28s} <- {str(src):40s} files={n:5d} label={lab} kind={kind:10s} real={real} split={split}")
    if args.dry_run:
        return

    shutil.copy2(META, META.with_name("metadata.before_v3.csv"))
    # a rerun mirrors the sources: our own imports are dropped and redone, so a file removed from a source
    # folder (e.g. a bad real clip moved to _rejected) also leaves the dataset
    ours = OLD_PREFIXES + tuple(f"local__{name}/" for name, *_ in plan)
    df[~df.path.str.startswith(ours)].to_csv(META, index=False)
    for d in CLIPS_DIR.glob("local__*"):
        if d.name.startswith(OLD_PREFIXES) or d.name in {f"local__{name}" for name, *_ in plan}:
            shutil.rmtree(d)
    if STAGE.exists():
        shutil.rmtree(STAGE)
    for name, src, lab, kind, real, split, ms, trim in plan:
        if not Path(src).exists():
            continue
        n, short = stage(src, name, ms, trim)
        print(f"{name}: {n} staged, {short} too short")
        subprocess.run([sys.executable, "scripts/01_download_data.py", "--local-dir", str(STAGE / name),
                        "--label", str(lab), "--kind", kind, "--real", str(real), "--split", split],
                       check=True, stdout=subprocess.DEVNULL)
    df = pd.read_csv(META)
    print(f"metadata: {len(df)} rows, duplicate paths: {df.path.duplicated().sum()}")
    print(df.groupby(["split", "label", "real"]).size().to_string())


if __name__ == "__main__":
    main()
