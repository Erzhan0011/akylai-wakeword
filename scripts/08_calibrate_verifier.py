"""Check how well GigaAM separates «акылай» from look-alike words, and pick verifier_accept.

    python scripts/08_calibrate_verifier.py --split val --max-clips 500

Prints, for several accept thresholds, the share of positives kept and confusables rejected,
plus the most frequent transcripts - useful to spot what GigaAM hears instead of «акылай».
"""
import _common  # noqa: F401
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from akylai import audio as A
from akylai.config import REPORTS_DIR
from akylai.dataset import abs_path, load_meta
from akylai.verifier import GigaAMVerifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-clips", type=int, default=500)
    ap.add_argument("--language", default="ky")
    args = ap.parse_args()

    df = load_meta()
    df = df[(df.split == args.split) & df.label.isin([0, 1])]
    parts = [g.sample(min(len(g), args.max_clips), random_state=0) for _, g in df.groupby(["label", "kind"])]
    df = pd.concat(parts)
    ver = GigaAMVerifier(language=args.language)
    res = []
    for r in tqdm(df.itertuples(), total=len(df)):
        x = A.load(abs_path(r.path))
        x = np.concatenate([np.zeros(4000, np.float32), x, np.zeros(4000, np.float32)])
        s, text = ver.score(x)
        res.append(dict(path=r.path, label=r.label, kind=r.kind, real=r.real, asr_score=s, asr_text=text))
    out = pd.DataFrame(res)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS_DIR / "verifier_calibration.csv", index=False)

    pos = out[out.label == 1].asr_score.values
    conf = out[(out.label == 0) & (out.kind == "confusable")].asr_score.values
    neg = out[(out.label == 0) & (out.kind != "confusable")].asr_score.values
    print(f"\nlanguage used: {ver.language}\n\naccept  keep_pos  pass_confusable  pass_other_neg")
    for t in (0.7, 0.75, 0.8, 0.84, 0.88, 0.92, 0.96):
        print(f"{t:5.2f}   {np.mean(pos >= t) * 100:6.1f}%   {np.mean(conf >= t) * 100:8.1f}%"
              f"   {np.mean(neg >= t) * 100:8.1f}%")
    print("\nwhat GigaAM hears on positives:", Counter(out[out.label == 1].asr_text.str.lower()).most_common(15))
    print("\nconfusables that pass 0.84:", out[(out.label == 0) & (out.asr_score >= 0.84)].asr_text.tolist()[:20])


if __name__ == "__main__":
    main()
