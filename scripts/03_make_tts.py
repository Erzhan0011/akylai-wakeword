"""Generate extra training clips with text-to-speech: more «акылай» voices + hard negatives (кулай, алтынай...).

    python scripts/03_make_tts.py --backend mms --n-pos 2000 --n-neg 4000
    python scripts/03_make_tts.py --backend custom --custom mytts:synth      # your own TTS (e.g. KaniTTS)

Backends
  espeak : espeak-ng Kyrgyz voice x ~90 voice variants. Robotic, but free, instant, offline; good for
           cheap extra hard negatives and smoke tests (apt install espeak-ng).
  mms    : facebook/mms-tts-kir (open Kyrgyz TTS, one base voice; variety comes from sampling noise,
           speed and pitch changes). Works out of the box.
  custom : any python function `synth(text: str, voice: int) -> (np.ndarray, sample_rate)`, given as
           module:function. Use it to plug in the KaniTTS model/API the organisers give access to -
           many different voices matter more than anything else here.

Positives are generated so that the wake word is the LAST word (its end = clip end), which matches how
the streaming detector sees it.
"""
import _common  # noqa: F401
import argparse
import importlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from tqdm import tqdm

from akylai import audio as A
from akylai.config import CLIPS_DIR, REPO_ROOT, ensure_dirs
from akylai.dataset import META, load_meta, save_meta

# Phrase lists live in configs/true.json ({"positive": [...]}) and configs/false.json
# ({"confusables": [...], "general": [...]}). Positives must END with «Акылай»: the clip end is
# stored as the wake word's end.
PHRASES_TRUE = REPO_ROOT / "configs" / "true.json"
PHRASES_FALSE = REPO_ROOT / "configs" / "false.json"


def load_phrases(true_path: Path, false_path: Path):
    pos = json.loads(true_path.read_text(encoding="utf-8"))["positive"]
    neg = json.loads(false_path.read_text(encoding="utf-8"))
    bad = [p for p in pos if not p.rstrip("!?.… ").lower().endswith("акылай")]
    if bad:
        raise SystemExit(f"{true_path.name}: these positives do not end with «Акылай»: {bad}")
    leaked = [p for p in neg["confusables"] + neg["general"] if "акылай" in p.lower()]
    if leaked:
        raise SystemExit(f"{false_path.name}: these negatives contain «Акылай»: {leaked}")
    return pos, neg["confusables"], neg["general"]


class EspeakBackend:
    def __init__(self):
        import shutil
        import subprocess
        import tempfile
        if not shutil.which("espeak-ng"):
            raise SystemExit("espeak-ng not installed: apt install espeak-ng")
        out = subprocess.run(["espeak-ng", "--voices=variant"], capture_output=True, text=True).stdout
        self.variants = [""] + [l.split()[3] for l in out.splitlines()[1:] if len(l.split()) > 3]
        self.sp, self.tmp = subprocess, tempfile.mkdtemp()

    def synth(self, text: str, voice: int):
        import soundfile as sf
        v = self.variants[voice % len(self.variants)]
        path = f"{self.tmp}/x.wav"
        self.sp.run(["espeak-ng", "-v", "ky" + (f"+{v}" if v else ""), "-s", str(random.randint(110, 190)),
                     "-p", str(random.randint(20, 80)), "-w", path, text], check=True)
        x, sr = sf.read(path, dtype="float32")
        return x, sr


class MMSBackend:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kir")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-kir").eval()
        self.sr = self.model.config.sampling_rate

    def synth(self, text: str, voice: int):
        self.torch.manual_seed(voice)
        self.model.noise_scale = random.uniform(0.4, 0.9)
        self.model.noise_scale_duration = random.uniform(0.5, 1.0)
        self.model.speaking_rate = random.uniform(0.8, 1.25)
        with self.torch.no_grad():
            wav = self.model(**self.tok(text.lower(), return_tensors="pt")).waveform[0].numpy()
        return wav, self.sr


def voice_variety(x: np.ndarray) -> np.ndarray:
    """Pitch/formant shift by resampling (changes perceived voice)."""
    f = random.uniform(0.85, 1.18)
    return resample_poly(x, 100, int(round(100 * f))).astype(np.float32)


def trim_silence(x: np.ndarray, below_peak_db: float = 40) -> np.ndarray:
    frame = 320
    e = np.array([A.rms_db(x[i:i + frame]) for i in range(0, max(1, len(x) - frame), frame)])
    idx = np.where(e > np.max(e) - below_peak_db)[0]
    if len(idx) == 0:
        return x
    return x[max(0, idx[0] * frame - 1600): min(len(x), (idx[-1] + 1) * frame + 800)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mms", choices=["espeak", "mms", "custom"])
    ap.add_argument("--custom", help="module:function for the custom backend")
    ap.add_argument("--n-pos", type=int, default=2000)
    ap.add_argument("--n-neg", type=int, default=4000)
    ap.add_argument("--voices", type=int, default=200, help="number of voice ids to cycle through")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--true", type=Path, default=PHRASES_TRUE, help="positive phrases (JSON)")
    ap.add_argument("--false", type=Path, default=PHRASES_FALSE, help="confusable + general phrases (JSON)")
    ap.add_argument("--p-confusable", type=float, default=0.7, help="share of negatives taken from confusables")
    ap.add_argument("--split", default="train", choices=["train", "auto"],
                    help="train (default): TTS only for training; auto: hold out some voices for val/test (smoke tests)")
    args = ap.parse_args()
    ensure_dirs()
    random.seed(args.seed)
    pos_phrases, conf_phrases, gen_phrases = load_phrases(args.true, args.false)

    if args.backend in ("mms", "espeak"):
        be = MMSBackend() if args.backend == "mms" else EspeakBackend()
        synth = be.synth
    else:
        mod, fn = args.custom.split(":")
        synth = getattr(importlib.import_module(mod), fn)

    tag = f"tts_{args.backend}"
    jobs = [("positive", random.choice(pos_phrases)) for _ in range(args.n_pos)]
    for _ in range(args.n_neg):
        if random.random() < args.p_confusable:
            jobs.append(("confusable", random.choice(conf_phrases)))
        else:
            jobs.append(("negative", random.choice(gen_phrases)))

    rows = []
    for i, (kind, text) in enumerate(tqdm(jobs, desc="tts")):
        voice = random.randrange(args.voices)
        try:
            wav, sr = synth(text, voice)
        except Exception as e:
            print("tts failed:", text, e)
            continue
        x = trim_silence(voice_variety(A.to_mono_16k(np.asarray(wav, dtype=np.float32), sr)))
        rel = f"{tag}/{kind}/{i:07d}.wav"
        A.save(CLIPS_DIR / rel, x)
        rows.append(dict(path=rel, label=1 if kind == "positive" else 0, kind=kind, source=tag, real=0,
                         wake_end_ms=int(len(x) / 16) if kind == "positive" else None, text=text,
                         split=None, group=f"{tag}:voice{voice}", duration_ms=int(len(x) / 16)))

    new = pd.DataFrame(rows)
    old = load_meta() if META.exists() else pd.DataFrame()
    if len(old) and len(new):
        old = old[~old.path.isin(new.path)]          # a rerun rewrites 0000000.wav ... -> replace, don't duplicate rows
    df = pd.concat([old, new], ignore_index=True)
    # TTS clips go to train only: the test set must stay made of real/held-out voices.
    if args.split == "train":
        df.loc[df.source == tag, "split"] = "train"
    else:
        import hashlib
        def by_voice(g):
            h = int(hashlib.md5(g.encode()).hexdigest(), 16) % 10
            return "test" if h == 0 else ("val" if h == 1 else "train")
        m = df.source == tag
        df.loc[m, "split"] = df.loc[m, "group"].map(by_voice)
    save_meta(df)
    print(new.groupby("kind").size().to_string())


if __name__ == "__main__":
    main()
