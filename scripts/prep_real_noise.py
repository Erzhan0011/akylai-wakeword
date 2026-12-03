"""Turn real noise recordings (any audio/video: .mp4, .mp3, .wav ...) into 15 s, 16 kHz mono wav clips.

    pip install imageio-ffmpeg        # bundles ffmpeg, no system install needed
    python scripts/prep_real_noise.py                       # work/real_noise/* -> work/real_noise_clips/
    python scripts/01_download_data.py --local-dir work/real_noise_clips --label -1 --kind background

Drop files into work/real_noise/ first. Use recordings WITHOUT speech (traffic, rain, wind, music
without vocals) - anything here is mixed in as background, so «акылай» in it would teach the wrong thing.
"""
import _common  # noqa: F401
import argparse
import re
import subprocess
from pathlib import Path

import soundfile as sf

from akylai.config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "real_noise")
    ap.add_argument("--dst", type=Path, default=ROOT / "real_noise_clips")
    ap.add_argument("--seconds", type=int, default=15)
    args = ap.parse_args()
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    args.src.mkdir(parents=True, exist_ok=True)
    args.dst.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(args.src.iterdir()) if p.is_file()]
    if not files:
        raise SystemExit(f"no files in {args.src} - drop your noise recordings there first")
    used = set()
    for p in files:
        stem = re.sub(r"[^\w\-]+", "_", p.stem).strip("_")[:40] or "noise"   # \w keeps Cyrillic (дождь, пробка)
        base, i = stem, 2
        while stem in used:                             # two sources must never write the same clip names
            stem, i = f"{base}_{i}", i + 1
        used.add(stem)
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(p), "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "segment", "-segment_time", str(args.seconds),
                        str(args.dst / f"{stem}_%03d.wav")], check=True)
        for c in args.dst.glob(stem + "_*.wav"):        # leftover tail shorter than one 2 s window is useless
            if sf.info(c).duration < 2.0:
                c.unlink()
        print(f"{p.name} -> {len(list(args.dst.glob(stem + '_*.wav')))} clips")
    print(f"next: python scripts/01_download_data.py --local-dir {args.dst} --label -1 --kind background")


if __name__ == "__main__":
    main()
