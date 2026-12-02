"""Cut a piece of Kyrgyz speech (cartoon, podcast, video) into separate words -> new training clips.

    pip install yt-dlp
    python scripts/09_split_words.py                     # finds «Амантай менен Айтуяк» on YouTube itself
    python scripts/09_split_words.py --url "https://www.youtube.com/watch?v=..." --start 00:02:00 --minutes 6
    python scripts/09_split_words.py --file my_cartoon.mp4 --start 00:02:00 --minutes 6

What happens
  1. yt-dlp downloads only the audio of [start, start+minutes] (or the local file is cut with ffmpeg);
  2. facebook/mms-1b-all (Kyrgyz adapter "kir") recognises the speech with a time stamp for every word;
  3. every word is saved as its own wav (+50 ms margin) in work/clips/words/<source>/;
  4. each word is compared with «акылай»:
       similar names / words (Амантай, Айтуяк, алай ...)  -> kind=confusable  (hard negatives)
       other words                                         -> kind=negative
       words that look like «акылай» itself                -> NOT added, saved to reports/words_check/
     and rows are appended to metadata.csv (split=train) -> re-run 04 and 05.
  5. a words.csv table (word, start, end, similarity) is written for listening/checking.

Good sources: Kyrgyz cartoons with many character names, e.g. «Амантай менен Айтуяк» or «Керемет көч»
(Kyrgyzfilm animation channel). Names ending in -ай / -тай are exactly the look-alikes the model confuses.
Use material you are allowed to use for training.
"""
import _common  # noqa: F401
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from akylai import audio as A
from akylai.config import CLIPS_DIR, REPORTS_DIR, ensure_dirs
from akylai.dataset import META, load_meta, save_meta
from akylai.verifier import normalize_text, wake_word_score


def hms_to_s(t: str) -> float:
    parts = [float(p) for p in t.split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def get_audio(args, tmp: Path) -> Path:
    start = hms_to_s(args.start)
    end = start + args.minutes * 60
    out = tmp / "segment.wav"
    if args.url:
        if not shutil.which("yt-dlp"):
            raise SystemExit("pip install yt-dlp")
        sec = f"*{start}-{end}"
        subprocess.run(["yt-dlp", "-q", "-f", "bestaudio", "-x", "--audio-format", "wav",
                        "--download-sections", sec, "-o", str(tmp / "dl.%(ext)s"), args.url], check=True)
        src = next(tmp.glob("dl.*"))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(out)],
                       check=True)
    else:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(end - start),
                        "-i", str(args.file), "-ac", "1", "-ar", "16000", str(out)], check=True)
    return out


def recognise_words(x: np.ndarray, model_id: str, lang: str) -> list[dict]:
    """CTC speech recognition with word time stamps (Hugging Face pipeline)."""
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC, pipeline

    processor = AutoProcessor.from_pretrained(model_id, target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=lang, ignore_mismatched_sizes=True)
    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                   feature_extractor=processor.feature_extractor, device=device)
    res = asr(x.astype(np.float32), chunk_length_s=20, stride_length_s=(4, 2), return_timestamps="word")
    words = []
    for ch in res.get("chunks", []):
        w = normalize_text(ch["text"])
        s, e = ch["timestamp"]
        if w and s is not None and e is not None and e > s:
            words.append(dict(word=w, start=float(s), end=float(e)))
    print("transcript:", res.get("text", "")[:400], "...")
    return words


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--url")
    src.add_argument("--file", type=Path)
    src.add_argument("--search", default="Амантай менен Айтуяк мультфильм",
                     help="YouTube search used when neither --url nor --file is given (first result)")
    ap.add_argument("--start", default="00:00:30", help="hh:mm:ss (skip the opening song)")
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--name", help="short source name for folders (default: from url/file)")
    ap.add_argument("--model", default="facebook/mms-1b-all")
    ap.add_argument("--lang", default="kir")
    ap.add_argument("--margin-ms", type=int, default=50)
    ap.add_argument("--min-ms", type=int, default=120, help="drop fragments shorter than this")
    ap.add_argument("--confusable-score", type=float, default=0.6,
                    help="similarity to «акылай» from which a word counts as a hard negative")
    ap.add_argument("--no-metadata", action="store_true", help="only cut words, do not add to metadata.csv")
    args = ap.parse_args()
    ensure_dirs()
    if not args.url and not args.file:
        args.url = f"ytsearch1:{args.search}"
        print("YouTube search:", args.search)

    if args.name:
        name = args.name
    elif args.file:
        name = re.sub(r"[^\w\-]+", "_", args.file.stem)[:40]
    elif args.url.startswith("ytsearch"):
        name = "youtube_search"
    else:
        name = re.sub(r"[^\w\-]+", "_", args.url.split("=")[-1])[:40]
    with tempfile.TemporaryDirectory() as tmp:
        x = A.load(get_audio(args, Path(tmp)))
    print(f"audio: {len(x) / 16000 / 60:.1f} min")

    words = recognise_words(x, args.model, args.lang)
    out_dir = CLIPS_DIR / "words" / name
    check_dir = REPORTS_DIR / "words_check" / name
    m = args.margin_ms / 1000
    rows, table = [], []
    for i, w in enumerate(words):
        s, e = max(0.0, w["start"] - m), min(len(x) / 16000, w["end"] + m)
        if (e - s) * 1000 < args.min_ms:
            continue
        clip = x[int(s * 16000):int(e * 16000)]
        sim = wake_word_score(w["word"])
        safe = re.sub(r"[^\w]+", "_", w["word"])[:30]
        fname = f"{i:05d}_{safe}.wav"
        if sim >= 0.84:                                   # sounds like the wake word: keep out of negatives
            A.save(check_dir / fname, clip)
            kind = "check"
        else:
            rel = f"words/{name}/{fname}"
            A.save(CLIPS_DIR / rel, clip)
            kind = "confusable" if sim >= args.confusable_score else "negative"
            rows.append(dict(path=rel, label=0, kind=kind, source=f"words:{name}", real=1, wake_end_ms=None,
                             text=w["word"], split="train", group=f"words:{name}", duration_ms=len(clip) // 16))
        table.append(dict(file=fname, word=w["word"], start=round(w["start"], 2), end=round(w["end"], 2),
                          similarity=round(sim, 2), kind=kind))

    tab = pd.DataFrame(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / "words.csv", index=False)
    if rows and not args.no_metadata:
        df = load_meta() if META.exists() else pd.DataFrame()
        save_meta(pd.concat([df, pd.DataFrame(rows)], ignore_index=True))
    print(f"words: {len(tab)} | hard negatives: {(tab.kind == 'confusable').sum() if len(tab) else 0} | "
          f"other negatives: {(tab.kind == 'negative').sum() if len(tab) else 0} | "
          f"to check by ear: {(tab.kind == 'check').sum() if len(tab) else 0}")
    if len(tab):
        print("most similar to «акылай»:")
        print(tab.sort_values("similarity", ascending=False).head(15).to_string(index=False))
    print("clips ->", out_dir)


if __name__ == "__main__":
    main()
