"""Many-speaker Kyrgyz wake-word clips: Emolia reference voices -> AkylAI voice clone -> AkylAI TTS.

    # 1. pick one 10-30 s reference clip per unique Emolia speaker (streams shards, no 2 GB download)
    python scripts/akylai_voices.py refs --n 40 --part 0     # each teammate: own --part
    # 2. clone each reference, speak our phrases, delete the clone (needs AKYLAI_API_KEY, Pro plan)
    python scripts/akylai_voices.py gen --consent --n-speakers 2         # small test first
    python scripts/akylai_voices.py gen --system                         # AkylAI's own Kyrgyz voices (no cloning)
    # 3. register (clips land in work/akylai_tts/<kind>/<speaker>_NNN.wav)
    python scripts/01_download_data.py --local-dir work/akylai_tts/positive   --label 1 --kind positive   --real 0 --split train
    python scripts/01_download_data.py --local-dir work/akylai_tts/confusable --label 0 --kind confusable --real 0 --split train
    python scripts/01_download_data.py --local-dir work/akylai_tts/negative   --label 0 --kind negative   --real 0 --split train

The speaker id is kept in refs.csv and in every file name, so a speaker is never cloned twice, and
done.txt lets an interrupted run continue where it stopped.
Quota: each TTS job is billed in whole minutes, so one job speaks a whole batch of phrases. The result is
cut at the pauses that best fit each phrase's length, and every piece is checked with GigaAM speech
recognition: a piece whose text does not match its phrase is thrown away. The raw batch is always kept
in work/akylai_tts/raw/, so `recut` can redo the cutting later without paying again.
"""
import _common  # noqa: F401
import argparse
import csv
import json
import os
import random
import tarfile
import time
from pathlib import Path

import numpy as np

from akylai import audio as A
from akylai.config import ROOT, SR

REPO = Path(__file__).resolve().parent.parent
OUT = ROOT / "akylai_tts"
REFS = ROOT / "emolia_refs"
BASE = os.environ.get("AKYLAI_BASE", "https://akylai.com/api/v1")
SHARDS = ["EN-B{:06d}_yodas", "DE-B{:06d}_yodas", "FR-B{:06d}_yodas", "KO-B{:06d}_yodas",
          "JA-B{:06d}_yodas", "ZH-B{:06d}_standard"]


# ---------- step 1: reference voices from Emolia ----------
def refs(args):
    from huggingface_hub import HfFileSystem
    REFS.mkdir(parents=True, exist_ok=True)
    index = REFS / "refs.csv"
    rows = list(csv.DictReader(index.open(encoding="utf-8"))) if index.exists() else []
    seen = {r["speaker"] for r in rows}
    shards = args.shards or [t.format(args.part) for t in SHARDS]
    per_shard = max(1, args.n // len(shards))
    fs = HfFileSystem()
    for shard in shards:
        got, meta = 0, {}
        with fs.open(f"datasets/laion/Emolia/{shard}.tar.gz", "rb", block_size=1 << 20) as f:
            tar = tarfile.open(fileobj=f, mode="r|gz")
            for m in tar:                                   # members come as <id>.json then <id>.mp3
                stem, ext = os.path.splitext(m.name)
                if ext == ".json":
                    d = json.load(tar.extractfile(m))
                    ok = (10 <= d["duration"] <= 30 and d.get("dnsmos", 0) >= args.min_dnsmos
                          and d["speaker"] not in seen)
                    meta = {stem: d} if ok else {}
                elif ext == ".mp3" and stem in meta:
                    d = meta.pop(stem)
                    path = REFS / f"{d['speaker']}.mp3"
                    path.write_bytes(tar.extractfile(m).read())
                    g = d["emotion_annotation"].get("Gender_best", 0)    # -2 masculine .. +2 feminine
                    rows.append(dict(speaker=d["speaker"], gender="female" if g > 0 else "male",
                                     language=d["language"], duration=d["duration"], path=path.name))
                    seen.add(d["speaker"])
                    got += 1
                    if got >= per_shard:
                        break
        print(f"{shard}: +{got}")
    with index.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speaker", "gender", "language", "duration", "path"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} reference speakers in {index}")


# ---------- cutting one long TTS result into phrases ----------
def _letters(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalpha())


def split_pauses(x: np.ndarray, n: int, weights=None, frame: int = SR // 100, min_gap_ms: int = 80,
                 rel_db: float = -35.0) -> list[np.ndarray] | None:
    """Cut x into n phrases at pauses, picking the pauses so each piece's length fits its phrase.

    The TTS pause between phrases is barely longer than a comma pause, so "the n-1 longest pauses"
    cuts in the wrong places. Instead a small DP picks n-1 pauses whose pieces best match the
    expected durations (proportional to `weights`, e.g. letters per phrase; equal if None).
    """
    nf = len(x) // frame
    rms = np.sqrt((x[:nf * frame].reshape(nf, frame) ** 2).mean(1) + 1e-12)
    voiced = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12)) > rel_db
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return None
    a0, a1 = idx[0], idx[-1] + 1
    gaps, run = [], None                                # (start_frame, end_frame) of pauses inside speech
    for i in range(a0, a1):
        if not voiced[i] and run is None:
            run = i
        elif voiced[i] and run is not None:
            if (i - run) * 10 >= min_gap_ms:
                gaps.append((run, i))
            run = None
    m = len(gaps)
    if m < n - 1:
        return None
    w = np.ones(n) if weights is None else np.maximum(np.asarray(weights, float), 1.0)
    starts = [a0] + [g[1] for g in gaps]                # piece after gap j starts at starts[j + 1]
    ends = [g[0] for g in gaps] + [a1]                  # piece ending at gap j ends at ends[j]
    bonus = [0.3 * np.log(g[1] - g[0]) for g in gaps] + [0.0]   # prefer longer pauses a little
    best = None
    for scale in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95):    # share of the batch that is speech, not pause
        exp = (a1 - a0) * scale * w / w.sum()
        D = np.full((n, m + 1), np.inf)
        P = np.zeros((n, m + 1), int)
        D[0] = [((ends[j] - a0 - exp[0]) / exp[0]) ** 2 - bonus[j] for j in range(m + 1)]
        for k in range(1, n):
            for j in range(k, m + 1):
                for i in range(k - 1, j):
                    c = D[k - 1][i] + ((ends[j] - starts[i + 1] - exp[k]) / exp[k]) ** 2 - bonus[j]
                    if c < D[k][j]:
                        D[k][j], P[k][j] = c, i
        if best is None or D[n - 1][m] < best[0]:
            seq = [m]
            for k in range(n - 1, 0, -1):
                seq.append(P[k][seq[-1]])
            best = (D[n - 1][m], seq[::-1])
    if not np.isfinite(best[0]):
        return None
    pad = 5                                             # 50 ms
    segs, s0 = [], a0
    for j in best[1]:
        segs.append(x[max(0, s0 - pad) * frame:(ends[j] + pad) * frame])
        s0 = starts[j + 1] if j < m else a1
    if any(not (0.3 * SR <= len(s) <= 6 * SR) for s in segs):
        return None
    return segs


def cut(x: np.ndarray, phrases: list[str]) -> list[np.ndarray] | None:
    weights = [len(_letters(p)) for p in phrases]
    for rel_db in (-35.0, -30.0, -40.0):
        segs = split_pauses(x, len(phrases), weights, rel_db=rel_db)
        if segs is not None:
            return segs
    return None


_ASR = None


def _asr():
    """GigaAM (already used by the repo's verifier). It calls `ffmpeg`, so put the bundled one on PATH."""
    global _ASR
    if _ASR is None:
        import shutil
        if not shutil.which("ffmpeg"):
            import imageio_ffmpeg
            d = ROOT / "bin"
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "ffmpeg.exe").exists() and not (d / "ffmpeg").exists():
                shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), d / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]
        from akylai.verifier import GigaAMVerifier
        _ASR = GigaAMVerifier()
    return _ASR


def matches(heard: str, phrase: str, min_ratio: float = 0.75) -> bool:
    import difflib
    h, p = _letters(heard), _letters(phrase)
    if len(h) > 1.2 * len(p) + 1:                       # a neighbour's word leaked in ("... акылай акылай")
        return False
    return difflib.SequenceMatcher(None, h, p).ratio() >= min_ratio


def write_batch(name: str, kind: str, x: np.ndarray, phrases: list[str], verify: bool = True) -> tuple[int, int]:
    """Keep the raw batch (paid for; re-cut later with `recut`), save one wav per phrase.

    With verify, every piece is transcribed and kept only if the text matches its phrase.
    Returns (kept, rejected)."""
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    A.save(raw / f"{name}__{kind}.wav", x)
    (raw / f"{name}__{kind}.txt").write_text("\n".join(phrases), encoding="utf-8")
    for old in (OUT / kind).glob(f"{name}_[0-9][0-9][0-9].wav"):
        old.unlink()                                    # recut must not leave stale pieces behind
    segs = cut(x, phrases)
    if segs is None:
        return 0, len(phrases)
    (OUT / kind).mkdir(exist_ok=True)
    kept, log = 0, []
    for i, (seg, phrase) in enumerate(zip(segs, phrases)):
        heard = _asr().transcribe(seg) if verify else ""
        ok = not verify or matches(heard, phrase)
        log.append(f"{'OK ' if ok else 'BAD'} {i:03d} {phrase} | {heard}")
        if ok:
            A.save(OUT / kind / f"{name}_{i:03d}.wav", seg)
            kept += 1
    (OUT / kind / f"{name}.txt").write_text("\n".join(log), encoding="utf-8")
    return kept, len(phrases) - kept


def recut(args):
    """Re-cut saved raw batches (no API calls), e.g. after changing the cutting settings."""
    for t in sorted((OUT / "raw").glob("*.txt")):
        name, kind = t.stem.split("__")
        phrases = t.read_text(encoding="utf-8").split("\n")
        kept, bad = write_batch(name, kind, A.load(t.with_suffix(".wav")), phrases, verify=not args.no_verify)
        print(f"  {name} {kind}: {kept} clips kept, {bad} rejected")


# ---------- step 2: AkylAI API ----------
class Api:
    def __init__(self):
        import requests
        key = os.environ.get("AKYLAI_API_KEY")
        if not key:
            raise SystemExit("set AKYLAI_API_KEY first (Pro plan key from the API keys page)")
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {key}"

    def call(self, method, path, **kw):
        while True:
            r = self.s.request(method, path if path.startswith("http") else BASE + path, timeout=300, **kw)
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", "5")))
                continue
            if r.status_code == 503:
                time.sleep(30)
                continue
            if r.status_code >= 400:
                err = r.json().get("error", {})
                raise RuntimeError(f"{r.status_code} {err.get('code')}: {err.get('message')} {err.get('details', '')}")
            return r

    def wait(self, job):
        while job["status"] in ("queued", "processing"):
            time.sleep(2)
            job = self.call("GET", f"/jobs/{job['id']}").json()
        if job["status"] != "succeeded":
            raise RuntimeError(f"job {job['id']} {job['status']}: {job.get('error')}")
        return job

    def tts(self, text, voice_id) -> np.ndarray:
        job = self.wait(self.call("POST", "/tts", json={"text": text, "voiceId": voice_id}).json())
        return A.decode_bytes(self.call("GET", job["result"]["audioUrl"]).content)


def gen(args):
    api = Api()
    true = json.loads((REPO / "configs" / "true.json").read_text(encoding="utf-8"))["positive"]
    false = json.loads((REPO / "configs" / "false.json").read_text(encoding="utf-8"))
    batches = [("positive", true, args.n_pos), ("confusable", false["confusables"], args.n_conf),
               ("negative", false["general"], args.n_neg)]
    done_file = OUT / "done.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()

    if args.system:
        vs = api.call("GET", "/voices", params={"language": "ky"}).json()["voices"]
        voices = [(f"sys_{v['name']}", v["id"], None) for v in vs if v["type"] == "system" and v["available"]]
    else:
        if not args.consent:
            raise SystemExit("cloning needs --consent: AkylAI asks you to confirm you have the right to clone "
                             "each voice. Read docs/akylai_voices.md first.")
        rows = list(csv.DictReader((REFS / "refs.csv").open(encoding="utf-8")))
        voices = [(r["speaker"], None, r) for r in rows]
    voices = [v for v in voices if v[0] not in done][:args.n_speakers]
    print(f"{len(voices)} voices to do ({len(done)} already done)")

    rng = random.Random(args.seed)
    for name, voice_id, ref in voices:
        try:
            if ref is not None:                                         # clone, use, delete
                with (REFS / ref["path"]).open("rb") as f:
                    job = api.call("POST", "/voices", files={"file": (ref["path"], f, "audio/mpeg")},
                                   data={"name": name[:100], "gender": ref["gender"], "language": "ky",
                                         "consent": "true"}).json()
                voice_id = api.wait(job)["result"]["voice"]["id"]
            for kind, pool, n in batches:
                if n <= 0:
                    continue
                phrases = rng.sample(pool, min(n, len(pool)))
                text = "\n\n".join(p if p[-1] in ".!?…" else p + "." for p in phrases)
                kept, bad = write_batch(name, kind, api.tts(text, voice_id), phrases, verify=not args.no_verify)
                print(f"  {name} {kind}: {kept} clips kept, {bad} rejected")
        except RuntimeError as e:
            print(f"  {name}: {e}")
            if "limit_reached" in str(e):                               # monthly quota gone
                break
            continue
        finally:
            if ref is not None and voice_id:
                try:
                    api.call("DELETE", f"/voices/{voice_id}")           # free the clone slot
                except RuntimeError as e:
                    print(f"  could not delete clone {voice_id}: {e}")
        with done_file.open("a", encoding="utf-8") as f:
            f.write(name + "\n")
    me = api.call("GET", "/me").json()["usage"]
    print("usage this month:", {k: v for k, v in me.items() if k != "period"})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs", help="pick reference clips from Emolia")
    r.add_argument("--n", type=int, default=40, help="new speakers to pick (spread over the shards)")
    r.add_argument("--part", type=int, default=0, help="teammate number: each one reads other shards, so no "
                   "speaker is picked twice across the team")
    r.add_argument("--shards", nargs="*", help="explicit shard names (overrides --part)")
    r.add_argument("--min-dnsmos", type=float, default=3.2, help="speech quality filter")
    g = sub.add_parser("gen", help="clone + TTS through the AkylAI API")
    g.add_argument("--consent", action="store_true", help="you confirm you have the right to clone these voices")
    g.add_argument("--system", action="store_true", help="use AkylAI's built-in Kyrgyz voices instead of clones")
    g.add_argument("--n-speakers", type=int, default=1000)
    g.add_argument("--n-pos", type=int, default=20, help="wake-word phrases per voice (one TTS job)")
    g.add_argument("--n-conf", type=int, default=20, help="confusable phrases per voice (one TTS job)")
    g.add_argument("--n-neg", type=int, default=10, help="general phrases per voice (one TTS job)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--no-verify", action="store_true", help="skip the GigaAM check of every clip")
    rc = sub.add_parser("recut", help="re-cut saved raw batches without calling the API")
    rc.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    {"refs": refs, "gen": gen, "recut": recut}[args.cmd](args)


if __name__ == "__main__":
    main()
