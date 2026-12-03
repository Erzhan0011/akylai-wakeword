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
Quota: each TTS job is billed in whole minutes, so one job speaks a whole batch of phrases and the
result is cut at the pauses. A batch that cannot be cut into exactly that many phrases is dropped.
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
def split_pauses(x: np.ndarray, n: int, frame: int = SR // 100, min_gap_ms: int = 120,
                 rel_db: float = -35.0) -> list[np.ndarray] | None:
    """Cut x into n phrases at its n-1 longest pauses (commas inside a phrase give shorter ones)."""
    nf = len(x) // frame
    rms = np.sqrt((x[:nf * frame].reshape(nf, frame) ** 2).mean(1) + 1e-12)
    voiced = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12)) > rel_db
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return None
    gaps = []                                           # (length, start_frame, end_frame) inside speech
    run_start = None
    for i in range(idx[0], idx[-1] + 1):
        if not voiced[i] and run_start is None:
            run_start = i
        elif voiced[i] and run_start is not None:
            if (i - run_start) * 10 >= min_gap_ms:
                gaps.append((i - run_start, run_start, i))
            run_start = None
    if len(gaps) < n - 1:
        return None
    cuts = sorted(gaps, reverse=True)[:n - 1]
    bounds = [idx[0]] + [c for g in sorted(cuts, key=lambda g: g[1]) for c in g[1:]] + [idx[-1] + 1]
    pad = 5                                             # 50 ms
    segs = [x[max(0, s - pad) * frame:(e + pad) * frame] for s, e in zip(bounds[::2], bounds[1::2])]
    if any(not (0.3 * SR <= len(s) <= 6 * SR) for s in segs):
        return None
    return segs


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
                segs = split_pauses(api.tts(text, voice_id), len(phrases))
                if segs is None:
                    print(f"  {name} {kind}: could not cut into {len(phrases)} phrases, batch dropped")
                    continue
                (OUT / kind).mkdir(exist_ok=True)
                for i, s in enumerate(segs):
                    A.save(OUT / kind / f"{name}_{i:03d}.wav", s)
                (OUT / kind / f"{name}.txt").write_text("\n".join(phrases), encoding="utf-8")
                print(f"  {name} {kind}: {len(segs)} clips")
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
    args = ap.parse_args()
    {"refs": refs, "gen": gen}[args.cmd](args)


if __name__ == "__main__":
    main()
