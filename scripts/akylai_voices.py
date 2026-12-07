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
Quota: each TTS job is billed in whole minutes, so one job speaks a whole batch of phrases. AkylAI may
skip, repeat or reorder phrases in a batch, so the result is cut by GigaAM's word times (or at the pauses,
if that gives more clips) and each piece is labelled by what GigaAM hears: in a positive batch a piece is kept if it ends in «Акылай», in the other batches
if it is speech without «Акылай». The raw batch is always kept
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
# How people really call a speaker. In every positive batch, so long phrases never crowd them out.
CORE_POSITIVE = ["Акылай", "Акылай!", "Акылай?", "Акылай, Акылай", "Эй, Акылай", "Салам, Акылай"]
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


# ---------- cutting one long TTS result into labelled pieces ----------
# AkylAI does not reliably speak a batch as written: some voices skip, repeat or reorder phrases, and
# the pause between phrases can be as short as a comma. So the position of a piece says nothing.
# Instead: cut where GigaAM says the words are (fast voices have no pauses) or at every pause, let GigaAM
# listen to each piece, and label it by what was really said.
def _letters(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalpha())


def pieces(x: np.ndarray, frame: int = SR // 100, rel_db: float = -35.0, gap_ms: int = 200,
           max_s: float = 4.0, min_s: float = 0.3) -> list[np.ndarray]:
    """Speech pieces between pauses >= gap_ms; a piece longer than max_s is split again at shorter pauses."""
    nf = len(x) // frame
    if nf == 0:
        return []
    rms = np.sqrt((x[:nf * frame].reshape(nf, frame) ** 2).mean(1) + 1e-12)
    voiced = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12)) > rel_db
    out, start, quiet = [], None, 0
    for i, v in enumerate(list(voiced) + [False] * (gap_ms // 10 + 1)):
        if v:
            start = i if start is None else start
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet * 10 >= gap_ms:
                end = i - quiet + 1
                seg = x[max(0, start - 5) * frame:min(nf, end + 5) * frame]      # 50 ms margin
                if len(seg) > max_s * SR and gap_ms > 60:
                    out += pieces(seg, frame, rel_db, gap_ms // 2, max_s, min_s)
                elif len(seg) >= min_s * SR:
                    out.append(seg)
                start, quiet = None, 0
    return out


def ends_with_wake_word(heard: str, min_ratio: float = 0.8) -> bool:
    """«... Акылай» - last word, or the last two joined (ASR often writes "акыл ай").
    The ratio must be above min_ratio: a cut-off "акыл" or "алай" scores exactly 0.8."""
    import difflib
    words = heard.lower().split()
    tails = [_letters(words[-1]), _letters("".join(words[-2:]))] if words else []
    return any(difflib.SequenceMatcher(None, t, "акылай").ratio() > min_ratio for t in tails)


def keep(kind: str, heard: str) -> bool:
    if kind == "positive":
        return ends_with_wake_word(heard)
    from akylai.verifier import wake_word_score
    # confusable / general batches never contain «Акылай» in the text (03 checks false.json),
    # so any real speech is a valid negative; the score check is only a guard against TTS surprises
    # also reject «акылай» hidden across a word break ("салама кылай" = «Салам, Акылай»)
    return len(_letters(heard)) >= 2 and wake_word_score(heard) < 0.95 and "акылай" not in _letters(heard)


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


def word_spans(kind: str, words: list[str], phrases: list[str]) -> list[tuple[int, int]]:
    """(first, last) word index of every phrase found in the transcript of a whole batch."""
    if kind == "positive":                              # every phrase ends with the wake word
        out, a = [], 0
        for i, w in enumerate(words):
            split = i > a and len(_letters(words[i - 1] + w)) <= 8 and ends_with_wake_word(words[i - 1] + w)
            if ends_with_wake_word(w) or split:         # split: ASR wrote "акыл ай"
                out.append((a, i))
                a = i + 1
        return out
    import difflib
    heard = "".join(map(_letters, words))
    owner = [i for i, w in enumerate(words) for _ in _letters(w)]          # letter -> word
    text = "".join(map(_letters, phrases))
    at = {}                                                                # letter of text -> word
    for b in difflib.SequenceMatcher(None, text, heard, autojunk=False).get_matching_blocks():
        at.update((b.a + k, owner[b.b + k]) for k in range(b.size))
    out, pos = [], 0
    for p in phrases:
        hit = [at[c] for c in range(pos, pos + len(_letters(p))) if c in at]
        pos += len(_letters(p))
        if hit and (not out or min(hit) > out[-1][1]):
            out.append((min(hit), max(hit)))
    return out


def pieces_by_words(x: np.ndarray, kind: str, phrases: list[str], min_s: float = 0.3,
                    max_s: float = 6.0) -> list[np.ndarray]:
    """Cut a batch between words, using GigaAM's word times: works for voices that make no pauses."""
    frame = SR // 100
    nf = len(x) // frame
    if nf < 3:
        return []
    level = np.convolve(np.sqrt((x[:nf * frame].reshape(nf, frame) ** 2).mean(1)), np.ones(3) / 3, "same")

    def quietest(t: float, r: float = 0.12) -> float:   # word times are ~40 ms coarse: snap to the dip nearby
        a, b = max(0, int((t - r) * 100)), min(nf, int((t + r) * 100) + 1)
        return (a + int(np.argmin(level[a:b]))) / 100 if b > a else t

    asr, total = _asr(), len(x) / SR
    tmp = os.path.join(asr._tmp, "batch.wav")
    words, s = [], 0.0
    while s < total - 0.2:                              # GigaAM takes short audio only: ~17 s at a time
        e = total if total - s <= 20 else quietest(s + 17, 3.0)
        A.save(tmp, x[int(s * SR):int(e * SR)])
        res = asr.model.transcribe(tmp, word_timestamps=True, language=asr.language)["raw"]
        words += [(w.text, w.start + s, w.end + s) for w in res.words or []]
        s = e
    out = []
    for a, b in word_spans(kind, [w[0] for w in words], phrases):
        t0 = quietest((words[a - 1][2] + words[a][1]) / 2) if a else max(0.0, words[a][1] - 0.1)
        t1 = quietest((words[b][2] + words[b + 1][1]) / 2) if b + 1 < len(words) else min(total, words[b][2] + 0.1)
        seg = x[int(t0 * SR):int(t1 * SR)]
        if min_s * SR <= len(seg) <= max_s * SR:
            out.append(seg)
    return out


def write_batch(name: str, kind: str, x: np.ndarray, phrases: list[str], verify: bool = True) -> tuple[int, int]:
    """Keep the raw batch (paid for; `recut` can redo this later), then save every piece that GigaAM
    confirms (positive: ends in «Акылай»; others: speech without it). Returns (kept, rejected).

    Cut by word times first; unless that found every phrase, also cut at the pauses and use the better one."""
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    A.save(raw / f"{name}__{kind}.wav", x)
    (raw / f"{name}__{kind}.txt").write_text("\n".join(phrases), encoding="utf-8")
    (OUT / kind).mkdir(exist_ok=True)
    for old in (OUT / kind).glob(f"{name}_[0-9][0-9][0-9].wav"):
        old.unlink()                                    # recut must not leave stale pieces behind
    best, kept = [], -1                                 # [(piece, heard, ok)]
    for cut in ((lambda: pieces_by_words(x, kind, phrases)), (lambda: pieces(x))) if verify else (lambda: pieces(x),):
        heard = [(seg, _asr().transcribe(seg) if verify else "") for seg in cut()]
        checked = [(seg, h, not verify or keep(kind, h)) for seg, h in heard]
        n = sum(ok for *_, ok in checked)
        if n > kept:
            best, kept = checked, n
        if kept >= len(phrases):
            break
    log = []
    for i, (seg, h, ok) in enumerate(best):
        log.append(f"{'OK ' if ok else 'BAD'} {i:03d} {len(seg) / SR:4.2f}s | {h}")
        if ok:
            A.save(OUT / kind / f"{name}_{i:03d}.wav", seg)
    (OUT / kind / f"{name}.txt").write_text("\n".join(log), encoding="utf-8")
    return kept, len(best) - kept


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
        import uuid
        import requests
        if method == "POST":                            # a retried POST is answered once, never charged twice
            kw["headers"] = {**kw.get("headers", {}), "Idempotency-Key": str(uuid.uuid4())}
        for attempt in range(8):
            try:
                r = self.s.request(method, path if path.startswith("http") else BASE + path, timeout=300, **kw)
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(30)                          # network hiccup
                continue
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", "5")))
                continue
            if r.status_code >= 500 or (r.status_code == 409 and "idempotency_in_progress" in r.text):
                time.sleep(30)                          # server hiccup (502/503 pages are not JSON)
                continue
            if r.status_code >= 400:
                try:
                    err = r.json().get("error", {})
                except ValueError:
                    err = {"message": r.text[:200]}
                raise RuntimeError(f"{r.status_code} {err.get('code')}: {err.get('message')} {err.get('details', '')}")
            return r
        raise RuntimeError(f"{method} {path}: AkylAI kept failing, try again later")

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
    if args.conf_phrases:                               # targeted near-misses instead of the general list
        false["confusables"] = json.loads(Path(args.conf_phrases).read_text(encoding="utf-8"))["confusables"]
        if any("акылай" in p.lower() for p in false["confusables"]):
            raise SystemExit(f"{args.conf_phrases}: a confusable contains «Акылай»")
    batches = [("positive", true, args.n_pos), ("confusable", false["confusables"], args.n_conf),
               ("negative", false["general"], args.n_neg)]
    done_file = OUT / "done.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()

    if args.system:
        vs = api.call("GET", "/voices", params={"language": "ky"}).json()["voices"]
        voices, seen = [], set()
        for v in vs:
            if v["type"] != "system" or not v["available"]:
                continue
            name = f"sys_{v['name']}"
            if name in seen:                            # several system voices share a name (Asel, Azamat ...)
                name += "_" + v["id"][-6:]
            seen.add(name)
            voices.append((name, v["id"], None))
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
                    job = api.call("POST", "/voices", files={"file": (ref["path"], f.read(), "audio/mpeg")},
                                   data={"name": name[:100], "gender": ref["gender"], "language": "ky",
                                         "consent": "true"}).json()
                voice_id = api.wait(job)["result"]["voice"]["id"]
            for kind, pool, n in batches:
                if n <= 0:
                    continue
                core = [p for p in CORE_POSITIVE if p in pool] if kind == "positive" else []
                rest = [p for p in pool if p not in core]
                phrases = core[:n] + rng.sample(rest, min(n - len(core[:n]), len(rest)))
                rng.shuffle(phrases)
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
    g.add_argument("--conf-phrases", help="json {'confusables': [...]} to use instead of configs/false.json")
    ap.add_argument("--out", help="output folder instead of work/akylai_tts (own done.txt, so voices can run again)")
    rc = sub.add_parser("recut", help="re-cut saved raw batches without calling the API")
    rc.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = Path(args.out)
    {"refs": refs, "gen": gen, "recut": recut}[args.cmd](args)


if __name__ == "__main__":
    main()
