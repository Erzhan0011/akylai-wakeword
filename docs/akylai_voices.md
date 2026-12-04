# Many-speaker wake-word data with the AkylAI API

Goal: hundreds of different voices saying «Акылай» (and confusable words) in Kyrgyz.
Our current TTS data has only a few voices, which is the model's biggest weakness.

```
Emolia (laion/Emolia, CC-BY-4.0)  ->  one 10-30 s clip per unique speaker   (refs)
AkylAI POST /voices                ->  clone that voice, speaking Kyrgyz      (gen)
AkylAI POST /tts                   ->  20 wake phrases + 20 confusables + 10 general phrases
AkylAI DELETE /voices/{id}         ->  free the clone slot, go to the next speaker
```

Script: `scripts/akylai_voices.py`. The speaker id (e.g. `DE_8GH9aZYOtCQ_SPEAKER_11`) is kept in
`work/emolia_refs/refs.csv` and in every clip name, so a speaker is never cloned twice.

## Who does what

Everyone uses the **same team AkylAI account** (one monthly budget), so split the work:

| Teammate | `--part` | Does |
|---|---|---|
| 1 | 0 | `gen --system` (built-in voices, once for the team) + cloned voices |
| 2 | 1 | cloned voices |
| 3 | 2 | cloned voices |

`--part` makes each person read different Emolia shards, so nobody picks the same speakers.

**Only teammate 1 runs `gen --system`.** The system voices are the same 66 voices for everyone, so a
second run would only duplicate them and burn quota. Everyone else uses only cloned voices.
Agree on how many voices each person makes, so the team stays within the quota (see the Quota section).

## 1. One-time setup (Windows, PowerShell)

```powershell
git clone https://github.com/Erzhan0011/akylai-wakeword.git
cd akylai-wakeword
git checkout main; git pull
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. API key — each person gets their own

The account owner creates **one key per teammate** on the AkylAI *API keys* page (Pro plan) and
sends it privately. Each key can be revoked on its own, so a leaked key doesn't break everyone else's.

- Never paste the key into chat, Git, Slack channels, or any file in the repo.
- Set it only in your own terminal. It lasts until you close the window:
  ```powershell
  $env:AKYLAI_API_KEY = "sk_live_..."
  $env:PYTHONUTF8 = 1
  ```

## 3. Consent — decided by the team lead before anyone clones

`POST /voices` makes you confirm *"you have the right to clone this voice"*. Emolia speakers are people
from YouTube and podcasts who never agreed to be cloned. CC-BY covers the recordings, not necessarily
cloning a person's voice. The script refuses to clone without `--consent`.

Clearly OK without that question:
- AkylAI's own system voices (`gen --system`).
- Teammates and friends who agree. Put their 10–30 s recording into `work/emolia_refs/` and add
  a row to `refs.csv` (`speaker,gender,language,duration,path`).

## 4. Run

Replace `N` with your `--part` number.

```powershell
# a) pick 40 reference voices (streams Emolia: a few minutes, nothing big is downloaded)
.venv\Scripts\python scripts/akylai_voices.py refs --n 40 --part N

# b) teammate 1 only: AkylAI's built-in Kyrgyz voices
.venv\Scripts\python scripts/akylai_voices.py gen --system

# c) cloned voices: test with 2 first and LISTEN to work/akylai_tts/positive/*.wav
.venv\Scripts\python scripts/akylai_voices.py gen --consent --n-speakers 2
#    sounds good? continue (already-done voices are skipped)
.venv\Scripts\python scripts/akylai_voices.py gen --consent --n-speakers 20
```

`gen` prints one line per batch and finishes with the account's usage for this month.
If it stops (network, quota), run the same command again. It continues from `work/akylai_tts/done.txt`.

## 5. Hand the clips over

Zip `work/akylai_tts/` and send it to whoever trains (do not commit it, `work/` is git-ignored).
The trainer unzips each person's zip into its own folder, e.g. `work/akylai_tts_p1/`, and registers it:

```powershell
foreach ($k in "positive","confusable","negative") {
  $lab = if ($k -eq "positive") { 1 } else { 0 }
  .venv\Scripts\python scripts/01_download_data.py --local-dir work/akylai_tts_p1/$k --label $lab --kind $k --real 0 --split train
}
```

Then retrain: `04_extract_features.py` → `05_train.py --steps 6000` → `06_evaluate.py`.

## Quota (Pro plan, per month, shared by the whole team and the web app)

| Resource | Limit | Use per voice |
|---|---|---|
| Audio minutes (TTS) | 750 | 3 (one job per batch; every job is billed as at least 1 whole minute) |
| Voice clones | 20 | 1, deleted right after use |
| Rate | 5 clones/min, 30 TTS/min | the script waits automatically on HTTP 429 |

- **Audio minutes:** about 250 voices per month for the whole team.
- **Clones:** if AkylAI counts 20 per month (not 20 saved at once), the team gets only **20 cloned
  voices per month**. Teammate 1's first test shows which one in the usage line. If it's per month,
  give each person about 6 voices.
- **System voices** cost audio minutes but no clones.
- **Why phrases are batched:** one long job is spoken and then cut into phrases, which saves minutes.
  Each piece is checked with GigaAM speech recognition (downloaded once on the first run, runs on your
  PC, free): a wake-word piece must end in «Акылай», the others must not contain it. The batch is cut by
  the word times GigaAM reports, or at the pauses if that keeps more clips. This takes a minute or two per
  voice without a GPU.
- **Nothing paid for is lost:** the uncut audio stays in `work/akylai_tts/raw/`.
  `python scripts/akylai_voices.py recut` redoes the cutting without calling the API. Run it once after
  updating the script: it replaces the clips in `positive/`, `confusable/` and `negative/`.

## Check before handing over

- Listen to about 10 clips from `work/akylai_tts/positive/`. Each must be one phrase ending in «Акылай»,
  not cut off and not two phrases together.
- `<speaker>.txt` next to the clips shows `OK` / `BAD`, the length, and what speech recognition heard.
- `gen` prints `N clips kept, M rejected` per batch. Many rejected (more than about 5 of 20): stop and tell
  whoever maintains the script.

## Errors

| Message | Meaning |
|---|---|
| `set AKYLAI_API_KEY first` | key not set in this terminal window |
| `401 invalid_api_key` | key typo or revoked |
| `403 api_access_not_in_plan` | the account is not on Pro |
| `402 limit_reached` | monthly minutes are used up; the script stops |
| `402 voice_limit_reached` | clone slots are full; delete old clones in the web app |
