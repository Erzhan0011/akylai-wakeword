"""Download the small base models: openWakeWord feature models + Silero VAD (GitHub releases),
and the two existing AkylAI models used as baselines (from the team's GitHub repos).

    python scripts/00_download_models.py
"""
import _common  # noqa: F401
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from akylai.config import MODELS_DIR, ensure_dirs

OWW = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
FILES = {
    "melspectrogram.onnx": OWW + "melspectrogram.onnx",
    "embedding_model.onnx": OWW + "embedding_model.onnx",
    "silero_vad.onnx": OWW + "silero_vad.onnx",
}
BASELINE_REPOS = {
    # repo url -> {file inside repo: name in work/models}
    "https://github.com/simonlobgromov/Akylai_SS_GRun_client": {"wake_model/akylay_kws_V_1.pth": "baseline_crnn.pth"},
    "https://github.com/thezholdoshbekov/openww-AkylAi": {"training/akylai/models/akylai_real.onnx": "baseline_oww.onnx"},
}


def main():
    ensure_dirs()
    for name, url in FILES.items():
        dst = MODELS_DIR / name
        if dst.exists():
            print("ok  ", name)
            continue
        print("get ", name)
        urllib.request.urlretrieve(url, dst)
    for repo, files in BASELINE_REPOS.items():
        if all((MODELS_DIR / n).exists() for n in files.values()):
            print("ok  ", ", ".join(files.values()))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "-q", "--depth", "1", repo, tmp], check=True)
            for src, name in files.items():
                shutil.copy(Path(tmp) / src, MODELS_DIR / name)
                print("get ", name, "<-", repo)
    print("models in", MODELS_DIR)


if __name__ == "__main__":
    main()
