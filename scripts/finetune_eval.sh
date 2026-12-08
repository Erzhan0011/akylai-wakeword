#!/usr/bin/env bash
# Register all data -> features (cached, only changed folders) -> fine-tune from v2 -> evaluate on real test voices.
#   bash scripts/finetune_eval.sh v2_ft7
# The new model lands in work/runs/<name>/; it becomes the main model only when copied to work/runs/akylai/.
cd "$(dirname "$0")/.." || exit 1
NAME=${1:?usage: bash scripts/finetune_eval.sh <run name>}
export PYTHONUTF8=1
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
L=work/logs; mkdir -p $L
stamp() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $L/${NAME}_progress.txt; }
run() { local step=$1; shift; stamp "start $step"
        if "$@" > $L/${NAME}_$step.txt 2>&1; then stamp "done  $step"; else stamp "FAILED $step - see $L/${NAME}_$step.txt"; exit 1; fi; }

run prepare  $PY scripts/prepare_data.py
run features $PY scripts/04_extract_features.py
rm -rf work/runs/$NAME
run train    $PY scripts/05_train.py --name $NAME --init work/runs/v2/head.pt --lr 0.0002 --steps 5000
run eval     $PY scripts/06_evaluate.py --models work/runs/akylai/akylai.onnx work/runs/$NAME/akylai.onnx \
             --no-baselines --real-only --conditions clean quiet_-25dB noise_snr10 phone_8k everything
stamp "ALL DONE"
