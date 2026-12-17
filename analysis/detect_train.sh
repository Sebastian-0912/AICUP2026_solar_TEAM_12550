#!/usr/bin/env bash
# Run the bundled PRB detector on the TRAIN images (EO + IR) with the same settings as the baseline's
# `detect` step (img 1280, conf 0.05, iou 0.45). Output: outputs/analysis/detect/train_{EO,IR}/labels/*.txt
# Usage: bash analysis/detect_train.sh [weights]   (run from repo root, conda env AICUP active)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$ROOT/baseline/prb/runs/train/pv/weights/best.pt}
OUT=$ROOT/outputs/analysis/detect
for MOD in EO IR; do
  rm -rf "$OUT/train_$MOD"   # detect.py appends to txt files, so clear old results
  (cd "$ROOT/baseline/prb" && python detect.py --weights "$W" --source "$ROOT/data/train/$MOD/image" \
     --img-size 1280 --conf-thres 0.05 --iou-thres 0.45 --save-txt --save-conf --nosave --no-trace \
     --device 0 --project "$OUT" --name "train_$MOD" --exist-ok)
done
echo "labels: $(ls $OUT/train_EO/labels | wc -l) EO, $(ls $OUT/train_IR/labels | wc -l) IR"
