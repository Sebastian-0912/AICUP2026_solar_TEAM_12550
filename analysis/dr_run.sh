#!/bin/bash
# Run a list of experiments over folds and seeds, N at a time; finished runs are skipped.
# Usage: analysis/dr_run.sh "<exps>" "<folds>" "<seeds>" [parallel=3] [extra args]
cd "$(dirname "$0")/.."
# activate the conda environment before calling this script
EXPS=$1; FOLDS=$2; SEEDS=$3; PAR=${4:-3}; EXTRA=$5
for e in $EXPS; do for s in $SEEDS; do for f in $FOLDS; do
  [ -f outputs/domain_representation/runs/$e/${f}_s$s.json ] || echo "--exp $e --fold $f --seed $s${EXTRA:+ $EXTRA}"
done; done; done | xargs -P $PAR -L 1 python analysis/dr_train.py
echo "ALL DONE $(date)"
