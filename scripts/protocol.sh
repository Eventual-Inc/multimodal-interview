#!/usr/bin/env bash
# Noise floor: 5 folds x 3 seeds of the pooled group k-fold protocol, decoded with the beam.
set -euo pipefail
PY=${PY:-uv run}
EPOCHS=${EPOCHS:-120}
FRAC=${FRAC:-1.0}
TAG=${TAG:-p}
EXTRA=${EXTRA:-}
for fold in 0 1 2 3 4; do
  for seed in 0 1 2; do
    out=runs/${TAG}_f${fold}_s${seed}
    $PY scripts/train_heads.py --fold "$fold" --seed "$seed" --epochs "$EPOCHS" --frac "$FRAC" \
      --out "$out" $EXTRA | tail -1
    echo -n "$TAG fold $fold seed $seed frac $FRAC "
    $PY scripts/decode.py --runs "$out" --split train validation \
      --ids "$out/heldout_ids.json" --fit-splits train validation
  done
done
