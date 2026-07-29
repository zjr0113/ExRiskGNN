#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATASET="${1:-cora}"
ATTACK="${2:-mettack}"
PTB_RATE="${3:-0.10}"
ATTACK_SEED="${ATTACK_SEED:-15}"
SPLIT_SEED="${SPLIT_SEED:-15}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GENERATE_ATTACK="${GENERATE_ATTACK:-1}"
RATE_TAG="${PTB_RATE//./p}"
ARTIFACT_TAG="${DATASET}_${ATTACK}_r${RATE_TAG}_s${ATTACK_SEED}"

ATTACK_ARGS=(
  --dataset "$DATASET"
  --attack "$ATTACK"
  --ptb_rate "$PTB_RATE"
  --attack_seed "$ATTACK_SEED"
  --split_seed "$SPLIT_SEED"
)

METHOD_ARGS=(
  "${ATTACK_ARGS[@]}"
  --artifact_tag "$ARTIFACT_TAG"
)

if [[ "$GENERATE_ATTACK" == "1" ]]; then
  "$PYTHON_BIN" -m attack.generate "${ATTACK_ARGS[@]}"
fi

"$PYTHON_BIN" -m module1.hetero_ppr_refine "${METHOD_ARGS[@]}"
"$PYTHON_BIN" -m module2.refine "${METHOD_ARGS[@]}"
"$PYTHON_BIN" train.py \
  "${METHOD_ARGS[@]}" \
  --num_trials 5
