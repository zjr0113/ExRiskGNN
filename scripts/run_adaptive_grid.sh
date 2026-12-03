#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
ATTACK_SEED="${ATTACK_SEED:-15}"
SPLIT_SEED="${SPLIT_SEED:-15}"

for dataset in cora citeseer; do
  for rate in 0.10 0.15 0.20; do
    PGD_ADJ_PATH="$("$PYTHON_BIN" -c "from types import SimpleNamespace; from attack.utils import attack_adj_path, data_setting_tag; ns=SimpleNamespace(data_source='deeprobust', deeprobust_setting='nettack', split_seed=int('$SPLIT_SEED')); print(attack_adj_path('$dataset', 'pgd', float('$rate'), int('$ATTACK_SEED'), 'attacks', data_setting_tag(ns)))")"
    if [[ ! -f "$PGD_ADJ_PATH" ]]; then
      echo "Generating prerequisite standard-PGD graph: $PGD_ADJ_PATH"
      "$PYTHON_BIN" -m attack.generate \
        --dataset "$dataset" \
        --attack pgd \
        --ptb_rate "$rate" \
        --attack_seed "$ATTACK_SEED" \
        --split_seed "$SPLIT_SEED"
    fi
    bash "$ROOT_DIR/scripts/run_one_setting.sh" "$dataset" adaptive_pgd "$rate"
  done
done

