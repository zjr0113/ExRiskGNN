#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for dataset in cora citeseer; do
  for rate in 0.10 0.15 0.20; do
    bash "$ROOT_DIR/scripts/run_one_setting.sh" "$dataset" adaptive_pgd "$rate"
  done
done

