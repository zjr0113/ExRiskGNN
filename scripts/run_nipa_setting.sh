#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATASET="${1:-cora}"
RATIO="${2:-0.01}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ATTACK_SEED="${ATTACK_SEED:-1}"
RATE_TAG="${RATIO//./p}"
ARTIFACT_TAG="${DATASET}_nipa_r${RATE_TAG}_s${ATTACK_SEED}"

case "${DATASET}_${RATIO}" in
  cora_0.01)
    EPISODES=20
    EPS_STEP=6000
    EDGE_THRESHOLD=0.927
    PPR_WEIGHT=0.1
    FEATURE_WEIGHT=0.9
    NODE_THRESHOLD=0.50
    ;;
  cora_0.02)
    EPISODES=15
    EPS_STEP=6000
    EDGE_THRESHOLD=0.86
    PPR_WEIGHT=0.1
    FEATURE_WEIGHT=0.9
    NODE_THRESHOLD=0.50
    ;;
  citeseer_0.01)
    EPISODES=30
    EPS_STEP=30000
    EDGE_THRESHOLD=0.963
    PPR_WEIGHT=0.0
    FEATURE_WEIGHT=1.0
    NODE_THRESHOLD=0.45
    ;;
  citeseer_0.02)
    EPISODES=15
    EPS_STEP=6000
    EDGE_THRESHOLD=0.90
    PPR_WEIGHT=0.0
    FEATURE_WEIGHT=1.0
    NODE_THRESHOLD=0.50
    ;;
  *)
    echo "Supported NIPA settings: cora/citeseer with ratio 0.01 or 0.02" >&2
    exit 2
    ;;
esac

"$PYTHON_BIN" -m attack.injection.nipa_test \
  --dataset "$DATASET" \
  --ratio "$RATIO" \
  --attack-seed "$ATTACK_SEED" \
  --split-seed 15 \
  --episodes "$EPISODES" \
  --burn-in 50 \
  --batch-size 10 \
  --eps-step "$EPS_STEP" \
  --save-attack-graph

ARTIFACT_DIR="attacks/injection/${DATASET}/nipa/ratio_${RATIO}_seed_${ATTACK_SEED}"
ADJ_PATHS=("$ARTIFACT_DIR"/*_adj_raw.pt)
FEAT_PATHS=("$ARTIFACT_DIR"/*_feat.pt)
LABEL_PATHS=("$ARTIFACT_DIR"/*_labels.pt)
TRAIN_MASK_PATHS=("$ARTIFACT_DIR"/*_train_mask.pt)
VAL_MASK_PATHS=("$ARTIFACT_DIR"/*_val_mask.pt)
TEST_MASK_PATHS=("$ARTIFACT_DIR"/*_test_mask.pt)

for path in \
  "${ADJ_PATHS[0]}" "${FEAT_PATHS[0]}" "${LABEL_PATHS[0]}" \
  "${TRAIN_MASK_PATHS[0]}" "${VAL_MASK_PATHS[0]}" "${TEST_MASK_PATHS[0]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing NIPA artifact: $path" >&2
    exit 3
  fi
done

COMMON_ARGS=(
  --dataset "$DATASET"
  --attack nipa
  --ptb_rate "$RATIO"
  --attack_seed "$ATTACK_SEED"
  --split_seed 15
  --artifact_tag "$ARTIFACT_TAG"
  --attack_adj_path "${ADJ_PATHS[0]}"
  --attack_feat_path "${FEAT_PATHS[0]}"
  --attack_label_path "${LABEL_PATHS[0]}"
  --attack_train_mask_path "${TRAIN_MASK_PATHS[0]}"
  --attack_val_mask_path "${VAL_MASK_PATHS[0]}"
  --attack_test_mask_path "${TEST_MASK_PATHS[0]}"
)

METHOD_ARGS=(
  "${COMMON_ARGS[@]}"
  --struct_score_threshold "$EDGE_THRESHOLD"
  --struct_score_ppr_weight "$PPR_WEIGHT"
  --struct_score_feat_weight "$FEATURE_WEIGHT"
)

"$PYTHON_BIN" -m module1.hetero_ppr_refine "${METHOD_ARGS[@]}"
"$PYTHON_BIN" -m module2.refine "${METHOD_ARGS[@]}"
"$PYTHON_BIN" train.py \
  "${COMMON_ARGS[@]}" \
  --num_trials 5 \
  --hidden 16 \
  --dropout 0.5 \
  --lr 0.01 \
  --weight_decay 0.0005 \
  --trust_node_threshold "$NODE_THRESHOLD" \
  --trust_loss_min_weight 0.05
