#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
if [ "$#" -eq 0 ]; then MODES=(baseline calib_dspo); else MODES=("$@"); fi

echo "[data_setup] Modes: ${MODES[*]}"
mkdir -p "$DATA_ROOT/processed" "$DATA_ROOT/eval" "$RUN_ROOT/pairs"
RAW_DIR="$DATA_ROOT/processed/pickapic_${TRAIN_SPLIT}_${MAX_TRAIN_SAMPLES}"
RAW_JSONL="$RAW_DIR/raw_pairs.jsonl"
SCORES_JSONL="$RAW_DIR/reward_scores_${TRAIN_REWARD_SPECS//,/__}.jsonl"

STREAMING_FLAG=()
if [ "${DATASET_STREAMING}" = "1" ]; then STREAMING_FLAG=(--streaming); fi

if [ ! -f "$RAW_JSONL" ]; then
  echo "[data_setup] Materializing DSPO/Pick-a-Pic pairs -> $RAW_JSONL"
  python scripts/prepare_pickapic_pairs.py \
    --dataset_name "$TRAIN_DATASET_NAME" \
    --split "$TRAIN_SPLIT" \
    --output_dir "$RAW_DIR" \
    --max_samples "$MAX_TRAIN_SAMPLES" \
    --seed "$SEED" \
    "${STREAMING_FLAG[@]}"
else
  echo "[data_setup] Reusing raw pairs: $RAW_JSONL"
fi

NEED_SCORES=0
for mode in "${MODES[@]}"; do
  case "$mode" in calib_dspo|calib_dspo_plus|raw_margin) NEED_SCORES=1 ;; esac
done

if [ "$NEED_SCORES" = "1" ]; then
  if [ ! -f "$SCORES_JSONL" ]; then
    echo "[data_setup] Scoring pairs with rewards: $TRAIN_REWARD_SPECS"
    python scripts/score_pickapic_pairs.py \
      --raw_pairs_jsonl "$RAW_JSONL" \
      --output_jsonl "$SCORES_JSONL" \
      --reward_specs "$TRAIN_REWARD_SPECS" \
      --device "$DEVICE" \
      --batch_size 8
  else
    echo "[data_setup] Reusing reward scores: $SCORES_JSONL"
  fi
fi

for mode in "${MODES[@]}"; do
  OUT_DIR="$RUN_ROOT/pairs/$mode"
  mkdir -p "$OUT_DIR"
  OUT_JSONL="$OUT_DIR/pairs.jsonl"
  echo "[data_setup] Building $mode -> $OUT_JSONL"
  case "$mode" in
    baseline)
      python scripts/build_pair_dataset.py \
        --mode baseline \
        --raw_pairs_jsonl "$RAW_JSONL" \
        --output_jsonl "$OUT_JSONL"
      ;;
    raw_margin)
      python scripts/build_pair_dataset.py \
        --mode raw_margin \
        --raw_pairs_jsonl "$RAW_JSONL" \
        --scores_jsonl "$SCORES_JSONL" \
        --output_jsonl "$OUT_JSONL" \
        --reward_specs "$TRAIN_REWARD_SPECS" \
        --calibration_temperature "$CALIBRATION_TEMPERATURE" \
        --max_pair_weight "$MAX_PAIR_WEIGHT"
      ;;
    calib_dspo)
      python scripts/build_pair_dataset.py \
        --mode calib_dspo \
        --raw_pairs_jsonl "$RAW_JSONL" \
        --scores_jsonl "$SCORES_JSONL" \
        --output_jsonl "$OUT_JSONL" \
        --reward_specs "$TRAIN_REWARD_SPECS" \
        --calibration_temperature "$CALIBRATION_TEMPERATURE" \
        --min_confidence "$MIN_CONFIDENCE" \
        --disagreement_penalty "$DISAGREEMENT_PENALTY" \
        --max_pair_weight "$MAX_PAIR_WEIGHT"
      ;;
    calib_dspo_plus)
      python scripts/build_pair_dataset.py \
        --mode calib_dspo_plus \
        --raw_pairs_jsonl "$RAW_JSONL" \
        --scores_jsonl "$SCORES_JSONL" \
        --output_jsonl "$OUT_JSONL" \
        --reward_specs "$TRAIN_REWARD_SPECS" \
        --calibration_temperature "$CALIBRATION_TEMPERATURE" \
        --min_confidence "$MIN_CONFIDENCE" \
        --disagreement_penalty "$DISAGREEMENT_PENALTY" \
        --max_pair_weight "$MAX_PAIR_WEIGHT"
      ;;
    *) echo "Unknown mode: $mode" >&2; exit 1 ;;
  esac
done

INDOMAIN_PROMPTS="$DATA_ROOT/eval/indomain_prompts.txt"
OOD_PROMPTS="$DATA_ROOT/eval/ood_prompts.txt"
if [ ! -f "$INDOMAIN_PROMPTS" ]; then
  echo "[data_setup] Preparing in-domain eval prompts -> $INDOMAIN_PROMPTS"
  python scripts/prepare_eval_prompts.py \
    --dataset_name "$INDOMAIN_EVAL_DATASET" \
    --split "$INDOMAIN_EVAL_SPLIT" \
    --output_txt "$INDOMAIN_PROMPTS" \
    --max_prompts "$MAX_EVAL_PROMPTS" \
    --seed "$SEED"
fi
if [ ! -f "$OOD_PROMPTS" ]; then
  echo "[data_setup] Preparing OOD eval prompts -> $OOD_PROMPTS"
  python scripts/prepare_eval_prompts.py \
    --dataset_name "$OOD_EVAL_DATASET" \
    --split "$OOD_EVAL_SPLIT" \
    --output_txt "$OOD_PROMPTS" \
    --max_prompts "$MAX_EVAL_PROMPTS" \
    --seed "$SEED"
fi

echo "[data_setup] Done. Pair files: $RUN_ROOT/pairs/<mode>/pairs.jsonl"
