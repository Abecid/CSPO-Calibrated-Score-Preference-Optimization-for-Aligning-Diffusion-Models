#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
if [ "$#" -eq 0 ]; then MODES=(baseline calib_dspo); else MODES=("$@"); fi
mkdir -p "$RUN_ROOT/train"
EVAL_PROMPTS="$DATA_ROOT/eval/indomain_prompts.txt"
GC_FLAG=()
if [ "${GRADIENT_CHECKPOINTING}" = "1" ]; then GC_FLAG=(--gradient_checkpointing); fi
WANDB_ENTITY_ARGS=()
if [ -n "${WANDB_ENTITY}" ]; then WANDB_ENTITY_ARGS=(--wandb_entity "$WANDB_ENTITY"); fi
for mode in "${MODES[@]}"; do
  PAIRS="$RUN_ROOT/pairs/$mode/pairs.jsonl"
  OUT="$RUN_ROOT/train/$mode"
  if [ ! -f "$PAIRS" ]; then echo "Missing pair file: $PAIRS. Run data_setup.sh first." >&2; exit 1; fi
  echo "[train] Training $mode"
  python scripts/train_sd35_dspo.py \
    --pretrained_model "$PRETRAINED_MODEL" \
    --pairs_jsonl "$PAIRS" \
    --output_dir "$OUT" \
    --resolution "$RESOLUTION" \
    --train_batch_size "$TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --max_train_steps "$MAX_TRAIN_STEPS" \
    --learning_rate "$LEARNING_RATE" \
    --lr_warmup_steps "$LR_WARMUP_STEPS" \
    --beta_dpo "$BETA_DPO" \
    --lora_rank "$LORA_RANK" \
    --lora_alpha "$LORA_ALPHA" \
    --max_grad_norm "$MAX_GRAD_NORM" \
    --mixed_precision "$MIXED_PRECISION" \
    --device "$DEVICE" \
    --seed "$SEED" \
    "${GC_FLAG[@]}" \
    --eval_prompts_file "$EVAL_PROMPTS" \
    --eval_reward_specs "$HELDOUT_REWARD_SPECS" \
    --eval_every_steps "$EVAL_EVERY_STEPS" \
    --eval_num_prompts "$EVAL_NUM_PROMPTS" \
    --eval_num_inference_steps "$EVAL_NUM_INFERENCE_STEPS" \
    --eval_guidance_scale "$EVAL_GUIDANCE_SCALE" \
    --eval_resolution "$EVAL_RESOLUTION" \
    --wandb_project "$WANDB_PROJECT" \
    "${WANDB_ENTITY_ARGS[@]}" \
    --wandb_mode "$WANDB_MODE" \
    --wandb_run_name "${mode}_sd35"
done
