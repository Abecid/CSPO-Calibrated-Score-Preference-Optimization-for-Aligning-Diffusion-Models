#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
if [ "$#" -eq 0 ]; then MODES=(baseline calib_dspo); else MODES=("$@"); fi
mkdir -p "$RUN_ROOT/eval"
for split_name in indomain ood; do
  if [ "$split_name" = "indomain" ]; then PROMPTS="$DATA_ROOT/eval/indomain_prompts.txt"; else PROMPTS="$DATA_ROOT/eval/ood_prompts.txt"; fi
  for mode in "${MODES[@]}"; do
    LORA="$RUN_ROOT/train/$mode/lora"; OUT="$RUN_ROOT/eval/${mode}_${split_name}"
    if [ ! -d "$LORA" ]; then echo "Missing trained LoRA: $LORA. Run train.sh first." >&2; exit 1; fi
    echo "[eval] $mode on $split_name prompts"
    python scripts/eval_sd35.py --pretrained_model "$PRETRAINED_MODEL" --lora_path "$LORA" --prompts_file "$PROMPTS" --output_dir "$OUT" --reward_specs "$HELDOUT_REWARD_SPECS" --device "$DEVICE" --mixed_precision "$MIXED_PRECISION" --num_prompts "$MAX_EVAL_PROMPTS" --num_images_per_prompt 1 --num_inference_steps "$EVAL_NUM_INFERENCE_STEPS" --guidance_scale "$EVAL_GUIDANCE_SCALE" --resolution "$EVAL_RESOLUTION" --seed "$SEED" --wandb_project "$WANDB_PROJECT" --wandb_run_name "eval_${mode}_${split_name}"
  done
  BASE_JSON="$RUN_ROOT/eval/baseline_${split_name}/metrics.json"; METHOD_JSONS=()
  for mode in "${MODES[@]}"; do [ "$mode" != "baseline" ] && METHOD_JSONS+=("$RUN_ROOT/eval/${mode}_${split_name}/metrics.json"); done
  if [ -f "$BASE_JSON" ] && [ "${#METHOD_JSONS[@]}" -gt 0 ]; then python scripts/compare_eval_metrics.py --baseline_json "$BASE_JSON" --method_json "${METHOD_JSONS[@]}"; fi
done
