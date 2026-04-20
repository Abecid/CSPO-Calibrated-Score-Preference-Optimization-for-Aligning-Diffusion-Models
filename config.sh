#!/usr/bin/env bash
# Central configuration for calib_dspo. Edit this file first.

export PRETRAINED_MODEL=${PRETRAINED_MODEL:-"stabilityai/stable-diffusion-3.5-medium"}
export DEVICE=${DEVICE:-"cuda"}
export MIXED_PRECISION=${MIXED_PRECISION:-"bf16"}
export SEED=${SEED:-0}
export RUN_ROOT=${RUN_ROOT:-"runs_sd35"}
export DATA_ROOT=${DATA_ROOT:-"data"}

# DSPO-style training data: Pick-a-Pic fields jpg_0, jpg_1, label_0, caption.
export TRAIN_DATASET_NAME=${TRAIN_DATASET_NAME:-"yuvalkirstain/pickapic_v1"}
export TRAIN_SPLIT=${TRAIN_SPLIT:-"train"}
export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-2000}
export DATASET_STREAMING=${DATASET_STREAMING:-0}

# Reward specs supported: dummy, pickscore, clipscore, imagereward(optional package).
export TRAIN_REWARD_SPECS=${TRAIN_REWARD_SPECS:-"pickscore"}
export HELDOUT_REWARD_SPECS=${HELDOUT_REWARD_SPECS:-"clipscore"}

export CALIBRATION_TEMPERATURE=${CALIBRATION_TEMPERATURE:-0.1}
export MIN_CONFIDENCE=${MIN_CONFIDENCE:-0.05}
export DISAGREEMENT_PENALTY=${DISAGREEMENT_PENALTY:-0.25}
export MAX_PAIR_WEIGHT=${MAX_PAIR_WEIGHT:-5.0}

export RESOLUTION=${RESOLUTION:-512}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
export MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-500}
export LEARNING_RATE=${LEARNING_RATE:-1e-5}
export LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-50}
export BETA_DPO=${BETA_DPO:-5000}
export LORA_RANK=${LORA_RANK:-16}
export LORA_ALPHA=${LORA_ALPHA:-16}
export MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}

export EVAL_EVERY_STEPS=${EVAL_EVERY_STEPS:-100}
export EVAL_NUM_PROMPTS=${EVAL_NUM_PROMPTS:-16}
export EVAL_NUM_INFERENCE_STEPS=${EVAL_NUM_INFERENCE_STEPS:-28}
export EVAL_GUIDANCE_SCALE=${EVAL_GUIDANCE_SCALE:-4.5}
export EVAL_RESOLUTION=${EVAL_RESOLUTION:-512}

# Real eval prompt sources, not invented prompts.
export INDOMAIN_EVAL_DATASET=${INDOMAIN_EVAL_DATASET:-"yuvalkirstain/pickapic_v1"}
export INDOMAIN_EVAL_SPLIT=${INDOMAIN_EVAL_SPLIT:-"validation"}
export OOD_EVAL_DATASET=${OOD_EVAL_DATASET:-"nateraw/parti-prompts"}
export OOD_EVAL_SPLIT=${OOD_EVAL_SPLIT:-"train"}
export MAX_EVAL_PROMPTS=${MAX_EVAL_PROMPTS:-256}

export WANDB_PROJECT=${WANDB_PROJECT:-"calib_dspo_sd35"}
export WANDB_ENTITY=${WANDB_ENTITY:-""}
export WANDB_MODE=${WANDB_MODE:-"online"}
