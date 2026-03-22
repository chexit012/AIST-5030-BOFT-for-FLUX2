#!/usr/bin/env bash
# Fine-tune FLUX.2 with BOFT using a local captioned dataset (train_dreambooth_oft_flux2.py).
#
# Expected layout: images plus metadata.csv (columns file_name, text), same as picture_caption.py output.
#
# Usage:
#   chmod +x train.sh
#   Edit the variables below, then run this script.
#
# Multi-GPU: if CPU RAM OOMs during "Loading checkpoint shards", keep STAGGER_MODEL_LOAD_SECONDS=2 (staggered load).
# Single-GPU: rank 0 sleep is 0 (no effect).
#
# Windows: Git Bash / WSL, or paste the accelerate command into PowerShell.

set -euo pipefail


# ============ Edit as needed ============
# Directory with metadata.csv and images (--dataset_name imagefolder --dataset_data_dir)
export DATASET_DIR="${DATASET_DIR:-./dataset/flux_dataset2}"

# Training output (training.log may record per-step loss / lr when enabled)
export OUTPUT_DIR="${OUTPUT_DIR:-./output/train_boft}"

# FLUX.2 pretrained path or Hub id (accept license; `hf auth login` if needed)
export MODEL_NAME="${MODEL_NAME:-./flux2_dev}"

# Caption column in metadata (picture_caption.py default: text)
export CAPTION_COLUMN="${CAPTION_COLUMN:-text}"

# Fallback prompt for empty captions (required)
export INSTANCE_PROMPT="${INSTANCE_PROMPT:-your prompt}"

# Validation prompt (--validation_prompt)
export VALIDATION_PROMPT="${VALIDATION_PROMPT:-your prompt}"

# Stagger shard load: seconds × local_rank; use 3–5 if still OOM
export STAGGER_MODEL_LOAD_SECONDS="${STAGGER_MODEL_LOAD_SECONDS:-2}"

# This script's directory (locates train_dreambooth_oft_flux2.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ========================================

cd "$SCRIPT_DIR"

# If VRAM is tight, add: --gradient_checkpointing to the accelerate args below
accelerate launch train_dreambooth_oft_flux2.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --dataset_name=imagefolder \
  --dataset_data_dir="$DATASET_DIR" \
  --caption_column="$CAPTION_COLUMN" \
  --instance_prompt="$INSTANCE_PROMPT" \
  --output_dir="$OUTPUT_DIR" \
  --resolution=1024 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=1 \
  --stagger_model_load_seconds="$STAGGER_MODEL_LOAD_SECONDS" \
  --learning_rate=1e-4 \
  --lr_scheduler=cosine \
  --lr_warmup_steps=100 \
  --max_train_steps=2000 \
  --boft_block_size=16 \
  --boft_n_butterfly_factor 4 \
  --boft_block_num=0 \
  --mixed_precision=bf16 \
  --gradient_checkpointing \
  --checkpointing_steps=100 \
  --validation_every_n_steps 100 \
  --validation_prompt="$VALIDATION_PROMPT"

echo "Done. Weights under: $OUTPUT_DIR"
