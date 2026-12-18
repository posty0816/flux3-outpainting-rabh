#!/usr/bin/env bash

set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
TRAIN_SCRIPT="$PROJECT/third_party/diffusers/examples/dreambooth/train_dreambooth_lora_flux3_klein_img2img.py"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT/checkpoints/smoke_v2}"

mkdir -p "$OUTPUT_DIR"

accelerate launch \
    --num_machines=1 \
    --num_processes=1 \
    --mixed_precision=bf16 \
    "$TRAIN_SCRIPT" \
    --pretrained_model_name_or_path="$PROJECT/models/flux3-klein-base" \
    --dataset_name="$PROJECT/data/hf_smoke" \
    --image_column="target" \
    --cond_image_column="condition" \
    --caption_column="instruction" \
    --instance_prompt="Outpaint <ref_image_0> into the gray regions." \
    --output_dir="$OUTPUT_DIR" \
    --resolution=512 \
    --mixed_precision=bf16 \
    --train_batch_size=1 \
    --gradient_accumulation_steps=1 \
    --gradient_checkpointing \
    --cache_latents \
    --offload \
    --rank=16 \
    --lora_alpha=16 \
    --optimizer=AdamW \
    --use_8bit_adam \
    --learning_rate=1e-4 \
    --lr_scheduler=constant \
    --max_train_steps=50 \
    --checkpointing_steps=25 \
    --report_to=tensorboard \
    --skip_final_inference \
    --seed=42 \
    "$@"
