#!/usr/bin/env bash

set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
mkdir -p logs
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BEST_LORA="$PROJECT/checkpoints/outpaint_r16/checkpoint-750"
BEST_SCALE=0.8
COMMON=(
    --split val
    --manifest data/manifests/val_diag_5.jsonl
    --model base
    --lora-dir "$BEST_LORA"
    --lora-scale "$BEST_SCALE"
    --steps 50
    --seed 101
)

run_case() {
    local TAG="$1"
    local WIDTH="$2"
    local STRENGTH="$3"
    local SCHEDULE="$4"

    printf "%s    width=%s strength=%s schedule=%s\n" "$TAG" "$WIDTH" "$STRENGTH" "$SCHEDULE"

    python -u scripts/batch_inference.py \
        --tag "$TAG" \
        "${COMMON[@]}" \
        --boundary-width "$WIDTH" \
        --strength "$STRENGTH" \
        --schedule "$SCHEDULE" \
        2>&1 | tee "logs/${TAG}.log"

    # 确认5张图片全部成功
    python - "$TAG" <<'PY'
import json
import sys
from pathlib import Path

tag = sys.argv[1]

folder = Path("outputs/benchmark/val") / tag / "seed101/records"
records = [json.loads(path.read_text()) for path in folder.glob("*.json")]
if len(records) != 5 or any(row["status"] != "success" for row in records):
    raise RuntimeError(f"Incomplete experiment {tag}")
PY

}

run_case v2_none    0  0    constant
run_case v2_weak05  32 0.05 constant
run_case v2_weak25  32 0.25 constant
run_case v2_decay50 32 0.50 decrease
run_case v2_early50 32 0.50 early30
run_case v2_sigma50 32 0.50 sigma_window
