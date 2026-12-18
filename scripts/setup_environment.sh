#!/usr/bin/env bash

set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
DIFFUSERS_DIR="$PROJECT/third_party/diffusers"
DIFFUSERS_REPO="${DIFFUSERS_REPO:-https://github.com/huggingface/diffusers.git}"
COMMIT="$(tr -d '[:space:]' < configs/diffusers_commit_final.txt)"
PATCH="$PROJECT/docs/diffusers_final.patch"

mkdir -p third_party models checkpoints logs outputs

python --version
printf "Diffusers %s\n" "$COMMIT"

if [ ! -d "$DIFFUSERS_DIR/.git" ]; then
    git clone "$DIFFUSERS_REPO" "$DIFFUSERS_DIR"
    git -C "$DIFFUSERS_DIR" checkout --detach "$COMMIT"
fi
ACTUAL_COMMIT="$(git -C "$DIFFUSERS_DIR" rev-parse HEAD)"

if [ "$ACTUAL_COMMIT" != "$COMMIT" ]; then
    echo "[ERROR] Unexpected Diffusers commit."
    echo "Expected: $COMMIT"
    echo "Actual:   $ACTUAL_COMMIT"
    exit 1
fi

if git -C "$DIFFUSERS_DIR" apply --check "$PATCH" 2>/dev/null; then
    git -C "$DIFFUSERS_DIR" apply "$PATCH"
    echo "Diffusers patch applied."
elif git -C "$DIFFUSERS_DIR" apply --reverse --check "$PATCH"; then
    echo "Diffusers patch appears already applied."
else
    echo "[ERROR] Diffusers patch is incompatible with the source."
    exit 1
fi

# The original environment snapshot includes torchaudio. No training or evaluation code imports it.
python -m pip install torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu126
requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
grep -Ev '^torchaudio==' configs/requirements-final.txt > "$requirements"
python -m pip install -r "$requirements"
python -m pip install --no-deps -e "$DIFFUSERS_DIR"
python -m pip check

python - <<'CHECK'
from pathlib import Path
import diffusers
import torch
import torchvision
import transformers
import gradio

root = Path("third_party/diffusers").resolve()
if not Path(diffusers.__file__).resolve().is_relative_to(root):
    raise RuntimeError(f"Unexpected Diffusers import: {diffusers.__file__}")
for package in [torch, torchvision, diffusers, transformers, gradio]:
    print(package.__name__, package.__version__)
print("CUDA available:", torch.cuda.is_available())
CHECK
