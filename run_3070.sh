#!/usr/bin/env bash
# One-command Linux RTX 3070 setup and YOLO training launcher for CSE713.
# Usage:
#   ./run_3070.sh
#   ./run_3070.sh --images /path/to/ODS_New/images --epochs 15 --cv-epochs 15
set -euo pipefail

echo "=== CSE713 Linux RTX 3070 YOLO Training Setup ==="

if [ ! -d ".venv_3070" ]; then
    echo "[1/3] Creating virtual environment .venv_3070..."
    python3 -m venv .venv_3070
fi

PY="./.venv_3070/bin/python"
PIP="./.venv_3070/bin/pip"

echo "[2/3] Installing PyTorch CUDA (cu124) + Ultralytics + dependencies..."
"$PIP" install --upgrade pip -q
"$PIP" install torch torchvision --index-url https://download.pytorch.org/whl/cu124 -q
"$PIP" install -U ultralytics kagglehub opencv-python-headless pandas matplotlib seaborn scipy pyyaml tabulate -q

echo "[3/3] Launching full YOLO benchmark + 5-fold CV + Held-out Test + Eigen-CAM..."
"$PY" scripts/train_yolo_3070.py \
    --splits kaggle_package/ods_cleaned_splits.zip \
    --epochs 15 \
    --cv-epochs 15 \
    --batch 16 \
    --batch-yolo12 12 \
    "$@"

echo "=== Finished! Best weights & tables/figures are in yolo_outputs/ ==="
