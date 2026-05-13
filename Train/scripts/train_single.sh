#!/usr/bin/env bash
set -euo pipefail

# Train root: Train/ (directory that contains train.py)
TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TRAIN_ROOT"

# Override with env if needed, e.g. CONFIG=configs/other.yml LOG_ROOT=/data/m2m_logs ./scripts/train_single.sh
CONFIG="${CONFIG:-configs/vimeo90k.yml}"
LOG_ROOT="${LOG_ROOT:-logs}"

exec python train.py \
  --config "$CONFIG" \
  --single_gpu \
  --log_root "$LOG_ROOT" \
  "$@"
