#!/usr/bin/env bash
# Post-TRAIN_DONE Sandvika eval: 42-tile calibration-fair subset + full 1,448-tile val cache.
# Usage (CPU default): bash baselines/lod2/heat_adapted/runs/eval_v4a_v4b_sandvika.sh
set -euo pipefail
export PYTHONPATH=.
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PY="${PY:-/raid/home/sandej17/anaconda3/envs/roofgraph/bin/python}"
CACHE="${CACHE:-/raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/cache/val_full_all_mb}"
V4A_CKPT="${V4A_CKPT:-/raid/home/sandej17/MultiLOD-heat-v4a/baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4a/best.pt}"
V4B_CKPT="${V4B_CKPT:-baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4b/best.pt}"
MEDIA_ROOT="${MEDIA_ROOT:-/raid/home/sandej17/.local/state/cursor/agent-stores/cursor_agent_stores/bc-fa597101-d38d-4200-aaef-4b2c06891996/files/media/heat-adapted-samples-mb-v4b}"
mkdir -p "$MEDIA_ROOT"

DECODE="--peak 0.30 --edge 0.50 --topk 350 --nms 5 --rel-frac 0.0 --crossing-nms"

echo "=== 42-tile subset (fixed + tuned, calibration-fair) ==="
$PY experiments/heat_v3_eval/eval_ckpts.py \
  --ckpt "v4a=$V4A_CKPT" \
  --ckpt "v4b=$V4B_CKPT" \
  --cache-dir "$CACHE" \
  $DECODE \
  --tune \
  --overlay-ckpt v4b \
  --overlay-dir "$MEDIA_ROOT" \
  --overlay-tuned \
  --out "$MEDIA_ROOT/eval_v4b_42tile.json"

echo "=== Full 1,448-tile val (fixed Track A decode, all *.pt in cache) ==="
$PY experiments/heat_v3_eval/eval_full_val.py \
  --ckpt "v4a=$V4A_CKPT" \
  --ckpt "v4b=$V4B_CKPT" \
  --cache-dir "$CACHE" \
  $DECODE \
  --out "$MEDIA_ROOT/eval_v4b_full1448.json"

echo "Done. JSON under $MEDIA_ROOT"