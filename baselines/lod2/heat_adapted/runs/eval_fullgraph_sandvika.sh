#!/usr/bin/env bash
# Full-graph Sandvika eval: 42-tile (fixed+tuned) + full 1,448-tile val.
# Primary metrics: clipped graph with NODE_BOUNDARY; interior-only as footnote.
set -euo pipefail
export PYTHONPATH=.
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PY="${PY:-/raid/home/sandej17/anaconda3/envs/roofgraph/bin/python}"
CACHE="${CACHE:-/raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/cache/val_full_all_mb}"
V4A_CKPT="${V4A_CKPT:-/raid/home/sandej17/MultiLOD-heat-v4a/baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4a/best.pt}"
V4B_CKPT="${V4B_CKPT:-/raid/home/sandej17/MultiLOD-heat-v4b/baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4b/best.pt}"
OUT_DIR="${OUT_DIR:-/raid/home/sandej17/.local/state/cursor/agent-stores/cursor_agent_stores/bc-fa597101-d38d-4200-aaef-4b2c06891996/files/media/heat-fullgraph-eval}"
DEVICE="${DEVICE:-cuda:0}"
mkdir -p "$OUT_DIR"

DECODE="--peak 0.30 --edge 0.50 --topk 350 --nms 5 --rel-frac 0.0 --crossing-nms"

echo "=== Full-graph Sandvika (42-tile tune + full 1448) device=$DEVICE ==="
$PY experiments/heat_v3_eval/eval_fullgraph_sandvika.py \
  --ckpt "v4a=$V4A_CKPT" \
  --ckpt "v4b=$V4B_CKPT" \
  --cache-dir "$CACHE" \
  $DECODE \
  --tune \
  --device "$DEVICE" \
  --out-dir "$OUT_DIR"

echo "Done. JSON under $OUT_DIR"
