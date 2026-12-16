#!/usr/bin/env bash
# v3b ablation: isolate the edge-head rebalance from v3's other changes.
#   keep:   soft hard-neg (0.4 frac, 3x ratio, w=1.15) + pos_edge_weight=1.75
#   revert: sigma 1.5 (v2), no rotate, no density reweight, dense oversample 2x
#   schedule: 60 ep, no early stop (patience 0) so the cosine fully anneals
# Usage: CUDA_VISIBLE_DEVICES=6 bash run_gpu_mb_v3b.sh <logfile>
set -euo pipefail
export PYTHONPATH=.
cd "$(git rev-parse --show-toplevel)"
PY="${PY:-/raid/home/sandej17/anaconda3/envs/roofgraph/bin/python}"
LOG="${1:?usage: run_gpu_mb_v3b.sh <logfile>}"
OUT=baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v3b
echo "LOG=$LOG CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} started $(date -u -Iseconds) run_gpu_mb_v3b" | tee "$LOG"
git rev-parse --abbrev-ref HEAD | tee -a "$LOG"
git rev-parse --short HEAD | tee -a "$LOG"
$PY baselines/lod2/heat_adapted/train.py \
  --output "$OUT" \
  --epochs 60 \
  --lr 1e-3 \
  --image-size 256 \
  --interior-weight 1.25 \
  --boundary-weight 0.25 \
  --edge-loss-weight 1.0 \
  --pos-edge-weight 1.75 \
  --hard-neg-frac 0.4 \
  --hard-neg-weight 1.15 \
  --neg-ratio 3.0 \
  --sigma 1.5 \
  --no-density-reweight \
  --truncate-prob 0.5 \
  --aug-flip \
  --aug-jitter \
  --aug-rotate-deg 0 \
  --dense-oversample 2.0 \
  --dense-min-buildings 4 \
  --dense-min-interior 40 \
  --cosine-lr \
  --cosine-eta-min-ratio 0.05 \
  --early-stop-patience 0 \
  --device cuda \
  --num-workers 8 \
  --cache-dir baselines/lod2/heat_adapted/cache/train_full_mix_mb \
  --val-cache-dir baselines/lod2/heat_adapted/cache/val_full_all_mb \
  2>&1 | tee -a "$LOG"
echo "TRAIN_DONE $(date -u -Iseconds)" | tee -a "$LOG"
