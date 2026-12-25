#!/usr/bin/env bash
# Fine-tune SAM21 HEAT with tighter junctions and nearby-node valley separation.
# Usage: CUDA_VISIBLE_DEVICES=5 bash baselines/lod2/heat_adapted/runs/run_gpu_mb_sam21_sep.sh <logfile>
set -euo pipefail
export PYTHONPATH=.
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PY="${PY:-/raid/home/sandej17/anaconda3/envs/roofgraph/bin/python}"
LOG="${1:?usage: run_gpu_mb_sam21_sep.sh <logfile>}"
mkdir -p "$(dirname "$LOG")"
CACHE_ROOT="${CACHE_ROOT:-/raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/cache}"
OUT="${OUT:-baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_sam21_sep}"
INIT_FROM="${INIT_FROM:-/raid/home/sandej17/MultiLOD-heat-sam21/baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_sam21/best.pt}"
echo "LOG=$LOG CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} started $(date -u -Iseconds) run_gpu_mb_sam21_sep" | tee "$LOG"
git rev-parse --abbrev-ref HEAD | tee -a "$LOG"
git rev-parse --short HEAD | tee -a "$LOG"
$PY baselines/lod2/heat_adapted/train.py \
  --output "$OUT" \
  --init-from "$INIT_FROM" \
  --epochs "${EPOCHS:-24}" \
  --lr "${LR:-2e-4}" \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --grad-accum 4 \
  --image-size 256 \
  --norm gn \
  --backbone sam21_hiera_fpn \
  --sam21-variant small \
  --edge-head transformer \
  --loi-points 11 \
  --edge-feat-dim 64 \
  --edge-hidden 192 \
  --fpn-dim 128 \
  --transformer-dim 256 \
  --transformer-heads 8 \
  --transformer-layers 4 \
  --transformer-ffn-dim 512 \
  --transformer-dropout 0.1 \
  --stage2-k-mult 3 \
  --stage2-k-min 256 \
  --stage2-k-max 1024 \
  --geom-pe-freqs 16 \
  --refine-weight 0.35 \
  --stage1-loss-weight 0.5 \
  --stage2-loss-weight 1.0 \
  --stage3-loss-weight 0.5 \
  --stage2-pos-weight 2.0 \
  --interior-weight 1.5 \
  --boundary-weight 0.35 \
  --edge-loss-weight 1.0 \
  --peak-loss-weight 1.0 \
  --peak-contrast-weight 0.0 \
  --peak-contrast-radius 3 \
  --peak-contrast-margin 0.20 \
  --sep-loss-weight 1.0 \
  --sep-min-dist 4.0 \
  --sep-max-dist 12.0 \
  --sep-margin 0.18 \
  --sep-mid-ceiling 0.28 \
  --sigma 1.0 \
  --focal-norm-pos \
  --no-density-reweight \
  --edge-loss-mode all_pairs \
  --max-edge-len-frac 0.55 \
  --all-pairs-pos-weight 3.0 \
  --ohem-hard-ratio 8.0 \
  --ohem-rand-ratio 4.0 \
  --max-neg-pairs 8192 \
  --mix-pred-corners \
  --mix-peak-thresh 0.08 \
  --mix-match-dist 5.0 \
  --mix-max-corners 250 \
  --mix-max-fp 80 \
  --mix-gt-jitter 1.0 \
  --aug-d4 \
  --aug-photo \
  --dense-oversample 2.0 \
  --dense-min-buildings 4 \
  --dense-min-interior 40 \
  --cosine-lr \
  --cosine-eta-min-ratio 0.05 \
  --early-stop-patience 8 \
  --select-by node_f1 \
  --val-decode-every 1 \
  --val-decode-stride 5 \
  --val-decode-peak 0.30 \
  --val-decode-edge 0.50 \
  --val-decode-topk 350 \
  --val-decode-crossing-nms \
  --device cuda \
  --num-workers 6 \
  --log-every 1000 \
  --cache-dir "$CACHE_ROOT/train_full_mix_mb" \
  --val-cache-dir "$CACHE_ROOT/val_full_all_mb" \
  2>&1 | tee -a "$LOG"
echo "TRAIN_DONE $(date -u -Iseconds)" | tee -a "$LOG"
