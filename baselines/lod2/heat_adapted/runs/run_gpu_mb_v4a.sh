#!/usr/bin/env bash
# Track A (HEAT v4a):
#   - Fix v3 rotation & density bugs; exact D4 dihedral aug + HEAT photometric aug, sigma=1.5
#   - GroupNorm + CenterNet /N_pos focal loss + grad_accum=4 + grad_clip=1.0
#   - Symmetric 11-pt LoI edge head over fused /4 + /8 decoder features
#   - Vectorized GPU distance-gated all-pairs edge loss (len<=0.55*W, pos_weight=3.0 + OHEM)
#   - Live predicted + FP corner mixing (get_edge_label_mix_gt port)
#   - Checkpoint best.pt on decoded micro Edge F1 (topk=350, crossing-edge NMS)
# Usage: CUDA_VISIBLE_DEVICES=5 bash baselines/lod2/heat_adapted/runs/run_gpu_mb_v4a.sh <logfile>
set -euo pipefail
export PYTHONPATH=.
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
PY="${PY:-/raid/home/sandej17/anaconda3/envs/roofgraph/bin/python}"
LOG="${1:?usage: run_gpu_mb_v4a.sh <logfile>}"
mkdir -p "$(dirname "$LOG")"
CACHE_ROOT="${CACHE_ROOT:-/raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/cache}"
OUT="${OUT:-baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4a}"
echo "LOG=$LOG CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} started $(date -u -Iseconds) run_gpu_mb_v4a" | tee "$LOG"
git rev-parse --abbrev-ref HEAD | tee -a "$LOG"
git rev-parse --short HEAD | tee -a "$LOG"
$PY baselines/lod2/heat_adapted/train.py \
  --output "$OUT" \
  --epochs "${EPOCHS:-60}" \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --grad-accum 4 \
  --image-size 256 \
  --norm gn \
  --edge-head loi \
  --loi-points 11 \
  --edge-feat-dim 64 \
  --edge-hidden 192 \
  --head-bias-init -2.19 \
  --interior-weight 1.0 \
  --boundary-weight 0.25 \
  --edge-loss-weight 1.0 \
  --sigma 1.5 \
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
  --cosine-eta-min-ratio 0.02 \
  --early-stop-patience 15 \
  --select-by edge_f1 \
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
