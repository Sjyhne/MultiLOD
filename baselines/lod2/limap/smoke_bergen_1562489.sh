#!/usr/bin/env bash
# End-to-end LIMAP smoke on Bergen building 1562489 (4 overlapping COGs + COPC).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${ROOT}/experiments/limap/bergen_1562489"
STORE_MEDIA="${LIMAP_SMOKE_MEDIA:-}"
GPU="${CUDA_VISIBLE_DEVICES:-5}"
# Prefer DeepLSD on GPU (LSD over-detects tile texture on aerial roofs).
DETECTOR="${LIMAP_DETECTOR:-deeplsd}"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate limap_multilod

export CUDA_VISIBLE_DEVICES="${GPU}"
echo "[smoke] GPU=${CUDA_VISIBLE_DEVICES} detector=${DETECTOR}"

python "${ROOT}/baselines/lod2/limap/export_scene.py" \
  --root "${ROOT}/dataset" \
  --city bergen \
  --building-id 1562489 \
  --output-dir "${SCENE}" \
  --image-ids \
    14544_16_026_00577 \
    14544_16_027_00578 \
    14544_17_026_00629 \
    14544_17_027_00628

python "${ROOT}/baselines/lod2/limap/run_scene.py" \
  --scene-dir "${SCENE}" \
  --mode geometry_guided \
  --detector "${DETECTOR}" \
  --n-visible-views 1 \
  --max-image-dim 1600 \
  --cuda-device "${GPU}"

MODEL="${SCENE}/limap_geometry_guided_${DETECTOR}/geometry_guided_final_model"
VIZ="${SCENE}/viz"
python "${ROOT}/baselines/lod2/limap/visualize.py" \
  --scene-dir "${SCENE}" \
  --model-dir "${MODEL}" \
  --out-dir "${VIZ}"

if [[ -n "${STORE_MEDIA}" ]]; then
  mkdir -p "${STORE_MEDIA}"
  cp -f "${VIZ}"/*.png "${STORE_MEDIA}/" 2>/dev/null || true
  cp -f "${SCENE}/manifest.json" "${STORE_MEDIA}/" || true
  cp -f "${SCENE}/limap_geometry_guided_${DETECTOR}/run_summary.json" "${STORE_MEDIA}/" || true
  # Lightweight line dump if present
  if [[ -f "${SCENE}/limap_geometry_guided_${DETECTOR}/fitted_lines3d.npy" ]]; then
    cp -f "${SCENE}/limap_geometry_guided_${DETECTOR}/fitted_lines3d.npy" "${STORE_MEDIA}/"
  fi
  echo "[smoke] copied viz to ${STORE_MEDIA}"
fi

echo "[smoke] done. model=${MODEL} viz=${VIZ}"
