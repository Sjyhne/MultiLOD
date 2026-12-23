# LIMAP baseline (MultiLOD)

Posed aerial COGs + `settings.json` → COLMAP PINHOLE sparse model → LIMAP
line reconstruction. **HEAT graphs are not inputs.**

Optional supporting geometry: city `dsm_*_surfaceclass/*.copc.laz` is cropped
around the building, seeded into COLMAP `points3D`, and rasterized to per-view
depth for LIMAP’s geometry-guided line fitting (no dense SfM rebuild).

## Setup

```bash
# On cair-gpu15
cd ~/MultiLOD
bash baselines/lod2/limap/install_env.sh
conda activate limap_multilod
```

## Export a building scene

```bash
python baselines/lod2/limap/export_scene.py \
  --city bergen \
  --building-id 1562489 \
  --output-dir experiments/limap/bergen_1562489
```

Writes `images/`, `sparse/` (COLMAP), `depth/` (from COPC), and `manifest.json`.

## Run LIMAP

Preferred (COPC depth + **DeepLSD** on GPU — LSD overfits tile texture on aerial roofs):

```bash
# First DeepLSD run downloads ~99MB weights to ~/.limap/models/line2d/DeepLSD/
# (ETHZ host may 429; retry or: curl -L -o ~/.limap/models/line2d/DeepLSD/deeplsd_md.tar \
#   https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_md.tar)
CUDA_VISIBLE_DEVICES=5 python baselines/lod2/limap/run_scene.py \
  --scene-dir experiments/limap/bergen_1562489 \
  --mode geometry_guided \
  --detector deeplsd \
  --n-visible-views 1 --max-image-dim 1600 --cuda-device 5
```

CPU / classical fallback:

```bash
python baselines/lod2/limap/run_scene.py \
  --scene-dir experiments/limap/bergen_1562489 \
  --mode geometry_guided \
  --detector lsd \
  --n-visible-views 1
```

Classic posed triangulation (hloc points + line triangulation):

```bash
CUDA_VISIBLE_DEVICES=5 python baselines/lod2/limap/run_scene.py \
  --scene-dir experiments/limap/bergen_1562489 \
  --mode triangulation \
  --detector lsd \
  --n-visible-views 2
```

## Visualize

```bash
python baselines/lod2/limap/visualize.py \
  --scene-dir experiments/limap/bergen_1562489 \
  --model-dir experiments/limap/bergen_1562489/limap_geometry_guided_lsd/geometry_guided_final_model \
  --out-dir experiments/limap/bergen_1562489/viz
```
