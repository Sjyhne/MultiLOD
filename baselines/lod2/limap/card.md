# Baseline Card: lod2 / limap

## Summary

LIMAP posed triangulation / geometry-guided line reconstruction on MultiLOD
aerial COGs. Feeds the intended **LIMAP → LC2WF** stack with 3D line geometry
(not roof graphs yet).

## Task

- Task: `lod2` geometry prior (lines), not official graph metrics yet.
- Inputs: posed COGs + `settings.json`; optional `dsm_*_surfaceclass` COPC.
- HEAT graphs: **not used**.

## Method

- Family: LIMAP 2.x (`pylimap`), detectors LSD (smoke) / DeepLSD (GPU).
- Glue: `export_scene.py` (COG crops + COLMAP PINHOLE), `run_scene.py`,
  `visualize.py`.
- COPC: seeded into COLMAP `points3D` and rasterized to per-view depth for
  `line_reconstruction_with_depth_maps` (no dense SfM rebuild).

## Configuration

See `README.md` and `install_env.sh` (conda env `limap_multilod`).

## Smoke

Bergen building `1562489`, 4 overlapping COGs, COPC depth used. Prefer GPU 5/6/7.
