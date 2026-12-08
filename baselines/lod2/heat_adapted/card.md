# Baseline Card: lod2 / heat_adapted

## Summary

HEAT-inspired aerial wireframe model **adapted for MultiLOD**: dual junction
heatmaps (interior vs tile-boundary), clipped-graph supervision, and DSM-lifted
heights. Not a vanilla HEAT checkpoint.

## Task

- Task: `lod2` (LOD2-primary + `--derive-down`)
- Split(s): train / val / test city holdout
- Metric(s): nested LOD2 + derived LOD0/0.5/LOD1

## Method

- Family/architecture: lightweight encoder–decoder + edge MLP (HEAT-like)
- Inputs: aerial COG building-centered crops
- Key design choices: see `ADAPTATIONS.md` (2-class nodes, out-of-frame policy)
- Reference: HEAT (Zhou et al.); MultiLOD adaptations in this folder

## Configuration

See `config.yaml`.

## Training

- Hardware: CUDA GPU
- Data: `splits/multilod__{train,val}.json`
- Command: `python baselines/lod2/heat_adapted/train.py ...`

## Results

First run (CPU, 10 epochs, 1024 cached tiles = 512 full + 512 truncated;
eval on first 256 val buildings):

| metric | heat_adapted | pc_ransac (same 256) |
| ------ | ------------ | -------------------- |
| `lod2.node_f1` | 0.09 | 0.68 |
| `lod2.edge_f1` | 0.01 | 0.43 |
| `lod2.z_mae` | 0.75 m | 1.72 m |

Pipeline is end-to-end; this checkpoint is **not** competitive yet (weak
heatmaps / under-trained). Needs longer GPU training + stronger backbone.

## Artifacts

Checkpoints and predictions listed in `MANIFEST.csv` (gitignored binaries).

## Provenance & Limitations

- Boundary nodes are supervised but **not** exported to CRS LOD2 predictions.
- Truncated roofs omit out-of-frame topology by design.
- Height from surface-class DSM median, not an end-to-end depth head.
