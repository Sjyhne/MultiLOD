# Baseline Card: lod2 / example_baseline

> Worked-example baseline. Copy this directory to start a real method, then fill
> in every field and replace the placeholder metrics.

## Summary

Placeholder baseline for the LOD2 roof reconstruction task, included to
demonstrate the directory contract. It does not yet produce real results.

## Task

- Task: `lod2` (see `baselines/tasks/lod2.md`).
- Split(s): `splits/multilod__test.json`.
- Metric(s): `node_f1`, `edge_f1`, `z_mae`, `z_rmse`.

## Method

- Family/architecture: TODO
- Inputs used (modalities): TODO
- Key design choices: TODO
- Reference: TODO

## Configuration

See `config.yaml`.

## Training

- Hardware: TODO
- Training time: TODO
- Data used (cities/splits): train/val from
  `splits/multilod__{train,val}.json`.

## Results

Reported on `test`, produced by `baselines/common/eval.py` into `metrics.json`.

| metric     | value |
| ---------- | ----- |
| `node_f1`  | TBD   |
| `edge_f1`  | TBD   |
| `z_mae`    | TBD   |
| `z_rmse`   | TBD   |

## Artifacts

Listed in `MANIFEST.csv`, hosted with the dataset:

- `checkpoints/model.ckpt` (placeholder)

## Provenance & Limitations

- Dataset release: TODO
- Limitations: placeholder only; no trained model yet.
