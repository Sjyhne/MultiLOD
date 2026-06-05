# Task: LOD1 — Prismatic Block

> Draft contract. Confirm the single-height definition and metrics before
> publishing.

## Goal

Predict a prismatic (extruded) block model: the building footprint plus a single
roof height, producing a flat-topped volume.

## Inputs

Same permitted modalities as the other LOD tasks (see `tasks/lod0.md`).

## Targets

- Footprint ring from `roof_outline.json` `exterior` `(x, y)`.
- A single representative roof height per building derived from the `roof_z`
  values in `roof_outline.json` (define the reduction -- e.g., median or
  eaves/ridge convention -- in `baselines/common/metrics.py`).
- Ground reference from `dtm_ground_interpolated/` or the `ground_z` channel.

## Evaluation protocol

- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__test.json`. Do not tune on test.
- Metrics computed by `baselines/common/eval.py`.

## Metrics

| key              | description                                     | better |
| ---------------- | ----------------------------------------------- | ------ |
| `footprint_iou`  | 2D IoU of predicted vs. ground-truth footprint  | higher |
| `height_rmse_m`  | RMSE of the single roof height (meters)         | lower  |
| `volume_iou`     | Optional: 2.5D/volumetric IoU of the block      | higher |

## Splits

Shared: `splits/multilod__{train,val,test}.json`.
