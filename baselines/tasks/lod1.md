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
- A single upper roof height above the OpenPointClass-derived ground reference,
  derived from `relative_roof_outline.json` when available.
- Use `max_z` from the relative roof outline as the LOD1 block height. If
  `max_z` is unavailable, use the maximum relative roof value from the roof
  vertices. This keeps the flat block at the highest roof surface instead of
  cutting through curved or sloped roof geometry.
- If a building is missing from the relative-height layer, exclude it from
  LOD1 height evaluation or report it separately; do not treat absolute CRS
  elevation as building height.

## Evaluation protocol

- Footprint is evaluated in **pixel space** on the aerial crop; ``roof_height``
  is evaluated in **meters** (see `baselines/common/projection.py`).
- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__val.json` for evaluation.
- Metrics computed by `baselines/common/eval.py`.

## Metrics

| key              | description                                     | better |
| ---------------- | ----------------------------------------------- | ------ |
| `footprint_iou`  | 2D IoU of predicted vs. ground-truth footprint  | higher |
| `height_rmse_m`  | RMSE of the single roof height (meters)         | lower  |
| `volume_iou`     | Optional: 2.5D/volumetric IoU of the block      | higher |

## Splits

Shared: `splits/multilod__{train,val}.json`.
