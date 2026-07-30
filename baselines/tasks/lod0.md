# Task: LOD0 — Building Footprint

> Draft contract. Confirm the target definition and metrics before publishing.

## Goal

Predict the 2D building footprint polygon (plan-view outline) for each building.

## Inputs

Any subset of (record the subset used in the baseline `card.md`):

- Aerial COG imagery (`<city>/cog/*.tif`) + camera metadata (`settings.json`).
- Surface-class point cloud (`<city>/dsm_<N>_surfaceclass/*.copc.laz`).
- Relative-height roof vectors, where the task variant allows roof geometry
  supervision.
- Optional legacy/local ground terrain tiles
  (`<city>/dtm_ground_interpolated/*.copc.laz`) when present; they are not part
  of the current core release contract.

## Targets

Footprint ring from `relative_roof_outline.json` `exterior`, using the `(x, y)`
components (heights ignored at LOD0). Rings are stored open (first vertex not
repeated). When the last→first gap is suspiciously large, baselines bridge the
gap along the shortest path in `relative_roof_structure.json` before closing via
``prepare_footprint_xy`` in ``baselines/common/targets.py``. Coordinates are in
the city acquisition CRS (`settings.json` `AP_coordinate_system`); see
`docs/schema.md`.

## Evaluation protocol

- For image baselines, footprint polygons are evaluated in **pixel space** on the
  per-building aerial crop (`baselines/common/projection.py`). Predictions must
  use the same crop frame.
- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__val.json` for evaluation.
- Metrics computed by `baselines/common/eval.py`.

## Metrics

| key             | description                                  | better |
| --------------- | -------------------------------------------- | ------ |
| `footprint_iou` | 2D IoU of predicted vs. ground-truth polygon | higher |
| `boundary_f1`   | Boundary F1 at a fixed distance threshold    | higher |

## Splits

Shared: `splits/multilod__{train,val}.json`.
