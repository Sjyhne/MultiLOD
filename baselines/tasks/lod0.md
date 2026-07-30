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

Footprint ring from `roof_outline.json` `exterior`, using the `(x, y)`
components (heights ignored at LOD0). Coordinates are in the city acquisition
CRS (`settings.json` `AP_coordinate_system`); see `docs/schema.md`.

## Evaluation protocol

- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__test.json`. Do not tune on test.
- Metrics computed by `baselines/common/eval.py`.

## Metrics

| key             | description                                  | better |
| --------------- | -------------------------------------------- | ------ |
| `footprint_iou` | 2D IoU of predicted vs. ground-truth polygon | higher |
| `boundary_f1`   | Boundary F1 at a fixed distance threshold    | higher |

## Splits

Shared: `splits/multilod__{train,val,test}.json`.
