# Task: LOD2 — Roof Reconstruction

> Draft contract. Confirm metrics/matching rules before publishing.

## Goal

Reconstruct per-building LOD2 roof geometry: roof planes and the 3D roof
structure graph.

## Inputs

Same permitted modalities as the other LOD tasks (see `tasks/lod0.md`).

## Targets

- `roof_structure.json`: nodes `[[x, y, z]]` and edges
  `[[source_index, target_index, attributes]]`.
- `roof_outline.json`: roof-plane polygons.

Coordinates are in the city acquisition CRS (`settings.json`
`AP_coordinate_system`); see `docs/schema.md`.

## Evaluation protocol

- LOD2 is **LOD0.5 plus depth**: the same roof-graph detection (node/edge F1 via
  `roof_graph_metrics`), then height error scored on the matched nodes via
  `node_z_error`. Node matching is done in 2D so depth is graded only where the
  graph was actually recovered.
- The primary graph metric should use `edge_filter="real"` for consistency with
  LOD0.5. If closed-face topology is evaluated, report a separate all-edge
  score using `edge_filter="all"` because that includes synthetic
  closure/support edges.
- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__test.json`. Do not tune on test.
- Both functions live in `baselines/common/metrics.py`.

## Metrics

| key         | description                                          | better |
| ----------- | ---------------------------------------------------- | ------ |
| `node_f1`   | F1 of junction detection (2D, depth ignored)         | higher |
| `edge_f1`   | F1 of edge detection                                 | higher |
| `z_mae`     | Mean abs. height error on matched nodes (meters)     | lower  |
| `z_rmse`    | RMSE of height error on matched nodes (meters)       | lower  |

## Splits

Shared: `splits/multilod__{train,val,test}.json`.
