# Task: LOD2 — Roof Reconstruction

> Draft contract. Confirm metrics/matching rules before publishing.

## Goal

Reconstruct per-building LOD2 roof geometry as the 3D roof-structure graph.

## Inputs

Same permitted modalities as the other LOD tasks (see `tasks/lod0.md`).

## Targets

- `relative_roof_structure.json`: nodes `[[x, y, z]]` and edges
  `[[source_index, target_index, attributes]]`.
- `roof_outline.json`: roof-plane polygons.

Roof-plane geometry is carried by the structure graph; a separate outline target
is not used at this LOD.

Source coordinates are in the city acquisition CRS (`settings.json`
`AP_coordinate_system`); see `docs/schema.md`. For image baselines, node
``(x, y)`` is projected to **pixel space** on the aerial crop; ``z`` stays in
meters (relative height). See `baselines/common/projection.py`.

## Evaluation protocol

- LOD2 is **LOD0.5 plus depth**: the same roof-graph detection (node/edge F1 via
  `roof_graph_metrics` in **pixel** ``(x, y)``), then height error scored on
  the matched nodes via `node_z_error` in **meters**. Node matching is done in
  2D so depth is graded only where the graph was actually recovered.
- Default node match threshold: **8 px** (HEAT outdoor).
- The primary graph metric should use `edge_filter="real"` for consistency with
  LOD0.5. If closed-face topology is evaluated, report a separate all-edge
  score using `edge_filter="all"` because that includes synthetic
  closure/support edges.
- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__val.json` for evaluation.
- Both functions live in `baselines/common/metrics.py`.

## Metrics

| key         | description                                          | better |
| ----------- | ---------------------------------------------------- | ------ |
| `node_f1`   | F1 of junction detection (2D, depth ignored)         | higher |
| `edge_f1`   | F1 of edge detection                                 | higher |
| `z_mae`     | Mean abs. height error on matched nodes (meters)     | lower  |
| `z_rmse`    | RMSE of height error on matched nodes (meters)       | lower  |

## Splits

Shared: `splits/multilod__{train,val}.json`.
