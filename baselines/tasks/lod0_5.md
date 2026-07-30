# Task: LOD0.5 — Detailed Roof Geometry (2D, no heights)

> Draft contract. "LOD0.5" here is the full detailed roof geometry of LOD2 but
> in plan view, with all height/elevation information dropped: 2D roof-plane
> polygons and the 2D roof-structure graph. It captures complete roof topology
> and shape without z.

## Goal

Predict the detailed roof geometry projected to the ground plane as the
roof-structure graph in 2D, with no per-vertex heights.

## Inputs

Same permitted modalities as the other LOD tasks (see `tasks/lod0.md`).

## Targets

Same source product as LOD2, with heights dropped:

- `roof_outline.json` roof-plane polygons, using the `(x, y)` components only.
- `relative_roof_structure.json` nodes `[[x, y]]` (z dropped) and edges
  `[[source_index, target_index, attributes]]`.

The outline footprint and roof planes are already encoded in the structure graph.

Source coordinates are in the city acquisition CRS (`settings.json`
`AP_coordinate_system`); see `docs/schema.md`. For image baselines, the
dataloader projects targets into **pixel space** on a square aerial crop resized
to `image_size` (default 256, HEAT-aligned); see `baselines/common/projection.py`.

## Evaluation protocol

- This is **roof-graph detection without depth**: did the model recover the
  right roof junctions (nodes) and connections (edges)? z is ignored.
- **Evaluation space:** pixel coordinates on the per-building aerial crop
  (`coord_space: "pixel"`). Predictions must be emitted in the same frame; no
  CRS conversion at scoring time.
- Nodes are matched greedily one-to-one within `dist_thresh` (default **8 px**,
  matching [HEAT](https://github.com/woodfrog/heat) outdoor). An edge is correct
  only if both endpoints matched and the resulting ground-truth pair is a real
  ground-truth edge.
- By default, edge metrics use `edge_filter="real"`: source FKB roof edges are
  scored, while synthetic `segment_kind == "artificial"` closure/support edges
  are excluded from the image-detection target.
- Per building, aggregated (mean) over the split, aligned by `building_id`.
- Shared frozen split `splits/multilod__val.json` for evaluation.
- Implemented by `roof_graph_metrics` in `baselines/common/metrics.py`; the same
  function backs LOD2 (which additionally scores height in meters).

## Metrics

| key              | description                                          | better |
| ---------------- | ---------------------------------------------------- | ------ |
| `node_precision` | Predicted junctions that matched a ground-truth node | higher |
| `node_recall`    | Ground-truth junctions that were found               | higher |
| `node_f1`        | F1 of junction detection                             | higher |
| `edge_precision` | Predicted edges that are correct                     | higher |
| `edge_recall`    | Ground-truth edges that were found                   | higher |
| `edge_f1`        | F1 of edge detection                                 | higher |

## Splits

Shared: `splits/multilod__{train,val}.json`.
