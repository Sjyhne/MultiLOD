# HEAT → MultiLOD adaptations

Vanilla outdoor HEAT assumes a fully visible wireframe inside the crop and a
**single junction class**. MultiLOD violates both.

## Gaps vs HEAT-as-is

1. **Out-of-frame buildings** — aerial crops often truncate roofs. We clip graphs
   to the tile and insert **boundary nodes** where edges exit
   (`baselines/common/tile_graph.py`: `NODE_INTERIOR` / `NODE_BOUNDARY`).
2. **Two node classes** — interior junctions are real roof topology; boundary
   nodes are crop artifacts. A single HEAT corner head cannot represent both.
3. **LOD2 heights** — HEAT is 2D wireframe; MultiLOD official scores need
   relative `z`. We lift predicted interior junctions with the surface-class
   DSM (median neighbourhood height − `ground_reference_z`).

## What this baseline does

| Piece | Adaptation |
| ----- | ---------- |
| Targets | Clip structure to crop; keep `node_kind` |
| Junction head | **Two** heatmaps: interior + boundary |
| Edge head | Score pairs among detected corners (HEAT-style) |
| Loss | Focal on both maps; hard-neg edge BCE; default `1.25 Lint + 0.25 Lbnd + 1.0 Ledge` |
| Edge head | Pair features + relative geometry (`dx,dy,len,cosθ,sinθ`) |
| Junction σ | Default heatmap σ `1.5` (sharper than classic HEAT soft blobs) |
| Official submit | Export **interior** nodes + interior–interior edges only to CRS |
| Eval | Same LOD2-primary `--derive-down` harness |

## Out-of-frame policy

- Train on building-centered crops (`build_image_view`) with clipping enabled.
- Default centered crops with padding rarely truncate; training therefore applies
  **random side-truncation augmentation** (`truncate_prob`) so the boundary
  class sees real examples.
- Boundary nodes supervise the boundary heatmap only (lower loss weight).
- At inference, use full centered crops; drop boundary peaks for the CRS LOD2
  prediction (they are not roof junctions). Edges into truncated regions are
  omitted from the official graph (honest about missing out-of-frame structure).
- Height lift uses DSM neighbourhood medians after camera unprojection; no GT
  roof height is used at inference (only `ground_reference_z` for relative z).

## Multi-building crops (label fix)

Crops remain **centered** on one split building, but supervision is the union of
**all** roof graphs that intersect that crop (same city), clipped with interior /
boundary kinds. Official predict/eval is still one JSON per building (anchor).

## Non-goals (v1)

- Full upstream HEAT codebase / pretrained outdoor checkpoint port
- End-to-end learned depth (DSM lift first)
- Joint multi-building detection head / NMS across instances (graphs are unioned
  as disjoint components in the same heatmaps)
