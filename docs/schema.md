# Dataset Schema

This document describes the current file contracts used by the dataset tooling.

## City Folder

Each complete city folder is expected to contain:

- `settings.json`
- `roof_outline.json`
- `roof_structure.json`
- `cog/`
- `dsm_<N>_surfaceclass/`

Optional city-level products include:

- `relative_roof_outline.json`
- `relative_roof_structure.json`
- `relative_metadata.json`
- `relative_ground_reference_manifest.csv`
- `fkb50_group_mapping.json`
- `fkb50_export_manifest.json`
- `fkb50_benchmark_eligibility.csv`
- `openpointclass_reference_summary.json`
- `openpointclass_scene_ground_manifest.json`
- `dtm_ground_interpolated/` from older/local builds
- city AOI GeoJSON, for example `bergen.json`

## `settings.json`

`settings.json` stores city-level camera and coordinate metadata. Important
fields include:

- `AP_coordinate_system`: CRS for roof geometry, aerial metadata, and point
  cloud products.
- `image_width`, `image_height`: aerial image dimensions.
- `c`: camera focal length in millimeters.
- `relevant_image_ids`: aerial image ids available for the city.
- `project_id`: Kartverket source project identifier (for example `TT-14544`).
- `acquisition_year`: flight-campaign / aerotriangulation year.
- `acquisition_date`: full acquisition/report date where known (Bergen only).
- `gsd_m`: ground sampling distance in meters.
- Per-image camera entries keyed by image id, containing camera center
  coordinates and rotation matrix elements such as `x`, `y`, `z`, `e00` ...
  `e22`.

Pixel size is not assumed to be globally constant. The projection helper uses
city-specific fallback values derived from the original processing scripts and
allows explicit override with `--pixel-size-mm`.

## `roof_outline.json`

Top-level structure:

```json
{
  "building_id": {
    "exterior": [[x, y, ground_z, roof_z]],
    "holes": [],
    "polygons": []
  }
}
```

Coordinates are in the city acquisition CRS from `settings.json`.

Absolute roof outline points commonly use `[x, y, ground_z, roof_z]`. Aerial
projection uses `roof_z` when present because the visible surface is the roof.
In the FKB 5.0 vector release, `ground_z` is the minimum absolute roof-graph
elevation for the building group, while `roof_z` is sampled from the roof graph
near the outline vertex.

`polygons` contains the roof-plane polygons used for detailed 2D/3D roof
targets. For LOD0/LOD1-style targets these polygons can be dissolved to the
building footprint; for LOD0.5 their `(x, y)` components define detailed
plan-view roof geometry; for LOD2 their full 3D coordinates are used. Buildings
may have more than one polygon when a connected building group has multiple
disconnected footprint components.

## `roof_structure.json`

Top-level structure:

```json
{
  "building_id": {
    "nodes": [[x, y, z]],
    "edges": [[source_index, target_index, {"edge_id": 0}]],
    "faces": [{"edge_refs": [{"edge_id": 0, "reversed": false}]}],
    "source_building_ids": ["building_id"]
  }
}
```

Nodes are absolute 3D coordinates in the city acquisition CRS. Edges reference
zero-based node indices. Edge attributes include component classes, segment
kind, length fields, and face-reference metadata.

`faces` stores closed roof-face rings as ordered edge references. To reconstruct
a face polygon, traverse each `edge_refs` entry in order and reverse the edge
orientation when `reversed` is true. The validator checks that these edge rings
are connected, contain at least three distinct nodes, and do not reuse the same
edge in one ring.

`segment_kind` is `real` for source FKB linework and `artificial` for synthetic
closure/support edges added by the extraction pipeline. Artificial edges are
part of the released roof graph because they make the 3D faces closed, but the
kind is retained so downstream users can filter or audit them.

`source_building_ids` records every Kartverket building id merged into the
released graph. The top-level key is the primary building id chosen for stable
dataset indexing.

## `fkb50_group_mapping.json`

This file maps each released top-level building id to its extraction group:

```json
{
  "building_id": {
    "source_group_id": "group_00000",
    "source_building_ids": ["building_id"],
    "n_structure_nodes": 0,
    "n_structure_edges": 0,
    "n_outline_polygons": 0,
    "outline_area_m2": 0.0
  }
}
```

Use this file when a model prediction or benchmark result needs to be traced
back to one or more original Kartverket building ids.

## Relative Roof Files

`relative_roof_outline.json` and `relative_roof_structure.json` preserve the
same building-id keyed structure but store roof heights relative to a derived
ground reference. The current vector release uses an OpenPointClass-derived
reference: the DSM is classified at scene level, predicted ASPRS class-2 ground
points are sampled in a local ring around each footprint, and the 5th percentile
height is subtracted from all roof nodes for that building group. A roof-minimum
guard keeps the final ground reference at least 0.05 m below the minimum roof
elevation. These files are useful for geometry learning tasks, but they are not
used for aerial projection.

Relative files may be a subset of the absolute files. This currently only
affects `kristiansand_fg14619`, where some absolute building groups lack enough
predicted ground support for reliable relative-height normalization.

## `relative_metadata.json`

`relative_metadata.json` records how relative heights were generated. Paths
inside this file should be dataset-relative, not machine-absolute.

`relative_ground_reference_manifest.csv` records the per-building reference
height, raw/capped status, sample counts, and QA fields.

## Point-Cloud Products

Point-cloud products are COPC LAZ files:

- `dsm_<N>_surfaceclass/`: surface-class point-cloud tiles.
- `dtm_ground_interpolated/`: optional legacy ground/terrain tiles from older
  builds. The current vector release does not require them and does not use them
  for relative-height normalization.

If optional DTM tiles are present, the validator checks that their normalized
tile identifiers match the surfaceclass tiles.
