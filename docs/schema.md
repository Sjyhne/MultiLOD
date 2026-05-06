# Dataset Schema

This document describes the current file contracts used by the dataset tooling.

## City Folder

Each complete city folder is expected to contain:

- `settings.json`
- `roof_outline.json`
- `roof_structure.json`
- `cog/`
- `dsm_<N>_classified/`
- `dsm_<N>_surfaceclass/`
- `dtm_ground_interpolated/`
- `s2_exports/`

Optional city-level products include:

- `image_matched_point_cloud/`
- `relative_roof_outline.json`
- `relative_roof_structure.json`
- `relative_metadata.json`
- `relative_ground_reference_manifest.csv`
- city AOI GeoJSON, for example `bergen.json`

## `settings.json`

`settings.json` stores city-level camera and coordinate metadata. Important
fields include:

- `AP_coordinate_system`: CRS for roof geometry, aerial metadata, and point
  cloud products.
- `image_width`, `image_height`: aerial image dimensions.
- `c`: camera focal length in millimeters.
- `relevant_image_ids`: aerial image ids available for the city.
- Per-image camera entries keyed by image id, containing camera center
  coordinates and rotation matrix elements such as `x`, `y`, `z`, `e00` ...
  `e22`.
- `inpho_path`: provenance path to the original source project. It may not be
  available on another machine.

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
and point-cloud projection use `roof_z` when present because the visible
surface is the roof.

`polygons` may contain roof-plane polygons. For aerial inspection the projection
tool uses the primary `exterior` ring by default because it is the building
footprint-like boundary.

## `roof_structure.json`

Top-level structure:

```json
{
  "building_id": {
    "nodes": [[x, y, z]],
    "edges": [[source_index, target_index]]
  }
}
```

Nodes are absolute 3D coordinates in the city acquisition CRS. Edges reference
zero-based node indices.

## Relative Roof Files

`relative_roof_outline.json` and `relative_roof_structure.json` preserve the
same building-id keyed structure but store roof heights relative to a derived
ground reference. These files are useful for geometry learning tasks and
Sentinel-2 XY overlays, but they are not used for aerial or point-cloud
projection.

## `relative_metadata.json`

`relative_metadata.json` records how relative heights were generated. Paths
inside this file should be dataset-relative, not machine-absolute.

## Point-Cloud Products

Point-cloud products are COPC LAZ files:

- `dsm_<N>_classified/`: classified point-cloud tiles.
- `dsm_<N>_surfaceclass/`: corresponding surface-class tiles.
- `dtm_ground_interpolated/`: ground/terrain tiles.
- `image_matched_point_cloud/`: optional image-matched point-cloud tiles.

The validator checks that classified, surfaceclass, and DTM tile identifiers
match after normalizing expected suffixes.

## Sentinel-2 Products

Sentinel-2 exports live under `s2_exports/exports/`. The projection tool reads
the GeoTIFF CRS and affine transform directly, then transforms roof XY
coordinates from the city acquisition CRS into the raster CRS before drawing.

