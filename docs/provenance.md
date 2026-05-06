# Provenance

This document records the dataset provenance known from the current folder and
local processing scripts.

## Aerial Imagery

Aerial images are stored as Cloud Optimized GeoTIFFs under each city `cog/`
folder. Camera metadata is stored in `settings.json`.

The original source project paths in `settings.json` are kept as provenance
fields. They may point to media drives or processing locations that are not
available on another machine.

The projection helper uses the metadata present in the dataset folder and does
not require the original media drive.

## Camera Calibration

Pixel-size and principal-point fallback values are derived from the local
`raw_to_map` processing code. They are intentionally kept in the projection
tool rather than written into every city `settings.json`, because pixel size is
not globally constant across acquisitions.

If richer generated `image_metadata/` artifacts are restored later, those should
be preferred over fallback values.

## Roof Geometry

`roof_outline.json` and `roof_structure.json` are derived building geometry
products keyed by building id. Absolute files are used for aerial and
point-cloud projection. Relative-height files are derived from ground reference
products and are intended for tasks where local height above ground is more
useful than absolute elevation.

## Point Clouds

Surfaceclass and DTM products are stored as COPC LAZ tiles. Classified DSM
products are kept outside the release root as non-release/source material. Some
cities also include `image_matched_point_cloud/`; in the current folder this is
available for Bergen, Rana, Stavanger, and Tromso.

## Sentinel-2

Sentinel-2 exports are GeoTIFFs under `s2_exports/exports/`, with selected item
metadata where available. The projection tool relies on raster CRS and affine
georeferencing rather than aerial camera metadata.

## Known Provenance Gaps

- Final public license and attribution requirements are not yet resolved.
- `inpho_path` values may not be portable.
- Original source acquisition documentation should be linked or copied into a
  release package where allowed.
