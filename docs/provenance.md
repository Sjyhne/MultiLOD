# Provenance

This document records the dataset provenance known from the current folder and
local processing scripts.

## Aerial Imagery

Aerial images are stored as Cloud Optimized GeoTIFFs under each city `cog/`
folder. Camera metadata is stored in `settings.json`.

Acquisition provenance is captured in `settings.json` as `project_id`,
`acquisition_year`, `gsd_m`, and `acquisition_date` (where known), and collected
in `acquisition_metadata.csv`. The dataset folder is self-contained; the
projection helper uses only metadata present in the folder.

## Camera Calibration

Pixel-size and principal-point fallback values are derived from the local
`raw_to_map` processing code. They are intentionally kept in the projection
tool rather than written into every city `settings.json`, because pixel size is
not globally constant across acquisitions.

If richer generated `image_metadata/` artifacts are restored later, those should
be preferred over fallback values.

## Roof Geometry

`roof_outline.json` and `roof_structure.json` are derived from the FKB 5.0
building linework. The extraction pipeline merges building ids that are
spatially connected into one released graph when that is required to preserve
closed roof geometry. The top-level key is the primary building id, and
`fkb50_group_mapping.json` records the full `source_building_ids` list for each
released graph.

The roof graph preserves source line classes where possible and marks synthetic
closure/support edges with `segment_kind = artificial`. These artificial edges
are retained because they close roof faces for LOD2 geometry and mask/raster
generation.

Absolute files are used for aerial and point-cloud projection. Relative-height
files are derived from a DSM-based predicted-ground reference and are intended
for tasks where local height above ground is more useful than absolute
elevation.

## Point Clouds

Surfaceclass DSM products are stored as COPC LAZ tiles. Interpolated DTM tiles
from earlier builds are not part of the current vector release contract because
relative roof heights no longer depend on that product. Classified DSM,
predicted-ground COPC exports, and other intermediate point-cloud products are
kept outside the release root as non-release/source material unless explicitly
packaged in a later release.

For the current relative-height vectors, the DSM was classified with
OpenPointClass. Predicted ASPRS class-2 ground points were sampled around each
building footprint, and a conservative 5th-percentile local ground reference was
used for normalization. Per-city reference summaries are included as
`openpointclass_reference_summary.json`; per-building values are stored in
`relative_ground_reference_manifest.csv`.

## Known Provenance Gaps

- The original source acquisition documentation (aerotriangulation reports) is
  not included; only the derived acquisition fields (`project_id`,
  `acquisition_year`, `gsd_m`) are retained in `settings.json`.
