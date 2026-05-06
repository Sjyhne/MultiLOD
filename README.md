# MultiLOD Dataset

This directory is the dataset-facing package root. The city folders are the main
dataset artifact; tooling here is intentionally small and read-only by default.

Start here:

- `DATASET_CARD.md`: scope, intended uses, limitations, and validation.
- `docs/schema.md`: file contracts for city folders and JSON products.
- `docs/provenance.md`: source and processing provenance notes.
- `docs/examples.md`: reproducible inspection and projection commands.
- `LICENSE`: current license status. Public redistribution is pending final
  license review.
- `CITATION.cff`: citation metadata placeholder for the dataset release.

## Layout

```text
dataset/
├── bergen_tt14544/
├── kristiansand_fg14619/
├── rana_tt14443/
├── sandvika_fg14588/
├── stavanger_fg14579/
├── tromso_fg14601/
├── trondheim_tt14313/
└── tools/
    ├── multilod_dataset.py
    └── multilod_project.py
```

Each city folder contains:

- `settings.json`: camera metadata for the aerial images.
- `roof_outline.json`: building roof outline polygons.
- `roof_structure.json`: 3D roof graph geometry.
- `cog/`: aerial Cloud Optimized GeoTIFFs.
- `dsm_<N>_classified/`: classified COPC LAZ point-cloud tiles.
- `dsm_<N>_surfaceclass/`: corresponding surface-class COPC LAZ tiles.
- `dtm_ground_interpolated/`: corresponding ground/DTM COPC LAZ tiles.
- `s2_exports/`: optional Sentinel-2 time-series exports and previews.

Several cities also include `image_matched_point_cloud/`, relative-height roof
files, DTM source folders, or visualization outputs.

## Minimal Tooling

The dataset helper is stdlib-only and does not modify data.

List city folders and core modality counts:

```bash
python tools/multilod_dataset.py list
```

Include building counts from the roof JSON files:

```bash
python tools/multilod_dataset.py list --with-buildings
```

Inspect one city:

```bash
python tools/multilod_dataset.py inspect bergen
```

Validate every city folder:

```bash
python tools/multilod_dataset.py validate
```

Audit release hygiene, including external symlinks and packaging blockers:

```bash
python tools/multilod_dataset.py audit
```

Use `--format json` or `--format csv` on `list` and `validate` when scripting.

Generate a release manifest:

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

Add `--hash` to include SHA-256 checksums for archival releases.

## Coordinate Systems

The city AOI GeoJSON files, such as `bergen.json`, are stored in EPSG:25833.
The roof JSON files, aerial camera metadata, and point-cloud tile products use
the city acquisition CRS from `settings.json` (`AP_coordinate_system`), which is
EPSG:25832 for the western/southern cities and EPSG:25833 for Rana and Tromso.
Projection tooling reads these CRS values and transforms coordinates where
needed.

## Projection Tooling

Create a cropped overlay of one building on the best matching aerial image:

```bash
python tools/multilod_project.py aerial bergen 191158 --output /tmp/bergen_191158_aerial.png
```

Create a cropped overlay on the first selected Sentinel-2 export:

```bash
python tools/multilod_project.py s2 bergen 191158 --output /tmp/bergen_191158_s2.png
```

For Sentinel-2, outline-only overlays are often easier to inspect because
individual roof-structure edges are close to or below the raster pixel size:

```bash
python tools/multilod_project.py s2 bergen 191158 --overlay outline --output /tmp/bergen_191158_s2_outline.png
```

Create a top-down overlay on the image-matched point cloud when a city includes
`image_matched_point_cloud/` COPC LAZ tiles:

```bash
python tools/multilod_project.py pointcloud bergen 191158 --output /tmp/bergen_191158_pointcloud.png
```

Useful options:

- `--overlay outline`, `--overlay structure`, or `--overlay both`.
- `--image <id-or-file>` to choose a specific aerial image id or Sentinel-2
  export file/stem.
- `--relative` in `s2` mode to use the relative-height roof JSON files. Aerial
  and point-cloud modes use absolute roof files.
- `--pixel-size-mm` in `aerial` mode to override the city-specific fallback
  camera pixel size from `raw_to_map/config.py`.
- `--resolution` and `--query-resolution` in `pointcloud` mode to control the
  preview meters per pixel and COPC read density.

The projection helper depends on Pillow, rasterio, numpy, and pyproj. Point-cloud
mode also needs laspy with COPC support. The existing `inpho_path` values in
`settings.json` are provenance paths and may point to source media that is no
longer mounted; the helper only uses metadata present in the dataset folder.
Aerial and point-cloud modes always use the absolute `roof_outline.json` and
`roof_structure.json`; relative-height files are only supported for Sentinel-2
overlays.

## Expected City Folder Contract

A complete city folder should have:

1. `settings.json`, `roof_outline.json`, and `roof_structure.json`.
2. `cog/` with aerial `.tif` files.
3. One `dsm_<N>_classified/` folder with `.copc.laz` tiles.
4. One matching `dsm_<N>_surfaceclass/` folder.
5. A matching `dtm_ground_interpolated/` folder.
6. Matching building ids in `roof_outline.json` and `roof_structure.json`.

The validator checks this structure and compares normalized COPC tile ids across
classified, surfaceclass, and DTM products.

See `docs/release.md` for the Git/data-hosting split and release checklist.
