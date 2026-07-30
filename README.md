# MultiLOD Dataset

This directory is the dataset-facing package root. The city folders are the main
dataset artifact; tooling here is intentionally small and read-only by default.

Start here:

- `DATASET_CARD.md`: scope, intended uses, limitations, and validation.
- `docs/schema.md`: file contracts for city folders and JSON products.
- `docs/provenance.md`: source and processing provenance notes.
- `docs/examples.md`: reproducible inspection and projection commands.
- `LICENSE`: dataset license terms. The release is licensed under CC BY 4.0.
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
- `roof_structure.json`: 3D roof graph geometry with closed face rings.
- `fkb50_group_mapping.json`: mapping from released graph id to original FKB
  building id(s).
- `cog/`: aerial Cloud Optimized GeoTIFFs.
- `dsm_<N>_surfaceclass/`: surface-class COPC LAZ point-cloud tiles.

Each city also includes OpenPointClass-derived relative-height roof files and a
per-building ground-reference manifest.

## Benchmark Levels

The benchmark tasks cover four target abstractions:

- `LOD0`: binary roof footprint.
- `LOD0.5`: detailed roof-plane polygons and roof-structure graph in 2D, with
  all z values dropped.
- `LOD1`: footprint extruded to a single representative roof height.
- `LOD2`: full 3D roof planes and roof-structure graph.

The task contracts live under `baselines/tasks/`; all four tasks share the same
frozen building splits in `baselines/splits/`.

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
python tools/multilod_project.py aerial bergen 1031273 --output /tmp/bergen_1031273_aerial.png
```

Create a side-by-side aerial LOD visualization:

```bash
python tools/multilod_project.py aerial-lod bergen 1031273 --output /tmp/bergen_1031273_aerial_lod.png
```

The aerial LOD helper uses the same crop for four compact panels: LOD0 shows
the binary footprint, LOD0.5 shows detailed 2D roof geometry with duplicate
artificial edges hidden, LOD1 shows a flat single-height roof footprint, and
LOD2 shows roof planes and the full 3D roof-structure graph.

Create DSM height-map panels from the released COPC products:

```bash
python tools/multilod_project.py elevation bergen 1031273 --output /tmp/bergen_1031273_elevation.png
```

Append those elevation panels to the aerial LOD comparison when the optional
elevation helper inputs are available:

```bash
python tools/multilod_project.py aerial-lod bergen 1031273 --include-elevation --output /tmp/bergen_1031273_lod_elevation.png
```

Useful options:

- `--overlay outline`, `--overlay structure`, or `--overlay both`.
- `--image <id-or-file>` to choose a specific aerial image id.
- `--pixel-size-mm` in `aerial` mode to override the city-specific fallback
  camera pixel size from `raw_to_map/config.py`.
- `--resolution` in `elevation` mode controls meters per pixel for available
  elevation/point-cloud panels.

The projection helper depends on Pillow and numpy for aerial overlays. Point
cloud overlays additionally require laspy with COPC support. The helper uses
only metadata present in the dataset folder.
Aerial mode uses the absolute `roof_outline.json` and `roof_structure.json`.

## Expected City Folder Contract

A complete city folder should have:

1. `settings.json`, `roof_outline.json`, and `roof_structure.json`.
2. `cog/` with aerial `.tif` files.
3. One `dsm_<N>_surfaceclass/` folder with `.copc.laz` tiles.
4. Matching building ids in `roof_outline.json` and `roof_structure.json`.
5. Valid `faces` edge rings in `roof_structure.json`.
6. `relative_roof_outline.json` and `relative_roof_structure.json` as a valid
   subset of the absolute vector files.

The validator checks this structure, validates roof-face topology, checks group
mappings and relative-height metadata, and validates optional DTM tile
alignment only when a `dtm_ground_interpolated/` folder is present.

See `docs/release.md` for the Git/data-hosting split and release checklist.
