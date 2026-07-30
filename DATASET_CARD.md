# MultiLOD Dataset Card

## Summary

MultiLOD is a multimodal urban building dataset organized around city-specific
acquisitions in Norway. Each city folder links building roof geometry with
aerial imagery, point-cloud products, and derived relative-height roof
representations.

The dataset is intended for research on roof geometry, multimodal geospatial
alignment, building reconstruction, aerial-image supervision, and
point-cloud-supported building analysis.

## Dataset Contents

The current dataset package contains seven city folders:

- `bergen_tt14544`
- `kristiansand_fg14619`
- `rana_tt14443`
- `sandvika_fg14588`
- `stavanger_fg14579`
- `tromso_fg14601`
- `trondheim_tt14313`

Core modalities include:

- FKB 5.0 building roof outlines and roof-structure graphs with closed LOD2
  face rings.
- Aerial Cloud Optimized GeoTIFF images and camera metadata.
- Surface-class COPC LAZ point-cloud tiles.
- OpenPointClass-derived relative-height roof outlines and roof structures.

## Intended Uses

Reasonable research uses include:

- Roof outline and roof-structure projection onto aerial imagery.
- Roof graph or roof primitive learning.
- Benchmarking LOD0, LOD0.5, LOD1, and LOD2 building reconstruction targets.
- Building-level multimodal fusion between imagery, point clouds, and vector
  roof geometry.
- Benchmarking geometry consistency across aerial, point-cloud, and vector roof
  products.
- Developing quality-control tools for building reconstruction datasets.

## Out-of-Scope Uses

The dataset should not be treated as a complete national building inventory, a
legal cadastral product, or a source for safety-critical decisions. It is also
not designed to identify individuals or infer private information.

## Geographic And Temporal Scope

The dataset covers selected areas in seven Norwegian cities. Acquisition year,
source project identifier, ground sampling distance (GSD), and acquisition CRS
are recorded per city in `settings.json` (`acquisition_year`, `project_id`,
`gsd_m`, `AP_coordinate_system`) and collected in `acquisition_metadata.csv`.

| City | Project | Year | GSD (m) | CRS |
|------|---------|------|---------|-----|
| Bergen | TT-14544 | 2022 | 0.05 | EPSG:25832 |
| Kristiansand | FG-14619 | 2024 | 0.07 | EPSG:25832 |
| Rana | TT-14443 | 2019 | 0.10 | EPSG:25833 |
| Sandvika | FG-14588 | 2023 | 0.10 | EPSG:25832 |
| Stavanger | FG-14579 | 2023 | 0.05 | EPSG:25832 |
| Tromso | FG-14601 | 2023 | 0.06 | EPSG:25833 |
| Trondheim | TT-14313 | 2017 | 0.25 | EPSG:25832 |

Years are the aerotriangulation/flight-campaign year derived from the source
project. Bergen additionally has a full aerotriangulation-report date
(2022-05-19). Trondheim is a coarser-GSD national *omløp* acquisition.

## Coordinate Systems

City AOI GeoJSON files are stored in EPSG:25833. Roof geometry, aerial camera
metadata, and point-cloud products use the city acquisition CRS from
`settings.json` (`AP_coordinate_system`), typically EPSG:25832 for western and
southern cities and EPSG:25833 for Rana and Tromso.

## Known Limitations

- The released point-cloud products are photogrammetric surface-class DSM tiles
  reconstructed from the aerial images by dense matching, so they only exist
  where the flight block had sufficient image overlap. Near the edge of a
  flight project, overlap drops and no point cloud can be reconstructed.
- Interpolated DTM/ground tiles from earlier builds are not part of the current
  release contract. Relative-height roof vectors use a DSM-derived
  OpenPointClass predicted-ground reference instead.
- Building roof outlines come from the cadastral building map, which can extend
  slightly past the reconstructable image-coverage area. Such buildings are
  present as absolute geometry (`roof_outline.json`, `roof_structure.json`) but
  may not have enough predicted ground support for relative-height
  normalization. This affects only `kristiansand_fg14619`, where 137 of 2251
  FKB 5.0 building groups are excluded from the OpenPointClass-derived relative
  layer. The reason and sample counts are recorded in
  `kristiansand_fg14619/relative_ground_reference_manifest.csv` and summarized
  in `kristiansand_fg14619/openpointclass_reference_summary.json`.

## License

The dataset release is licensed under CC BY 4.0. Users should cite the dataset
and indicate if they modify or redistribute derived versions.

## Validation

Run:

```bash
python tools/multilod_dataset.py validate
```

Generate a release manifest:

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

For checksummed releases:

```bash
python tools/multilod_dataset.py manifest --hash --output MANIFEST.sha256.csv
```
