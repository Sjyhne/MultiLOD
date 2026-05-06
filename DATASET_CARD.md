# MultiLOD Dataset Card

## Summary

MultiLOD is a multimodal urban building dataset organized around city-specific
acquisitions in Norway. Each city folder links building roof geometry with
aerial imagery, point-cloud products, terrain products, Sentinel-2 exports, and
derived relative-height roof representations.

The dataset is intended for research on roof geometry, multimodal geospatial
alignment, building reconstruction, remote-sensing supervision, and
cross-resolution building analysis.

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

- Building roof outlines and roof-structure graphs.
- Aerial Cloud Optimized GeoTIFF images and camera metadata.
- Classified COPC LAZ point-cloud tiles.
- Surface-class COPC LAZ point-cloud tiles.
- DTM/ground COPC LAZ tiles.
- Sentinel-2 time-series exports.
- Relative-height roof outlines and roof structures.

Image-matched point clouds are currently present for Bergen, Rana, Stavanger,
and Tromso only.

## Intended Uses

Reasonable research uses include:

- Roof outline and roof-structure projection onto aerial imagery.
- Roof graph or roof primitive learning.
- Building-level multimodal fusion between imagery, point clouds, and vector
  roof geometry.
- Benchmarking geometry consistency across aerial, point-cloud, and satellite
  products.
- Developing quality-control tools for building reconstruction datasets.

## Out-of-Scope Uses

The dataset should not be treated as a complete national building inventory, a
legal cadastral product, or a source for safety-critical decisions. It is also
not designed to identify individuals or infer private information.

## Geographic And Temporal Scope

The dataset covers selected areas in seven Norwegian cities. Acquisition years
and source product identifiers are stored in city-level metadata and filenames
where available. Sentinel-2 exports span city-specific dates and tiles.

## Coordinate Systems

City AOI GeoJSON files are stored in EPSG:25833. Roof geometry, aerial camera
metadata, and point-cloud products use the city acquisition CRS from
`settings.json` (`AP_coordinate_system`), typically EPSG:25832 for western and
southern cities and EPSG:25833 for Rana and Tromso.

## Known Limitations

- Image-matched point clouds are not present for every city.
- Original INPHO/source-media paths in `settings.json` are provenance paths and
  may not resolve on a different machine.
- Sentinel-2 overlays are coarse relative to individual roofs because the
  exported bands are at satellite resolution.
- Licensing must be reviewed per source before public redistribution.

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

