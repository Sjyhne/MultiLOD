# Changelog

## Unreleased

- Moved the full city dataset payload under `dataset/` and kept Git focused on
  documentation, tooling, and release metadata.
- Updated the current release contract so surface-class DSM COPC tiles are
  required, while legacy DTM tiles are optional local products.
- Added FKB 5.0 group mapping, closed roof-face validation, OpenPointClass
  relative-height provenance, and LOD0/LOD0.5/LOD1/LOD2 task clarifications.
- Added acquisition metadata exports and a generated LOD progression figure.

## 0.1.1 - 2026-05-06

- Removed classified DSM folders from the release root and updated validation
  around the then-current surfaceclass DSM and DTM products.
- Removed image-matched point-cloud folders from the release root so all cities
  expose the same point-cloud modalities.
- Enlarged Sentinel-2 visualization crops and added random covered-building
  selection for RGB sanity checks.
- Set the dataset release license to CC BY 4.0.
- Regenerated the release manifest after moving non-release products aside.

## 0.1.0 - 2026-05-05

- Added dataset inspection and validation tooling.
- Added projection tooling for aerial imagery, Sentinel-2 exports, and
  image-matched point clouds.
- Normalized relative metadata paths to dataset-relative values.
- Added dataset card, schema notes, provenance notes, citation placeholder,
  requirements, and license-status file.
