# Changelog

## 0.1.1 - 2026-05-06

- Removed classified DSM folders from the release root and updated validation
  to require surfaceclass DSM and DTM products only.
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
