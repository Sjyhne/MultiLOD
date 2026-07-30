# Reproducible Examples

Run these commands from the dataset root.

## Validate

```bash
python tools/multilod_dataset.py validate
```

## Summarize

```bash
python tools/multilod_dataset.py list --with-buildings
```

## Aerial Overlay

```bash
python tools/multilod_project.py aerial bergen 1031273 --output /tmp/bergen_1031273_aerial.png
```

## Aerial LOD Comparison

```bash
python tools/multilod_project.py aerial-lod bergen 1031273 --output /tmp/bergen_1031273_aerial_lod.png
```

## Optional Elevation Panels

These examples require local elevation helper products in addition to the core
vector release.

```bash
python tools/multilod_project.py elevation bergen 1031273 --output /tmp/bergen_1031273_elevation.png
```

## Aerial LOD + Elevation

```bash
python tools/multilod_project.py aerial-lod bergen 1031273 --include-elevation --output /tmp/bergen_1031273_lod_elevation.png
```

## Release Manifest

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

For checksums:

```bash
python tools/multilod_dataset.py manifest --hash --output MANIFEST.sha256.csv
```
