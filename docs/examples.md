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
python tools/multilod_project.py aerial bergen 290787 --output /tmp/bergen_290787_aerial.png
```

## Aerial LOD Comparison

```bash
python tools/multilod_project.py aerial-lod bergen 290787 --output /tmp/bergen_290787_aerial_lod.png
```

## DSM/DTM Elevation Panels

```bash
python tools/multilod_project.py elevation bergen 290787 --output /tmp/bergen_290787_elevation.png
```

## Aerial LOD + Elevation

```bash
python tools/multilod_project.py aerial-lod bergen 290787 --include-elevation --output /tmp/bergen_290787_lod_elevation.png
```

## Release Manifest

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

For checksums:

```bash
python tools/multilod_dataset.py manifest --hash --output MANIFEST.sha256.csv
```
