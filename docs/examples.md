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

## Sentinel-2 Overlay

```bash
python tools/multilod_project.py s2 bergen 290787 --overlay outline --output /tmp/bergen_290787_s2_outline.png
```

Sentinel-2 is coarse compared with individual roof details, so outline-only
overlays are usually more readable than full structure overlays.

## Release Manifest

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

For checksums:

```bash
python tools/multilod_dataset.py manifest --hash --output MANIFEST.sha256.csv
```
