# Release Process

This repository tracks the dataset-facing documentation, metadata, manifests,
and tooling. The large binary payload should be hosted as a versioned dataset
artifact outside Git.

## Git Scope

Track:

- Top-level documentation and citation metadata.
- `docs/` and `tools/`.
- Release manifests when useful for review.

Do not track:

- City folders and dataset products.
- COPC/LAZ point clouds.
- GeoTIFF imagery.
- Roof geometry JSON products.
- Classified DSM source folders, unless a later release contract makes them
  required again.
- Preview images and generated visualizations.
- Local backups, source work folders, or assistant state.

The `.gitignore` file enforces this split.

## Self-Contained Dataset Rule

A release artifact must be usable after copying this folder to a new machine.
That means:

- No symlink may resolve outside the dataset root.
- No required file may depend on a machine-local absolute path.
- Generated manifests should be rebuilt from the release root.
- Archive tooling must preserve hardlinks or intentionally materialize them.

Run:

```bash
python tools/multilod_dataset.py audit
```

Run the structural validator separately when you only need modality checks:

```bash
python tools/multilod_dataset.py validate
```

## Dataset Hosting

Use Git for the lightweight repository and host the binary dataset separately.
Reasonable targets are a DOI-backed data repository, institutional storage,
object storage, or a dataset platform that supports large versioned artifacts.

Before upload:

1. Verify source rights support the stated CC BY 4.0 release.
2. Remove or re-home intermediate/source folders that are not part of the
   intended release.
3. Replace external symlinks with internal relative symlinks, hardlinks, or
   real files.
4. Generate `MANIFEST.csv` from the final release root.
5. Generate `MANIFEST.sha256.csv` for the uploaded artifact.

## Open Release TODOs

- Generate `MANIFEST.sha256.csv` once the final shared artifact layout is fixed.
