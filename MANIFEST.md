# Manifest

Generate the release manifest from the repository root. The tooling scans
`./dataset` when that directory contains city folders:

```bash
python tools/multilod_dataset.py manifest --output MANIFEST.csv
```

The generated CSV contains:

- `path`: dataset-relative file path.
- `city`: city folder when the file belongs to a city.
- `modality`: inferred file modality.
- `suffix`: file suffix chain.
- `size_bytes`: file size.

For archival releases, include SHA-256 hashes:

```bash
python tools/multilod_dataset.py manifest --hash --output MANIFEST.sha256.csv
```

Hashing reads every file and can take much longer than the default manifest.
