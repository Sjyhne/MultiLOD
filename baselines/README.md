# MultiLOD Baselines

This directory tracks the baseline methods released alongside the MultiLOD
dataset. It follows the same split philosophy as the rest of the repository:
**lightweight, reviewable artifacts live in Git; heavy binaries are hosted with
the dataset** and excluded by `.gitignore`.

In Git:

- Task contracts (`tasks/`) and frozen evaluation splits (`splits/`).
- Per-method `card.md`, `config.yaml`, and `metrics.json`.
- Per-method `MANIFEST.csv` describing the heavy artifacts.
- Baseline code (`common/` and per-method scripts).

Hosted with the dataset (gitignored):

- Trained checkpoints (`<task>/<method>/checkpoints/`).
- Any large prediction dumps (`<task>/<method>/predictions/`).

## Layout

```text
baselines/
├── README.md
├── BASELINE_CARD_TEMPLATE.md
├── LEADERBOARD.md
├── requirements.txt
├── common/                 # shared, importable baseline code
│   ├── data.py
│   ├── metrics.py
│   └── eval.py
├── tasks/                  # one contract per LOD level
│   ├── lod0.md  lod0_5.md  lod1.md  lod2.md
├── splits/                 # shared across all LOD tasks (same buildings)
│   └── multilod__{train,val}.json
└── <task>/                 # lod0/ lod0_5/ lod1/ lod2/
    └── <method>/
        ├── card.md
        ├── config.yaml
        ├── metrics.json
        ├── MANIFEST.csv
        └── checkpoints/     # gitignored, hosted with the dataset
```

## Dependency separation

The root dataset tooling under `tools/multilod_dataset.py` and
`tools/multilod_project.py` is intentionally stdlib-only (plus optional Pillow/
numpy/laspy for projection). Baseline code may depend on heavier ML libraries.
Those dependencies are declared in `baselines/requirements.txt` and must **not**
be imported by the root tooling. `tools/multilod_baselines.py` is itself
stdlib-only: it inspects baseline metadata without importing baseline code.

## Adding a baseline

1. Reuse the shared frozen split `splits/multilod__{train,val}.json`
   (keyed by city → `building_id`). The four LOD tasks share one split so a
   building is never train for one level and val for another. Only add a
   `splits/<task>__<split>.json` override if a task genuinely needs a different
   building set.
2. Create `<task>/<method>/` and copy `BASELINE_CARD_TEMPLATE.md` to `card.md`.
3. Add `config.yaml` with the exact reproducible configuration.
4. Train/predict using code that imports `baselines/common`.
5. Produce `metrics.json` with `python baselines/common/eval.py` so numbers are
   computed, never hand-entered.
6. List heavy artifacts in `MANIFEST.csv`; upload checkpoints to the dataset
   host.
7. Regenerate the leaderboard:
   ```bash
   python tools/multilod_baselines.py leaderboard --output baselines/LEADERBOARD.md
   ```

## Validate

```bash
python tools/multilod_baselines.py list
python tools/multilod_baselines.py validate
```

Validation checks method metadata and the shared split files. When the dataset
payload is available under `dataset/`, it also requires the split ids to match
the current relative roof targets exactly. Use `--dataset-root <path>` when the
payload is stored elsewhere.
