# Baseline Card: <task> / <method>

## Summary

One paragraph: what this baseline does, what task it targets, and the headline
result.

## Task

- Task: `<task>` (see `baselines/tasks/<task>.md`).
- Split(s): `splits/<task>__<split>.json`.
- Metric(s): list the metrics reported, defined in the task contract.

## Method

- Family/architecture:
- Inputs used (modalities): aerial COG / surfaceclass COPC / optional DTM COPC /
  roof JSON.
- Key design choices:
- Reference (paper, repo, or original code):

## Configuration

The exact configuration is in `config.yaml`. Note any values that matter for
reproduction (seed, epochs, hardware).

## Training

- Hardware:
- Training time:
- Data used (cities/splits):

## Results

Reported on `<split>` and produced by `baselines/common/eval.py` into
`metrics.json`.

| metric | value |
| ------ | ----- |
|        |       |

## Artifacts

Heavy artifacts are hosted with the dataset and listed in `MANIFEST.csv`:

- `checkpoints/...`

## Provenance & Limitations

- Data version / dataset release this baseline was trained against:
- Known limitations or caveats:
