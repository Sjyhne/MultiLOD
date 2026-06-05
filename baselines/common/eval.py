"""Produce a baseline ``metrics.json`` from predictions + a frozen split.

This is the only sanctioned way to generate the numbers that land in each
baseline's ``metrics.json`` and the leaderboard. It loads ground truth from the
dataset, predictions from a method's output, aggregates per-building metrics
from ``baselines/common/metrics.py``, and writes a metrics file.

Usage (once implemented):

    python baselines/common/eval.py \
        --task lod2 \
        --split test \
        --predictions baselines/lod2/<method>/predictions \
        --output baselines/lod2/<method>/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(task: str, split: str, predictions: Path) -> dict:
    """Compute aggregated metrics for one baseline.

    Returns a JSON-serializable dict shaped like::

        {
          "task": task,
          "split": split,
          "n_buildings": int,
          "metrics": {"node_f1": float, "edge_f1": float, ...}
        }

    Wire this up to ``baselines/common/data.py`` and
    ``baselines/common/metrics.py``.
    """
    raise NotImplementedError(
        "Load GT + predictions over the split, aggregate metrics, return dict."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    result = evaluate(args.task, args.split, args.predictions)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
