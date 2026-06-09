"""Dataset access helpers for baselines.

Thin loaders over the released city folders and the frozen splits in
``baselines/splits/``. Geometry contracts are documented in ``docs/schema.md``.
"""

from __future__ import annotations

import json
from pathlib import Path


def repo_root() -> Path:
    """Repository root (two levels up from baselines/common/)."""
    return Path(__file__).resolve().parents[2]


def dataset_root() -> Path:
    """Root of the dataset payload (the city folders live here)."""
    return repo_root() / "dataset"


def load_split(split: str, task: str | None = None) -> dict[str, list[str]]:
    """Load a frozen split as ``{city: [building_id, ...]}``.

    By default reads the shared split ``baselines/splits/multilod__<split>.json``
    used across all LOD tasks (same buildings, different targets). Pass ``task``
    to use a task-specific override file ``<task>__<split>.json`` if one exists.
    """
    splits_dir = repo_root() / "baselines" / "splits"
    if task is not None:
        override = splits_dir / f"{task}__{split}.json"
        if override.is_file():
            return json.loads(override.read_text())["buildings"]
    data = json.loads((splits_dir / f"multilod__{split}.json").read_text())
    return data["buildings"]


def load_roof_structure(city_dir: Path, *, relative: bool = True) -> dict:
    """Load roof structure targets (relative by default for baseline tasks)."""
    name = "relative_roof_structure.json" if relative else "roof_structure.json"
    return json.loads((city_dir / name).read_text())


def load_roof_outline(city_dir: Path, *, relative: bool = True) -> dict:
    """Load roof outline targets (relative by default for baseline tasks)."""
    name = "relative_roof_outline.json" if relative else "roof_outline.json"
    return json.loads((city_dir / name).read_text())


def iter_split_buildings(split: str, task: str | None = None):
    """Yield ``(city, building_id, city_dir)`` for every building in a split."""
    root = dataset_root()
    for city, building_ids in load_split(split, task).items():
        city_dir = root / city
        for building_id in building_ids:
            yield city, building_id, city_dir
