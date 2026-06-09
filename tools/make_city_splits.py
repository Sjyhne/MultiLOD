#!/usr/bin/env python3
"""Generate city-held-out train/val splits for MultiLOD baselines.

Each city is assigned wholly to one split. Building ids are taken from buildings
that appear in both ``relative_roof_outline.json`` and
``relative_roof_structure.json`` (the released relative-height targets).

Edit CITY_ASSIGNMENT below, then run::

    python tools/make_city_splits.py
    python tools/make_city_splits.py --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Frozen 5/2 city-held-out assignment. Every released city must appear exactly once.
CITY_ASSIGNMENT: dict[str, list[str]] = {
    "train": [
        "bergen_tt14544",
        "kristiansand_fg14619",
        "rana_tt14443",
        "stavanger_fg14579",
        "tromso_fg14601",
    ],
    "val": [
        "sandvika_fg14588",
        "trondheim_tt14313",
    ],
}

SPLIT_NAMES = ("train", "val")
ALL_CITIES = sorted({city for cities in CITY_ASSIGNMENT.values() for city in cities})
OUTLINE_FILE = "relative_roof_outline.json"
STRUCTURE_FILE = "relative_roof_structure.json"
BUILDING_SOURCE = "relative_roof_outline+relative_roof_structure"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def dataset_root() -> Path:
    return repo_root() / "dataset"


def splits_dir() -> Path:
    return repo_root() / "baselines" / "splits"


def discover_cities(root: Path) -> list[str]:
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and "_" in p.name and (p / "roof_outline.json").is_file()
    )


def load_building_ids(city_dir: Path) -> list[str]:
    outline_path = city_dir / OUTLINE_FILE
    structure_path = city_dir / STRUCTURE_FILE
    if not outline_path.is_file():
        raise FileNotFoundError(f"missing {OUTLINE_FILE} in {city_dir}")
    if not structure_path.is_file():
        raise FileNotFoundError(f"missing {STRUCTURE_FILE} in {city_dir}")
    outline_ids = set(json.loads(outline_path.read_text()).keys())
    structure_ids = set(json.loads(structure_path.read_text()).keys())
    shared = outline_ids & structure_ids
    if not shared:
        raise ValueError(f"no shared relative roof buildings in {city_dir.name}")
    only_outline = outline_ids - structure_ids
    only_structure = structure_ids - outline_ids
    if only_outline or only_structure:
        print(
            f"warning: {city_dir.name} relative roof mismatch "
            f"(outline-only={len(only_outline)}, structure-only={len(only_structure)}); "
            "using intersection only",
            file=sys.stderr,
        )
    return sorted(shared, key=lambda value: (len(value), value))


def build_split_payload(split: str, assignment: dict[str, list[str]], building_ids: dict[str, list[str]]) -> dict:
    cities_for_split = set(assignment[split])
    buildings = {
        city: building_ids[city] if city in cities_for_split else []
        for city in ALL_CITIES
    }
    return {
        "_comment": (
            "Shared frozen split across all LOD tasks (lod0, lod0_5, lod1, lod2). "
            "City-held-out: each city belongs to exactly one split. "
            f"Cities in {split}: {', '.join(sorted(cities_for_split)) or '(none)'}. "
            "Frozen once published."
        ),
        "schema_version": 1,
        "split": split,
        "split_policy": "city_held_out",
        "building_source": BUILDING_SOURCE,
        "city_assignment": {name: assignment[name] for name in SPLIT_NAMES},
        "buildings": buildings,
    }


def write_splits(root: Path, out_dir: Path) -> dict[str, int]:
    building_ids = {city: load_building_ids(root / city) for city in ALL_CITIES}
    counts: dict[str, int] = {}
    for split in SPLIT_NAMES:
        payload = build_split_payload(split, CITY_ASSIGNMENT, building_ids)
        path = out_dir / f"multilod__{split}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        counts[split] = sum(len(ids) for ids in payload["buildings"].values())
    return counts


def validate_splits(root: Path, out_dir: Path) -> list[str]:
    issues: list[str] = []
    released = set(discover_cities(root))
    assigned = set(ALL_CITIES)

    if assigned != released:
        missing = sorted(released - assigned)
        extra = sorted(assigned - released)
        if missing:
            issues.append(f"cities missing from CITY_ASSIGNMENT: {', '.join(missing)}")
        if extra:
            issues.append(f"CITY_ASSIGNMENT references unknown cities: {', '.join(extra)}")

    seen_cities: dict[str, str] = {}
    for split_name, cities in CITY_ASSIGNMENT.items():
        for city in cities:
            if city in seen_cities:
                issues.append(f"{city} assigned to both {seen_cities[city]} and {split_name}")
            seen_cities[city] = split_name

    seen_buildings: dict[tuple[str, str], str] = {}
    for split in SPLIT_NAMES:
        path = out_dir / f"multilod__{split}.json"
        if not path.is_file():
            issues.append(f"missing split file: {path.name}")
            continue
        payload = json.loads(path.read_text())
        for city, ids in payload.get("buildings", {}).items():
            expected = city in set(CITY_ASSIGNMENT[split])
            if expected and not ids:
                issues.append(f"{split}/{city}: expected buildings but list is empty")
            if not expected and ids:
                issues.append(f"{split}/{city}: city not in {split} but has {len(ids)} buildings")
            for building_id in ids:
                key = (city, building_id)
                if key in seen_buildings:
                    issues.append(
                        f"{city}/{building_id} appears in both "
                        f"{seen_buildings[key]} and {split}"
                    )
                seen_buildings[key] = split

    for city in ALL_CITIES:
        expected = load_building_ids(root / city)
        actual = sorted(
            building_id
            for split in SPLIT_NAMES
            for building_id in json.loads((out_dir / f"multilod__{split}.json").read_text())["buildings"][city]
        )
        if set(expected) != set(actual):
            issues.append(
                f"{city}: split files cover {len(actual)} buildings, dataset has {len(expected)}"
            )

    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate split files without rewriting them.",
    )
    args = parser.parse_args(argv)

    root = dataset_root()
    out_dir = splits_dir()
    if not root.is_dir():
        print(f"Dataset root not found: {root}", file=sys.stderr)
        return 1

    if args.validate:
        issues = validate_splits(root, out_dir)
        if issues:
            for issue in issues:
                print(f"FAIL: {issue}", file=sys.stderr)
            return 1
        print("OK: city-held-out splits are consistent with the dataset.")
        return 0

    counts = write_splits(root, out_dir)
    issues = validate_splits(root, out_dir)
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}", file=sys.stderr)
        return 1

    test_path = out_dir / "multilod__test.json"
    if test_path.is_file():
        test_path.unlink()
    print("Wrote baselines/splits/multilod__{train,val}.json")
    for split in SPLIT_NAMES:
        cities = ", ".join(CITY_ASSIGNMENT[split])
        print(f"  {split}: {counts[split]} buildings ({cities})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
