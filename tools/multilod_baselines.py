#!/usr/bin/env python3
"""Small read-only helpers for the MultiLOD baselines.

Stdlib-only and read-only by default. This tool inspects baseline *metadata*
(cards, configs, metrics, manifests) without importing baseline code, so it has
none of the ML dependencies declared in ``baselines/requirements.txt``.

Commands:
  list        Discover tasks and methods and show their status.
  validate    Check baseline metadata and shared split compatibility.
  leaderboard Regenerate a Markdown metric table from every ``metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REQUIRED_METHOD_FILES = ("card.md", "config.yaml", "metrics.json", "MANIFEST.csv")
# Files that are not method directories at the task level.
TASK_RESERVED = {"tasks", "splits", "common", "__pycache__"}
SPLIT_NAMES = ("train", "val")
RELATIVE_TARGET_FILES = ("relative_roof_outline.json", "relative_roof_structure.json")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def baselines_root() -> Path:
    return repo_root() / "baselines"


@dataclass
class Method:
    task: str
    method: str
    path: Path

    @property
    def metrics_path(self) -> Path:
        return self.path / "metrics.json"


def discover_tasks(root: Path) -> list[str]:
    tasks_dir = root / "tasks"
    if not tasks_dir.is_dir():
        return []
    return sorted(p.stem for p in tasks_dir.glob("*.md"))


def discover_methods(root: Path) -> list[Method]:
    methods: list[Method] = []
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir() or task_dir.name in TASK_RESERVED:
            continue
        # A task directory holds method subdirectories.
        for method_dir in sorted(task_dir.iterdir()):
            if not method_dir.is_dir() or method_dir.name == "__pycache__":
                continue
            methods.append(Method(task_dir.name, method_dir.name, method_dir))
    return methods


def load_metrics(method: Method) -> dict | None:
    try:
        return json.loads(method.metrics_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_json(path: Path, issues: list[str], label: str) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except OSError as exc:
        issues.append(f"{label}: cannot read {path}: {exc}")
        return None
    except json.JSONDecodeError as exc:
        issues.append(f"{label}: invalid JSON in {path}: {exc}")
        return None
    if not isinstance(data, dict):
        issues.append(f"{label}: expected a JSON object in {path}")
        return None
    return data


def discover_dataset_cities(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / "roof_outline.json").is_file()
    )


def validate_shared_splits(root: Path, dataset: Path) -> tuple[list[str], bool]:
    issues: list[str] = []
    payloads: dict[str, dict] = {}
    splits_root = root / "splits"

    for split in SPLIT_NAMES:
        path = splits_root / f"multilod__{split}.json"
        if not path.is_file():
            issues.append(f"splits: missing {path.name}")
            continue
        payload = load_json(path, issues, f"splits/{path.name}")
        if payload is None:
            continue
        if payload.get("split") != split:
            issues.append(f"splits/{path.name}: split field must be {split!r}")
        buildings = payload.get("buildings")
        assignment = payload.get("city_assignment")
        if not isinstance(buildings, dict):
            issues.append(f"splits/{path.name}: buildings must be an object")
        if not isinstance(assignment, dict):
            issues.append(f"splits/{path.name}: city_assignment must be an object")
        if isinstance(buildings, dict) and isinstance(assignment, dict):
            payloads[split] = payload

    if len(payloads) != len(SPLIT_NAMES):
        return issues, False

    assignments = payloads[SPLIT_NAMES[0]]["city_assignment"]
    for split, payload in payloads.items():
        if payload["city_assignment"] != assignments:
            issues.append(f"splits/multilod__{split}.json: inconsistent city_assignment")

    assigned_cities: dict[str, str] = {}
    for split in SPLIT_NAMES:
        cities = assignments.get(split)
        if not isinstance(cities, list):
            issues.append(f"splits: city_assignment.{split} must be a list")
            continue
        for city in cities:
            if city in assigned_cities:
                issues.append(
                    f"splits: {city} is assigned to both {assigned_cities[city]} and {split}"
                )
            assigned_cities[city] = split

    seen_buildings: dict[tuple[str, str], str] = {}
    actual_by_city: dict[str, set[str]] = {city: set() for city in assigned_cities}
    for split, payload in payloads.items():
        buildings = payload["buildings"]
        expected_cities = set(assignments.get(split, []))
        if set(buildings) != set(assigned_cities):
            issues.append(
                f"splits/multilod__{split}.json: building city keys do not match city_assignment"
            )
        for city, ids in buildings.items():
            if not isinstance(ids, list):
                issues.append(f"splits/{split}/{city}: building ids must be a list")
                continue
            if city in expected_cities and not ids:
                issues.append(f"splits/{split}/{city}: assigned city has no buildings")
            if city not in expected_cities and ids:
                issues.append(f"splits/{split}/{city}: unassigned city has {len(ids)} buildings")
            for building_id in ids:
                if not isinstance(building_id, str):
                    issues.append(f"splits/{split}/{city}: building ids must be strings")
                    continue
                key = (city, building_id)
                if key in seen_buildings:
                    issues.append(
                        f"splits: {city}/{building_id} appears in both "
                        f"{seen_buildings[key]} and {split}"
                    )
                seen_buildings[key] = split
                actual_by_city.setdefault(city, set()).add(building_id)

    dataset_cities = discover_dataset_cities(dataset)
    if not dataset_cities:
        return issues, False

    if set(dataset_cities) != set(assigned_cities):
        missing = sorted(set(dataset_cities) - set(assigned_cities))
        extra = sorted(set(assigned_cities) - set(dataset_cities))
        if missing:
            issues.append(f"splits: dataset cities missing from assignment: {', '.join(missing)}")
        if extra:
            issues.append(f"splits: assigned cities missing from dataset: {', '.join(extra)}")

    for city in sorted(set(dataset_cities) & set(assigned_cities)):
        target_sets: list[set[str]] = []
        for filename in RELATIVE_TARGET_FILES:
            path = dataset / city / filename
            data = load_json(path, issues, f"dataset/{city}/{filename}")
            if data is not None:
                target_sets.append(set(data))
        if len(target_sets) != len(RELATIVE_TARGET_FILES):
            continue
        if target_sets[0] != target_sets[1]:
            issues.append(
                f"dataset/{city}: relative outline and structure ids differ "
                f"(outline-only={len(target_sets[0] - target_sets[1])}, "
                f"structure-only={len(target_sets[1] - target_sets[0])})"
            )
        expected = set.intersection(*target_sets)
        actual = actual_by_city.get(city, set())
        if actual != expected:
            issues.append(
                f"splits/{city}: covers {len(actual)} buildings, current relative targets "
                f"contain {len(expected)} (missing={len(expected - actual)}, "
                f"stale={len(actual - expected)})"
            )

    return issues, True


def cmd_list(root: Path) -> int:
    tasks = discover_tasks(root)
    methods = discover_methods(root)
    print(f"Tasks ({len(tasks)}): {', '.join(tasks) if tasks else '(none)'}")
    print(f"Methods ({len(methods)}):")
    for m in methods:
        data = load_metrics(m)
        n = data.get("n_buildings") if data else None
        has_metrics = bool(data and data.get("metrics"))
        status = "evaluated" if has_metrics else "no-metrics"
        suffix = f" (n_buildings={n})" if n else ""
        print(f"  {m.task}/{m.method}: {status}{suffix}")
    return 0


def cmd_validate(root: Path, dataset: Path) -> int:
    tasks = set(discover_tasks(root))
    methods = discover_methods(root)
    issues: list[str] = []

    for m in methods:
        if m.task not in tasks:
            issues.append(f"{m.task}/{m.method}: no task contract tasks/{m.task}.md")
        for name in REQUIRED_METHOD_FILES:
            if not (m.path / name).is_file():
                issues.append(f"{m.task}/{m.method}: missing {name}")
        data = load_metrics(m)
        if data is None and (m.path / "metrics.json").is_file():
            issues.append(f"{m.task}/{m.method}: metrics.json is not valid JSON")

    split_issues, dataset_checked = validate_shared_splits(root, dataset)
    issues.extend(split_issues)

    if issues:
        print(f"FAIL: {len(issues)} issue(s)")
        for line in issues:
            print(f"  - {line}")
        return 1
    split_scope = "dataset-compatible" if dataset_checked else "structurally valid"
    print(
        f"OK: {len(methods)} method(s) across {len(tasks)} task(s); "
        f"shared splits are {split_scope}"
    )
    return 0


def cmd_leaderboard(root: Path, output: Path | None) -> int:
    methods = discover_methods(root)
    rows: list[tuple[str, str, dict]] = []
    metric_keys: list[str] = []
    for m in methods:
        data = load_metrics(m)
        metrics = (data or {}).get("metrics") or {}
        for k in metrics:
            if k not in metric_keys:
                metric_keys.append(k)
        rows.append((m.task, m.method, metrics))

    metric_keys.sort()
    header = ["task", "method", *metric_keys]
    lines = ["# MultiLOD Baselines Leaderboard", ""]
    lines.append(
        "Generated by `python tools/multilod_baselines.py leaderboard`. "
        "Do not edit by hand."
    )
    lines.append("")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for task, method, metrics in rows:
        cells = [task, method]
        for k in metric_keys:
            v = metrics.get(k)
            cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"

    if output:
        output.write_text(text)
        print(f"Wrote {output} ({len(rows)} row(s))")
    else:
        sys.stdout.write(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    p_validate = sub.add_parser("validate")
    p_validate.add_argument(
        "--dataset-root",
        type=Path,
        default=repo_root() / "dataset",
        help="Dataset payload used to verify exact split coverage (default: dataset/).",
    )
    p_lb = sub.add_parser("leaderboard")
    p_lb.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    root = baselines_root()
    if not root.is_dir():
        print(f"No baselines directory at {root}", file=sys.stderr)
        return 1

    if args.command == "list":
        return cmd_list(root)
    if args.command == "validate":
        return cmd_validate(root, args.dataset_root)
    if args.command == "leaderboard":
        return cmd_leaderboard(root, args.output)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
