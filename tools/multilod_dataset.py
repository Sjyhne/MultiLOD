#!/usr/bin/env python3
"""Small read-only helpers for the MultiLOD dataset folder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


CITY_REQUIRED_FILES = ("settings.json", "roof_outline.json", "roof_structure.json")
CITY_REQUIRED_DIRS = ("cog",)
CITY_DIR_RE = re.compile(r"^[a-z]+_(?:tt|fg)\d+$")
DSM_CLASSIFIED_RE = re.compile(r"^dsm_(\d+)_classified$")
DSM_SURFACE_RE = re.compile(r"^dsm_(\d+)_surfaceclass$")


@dataclass
class CitySummary:
    city: str
    path: str
    status: str
    settings_crs: str | None
    aoi_crs: str | None
    cog_tif: int
    surfaceclass_dir: str | None
    surfaceclass_copc_laz: int
    dtm_ground_interpolated_copc_laz: int
    roof_outline_buildings: int | None = None
    roof_structure_buildings: int | None = None
    roof_structure_faces: int | None = None
    relative_roof_outline_buildings: int | None = None
    relative_roof_structure_buildings: int | None = None


@dataclass
class AuditIssue:
    severity: str
    area: str
    path: str
    issue: str


def contains_city_dirs(root: Path) -> bool:
    if not root.is_dir():
        return False
    for path in root.iterdir():
        if path.is_dir() and (
            all((path / name).is_file() for name in CITY_REQUIRED_FILES)
            or bool(CITY_DIR_RE.match(path.name))
        ):
            return True
    return False


def dataset_root_from_script() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    nested_dataset_root = repo_root / "dataset"
    if contains_city_dirs(nested_dataset_root):
        return nested_dataset_root
    return repo_root


def looks_like_city_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if all((path / name).is_file() for name in CITY_REQUIRED_FILES):
        return True
    return bool(CITY_DIR_RE.match(path.name))


def discover_city_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if looks_like_city_dir(path))


def count_files(path: Path, suffixes: tuple[str, ...]) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and item.name.lower().endswith(suffixes))


def find_first_dir(path: Path, pattern: re.Pattern[str]) -> Path | None:
    matches = sorted(item for item in path.iterdir() if item.is_dir() and pattern.match(item.name))
    return matches[0] if matches else None


def count_json_object_keys(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return len(value)


def load_json_object(path: Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def count_structure_faces(path: Path) -> int | None:
    if not path.is_file():
        return None
    structures = load_json_object(path)
    return sum(len(structure.get("faces") or []) for structure in structures.values() if isinstance(structure, dict))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def city_aoi_path(city_root: Path) -> Path | None:
    city_name = city_root.name.split("_", 1)[0]
    candidate = city_root / f"{city_name}.json"
    if candidate.is_file():
        return candidate
    matches = sorted(path for path in city_root.glob("*.json") if path.name not in CITY_REQUIRED_FILES)
    return matches[0] if matches else None


def city_settings_crs(city_root: Path) -> str | None:
    path = city_root / "settings.json"
    if not path.is_file():
        return None
    return load_json(path).get("AP_coordinate_system")


def city_aoi_crs(city_root: Path) -> str | None:
    path = city_aoi_path(city_root)
    if path is None:
        return None
    return load_json(path).get("crs", {}).get("properties", {}).get("name")


def laz_tile_ids(path: Path, trailing_tags: tuple[str, ...] = ()) -> set[str]:
    if not path.is_dir():
        return set()
    tile_ids: set[str] = set()
    for item in path.iterdir():
        if not item.is_file():
            continue
        name = item.name
        lower = name.lower()
        if lower.endswith(".copc.laz"):
            stem = name[: -len(".copc.laz")]
        elif lower.endswith(".laz"):
            stem = name[: -len(".laz")]
        else:
            continue
        for tag in trailing_tags:
            if stem.endswith(tag):
                stem = stem[: -len(tag)]
        tile_ids.add(stem)
    return tile_ids


def status_from_issues(issues: list[str]) -> str:
    return "ok" if not issues else "check"


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def summarize_city(city_root: Path, include_buildings: bool = False) -> CitySummary:
    surfaceclass_dir = find_first_dir(city_root, DSM_SURFACE_RE)
    dtm_dir = city_root / "dtm_ground_interpolated"

    issues = validate_city(city_root, check_tiles=False)
    outline_count = None
    structure_count = None
    if include_buildings:
        outline_count = count_json_object_keys(city_root / "roof_outline.json")
        structure_count = count_json_object_keys(city_root / "roof_structure.json")
    structure_faces = count_structure_faces(city_root / "roof_structure.json") if include_buildings else None
    relative_outline_count = count_json_object_keys(city_root / "relative_roof_outline.json") if include_buildings and (city_root / "relative_roof_outline.json").is_file() else None
    relative_structure_count = count_json_object_keys(city_root / "relative_roof_structure.json") if include_buildings and (city_root / "relative_roof_structure.json").is_file() else None

    return CitySummary(
        city=city_root.name,
        path=str(city_root),
        status=status_from_issues(issues),
        settings_crs=city_settings_crs(city_root),
        aoi_crs=city_aoi_crs(city_root),
        cog_tif=count_files(city_root / "cog", (".tif", ".tiff")),
        surfaceclass_dir=surfaceclass_dir.name if surfaceclass_dir else None,
        surfaceclass_copc_laz=count_files(surfaceclass_dir, (".copc.laz",)) if surfaceclass_dir else 0,
        dtm_ground_interpolated_copc_laz=count_files(dtm_dir, (".copc.laz",)),
        roof_outline_buildings=outline_count,
        roof_structure_buildings=structure_count,
        roof_structure_faces=structure_faces,
        relative_roof_outline_buildings=relative_outline_count,
        relative_roof_structure_buildings=relative_structure_count,
    )


def finite_xyz(node: Any) -> bool:
    if not isinstance(node, list) or len(node) < 3:
        return False
    return all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in node[:3])


def validate_structure_topology(path: Path, label: str) -> list[str]:
    if not path.is_file():
        return []
    structures = load_json_object(path)
    counters = {
        "missing_nodes": 0,
        "missing_edges": 0,
        "missing_faces": 0,
        "invalid_nodes": 0,
        "invalid_edges": 0,
        "duplicate_edge_ids": 0,
        "short_face_rings": 0,
        "repeated_face_edges": 0,
        "unknown_face_edges": 0,
        "disconnected_face_rings": 0,
        "degenerate_face_rings": 0,
        "nonmanifold_edges": 0,
        "negative_relative_z": 0,
        "missing_relative_reference": 0,
    }
    total_faces = 0

    for building_id, structure in structures.items():
        if not isinstance(structure, dict):
            counters["missing_nodes"] += 1
            continue
        nodes = structure.get("nodes") or []
        edges = structure.get("edges") or []
        faces = structure.get("faces") or []
        if not nodes:
            counters["missing_nodes"] += 1
        if not edges:
            counters["missing_edges"] += 1
        if not faces:
            counters["missing_faces"] += 1
        if label.startswith("relative"):
            if any(finite_xyz(node) and float(node[2]) < -0.001 for node in nodes):
                counters["negative_relative_z"] += 1
            if structure.get("ground_reference_z") is None or not structure.get("height_reference"):
                counters["missing_relative_reference"] += 1

        invalid_node = any(not finite_xyz(node) for node in nodes)
        if invalid_node:
            counters["invalid_nodes"] += 1

        edge_by_id: dict[int, tuple[int, int]] = {}
        edge_ref_counts: dict[int, int] = {}
        invalid_edge = False
        duplicate_edge_id = False
        for fallback_id, edge in enumerate(edges):
            if not isinstance(edge, list) or len(edge) < 3 or not isinstance(edge[2], dict):
                invalid_edge = True
                continue
            source, target, attrs = edge[0], edge[1], edge[2]
            if not isinstance(source, int) or not isinstance(target, int) or source < 0 or target < 0 or source >= len(nodes) or target >= len(nodes):
                invalid_edge = True
                continue
            edge_id = int(attrs.get("edge_id", fallback_id))
            if edge_id in edge_by_id:
                duplicate_edge_id = True
            edge_by_id[edge_id] = (source, target)
            edge_ref_counts[edge_id] = 0
            if int(attrs.get("n_face_refs", len(attrs.get("face_refs") or [])) or 0) > 2:
                counters["nonmanifold_edges"] += 1
        if invalid_edge:
            counters["invalid_edges"] += 1
        if duplicate_edge_id:
            counters["duplicate_edge_ids"] += 1

        for face in faces:
            total_faces += 1
            edge_refs = face.get("edge_refs") if isinstance(face, dict) else None
            if not edge_refs or len(edge_refs) < 3:
                counters["short_face_rings"] += 1
                continue

            edge_ids = [int(ref.get("edge_id", -1)) for ref in edge_refs if isinstance(ref, dict)]
            if len(edge_ids) != len(edge_refs) or any(edge_id not in edge_by_id for edge_id in edge_ids):
                counters["unknown_face_edges"] += 1
                continue
            if len(set(edge_ids)) != len(edge_ids):
                counters["repeated_face_edges"] += 1

            oriented: list[tuple[int, int]] = []
            for ref in edge_refs:
                source, target = edge_by_id[int(ref["edge_id"])]
                if ref.get("reversed"):
                    source, target = target, source
                oriented.append((source, target))
                edge_ref_counts[int(ref["edge_id"])] += 1

            if any(oriented[index][1] != oriented[(index + 1) % len(oriented)][0] for index in range(len(oriented))):
                counters["disconnected_face_rings"] += 1
            ring_nodes = [source for source, _target in oriented]
            if len(set(ring_nodes)) < 3:
                counters["degenerate_face_rings"] += 1

        counters["nonmanifold_edges"] += sum(1 for count in edge_ref_counts.values() if count > 2)

    issues = []
    if not structures:
        issues.append(f"{label}: no buildings")
    if total_faces == 0:
        issues.append(f"{label}: no face rings")
    for key, value in counters.items():
        if value:
            issues.append(f"{label}: {value} {key}")
    return issues


def validate_group_mapping(city_root: Path, structure_keys: set[str]) -> list[str]:
    path = city_root / "fkb50_group_mapping.json"
    if not path.is_file():
        return ["missing file: fkb50_group_mapping.json"]
    mapping = load_json_object(path)
    mapping_keys = set(mapping)
    issues = []
    if mapping_keys != structure_keys:
        issues.append(
            "fkb50_group_mapping key mismatch: "
            f"mapping_only={len(mapping_keys - structure_keys)}, structure_only={len(structure_keys - mapping_keys)}"
        )
    missing_source_ids = sum(1 for record in mapping.values() if not isinstance(record, dict) or not record.get("source_building_ids"))
    if missing_source_ids:
        issues.append(f"fkb50_group_mapping: {missing_source_ids} records missing source_building_ids")
    return issues


def validate_relative_products(city_root: Path, absolute_keys: set[str]) -> list[str]:
    issues = []
    outline_path = city_root / "relative_roof_outline.json"
    structure_path = city_root / "relative_roof_structure.json"
    manifest_path = city_root / "relative_ground_reference_manifest.csv"
    metadata_path = city_root / "relative_metadata.json"

    if not outline_path.is_file() and not structure_path.is_file():
        return issues
    if not outline_path.is_file():
        issues.append("missing file: relative_roof_outline.json")
        return issues
    if not structure_path.is_file():
        issues.append("missing file: relative_roof_structure.json")
        return issues
    if not manifest_path.is_file():
        issues.append("missing file: relative_ground_reference_manifest.csv")
    if not metadata_path.is_file():
        issues.append("missing file: relative_metadata.json")

    relative_outline = load_json_object(outline_path)
    relative_structure = load_json_object(structure_path)
    outline_keys = set(relative_outline)
    structure_keys = set(relative_structure)
    if outline_keys != structure_keys:
        issues.append(
            "relative building mismatch: "
            f"outline_only={len(outline_keys - structure_keys)}, structure_only={len(structure_keys - outline_keys)}"
        )
    relative_keys = outline_keys | structure_keys
    if not relative_keys <= absolute_keys:
        issues.append(f"relative keys not in absolute vectors: {len(relative_keys - absolute_keys)}")

    if metadata_path.is_file():
        metadata = load_json(metadata_path)
        city_root_value = metadata.get("city_root")
        if city_root_value and Path(city_root_value).is_absolute():
            issues.append("non-portable relative_metadata city_root path")
        if city_root_value and city_root_value != city_root.name:
            issues.append(f"relative_metadata city_root mismatch: {city_root_value}")
        if not metadata.get("method"):
            issues.append("relative_metadata missing method")
        dtm_dir_value = metadata.get("dtm_dir")
        if dtm_dir_value and Path(dtm_dir_value).is_absolute():
            issues.append("non-portable relative_metadata dtm_dir path")

    issues.extend(validate_structure_topology(structure_path, "relative_roof_structure"))
    return issues


def validate_portable_fkb50_manifest(city_root: Path) -> list[str]:
    path = city_root / "fkb50_export_manifest.json"
    if not path.is_file():
        return ["missing file: fkb50_export_manifest.json"]
    manifest = load_json(path)
    issues = []
    for key in ("source",):
        value = manifest.get(key)
        if value and Path(value).is_absolute():
            issues.append(f"non-portable fkb50_export_manifest {key} path")
    for key, value in (manifest.get("outputs") or {}).items():
        if value and Path(value).is_absolute():
            issues.append(f"non-portable fkb50_export_manifest output path: {key}")
    return issues


def validate_city(city_root: Path, check_tiles: bool = True) -> list[str]:
    issues: list[str] = []
    for name in CITY_REQUIRED_FILES:
        if not (city_root / name).is_file():
            issues.append(f"missing file: {name}")
    for name in CITY_REQUIRED_DIRS:
        if not (city_root / name).is_dir():
            issues.append(f"missing directory: {name}/")

    surfaceclass_dir = find_first_dir(city_root, DSM_SURFACE_RE)
    dtm_dir = city_root / "dtm_ground_interpolated"

    if surfaceclass_dir is None:
        issues.append("missing directory: dsm_<N>_surfaceclass/")

    if not check_tiles or surfaceclass_dir is None:
        return issues

    relative_metadata = city_root / "relative_metadata.json"
    if relative_metadata.is_file():
        metadata = load_json(relative_metadata)
        city_root_value = metadata.get("city_root")
        dtm_dir_value = metadata.get("dtm_dir")
        if city_root_value and Path(city_root_value).is_absolute():
            issues.append("non-portable relative_metadata city_root path")
        if dtm_dir_value and Path(dtm_dir_value).is_absolute():
            issues.append("non-portable relative_metadata dtm_dir path")
        expected_city_root = city_root.name
        expected_dtm_dir = f"{city_root.name}/dtm_ground_interpolated"
        if city_root_value and city_root_value != expected_city_root:
            issues.append(f"relative_metadata city_root mismatch: {city_root_value}")
        if dtm_dir_value and dtm_dir_value != expected_dtm_dir:
            issues.append(f"relative_metadata dtm_dir mismatch: {dtm_dir_value}")

    surface_tiles = laz_tile_ids(surfaceclass_dir)

    if dtm_dir.is_dir():
        dtm_tiles = laz_tile_ids(dtm_dir, trailing_tags=("_ground",))
    else:
        dtm_tiles = set()

    if dtm_dir.is_dir() and surface_tiles != dtm_tiles:
        issues.append(
            "tile mismatch: surfaceclass vs dtm_ground_interpolated "
            f"(surfaceclass_only={len(surface_tiles - dtm_tiles)}, "
            f"dtm_only={len(dtm_tiles - surface_tiles)})"
        )

    outline_path = city_root / "roof_outline.json"
    structure_path = city_root / "roof_structure.json"
    outline_count = count_json_object_keys(outline_path)
    structure_count = count_json_object_keys(structure_path)
    if outline_count != structure_count:
        issues.append(f"building mismatch: roof_outline={outline_count}, roof_structure={structure_count}")
    if outline_path.is_file() and structure_path.is_file():
        outline = load_json_object(outline_path)
        structure = load_json_object(structure_path)
        outline_keys = set(outline)
        structure_keys = set(structure)
        if outline_keys != structure_keys:
            issues.append(
                "building key mismatch: "
                f"outline_only={len(outline_keys - structure_keys)}, structure_only={len(structure_keys - outline_keys)}"
            )
        issues.extend(validate_structure_topology(structure_path, "roof_structure"))
        issues.extend(validate_group_mapping(city_root, structure_keys))
        issues.extend(validate_relative_products(city_root, structure_keys))
        issues.extend(validate_portable_fkb50_manifest(city_root))

    return issues


def write_table(rows: list[dict[str, Any]], fields: list[str]) -> None:
    widths = {field: len(field) for field in fields}
    for row in rows:
        for field in fields:
            widths[field] = max(widths[field], len(str(row.get(field, ""))))

    print("  ".join(field.ljust(widths[field]) for field in fields))
    print("  ".join("-" * widths[field] for field in fields))
    for row in rows:
        print("  ".join(str(row.get(field, "")).ljust(widths[field]) for field in fields))


def emit_rows(rows: list[dict[str, Any]], output_format: str, fields: list[str]) -> None:
    if output_format == "json":
        print(json.dumps(rows, indent=2))
    elif output_format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    else:
        write_table(rows, fields)


def command_list(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    cities = discover_city_dirs(root)
    summaries = [asdict(summarize_city(city, include_buildings=args.with_buildings)) for city in cities]
    fields = [
        "city",
        "status",
        "cog_tif",
        "surfaceclass_copc_laz",
        "dtm_ground_interpolated_copc_laz",
    ]
    if args.with_buildings:
        fields.extend([
            "roof_outline_buildings",
            "roof_structure_buildings",
            "roof_structure_faces",
            "relative_roof_outline_buildings",
            "relative_roof_structure_buildings",
        ])
    emit_rows(summaries, args.format, fields)
    return 0


def resolve_city(root: Path, city: str) -> Path:
    path = Path(city)
    if path.exists():
        return path.resolve()
    candidate = root / city
    if candidate.exists():
        return candidate.resolve()
    matches = [item for item in discover_city_dirs(root) if item.name.startswith(city.lower())]
    if len(matches) == 1:
        return matches[0].resolve()
    if not matches:
        raise SystemExit(f"City not found: {city}")
    raise SystemExit("City name is ambiguous: " + ", ".join(item.name for item in matches))


def command_inspect(args: argparse.Namespace) -> int:
    city_root = resolve_city(args.root.resolve(), args.city)
    summary = asdict(summarize_city(city_root, include_buildings=True))
    if args.format == "json":
        print(json.dumps(summary, indent=2))
        return 0
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    cities = [resolve_city(root, args.city)] if args.city else discover_city_dirs(root)
    if not cities:
        emit_rows(
            [
                {
                    "city": "-",
                    "status": "error",
                    "issues": f"no city folders discovered under {root}",
                }
            ],
            args.format,
            ["city", "status", "issues"],
        )
        return 1
    rows: list[dict[str, Any]] = []
    has_issues = False
    for city in cities:
        issues = validate_city(city, check_tiles=not args.quick)
        has_issues = has_issues or bool(issues)
        rows.append(
            {
                "city": city.name,
                "status": status_from_issues(issues),
                "issues": "; ".join(issues),
            }
        )
    emit_rows(rows, args.format, ["city", "status", "issues"])
    return 1 if has_issues else 0


def audit_symlinks(root: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    resolved_root = root.resolve()
    for path in sorted(item for item in root.rglob("*") if item.is_symlink()):
        relative = path.relative_to(root)
        raw_target = path.readlink()
        resolved_target = raw_target if raw_target.is_absolute() else path.parent / raw_target
        resolved_target = resolved_target.resolve(strict=False)
        if not is_relative_to(resolved_target, resolved_root):
            issues.append(
                AuditIssue(
                    severity="error",
                    area="self_contained",
                    path=str(relative),
                    issue=f"symlink resolves outside dataset root: {raw_target}",
                )
            )
        elif not resolved_target.exists():
            issues.append(
                AuditIssue(
                    severity="error",
                    area="self_contained",
                    path=str(relative),
                    issue=f"broken symlink: {raw_target}",
                )
            )
        elif raw_target.is_absolute():
            issues.append(
                AuditIssue(
                    severity="warning",
                    area="portability",
                    path=str(relative),
                    issue="symlink target is absolute; prefer dataset-relative links",
                )
            )
    return issues


def audit_release_artifacts(root: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    release_blockers = [
        ("LICENSE", "license terms are still pending"),
    ]
    for relative, issue in release_blockers:
        path = root / relative
        if path.is_file() and "pending final review" in path.read_text(encoding="utf-8"):
            issues.append(AuditIssue("error", "release", relative, issue))

    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        relative = path.relative_to(root)
        name = path.name
        if name == ".git":
            continue
        if name == ".claude" or name.endswith("_sparse_backup") or " (ferdig)" in name or name == "bakke_class2":
            issues.append(
                AuditIssue(
                    severity="warning",
                    area="release_scope",
                    path=str(relative),
                    issue="working/source-looking directory present in dataset tree",
                )
            )
    return issues


def audit_hardlinks(root: Path) -> list[AuditIssue]:
    linked_files = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink() and path.stat().st_nlink > 1:
            linked_files += 1
    if not linked_files:
        return []
    return [
        AuditIssue(
            severity="warning",
            area="packaging",
            path=".",
            issue=f"{linked_files} files have multiple hardlinks; archive/upload tooling must preserve or materialize them",
        )
    ]


def audit_city_validation(root: Path) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    cities = discover_city_dirs(root)
    if not cities:
        return [
            AuditIssue(
                "error",
                "city_validation",
                ".",
                f"no city folders discovered under {root}",
            )
        ]
    for city in cities:
        for issue in validate_city(city):
            issues.append(AuditIssue("error", "city_validation", city.name, issue))
    return issues


def command_audit(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    issues = [
        *audit_city_validation(root),
        *audit_symlinks(root),
        *audit_release_artifacts(root),
        *audit_hardlinks(root),
    ]
    if args.format == "json":
        print(json.dumps([asdict(issue) for issue in issues], indent=2))
    else:
        rows = [asdict(issue) for issue in issues]
        emit_rows(rows, args.format, ["severity", "area", "path", "issue"])
    return 1 if any(issue.severity == "error" for issue in issues) else 0


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_modality(relative_path: Path) -> str:
    parts = relative_path.parts
    if not parts:
        return "unknown"
    if len(parts) == 1:
        return "project_metadata"
    if parts[0] == "tools":
        return "tooling"
    if parts[0] == "docs":
        return "documentation"
    if len(parts) >= 2:
        name = parts[1]
        if name == "cog":
            return "aerial_cog"
        if name.startswith("dsm_") and name.endswith("_classified"):
            return "classified_point_cloud"
        if name.startswith("dsm_") and name.endswith("_surfaceclass"):
            return "surfaceclass_point_cloud"
        if name == "dtm_ground_interpolated":
            return "dtm_ground_interpolated"
        if name == "aerial_segmentation":
            return "aerial_segmentation"
        if name == "building_visualizations":
            return "visualization"
        if name == "bakke_class2":
            return "ground_class_source"
        if name.startswith("dtm_"):
            return "dtm_source"
        if name in CITY_REQUIRED_FILES or name in {
            "relative_roof_outline.json",
            "relative_roof_structure.json",
            "relative_metadata.json",
            "relative_ground_reference_manifest.csv",
            "fkb50_group_mapping.json",
            "fkb50_export_manifest.json",
            "fkb50_benchmark_eligibility.csv",
            "fkb50_benchmark_eligibility_summary.json",
            "openpointclass_reference_summary.json",
            "openpointclass_scene_ground_manifest.json",
            "roof_outline.geojson",
            "roof_structure_edges.geojson",
            "roof_structure_nodes.geojson",
        }:
            return "building_metadata"
        if name.endswith(".json"):
            return "aoi"
    return "other"


def iter_manifest_rows(root: Path, include_hash: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if "__pycache__" in path.parts:
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        relative = path.relative_to(root)
        row: dict[str, Any] = {
            "path": str(relative),
            "city": relative.parts[0] if looks_like_city_dir(root / relative.parts[0]) else "",
            "modality": manifest_modality(relative),
            "suffix": "".join(path.suffixes),
            "size_bytes": path.stat().st_size,
        }
        if include_hash:
            row["sha256"] = sha256_file(path)
        rows.append(row)
    return rows


def command_manifest(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    rows = iter_manifest_rows(root, include_hash=args.hash)
    fields = ["path", "city", "modality", "suffix", "size_bytes"]
    if args.hash:
        fields.append("sha256")
    if args.output:
        output_path = args.output.resolve()
        rows = [row for row in rows if (root / row["path"]).resolve() != output_path]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(args.output)
    else:
        emit_rows(rows, args.format, fields)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only MultiLOD dataset helpers.")
    parser.add_argument(
        "--root",
        type=Path,
        default=dataset_root_from_script(),
        help="Dataset root containing city folders. Defaults to ./dataset when present, otherwise the parent of this script.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List discovered city folders and modality counts.")
    list_parser.add_argument("--with-buildings", action="store_true", help="Count roof JSON entries.")
    list_parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    list_parser.set_defaults(func=command_list)

    inspect_parser = subparsers.add_parser("inspect", help="Show details for one city folder.")
    inspect_parser.add_argument("city", help="City folder name, prefix, or path.")
    inspect_parser.add_argument("--format", choices=("text", "json"), default="text")
    inspect_parser.set_defaults(func=command_inspect)

    validate_parser = subparsers.add_parser("validate", help="Validate city folder structure.")
    validate_parser.add_argument("city", nargs="?", help="Optional city folder name, prefix, or path.")
    validate_parser.add_argument("--quick", action="store_true", help="Skip tile-set and roof JSON checks.")
    validate_parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    validate_parser.set_defaults(func=command_validate)

    audit_parser = subparsers.add_parser("audit", help="Audit release hygiene and self-contained packaging.")
    audit_parser.add_argument("--format", choices=("table", "csv", "json"), default="table")
    audit_parser.set_defaults(func=command_audit)

    manifest_parser = subparsers.add_parser("manifest", help="Write a file manifest for release audits.")
    manifest_parser.add_argument("--hash", action="store_true", help="Include SHA-256 hashes. This can be slow.")
    manifest_parser.add_argument("--output", type=Path, help="Write CSV manifest to this path.")
    manifest_parser.add_argument("--format", choices=("table", "csv", "json"), default="csv")
    manifest_parser.set_defaults(func=command_manifest)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
