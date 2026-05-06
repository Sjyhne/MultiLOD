#!/usr/bin/env python3
"""Small read-only helpers for the MultiLOD dataset folder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
    image_matched_copc_laz: int
    classified_dir: str | None
    classified_copc_laz: int
    surfaceclass_dir: str | None
    surfaceclass_copc_laz: int
    dtm_ground_interpolated_copc_laz: int
    s2_exports_tif: int
    roof_outline_buildings: int | None = None
    roof_structure_buildings: int | None = None


@dataclass
class AuditIssue:
    severity: str
    area: str
    path: str
    issue: str


def dataset_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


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
    classified_dir = find_first_dir(city_root, DSM_CLASSIFIED_RE)
    surfaceclass_dir = find_first_dir(city_root, DSM_SURFACE_RE)
    dtm_dir = city_root / "dtm_ground_interpolated"
    image_pc_dir = city_root / "image_matched_point_cloud"
    s2_exports_dir = city_root / "s2_exports" / "exports"

    issues = validate_city(city_root, check_tiles=False)
    outline_count = None
    structure_count = None
    if include_buildings:
        outline_count = count_json_object_keys(city_root / "roof_outline.json")
        structure_count = count_json_object_keys(city_root / "roof_structure.json")

    return CitySummary(
        city=city_root.name,
        path=str(city_root),
        status=status_from_issues(issues),
        settings_crs=city_settings_crs(city_root),
        aoi_crs=city_aoi_crs(city_root),
        cog_tif=count_files(city_root / "cog", (".tif", ".tiff")),
        image_matched_copc_laz=count_files(image_pc_dir, (".copc.laz",)),
        classified_dir=classified_dir.name if classified_dir else None,
        classified_copc_laz=count_files(classified_dir, (".copc.laz",)) if classified_dir else 0,
        surfaceclass_dir=surfaceclass_dir.name if surfaceclass_dir else None,
        surfaceclass_copc_laz=count_files(surfaceclass_dir, (".copc.laz",)) if surfaceclass_dir else 0,
        dtm_ground_interpolated_copc_laz=count_files(dtm_dir, (".copc.laz",)),
        s2_exports_tif=count_files(s2_exports_dir, (".tif", ".tiff")),
        roof_outline_buildings=outline_count,
        roof_structure_buildings=structure_count,
    )


def validate_city(city_root: Path, check_tiles: bool = True) -> list[str]:
    issues: list[str] = []
    for name in CITY_REQUIRED_FILES:
        if not (city_root / name).is_file():
            issues.append(f"missing file: {name}")
    for name in CITY_REQUIRED_DIRS:
        if not (city_root / name).is_dir():
            issues.append(f"missing directory: {name}/")

    classified_dir = find_first_dir(city_root, DSM_CLASSIFIED_RE)
    surfaceclass_dir = find_first_dir(city_root, DSM_SURFACE_RE)
    dtm_dir = city_root / "dtm_ground_interpolated"

    if classified_dir is None:
        issues.append("missing directory: dsm_<N>_classified/")
    if surfaceclass_dir is None:
        issues.append("missing directory: dsm_<N>_surfaceclass/")
    if not dtm_dir.is_dir():
        issues.append("missing directory: dtm_ground_interpolated/")

    if not check_tiles or classified_dir is None or surfaceclass_dir is None or not dtm_dir.is_dir():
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

    classified_tiles = laz_tile_ids(classified_dir)
    surface_tiles = laz_tile_ids(surfaceclass_dir)
    dtm_tiles = laz_tile_ids(dtm_dir, trailing_tags=("_ground",))

    if classified_tiles != surface_tiles:
        issues.append(
            "tile mismatch: classified vs surfaceclass "
            f"(classified_only={len(classified_tiles - surface_tiles)}, "
            f"surfaceclass_only={len(surface_tiles - classified_tiles)})"
        )
    if classified_tiles != dtm_tiles:
        issues.append(
            "tile mismatch: classified vs dtm_ground_interpolated "
            f"(classified_only={len(classified_tiles - dtm_tiles)}, "
            f"dtm_only={len(dtm_tiles - classified_tiles)})"
        )

    outline_count = count_json_object_keys(city_root / "roof_outline.json")
    structure_count = count_json_object_keys(city_root / "roof_structure.json")
    if outline_count != structure_count:
        issues.append(f"building mismatch: roof_outline={outline_count}, roof_structure={structure_count}")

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
        writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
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
        "image_matched_copc_laz",
        "classified_copc_laz",
        "surfaceclass_copc_laz",
        "dtm_ground_interpolated_copc_laz",
        "s2_exports_tif",
    ]
    if args.with_buildings:
        fields.extend(["roof_outline_buildings", "roof_structure_buildings"])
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
    for city in discover_city_dirs(root):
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
        if name == "image_matched_point_cloud":
            return "image_matched_point_cloud"
        if name.startswith("dsm_") and name.endswith("_classified"):
            return "classified_point_cloud"
        if name.startswith("dsm_") and name.endswith("_surfaceclass"):
            return "surfaceclass_point_cloud"
        if name == "dtm_ground_interpolated":
            return "dtm_ground_interpolated"
        if name == "s2_exports":
            return "sentinel_2"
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
        help="Dataset root containing city folders. Defaults to the parent of this script.",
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
