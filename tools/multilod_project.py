#!/usr/bin/env python3
"""Project MultiLOD roof outlines and structure graphs onto image rasters."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ImportError as exc:  # pragma: no cover - exercised by users without deps.
    raise SystemExit(
        "Missing dependency for projection tooling. Install Pillow and numpy. "
        f"Original error: {exc}"
    ) from exc

Image.MAX_IMAGE_PIXELS = None


CITY_DIR_RE = "*_*[0-9]"
OUTLINE_COLOR = (255, 220, 0)
HOLE_COLOR = (0, 220, 255)
STRUCTURE_COLOR = (255, 70, 70)
NODE_COLOR = (255, 255, 255)
LOD05_STRUCTURE_COLOR = (0, 220, 120)
LOD0_FILL = (0, 180, 255, 72)
LOD05_FILL = (42, 157, 143, 46)
LOD1_FILL = (255, 170, 0, 86)
ARTIFICIAL_DUPLICATE_DISTANCE_TOLERANCE_M = 0.10
ARTIFICIAL_DUPLICATE_ANGLE_TOLERANCE_DEG = 3.0
ARTIFICIAL_DUPLICATE_MIN_OVERLAP_M = 0.20
LOD2_PLANE_COLORS = (
    (42, 157, 143, 70),
    (233, 196, 106, 76),
    (244, 162, 97, 76),
    (231, 111, 81, 72),
    (138, 177, 125, 72),
    (69, 123, 157, 70),
)
CITY_CAMERA_FALLBACKS = {
    "bergen": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": -0.080,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "kristiansand": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "rana": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "sandvika": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "stavanger": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "tromso": {
        "pixel_size_mm": 0.004,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
    "trondheim": {
        "pixel_size_mm": 0.0039,
        "ppa_x": 0.0,
        "ppa_y": 0.0,
        "source": "raw_to_map/config.py CAMERA_CONFIGS",
    },
}


@dataclass(frozen=True)
class ProjectedEdge:
    source: int
    target: int
    artificial: bool = False
    duplicate_2d: bool = False


@dataclass(frozen=True)
class ProjectedGeometry:
    outline_rings: list[list[tuple[float, float]]]
    hole_rings: list[list[tuple[float, float]]]
    nodes: list[tuple[float, float]]
    edges: list[ProjectedEdge]


def contains_city_dirs(root: Path) -> bool:
    if not root.is_dir():
        return False
    return any(
        path.is_dir() and (path / "settings.json").is_file()
        for path in root.glob(CITY_DIR_RE)
    )


def dataset_root_from_script() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    nested_dataset_root = repo_root / "dataset"
    if contains_city_dirs(nested_dataset_root):
        return nested_dataset_root
    return repo_root


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def discover_city_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.glob(CITY_DIR_RE) if (path / "settings.json").is_file())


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


def load_building(city_root: Path, building_id: str, relative: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    outline_name = "relative_roof_outline.json" if relative else "roof_outline.json"
    structure_name = "relative_roof_structure.json" if relative else "roof_structure.json"
    outlines = load_json(city_root / outline_name)
    structures = load_json(city_root / structure_name)
    if building_id not in outlines:
        raise SystemExit(f"Building {building_id} not found in {city_root / outline_name}")
    if building_id not in structures:
        raise SystemExit(f"Building {building_id} not found in {city_root / structure_name}")
    return outlines[building_id], structures[building_id]


def city_key(city_root: Path) -> str:
    return city_root.name.split("_", 1)[0].lower()


def aerial_pixel_size_mm(city_root: Path, settings: dict[str, Any], override: float | None) -> float:
    if override is not None:
        return override
    if "pixel_size_mm" in settings:
        return float(settings["pixel_size_mm"])
    if "pixel_size_microns" in settings:
        return float(settings["pixel_size_microns"]) / 1000.0
    fallback = CITY_CAMERA_FALLBACKS.get(city_key(city_root))
    if fallback:
        return float(fallback["pixel_size_mm"])
    raise SystemExit("Aerial projection needs camera pixel size calibration; pass --pixel-size-mm explicitly.")


def principal_point_offsets_mm(city_root: Path, settings: dict[str, Any]) -> tuple[float, float]:
    fallback = CITY_CAMERA_FALLBACKS.get(city_key(city_root), {})
    ppa_x = float(fallback.get("ppa_x", settings.get("ppa_x", 0.0)))
    ppa_y = float(fallback.get("ppa_y", settings.get("ppa_y", 0.0)))
    return ppa_x, ppa_y


def as_xyz(point: list[float], fallback_z: float = 0.0) -> tuple[float, float, float]:
    # Absolute roof outlines store [x, y, ground_z, roof_z]. The camera sees
    # the roof surface, so use roof_z when present.
    z = point[3] if len(point) >= 4 else point[2] if len(point) >= 3 else fallback_z
    return float(point[0]), float(point[1]), float(z)


def edge_attributes(edge: list[Any]) -> dict[str, Any]:
    if len(edge) >= 3 and isinstance(edge[2], dict):
        return edge[2]
    return {}


def is_artificial_edge(edge: list[Any]) -> bool:
    attributes = edge_attributes(edge)
    component_type = attributes.get("component_type")
    return attributes.get("segment_kind") == "artificial" or (
        isinstance(component_type, str) and component_type.startswith("artificial")
    )


def segment_2d(nodes: list[list[float]], edge: list[Any]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if len(edge) < 2:
        return None
    source, target = int(edge[0]), int(edge[1])
    if source < 0 or target < 0 or source >= len(nodes) or target >= len(nodes):
        return None
    return (float(nodes[source][0]), float(nodes[source][1])), (float(nodes[target][0]), float(nodes[target][1]))


def segment_length_2d(segment: tuple[tuple[float, float], tuple[float, float]]) -> float:
    (x1, y1), (x2, y2) = segment
    return math.hypot(x2 - x1, y2 - y1)


def point_line_distance_2d(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    ax, ay = start
    bx, by = end
    dx = bx - ax
    dy = by - ay
    denominator = math.hypot(dx, dy)
    if denominator == 0:
        return math.hypot(px - ax, py - ay)
    return abs(dy * px - dx * py + bx * ay - by * ax) / denominator


def segment_overlap_length_2d(
    candidate: tuple[tuple[float, float], tuple[float, float]],
    reference: tuple[tuple[float, float], tuple[float, float]],
    distance_tolerance_m: float = ARTIFICIAL_DUPLICATE_DISTANCE_TOLERANCE_M,
    angle_tolerance_deg: float = ARTIFICIAL_DUPLICATE_ANGLE_TOLERANCE_DEG,
) -> float:
    start, end = candidate
    ref_start, ref_end = reference
    candidate_length = segment_length_2d(candidate)
    reference_length = segment_length_2d(reference)
    if candidate_length < 1e-9 or reference_length < 1e-9:
        return 0.0

    ux = (end[0] - start[0]) / candidate_length
    uy = (end[1] - start[1]) / candidate_length
    vx = (ref_end[0] - ref_start[0]) / reference_length
    vy = (ref_end[1] - ref_start[1]) / reference_length
    if abs(ux * vx + uy * vy) < math.cos(math.radians(angle_tolerance_deg)):
        return 0.0
    if (
        point_line_distance_2d(ref_start, start, end) > distance_tolerance_m
        or point_line_distance_2d(ref_end, start, end) > distance_tolerance_m
    ):
        return 0.0

    def project(point: tuple[float, float]) -> float:
        return (point[0] - start[0]) * ux + (point[1] - start[1]) * uy

    ref_min, ref_max = sorted((project(ref_start), project(ref_end)))
    return max(0.0, min(candidate_length, ref_max) - max(0.0, ref_min))


def duplicate_artificial_edge_indices_2d(structure: dict[str, Any]) -> set[int]:
    """Artificial edges that collapse onto real/source edges when z is ignored."""
    nodes = structure.get("nodes") or []
    real_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    artificial_segments: list[tuple[int, tuple[tuple[float, float], tuple[float, float]]]] = []

    for index, edge in enumerate(structure.get("edges") or []):
        segment = segment_2d(nodes, edge)
        if segment is None:
            continue
        if is_artificial_edge(edge):
            artificial_segments.append((index, segment))
        else:
            real_segments.append(segment)

    duplicate_indices: set[int] = set()
    if not real_segments:
        return duplicate_indices

    for index, artificial_segment in artificial_segments:
        artificial_length = segment_length_2d(artificial_segment)
        if artificial_length < 1e-9:
            continue
        best_overlap = max(
            segment_overlap_length_2d(artificial_segment, real_segment)
            for real_segment in real_segments
        )
        if best_overlap >= min(ARTIFICIAL_DUPLICATE_MIN_OVERLAP_M, artificial_length * 0.5):
            duplicate_indices.add(index)
    return duplicate_indices


def primary_outline_rings(outline: dict[str, Any]) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    rings = [outline["exterior"]] if outline.get("exterior") else []
    holes = list(outline.get("holes") or [])
    return rings, holes


def aerial_project_point(
    point: tuple[float, float, float],
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> tuple[float, float] | None:
    x, y, z = point
    dx = x - float(image_meta["x"])
    dy = y - float(image_meta["y"])
    dz = z - float(image_meta["z"])
    cam_x = image_meta["e00"] * dx + image_meta["e01"] * dy + image_meta["e02"] * dz
    cam_y = image_meta["e10"] * dx + image_meta["e11"] * dy + image_meta["e12"] * dz
    cam_z = image_meta["e20"] * dx + image_meta["e21"] * dy + image_meta["e22"] * dz
    if cam_z >= -1e-6:
        return None
    focal_px = float(settings["c"]) / pixel_size_mm
    principal_x = float(settings["image_width"]) / 2.0 + ppa_x_mm / pixel_size_mm
    principal_y = float(settings["image_height"]) / 2.0 - ppa_y_mm / pixel_size_mm
    px = float(settings["image_width"]) - (focal_px * cam_x / cam_z + principal_x)
    py = focal_px * cam_y / cam_z + principal_y
    return px, py


def project_rings_aerial(
    rings: Iterable[list[list[float]]],
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> list[list[tuple[float, float]]]:
    projected: list[list[tuple[float, float]]] = []
    for ring in rings:
        out: list[tuple[float, float]] = []
        for point in ring:
            projected_point = aerial_project_point(as_xyz(point), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
            if projected_point is not None:
                out.append(projected_point)
        if len(out) >= 2:
            projected.append(out)
    return projected


def project_structure_aerial(
    structure: dict[str, Any],
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> tuple[list[tuple[float, float]], list[ProjectedEdge]]:
    nodes: list[tuple[float, float]] = []
    node_map: dict[int, int] = {}
    for index, node in enumerate(structure.get("nodes") or []):
        projected = aerial_project_point(as_xyz(node), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
        if projected is None:
            continue
        node_map[index] = len(nodes)
        nodes.append(projected)
    duplicate_indices = duplicate_artificial_edge_indices_2d(structure)
    edges: list[ProjectedEdge] = []
    for index, edge in enumerate(structure.get("edges") or []):
        if len(edge) < 2:
            continue
        source, target = int(edge[0]), int(edge[1])
        if source in node_map and target in node_map:
            edges.append(
                ProjectedEdge(
                    node_map[source],
                    node_map[target],
                    artificial=is_artificial_edge(edge),
                    duplicate_2d=index in duplicate_indices,
                )
            )
    return nodes, edges


def ring_bbox(rings: Iterable[list[tuple[float, float]]]) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for ring in rings:
        for x, y in ring:
            if math.isfinite(x) and math.isfinite(y):
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def bbox_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def inside_fraction(rings: Iterable[list[tuple[float, float]]], width: int, height: int) -> float:
    total = 0
    inside = 0
    for ring in rings:
        for x, y in ring:
            total += 1
            if 0 <= x < width and 0 <= y < height:
                inside += 1
    return inside / total if total else 0.0


def find_aerial_image_path(city_root: Path, image_id: str) -> Path:
    candidates = [
        city_root / "cog" / f"{image_id}.tif",
        city_root / "cog" / f"{image_id}.tiff",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(f"Aerial image not found for id {image_id} in {city_root / 'cog'}")


def choose_best_aerial_image(
    city_root: Path,
    settings: dict[str, Any],
    outline: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> str:
    rings, _ = primary_outline_rings(outline)
    width = int(settings["image_width"])
    height = int(settings["image_height"])
    scored: list[tuple[float, float, float, str]] = []
    for image_id in settings.get("relevant_image_ids") or []:
        if image_id not in settings:
            continue
        if not (city_root / "cog" / f"{image_id}.tif").is_file():
            continue
        projected = project_rings_aerial(rings, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
        bbox = ring_bbox(projected)
        if bbox is None:
            continue
        fraction = inside_fraction(projected, width, height)
        if fraction <= 0:
            continue
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        center_distance = math.hypot(cx - width / 2.0, cy - height / 2.0)
        scored.append((fraction, -center_distance, bbox_area(bbox), image_id))
    if not scored:
        raise RuntimeError("No aerial image contains projected outline vertices for this building")
    return max(scored)[3]


def project_aerial(args: argparse.Namespace) -> Path:
    if args.relative:
        raise SystemExit("Aerial projection needs absolute roof z values; omit --relative for aerial mode.")
    city_root = resolve_city(args.root.resolve(), args.city)
    image_path, image_id, _outline, _structure, geometry, _plane_rings = aerial_projection(
        city_root,
        args.building_id,
        args.image,
        args.pixel_size_mm,
    )
    output = args.output or default_output_path(city_root.name, args.building_id, "aerial", image_id)
    return render_overlay(
        image_path,
        geometry,
        output,
        args.padding,
        args.min_size,
        args.overlay,
        label=f"{city_root.name} {args.building_id} {image_id}",
        structure_edge_mode=args.structure_edge_mode,
    )


def roof_plane_rings(outline: dict[str, Any]) -> list[list[list[float]]]:
    rings: list[list[list[float]]] = []
    for polygon in outline.get("polygons") or []:
        exterior = polygon.get("exterior")
        if exterior:
            rings.append(exterior)
    return rings


def aerial_projection(
    city_root: Path,
    building_id: str,
    image: str,
    pixel_size_override: float | None,
) -> tuple[Path, str, dict[str, Any], dict[str, Any], ProjectedGeometry, list[list[tuple[float, float]]]]:
    settings = load_json(city_root / "settings.json")
    pixel_size_mm = aerial_pixel_size_mm(city_root, settings, pixel_size_override)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_root, settings)
    outline, structure = load_building(city_root, building_id, relative=False)
    image_id = (
        choose_best_aerial_image(city_root, settings, outline, pixel_size_mm, ppa_x_mm, ppa_y_mm)
        if image == "best"
        else image
    )
    if image_id not in settings:
        raise SystemExit(f"Image id {image_id} not found in {city_root / 'settings.json'}")
    image_path = find_aerial_image_path(city_root, image_id)
    outline_raw, hole_raw = primary_outline_rings(outline)
    outline_projected = project_rings_aerial(outline_raw, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    hole_projected = project_rings_aerial(hole_raw, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    nodes, edges = project_structure_aerial(structure, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    geometry = ProjectedGeometry(outline_projected, hole_projected, nodes, edges)
    plane_projected = project_rings_aerial(roof_plane_rings(outline), settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    return image_path, image_id, outline, structure, geometry, plane_projected


def xy_bbox_for_building(outline: dict[str, Any], structure: dict[str, Any]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    outline_raw, hole_raw = primary_outline_rings(outline)
    for ring in outline_raw + hole_raw:
        for point in ring:
            xs.append(float(point[0]))
            ys.append(float(point[1]))
    for node in structure.get("nodes") or []:
        xs.append(float(node[0]))
        ys.append(float(node[1]))
    if not xs:
        raise SystemExit("Building has no XY geometry")
    return min(xs), min(ys), max(xs), max(ys)


def padded_bbox(bbox: tuple[float, float, float, float], padding: float) -> tuple[float, float, float, float]:
    return bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding


def pointcloud_folder(city_root: Path, product: str) -> Path:
    if product == "surfaceclass":
        matches = sorted(city_root.glob("dsm_*_surfaceclass"))
        if matches:
            return matches[0]
        raise SystemExit(f"No dsm_<N>_surfaceclass folder found in {city_root}")
    if product == "dtm":
        folder = city_root / "dtm_ground_interpolated"
        if folder.is_dir():
            return folder
        raise SystemExit(f"No dtm_ground_interpolated folder found in {city_root}")
    raise SystemExit(f"Unsupported point-cloud product: {product}")


def pointcloud_paths(city_root: Path, product: str) -> list[Path]:
    return sorted(pointcloud_folder(city_root, product).glob("*.copc.laz"))


def header_xy_bbox(path: Path) -> tuple[float, float, float, float]:
    try:
        import laspy
    except ImportError as exc:  # pragma: no cover - exercised by users without deps.
        raise SystemExit("Point-cloud projection needs laspy with COPC support.") from exc

    with laspy.open(path) as reader:
        header = reader.header
        return float(header.mins[0]), float(header.mins[1]), float(header.maxs[0]), float(header.maxs[1])


def bbox_intersects(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> bool:
    return not (left[2] < right[0] or left[0] > right[2] or left[3] < right[1] or left[1] > right[3])


def intersecting_pointcloud_paths(city_root: Path, bbox: tuple[float, float, float, float], product: str) -> list[Path]:
    folder = pointcloud_folder(city_root, product)
    paths = sorted(folder.glob("*.copc.laz"))
    if not paths:
        raise SystemExit(f"No COPC LAZ files found in {folder}")
    matches = [path for path in paths if bbox_intersects(header_xy_bbox(path), bbox)]
    if not matches:
        raise SystemExit(f"No {product} point-cloud tile intersects the building crop")
    return matches


def rgb_channels(points: Any, z: np.ndarray) -> np.ndarray:
    if all(hasattr(points, channel) for channel in ("red", "green", "blue")):
        red = np.asarray(points.red)
        green = np.asarray(points.green)
        blue = np.asarray(points.blue)
        scale = 256.0 if max(float(red.max()), float(green.max()), float(blue.max())) > 255.0 else 1.0
        return np.stack([red / scale, green / scale, blue / scale], axis=1).clip(0, 255).astype(np.uint8)
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return np.zeros((len(z), 3), dtype=np.uint8)
    low, high = np.nanpercentile(finite, [2, 98])
    if high <= low:
        high = low + 1.0
    grey = (np.clip((z - low) / (high - low), 0, 1) * 255.0).astype(np.uint8)
    return np.stack([grey, grey, grey], axis=1)


def read_pointcloud_crop(
    paths: list[Path],
    bbox: tuple[float, float, float, float],
    query_resolution: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from laspy.copc import Bounds, CopcReader
    except ImportError as exc:  # pragma: no cover - exercised by users without laspy.
        raise SystemExit("Point-cloud projection needs laspy with COPC support.") from exc

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    bounds = Bounds(mins=[bbox[0], bbox[1]], maxs=[bbox[2], bbox[3]])
    for path in paths:
        with CopcReader.open(path) as reader:
            points = reader.query(bounds, resolution=query_resolution)
        if len(points) == 0:
            continue
        x = np.asarray(points.x)
        y = np.asarray(points.y)
        z = np.asarray(points.z)
        mask = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
        if not np.any(mask):
            continue
        xs.append(x[mask])
        ys.append(y[mask])
        zs.append(z[mask])
        colors.append(rgb_channels(points, z)[mask])
    if not xs:
        raise SystemExit("No point-cloud points found inside the building crop")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(colors)


def pointcloud_geometry(
    outline: dict[str, Any],
    structure: dict[str, Any],
    bbox: tuple[float, float, float, float],
    resolution: float,
) -> ProjectedGeometry:
    min_x, _, _, max_y = bbox

    def to_pixel(point: Iterable[float]) -> tuple[float, float]:
        values = list(point)
        return (float(values[0]) - min_x) / resolution, (max_y - float(values[1])) / resolution

    outline_raw, hole_raw = primary_outline_rings(outline)
    outline_projected = [[to_pixel(point) for point in ring] for ring in outline_raw]
    hole_projected = [[to_pixel(point) for point in ring] for ring in hole_raw]
    nodes = [to_pixel(node) for node in structure.get("nodes") or []]
    duplicate_indices = duplicate_artificial_edge_indices_2d(structure)
    edges = [
        ProjectedEdge(
            int(edge[0]),
            int(edge[1]),
            artificial=is_artificial_edge(edge),
            duplicate_2d=index in duplicate_indices,
        )
        for index, edge in enumerate(structure.get("edges") or [])
        if len(edge) >= 2
    ]
    return ProjectedGeometry(outline_projected, hole_projected, nodes, edges)


def render_pointcloud_image(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    color: np.ndarray,
    bbox: tuple[float, float, float, float],
    resolution: float,
) -> Image.Image:
    min_x, min_y, max_x, max_y = bbox
    width = max(1, int(math.ceil((max_x - min_x) / resolution)) + 1)
    height = max(1, int(math.ceil((max_y - min_y) / resolution)) + 1)
    col = ((x - min_x) / resolution).astype(np.int64)
    row = ((max_y - y) / resolution).astype(np.int64)
    valid = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    col = col[valid]
    row = row[valid]
    z = z[valid]
    color = color[valid]
    image = np.full((height, width, 3), 20, dtype=np.uint8)
    order = np.argsort(z)
    image[row[order], col[order]] = color[order]
    return Image.fromarray(image, mode="RGB")


def rasterize_height_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bbox: tuple[float, float, float, float],
    resolution: float,
    reducer: str,
) -> np.ndarray:
    min_x, min_y, max_x, max_y = bbox
    width = max(1, int(math.ceil((max_x - min_x) / resolution)) + 1)
    height = max(1, int(math.ceil((max_y - min_y) / resolution)) + 1)
    col = ((x - min_x) / resolution).astype(np.int64)
    row = ((max_y - y) / resolution).astype(np.int64)
    valid = (col >= 0) & (col < width) & (row >= 0) & (row < height) & np.isfinite(z)
    col = col[valid]
    row = row[valid]
    z = z[valid]
    if z.size == 0:
        return np.full((height, width), np.nan, dtype=np.float32)
    if reducer == "min":
        grid = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(grid, (row, col), z)
        grid[np.isinf(grid)] = np.nan
    elif reducer == "mean":
        grid = np.full((height, width), np.nan, dtype=np.float32)
        sums = np.zeros((height, width), dtype=np.float64)
        counts = np.zeros((height, width), dtype=np.int32)
        np.add.at(sums, (row, col), z)
        np.add.at(counts, (row, col), 1)
        mask = counts > 0
        grid[mask] = (sums[mask] / counts[mask]).astype(np.float32)
    else:
        grid = np.full((height, width), -np.inf, dtype=np.float32)
        np.maximum.at(grid, (row, col), z)
        grid[np.isneginf(grid)] = np.nan
    return grid


def color_ramp(values: np.ndarray) -> np.ndarray:
    stops = np.array(
        [
            [36, 74, 132],
            [42, 157, 143],
            [233, 196, 106],
            [231, 111, 81],
        ],
        dtype=np.float32,
    )
    scaled = np.clip(values, 0.0, 1.0) * (len(stops) - 1)
    low = np.floor(scaled).astype(np.int32)
    high = np.clip(low + 1, 0, len(stops) - 1)
    alpha = (scaled - low)[..., None]
    return (stops[low] * (1.0 - alpha) + stops[high] * alpha).astype(np.uint8)


def height_grid_to_image(grid: np.ndarray, label: str, unit: str = "m") -> Image.Image:
    finite = grid[np.isfinite(grid)]
    image = np.full((*grid.shape, 3), 22, dtype=np.uint8)
    if finite.size:
        low, high = np.nanpercentile(finite, [2, 98])
        if high <= low:
            high = low + 1.0
        scaled = (grid - low) / (high - low)
        mask = np.isfinite(grid)
        image[mask] = color_ramp(scaled[mask])
        subtitle = f"{low:.2f}-{high:.2f} {unit}"
    else:
        subtitle = "no points"
    out = Image.fromarray(image, mode="RGB").convert("RGBA")
    draw_lod_label(out, label, subtitle)
    return out


def read_elevation_grid(
    city_root: Path,
    bbox: tuple[float, float, float, float],
    product: str,
    resolution: float,
    query_resolution: float,
    reducer: str,
) -> np.ndarray:
    paths = intersecting_pointcloud_paths(city_root, bbox, product)
    x, y, z, _color = read_pointcloud_crop(paths, bbox, query_resolution)
    return rasterize_height_grid(x, y, z, bbox, resolution, reducer)


def optional_elevation_grid(
    city_root: Path,
    bbox: tuple[float, float, float, float],
    product: str,
    resolution: float,
    query_resolution: float,
    reducer: str,
) -> np.ndarray | None:
    try:
        return read_elevation_grid(city_root, bbox, product, resolution, query_resolution, reducer)
    except SystemExit:
        return None


def resize_panel(image: Image.Image, max_panel_size: int) -> Image.Image:
    if max_panel_size <= 0:
        return image
    largest = max(image.size)
    if largest <= max_panel_size:
        return image
    scale = max_panel_size / largest
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize(new_size, resampling)


def render_elevation_panels(
    city_root: Path,
    outline: dict[str, Any],
    structure: dict[str, Any],
    padding_m: float,
    resolution: float,
    query_resolution: float,
    max_panel_size: int,
) -> list[Image.Image]:
    bbox = padded_bbox(xy_bbox_for_building(outline, structure), padding_m)
    dsm = read_elevation_grid(city_root, bbox, "surfaceclass", resolution, query_resolution, "max")
    geometry = pointcloud_geometry(outline, structure, bbox, resolution)
    panels = [height_grid_to_image(dsm, "DSM surface", "m")]
    dtm = optional_elevation_grid(city_root, bbox, "dtm", resolution, query_resolution, "mean")
    if dtm is not None:
        ndsm = dsm - dtm
        ndsm[~(np.isfinite(dsm) & np.isfinite(dtm))] = np.nan
        panels.extend(
            [
                height_grid_to_image(dtm, "DTM terrain", "m"),
                height_grid_to_image(ndsm, "nDSM height", "m"),
            ]
        )
    for panel in panels:
        draw_geometry(panel, geometry, "both", None)
    return [resize_panel(panel.convert("RGB"), max_panel_size) for panel in panels]


def render_pointcloud(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    if args.relative:
        raise SystemExit("Point-cloud projection uses absolute roof files; omit --relative.")
    outline, structure = load_building(city_root, args.building_id, relative=False)
    bbox = padded_bbox(xy_bbox_for_building(outline, structure), args.padding_m)
    paths = intersecting_pointcloud_paths(city_root, bbox, args.product)
    x, y, z, color = read_pointcloud_crop(paths, bbox, args.query_resolution)
    image = render_pointcloud_image(x, y, z, color, bbox, args.resolution)
    geometry = pointcloud_geometry(outline, structure, bbox, args.resolution)
    output = args.output or default_output_path(city_root.name, args.building_id, "pointcloud", args.product)
    draw_geometry(
        image,
        geometry,
        args.overlay,
        f"{city_root.name} {args.building_id} {args.product}",
        structure_edge_mode=args.structure_edge_mode,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(output)
    return output


def default_output_path(city: str, building_id: str, mode: str, image_id: str) -> Path:
    safe_image_id = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in image_id)
    return Path(tempfile.gettempdir()) / f"multilod_{city}_{building_id}_{mode}_{safe_image_id}.png"


def combined_bbox(geometry: ProjectedGeometry, overlay: str) -> tuple[float, float, float, float] | None:
    rings: list[list[tuple[float, float]]] = []
    if overlay in {"outline", "both"}:
        rings.extend(geometry.outline_rings)
        rings.extend(geometry.hole_rings)
    if overlay in {"structure", "both"} and geometry.nodes:
        rings.append(geometry.nodes)
    return ring_bbox(rings)


def crop_bounds(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    padding: int,
    min_size: int,
) -> tuple[int, int, int, int]:
    left_f = bbox[0] - padding
    top_f = bbox[1] - padding
    right_f = bbox[2] + padding
    bottom_f = bbox[3] + padding
    if min_size > 0:
        box_width = right_f - left_f
        box_height = bottom_f - top_f
        if box_width < min_size:
            delta = (min_size - box_width) / 2.0
            left_f -= delta
            right_f += delta
        if box_height < min_size:
            delta = (min_size - box_height) / 2.0
            top_f -= delta
            bottom_f += delta
    left = max(0, int(math.floor(left_f)))
    top = max(0, int(math.floor(top_f)))
    right = min(width, int(math.ceil(right_f)))
    bottom = min(height, int(math.ceil(bottom_f)))
    if right <= left or bottom <= top:
        raise SystemExit("Projected building falls outside the raster extent")
    return left, top, right, bottom


def translated_geometry(geometry: ProjectedGeometry, left: int, top: int) -> ProjectedGeometry:
    def translate_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x - left, y - top) for x, y in ring]

    return ProjectedGeometry(
        [translate_ring(ring) for ring in geometry.outline_rings],
        [translate_ring(ring) for ring in geometry.hole_rings],
        [(x - left, y - top) for x, y in geometry.nodes],
        geometry.edges,
    )


def scale_geometry(geometry: ProjectedGeometry, scale: float) -> ProjectedGeometry:
    if scale == 1.0:
        return geometry

    def scale_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * scale, y * scale) for x, y in ring]

    return ProjectedGeometry(
        [scale_ring(ring) for ring in geometry.outline_rings],
        [scale_ring(ring) for ring in geometry.hole_rings],
        [(x * scale, y * scale) for x, y in geometry.nodes],
        geometry.edges,
    )


def translated_rings(rings: list[list[tuple[float, float]]], left: int, top: int) -> list[list[tuple[float, float]]]:
    return [[(x - left, y - top) for x, y in ring] for ring in rings]


def scale_rings(rings: list[list[tuple[float, float]]], scale: float) -> list[list[tuple[float, float]]]:
    if scale == 1.0:
        return rings
    return [[(x * scale, y * scale) for x, y in ring] for ring in rings]


def resize_lod_inputs(
    image: Image.Image,
    geometry: ProjectedGeometry,
    plane_rings: list[list[tuple[float, float]]],
    max_panel_size: int,
) -> tuple[Image.Image, ProjectedGeometry, list[list[tuple[float, float]]]]:
    if max_panel_size <= 0:
        return image, geometry, plane_rings
    largest = max(image.size)
    if largest <= max_panel_size:
        return image, geometry, plane_rings
    scale = max_panel_size / largest
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize(new_size, resampling), scale_geometry(geometry, scale), scale_rings(plane_rings, scale)


def flat_roof_value(outline: dict[str, Any]) -> float | None:
    max_z = outline.get("max_z")
    if max_z is not None:
        return float(max_z)
    values: list[float] = []
    for ring in roof_plane_rings(outline):
        for point in ring:
            if len(point) >= 4:
                values.append(float(point[3]))
            elif len(point) >= 3:
                values.append(float(point[2]))
    return max(values) if values else None


def load_relative_outline(city_root: Path, building_id: str) -> dict[str, Any] | None:
    path = city_root / "relative_roof_outline.json"
    if not path.is_file():
        return None
    relative_outlines = load_json(path)
    value = relative_outlines.get(building_id)
    return value if isinstance(value, dict) else None


def lod1_subtitle(city_root: Path, building_id: str, absolute_outline: dict[str, Any]) -> str:
    relative_outline = load_relative_outline(city_root, building_id)
    if relative_outline is not None:
        roof_height = flat_roof_value(relative_outline)
        if roof_height is not None:
            return f"single roof height {roof_height:.2f} m above ground ref"

    absolute_elevation = flat_roof_value(absolute_outline)
    if absolute_elevation is not None:
        return f"single roof elevation {absolute_elevation:.2f} m"
    return "single flat roof value"


def draw_filled_rings(
    image: Image.Image,
    rings: list[list[tuple[float, float]]],
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int],
) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    line_width = max(2, round(min(image.size) / 170))
    for ring in rings:
        if len(ring) >= 3:
            overlay_draw.polygon(ring, fill=fill)
            overlay_draw.line(ring + [ring[0]], fill=outline + (255,), width=line_width, joint="curve")
    image.alpha_composite(overlay)


def draw_lod_label(image: Image.Image, title: str, subtitle: str | None = None) -> None:
    draw = ImageDraw.Draw(image)
    lines = [title] + ([subtitle] if subtitle else [])
    width = min(image.width - 1, max(220, max(len(line) for line in lines) * 8 + 22))
    height = 28 + 18 * (len(lines) - 1)
    draw.rectangle((8, 8, width, 12 + height), fill=(0, 0, 0, 210))
    draw.text((14, 13), title, fill=(255, 255, 255))
    if subtitle:
        draw.text((14, 31), subtitle, fill=(220, 220, 220))


def draw_lod0_panel(image: Image.Image, geometry: ProjectedGeometry) -> None:
    draw_filled_rings(image, geometry.outline_rings, LOD0_FILL, OUTLINE_COLOR)
    draw_geometry(image, geometry, "outline", None)
    draw_lod_label(image, "LOD0 footprint", "binary roof outline")


def draw_lod05_panel(
    image: Image.Image,
    geometry: ProjectedGeometry,
    plane_rings: list[list[tuple[float, float]]],
) -> None:
    rings = plane_rings or geometry.outline_rings
    for ring in rings:
        draw_filled_rings(image, [ring], LOD05_FILL, LOD05_STRUCTURE_COLOR)
    draw_geometry(
        image,
        geometry,
        "structure",
        None,
        structure_edge_mode="nonduplicate-2d",
        structure_color=LOD05_STRUCTURE_COLOR,
    )
    draw_lod_label(image, "LOD0.5 roof graph", "2D; duplicate artificial hidden")


def draw_lod1_panel(image: Image.Image, geometry: ProjectedGeometry, subtitle: str) -> None:
    draw_filled_rings(image, geometry.outline_rings, LOD1_FILL, (255, 170, 0))
    draw_geometry(image, geometry, "outline", None)
    draw_lod_label(image, "LOD1 flat roof", subtitle)


def draw_lod2_panel(
    image: Image.Image,
    geometry: ProjectedGeometry,
    plane_rings: list[list[tuple[float, float]]],
) -> None:
    rings = plane_rings or geometry.outline_rings
    for index, ring in enumerate(rings):
        color = LOD2_PLANE_COLORS[index % len(LOD2_PLANE_COLORS)]
        draw_filled_rings(image, [ring], color, (244, 162, 97))
    draw_geometry(image, geometry, "both", None, structure_edge_mode="all")
    draw_lod_label(image, "LOD2 roof structure", "full 3D graph")


def render_aerial_lod(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    image_path, image_id, outline, _structure, geometry, plane_rings = aerial_projection(
        city_root,
        args.building_id,
        args.image,
        args.pixel_size_mm,
    )
    bbox = combined_bbox(geometry, "both")
    if bbox is None:
        raise SystemExit("No projected geometry available for LOD visualization")
    with Image.open(image_path) as source:
        left, top, right, bottom = crop_bounds(bbox, source.width, source.height, args.padding, args.min_size)
        base = source.crop((left, top, right, bottom)).convert("RGBA")
    translated = translated_geometry(geometry, left, top)
    translated_planes = translated_rings(plane_rings, left, top)
    base, translated, translated_planes = resize_lod_inputs(base, translated, translated_planes, args.max_panel_size)

    panels = [base.copy(), base.copy(), base.copy(), base.copy()]
    draw_lod0_panel(panels[0], translated)
    draw_lod05_panel(panels[1], translated, translated_planes)
    draw_lod1_panel(panels[2], translated, lod1_subtitle(city_root, args.building_id, outline))
    draw_lod2_panel(panels[3], translated, translated_planes)
    if args.include_elevation:
        panels.extend(
            render_elevation_panels(
                city_root,
                outline,
                _structure,
                args.elevation_padding_m,
                args.elevation_resolution,
                args.query_resolution,
                args.max_panel_size,
            )
        )

    panel_width = max(panel.width for panel in panels)
    panel_height = max(panel.height for panel in panels)
    normalized_panels: list[Image.Image] = []
    for panel in panels:
        if panel.size == (panel_width, panel_height):
            normalized_panels.append(panel.convert("RGB"))
            continue
        canvas_panel = Image.new("RGB", (panel_width, panel_height), (245, 245, 245))
        canvas_panel.paste(panel.convert("RGB"), ((panel_width - panel.width) // 2, (panel_height - panel.height) // 2))
        normalized_panels.append(canvas_panel)

    gutter = 12
    width = panel_width * len(normalized_panels) + gutter * (len(normalized_panels) - 1)
    height = panel_height
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    for index, panel in enumerate(normalized_panels):
        canvas.paste(panel, (index * (panel_width + gutter), 0))
    output = args.output or default_output_path(city_root.name, args.building_id, "aerial_lod", image_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(output)
    return output


def render_elevation(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    outline, structure = load_building(city_root, args.building_id, relative=False)
    panels = render_elevation_panels(
        city_root,
        outline,
        structure,
        args.padding_m,
        args.resolution,
        args.query_resolution,
        args.max_panel_size,
    )
    gutter = 12
    width = panels[0].width * len(panels) + gutter * (len(panels) - 1)
    height = panels[0].height
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index * (panels[0].width + gutter), 0))
    output = args.output or default_output_path(city_root.name, args.building_id, "elevation", "surfaceclass")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(output)
    return output


def edge_visible(edge: ProjectedEdge, structure_edge_mode: str) -> bool:
    if structure_edge_mode == "all":
        return True
    if structure_edge_mode == "real":
        return not edge.artificial
    if structure_edge_mode == "artificial":
        return edge.artificial
    if structure_edge_mode == "nonduplicate-2d":
        return not (edge.artificial and edge.duplicate_2d)
    raise ValueError(f"Unknown structure_edge_mode: {structure_edge_mode}")


def draw_geometry(
    image: Image.Image,
    geometry: ProjectedGeometry,
    overlay: str,
    label: str | None,
    structure_edge_mode: str = "all",
    structure_color: tuple[int, int, int] = STRUCTURE_COLOR,
) -> None:
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 180))
    if overlay in {"outline", "both"}:
        for ring in geometry.outline_rings:
            if len(ring) >= 2:
                draw.line(ring + [ring[0]], fill=OUTLINE_COLOR, width=line_width, joint="curve")
        for ring in geometry.hole_rings:
            if len(ring) >= 2:
                draw.line(ring + [ring[0]], fill=HOLE_COLOR, width=max(1, line_width - 1))
    if overlay in {"structure", "both"}:
        visible_node_indices: set[int] = set()
        for edge in geometry.edges:
            if not edge_visible(edge, structure_edge_mode):
                continue
            source, target = edge.source, edge.target
            if source < len(geometry.nodes) and target < len(geometry.nodes):
                draw.line([geometry.nodes[source], geometry.nodes[target]], fill=structure_color, width=line_width)
                visible_node_indices.add(source)
                visible_node_indices.add(target)
        radius = max(2, line_width)
        for index in sorted(visible_node_indices):
            x, y = geometry.nodes[index]
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=NODE_COLOR)
    if label:
        draw.rectangle((8, 8, min(image.width - 1, 18 + len(label) * 7), 30), fill=(0, 0, 0))
        draw.text((12, 12), label, fill=(255, 255, 255))


def render_overlay(
    image_path: Path,
    geometry: ProjectedGeometry,
    output: Path,
    padding: int,
    min_size: int,
    overlay: str,
    label: str | None = None,
    structure_edge_mode: str = "all",
) -> Path:
    with Image.open(image_path) as source:
        bbox = combined_bbox(geometry, overlay)
        if bbox is None:
            raise SystemExit("No projected geometry available for the requested overlay")
        left, top, right, bottom = crop_bounds(bbox, source.width, source.height, padding, min_size)
        cropped = source.crop((left, top, right, bottom)).convert("RGB")
    draw_geometry(
        cropped,
        translated_geometry(geometry, left, top),
        overlay,
        label,
        structure_edge_mode=structure_edge_mode,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(output)
    print(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project MultiLOD building outlines/structures onto imagery.")
    parser.add_argument(
        "--root",
        type=Path,
        default=dataset_root_from_script(),
        help="Dataset root containing city folders. Defaults to ./dataset when present, otherwise the parent of this script.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    aerial = subparsers.add_parser("aerial", help="Overlay a building on an aerial COG using settings.json cameras.")
    aerial.add_argument("city", help="City folder name, prefix, or path.")
    aerial.add_argument("building_id", help="Building id from roof_outline.json.")
    aerial.add_argument("--image", default="best", help="Aerial image id, or 'best' to select a visible image.")
    aerial.add_argument(
        "--pixel-size-mm",
        type=float,
        default=None,
        help="Override settings.json pixel_size_mm for aerial camera projection.",
    )
    aerial.add_argument("--overlay", choices=("outline", "structure", "both"), default="both")
    aerial.add_argument(
        "--structure-edge-mode",
        choices=("all", "real", "artificial", "nonduplicate-2d"),
        default="all",
        help="Structure edges to draw. nonduplicate-2d hides artificial edges that overlap real edges after dropping z.",
    )
    aerial.add_argument("--padding", type=int, default=160)
    aerial.add_argument("--min-size", type=int, default=0, help="Minimum output crop width/height in pixels.")
    aerial.add_argument("--output", type=Path)
    aerial.add_argument("--relative", action="store_true", help="Not supported for aerial projection.")
    aerial.set_defaults(func=project_aerial)

    aerial_lod = subparsers.add_parser(
        "aerial-lod",
        aliases=("lod",),
        help="Render LOD0/LOD0.5/LOD1/LOD2 side by side on an aerial COG crop.",
    )
    aerial_lod.add_argument("city", help="City folder name, prefix, or path.")
    aerial_lod.add_argument("building_id", help="Building id from roof_outline.json.")
    aerial_lod.add_argument("--image", default="best", help="Aerial image id, or 'best' to select a visible image.")
    aerial_lod.add_argument(
        "--pixel-size-mm",
        type=float,
        default=None,
        help="Override settings.json pixel_size_mm for aerial camera projection.",
    )
    aerial_lod.add_argument("--padding", type=int, default=180)
    aerial_lod.add_argument("--min-size", type=int, default=420, help="Minimum output crop width/height in pixels.")
    aerial_lod.add_argument(
        "--max-panel-size",
        type=int,
        default=1400,
        help="Resize each LOD panel so its largest side is at most this many pixels; use 0 to disable.",
    )
    aerial_lod.add_argument(
        "--include-elevation",
        action="store_true",
        help="Append available point-cloud height-map panels; DTM/nDSM are added only when optional DTM tiles exist.",
    )
    aerial_lod.add_argument(
        "--elevation-padding-m",
        type=float,
        default=25.0,
        help="Metric crop padding for appended elevation panels.",
    )
    aerial_lod.add_argument(
        "--elevation-resolution",
        type=float,
        default=0.5,
        help="Meters per pixel for appended elevation panels.",
    )
    aerial_lod.add_argument(
        "--query-resolution",
        type=float,
        default=0.75,
        help="COPC query resolution for appended elevation panels.",
    )
    aerial_lod.add_argument("--output", type=Path)
    aerial_lod.set_defaults(func=render_aerial_lod)

    elevation = subparsers.add_parser(
        "elevation",
        help="Render available point-cloud height-map panels for a building crop.",
    )
    elevation.add_argument("city", help="City folder name, prefix, or path.")
    elevation.add_argument("building_id", help="Building id from roof_outline.json.")
    elevation.add_argument("--padding-m", type=float, default=25.0, help="Crop padding in source CRS meters.")
    elevation.add_argument("--resolution", type=float, default=0.5, help="Output meters per pixel.")
    elevation.add_argument(
        "--query-resolution",
        type=float,
        default=0.75,
        help="COPC query resolution in source CRS meters.",
    )
    elevation.add_argument(
        "--max-panel-size",
        type=int,
        default=1400,
        help="Resize each panel so its largest side is at most this many pixels; use 0 to disable.",
    )
    elevation.add_argument("--output", type=Path)
    elevation.set_defaults(func=render_elevation)

    pointcloud = subparsers.add_parser(
        "pointcloud",
        aliases=("pc",),
        help="Overlay a building on a top-down crop of a released COPC LAZ product.",
    )
    pointcloud.add_argument("city", help="City folder name, prefix, or path.")
    pointcloud.add_argument("building_id", help="Building id from roof_outline.json.")
    pointcloud.add_argument("--overlay", choices=("outline", "structure", "both"), default="both")
    pointcloud.add_argument(
        "--structure-edge-mode",
        choices=("all", "real", "artificial", "nonduplicate-2d"),
        default="all",
        help="Structure edges to draw. nonduplicate-2d hides artificial edges that overlap real edges after dropping z.",
    )
    pointcloud.add_argument(
        "--product",
        choices=("surfaceclass", "dtm"),
        default="surfaceclass",
        help="Point-cloud product to render; dtm is only available for legacy/local folders.",
    )
    pointcloud.add_argument("--padding-m", type=float, default=20.0, help="Crop padding in source CRS meters.")
    pointcloud.add_argument("--resolution", type=float, default=0.25, help="Output meters per pixel.")
    pointcloud.add_argument(
        "--query-resolution",
        type=float,
        default=0.35,
        help="COPC query resolution in source CRS meters.",
    )
    pointcloud.add_argument("--output", type=Path)
    pointcloud.add_argument("--relative", action="store_true", help="Not supported for point-cloud projection.")
    pointcloud.set_defaults(func=render_pointcloud)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
