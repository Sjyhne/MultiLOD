#!/usr/bin/env python3
"""Project MultiLOD roof outlines and structure graphs onto image rasters."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
    import rasterio
    from PIL import Image, ImageDraw
    from pyproj import Transformer
except ImportError as exc:  # pragma: no cover - exercised by users without deps.
    raise SystemExit(
        "Missing dependency for projection tooling. Install Pillow, rasterio, "
        f"numpy, and pyproj. Original error: {exc}"
    ) from exc

Image.MAX_IMAGE_PIXELS = None


CITY_DIR_RE = "*_*[0-9]"
OUTLINE_COLOR = (255, 220, 0)
HOLE_COLOR = (0, 220, 255)
STRUCTURE_COLOR = (255, 70, 70)
NODE_COLOR = (255, 255, 255)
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
class ProjectedGeometry:
    outline_rings: list[list[tuple[float, float]]]
    hole_rings: list[list[tuple[float, float]]]
    nodes: list[tuple[float, float]]
    edges: list[tuple[int, int]]


def dataset_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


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


def normalize_crs_name(value: str | None) -> str | None:
    if not value:
        return None
    if "EPSG::" in value:
        return "EPSG:" + value.rsplit("::", 1)[1]
    if value.upper().startswith("EPSG:"):
        return value.upper()
    return value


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


def load_buildings(city_root: Path, relative: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    outline_name = "relative_roof_outline.json" if relative else "roof_outline.json"
    structure_name = "relative_roof_structure.json" if relative else "roof_structure.json"
    outlines = load_json(city_root / outline_name)
    structures = load_json(city_root / structure_name)
    return outlines, structures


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


def outline_rings(outline: dict[str, Any]) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    rings: list[list[list[float]]] = []
    holes: list[list[list[float]]] = []
    polygons = outline.get("polygons")
    if isinstance(polygons, list) and polygons:
        for polygon in polygons:
            if polygon.get("exterior"):
                rings.append(polygon["exterior"])
            for hole in polygon.get("holes") or []:
                holes.append(hole)
    elif outline.get("exterior"):
        rings.append(outline["exterior"])
        for hole in outline.get("holes") or []:
            holes.append(hole)
    return rings, holes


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
) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    nodes: list[tuple[float, float]] = []
    node_map: dict[int, int] = {}
    for index, node in enumerate(structure.get("nodes") or []):
        projected = aerial_project_point(as_xyz(node), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
        if projected is None:
            continue
        node_map[index] = len(nodes)
        nodes.append(projected)
    edges: list[tuple[int, int]] = []
    for edge in structure.get("edges") or []:
        if len(edge) < 2:
            continue
        source, target = int(edge[0]), int(edge[1])
        if source in node_map and target in node_map:
            edges.append((node_map[source], node_map[target]))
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
        raise SystemExit("No aerial image contains projected outline vertices for this building")
    return max(scored)[3]


def project_aerial(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    if args.relative:
        raise SystemExit("Aerial projection needs absolute roof z values; omit --relative for aerial mode.")
    settings = load_json(city_root / "settings.json")
    pixel_size_mm = aerial_pixel_size_mm(city_root, settings, args.pixel_size_mm)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_root, settings)
    outline, structure = load_building(city_root, args.building_id, relative=False)
    image_id = (
        choose_best_aerial_image(city_root, settings, outline, pixel_size_mm, ppa_x_mm, ppa_y_mm)
        if args.image == "best"
        else args.image
    )
    if image_id not in settings:
        raise SystemExit(f"Image id {image_id} not found in {city_root / 'settings.json'}")
    image_path = find_aerial_image_path(city_root, image_id)
    outline_raw, hole_raw = primary_outline_rings(outline)
    outline_projected = project_rings_aerial(outline_raw, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    hole_projected = project_rings_aerial(hole_raw, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    nodes, edges = project_structure_aerial(structure, settings[image_id], settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    geometry = ProjectedGeometry(outline_projected, hole_projected, nodes, edges)
    output = args.output or default_output_path(city_root.name, args.building_id, "aerial", image_id)
    return render_overlay(
        image_path,
        geometry,
        output,
        args.padding,
        args.min_size,
        args.overlay,
        label=f"{city_root.name} {args.building_id} {image_id}",
    )


def selected_s2_paths(city_root: Path) -> list[Path]:
    selected_csv = city_root / "s2_exports" / "selected_items.csv"
    export_dir = city_root / "s2_exports" / "exports"
    if selected_csv.is_file():
        paths: list[Path] = []
        with selected_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                name = row.get("filename") or row.get("file") or row.get("name") or row.get("id")
                if name:
                    candidate = export_dir / Path(name).name
                    if candidate.is_file():
                        paths.append(candidate)
        if paths:
            return paths
    return sorted(export_dir.glob("*.tif"))


def resolve_s2_path(city_root: Path, image: str) -> Path:
    paths = selected_s2_paths(city_root)
    if not paths:
        raise SystemExit(f"No Sentinel-2 exports found in {city_root / 's2_exports' / 'exports'}")
    if image in {"first", "best"}:
        return paths[0]
    candidate = Path(image)
    if candidate.is_file():
        return candidate.resolve()
    for path in paths:
        if image == path.name or image == path.stem:
            return path
    raise SystemExit(f"Sentinel-2 image not found: {image}")


def transform_xy_points(
    points: Iterable[tuple[float, float]],
    source_crs: str,
    target_crs: Any,
) -> list[tuple[float, float]]:
    target = normalize_crs_name(str(target_crs))
    source = normalize_crs_name(source_crs)
    if source == target:
        return list(points)
    transformer = Transformer.from_crs(source, target, always_xy=True)
    return [transformer.transform(x, y) for x, y in points]


def raster_project_xy(points: Iterable[tuple[float, float]], transform: Any) -> list[tuple[float, float]]:
    inverse = ~transform
    return [inverse * point for point in points]


def project_s2_geometry(
    outline: dict[str, Any],
    structure: dict[str, Any],
    source_crs: str,
    raster: Any,
) -> ProjectedGeometry:
    outline_raw, hole_raw = outline_rings(outline)
    outline_projected: list[list[tuple[float, float]]] = []
    hole_projected: list[list[tuple[float, float]]] = []
    for ring in outline_raw:
        xy = [(float(point[0]), float(point[1])) for point in ring]
        projected_xy = transform_xy_points(xy, source_crs, raster.crs)
        outline_projected.append(raster_project_xy(projected_xy, raster.transform))
    for ring in hole_raw:
        xy = [(float(point[0]), float(point[1])) for point in ring]
        projected_xy = transform_xy_points(xy, source_crs, raster.crs)
        hole_projected.append(raster_project_xy(projected_xy, raster.transform))

    node_xy = [(float(node[0]), float(node[1])) for node in structure.get("nodes") or []]
    node_projected = raster_project_xy(transform_xy_points(node_xy, source_crs, raster.crs), raster.transform)
    edges: list[tuple[int, int]] = []
    for edge in structure.get("edges") or []:
        if len(edge) >= 2:
            edges.append((int(edge[0]), int(edge[1])))
    return ProjectedGeometry(outline_projected, hole_projected, node_projected, edges)


def stretch_rgb(bands: np.ndarray) -> Image.Image:
    rgb = np.zeros((bands.shape[1], bands.shape[2], 3), dtype=np.uint8)
    for index in range(3):
        band = bands[index].astype("float32")
        finite = band[np.isfinite(band)]
        if finite.size == 0:
            continue
        low, high = np.nanpercentile(finite, [2, 98])
        if high <= low:
            high = low + 1.0
        scaled = np.clip((band - low) / (high - low), 0, 1)
        rgb[:, :, index] = np.nan_to_num(scaled * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def crop_has_rgb_data(bands: np.ndarray, bounds: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = bounds
    crop = bands[:, top:bottom, left:right]
    if crop.size == 0:
        return False
    finite = np.isfinite(crop)
    return bool(np.any(finite & (crop != 0)))


def scale_geometry(geometry: ProjectedGeometry, scale: int) -> ProjectedGeometry:
    if scale == 1:
        return geometry

    def scale_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * scale, y * scale) for x, y in ring]

    return ProjectedGeometry(
        [scale_ring(ring) for ring in geometry.outline_rings],
        [scale_ring(ring) for ring in geometry.hole_rings],
        [(x * scale, y * scale) for x, y in geometry.nodes],
        geometry.edges,
    )


def resize_for_display(image: Image.Image, geometry: ProjectedGeometry, scale: int) -> tuple[Image.Image, ProjectedGeometry]:
    if scale <= 1:
        return image, geometry
    resampling = getattr(Image, "Resampling", Image).NEAREST
    resized = image.resize((image.width * scale, image.height * scale), resampling)
    return resized, scale_geometry(geometry, scale)


def choose_random_s2_building(
    city_root: Path,
    relative: bool,
    source_crs: str,
    raster: Any,
    bands: np.ndarray,
    padding: int,
    min_size: int,
    overlay: str,
    seed: int | None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    outlines, structures = load_buildings(city_root, relative=relative)
    building_ids = sorted(set(outlines) & set(structures))
    rng = random.Random(seed)
    rng.shuffle(building_ids)
    for building_id in building_ids:
        geometry = project_s2_geometry(outlines[building_id], structures[building_id], source_crs, raster)
        bbox = combined_bbox(geometry, overlay)
        if bbox is None:
            continue
        try:
            bounds = crop_bounds(bbox, raster.width, raster.height, padding, min_size)
        except SystemExit:
            continue
        if crop_has_rgb_data(bands, bounds):
            return building_id, outlines[building_id], structures[building_id]
    raise SystemExit("No random building with projected geometry inside non-empty Sentinel-2 RGB data was found")


def render_s2(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    settings = load_json(city_root / "settings.json")
    source_crs = normalize_crs_name(settings.get("AP_coordinate_system"))
    if not source_crs:
        raise SystemExit(f"Missing AP_coordinate_system in {city_root / 'settings.json'}")
    s2_path = resolve_s2_path(city_root, args.image)
    with rasterio.open(s2_path) as raster:
        if raster.crs is None:
            raise SystemExit(f"Sentinel-2 raster has no CRS: {s2_path}")
        if raster.count >= 3:
            bands = raster.read([3, 2, 1])
        else:
            band = raster.read(1)
            bands = np.stack([band, band, band])
        building_id = args.building_id
        if building_id == "random":
            building_id, outline, structure = choose_random_s2_building(
                city_root,
                args.relative,
                source_crs,
                raster,
                bands,
                args.padding,
                args.min_size,
                args.overlay,
                args.seed,
            )
        else:
            outline, structure = load_building(city_root, building_id, relative=args.relative)
        geometry = project_s2_geometry(outline, structure, source_crs, raster)
        image = stretch_rgb(bands)
    output = args.output or default_output_path(city_root.name, building_id, "s2", s2_path.stem)
    return render_overlay_image(
        image,
        geometry,
        output,
        args.padding,
        args.min_size,
        args.overlay,
        label=f"{city_root.name} {building_id} {s2_path.name}",
        scale=args.scale,
    )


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


def pointcloud_paths(city_root: Path) -> list[Path]:
    return sorted((city_root / "image_matched_point_cloud").glob("*.copc.laz"))


def header_xy_bbox(path: Path) -> tuple[float, float, float, float]:
    import laspy

    with laspy.open(path) as reader:
        header = reader.header
        return float(header.mins[0]), float(header.mins[1]), float(header.maxs[0]), float(header.maxs[1])


def bbox_intersects(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> bool:
    return not (left[2] < right[0] or left[0] > right[2] or left[3] < right[1] or left[1] > right[3])


def intersecting_pointcloud_paths(city_root: Path, bbox: tuple[float, float, float, float]) -> list[Path]:
    paths = pointcloud_paths(city_root)
    if not paths:
        raise SystemExit(f"No COPC LAZ files found in {city_root / 'image_matched_point_cloud'}")
    matches = [path for path in paths if bbox_intersects(header_xy_bbox(path), bbox)]
    if not matches:
        raise SystemExit("No image-matched point-cloud tile intersects the building crop")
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
    edges = [(int(edge[0]), int(edge[1])) for edge in structure.get("edges") or [] if len(edge) >= 2]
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


def render_pointcloud(args: argparse.Namespace) -> Path:
    city_root = resolve_city(args.root.resolve(), args.city)
    if args.relative:
        raise SystemExit("Point-cloud projection uses absolute roof files; omit --relative.")
    outline, structure = load_building(city_root, args.building_id, relative=False)
    bbox = padded_bbox(xy_bbox_for_building(outline, structure), args.padding_m)
    paths = intersecting_pointcloud_paths(city_root, bbox)
    x, y, z, color = read_pointcloud_crop(paths, bbox, args.query_resolution)
    image = render_pointcloud_image(x, y, z, color, bbox, args.resolution)
    geometry = pointcloud_geometry(outline, structure, bbox, args.resolution)
    output = args.output or default_output_path(city_root.name, args.building_id, "pointcloud", "image_matched")
    draw_geometry(image, geometry, args.overlay, f"{city_root.name} {args.building_id} pointcloud")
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


def draw_geometry(image: Image.Image, geometry: ProjectedGeometry, overlay: str, label: str | None) -> None:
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
        for source, target in geometry.edges:
            if source < len(geometry.nodes) and target < len(geometry.nodes):
                draw.line([geometry.nodes[source], geometry.nodes[target]], fill=STRUCTURE_COLOR, width=line_width)
        radius = max(2, line_width)
        for x, y in geometry.nodes:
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
) -> Path:
    with Image.open(image_path) as source:
        bbox = combined_bbox(geometry, overlay)
        if bbox is None:
            raise SystemExit("No projected geometry available for the requested overlay")
        left, top, right, bottom = crop_bounds(bbox, source.width, source.height, padding, min_size)
        cropped = source.crop((left, top, right, bottom)).convert("RGB")
    draw_geometry(cropped, translated_geometry(geometry, left, top), overlay, label)
    output.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(output)
    print(output)
    return output


def render_overlay_image(
    image: Image.Image,
    geometry: ProjectedGeometry,
    output: Path,
    padding: int,
    min_size: int,
    overlay: str,
    label: str | None = None,
    scale: int = 1,
) -> Path:
    bbox = combined_bbox(geometry, overlay)
    if bbox is None:
        raise SystemExit("No projected geometry available for the requested overlay")
    left, top, right, bottom = crop_bounds(bbox, image.width, image.height, padding, min_size)
    cropped = image.crop((left, top, right, bottom))
    display_image, display_geometry = resize_for_display(cropped, translated_geometry(geometry, left, top), scale)
    draw_geometry(display_image, display_geometry, overlay, label)
    output.parent.mkdir(parents=True, exist_ok=True)
    display_image.save(output)
    print(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project MultiLOD building outlines/structures onto imagery.")
    parser.add_argument(
        "--root",
        type=Path,
        default=dataset_root_from_script(),
        help="Dataset root containing city folders. Defaults to the parent of this script.",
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
    aerial.add_argument("--padding", type=int, default=160)
    aerial.add_argument("--min-size", type=int, default=0, help="Minimum output crop width/height in pixels.")
    aerial.add_argument("--output", type=Path)
    aerial.add_argument("--relative", action="store_true", help="Not supported for aerial projection.")
    aerial.set_defaults(func=project_aerial)

    s2 = subparsers.add_parser("s2", help="Overlay a building on a Sentinel-2 export using raster georeferencing.")
    s2.add_argument("city", help="City folder name, prefix, or path.")
    s2.add_argument("building_id", help="Building id from roof_outline.json, or 'random'.")
    s2.add_argument("--image", default="first", help="S2 file name/stem/path, or 'first'.")
    s2.add_argument("--relative", action="store_true", help="Use relative-height roof files; XY projection is unchanged.")
    s2.add_argument("--overlay", choices=("outline", "structure", "both"), default="both")
    s2.add_argument("--padding", type=int, default=36)
    s2.add_argument("--min-size", type=int, default=220, help="Minimum source crop width/height in raster pixels.")
    s2.add_argument("--scale", type=int, default=4, help="Integer display scale applied after cropping.")
    s2.add_argument("--seed", type=int, default=None, help="Random seed used when building_id is 'random'.")
    s2.add_argument("--output", type=Path)
    s2.set_defaults(func=render_s2)

    pointcloud = subparsers.add_parser(
        "pointcloud",
        aliases=("pc",),
        help="Overlay a building on a top-down crop of image_matched_point_cloud COPC LAZ.",
    )
    pointcloud.add_argument("city", help="City folder name, prefix, or path.")
    pointcloud.add_argument("building_id", help="Building id from roof_outline.json.")
    pointcloud.add_argument("--overlay", choices=("outline", "structure", "both"), default="both")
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
