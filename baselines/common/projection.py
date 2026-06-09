"""Project MultiLOD targets into per-image pixel space (HEAT-aligned).

Image-based baselines train and evaluate on uniform-ground tiles: the same
ground extent per network size (``image_size * gsd_ref``), a per-city native
crop from local GSD, then interpolation to ``image_size``. Ground truth is
projected into that pixel frame so ``metrics.py`` can score predictions
without a CRS round-trip.

Scalar heights (LOD1 ``roof_height``, LOD2 node ``z``) remain in meters.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Pixel-space baselines require Pillow. Install baselines/requirements.txt."
    ) from exc

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_ROOT = _REPO_ROOT / "tools"
if str(_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ROOT))

from multilod_project import (  # noqa: E402
    aerial_pixel_size_mm,
    aerial_project_point,
    aerial_projection,
    as_xyz,
    combined_bbox,
    crop_bounds,
    load_json,
    principal_point_offsets_mm,
    project_rings_aerial,
    project_structure_aerial,
)

# HEAT outdoor defaults (see woodfrog/heat metrics/get_metric.py).
DEFAULT_IMAGE_SIZE = 256
DEFAULT_NODE_DIST_THRESH_PX = 8.0
COORD_SPACE_PIXEL = "pixel"
COORD_SPACE_CRS = "crs"


@dataclass(frozen=True)
class ImageView:
    """One building sample in model / eval space."""

    image: np.ndarray  # (H, W, 3) uint8 RGB, H=W=image_size
    image_size: int
    coord_space: str
    image_id: str
    image_path: str
    crop_left: int
    crop_top: int
    crop_side: int  # square crop side in full-image pixels (before resize)
    scale: float  # uniform scale from crop pixels to image_size
    tile_mode: str = "building"  # building | uniform_ground | native | fixed_pixel
    ground_size_m: float | None = None
    gsd_native_m_per_px: float | None = None
    gsd_effective_m_per_px: float | None = None
    tile_center_px: tuple[float, float] | None = None


DEFAULT_FIXED_TILE_PX = 256
# Finest typical GSD in MultiLOD (~Bergen/Stavanger). Uniform-ground tiles use
# ``ground_size_m = image_size * BENCHMARK_GSD_REF_M_PER_PX`` (256→12.8 m, 512→25.6 m)
# so the sharpest cities are ~1:1 native px before interpolation.
BENCHMARK_GSD_REF_M_PER_PX = 0.05


def resolve_uniform_ground_size_m(
    image_size: int,
    ground_size_m: float | None = None,
    *,
    gsd_ref: float = BENCHMARK_GSD_REF_M_PER_PX,
) -> float:
    """Ground extent for uniform-ground tiles.

    If ``ground_size_m`` is omitted, use ``image_size * gsd_ref`` so the finest
    acquisitions are close to 1:1 (native px ≈ network px) before resampling.
    """
    if ground_size_m is not None:
        return float(ground_size_m)
    return float(image_size) * float(gsd_ref)


def estimate_local_gsd(
    point_crs: tuple[float, float, float],
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> float:
    """Estimate local ground sample distance (m/px) at a CRS point."""
    x, y, z = point_crs
    p0 = aerial_project_point((x, y, z), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    p1 = aerial_project_point((x + 1.0, y, z), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    p2 = aerial_project_point((x, y + 1.0, z), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm)
    if p0 is None or p1 is None or p2 is None:
        raise ValueError("GSD estimation failed: point projects outside the image")
    span_x = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    span_y = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
    if span_x < 1e-6 or span_y < 1e-6:
        raise ValueError("GSD estimation failed: projected 1 m step is degenerate")
    return 0.5 * (1.0 / span_x + 1.0 / span_y)


def _projected_centroid(geometry) -> tuple[float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for ring in geometry.outline_rings + geometry.hole_rings:
        for x, y in ring:
            xs.append(x)
            ys.append(y)
    for x, y in geometry.nodes:
        xs.append(x)
        ys.append(y)
    if not xs:
        raise ValueError("No projected geometry to center a tile")
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _crs_centroid_from_outline(outline: dict[str, Any]) -> tuple[float, float, float]:
    from multilod_project import primary_outline_rings  # noqa: E402

    rings, _ = primary_outline_rings(outline)
    if not rings or not rings[0]:
        raise ValueError("Outline has no exterior ring")
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for point in rings[0]:
        x, y, z = as_xyz(point)
        xs.append(x)
        ys.append(y)
        zs.append(z)
    return sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)


def _clamp_square_crop(
    center_x: float,
    center_y: float,
    side: int,
    width: int,
    height: int,
) -> tuple[int, int, int]:
    """Return ``(left, top, crop_side)`` for a square crop clamped to the raster."""
    side = max(1, int(side))
    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    if left < 0:
        left = 0
    if top < 0:
        top = 0
    if left + side > width:
        left = max(0, width - side)
    if top + side > height:
        top = max(0, height - side)
    side = min(side, width - left, height - top)
    if side <= 0:
        raise ValueError("Tile crop falls outside the raster extent")
    return left, top, side


def _crop_image_to_view(
    image_path: Path,
    image_id: str,
    *,
    left: int,
    top: int,
    crop_side: int,
    image_size: int,
    tile_mode: str,
    ground_size_m: float | None,
    gsd_native: float | None,
    tile_center_px: tuple[float, float],
) -> ImageView:
    with Image.open(image_path) as source:
        crop = source.crop((left, top, left + crop_side, top + crop_side)).convert("RGB")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        if crop_side != image_size:
            crop = crop.resize((image_size, image_size), resampling)
        image_arr = np.asarray(crop, dtype=np.uint8)

    scale = image_size / float(crop_side)
    gsd_effective = (ground_size_m / image_size) if ground_size_m is not None else None
    if gsd_effective is None and gsd_native is not None:
        gsd_effective = gsd_native / scale

    return ImageView(
        image=image_arr,
        image_size=image_size,
        coord_space=COORD_SPACE_PIXEL,
        image_id=image_id,
        image_path=str(image_path),
        crop_left=left,
        crop_top=top,
        crop_side=crop_side,
        scale=scale,
        tile_mode=tile_mode,
        ground_size_m=ground_size_m,
        gsd_native_m_per_px=gsd_native,
        gsd_effective_m_per_px=gsd_effective,
        tile_center_px=tile_center_px,
    )


def build_uniform_ground_tile_view(
    city_dir: Path,
    building_id: str,
    *,
    ground_size_m: float | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    gsd_ref: float = BENCHMARK_GSD_REF_M_PER_PX,
    image: str = "best",
    pixel_size_mm: float | None = None,
) -> ImageView:
    """Same ground extent everywhere; fixed network size; per-city native crop + interpolate.

    1. Pick ``ground_size_m`` (explicit or ``image_size * gsd_ref`` from the finest GSD).
    2. Native crop side = ``ground_size_m / gsd_local`` (more px where GSD is fine).
    3. Lanczos-resample the crop to ``image_size`` (downscale fine cities, upscale coarse).
    4. Effective GSD after resample is ``ground_size_m / image_size`` for all samples.

    Vector targets are scaled by ``image_size / native_crop_side``.
    """
    ground_m = resolve_uniform_ground_size_m(image_size, ground_size_m, gsd_ref=gsd_ref)
    city_dir = Path(city_dir)
    image_path, image_id, outline, _structure, geometry, _planes = aerial_projection(
        city_dir,
        building_id,
        image,
        pixel_size_mm,
    )
    settings = load_json(city_dir / "settings.json")
    image_meta = settings[image_id]
    pixel_size = aerial_pixel_size_mm(city_dir, settings, pixel_size_mm)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_dir, settings)

    center_x, center_y = _projected_centroid(geometry)
    crs_center = _crs_centroid_from_outline(outline)
    gsd_native = estimate_local_gsd(
        crs_center, image_meta, settings, pixel_size, ppa_x_mm, ppa_y_mm
    )
    crop_side = max(1, int(round(ground_m / gsd_native)))

    with Image.open(image_path) as source:
        left, top, crop_side = _clamp_square_crop(
            center_x, center_y, crop_side, source.width, source.height
        )

    return _crop_image_to_view(
        image_path,
        image_id,
        left=left,
        top=top,
        crop_side=crop_side,
        image_size=image_size,
        tile_mode="uniform_ground",
        ground_size_m=ground_m,
        gsd_native=gsd_native,
        tile_center_px=(center_x, center_y),
    )


def build_ground_constant_tile_view(
    city_dir: Path,
    building_id: str,
    *,
    ground_size_m: float | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    gsd_ref: float = BENCHMARK_GSD_REF_M_PER_PX,
    image: str = "best",
    pixel_size_mm: float | None = None,
) -> ImageView:
    """Alias for :func:`build_uniform_ground_tile_view`."""
    return build_uniform_ground_tile_view(
        city_dir,
        building_id,
        ground_size_m=ground_size_m,
        image_size=image_size,
        gsd_ref=gsd_ref,
        image=image,
        pixel_size_mm=pixel_size_mm,
    )


def build_native_tile_view(
    city_dir: Path,
    building_id: str,
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    image: str = "best",
    pixel_size_mm: float | None = None,
) -> ImageView:
    """``image_size`` native pixels on the COG, 1:1 into the network (no resize).

    Ground coverage is ``image_size * gsd_m_per_px`` and therefore grows with
    larger network inputs. A 512×512 tile sees roughly twice the ground width
    and height of a 256×256 tile at the same location.
    """
    return build_fixed_pixel_tile_view(
        city_dir,
        building_id,
        tile_px=image_size,
        image_size=image_size,
        image=image,
        pixel_size_mm=pixel_size_mm,
    )


def build_fixed_pixel_tile_view(
    city_dir: Path,
    building_id: str,
    *,
    tile_px: int = DEFAULT_FIXED_TILE_PX,
    image_size: int = DEFAULT_IMAGE_SIZE,
    image: str = "best",
    pixel_size_mm: float | None = None,
) -> ImageView:
    """Fixed ``tile_px`` window on the COG (variable ground extent), resized to ``image_size``.

    When ``tile_px == image_size`` prefer :func:`build_native_tile_view` (1:1, no resize).
    """
    city_dir = Path(city_dir)
    image_path, image_id, outline, _structure, geometry, _planes = aerial_projection(
        city_dir,
        building_id,
        image,
        pixel_size_mm,
    )
    settings = load_json(city_dir / "settings.json")
    image_meta = settings[image_id]
    pixel_size = aerial_pixel_size_mm(city_dir, settings, pixel_size_mm)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_dir, settings)

    center_x, center_y = _projected_centroid(geometry)
    crs_center = _crs_centroid_from_outline(outline)
    gsd_native = estimate_local_gsd(
        crs_center, image_meta, settings, pixel_size, ppa_x_mm, ppa_y_mm
    )

    with Image.open(image_path) as source:
        left, top, crop_side = _clamp_square_crop(
            center_x, center_y, tile_px, source.width, source.height
        )

    ground_extent = crop_side * gsd_native
    return _crop_image_to_view(
        image_path,
        image_id,
        left=left,
        top=top,
        crop_side=crop_side,
        image_size=image_size,
        tile_mode="fixed_pixel",
        ground_size_m=ground_extent,
        gsd_native=gsd_native,
        tile_center_px=(center_x, center_y),
    )


def _square_crop_bounds(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    padding: int,
    min_size: int,
) -> tuple[int, int, int, int]:
    """Square crop around ``bbox``, clamped to the raster extent."""
    left, top, right, bottom = crop_bounds(bbox, width, height, padding, min_size)
    side = max(right - left, bottom - top)
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    left = int(math.floor(cx - side / 2.0))
    top = int(math.floor(cy - side / 2.0))
    right = left + side
    bottom = top + side
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > width:
        left = max(0, left - (right - width))
        right = width
    if bottom > height:
        top = max(0, top - (bottom - height))
        bottom = height
    side = min(right - left, bottom - top)
    right = left + side
    bottom = top + side
    if side <= 0:
        raise ValueError("Projected building falls outside the raster extent")
    return left, top, right, bottom


def _crop_scale_ring(
    ring: list[tuple[float, float]],
    left: int,
    top: int,
    scale: float,
) -> np.ndarray:
    if len(ring) < 2:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(
        [[(x - left) * scale, (y - top) * scale] for x, y in ring],
        dtype=np.float32,
    )


def _crop_scale_nodes(
    nodes: list[tuple[float, float]],
    left: int,
    top: int,
    scale: float,
) -> np.ndarray:
    if not nodes:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(
        [[(x - left) * scale, (y - top) * scale] for x, y in nodes],
        dtype=np.float32,
    )


def build_image_view(
    city_dir: Path,
    building_id: str,
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    padding: int = 180,
    min_crop: int = 512,
    image: str = "best",
    pixel_size_mm: float | None = None,
) -> ImageView:
    """Load the best aerial crop and metadata for one building."""
    city_dir = Path(city_dir)
    image_path, image_id, _outline, _structure, geometry, _planes = aerial_projection(
        city_dir,
        building_id,
        image,
        pixel_size_mm,
    )
    bbox = combined_bbox(geometry, "both")
    if bbox is None:
        raise ValueError(f"No projected geometry for {city_dir.name}/{building_id}")

    with Image.open(image_path) as source:
        left, top, right, bottom = _square_crop_bounds(
            bbox, source.width, source.height, padding, min_crop
        )
        crop_side = right - left
        crop = source.crop((left, top, right, bottom)).convert("RGB")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        if crop_side != image_size:
            crop = crop.resize((image_size, image_size), resampling)
        image_arr = np.asarray(crop, dtype=np.uint8)

    scale = image_size / float(crop_side)
    return ImageView(
        image=image_arr,
        image_size=image_size,
        coord_space=COORD_SPACE_PIXEL,
        image_id=image_id,
        image_path=str(image_path),
        crop_left=left,
        crop_top=top,
        crop_side=crop_side,
        scale=scale,
    )


def project_target_to_pixels(
    task: str,
    crs_target: dict[str, Any],
    view: ImageView,
    *,
    city_dir: Path,
    building_id: str,
    relative_structure: dict[str, Any],
) -> dict[str, Any]:
    """Convert a CRS target dict into pixel-space arrays for ``view``."""
    city_dir = Path(city_dir)
    settings = load_json(city_dir / "settings.json")
    image_meta = settings[view.image_id]
    pixel_size_mm = aerial_pixel_size_mm(city_dir, settings, None)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_dir, settings)

    from multilod_project import load_building, primary_outline_rings  # noqa: E402

    abs_outline, abs_structure = load_building(city_dir, building_id, relative=False)
    outline_raw, hole_raw = primary_outline_rings(abs_outline)

    if task == "lod0":
        footprint = project_rings_aerial(
            outline_raw, image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        holes = project_rings_aerial(
            hole_raw, image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        footprint_xy = (
            _crop_scale_ring(footprint[0], view.crop_left, view.crop_top, view.scale)
            if footprint
            else np.zeros((0, 2), dtype=np.float32)
        )
        return {
            "footprint_xy": footprint_xy,
            "holes_xy": [
                _crop_scale_ring(hole, view.crop_left, view.crop_top, view.scale)
                for hole in holes
            ],
        }

    if task == "lod1":
        pixel = project_target_to_pixels("lod0", crs_target, view, city_dir=city_dir, building_id=building_id, relative_structure=relative_structure)
        pixel["roof_height"] = crs_target["roof_height"]
        return pixel

    if task in {"lod0_5", "lod2"}:
        proj_nodes, proj_edges = project_structure_aerial(
            abs_structure,
            image_meta,
            settings,
            pixel_size_mm,
            ppa_x_mm,
            ppa_y_mm,
        )
        nodes_xy = _crop_scale_nodes(proj_nodes, view.crop_left, view.crop_top, view.scale)
        edges = np.asarray(proj_edges, dtype=np.int64)
        if task == "lod0_5":
            return {"nodes_xy": nodes_xy, "edges": edges}

        rel_nodes = relative_structure.get("nodes") or []
        z_by_index = {
            i: float(node[2]) if len(node) >= 3 else 0.0
            for i, node in enumerate(rel_nodes)
        }
        nodes_xyz_list: list[list[float]] = []
        node_map: dict[int, int] = {}
        for index, node in enumerate(abs_structure.get("nodes") or []):
            projected = aerial_project_point(
                as_xyz(node), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
            )
            if projected is None:
                continue
            node_map[index] = len(nodes_xyz_list)
            px = (projected[0] - view.crop_left) * view.scale
            py = (projected[1] - view.crop_top) * view.scale
            nodes_xyz_list.append([px, py, z_by_index.get(index, 0.0)])
        edge_pairs: list[list[int]] = []
        for edge in abs_structure.get("edges") or []:
            if len(edge) < 2:
                continue
            source, target = int(edge[0]), int(edge[1])
            if source in node_map and target in node_map:
                edge_pairs.append([node_map[source], node_map[target]])
        nodes_xyz = (
            np.asarray(nodes_xyz_list, dtype=np.float32)
            if nodes_xyz_list
            else np.zeros((0, 3), dtype=np.float32)
        )
        edges_arr = np.asarray(edge_pairs, dtype=np.int64) if edge_pairs else np.zeros((0, 2), dtype=np.int64)
        return {"nodes_xyz": nodes_xyz, "edges": edges_arr}

    raise ValueError(f"Unsupported task for pixel projection: {task}")


def graph_to_heat_annot(nodes_xy: np.ndarray, edges: np.ndarray) -> dict[tuple[float, float], list[tuple[float, float]]]:
    """Adjacency-list annot dict used by HEAT training (corner -> neighbors)."""
    corners = [tuple(float(v) for v in row) for row in nodes_xy]
    index_to_corner = {i: corners[i] for i in range(len(corners))}
    annot: dict[tuple[float, float], list[tuple[float, float]]] = {c: [] for c in corners}
    seen: set[tuple[int, int]] = set()
    for a, b in edges:
        ia, ib = int(a), int(b)
        if ia == ib or ia not in index_to_corner or ib not in index_to_corner:
            continue
        key = (min(ia, ib), max(ia, ib))
        if key in seen:
            continue
        seen.add(key)
        ca, cb = index_to_corner[ia], index_to_corner[ib]
        annot[ca].append(cb)
        annot[cb].append(ca)
    return annot


def pixel_target_summary(target: dict[str, Any], task: str) -> dict[str, Any]:
    """Lightweight metadata for logging / prediction sidecars."""
    summary: dict[str, Any] = {"task": task, "coord_space": COORD_SPACE_PIXEL}
    if task in {"lod0_5", "lod2"}:
        key = "nodes_xy" if task == "lod0_5" else "nodes_xyz"
        summary["n_nodes"] = int(len(target[key]))
        summary["n_edges"] = int(len(target["edges"]))
    elif task in {"lod0", "lod1"}:
        summary["n_footprint_vertices"] = int(len(target["footprint_xy"]))
        summary["n_holes"] = int(len(target.get("holes_xy") or []))
    return summary
