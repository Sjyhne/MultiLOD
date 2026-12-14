"""Surface-class COPC helpers for point-cloud baselines."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np


def surfaceclass_dir(city_dir: Path) -> Path:
    matches = sorted(city_dir.glob("dsm_*_surfaceclass"))
    if not matches:
        raise FileNotFoundError(f"no dsm_*_surfaceclass folder in {city_dir}")
    return matches[0]


@lru_cache(maxsize=4096)
def _tile_xy_bbox(path_str: str) -> tuple[float, float, float, float]:
    import laspy

    with laspy.open(path_str) as reader:
        mins = reader.header.mins
        maxs = reader.header.maxs
    return float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1])


def _intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def list_surfaceclass_tiles(city_dir: Path) -> list[Path]:
    folder = surfaceclass_dir(city_dir)
    return sorted(folder.glob("*.copc.laz"))


def load_points_in_bbox(
    city_dir: Path,
    bbox_xy: tuple[float, float, float, float],
    *,
    tiles: Iterable[Path] | None = None,
) -> np.ndarray:
    """Load absolute XYZ points from surface-class tiles intersecting ``bbox_xy``.

    ``bbox_xy`` is ``(minx, miny, maxx, maxy)`` in the city acquisition CRS.
    Returns ``(N, 3)`` float64; may be empty.
    """
    import laspy

    tile_paths = list(tiles) if tiles is not None else list_surfaceclass_tiles(city_dir)
    parts: list[np.ndarray] = []
    minx, miny, maxx, maxy = bbox_xy
    for tile in tile_paths:
        if not _intersects(_tile_xy_bbox(str(tile)), bbox_xy):
            continue
        las = laspy.read(str(tile))
        pts = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
        mask = (
            (pts[:, 0] >= minx)
            & (pts[:, 0] <= maxx)
            & (pts[:, 1] >= miny)
            & (pts[:, 1] <= maxy)
        )
        if mask.any():
            parts.append(pts[mask])
    if not parts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(parts)


def points_inside_ring(points_xy: np.ndarray, ring_xy: np.ndarray) -> np.ndarray:
    """Boolean mask for points inside a closed or open exterior ring."""
    if len(points_xy) == 0 or len(ring_xy) < 3:
        return np.zeros(len(points_xy), dtype=bool)
    try:
        from matplotlib.path import Path as PolyPath
    except ImportError:
        from shapely.geometry import Point, Polygon

        poly = Polygon([(float(x), float(y)) for x, y in ring_xy])
        if not poly.is_valid:
            poly = poly.buffer(0)
        return np.array([poly.contains(Point(float(x), float(y))) for x, y in points_xy], dtype=bool)

    path = PolyPath(ring_xy[:, :2])
    return path.contains_points(points_xy[:, :2])
