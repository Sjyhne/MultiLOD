"""Reuse MultiLOD surface-class COPC LAZ as supporting geometry for LIMAP.

Two outputs:
1. Subsampled XYZ (+ optional RGB) seeded into the COLMAP sparse model.
2. Per-view depth maps (OpenCV +Z) rasterized from the same points for
   LIMAP ``line_reconstruction_with_depth_maps`` — avoids rebuilding dense
   SfM just to guide 3D line fitting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS = _REPO_ROOT / "tools"
_COMMON = _REPO_ROOT / "baselines" / "common"
for path in (_TOOLS, _COMMON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from multilod_project import (  # noqa: E402
    as_xyz,
    intersecting_pointcloud_paths,
    padded_bbox,
    primary_outline_rings,
    read_pointcloud_crop,
)

from colmap_export import (  # noqa: E402
    ViewIntrinsics,
    ViewPose,
    project_colmap,
)


def building_xy_bbox(
    outline: dict[str, Any],
    *,
    pad_m: float = 15.0,
) -> tuple[float, float, float, float]:
    rings, _ = primary_outline_rings(outline)
    xs = [as_xyz(p)[0] for ring in rings for p in ring]
    ys = [as_xyz(p)[1] for ring in rings for p in ring]
    if not xs:
        raise ValueError("Outline has no exterior points")
    return padded_bbox((min(xs), min(ys), max(xs), max(ys)), pad_m)


def load_copc_crop(
    city_root: Path,
    bbox_xy: tuple[float, float, float, float],
    *,
    query_resolution: float = 0.25,
    max_points: int = 250_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(N,3)`` XYZ and ``(N,3)`` uint8 colors from surface-class COPC."""
    paths = intersecting_pointcloud_paths(city_root, bbox_xy, "surfaceclass")
    x, y, z, color = read_pointcloud_crop(paths, bbox_xy, query_resolution)
    xyz = np.column_stack([x, y, z]).astype(np.float64)
    colors = np.asarray(color, dtype=np.uint8)
    if len(xyz) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(xyz), size=max_points, replace=False)
        xyz = xyz[idx]
        colors = colors[idx]
    return xyz, colors


def rasterize_depth_and_world(
    xyz: np.ndarray,
    pose: ViewPose,
    K: ViewIntrinsics,
    *,
    zbuffer: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize world points into depth (H,W) and world XYZ (H,W,3).

    Depth uses OpenCV camera Z (positive forward). Empty pixels are +inf in
    depth and NaN in the world map.
    """
    h, w = K.height, K.width
    depth = np.full((h, w), np.inf, dtype=np.float32)
    world = np.full((h, w, 3), np.nan, dtype=np.float32)
    if len(xyz) == 0:
        return depth, world

    # Vectorized project
    cam = (pose.R_cv @ xyz.T) + pose.t_cv[:, None]
    z = cam[2]
    valid = z > 1e-6
    if not np.any(valid):
        return depth, world
    u = K.fx * cam[0, valid] / z[valid] + K.cx
    v = K.fy * cam[1, valid] / z[valid] + K.cy
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    in_img = (ui >= 0) & (vi >= 0) & (ui < w) & (vi < h)
    if not np.any(in_img):
        return depth, world
    ui = ui[in_img]
    vi = vi[in_img]
    zv = z[valid][in_img].astype(np.float32)
    xyz_v = xyz[valid][in_img].astype(np.float32)

    if zbuffer:
        # Sort far→near so nearer points overwrite.
        order = np.argsort(-zv)
        ui, vi, zv, xyz_v = ui[order], vi[order], zv[order], xyz_v[order]
        depth[vi, ui] = zv
        world[vi, ui] = xyz_v
    else:
        depth[vi, ui] = zv
        world[vi, ui] = xyz_v
    return depth, world


def write_depth_maps(
    out_dir: Path,
    image_names: Sequence[str],
    poses: Sequence[ViewPose],
    intrinsics: Sequence[ViewIntrinsics],
    xyz: np.ndarray,
) -> dict[str, Any]:
    """Write ``<stem>_depth.npy`` (+ optional preview) per view."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"views": {}, "source": "dsm_*_surfaceclass COPC"}
    for name, pose, K in zip(image_names, poses, intrinsics, strict=True):
        depth, _world = rasterize_depth_and_world(xyz, pose, K)
        stem = Path(name).stem
        depth_path = out_dir / f"{stem}_depth.npy"
        np.save(depth_path, depth)
        finite = np.isfinite(depth)
        summary["views"][name] = {
            "depth_npy": str(depth_path),
            "valid_pixels": int(finite.sum()),
            "depth_min": float(depth[finite].min()) if finite.any() else None,
            "depth_max": float(depth[finite].max()) if finite.any() else None,
            "width": K.width,
            "height": K.height,
        }
    (out_dir / "depth_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _base_depth_reader_cls():
    """Lazy import so export_scene works before limap is on PYTHONPATH."""
    from limap.scene import BaseDepthReader

    return BaseDepthReader


def make_npy_depth_reader(path: Path):
    """Return a LIMAP-compatible depth reader for a ``.npy`` depth map."""
    BaseDepthReader = _base_depth_reader_cls()

    class NpyDepthReader(BaseDepthReader):
        def read(self, filename):
            depth = np.load(filename)
            # Non-finite pixels are invalid for line fitting.
            return depth.astype(np.float32)

    return NpyDepthReader(str(path))


# Back-compat alias used in docs / older snippets
class NpyDepthReader:  # type: ignore[no-redef]
    """Deprecated wrapper; prefer ``make_npy_depth_reader``."""

    def __init__(self, filename: str | Path):
        self._impl = make_npy_depth_reader(Path(filename))
        self.filename = str(filename)

    def read(self, filename: str | None = None) -> np.ndarray:
        return self._impl.read(filename or self.filename)

    def read_depth(self, img_hw=None) -> np.ndarray:
        return self._impl.read_depth(img_hw=img_hw)


def make_depth_readers(
    depth_dir: Path,
    image_id_to_name: dict[int, str],
) -> dict[int, object]:
    readers: dict[int, object] = {}
    for img_id, name in image_id_to_name.items():
        stem = Path(name).stem
        path = depth_dir / f"{stem}_depth.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing depth map for image {name}: {path}")
        readers[int(img_id)] = make_npy_depth_reader(path)
    return readers
