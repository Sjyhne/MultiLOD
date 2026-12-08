"""Pixel ↔ CRS helpers for heat_adapted inference."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from baselines.common.projection import ImageView
from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR, clip_graph_to_tile


def _tools():
    root = Path(__file__).resolve().parents[3] / "tools"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import multilod_project as mp  # noqa: WPS433

    return mp


def full_image_xy_from_crop(view: ImageView, nodes_xy: np.ndarray) -> np.ndarray:
    """Map network-pixel coordinates back to full-image pixel coordinates."""
    if len(nodes_xy) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    scale = float(view.scale)
    return np.column_stack(
        [
            nodes_xy[:, 0] / scale + view.crop_left,
            nodes_xy[:, 1] / scale + view.crop_top,
        ]
    )


def aerial_unproject_to_z(
    px: float,
    py: float,
    z: float,
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> tuple[float, float, float] | None:
    """Invert ``aerial_project_point`` for a known world height ``z``."""
    focal_px = float(settings["c"]) / pixel_size_mm
    principal_x = float(settings["image_width"]) / 2.0 + ppa_x_mm / pixel_size_mm
    principal_y = float(settings["image_height"]) / 2.0 - ppa_y_mm / pixel_size_mm
    # From projection: px = W - (f * cam_x / cam_z + principal_x)
    #                 py = f * cam_y / cam_z + principal_y
    u = (float(settings["image_width"]) - px) - principal_x
    v = py - principal_y
    # cam_x / cam_z = u/f ; cam_y / cam_z = v/f ; cam = R @ (X - C)
    # Let d = X - C, cam = R d, with d_z known via z - C_z... solve linearly.
    R = np.array(
        [
            [image_meta["e00"], image_meta["e01"], image_meta["e02"]],
            [image_meta["e10"], image_meta["e11"], image_meta["e12"]],
            [image_meta["e20"], image_meta["e21"], image_meta["e22"]],
        ],
        dtype=np.float64,
    )
    C = np.array([image_meta["x"], image_meta["y"], image_meta["z"]], dtype=np.float64)
    # cam_x = (u/f) cam_z, cam_y = (v/f) cam_z
    # R @ (X-C) = cam, X=(x,y,z) with z fixed → two unknowns x,y
    # Equivalently: R[:,0]*dx + R[:,1]*dy + R[:,2]*dz = cam
    # and cam_x - (u/f) cam_z = 0, cam_y - (v/f) cam_z = 0
    dz = z - C[2]
    f = focal_px
    # Let cam = a * [u, v, f] with a = cam_z / f  (direction in camera frame)
    # Then R (X-C) = a [u,v,f], so X-C = a R^{-1} [u,v,f]
    # z component fixes a: (Rinv @ dir)_z * a = dz
    try:
        Rinv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        return None
    direction_cam = np.array([u, v, f], dtype=np.float64)
    direction_world = Rinv @ direction_cam
    if abs(direction_world[2]) < 1e-9:
        return None
    a = dz / direction_world[2]
    # cam_z should be negative (in front of camera); a*f = cam_z
    if a * f >= -1e-6:
        return None
    delta = a * direction_world
    X = C + delta
    return float(X[0]), float(X[1]), float(z)


def clip_structure_to_view(
    nodes_xyz_crs: np.ndarray,
    edges: np.ndarray,
    view: ImageView,
    city_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project CRS graph to the view and clip; return pixel nodes/edges/kinds."""
    mp = _tools()
    city_dir = Path(city_dir)
    settings = mp.load_json(city_dir / "settings.json")
    image_meta = settings[view.image_id]
    pixel_size_mm = mp.aerial_pixel_size_mm(city_dir, settings, None)
    ppa_x_mm, ppa_y_mm = mp.principal_point_offsets_mm(city_dir, settings)

    pix_nodes = []
    index_map: dict[int, int] = {}
    for i, node in enumerate(nodes_xyz_crs):
        projected = mp.aerial_project_point(
            (float(node[0]), float(node[1]), float(node[2])),
            image_meta,
            settings,
            pixel_size_mm,
            ppa_x_mm,
            ppa_y_mm,
        )
        if projected is None:
            continue
        x = (projected[0] - view.crop_left) * view.scale
        y = (projected[1] - view.crop_top) * view.scale
        index_map[i] = len(pix_nodes)
        pix_nodes.append([x, y])
    if not pix_nodes:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros((0,), dtype=np.int8),
        )
    pix_nodes_arr = np.asarray(pix_nodes, dtype=np.float32)
    pix_edges = []
    for a, b in edges:
        if int(a) in index_map and int(b) in index_map:
            pix_edges.append([index_map[int(a)], index_map[int(b)]])
    edges_arr = np.asarray(pix_edges, dtype=np.int64) if pix_edges else np.zeros((0, 2), dtype=np.int64)
    return clip_graph_to_tile(
        pix_nodes_arr,
        edges_arr,
        width=float(view.image_size),
        height=float(view.image_size),
    )


def render_corner_heatmaps(
    nodes_xy: np.ndarray,
    node_kind: np.ndarray,
    image_size: int,
    sigma: float = 2.0,
) -> np.ndarray:
    """Return ``(2, H, W)`` float32 heatmaps: channel0=interior, channel1=boundary."""
    heat = np.zeros((2, image_size, image_size), dtype=np.float32)
    if len(nodes_xy) == 0:
        return heat
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    for (x, y), kind in zip(nodes_xy, node_kind):
        ch = NODE_BOUNDARY if int(kind) == NODE_BOUNDARY else NODE_INTERIOR
        # NODE_INTERIOR=0, NODE_BOUNDARY=1 — matches channel index
        d2 = (xx - float(x)) ** 2 + (yy - float(y)) ** 2
        blob = np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)
        heat[ch] = np.maximum(heat[ch], blob)
    return heat
