"""Export MultiLOD aerial poses to a COLMAP PINHOLE sparse model.

MultiLOD ``aerial_project_point`` uses camera axes where looking-forward has
negative ``cam_z``, and flips image-x::

    px = W - (f * cam_x / cam_z + cx_ml)
    py = f * cam_y / cam_z + cy_ml

OpenCV / COLMAP expects +Z forward. The conversion used here is::

    R_cv = diag(1, -1, -1) @ R_ml
    cx_cv = W - cx_ml
    cy_cv = cy_ml

so exported RGB crops do **not** need a horizontal flip.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS = _REPO_ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from multilod_project import (  # noqa: E402
    aerial_pixel_size_mm,
    aerial_project_point,
    as_xyz,
    find_aerial_image_path,
    load_json,
    principal_point_offsets_mm,
    project_rings_aerial,
    resolve_city,
)


AXIS_CONVERT = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class ViewIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    # MultiLOD principal point before COLMAP x-flip adjustment
    cx_ml: float
    cy_ml: float


@dataclass(frozen=True)
class ViewPose:
    image_id: str
    R_cv: np.ndarray  # (3, 3) world→camera OpenCV
    t_cv: np.ndarray  # (3,)  x_cam = R @ X + t
    center: np.ndarray  # (3,) camera center in world


def rotation_matrix_ml(image_meta: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            [image_meta["e00"], image_meta["e01"], image_meta["e02"]],
            [image_meta["e10"], image_meta["e11"], image_meta["e12"]],
            [image_meta["e20"], image_meta["e21"], image_meta["e22"]],
        ],
        dtype=np.float64,
    )


def multilod_to_colmap_pose(image_meta: dict[str, float]) -> ViewPose:
    R_ml = rotation_matrix_ml(image_meta)
    C = np.array(
        [image_meta["x"], image_meta["y"], image_meta["z"]], dtype=np.float64
    )
    R_cv = AXIS_CONVERT @ R_ml
    t_cv = -R_cv @ C
    return ViewPose(
        image_id="",
        R_cv=R_cv,
        t_cv=t_cv,
        center=C,
    )


def pinhole_from_settings(
    city_root: Path,
    settings: dict[str, Any],
    *,
    pixel_size_mm: float | None = None,
) -> ViewIntrinsics:
    pixel = aerial_pixel_size_mm(city_root, settings, pixel_size_mm)
    ppa_x, ppa_y = principal_point_offsets_mm(city_root, settings)
    width = int(settings["image_width"])
    height = int(settings["image_height"])
    focal = float(settings["c"]) / float(pixel)
    cx_ml = width / 2.0 + float(ppa_x) / float(pixel)
    cy_ml = height / 2.0 - float(ppa_y) / float(pixel)
    return ViewIntrinsics(
        fx=focal,
        fy=focal,
        cx=width - cx_ml,
        cy=cy_ml,
        width=width,
        height=height,
        cx_ml=cx_ml,
        cy_ml=cy_ml,
    )


def world_to_cam_cv(point: np.ndarray, pose: ViewPose) -> np.ndarray:
    return pose.R_cv @ np.asarray(point, dtype=np.float64) + pose.t_cv


def project_colmap(
    point_xyz: Sequence[float],
    pose: ViewPose,
    K: ViewIntrinsics,
) -> tuple[float, float, float] | None:
    """Project world point with COLMAP PINHOLE; returns (u, v, depth) or None."""
    cam = world_to_cam_cv(point_xyz, pose)
    if cam[2] <= 1e-6:
        return None
    u = K.fx * cam[0] / cam[2] + K.cx
    v = K.fy * cam[1] / cam[2] + K.cy
    return float(u), float(v), float(cam[2])


def score_views_for_building(
    city_root: Path,
    settings: dict[str, Any],
    outline: dict[str, Any],
    *,
    pixel_size_mm: float | None = None,
    min_fraction: float = 0.5,
) -> list[tuple[str, float]]:
    """Return ``(image_id, in_frame_fraction)`` sorted by fraction desc."""
    from multilod_project import inside_fraction, primary_outline_rings

    pixel = aerial_pixel_size_mm(city_root, settings, pixel_size_mm)
    ppa_x, ppa_y = principal_point_offsets_mm(city_root, settings)
    rings, _ = primary_outline_rings(outline)
    width = int(settings["image_width"])
    height = int(settings["image_height"])
    scored: list[tuple[str, float]] = []
    for image_id in settings.get("relevant_image_ids") or []:
        if image_id not in settings:
            continue
        try:
            find_aerial_image_path(city_root, image_id)
        except SystemExit:
            continue
        projected = project_rings_aerial(
            rings, settings[image_id], settings, pixel, ppa_x, ppa_y
        )
        frac = inside_fraction(projected, width, height)
        if frac >= min_fraction:
            scored.append((image_id, float(frac)))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def crop_window_for_outline(
    projected_rings: list[list[tuple[float, float]]],
    full_w: int,
    full_h: int,
    *,
    pad_px: int = 128,
    max_side: int | None = 2048,
) -> tuple[int, int, int, int]:
    """Axis-aligned crop ``(left, top, right, bottom)`` in full-res pixels."""
    xs = [p[0] for ring in projected_rings for p in ring]
    ys = [p[1] for ring in projected_rings for p in ring]
    if not xs:
        raise ValueError("No projected outline points for crop")
    left = max(0, int(np.floor(min(xs))) - pad_px)
    top = max(0, int(np.floor(min(ys))) - pad_px)
    right = min(full_w, int(np.ceil(max(xs))) + pad_px)
    bottom = min(full_h, int(np.ceil(max(ys))) + pad_px)
    # Grow to square-ish manageable tile if requested.
    if max_side is not None:
        w = right - left
        h = bottom - top
        side = max(w, h)
        if side > max_side:
            cx = (left + right) / 2.0
            cy = (top + bottom) / 2.0
            half = max_side / 2.0
            left = int(max(0, np.floor(cx - half)))
            top = int(max(0, np.floor(cy - half)))
            right = int(min(full_w, left + max_side))
            bottom = int(min(full_h, top + max_side))
            left = max(0, right - max_side)
            top = max(0, bottom - max_side)
    if right - left < 32 or bottom - top < 32:
        raise ValueError(f"Degenerate crop {(left, top, right, bottom)}")
    return left, top, right, bottom


def write_colmap_text_model(
    sparse_dir: Path,
    *,
    image_names: Sequence[str],
    poses: Sequence[ViewPose],
    intrinsics: Sequence[ViewIntrinsics],
    points_xyz: np.ndarray | None = None,
    point_colors: np.ndarray | None = None,
) -> Path:
    """Write a pycolmap 4.x Reconstruction (rig/frame/camera per image)."""
    import pycolmap

    sparse_dir.mkdir(parents=True, exist_ok=True)
    recon = pycolmap.Reconstruction()

    for idx, (name, pose, K) in enumerate(
        zip(image_names, poses, intrinsics, strict=True), start=1
    ):
        cam = pycolmap.Camera(
            camera_id=idx,
            model="PINHOLE",
            width=K.width,
            height=K.height,
            params=[float(K.fx), float(K.fy), float(K.cx), float(K.cy)],
        )
        cam.has_prior_focal_length = True
        recon.add_camera(cam)

        rig = pycolmap.Rig(rig_id=idx)
        rig.add_ref_sensor(cam.sensor_id)
        recon.add_rig(rig)

        pose_mat = np.concatenate(
            [pose.R_cv.astype(np.float64), pose.t_cv.reshape(3, 1)], axis=1
        )
        frame = pycolmap.Frame(
            frame_id=idx,
            rig_id=idx,
            rig_from_world=pycolmap.Rigid3d(pose_mat),
        )
        image = pycolmap.Image(
            name=name,
            camera_id=idx,
            image_id=idx,
            frame_id=idx,
        )
        frame.add_data_id(image.data_id)
        recon.add_frame(frame)
        recon.add_image(image)
        recon.register_frame(idx)

    if points_xyz is not None and len(points_xyz) > 0:
        colors = point_colors
        if colors is None:
            colors = np.full((len(points_xyz), 3), 128, dtype=np.uint8)
        for i, xyz in enumerate(points_xyz):
            # Track-less supporting points: scene extents / viz anchors.
            # Geometry-guided fitting uses per-view depth from COPC.
            recon.add_point3D(
                np.asarray(xyz, dtype=np.float64),
                pycolmap.Track(),
                np.asarray(colors[i][:3], dtype=np.uint8),
            )

    recon.write_text(sparse_dir)
    recon.write(sparse_dir)
    meta = {
        "n_images": len(image_names),
        "n_points3d": 0 if points_xyz is None else int(len(points_xyz)),
        "image_names": list(image_names),
        "convention": "R_cv = diag(1,-1,-1) @ R_ml; cx_cv = W - cx_ml",
    }
    (sparse_dir / "multilod_export_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return sparse_dir


def adjust_intrinsics_for_crop(
    K: ViewIntrinsics,
    crop: tuple[int, int, int, int],
) -> ViewIntrinsics:
    left, top, right, bottom = crop
    return ViewIntrinsics(
        fx=K.fx,
        fy=K.fy,
        cx=K.cx - left,
        cy=K.cy - top,
        width=right - left,
        height=bottom - top,
        cx_ml=K.cx_ml - left,
        cy_ml=K.cy_ml - top,
    )


def verify_projection_consistency(
    city_root: Path,
    settings: dict[str, Any],
    image_id: str,
    point_xyz: Sequence[float],
    *,
    pixel_size_mm: float | None = None,
    atol: float = 1.5,
) -> dict[str, Any]:
    """Compare MultiLOD projection vs COLMAP conversion for one point."""
    pixel = aerial_pixel_size_mm(city_root, settings, pixel_size_mm)
    ppa_x, ppa_y = principal_point_offsets_mm(city_root, settings)
    ml = aerial_project_point(
        as_xyz(list(point_xyz)),
        settings[image_id],
        settings,
        pixel,
        ppa_x,
        ppa_y,
    )
    K = pinhole_from_settings(city_root, settings, pixel_size_mm=pixel)
    pose = multilod_to_colmap_pose(settings[image_id])
    pose = ViewPose(image_id=image_id, R_cv=pose.R_cv, t_cv=pose.t_cv, center=pose.center)
    cv = project_colmap(point_xyz, pose, K)
    ok = (
        ml is not None
        and cv is not None
        and abs(ml[0] - cv[0]) < atol
        and abs(ml[1] - cv[1]) < atol
    )
    return {
        "image_id": image_id,
        "multilod_uv": ml,
        "colmap_uvd": cv,
        "ok": ok,
        "atol": atol,
    }
