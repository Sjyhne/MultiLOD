"""Package a MultiLOD building subset into LIMAP-ready images + COLMAP + COPC depth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
_TOOLS = _REPO_ROOT / "tools"
# Prefer absolute inserts so `python baselines/lod2/limap/export_scene.py` works
# without an external PYTHONPATH.
for path in (_TOOLS, _HERE, _REPO_ROOT / "baselines" / "common"):
    path_s = str(path)
    if path_s not in sys.path:
        sys.path.insert(0, path_s)

from multilod_project import (  # noqa: E402
    aerial_pixel_size_mm,
    find_aerial_image_path,
    load_building,
    load_json,
    principal_point_offsets_mm,
    project_rings_aerial,
    resolve_city,
)

from colmap_export import (  # noqa: E402
    ViewPose,
    adjust_intrinsics_for_crop,
    crop_window_for_outline,
    multilod_to_colmap_pose,
    pinhole_from_settings,
    score_views_for_building,
    verify_projection_consistency,
    write_colmap_text_model,
)
from copc_support import (  # noqa: E402
    building_xy_bbox,
    load_copc_crop,
    write_depth_maps,
)


def _save_rgb_crop(cog_path: Path, crop: tuple[int, int, int, int], out_path: Path) -> None:
    left, top, right, bottom = crop
    with Image.open(cog_path) as src:
        tile = src.crop((left, top, right, bottom)).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tile.save(out_path, format="PNG")


def export_building_scene(
    city_root: Path,
    building_id: str,
    output_dir: Path,
    *,
    image_ids: list[str] | None = None,
    min_fraction: float = 0.5,
    pad_px: int = 256,
    max_crop_side: int = 2048,
    use_copc: bool = True,
    copc_query_resolution: float = 0.25,
    copc_max_points: int = 200_000,
    seed_points_in_model: int = 20_000,
    pixel_size_mm: float | None = None,
) -> dict[str, Any]:
    settings = load_json(city_root / "settings.json")
    outline, _structure = load_building(city_root, building_id, relative=False)

    if image_ids:
        scored = [(iid, 1.0) for iid in image_ids]
    else:
        scored = score_views_for_building(
            city_root,
            settings,
            outline,
            pixel_size_mm=pixel_size_mm,
            min_fraction=min_fraction,
        )
    if not scored:
        raise SystemExit(
            f"No overlapping COGs for building {building_id} at "
            f"min_fraction={min_fraction}"
        )

    pixel = aerial_pixel_size_mm(city_root, settings, pixel_size_mm)
    ppa_x, ppa_y = principal_point_offsets_mm(city_root, settings)
    K_full = pinhole_from_settings(city_root, settings, pixel_size_mm=pixel)

    images_dir = output_dir / "images"
    sparse_dir = output_dir / "sparse"
    depth_dir = output_dir / "depth"
    images_dir.mkdir(parents=True, exist_ok=True)

    image_names: list[str] = []
    poses: list[ViewPose] = []
    intrinsics = []
    crops_meta: dict[str, Any] = {}

    from multilod_project import primary_outline_rings

    rings, _ = primary_outline_rings(outline)

    for image_id, frac in scored:
        cog = find_aerial_image_path(city_root, image_id)
        projected = project_rings_aerial(
            rings, settings[image_id], settings, pixel, ppa_x, ppa_y
        )
        crop = crop_window_for_outline(
            projected,
            K_full.width,
            K_full.height,
            pad_px=pad_px,
            max_side=max_crop_side,
        )
        name = f"{image_id}.png"
        _save_rgb_crop(cog, crop, images_dir / name)

        pose = multilod_to_colmap_pose(settings[image_id])
        pose = ViewPose(
            image_id=image_id,
            R_cv=pose.R_cv,
            t_cv=pose.t_cv,
            center=pose.center,
        )
        K_crop = adjust_intrinsics_for_crop(K_full, crop)

        image_names.append(name)
        poses.append(pose)
        intrinsics.append(K_crop)
        crops_meta[image_id] = {
            "file_name": name,
            "in_frame_fraction": frac,
            "crop_left_top_right_bottom": list(crop),
            "intrinsics": {
                "fx": K_crop.fx,
                "fy": K_crop.fy,
                "cx": K_crop.cx,
                "cy": K_crop.cy,
                "width": K_crop.width,
                "height": K_crop.height,
            },
        }

    # Optional COPC supporting points + depth
    points_xyz = None
    point_colors = None
    copc_meta: dict[str, Any] = {"used": False}
    if use_copc:
        bbox = building_xy_bbox(outline, pad_m=20.0)
        xyz, colors = load_copc_crop(
            city_root,
            bbox,
            query_resolution=copc_query_resolution,
            max_points=copc_max_points,
        )
        copc_meta = {
            "used": True,
            "bbox_xy": list(bbox),
            "n_points_loaded": int(len(xyz)),
            "query_resolution_m": copc_query_resolution,
            "product": "surfaceclass",
        }
        if len(xyz) > 0:
            write_depth_maps(depth_dir, image_names, poses, intrinsics, xyz)
            if seed_points_in_model > 0:
                n = min(seed_points_in_model, len(xyz))
                rng = np.random.default_rng(0)
                idx = rng.choice(len(xyz), size=n, replace=False)
                points_xyz = xyz[idx]
                point_colors = colors[idx]
                copc_meta["n_points_seeded_in_colmap"] = int(n)

    write_colmap_text_model(
        sparse_dir,
        image_names=image_names,
        poses=poses,
        intrinsics=intrinsics,
        points_xyz=points_xyz,
        point_colors=point_colors,
    )

    # Projection sanity check on outline centroid
    exterior = outline["exterior"]
    centroid = np.mean([as_xyz_safe(p) for p in exterior], axis=0)
    checks = [
        verify_projection_consistency(
            city_root,
            settings,
            image_id,
            centroid.tolist(),
            pixel_size_mm=pixel,
        )
        for image_id, _ in scored
    ]

    manifest = {
        "city": city_root.name,
        "building_id": building_id,
        "n_views": len(image_names),
        "images_dir": str(images_dir),
        "sparse_dir": str(sparse_dir),
        "depth_dir": str(depth_dir) if use_copc else None,
        "views": crops_meta,
        "copc": copc_meta,
        "projection_checks": checks,
        "heat_graphs_used": False,
        "note": (
            "Posed COGs + settings.json only. Optional surface-class COPC "
            "seeded into COLMAP points3D and rasterized to per-view depth."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def as_xyz_safe(point: list[float]) -> np.ndarray:
    from multilod_project import as_xyz

    return np.asarray(as_xyz(point), dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export MultiLOD building views for LIMAP"
    )
    p.add_argument("--root", type=Path, default=_REPO_ROOT / "dataset")
    p.add_argument("--city", type=str, default="bergen")
    p.add_argument("--building-id", type=str, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--image-ids",
        nargs="*",
        default=None,
        help="Optional explicit image ids; default = overlapping relevant COGs",
    )
    p.add_argument("--min-fraction", type=float, default=0.5)
    p.add_argument("--pad-px", type=int, default=256)
    p.add_argument("--max-crop-side", type=int, default=2048)
    p.add_argument("--no-copc", action="store_true")
    p.add_argument("--copc-query-resolution", type=float, default=0.25)
    p.add_argument("--copc-max-points", type=int, default=200_000)
    p.add_argument("--seed-points", type=int, default=20_000)
    p.add_argument("--pixel-size-mm", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    city_root = resolve_city(args.root.resolve(), args.city)
    manifest = export_building_scene(
        city_root,
        args.building_id,
        args.output_dir.resolve(),
        image_ids=args.image_ids,
        min_fraction=args.min_fraction,
        pad_px=args.pad_px,
        max_crop_side=args.max_crop_side,
        use_copc=not args.no_copc,
        copc_query_resolution=args.copc_query_resolution,
        copc_max_points=args.copc_max_points,
        seed_points_in_model=args.seed_points,
        pixel_size_mm=args.pixel_size_mm,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
