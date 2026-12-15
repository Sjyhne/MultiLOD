"""Quick RGB overlays for LIMAP smoke outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _load_lines_from_holistic(model_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        from limap.scene import HolisticReconstruction
    except ImportError:
        return []
    h = HolisticReconstruction()
    h.read(str(model_dir))
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for _lid, line in h.structure_recon.lines3D.items():
        lines.append(
            (np.asarray(line.start, dtype=float), np.asarray(line.end, dtype=float))
        )
    return lines


def _load_lines_from_fitted_npy(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    if not path.is_file():
        return []
    arr = np.load(path, allow_pickle=True)
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    obj = arr.item() if getattr(arr, "shape", ()) == () else arr
    if isinstance(obj, dict):
        for value in obj.values():
            for item in np.asarray(value, dtype=object).tolist():
                lines.extend(_coerce_segment(item))
        return lines
    if isinstance(obj, (list, tuple, np.ndarray)):
        for item in np.asarray(obj, dtype=object).tolist():
            lines.extend(_coerce_segment(item))
    return lines


def _coerce_segment(item) -> list[tuple[np.ndarray, np.ndarray]]:
    if item is None:
        return []
    if hasattr(item, "start") and hasattr(item, "end"):
        return [(np.asarray(item.start, float), np.asarray(item.end, float))]
    if hasattr(item, "as_array"):
        arr = np.asarray(item.as_array(), float).reshape(-1)
        if arr.size >= 6:
            return [(arr[:3], arr[3:6])]
    data = np.asarray(item, dtype=float).reshape(-1)
    if data.size >= 6:
        return [(data[:3], data[3:6])]
    return []


def project_world_to_image(
    xyz: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float] | None:
    cam = R @ xyz + t
    if cam[2] <= 1e-6:
        return None
    return float(fx * cam[0] / cam[2] + cx), float(fy * cam[1] / cam[2] + cy)


def overlay_lines_on_image(
    image_path: Path,
    lines_xyz: list[tuple[np.ndarray, np.ndarray]],
    *,
    R: np.ndarray,
    t: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    out_path: Path,
    max_lines: int = 4000,
    color=(255, 64, 64),
) -> int:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    drawn = 0
    for a, b in lines_xyz[:max_lines]:
        pa = project_world_to_image(a, R, t, fx, fy, cx, cy)
        pb = project_world_to_image(b, R, t, fx, fy, cx, cy)
        if pa is None or pb is None:
            continue
        if not (0 <= pa[0] < img.width and 0 <= pa[1] < img.height):
            continue
        if not (0 <= pb[0] < img.width and 0 <= pb[1] < img.height):
            continue
        draw.line([pa, pb], fill=color, width=2)
        drawn += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return drawn


def overlay_2d_segments(
    image_path: Path,
    segments_txt: Path,
    out_path: Path,
    *,
    max_lines: int = 4000,
) -> int:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    drawn = 0
    if segments_txt.is_file():
        for line in segments_txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            x1, y1, x2, y2 = map(float, parts[:4])
            draw.line([(x1, y1), (x2, y2)], fill=(0, 220, 255), width=2)
            drawn += 1
            if drawn >= max_lines:
                break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return drawn


def visualize_scene(
    scene_dir: Path,
    model_dir: Path,
    out_dir: Path,
    *,
    max_views: int = 4,
) -> dict:
    import pycolmap

    images_dir = scene_dir / "images"
    run_dir = model_dir.parent
    final_lines = _load_lines_from_holistic(model_dir)
    fitted = _load_lines_from_fitted_npy(run_dir / "fitted_lines3d.npy")
    # Prefer dense COPC-fitted segments for smoke overlays; merged final model
    # can be very sparse on aerial few-view scenes.
    lines = fitted if fitted else final_lines

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "n_lines_final": len(final_lines),
        "n_lines_fitted_cache": len(fitted),
        "overlay3d_source": "fitted_cache" if fitted else "final_model",
        "overlays": [],
    }
    recon = pycolmap.Reconstruction(str(model_dir))
    count = 0
    for image_id, image in recon.images.items():
        if count >= max_views:
            break
        cam = recon.cameras[image.camera_id]
        params = cam.params
        fx, fy, cx, cy = map(float, params[:4])
        cfw = image.cam_from_world()
        R = cfw.rotation.matrix()
        t = np.asarray(cfw.translation, dtype=np.float64)
        img_path = images_dir / image.name
        if not img_path.is_file():
            # Undistorted copy
            alt = run_dir / "undistorted" / "images" / image.name
            img_path = alt if alt.is_file() else img_path
        if not img_path.is_file():
            continue

        stem = Path(image.name).stem
        crop_out = out_dir / f"crop_{stem}.png"
        Image.open(img_path).convert("RGB").save(crop_out)

        overlay_out = out_dir / f"overlay3d_{stem}.png"
        drawn = overlay_lines_on_image(
            img_path,
            lines if lines else fitted,
            R=R,
            t=t,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            out_path=overlay_out,
        )

        # 2D LSD detections if present
        seg = run_dir / "frontend" / "lsd" / "segments" / f"segments_{image_id}.txt"
        if not seg.is_file():
            # deeplsd folder naming
            for det in ("lsd", "deeplsd"):
                cand = run_dir / "frontend" / det / "segments" / f"segments_{image_id}.txt"
                if cand.is_file():
                    seg = cand
                    break
        seg2d_out = out_dir / f"overlay2d_{stem}.png"
        drawn2d = overlay_2d_segments(img_path, seg, seg2d_out)

        report["overlays"].append(
            {
                "image": image.name,
                "overlay3d": str(overlay_out),
                "overlay2d": str(seg2d_out),
                "crop": str(crop_out),
                "n_segments_drawn_3d": drawn,
                "n_segments_drawn_2d": drawn2d,
            }
        )
        count += 1

    depth_dir = scene_dir / "depth"
    if depth_dir.is_dir():
        for npy in sorted(depth_dir.glob("*_depth.npy"))[:max_views]:
            depth = np.load(npy)
            finite = np.isfinite(depth)
            preview = np.zeros(depth.shape + (3,), dtype=np.uint8)
            if finite.any():
                vals = depth[finite]
                lo, hi = np.percentile(vals, [5, 95])
                norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
                grey = (norm * 255).astype(np.uint8)
                preview[...] = grey[..., None]
                preview[~finite] = 0
            out = out_dir / f"depth_{npy.stem.replace('_depth', '')}.png"
            Image.fromarray(preview).save(out)
            report.setdefault("depth_previews", []).append(str(out))

    (out_dir / "viz_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-views", type=int, default=4)
    args = p.parse_args()
    print(
        json.dumps(
            visualize_scene(
                args.scene_dir, args.model_dir, args.out_dir, max_views=args.max_views
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
