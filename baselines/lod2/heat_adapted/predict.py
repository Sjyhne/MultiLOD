"""Run heat_adapted inference and write official LOD2 CRS predictions.

Interior junctions only are exported (boundary nodes are crop artifacts).
Node ``z`` is lifted from the surface-class point cloud (median in a small
neighbourhood) minus ``ground_reference_z``.

Usage::

    PYTHONPATH=. python baselines/lod2/heat_adapted/predict.py \
        --checkpoint baselines/lod2/heat_adapted/checkpoints/run1/best.pt \
        --split val --output baselines/lod2/heat_adapted/predictions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from baselines.common.data import iter_split_buildings, load_roof_structure
from baselines.common.pointcloud import list_surfaceclass_tiles, load_points_in_bbox
from baselines.common.projection import ImageView, build_image_view
from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR
from baselines.lod2.heat_adapted.geometry import aerial_unproject_to_z, full_image_xy_from_crop
from baselines.lod2.heat_adapted.model import HeatAdaptedNet, nms_peaks


def _tools():
    root = Path(__file__).resolve().parents[3] / "tools"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import multilod_project as mp

    return mp


def _lift_z_from_points(
    pts: np.ndarray,
    xy: np.ndarray,
    *,
    radius_m: float = 0.75,
) -> float | None:
    """Median DSM height near ``xy`` from an already-loaded point crop."""
    if len(xy) == 0 or len(pts) == 0:
        return None
    x, y = float(xy[0]), float(xy[1])
    d2 = (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2
    keep = d2 <= radius_m * radius_m
    if not keep.any():
        keep = d2 <= (radius_m * 2) ** 2
    if not keep.any():
        # nearest 16 points
        idx = np.argpartition(d2, min(16, len(d2) - 1))[:16]
        return float(np.median(pts[idx, 2]))
    return float(np.median(pts[keep, 2]))


def _score_edges(model: HeatAdaptedNet, feat: torch.Tensor, corners: torch.Tensor, thresh: float) -> list[list[int]]:
    n = corners.shape[0]
    if n < 2:
        return []
    pairs_a = []
    pairs_b = []
    index_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            # limit to geometrically plausible lengths in pixels
            if torch.linalg.norm(corners[i] - corners[j]) > 0.65 * model.image_size:
                continue
            pairs_a.append(corners[i])
            pairs_b.append(corners[j])
            index_pairs.append((i, j))
    if not pairs_a:
        return []
    logits = model.edge_logits(feat, torch.stack(pairs_a), torch.stack(pairs_b))
    probs = torch.sigmoid(logits)
    edges = []
    for p, (i, j) in zip(probs.tolist(), index_pairs):
        if p >= thresh:
            edges.append([i, j])
    return edges


def _effective_peak_thresh(heat_map: torch.Tensor, peak_thresh: float, rel_frac: float) -> float:
    """Absolute peak thresh, optionally floored by ``rel_frac * max(heat)``."""
    if rel_frac > 0:
        return max(float(peak_thresh), float(heat_map.max()) * float(rel_frac))
    return float(peak_thresh)


@torch.no_grad()
def predict_building(
    model: HeatAdaptedNet,
    city_dir: Path,
    building_id: str,
    structure: dict,
    tiles: list[Path],
    *,
    device: torch.device,
    peak_thresh: float,
    edge_thresh: float,
    topk: int = 128,
    nms_kernel: int = 5,
    rel_frac: float = 0.0,
) -> dict:
    view = build_image_view(city_dir, building_id, image_size=model.image_size)
    image = torch.from_numpy(
        np.ascontiguousarray(view.image.transpose(2, 0, 1)).astype(np.float32) / 255.0
    ).unsqueeze(0).to(device)
    out = model(image)
    logits = out["junction_logits"][0]
    heat = torch.sigmoid(logits)
    # Default decode for run_gpu_mb: absolute peak thresh (rel_frac=0). A high
    # relative floor (e.g. 0.85*max) collapses recall on multi-building crops.
    thr = _effective_peak_thresh(heat[NODE_INTERIOR], peak_thresh, rel_frac)
    interior = nms_peaks(heat[NODE_INTERIOR], threshold=thr, nms_kernel=nms_kernel, topk=topk)
    if rel_frac > 0:
        b_thr = max(peak_thresh, float(heat[NODE_BOUNDARY].max()) * 0.9)
    else:
        b_thr = peak_thresh
    _boundary = nms_peaks(heat[NODE_BOUNDARY], threshold=b_thr, nms_kernel=nms_kernel, topk=topk)

    if interior.shape[0] == 0:
        return {"nodes_xyz": [], "edges": [], "n_boundary_peaks": int(_boundary.shape[0])}

    edges_idx = _score_edges(model, out["feat"], interior, edge_thresh)

    mp = _tools()
    settings = mp.load_json(city_dir / "settings.json")
    image_meta = settings[view.image_id]
    pixel_size_mm = mp.aerial_pixel_size_mm(city_dir, settings, None)
    ppa_x_mm, ppa_y_mm = mp.principal_point_offsets_mm(city_dir, settings)
    ground = float(structure.get("ground_reference_z", 0.0))

    full_xy = full_image_xy_from_crop(view, interior.cpu().numpy())
    # No GT roof height: seed a prior plane, unproject, lift z from DSM, refine once.
    seed_z = ground + 5.0

    # One PC crop for the whole building (avoid per-node tile I/O).
    xs_seed, ys_seed = [], []
    for px, py in full_xy:
        world = aerial_unproject_to_z(
            float(px), float(py), seed_z, image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        if world is not None:
            xs_seed.append(world[0])
            ys_seed.append(world[1])
    if xs_seed:
        margin = 8.0
        bbox = (
            float(min(xs_seed) - margin),
            float(min(ys_seed) - margin),
            float(max(xs_seed) + margin),
            float(max(ys_seed) + margin),
        )
        pts = load_points_in_bbox(city_dir, bbox, tiles=tiles)
    else:
        pts = np.zeros((0, 3), dtype=np.float64)

    keep: list[int] = []
    nodes_xyz: list[list[float]] = []
    for i, (px, py) in enumerate(full_xy):
        world = aerial_unproject_to_z(
            float(px), float(py), seed_z, image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        if world is None:
            continue
        x, y, _ = world
        z_abs = _lift_z_from_points(pts, np.array([x, y]))
        if z_abs is None:
            z_abs = seed_z
        refined = aerial_unproject_to_z(
            float(px), float(py), float(z_abs), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        if refined is not None:
            x, y, _ = refined
            z2 = _lift_z_from_points(pts, np.array([x, y]))
            if z2 is not None:
                z_abs = z2
        keep.append(i)
        nodes_xyz.append([x, y, float(z_abs) - ground])

    remap = {old: new for new, old in enumerate(keep)}
    edges_idx = [[remap[a], remap[b]] for a, b in edges_idx if a in remap and b in remap]

    return {
        "nodes_xyz": nodes_xyz,
        "edges": edges_idx,
        "n_boundary_peaks": int(_boundary.shape[0]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    # Defaults from experiments/heat_decode_sweep on checkpoints/run_gpu_mb/best.pt
    parser.add_argument("--peak-thresh", type=float, default=0.35)
    parser.add_argument("--edge-thresh", type=float, default=0.85)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--nms-kernel", type=int, default=5)
    parser.add_argument(
        "--rel-frac",
        type=float,
        default=0.0,
        help="If >0, peak thresh = max(peak_thresh, rel_frac * heatmap_max). 0 = absolute only.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    image_size = int(ckpt.get("args", {}).get("image_size", 256))
    model = HeatAdaptedNet(image_size=image_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    structure_cache: dict[str, dict] = {}
    tile_cache: dict[str, list[Path]] = {}
    written = 0
    for city, building_id, city_dir in iter_split_buildings(args.split):
        if args.limit is not None and written >= args.limit:
            break
        if city not in structure_cache:
            structure_cache[city] = load_roof_structure(city_dir, relative=True)
            tile_cache[city] = list_surfaceclass_tiles(city_dir)
        try:
            pred = predict_building(
                model,
                city_dir,
                building_id,
                structure_cache[city][building_id],
                tile_cache[city],
                device=device,
                peak_thresh=args.peak_thresh,
                edge_thresh=args.edge_thresh,
                topk=args.topk,
                nms_kernel=args.nms_kernel,
                rel_frac=args.rel_frac,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"WARN {city}/{building_id}: {exc}", file=sys.stderr)
            pred = {"nodes_xyz": [], "edges": []}
        out = {k: pred[k] for k in ("nodes_xyz", "edges")}
        path = args.output / city / f"{building_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out) + "\n")
        written += 1
        if written % 10 == 0:
            print(f"... {written}", flush=True)
    print(f"Wrote {written} predictions to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
