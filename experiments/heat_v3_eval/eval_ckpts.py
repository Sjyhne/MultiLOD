"""Compare heat_adapted checkpoints on the fixed 42-tile MB val subset.

Same decode as the v2 viz note (peak/edge/topk/nms/rel_frac), plus an
edge-threshold sweep so under-connected edge heads are visible. COG-only 2D.

Example::

    PYTHONPATH=. python experiments/heat_v3_eval/eval_ckpts.py \
        --ckpt v1=baselines/lod2/heat_adapted/checkpoints/run_gpu_mb/best.pt \
        --ckpt v2=baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v2/best.pt \
        --ckpt v3=baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v3/best.pt \
        --overlay-ckpt v3 --overlay-dir /tmp/heat-v3-overlays --out results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from baselines.common.metrics import edge_detection, match_nodes, node_detection, roof_graph_metrics
from baselines.lod2.heat_adapted.model import HeatAdaptedNet
from experiments.heat_decode_sweep.sweep_decode import _interior_gt, _micro_f1, decode_setting

OVERLAY_IDS = [
    "38448", "809541", "814258", "23144", "38178", "38295",
    "38361", "38397", "54382", "814244", "38486", "38507",
]


def _find_files(cache_dir: Path, building_ids: set[str]) -> dict[str, str]:
    """building_id -> tile file, scanning the cache once."""
    found: dict[str, str] = {}
    for path in sorted(cache_dir.glob("*.pt")):
        if len(found) == len(building_ids):
            break
        sample = torch.load(path, map_location="cpu", weights_only=False)
        bid = str(sample.get("building_id"))
        if bid in building_ids and bid not in found:
            found[bid] = path.name
    return found


def _load_model(path: Path, device: torch.device) -> tuple[HeatAdaptedNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    size = int(ckpt.get("args", {}).get("image_size", 256))
    # v1 ckpts predate the edge geometry features: skip silently via strict load.
    model = HeatAdaptedNet(image_size=size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def _score_tile(model, packed, decode, dist):
    corners, edges, thr = decode_setting(model, packed["heat"], packed["feat"], **decode)
    m = roof_graph_metrics(corners, edges, packed["gt_nodes"], packed["gt_edges"], dist_thresh=dist)
    matches, _ = match_nodes(corners, packed["gt_nodes"], dist)
    nd = node_detection(corners, packed["gt_nodes"], dist)
    ed = edge_detection(edges, packed["gt_edges"], matches)
    row = {
        "building_id": packed["building_id"],
        "n_buildings_in_crop": packed["n_buildings_in_crop"],
        "n_pred_nodes": int(len(corners)),
        "n_gt_nodes": int(len(packed["gt_nodes"])),
        "n_pred_edges": int(len(edges)),
        "n_gt_edges": int(len(packed["gt_edges"])),
        "node_f1": m["node_f1"],
        "edge_f1": m["edge_f1"],
        "node_precision": m["node_precision"],
        "node_recall": m["node_recall"],
        "edge_precision": m["edge_precision"],
        "edge_recall": m["edge_recall"],
        "node_tp": nd["tp"], "node_fp": nd["fp"], "node_fn": nd["fn"],
        "edge_tp": ed["tp"], "edge_fp": ed["fp"], "edge_fn": ed["fn"],
    }
    return row, corners, edges


def _summarise(rows: list[dict]) -> dict:
    node_m, edge_m = _micro_f1(rows, "node"), _micro_f1(rows, "edge")
    return {
        "micro_node_f1": node_m["f1"],
        "micro_edge_f1": edge_m["f1"],
        "micro_node_precision": node_m["precision"],
        "micro_node_recall": node_m["recall"],
        "micro_edge_precision": edge_m["precision"],
        "micro_edge_recall": edge_m["recall"],
        "mean_pred_nodes": float(np.mean([r["n_pred_nodes"] for r in rows])),
        "mean_gt_nodes": float(np.mean([r["n_gt_nodes"] for r in rows])),
        "mean_pred_edges": float(np.mean([r["n_pred_edges"] for r in rows])),
        "mean_gt_edges": float(np.mean([r["n_gt_edges"] for r in rows])),
    }


def _side_by_side(image, gt_nodes, gt_edges, pred_nodes, pred_edges, title, scale=2) -> Image.Image:
    arr = (image.numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    base = Image.fromarray(arr).convert("RGB").resize(
        (arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC
    )

    def panel(nodes, edges, color):
        img = base.copy()
        draw = ImageDraw.Draw(img)
        for a, b in edges:
            if a < len(nodes) and b < len(nodes):
                draw.line((*(nodes[a] * scale), *(nodes[b] * scale)), fill=color, width=2)
        for x, y in nodes:
            r = 3
            draw.ellipse((x * scale - r, y * scale - r, x * scale + r, y * scale + r), fill=color)
        return img

    left = panel(np.asarray(gt_nodes), np.asarray(gt_edges).reshape(-1, 2), (40, 220, 90))
    right = panel(np.asarray(pred_nodes), pred_edges, (255, 70, 70))
    canvas = Image.new("RGB", (left.width * 2 + 4, left.height + 28), (20, 20, 20))
    canvas.paste(left, (0, 28))
    canvas.paste(right, (left.width + 4, 28))
    d = ImageDraw.Draw(canvas)
    d.text((6, 6), title[:150], fill=(240, 240, 240))
    return canvas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--cache-dir", type=Path, default=Path("baselines/lod2/heat_adapted/cache/val_full_all_mb"))
    ap.add_argument("--subset", type=Path, default=Path("experiments/heat_decode_sweep/results/subset.json"))
    ap.add_argument("--peak", type=float, default=0.35)
    ap.add_argument("--edge", type=float, default=0.85)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--nms", type=int, default=5)
    ap.add_argument("--rel-frac", type=float, default=0.0)
    ap.add_argument("--edge-sweep", type=float, nargs="*", default=[0.5, 0.65, 0.75, 0.85, 0.9])
    ap.add_argument("--dist-thresh-px", type=float, default=5.0)
    ap.add_argument(
        "--tune",
        action="store_true",
        help="Also grid peak/edge per ckpt (score = 0.55 nF1 + 0.45 eF1, same subset) for a calibration-fair compare.",
    )
    ap.add_argument(
        "--overlay-tuned",
        action="store_true",
        help="Draw overlays with the tuned decode of --overlay-ckpt instead of the fixed decode.",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overlay-ckpt", default=None, help="name of --ckpt to draw overlays for")
    ap.add_argument("--overlay-dir", type=Path, default=None)
    ap.add_argument("--overlay-ids", nargs="*", default=OVERLAY_IDS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    subset = json.loads(args.subset.read_text())["samples"]
    files = {s["building_id"]: s["file"] for s in subset}
    score_ids = [s["building_id"] for s in subset]
    extra = {i for i in args.overlay_ids if i not in files}
    if extra:
        files.update(_find_files(args.cache_dir, extra))
    decode = dict(
        peak_thresh=args.peak, edge_thresh=args.edge, topk=args.topk,
        nms_kernel=args.nms, rel_frac=args.rel_frac,
    )

    results: dict[str, dict] = {}
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        model, ckpt = _load_model(Path(path), device)
        meta = {"checkpoint": path, "epoch": ckpt.get("epoch"), "val_loss": ckpt.get("val_loss")}
        samples = {}
        with torch.no_grad():
            for bid in sorted(set(score_ids) | set(args.overlay_ids)):
                if bid not in files:
                    continue
                s = torch.load(args.cache_dir / files[bid], map_location="cpu", weights_only=False)
                gt_nodes, gt_edges = _interior_gt(s)
                out = model(s["image"].unsqueeze(0).to(device))
                samples[bid] = {
                    "building_id": bid,
                    "n_buildings_in_crop": int(s.get("n_buildings_in_crop", 1)),
                    "image": s["image"],
                    "gt_nodes": gt_nodes,
                    "gt_edges": gt_edges,
                    "heat": torch.sigmoid(out["junction_logits"][0]).detach(),
                    "feat": out["feat"].detach(),
                }
        rows = [_score_tile(model, samples[b], decode, args.dist_thresh_px)[0] for b in score_ids]
        entry = {**meta, "decode": decode, **_summarise(rows), "per_tile": rows}
        sweep = []
        for et in args.edge_sweep:
            d2 = {**decode, "edge_thresh": et}
            r2 = [_score_tile(model, samples[b], d2, args.dist_thresh_px)[0] for b in score_ids]
            sweep.append({"edge_thresh": et, **_summarise(r2)})
        entry["edge_sweep"] = sweep
        if args.tune:
            best_row = None
            for peak in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
                for et in (0.5, 0.65, 0.75, 0.85, 0.9):
                    d3 = {**decode, "peak_thresh": peak, "edge_thresh": et}
                    summ = _summarise([_score_tile(model, samples[b], d3, args.dist_thresh_px)[0] for b in score_ids])
                    score = 0.55 * summ["micro_node_f1"] + 0.45 * summ["micro_edge_f1"]
                    if best_row is None or score > best_row["score"]:
                        best_row = {"score": score, "decode": d3, **summ}
            entry["tuned"] = best_row
            print(
                f"  tuned {name}: peak={best_row['decode']['peak_thresh']} edge={best_row['decode']['edge_thresh']} "
                f"nF1={best_row['micro_node_f1']:.3f} eF1={best_row['micro_edge_f1']:.3f} "
                f"pred n/e={best_row['mean_pred_nodes']:.0f}/{best_row['mean_pred_edges']:.0f}",
                flush=True,
            )
        results[name] = entry
        print(
            f"{name}: epoch={meta['epoch']} val={meta['val_loss']} "
            f"nF1={entry['micro_node_f1']:.3f} eF1={entry['micro_edge_f1']:.3f} "
            f"pred n/e={entry['mean_pred_nodes']:.0f}/{entry['mean_pred_edges']:.0f}",
            flush=True,
        )

        if args.overlay_ckpt == name and args.overlay_dir is not None:
            args.overlay_dir.mkdir(parents=True, exist_ok=True)
            entry["overlays"] = []
            ov_decode = entry["tuned"]["decode"] if (args.overlay_tuned and "tuned" in entry) else decode
            entry["overlay_decode"] = ov_decode
            for bid in args.overlay_ids:
                if bid not in samples:
                    continue
                row, corners, edges = _score_tile(model, samples[bid], ov_decode, args.dist_thresh_px)
                title = (
                    f"{name} {bid} peak={ov_decode['peak_thresh']} edge={ov_decode['edge_thresh']} "
                    f"topk={args.topk} nms={args.nms} | "
                    f"nF1={row['node_f1']:.2f} eF1={row['edge_f1']:.2f} "
                    f"pred {row['n_pred_nodes']}/{row['n_pred_edges']} vs GT {row['n_gt_nodes']}/{row['n_gt_edges']}"
                )
                img = _side_by_side(
                    samples[bid]["image"], samples[bid]["gt_nodes"], samples[bid]["gt_edges"],
                    corners, edges, title,
                )
                path_out = args.overlay_dir / f"sandvika_fg14588__{bid}.png"
                img.save(path_out)
                entry["overlays"].append({"path": str(path_out), **row})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
