"""Micro-F1 on every tile in a val cache directory (e.g. 1,448 Sandvika MB tiles)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baselines.common.metrics import edge_detection, match_nodes, node_detection, roof_graph_metrics
from baselines.lod2.heat_adapted.model import HeatAdaptedNet
from experiments.heat_decode_sweep.sweep_decode import _interior_gt, decode_setting


def _load_model(path: Path, device: torch.device) -> tuple[HeatAdaptedNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = HeatAdaptedNet.from_checkpoint(ckpt, device=device)
    model.eval()
    return model, ckpt


def _summarise(rows: list[dict]) -> dict:
    n_tp = sum(r["node_tp"] for r in rows)
    n_fp = sum(r["node_fp"] for r in rows)
    n_fn = sum(r["node_fn"] for r in rows)
    e_tp = sum(r["edge_tp"] for r in rows)
    e_fp = sum(r["edge_fp"] for r in rows)
    e_fn = sum(r["edge_fn"] for r in rows)
    n_prec = 1.0 if (n_tp + n_fp) == 0 else n_tp / (n_tp + n_fp)
    n_rec = 1.0 if (n_tp + n_fn) == 0 else n_tp / (n_tp + n_fn)
    n_f1 = 0.0 if (n_prec + n_rec) == 0 else 2.0 * n_prec * n_rec / (n_prec + n_rec)
    e_prec = 1.0 if (e_tp + e_fp) == 0 else e_tp / (e_tp + e_fp)
    e_rec = 1.0 if (e_tp + e_fn) == 0 else e_tp / (e_tp + e_fn)
    e_f1 = 0.0 if (e_prec + e_rec) == 0 else 2.0 * e_prec * e_rec / (e_prec + e_rec)
    return {
        "n_tiles": len(rows),
        "micro_node_f1": n_f1,
        "micro_edge_f1": e_f1,
        "micro_node_precision": n_prec,
        "micro_node_recall": n_rec,
        "micro_edge_precision": e_prec,
        "micro_edge_recall": e_rec,
        "mean_pred_nodes": float(np.mean([r["n_pred_nodes"] for r in rows])),
        "mean_gt_nodes": float(np.mean([r["n_gt_nodes"] for r in rows])),
        "mean_pred_edges": float(np.mean([r["n_pred_edges"] for r in rows])),
        "mean_gt_edges": float(np.mean([r["n_gt_edges"] for r in rows])),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--peak", type=float, default=0.30)
    ap.add_argument("--edge", type=float, default=0.50)
    ap.add_argument("--topk", type=int, default=350)
    ap.add_argument("--nms", type=int, default=5)
    ap.add_argument("--rel-frac", type=float, default=0.0)
    ap.add_argument("--crossing-nms", action="store_true")
    ap.add_argument("--dist-thresh-px", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None, help="Debug: score first N tiles only.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    decode = dict(
        peak_thresh=args.peak,
        edge_thresh=args.edge,
        topk=args.topk,
        nms_kernel=args.nms,
        rel_frac=args.rel_frac,
        crossing_nms=args.crossing_nms,
    )
    paths = sorted(args.cache_dir.glob("*.pt"))
    if args.limit is not None:
        paths = paths[: int(args.limit)]

    results: dict[str, dict] = {}
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        model, ckpt = _load_model(Path(path), device)
        rows: list[dict] = []
        with torch.no_grad():
            for p in paths:
                s = torch.load(p, map_location="cpu", weights_only=False)
                gt_nodes, gt_edges = _interior_gt(s)
                out = model(s["image"].unsqueeze(0).to(device))
                heat = torch.sigmoid(out["junction_logits"][0]).detach()
                feat = out["feat"].detach()
                corners, edges, _ = decode_setting(model, heat, feat, **decode)
                dist = float(args.dist_thresh_px)
                m = roof_graph_metrics(corners, edges, gt_nodes, gt_edges, dist_thresh=dist)
                matches, _ = match_nodes(corners, gt_nodes, dist)
                nd = node_detection(corners, gt_nodes, dist)
                ed = edge_detection(edges, gt_edges, matches)
                rows.append(
                    {
                        "file": p.name,
                        "building_id": str(s.get("building_id", "")),
                        "n_pred_nodes": int(len(corners)),
                        "n_gt_nodes": int(len(gt_nodes)),
                        "n_pred_edges": int(len(edges)),
                        "n_gt_edges": int(len(gt_edges)),
                        "node_f1": m["node_f1"],
                        "edge_f1": m["edge_f1"],
                        "node_tp": nd["tp"],
                        "node_fp": nd["fp"],
                        "node_fn": nd["fn"],
                        "edge_tp": ed["tp"],
                        "edge_fp": ed["fp"],
                        "edge_fn": ed["fn"],
                    }
                )
        entry = {
            "checkpoint": path,
            "epoch": ckpt.get("epoch"),
            "val_loss": ckpt.get("val_loss"),
            "decode": decode,
            **_summarise(rows),
        }
        results[name] = entry
        print(
            f"{name}: tiles={entry['n_tiles']} nF1={entry['micro_node_f1']:.4f} eF1={entry['micro_edge_f1']:.4f} "
            f"pred n/e={entry['mean_pred_nodes']:.1f}/{entry['mean_pred_edges']:.1f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())