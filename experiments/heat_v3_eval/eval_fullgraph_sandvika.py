"""Full-graph Sandvika scoring for adapted HEAT (interior + boundary nodes).

Primary metrics use the full clipped GT graph (all ``nodes_xy`` / ``edges``,
including ``NODE_BOUNDARY``) and a decode that NMS-es both heatmaps, concatenates
peaks, and scores edges over the combined node set.

Interior-only metrics are retained as a back-compat footnote (same protocol as
``eval_ckpts.py`` / ``eval_full_val.py``).

Example::

    PYTHONPATH=. python experiments/heat_v3_eval/eval_fullgraph_sandvika.py \\
        --ckpt v4a=/path/to/v4a/best.pt \\
        --ckpt v4b=/path/to/v4b/best.pt \\
        --cache-dir /path/to/val_full_all_mb \\
        --device cuda:0 --tune \\
        --out-dir /tmp/heat-fullgraph-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baselines.common.metrics import edge_detection, match_nodes, node_detection, roof_graph_metrics
from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR
from baselines.lod2.heat_adapted.model import HeatAdaptedNet
from experiments.heat_decode_sweep.sweep_decode import (
    _full_gt,
    _interior_gt,
    _micro_f1,
    decode_setting,
    decode_setting_full,
)

PEAK_GRID = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
EDGE_GRID = (0.30, 0.40, 0.50, 0.65, 0.75, 0.85, 0.90)


def _load_model(path: Path, device: torch.device) -> tuple[HeatAdaptedNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = HeatAdaptedNet.from_checkpoint(ckpt, device=device)
    model.eval()
    return model, ckpt


def _f1_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = 1.0 if tp + fp == 0 else tp / (tp + fp)
    rec = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if prec + rec == 0 else 2.0 * prec * rec / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _summarise(rows: list[dict], *, prefix: str = "") -> dict:
    node_m = _micro_f1(rows, f"{prefix}node" if prefix else "node")
    edge_m = _micro_f1(rows, f"{prefix}edge" if prefix else "edge")
    out = {
        "n_tiles": len(rows),
        "micro_node_f1": node_m["f1"],
        "micro_edge_f1": edge_m["f1"],
        "micro_node_precision": node_m["precision"],
        "micro_node_recall": node_m["recall"],
        "micro_edge_precision": edge_m["precision"],
        "micro_edge_recall": edge_m["recall"],
        "mean_pred_nodes": float(np.mean([r["n_pred_nodes"] for r in rows])) if rows else 0.0,
        "mean_gt_nodes": float(np.mean([r["n_gt_nodes"] for r in rows])) if rows else 0.0,
        "mean_pred_edges": float(np.mean([r["n_pred_edges"] for r in rows])) if rows else 0.0,
        "mean_gt_edges": float(np.mean([r["n_gt_edges"] for r in rows])) if rows else 0.0,
    }
    if rows and "n_pred_boundary" in rows[0]:
        out["mean_pred_boundary"] = float(np.mean([r["n_pred_boundary"] for r in rows]))
        out["mean_gt_boundary"] = float(np.mean([r["n_gt_boundary"] for r in rows]))
        out["mean_gt_edges_touch_boundary"] = float(
            np.mean([r["n_gt_edges_touch_boundary"] for r in rows])
        )
        out["mean_pred_edges_touch_boundary"] = float(
            np.mean([r["n_pred_edges_touch_boundary"] for r in rows])
        )
        b_tp = sum(r["boundary_node_tp"] for r in rows)
        b_fp = sum(r["boundary_node_fp"] for r in rows)
        b_fn = sum(r["boundary_node_fn"] for r in rows)
        out["micro_boundary_node"] = _f1_from_counts(b_tp, b_fp, b_fn)
    return out


def _edges_touching(edges: np.ndarray | list, kinds: np.ndarray, kind: int) -> int:
    if len(edges) == 0 or len(kinds) == 0:
        return 0
    arr = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    touch = 0
    for a, b in arr:
        a_i, b_i = int(a), int(b)
        if a_i < 0 or b_i < 0 or a_i >= len(kinds) or b_i >= len(kinds):
            continue
        if int(kinds[a_i]) == kind or int(kinds[b_i]) == kind:
            touch += 1
    return touch


def _score_full(
    model: HeatAdaptedNet,
    heat: torch.Tensor,
    feat: torch.Tensor,
    gt_nodes: np.ndarray,
    gt_edges: np.ndarray,
    gt_kinds: np.ndarray,
    decode: dict,
    dist: float,
) -> dict:
    corners, edges, thr, pred_kinds = decode_setting_full(model, heat, feat, **decode)
    m = roof_graph_metrics(corners, edges, gt_nodes, gt_edges, dist_thresh=dist)
    matches, _ = match_nodes(corners, gt_nodes, dist)
    nd = node_detection(corners, gt_nodes, dist)
    ed = edge_detection(edges, gt_edges, matches)

    gt_b = gt_nodes[gt_kinds == NODE_BOUNDARY]
    pred_b = corners[pred_kinds == NODE_BOUNDARY] if len(pred_kinds) else np.zeros((0, 2))
    bnd = node_detection(pred_b, gt_b, dist)

    return {
        "n_pred_nodes": int(len(corners)),
        "n_gt_nodes": int(len(gt_nodes)),
        "n_pred_edges": int(len(edges)),
        "n_gt_edges": int(len(gt_edges)),
        "n_pred_boundary": int((pred_kinds == NODE_BOUNDARY).sum()) if len(pred_kinds) else 0,
        "n_gt_boundary": int((gt_kinds == NODE_BOUNDARY).sum()),
        "n_gt_edges_touch_boundary": _edges_touching(gt_edges, gt_kinds, NODE_BOUNDARY),
        "n_pred_edges_touch_boundary": _edges_touching(edges, pred_kinds, NODE_BOUNDARY),
        "node_f1": m["node_f1"],
        "edge_f1": m["edge_f1"],
        "node_tp": nd["tp"],
        "node_fp": nd["fp"],
        "node_fn": nd["fn"],
        "edge_tp": ed["tp"],
        "edge_fp": ed["fp"],
        "edge_fn": ed["fn"],
        "boundary_node_tp": bnd["tp"],
        "boundary_node_fp": bnd["fp"],
        "boundary_node_fn": bnd["fn"],
        "peak_thresh_eff": thr,
    }


def _score_interior(
    model: HeatAdaptedNet,
    heat: torch.Tensor,
    feat: torch.Tensor,
    gt_nodes: np.ndarray,
    gt_edges: np.ndarray,
    decode: dict,
    dist: float,
) -> dict:
    corners, edges, thr = decode_setting(model, heat, feat, **decode)
    m = roof_graph_metrics(corners, edges, gt_nodes, gt_edges, dist_thresh=dist)
    matches, _ = match_nodes(corners, gt_nodes, dist)
    nd = node_detection(corners, gt_nodes, dist)
    ed = edge_detection(edges, gt_edges, matches)
    return {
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
        "peak_thresh_eff": thr,
    }


def _pack_tile(sample: dict, model: HeatAdaptedNet, device: torch.device) -> dict:
    image = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(image)
        heat = torch.sigmoid(out["junction_logits"][0]).detach()
        feat = out["feat"].detach()
    gt_full_n, gt_full_e, gt_kinds = _full_gt(sample)
    gt_int_n, gt_int_e = _interior_gt(sample)
    return {
        "building_id": str(sample.get("building_id", "")),
        "file": str(sample.get("_file", "")),
        "n_buildings_in_crop": int(sample.get("n_buildings_in_crop", 1)),
        "heat": heat,
        "feat": feat,
        "gt_full_nodes": gt_full_n,
        "gt_full_edges": gt_full_e,
        "gt_kinds": gt_kinds,
        "gt_int_nodes": gt_int_n,
        "gt_int_edges": gt_int_e,
    }


def _eval_packed(
    model: HeatAdaptedNet,
    packed: list[dict],
    decode: dict,
    dist: float,
    *,
    mode: str,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for p in packed:
        if mode == "full":
            row = _score_full(
                model,
                p["heat"],
                p["feat"],
                p["gt_full_nodes"],
                p["gt_full_edges"],
                p["gt_kinds"],
                decode,
                dist,
            )
        else:
            row = _score_interior(
                model,
                p["heat"],
                p["feat"],
                p["gt_int_nodes"],
                p["gt_int_edges"],
                decode,
                dist,
            )
        row["building_id"] = p["building_id"]
        row["file"] = p["file"]
        rows.append(row)
    return rows, _summarise(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument(
        "--subset",
        type=Path,
        default=Path("experiments/heat_decode_sweep/results/subset.json"),
    )
    ap.add_argument("--peak", type=float, default=0.30)
    ap.add_argument("--edge", type=float, default=0.50)
    ap.add_argument("--topk", type=int, default=350)
    ap.add_argument("--nms", type=int, default=5)
    ap.add_argument("--rel-frac", type=float, default=0.0)
    ap.add_argument("--crossing-nms", action="store_true")
    ap.add_argument("--dist-thresh-px", type=float, default=5.0)
    ap.add_argument(
        "--tune",
        action="store_true",
        help="Grid peak/edge on the 42-tile subset (score = 0.55 nF1 + 0.45 eF1), then apply to full val.",
    )
    ap.add_argument("--skip-full", action="store_true", help="Only run the 42-tile subset.")
    ap.add_argument("--full-limit", type=int, default=None, help="Debug: first N full-val tiles.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    fixed_decode = dict(
        peak_thresh=args.peak,
        edge_thresh=args.edge,
        topk=args.topk,
        nms_kernel=args.nms,
        rel_frac=args.rel_frac,
        crossing_nms=args.crossing_nms,
    )
    dist = float(args.dist_thresh_px)

    subset = json.loads(args.subset.read_text())["samples"]
    subset_files = [(s["building_id"], s["file"]) for s in subset]
    full_paths = sorted(args.cache_dir.glob("*.pt"))
    if args.full_limit is not None:
        full_paths = full_paths[: int(args.full_limit)]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {
        "protocol": {
            "primary": "full_graph",
            "dist_thresh_px": dist,
            "fixed_decode": fixed_decode,
            "footnote": "interior_only (interior GT + interior-only NMS decode)",
            "optional": ["boundary_node_f1", "edges_touching_boundary"],
        },
        "checkpoints": {},
    }

    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        print(f"=== {name}: {path} ===", flush=True)
        model, ckpt = _load_model(Path(path), device)
        meta = {
            "checkpoint": path,
            "epoch": ckpt.get("epoch"),
            "val_loss": ckpt.get("val_loss"),
        }

        # --- 42-tile subset (forward once) ---
        packed42: list[dict] = []
        for bid, fname in subset_files:
            s = torch.load(args.cache_dir / fname, map_location="cpu", weights_only=False)
            s["_file"] = fname
            packed42.append(_pack_tile(s, model, device))

        rows_full_fixed, sum_full_fixed = _eval_packed(
            model, packed42, fixed_decode, dist, mode="full"
        )
        rows_int_fixed, sum_int_fixed = _eval_packed(
            model, packed42, fixed_decode, dist, mode="interior"
        )
        print(
            f"  42 full-graph fixed: nF1={sum_full_fixed['micro_node_f1']:.4f} "
            f"eF1={sum_full_fixed['micro_edge_f1']:.4f} "
            f"bndF1={sum_full_fixed.get('micro_boundary_node', {}).get('f1', float('nan')):.4f}",
            flush=True,
        )
        print(
            f"  42 interior footnote fixed: nF1={sum_int_fixed['micro_node_f1']:.4f} "
            f"eF1={sum_int_fixed['micro_edge_f1']:.4f}",
            flush=True,
        )

        tuned_entry = None
        tuned_decode = fixed_decode
        if args.tune:
            best = None
            for peak in PEAK_GRID:
                for et in EDGE_GRID:
                    d3 = {**fixed_decode, "peak_thresh": peak, "edge_thresh": et}
                    _, summ = _eval_packed(model, packed42, d3, dist, mode="full")
                    score = 0.55 * summ["micro_node_f1"] + 0.45 * summ["micro_edge_f1"]
                    if best is None or score > best["score"]:
                        best = {"score": score, "decode": d3, **summ}
            tuned_decode = best["decode"]
            rows_tuned, sum_tuned = _eval_packed(
                model, packed42, tuned_decode, dist, mode="full"
            )
            rows_int_tuned, sum_int_tuned = _eval_packed(
                model, packed42, tuned_decode, dist, mode="interior"
            )
            tuned_entry = {
                "score": best["score"],
                "decode": tuned_decode,
                "full_graph": {**sum_tuned, "per_tile": rows_tuned},
                "interior_footnote": {**sum_int_tuned, "per_tile": rows_int_tuned},
            }
            print(
                f"  42 full-graph tuned: peak={tuned_decode['peak_thresh']} "
                f"edge={tuned_decode['edge_thresh']} "
                f"nF1={sum_tuned['micro_node_f1']:.4f} eF1={sum_tuned['micro_edge_f1']:.4f}",
                flush=True,
            )
            print(
                f"  42 interior footnote tuned: nF1={sum_int_tuned['micro_node_f1']:.4f} "
                f"eF1={sum_int_tuned['micro_edge_f1']:.4f}",
                flush=True,
            )

        subset_out = {
            **meta,
            "n_tiles": len(packed42),
            "fixed": {
                "decode": fixed_decode,
                "full_graph": {**sum_full_fixed, "per_tile": rows_full_fixed},
                "interior_footnote": {**sum_int_fixed, "per_tile": rows_int_fixed},
            },
        }
        if tuned_entry is not None:
            subset_out["tuned"] = tuned_entry

        subset_path = args.out_dir / f"eval_fullgraph_42tile_{name}.json"
        subset_path.write_text(json.dumps(subset_out, indent=2) + "\n")
        print(f"  wrote {subset_path}", flush=True)

        # --- Full 1,448-tile val ---
        full_out = None
        if not args.skip_full:
            rows_ff: list[dict] = []
            rows_ft: list[dict] = []
            rows_if: list[dict] = []
            rows_it: list[dict] = []
            for i, p in enumerate(full_paths):
                s = torch.load(p, map_location="cpu", weights_only=False)
                s["_file"] = p.name
                packed = _pack_tile(s, model, device)
                rows_ff.append(
                    {
                        **_score_full(
                            model,
                            packed["heat"],
                            packed["feat"],
                            packed["gt_full_nodes"],
                            packed["gt_full_edges"],
                            packed["gt_kinds"],
                            fixed_decode,
                            dist,
                        ),
                        "building_id": packed["building_id"],
                        "file": p.name,
                    }
                )
                rows_if.append(
                    {
                        **_score_interior(
                            model,
                            packed["heat"],
                            packed["feat"],
                            packed["gt_int_nodes"],
                            packed["gt_int_edges"],
                            fixed_decode,
                            dist,
                        ),
                        "building_id": packed["building_id"],
                        "file": p.name,
                    }
                )
                if args.tune:
                    rows_ft.append(
                        {
                            **_score_full(
                                model,
                                packed["heat"],
                                packed["feat"],
                                packed["gt_full_nodes"],
                                packed["gt_full_edges"],
                                packed["gt_kinds"],
                                tuned_decode,
                                dist,
                            ),
                            "building_id": packed["building_id"],
                            "file": p.name,
                        }
                    )
                    rows_it.append(
                        {
                            **_score_interior(
                                model,
                                packed["heat"],
                                packed["feat"],
                                packed["gt_int_nodes"],
                                packed["gt_int_edges"],
                                tuned_decode,
                                dist,
                            ),
                            "building_id": packed["building_id"],
                            "file": p.name,
                        }
                    )
                if (i + 1) % 100 == 0 or (i + 1) == len(full_paths):
                    print(f"  full {name}: {i + 1}/{len(full_paths)}", flush=True)

            sum_ff = _summarise(rows_ff)
            sum_if = _summarise(rows_if)
            print(
                f"  1448 full-graph fixed: nF1={sum_ff['micro_node_f1']:.4f} "
                f"eF1={sum_ff['micro_edge_f1']:.4f}",
                flush=True,
            )
            print(
                f"  1448 interior footnote fixed: nF1={sum_if['micro_node_f1']:.4f} "
                f"eF1={sum_if['micro_edge_f1']:.4f}",
                flush=True,
            )
            full_out = {
                **meta,
                "fixed": {
                    "decode": fixed_decode,
                    "full_graph": {**sum_ff, "per_tile": rows_ff},
                    "interior_footnote": {**sum_if, "per_tile": rows_if},
                },
            }
            if args.tune:
                sum_ft = _summarise(rows_ft)
                sum_it = _summarise(rows_it)
                print(
                    f"  1448 full-graph tuned: nF1={sum_ft['micro_node_f1']:.4f} "
                    f"eF1={sum_ft['micro_edge_f1']:.4f}",
                    flush=True,
                )
                print(
                    f"  1448 interior footnote tuned: nF1={sum_it['micro_node_f1']:.4f} "
                    f"eF1={sum_it['micro_edge_f1']:.4f}",
                    flush=True,
                )
                full_out["tuned"] = {
                    "decode": tuned_decode,
                    "full_graph": {**sum_ft, "per_tile": rows_ft},
                    "interior_footnote": {**sum_it, "per_tile": rows_it},
                }

            full_path = args.out_dir / f"eval_fullgraph_full1448_{name}.json"
            full_path.write_text(json.dumps(full_out, indent=2) + "\n")
            print(f"  wrote {full_path}", flush=True)

        # Compact summary entry (no per-tile)
        entry = {
            **meta,
            "subset_42": {
                "fixed_full_graph": {
                    k: v for k, v in sum_full_fixed.items() if k != "per_tile"
                },
                "fixed_interior_footnote": {
                    k: v for k, v in sum_int_fixed.items() if k != "per_tile"
                },
            },
        }
        if tuned_entry is not None:
            entry["subset_42"]["tuned_full_graph"] = {
                k: v
                for k, v in tuned_entry["full_graph"].items()
                if k != "per_tile"
            }
            entry["subset_42"]["tuned_interior_footnote"] = {
                k: v
                for k, v in tuned_entry["interior_footnote"].items()
                if k != "per_tile"
            }
            entry["subset_42"]["tuned_decode"] = tuned_decode
            entry["subset_42"]["tune_score"] = tuned_entry["score"]
        if full_out is not None:
            entry["full_1448"] = {
                "fixed_full_graph": {
                    k: v for k, v in full_out["fixed"]["full_graph"].items() if k != "per_tile"
                },
                "fixed_interior_footnote": {
                    k: v
                    for k, v in full_out["fixed"]["interior_footnote"].items()
                    if k != "per_tile"
                },
            }
            if "tuned" in full_out:
                entry["full_1448"]["tuned_full_graph"] = {
                    k: v for k, v in full_out["tuned"]["full_graph"].items() if k != "per_tile"
                }
                entry["full_1448"]["tuned_interior_footnote"] = {
                    k: v
                    for k, v in full_out["tuned"]["interior_footnote"].items()
                    if k != "per_tile"
                }
                entry["full_1448"]["tuned_decode"] = tuned_decode
        summary["checkpoints"][name] = entry

    summary_path = args.out_dir / "eval_fullgraph_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
