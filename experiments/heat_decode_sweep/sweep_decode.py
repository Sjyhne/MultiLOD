"""Decode / NMS sweep for heat_adapted multi-building (COG-crop 2D graphs).

Forwards each selected val-cache tile once, then scores many decode settings
in image space (interior nodes + edges vs GT) with ``roof_graph_metrics``.

No DSM / multi-view inputs — cache tiles are aerial COG crops only.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from baselines.common.metrics import roof_graph_metrics
from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR
from baselines.lod2.heat_adapted.model import HeatAdaptedNet, nms_peaks, score_edges


def _score_edges(
    model: HeatAdaptedNet,
    feat: torch.Tensor,
    corners: torch.Tensor,
    thresh: float,
    max_len_frac: float | None = None,
    crossing_nms: bool = False,
) -> list[list[int]]:
    return score_edges(
        model,
        feat,
        corners,
        thresh,
        max_len_frac=max_len_frac,
        crossing_nms=crossing_nms,
    )


def _interior_gt(sample: dict) -> tuple[np.ndarray, np.ndarray]:
    nodes = sample["nodes_xy"].numpy()
    kinds = sample["node_kind"].numpy()
    edges = sample["edges"].numpy()
    keep = np.where(kinds == NODE_INTERIOR)[0]
    remap = {int(old): new for new, old in enumerate(keep.tolist())}
    gt_nodes = nodes[keep].astype(np.float64)
    gt_edges = []
    for a, b in edges:
        a, b = int(a), int(b)
        if a in remap and b in remap:
            gt_edges.append([remap[a], remap[b]])
    return gt_nodes, np.asarray(gt_edges, dtype=np.int64)


def _full_gt(sample: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All clipped-graph nodes/edges (interior + ``NODE_BOUNDARY`` stubs)."""
    nodes = sample["nodes_xy"].numpy().astype(np.float64)
    kinds = sample["node_kind"].numpy().astype(np.int64)
    edges = sample["edges"].numpy().astype(np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        edges = np.zeros((0, 2), dtype=np.int64)
    return nodes, edges, kinds


def _peak_thresh(heat_map: torch.Tensor, peak_thresh: float, rel_frac: float) -> float:
    if rel_frac > 0:
        return max(float(peak_thresh), float(heat_map.max().item()) * float(rel_frac))
    return float(peak_thresh)


def decode_setting(
    model: HeatAdaptedNet,
    heat: torch.Tensor,
    feat: torch.Tensor,
    *,
    peak_thresh: float,
    edge_thresh: float,
    topk: int,
    nms_kernel: int,
    rel_frac: float,
    crossing_nms: bool = False,
) -> tuple[np.ndarray, list[list[int]], float]:
    """Return pred interior corners (K,2), edges, and effective peak threshold."""
    h_int = heat[NODE_INTERIOR]
    thr = _peak_thresh(h_int, peak_thresh, rel_frac)
    corners = nms_peaks(h_int, threshold=thr, nms_kernel=int(nms_kernel), topk=int(topk))
    if corners.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), [], thr
    edges = _score_edges(model, feat, corners, float(edge_thresh), crossing_nms=crossing_nms)
    return corners.detach().cpu().numpy().astype(np.float64), edges, thr


def decode_setting_full(
    model: HeatAdaptedNet,
    heat: torch.Tensor,
    feat: torch.Tensor,
    *,
    peak_thresh: float,
    edge_thresh: float,
    topk: int,
    nms_kernel: int,
    rel_frac: float,
    crossing_nms: bool = False,
) -> tuple[np.ndarray, list[list[int]], float, np.ndarray]:
    """NMS interior + boundary heatmaps, concat peaks, score edges on the union.

    Returns ``(corners_xy, edges, interior_peak_thresh, pred_kinds)`` where
    ``pred_kinds[i]`` is ``NODE_INTERIOR`` or ``NODE_BOUNDARY``.
    """
    h_int = heat[NODE_INTERIOR]
    h_bnd = heat[NODE_BOUNDARY]
    thr_int = _peak_thresh(h_int, peak_thresh, rel_frac)
    if rel_frac > 0:
        thr_bnd = max(float(peak_thresh), float(h_bnd.max().item()) * 0.9)
    else:
        thr_bnd = float(peak_thresh)
    interior = nms_peaks(h_int, threshold=thr_int, nms_kernel=int(nms_kernel), topk=int(topk))
    boundary = nms_peaks(h_bnd, threshold=thr_bnd, nms_kernel=int(nms_kernel), topk=int(topk))
    parts: list[torch.Tensor] = []
    kinds: list[int] = []
    if interior.shape[0] > 0:
        parts.append(interior)
        kinds.extend([NODE_INTERIOR] * int(interior.shape[0]))
    if boundary.shape[0] > 0:
        parts.append(boundary)
        kinds.extend([NODE_BOUNDARY] * int(boundary.shape[0]))
    if not parts:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, [], thr_int, np.zeros((0,), dtype=np.int64)
    corners = torch.cat(parts, dim=0)
    edges = _score_edges(model, feat, corners, float(edge_thresh), crossing_nms=crossing_nms)
    pred_kinds = np.asarray(kinds, dtype=np.int64)
    return corners.detach().cpu().numpy().astype(np.float64), edges, thr_int, pred_kinds


def _hydrate_manifest_entry(entry: dict, cache_dir: Path | None) -> dict:
    """Fill null city/building_id from the cached ``.pt`` when resume skipped re-render.

    ``build_cache.py`` records ``building_id: null`` for ``skipped_existing`` tiles.
    Selection must not key on that null (it would collapse many tiles into one).
    """
    out = dict(entry)
    if out.get("building_id") not in (None, "") and out.get("city") not in (None, ""):
        return out
    if cache_dir is None:
        return out
    path = cache_dir / str(out["file"])
    if not path.is_file():
        return out
    sample = torch.load(path, map_location="cpu", weights_only=False)
    if out.get("building_id") in (None, ""):
        out["building_id"] = sample.get("building_id")
    if out.get("city") in (None, ""):
        out["city"] = sample.get("city")
    if out.get("n_buildings_in_crop") is None and "n_buildings_in_crop" in sample:
        out["n_buildings_in_crop"] = int(sample["n_buildings_in_crop"])
    return out


def select_samples(
    manifest: list[dict],
    *,
    n_random: int,
    hard_ids: list[str],
    seed: int,
    cache_dir: Path | None = None,
) -> list[dict]:
    # Deduplicate by cache filename (stable even when building_id is null).
    hydrated = [_hydrate_manifest_entry(e, cache_dir) for e in manifest]
    by_file = {e["file"]: e for e in hydrated}
    by_id = {e["building_id"]: e for e in hydrated if e.get("building_id") not in (None, "")}
    chosen_files: set[str] = set()
    for hid in hard_ids:
        if hid in by_id:
            chosen_files.add(by_id[hid]["file"])
    rng = np.random.default_rng(seed)
    # Prefer multi-building crops for MB ckpt relevance.
    mb = [e for e in hydrated if int(e.get("n_buildings_in_crop") or 1) >= 2]
    pool = mb if len(mb) >= n_random else hydrated
    idxs = rng.choice(len(pool), size=min(n_random, len(pool)), replace=False)
    for i in idxs:
        chosen_files.add(pool[int(i)]["file"])
    hard_set = set(hard_ids)
    hard = []
    for hid in hard_ids:
        e = by_id.get(hid)
        if e is not None and e["file"] in chosen_files:
            hard.append(e)
    rest = sorted(
        (by_file[f] for f in chosen_files if by_file[f].get("building_id") not in hard_set),
        key=lambda e: e["file"],
    )
    return hard + rest


def _micro_f1(rows: list[dict], key_prefix: str) -> dict[str, float]:
    tp = sum(r[f"{key_prefix}_tp"] for r in rows)
    fp = sum(r[f"{key_prefix}_fp"] for r in rows)
    fn = sum(r[f"{key_prefix}_fn"] for r in rows)
    prec = 1.0 if tp + fp == 0 else tp / (tp + fp)
    rec = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def draw_overlay(
    image_chw: torch.Tensor,
    gt_nodes: np.ndarray,
    gt_edges: np.ndarray,
    pred_nodes: np.ndarray,
    pred_edges: list[list[int]],
    out_path: Path,
    title: str,
) -> None:
    arr = (image_chw.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGBA")
    # Upscale for readability
    scale = 3
    img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def _line(nodes, edges, color, width):
        for a, b in edges:
            if a >= len(nodes) or b >= len(nodes):
                continue
            x0, y0 = nodes[a]
            x1, y1 = nodes[b]
            draw.line(
                (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                fill=color,
                width=width,
            )

    def _dots(nodes, color, r):
        for x, y in nodes:
            cx, cy = x * scale, y * scale
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(0, 0, 0, 200))

    _line(gt_nodes, gt_edges, (40, 200, 80, 220), 2)
    _dots(gt_nodes, (40, 220, 90, 255), 3)
    _line(pred_nodes, pred_edges, (255, 70, 70, 220), 2)
    _dots(pred_nodes, (255, 90, 90, 255), 3)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    # title strip
    canvas = Image.new("RGB", (out.width, out.height + 28), (20, 20, 20))
    canvas.paste(out, (0, 28))
    td = ImageDraw.Draw(canvas)
    td.text((6, 6), title[:110], fill=(240, 240, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("baselines/lod2/heat_adapted/checkpoints/run_gpu_mb/best.pt"),
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("baselines/lod2/heat_adapted/cache/val_full_all_mb"),
    )
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-ids", nargs="+", default=["38448", "809541", "814258"])
    ap.add_argument("--dist-thresh-px", type=float, default=5.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--overlay-dir", type=Path, required=True)
    ap.add_argument("--top-overlays", type=int, default=5)
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.overlay_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    samples_meta = select_samples(
        manifest,
        n_random=args.n_random,
        hard_ids=args.hard_ids,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )
    (out_dir / "subset.json").write_text(
        json.dumps(
            {
                "n": len(samples_meta),
                "hard_ids": args.hard_ids,
                "n_random": args.n_random,
                "seed": args.seed,
                "dist_thresh_px": args.dist_thresh_px,
                "samples": samples_meta,
            },
            indent=2,
        )
        + "\n"
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = HeatAdaptedNet.from_checkpoint(ckpt, device=device)
    model.eval()

    # Load samples + one forward each (keep heat/feat on device for decode sweep)
    packed = []
    with torch.no_grad():
        for meta in samples_meta:
            sample = torch.load(args.cache_dir / meta["file"], map_location="cpu", weights_only=False)
            gt_nodes, gt_edges = _interior_gt(sample)
            image = sample["image"].unsqueeze(0).to(device)
            out = model(image)
            heat = torch.sigmoid(out["junction_logits"][0]).detach()
            feat = out["feat"].detach()
            packed.append(
                {
                    "meta": meta,
                    "image": sample["image"],
                    "gt_nodes": gt_nodes,
                    "gt_edges": gt_edges,
                    "heat": heat,
                    "feat": feat,
                    "hmax": float(heat[NODE_INTERIOR].max().item()),
                }
            )
            print(
                f"fwd {meta['building_id']} n_gt={len(gt_nodes)} e_gt={len(gt_edges)} "
                f"nb={meta.get('n_buildings_in_crop')} hmax={packed[-1]['hmax']:.3f}",
                flush=True,
            )

    peak_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
    topk_grid = [24, 48, 64, 96, 128]
    nms_grid = [3, 5, 7, 9]
    rel_grid = [0.0, 0.70, 0.85]
    # Stage 1: node-focused with a mid edge thresh
    stage1_edge = 0.50
    stage1 = []
    for peak, topk, nms_k, rel in product(peak_grid, topk_grid, nms_grid, rel_grid):
        stage1.append(
            {
                "peak_thresh": peak,
                "edge_thresh": stage1_edge,
                "topk": topk,
                "nms_kernel": nms_k,
                "rel_frac": rel,
            }
        )

    from baselines.common.metrics import edge_detection, match_nodes, node_detection

    def eval_configs(configs: list[dict], tag: str) -> list[dict]:
        results = []
        for ci, cfg in enumerate(configs):
            per = []
            for p in packed:
                corners, edges, thr_eff = decode_setting(
                    model,
                    p["heat"],
                    p["feat"],
                    **cfg,
                )
                m = roof_graph_metrics(
                    corners,
                    edges,
                    p["gt_nodes"],
                    p["gt_edges"],
                    dist_thresh=args.dist_thresh_px,
                )
                matches, _ = match_nodes(corners, p["gt_nodes"], args.dist_thresh_px)
                nd = node_detection(corners, p["gt_nodes"], args.dist_thresh_px)
                ed = edge_detection(edges, p["gt_edges"], matches)
                per.append(
                    {
                        "building_id": p["meta"]["building_id"],
                        "n_pred_nodes": int(len(corners)),
                        "n_gt_nodes": int(len(p["gt_nodes"])),
                        "n_pred_edges": int(len(edges)),
                        "n_gt_edges": int(len(p["gt_edges"])),
                        "thr_eff": thr_eff,
                        "node_f1": m["node_f1"],
                        "edge_f1": m["edge_f1"],
                        "node_precision": m["node_precision"],
                        "node_recall": m["node_recall"],
                        "edge_precision": m["edge_precision"],
                        "edge_recall": m["edge_recall"],
                        "node_tp": nd["tp"],
                        "node_fp": nd["fp"],
                        "node_fn": nd["fn"],
                        "edge_tp": ed["tp"],
                        "edge_fp": ed["fp"],
                        "edge_fn": ed["fn"],
                    }
                )
            node_m = _micro_f1(per, "node")
            edge_m = _micro_f1(per, "edge")
            mean_node_f1 = float(np.mean([r["node_f1"] for r in per]))
            mean_edge_f1 = float(np.mean([r["edge_f1"] for r in per]))
            # Prefer balanced graph quality: 0.55 node + 0.45 edge micro-F1,
            # mild penalty when pred node count far exceeds GT (over-dense).
            mean_pred_n = float(np.mean([r["n_pred_nodes"] for r in per]))
            mean_gt_n = float(np.mean([r["n_gt_nodes"] for r in per]))
            density_ratio = mean_pred_n / max(mean_gt_n, 1.0)
            density_pen = 0.0
            if density_ratio > 1.6:
                density_pen = min(0.15, 0.05 * (density_ratio - 1.6))
            score = 0.55 * node_m["f1"] + 0.45 * edge_m["f1"] - density_pen
            row = {
                **cfg,
                "tag": tag,
                "micro_node_f1": node_m["f1"],
                "micro_edge_f1": edge_m["f1"],
                "micro_node_precision": node_m["precision"],
                "micro_node_recall": node_m["recall"],
                "micro_edge_precision": edge_m["precision"],
                "micro_edge_recall": edge_m["recall"],
                "mean_node_f1": mean_node_f1,
                "mean_edge_f1": mean_edge_f1,
                "mean_pred_nodes": mean_pred_n,
                "mean_gt_nodes": mean_gt_n,
                "mean_pred_edges": float(np.mean([r["n_pred_edges"] for r in per])),
                "mean_gt_edges": float(np.mean([r["n_gt_edges"] for r in per])),
                "density_ratio": density_ratio,
                "score": score,
                "per_sample": per,
            }
            results.append(row)
            if (ci + 1) % 50 == 0 or ci == 0:
                print(
                    f"[{tag}] {ci+1}/{len(configs)} score={score:.4f} "
                    f"nF1={node_m['f1']:.3f} eF1={edge_m['f1']:.3f} "
                    f"peak={cfg['peak_thresh']} topk={cfg['topk']} nms={cfg['nms_kernel']} "
                    f"rel={cfg['rel_frac']} edge={cfg['edge_thresh']}",
                    flush=True,
                )
        results.sort(key=lambda r: r["score"], reverse=True)
        return results

    print(f"Stage1 configs: {len(stage1)}", flush=True)
    stage1_res = eval_configs(stage1, "stage1_nodes")
    (out_dir / "stage1_results.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "per_sample"} for r in stage1_res], indent=2) + "\n"
    )

    # Stage 2: take top node settings (unique peak/topk/nms/rel), sweep edge thresh
    seen = set()
    seeds = []
    for r in stage1_res:
        key = (r["peak_thresh"], r["topk"], r["nms_kernel"], r["rel_frac"])
        if key in seen:
            continue
        seen.add(key)
        seeds.append(key)
        if len(seeds) >= 8:
            break
    edge_grid = [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85]
    stage2 = []
    for peak, topk, nms_k, rel in seeds:
        for edge in edge_grid:
            stage2.append(
                {
                    "peak_thresh": peak,
                    "edge_thresh": edge,
                    "topk": topk,
                    "nms_kernel": nms_k,
                    "rel_frac": rel,
                }
            )
    print(f"Stage2 configs: {len(stage2)} from {len(seeds)} node seeds", flush=True)
    stage2_res = eval_configs(stage2, "stage2_edges")
    (out_dir / "stage2_results.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "per_sample"} for r in stage2_res], indent=2) + "\n"
    )

    # Also evaluate current predict.py defaults + config.yaml defaults
    baselines = [
        {"peak_thresh": 0.30, "edge_thresh": 0.65, "topk": 32, "nms_kernel": 5, "rel_frac": 0.85, "name": "predict_cli_default"},
        {"peak_thresh": 0.25, "edge_thresh": 0.45, "topk": 32, "nms_kernel": 5, "rel_frac": 0.85, "name": "config_yaml"},
        {"peak_thresh": 0.25, "edge_thresh": 0.45, "topk": 150, "nms_kernel": 5, "rel_frac": 0.0, "name": "abs_peak_wide_topk"},
    ]
    base_named = []
    for b in baselines:
        cfg = {k: v for k, v in b.items() if k != "name"}
        one = eval_configs([cfg], f"baseline:{b['name']}")[0]
        one["name"] = b["name"]
        base_named.append(one)

    best = stage2_res[0]
    topk_best = stage2_res[: args.top_overlays]

    # Hard-tile breakdown for best + baselines
    def hard_slice(row: dict) -> dict:
        hard = {hid: None for hid in args.hard_ids}
        for s in row["per_sample"]:
            if s["building_id"] in hard:
                hard[s["building_id"]] = {
                    "node_f1": s["node_f1"],
                    "edge_f1": s["edge_f1"],
                    "n_pred_nodes": s["n_pred_nodes"],
                    "n_gt_nodes": s["n_gt_nodes"],
                    "n_pred_edges": s["n_pred_edges"],
                    "n_gt_edges": s["n_gt_edges"],
                }
        return hard

    summary = {
        "checkpoint": str(args.checkpoint),
        "cache_dir": str(args.cache_dir),
        "device": str(device),
        "n_samples": len(packed),
        "dist_thresh_px": args.dist_thresh_px,
        "best": {k: v for k, v in best.items() if k != "per_sample"},
        "best_hard": hard_slice(best),
        "top": [{k: v for k, v in r.items() if k != "per_sample"} for r in topk_best],
        "baselines": [
            {
                **{k: v for k, v in r.items() if k != "per_sample"},
                "hard": hard_slice(r),
            }
            for r in base_named
        ],
        "stage1_top5": [{k: v for k, v in r.items() if k != "per_sample"} for r in stage1_res[:5]],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Overlays for best few settings × hard tiles + a couple random
    overlay_targets = list(args.hard_ids)
    for p in packed:
        bid = p["meta"]["building_id"]
        if bid not in overlay_targets:
            overlay_targets.append(bid)
        if len(overlay_targets) >= len(args.hard_ids) + 3:
            break

    overlay_index = []
    for rank, row in enumerate(topk_best):
        cfg = {
            "peak_thresh": row["peak_thresh"],
            "edge_thresh": row["edge_thresh"],
            "topk": row["topk"],
            "nms_kernel": row["nms_kernel"],
            "rel_frac": row["rel_frac"],
        }
        tag = (
            f"rank{rank}_p{cfg['peak_thresh']}_e{cfg['edge_thresh']}"
            f"_k{cfg['topk']}_nms{cfg['nms_kernel']}_rel{cfg['rel_frac']}"
        )
        for p in packed:
            bid = p["meta"]["building_id"]
            if bid not in overlay_targets:
                continue
            corners, edges, thr_eff = decode_setting(
                model,
                p["heat"],
                p["feat"],
                **cfg,
            )
            m = roof_graph_metrics(
                corners, edges, p["gt_nodes"], p["gt_edges"], dist_thresh=args.dist_thresh_px
            )
            path = args.overlay_dir / f"{tag}__{bid}.png"
            title = (
                f"{bid} {tag} nF1={m['node_f1']:.2f} eF1={m['edge_f1']:.2f} "
                f"pred={len(corners)}/{len(edges)} gt={len(p['gt_nodes'])}/{len(p['gt_edges'])} thr={thr_eff:.3f}"
            )
            draw_overlay(p["image"], p["gt_nodes"], p["gt_edges"], corners, edges, path, title)
            overlay_index.append({"path": str(path), "building_id": bid, "rank": rank, **cfg, **m})
            print(f"overlay {path.name}", flush=True)

    # Also overlays for predict default on hard tiles for comparison
    def_cfg = {k: v for k, v in baselines[0].items() if k != "name"}
    for p in packed:
        bid = p["meta"]["building_id"]
        if bid not in args.hard_ids:
            continue
        corners, edges, thr_eff = decode_setting(
            model, p["heat"], p["feat"], **def_cfg
        )
        m = roof_graph_metrics(
            corners, edges, p["gt_nodes"], p["gt_edges"], dist_thresh=args.dist_thresh_px
        )
        path = args.overlay_dir / f"baseline_predict_default__{bid}.png"
        title = (
            f"{bid} predict_default nF1={m['node_f1']:.2f} eF1={m['edge_f1']:.2f} "
            f"pred={len(corners)}/{len(edges)} gt={len(p['gt_nodes'])}/{len(p['gt_edges'])}"
        )
        draw_overlay(p["image"], p["gt_nodes"], p["gt_edges"], corners, edges, path, title)
        overlay_index.append({"path": str(path), "building_id": bid, "rank": -1, **def_cfg, **m})

    (out_dir / "overlays.json").write_text(json.dumps(overlay_index, indent=2) + "\n")
    print("BEST", json.dumps(summary["best"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
