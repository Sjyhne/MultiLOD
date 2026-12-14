"""Pre-render heat_adapted training tiles to a fast local cache.

COG crops dominate train time. Each worker writes its own ``.pt`` file (no large
tensor IPC) so ``train.py --cache-dir`` can stream from disk.

Usage::

    PYTHONPATH=. python baselines/lod2/heat_adapted/build_cache.py \
        --split train --limit 512 --truncate-prob 0.0 --workers 8 \
        --output baselines/lod2/heat_adapted/cache/train_full
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _render_and_save(payload: dict) -> dict:
    import torch
    from baselines.lod2.heat_adapted.dataset import HeatAdaptedDataset

    path = Path(payload["out_path"])
    if path.is_file() and path.stat().st_size > 0 and not payload.get("overwrite"):
        return {
            "file": path.name,
            "city": None,
            "building_id": None,
            "n_interior": None,
            "n_boundary": None,
            "truncated": payload["truncate_prob"] > 0,
            "skipped_existing": True,
            "error": None,
        }

    try:
        ds = HeatAdaptedDataset(
            payload["split"],
            image_size=payload["image_size"],
            limit=payload["limit"],
            truncate_prob=payload["truncate_prob"],
            seed=payload["seed"],
            sigma=payload.get("sigma", 1.5),
        )
        sample = ds[payload["index"]]
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "image": sample["image"],
                "heatmaps": sample["heatmaps"],
                "nodes_xy": sample["nodes_xy"],
                "node_kind": sample["node_kind"],
                "edges": sample["edges"],
                "edge_a": sample["edge_a"],
                "edge_b": sample["edge_b"],
                "city": sample["city"],
                "building_id": sample["building_id"],
                "building_ids_in_crop": sample.get("building_ids_in_crop", [sample["building_id"]]),
                "n_buildings_in_crop": int(sample.get("n_buildings_in_crop", 1)),
                "n_interior": sample["n_interior"],
                "n_boundary": sample["n_boundary"],
            },
            tmp,
        )
        tmp.replace(path)
        return {
            "file": path.name,
            "city": sample["city"],
            "building_id": sample["building_id"],
            "n_buildings_in_crop": int(sample.get("n_buildings_in_crop", 1)),
            "n_interior": sample["n_interior"],
            "n_boundary": sample["n_boundary"],
            "truncated": payload["truncate_prob"] > 0,
            "skipped_existing": False,
            "error": None,
        }
    except BaseException as exc:  # noqa: BLE001 — keep cache build alive on bad tiles
        return {
            "file": path.name,
            "city": None,
            "building_id": None,
            "n_interior": None,
            "n_boundary": None,
            "truncated": payload["truncate_prob"] > 0,
            "skipped_existing": False,
            "error": f"{type(exc).__name__}: {exc}",
            "index": payload["index"],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--truncate-prob", type=float, default=0.0)
    parser.add_argument("--sigma", type=float, default=1.5, help="Junction heatmap Gaussian σ.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild tiles even when the output .pt already exists.",
    )
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)

    from baselines.lod2.heat_adapted.dataset import HeatAdaptedDataset

    probe = HeatAdaptedDataset(args.split, limit=args.limit, truncate_prob=0.0)
    n = len(probe)
    print(f"Caching {n} {args.split} tiles → {args.output} (workers={args.workers})", flush=True)

    jobs = []
    for i in range(n):
        out_index = args.start_index + i
        jobs.append(
            {
                "split": args.split,
                "image_size": args.image_size,
                "limit": args.limit,
                "truncate_prob": args.truncate_prob,
                "sigma": args.sigma,
                "seed": args.seed,
                "index": i,
                "out_path": str(args.output / f"{out_index:06d}.pt"),
                "overwrite": bool(args.overwrite),
            }
        )

    manifest = []
    done = 0
    skipped = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_render_and_save, job) for job in jobs]
        for fut in as_completed(futures):
            meta = fut.result()
            manifest.append(meta)
            done += 1
            if meta.get("skipped_existing"):
                skipped += 1
            if meta.get("error"):
                failed += 1
                print(f"  skip fail index={meta.get('index')} {meta['file']}: {meta['error']}", flush=True)
            if done % 25 == 0:
                print(
                    f"... cached {done}/{n} (skipped_existing={skipped} failed={failed})",
                    flush=True,
                )

    ok = [m for m in manifest if not m.get("error")]
    ok.sort(key=lambda m: m["file"])
    (args.output / "manifest.json").write_text(json.dumps(ok, indent=2) + "\n")
    fails = [m for m in manifest if m.get("error")]
    if fails:
        (args.output / "failures.json").write_text(json.dumps(fails, indent=2) + "\n")
    n_bnd = sum(1 for m in ok if isinstance(m.get("n_boundary"), int) and m["n_boundary"] > 0)
    n_pt = len(list(args.output.glob("*.pt")))
    print(
        f"Wrote/kept {n_pt} tiles in {args.output} "
        f"(ok_meta={len(ok)}, skipped_existing={skipped}, failed={failed}, "
        f"boundary_known={n_bnd})",
        flush=True,
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
