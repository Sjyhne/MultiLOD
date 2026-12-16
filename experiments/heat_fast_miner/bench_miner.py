"""Before/after benchmark of the HEAT hard-negative miner and training step.

``before`` = ``train.py`` at the stacked base commit (per-pair ``.item()`` miner on CUDA),
``after``  = current ``train.py`` (vectorized CPU miner, no device syncs).

Usage::

    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python experiments/heat_fast_miner/bench_miner.py \
        --cache-dir /raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/cache/train_full_mix_mb \
        --base-rev 025cf11 --out experiments/heat_fast_miner/results/bench_gpu5.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from baselines.lod2.heat_adapted import train as new_train
from baselines.lod2.heat_adapted.model import HeatAdaptedNet, focal_heatmap_loss

TRAIN_TILES = 7307
VAL_TILES = 1448


def load_base_train(rev: str):
    src = subprocess.check_output(["git", "show", f"{rev}:baselines/lod2/heat_adapted/train.py"], text=True)
    tmp = Path(tempfile.mkdtemp()) / "train_base.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location("train_base", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_base"] = mod
    spec.loader.exec_module(mod)
    return mod


def stats(xs_ms):
    a = np.asarray(xs_ms)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p90_ms": float(np.percentile(a, 90)),
        "max_ms": float(a.max()),
    }


def sync():
    torch.cuda.synchronize()


def time_miner(fn, samples, device):
    times = []
    for s in samples:
        sync()
        t = time.perf_counter()
        fn(s, device)
        sync()
        times.append((time.perf_counter() - t) * 1e3)
    return times


def make_step(model, optim, edge_fn, args, device, train: bool):
    def step(s):
        image = s["image"].unsqueeze(0).to(device)
        heat = s["heatmaps"].unsqueeze(0).to(device)
        with torch.set_grad_enabled(train):
            out = model(image)
            logits = out["junction_logits"]
            loss = 1.25 * focal_heatmap_loss(logits[:, 0], heat[:, 0], density_reweight=False)
            loss = loss + 0.25 * focal_heatmap_loss(logits[:, 1], heat[:, 1], density_reweight=False)
            if edge_fn is not None:
                loss = loss + edge_fn(model, out["feat"], s, device)
            if train:
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        return float(loss.item())

    return step


def time_steps(step, samples):
    times = []
    for s in samples:
        sync()
        t = time.perf_counter()
        step(s)
        sync()
        times.append((time.perf_counter() - t) * 1e3)
    return times


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--base-rev", default="025cf11")
    ap.add_argument("--n-tiles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    base = load_base_train(args.base_rev)
    device = torch.device("cuda")
    ds = new_train.CachedHeatDataset(args.cache_dir)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(ds), size=args.n_tiles, replace=False)
    samples = [ds[int(i)] for i in idx]
    n_nodes = np.array([s["nodes_xy"].shape[0] for s in samples])
    print(f"tiles={len(samples)} nodes median={np.median(n_nodes):.0f} p90={np.percentile(n_nodes, 90):.0f} max={n_nodes.max()}")

    def target_neg(s):
        return max(int(round(s["edge_a"].shape[0] * 3.0)), 8)

    def old_miner(s, dev):
        nodes = s["nodes_xy"].to(dev)
        e = s["edges"].to(dev) if s["edges"].numel() else nodes.new_zeros((0, 2), dtype=torch.long)
        base._hard_negative_pairs(nodes, e, target_neg=target_neg(s), hard_frac=0.4)

    gen = torch.Generator().manual_seed(0)

    def new_miner(s, dev):
        nodes = s["nodes_xy"].to(dev)
        e = s["edges"].cpu() if s["edges"].numel() else s["nodes_xy"].new_zeros((0, 2), dtype=torch.long)
        ia, ib, h = new_train._mine_negative_indices(
            s["nodes_xy"].cpu(), e, target_neg=target_neg(s), hard_frac=0.4, generator=gen
        )
        nodes[ia.to(dev)], nodes[ib.to(dev)], h.to(dev)

    warm = samples[:10]
    for fn in (old_miner, new_miner):
        time_miner(fn, warm, device)
    miner = {}
    for rep in range(2):
        miner.setdefault("before", []).extend(time_miner(old_miner, samples, device))
        miner.setdefault("after", []).extend(time_miner(new_miner, samples, device))

    old_edge = lambda m, f, s, d: base.edge_training_loss(m, f, s, d)
    gen2 = torch.Generator().manual_seed(1)
    new_edge = lambda m, f, s, d: new_train.edge_training_loss(m, f, s, d, generator=gen2)

    results = {"n_tiles": len(samples), "nodes_median": float(np.median(n_nodes)), "nodes_p90": float(np.percentile(n_nodes, 90)),
               "nodes_max": int(n_nodes.max()), "miner": {k: stats(v) for k, v in miner.items()}}

    step_stats = {}
    for mode in ("train", "val"):
        train = mode == "train"
        for name, edge_fn in (("no_edge_loss", None), ("before", old_edge), ("after", new_edge)):
            torch.manual_seed(0)
            model = HeatAdaptedNet(image_size=256).to(device)
            model.train(train)
            optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
            step = make_step(model, optim, edge_fn, args, device, train)
            for s in warm:
                step(s)
            sync()
            ts = []
            for rep in range(2):
                ts.extend(time_steps(step, samples))
            step_stats[f"{mode}_{name}"] = stats(ts)
            print(mode, name, step_stats[f"{mode}_{name}"], flush=True)
    results["step"] = step_stats

    proj = {}
    for name in ("no_edge_loss", "before", "after"):
        sec = (TRAIN_TILES * step_stats[f"train_{name}"]["mean_ms"] + VAL_TILES * step_stats[f"val_{name}"]["mean_ms"]) / 1e3
        proj[name] = {"epoch_s": sec, "epoch_min": sec / 60.0}
    proj["speedup_after_vs_before"] = proj["before"]["epoch_s"] / proj["after"]["epoch_s"]
    results["projected_epoch"] = proj
    results["notes"] = "GPU compute path only (data loading overlapped by DataLoader workers); epoch = 7307 train + 1448 val steps, bs=1."
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["miner"], indent=2))
    print(json.dumps(proj, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
