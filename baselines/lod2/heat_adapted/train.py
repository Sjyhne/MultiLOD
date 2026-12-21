"""Train the MultiLOD-adapted HEAT-style model.

Usage::

    PYTHONPATH=. python baselines/lod2/heat_adapted/train.py \
        --epochs 5 --limit-train 512 --limit-val 128 \
        --output baselines/lod2/heat_adapted/checkpoints/run1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from baselines.lod2.heat_adapted.dataset import HeatAdaptedDataset
from baselines.lod2.heat_adapted.model import HeatAdaptedNet, focal_heatmap_loss


class CachedHeatDataset(Dataset):
    """Stream pre-rendered tiles from ``build_cache.py`` (no live COG I/O)."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.files = sorted(p for p in self.cache_dir.glob("*.pt") if p.stat().st_size > 0)
        if not self.files:
            raise FileNotFoundError(f"no .pt tiles in {cache_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        # map_location keeps workers on CPU; training loop moves tensors to CUDA.
        return torch.load(self.files[index], map_location="cpu", weights_only=False)


def collate_keep_list(batch):
    return batch


def edge_training_loss(model: HeatAdaptedNet, feat: torch.Tensor, sample: dict, device) -> torch.Tensor:
    """Positive GT edges + random negatives among detected GT corners."""
    nodes = sample["nodes_xy"].to(device)
    edge_a = sample["edge_a"].to(device)
    edge_b = sample["edge_b"].to(device)
    if nodes.shape[0] < 2:
        return feat.new_zeros(())

    losses = []
    if edge_a.shape[0] > 0:
        pos_logits = model.edge_logits(feat, edge_a, edge_b)
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
            pos_logits, torch.ones_like(pos_logits)
        ))

    # negatives: random pairs not in GT
    gt_set = {
        frozenset((int(a), int(b)))
        for a, b in sample["edges"].tolist()
    } if sample["edges"].numel() else set()
    n = nodes.shape[0]
    neg_a = []
    neg_b = []
    tries = 0
    target_neg = max(edge_a.shape[0] * 3, 8)
    while len(neg_a) < target_neg and tries < target_neg * 20:
        tries += 1
        i = int(torch.randint(0, n, (1,)).item())
        j = int(torch.randint(0, n, (1,)).item())
        if i == j or frozenset((i, j)) in gt_set:
            continue
        neg_a.append(nodes[i])
        neg_b.append(nodes[j])
    if neg_a:
        na = torch.stack(neg_a)
        nb = torch.stack(neg_b)
        neg_logits = model.edge_logits(feat, na, nb)
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
            neg_logits, torch.zeros_like(neg_logits)
        ))
    if not losses:
        return feat.new_zeros(())
    return sum(losses) / len(losses)


def run_epoch(model, loader, optimizer, device, *, train: bool, boundary_weight: float, log_every: int = 100) -> dict:
    model.train(train)
    total = 0.0
    n = 0
    for batch in loader:
        sample = batch[0]
        image = sample["image"].unsqueeze(0).to(device)
        heat = sample["heatmaps"].unsqueeze(0).to(device)
        with torch.set_grad_enabled(train):
            out = model(image)
            logits = out["junction_logits"]
            loss_int = focal_heatmap_loss(logits[:, 0], heat[:, 0])
            loss_bnd = focal_heatmap_loss(logits[:, 1], heat[:, 1])
            loss_edge = edge_training_loss(model, out["feat"], sample, device)
            loss = loss_int + boundary_weight * loss_bnd + 0.5 * loss_edge
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += float(loss.item())
        n += 1
        if log_every and n % log_every == 0:
            print(f"  step {n}: loss={total / n:.4f}", flush=True)
    return {"loss": total / max(n, 1), "n": n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--boundary-weight", type=float, default=0.35)
    parser.add_argument(
        "--truncate-prob",
        type=float,
        default=0.5,
        help="Train-time random crop truncation probability (creates boundary nodes).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional prebuilt cache from build_cache.py")
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.cache_dir is not None:
        train_ds = CachedHeatDataset(args.cache_dir)
        val_ds = CachedHeatDataset(args.val_cache_dir or args.cache_dir)
        print(
            f"Using tile cache (no live COG): train={args.cache_dir} "
            f"val={args.val_cache_dir or args.cache_dir}",
            flush=True,
        )
    else:
        train_ds = HeatAdaptedDataset(
            "train",
            image_size=args.image_size,
            limit=args.limit_train,
            truncate_prob=args.truncate_prob,
        )
        # Val without truncation: matches building-centered inference crops.
        val_ds = HeatAdaptedDataset(
            "val",
            image_size=args.image_size,
            limit=args.limit_val,
            truncate_prob=0.0,
        )
        print("WARNING: live COG dataset (slow). Prefer --cache-dir from build_cache.py.", flush=True)

    loader_kwargs = dict(
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=collate_keep_list,
        pin_memory=device.type == "cuda",
    )
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}", flush=True)

    model = HeatAdaptedNet(image_size=args.image_size).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history = []
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optim, device, train=True, boundary_weight=args.boundary_weight)
        va = run_epoch(model, val_loader, optim, device, train=False, boundary_weight=args.boundary_weight)
        row = {"epoch": epoch, "train": tr, "val": va, "elapsed_s": time.time() - t0}
        history.append(row)
        print(f"epoch {epoch}: train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f}", flush=True)
        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "val_loss": va["loss"],
        }
        torch.save(ckpt, args.output / "last.pt")
        if va["loss"] < best:
            best = va["loss"]
            torch.save(ckpt, args.output / "best.pt")

    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Wrote checkpoints under {args.output} (best val_loss={best:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
