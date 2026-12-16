"""Train the MultiLOD-adapted HEAT-style model.

Usage::

    PYTHONPATH=. python baselines/lod2/heat_adapted/train.py \
        --epochs 80 --cache-dir .../train_full_mix_mb \
        --val-cache-dir .../val_full_all_mb \
        --output baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v3
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.functional import InterpolationMode, rotate as tv_rotate

from baselines.lod2.heat_adapted.geometry import render_corner_heatmaps
from baselines.lod2.heat_adapted.dataset import HeatAdaptedDataset
from baselines.lod2.heat_adapted.model import HeatAdaptedNet, focal_heatmap_loss


def _color_jitter(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Light brightness / contrast / saturation jitter on a CHW float image in [0,1]."""
    out = image.clone()
    # brightness
    out = (out + float(rng.uniform(-0.08, 0.08))).clamp(0.0, 1.0)
    # contrast
    mean = out.mean(dim=(1, 2), keepdim=True)
    out = ((out - mean) * float(rng.uniform(0.85, 1.15)) + mean).clamp(0.0, 1.0)
    # simple saturation toward gray
    gray = out.mean(dim=0, keepdim=True)
    sat = float(rng.uniform(0.85, 1.15))
    out = (out * sat + gray * (1.0 - sat)).clamp(0.0, 1.0)
    return out


def _horizontal_flip(sample: dict) -> dict:
    """Flip image + remap node/edge pixel coords (W-1-x)."""
    image = sample["image"]
    _, _, w = image.shape
    sample = dict(sample)
    sample["image"] = torch.flip(image, dims=[2])
    nodes = sample["nodes_xy"].clone()
    if nodes.numel():
        nodes[:, 0] = (w - 1) - nodes[:, 0]
    sample["nodes_xy"] = nodes
    if sample["edge_a"].numel():
        ea = sample["edge_a"].clone()
        ea[:, 0] = (w - 1) - ea[:, 0]
        sample["edge_a"] = ea
    if sample["edge_b"].numel():
        eb = sample["edge_b"].clone()
        eb[:, 0] = (w - 1) - eb[:, 0]
        sample["edge_b"] = eb
    return sample


def _remap_xy(xy: torch.Tensor, *, cx: float, cy: float, cos_a: float, sin_a: float) -> torch.Tensor:
    """Rotate pixel coords about (cx, cy); positive degrees = CCW in image space."""
    if xy.numel() == 0:
        return xy
    x = xy[:, 0] - cx
    y = xy[:, 1] - cy
    # image y-down: screen CCW matches math CW on y-up; use standard rot matrix on (x,y)
    xr = cos_a * x - sin_a * y
    yr = sin_a * x + cos_a * y
    out = xy.clone()
    out[:, 0] = xr + cx
    out[:, 1] = yr + cy
    return out


def _small_rotation(sample: dict, degrees: float) -> dict:
    """Mild in-plane rotate of image + graph; drop nodes that leave the crop."""
    if abs(degrees) < 1e-6:
        return sample
    image = sample["image"]
    _, h, w = image.shape
    sample = dict(sample)
    sample["image"] = tv_rotate(
        image,
        angle=float(degrees),
        interpolation=InterpolationMode.BILINEAR,
        expand=False,
        fill=0.0,
    )
    ang = math.radians(float(degrees))
    cos_a, sin_a = math.cos(ang), math.sin(ang)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    nodes = _remap_xy(sample["nodes_xy"].clone(), cx=cx, cy=cy, cos_a=cos_a, sin_a=sin_a)
    kinds = sample["node_kind"].clone() if sample["node_kind"].numel() else sample["node_kind"]
    edges = sample["edges"].clone() if sample["edges"].numel() else sample["edges"]

    keep = (
        (nodes[:, 0] >= 0)
        & (nodes[:, 0] <= w - 1)
        & (nodes[:, 1] >= 0)
        & (nodes[:, 1] <= h - 1)
        if nodes.numel()
        else torch.zeros((0,), dtype=torch.bool)
    )
    if nodes.numel() and (not bool(keep.all())):
        old_to_new = -torch.ones((nodes.shape[0],), dtype=torch.long)
        kept_idx = torch.where(keep)[0]
        old_to_new[kept_idx] = torch.arange(kept_idx.numel(), dtype=torch.long)
        nodes = nodes[keep]
        if kinds.numel():
            kinds = kinds[keep]
        if edges.numel():
            mapped = []
            for a, b in edges.tolist():
                na, nb = int(old_to_new[int(a)].item()), int(old_to_new[int(b)].item())
                if na >= 0 and nb >= 0:
                    mapped.append([na, nb])
            edges = torch.tensor(mapped, dtype=torch.long) if mapped else torch.zeros((0, 2), dtype=torch.long)
    sample["nodes_xy"] = nodes
    sample["node_kind"] = kinds
    sample["edges"] = edges
    return sample


class CachedHeatDataset(Dataset):
    """Stream pre-rendered tiles from ``build_cache.py`` (no live COG I/O).

    Online options (retrain package v2/v3):
    - re-render heatmaps at ``sigma`` from cached nodes (sharper junctions)
    - horizontal flip + color jitter + mild rotation
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        sigma: float = 1.25,
        image_size: int = 256,
        aug_flip: bool = False,
        aug_jitter: bool = False,
        aug_rotate_deg: float = 0.0,
        seed: int = 0,
    ):
        self.cache_dir = Path(cache_dir)
        self.files = sorted(p for p in self.cache_dir.glob("*.pt") if p.stat().st_size > 0)
        if not self.files:
            raise FileNotFoundError(f"no .pt tiles in {cache_dir}")
        self.sigma = float(sigma)
        self.image_size = int(image_size)
        self.aug_flip = bool(aug_flip)
        self.aug_jitter = bool(aug_jitter)
        self.aug_rotate_deg = float(aug_rotate_deg)
        self.seed = int(seed)
        # density stats for WeightedRandomSampler (built lazily once)
        self._dense_flags: list[bool] | None = None

    def __len__(self) -> int:
        return len(self.files)

    def density_flags(
        self,
        *,
        min_buildings: int = 4,
        min_interior: int = 40,
    ) -> list[bool]:
        """True for tiles with ≥min_buildings roofs or ≥min_interior junctions."""
        if self._dense_flags is not None:
            return self._dense_flags
        meta_by_file: dict[str, dict] = {}
        manifest = self.cache_dir / "manifest.json"
        if manifest.is_file():
            try:
                for row in json.loads(manifest.read_text()):
                    if isinstance(row, dict) and row.get("file"):
                        meta_by_file[str(row["file"])] = row
            except json.JSONDecodeError:
                meta_by_file = {}
        flags: list[bool] = []
        for path in self.files:
            row = meta_by_file.get(path.name)
            if row is not None and row.get("n_interior") is not None:
                n_b = int(row.get("n_buildings_in_crop", 1) or 1)
                n_i = int(row.get("n_interior", 0) or 0)
            else:
                sample = torch.load(path, map_location="cpu", weights_only=False)
                n_b = int(sample.get("n_buildings_in_crop", 1) or 1)
                n_i = int(sample.get("n_interior", 0) or 0)
            flags.append(n_b >= min_buildings or n_i >= min_interior)
        self._dense_flags = flags
        return flags

    def __getitem__(self, index: int):
        # map_location keeps workers on CPU; training loop moves tensors to CUDA.
        sample = torch.load(self.files[index], map_location="cpu", weights_only=False)
        sample = dict(sample)
        rng = np.random.default_rng(self.seed + index * 10007 + int(time.time() * 1e3) % 100000)

        if self.aug_flip and rng.random() < 0.5:
            sample = _horizontal_flip(sample)
        if self.aug_rotate_deg > 0 and rng.random() < 0.5:
            deg = float(rng.uniform(-self.aug_rotate_deg, self.aug_rotate_deg))
            sample = _small_rotation(sample, deg)
        if self.aug_jitter:
            sample["image"] = _color_jitter(sample["image"], rng)

        # Sharper junction supervision: re-render from nodes (ignore baked σ).
        nodes = sample["nodes_xy"].numpy().astype(np.float32)
        kinds = sample["node_kind"].numpy().astype(np.int8)
        if len(kinds) == 0 and len(nodes):
            kinds = np.zeros((len(nodes),), dtype=np.int8)  # assume interior
        heat = render_corner_heatmaps(nodes, kinds, self.image_size, sigma=self.sigma)
        sample["heatmaps"] = torch.from_numpy(heat)

        # Keep edge endpoint coords consistent after geometric augs.
        edges = sample["edges"]
        if edges.numel() and sample["nodes_xy"].numel():
            edge_a = []
            edge_b = []
            nodes_t = sample["nodes_xy"]
            for a, b in edges.tolist():
                edge_a.append(nodes_t[int(a)])
                edge_b.append(nodes_t[int(b)])
            sample["edge_a"] = torch.stack(edge_a) if edge_a else torch.zeros((0, 2))
            sample["edge_b"] = torch.stack(edge_b) if edge_b else torch.zeros((0, 2))
        else:
            sample["edge_a"] = torch.zeros((0, 2))
            sample["edge_b"] = torch.zeros((0, 2))
        return sample


def collate_keep_list(batch):
    return batch


def _connected_components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            union(a, b)
    return [find(i) for i in range(n)]


def _hard_negative_pairs(
    nodes: torch.Tensor,
    edges_idx: torch.Tensor,
    *,
    target_neg: int,
    hard_frac: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mine hard non-edges among GT corners + fill with random negatives.

    Hard candidates: same connected component, not a GT edge, preferring
    short / length-matched chords (diagonals / near-miss ridges).

    Returns ``(na, nb, is_hard)`` where ``is_hard`` marks the hard subset
    (v3: lower hard_frac than v2 to avoid under-connected graphs).
    """
    n = int(nodes.shape[0])
    empty = nodes.new_zeros((0, 2))
    empty_flag = nodes.new_zeros((0,), dtype=torch.bool)
    if n < 2 or target_neg <= 0:
        return empty, empty, empty_flag

    gt_set: set[frozenset[int]] = set()
    edge_list: list[tuple[int, int]] = []
    pos_lengths: list[float] = []
    if edges_idx.numel():
        for a, b in edges_idx.tolist():
            ia, ib = int(a), int(b)
            gt_set.add(frozenset((ia, ib)))
            edge_list.append((ia, ib))
            pos_lengths.append(float(torch.linalg.norm(nodes[ia] - nodes[ib]).item()))

    comps = _connected_components(n, edge_list)
    median_len = float(np.median(pos_lengths)) if pos_lengths else 32.0

    # Score all non-edge pairs (cap for dense tiles).
    candidates: list[tuple[float, int, int]] = []
    max_pairs = min(n * (n - 1) // 2, 8000)
    # Prefer sampling neighborhood by distance for dense n
    if n * (n - 1) // 2 <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = np.random.default_rng()
        pairs = []
        seen: set[frozenset[int]] = set()
        for _ in range(max_pairs):
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i == j:
                continue
            key = frozenset((i, j))
            if key in seen or key in gt_set:
                continue
            seen.add(key)
            pairs.append((min(i, j), max(i, j)))

    for i, j in pairs:
        key = frozenset((i, j))
        if key in gt_set:
            continue
        d = float(torch.linalg.norm(nodes[i] - nodes[j]).item())
        # Prefer same-component short chords and length-matched non-edges
        same = 1.0 if comps[i] == comps[j] else 0.0
        length_match = math.exp(-abs(d - median_len) / max(median_len, 1.0))
        short_bonus = math.exp(-d / max(median_len * 1.5, 1.0))
        score = 2.0 * same * short_bonus + length_match + 0.15 * same
        candidates.append((score, i, j))

    candidates.sort(reverse=True)
    n_hard = min(int(round(target_neg * hard_frac)), len(candidates))
    chosen: list[tuple[int, int]] = [(i, j) for _, i, j in candidates[:n_hard]]
    hard_flags = [True] * len(chosen)
    chosen_set = {frozenset(p) for p in chosen}

    # Random fill
    tries = 0
    while len(chosen) < target_neg and tries < target_neg * 40:
        tries += 1
        i = int(torch.randint(0, n, (1,)).item())
        j = int(torch.randint(0, n, (1,)).item())
        if i == j:
            continue
        key = frozenset((i, j))
        if key in gt_set or key in chosen_set:
            continue
        chosen_set.add(key)
        chosen.append((i, j))
        hard_flags.append(False)

    if not chosen:
        return empty, empty, empty_flag
    na = torch.stack([nodes[i] for i, _ in chosen])
    nb = torch.stack([nodes[j] for _, j in chosen])
    is_hard = torch.tensor(hard_flags, device=nodes.device, dtype=torch.bool)
    return na, nb, is_hard


def edge_training_loss(
    model: HeatAdaptedNet,
    feat: torch.Tensor,
    sample: dict,
    device,
    *,
    pos_edge_weight: float = 1.75,
    hard_neg_frac: float = 0.4,
    hard_neg_weight: float = 1.15,
    neg_ratio: float = 3.0,
) -> torch.Tensor:
    """Positive GT edges + hard/random negatives among GT corners.

    v3 rebalance vs v2: fewer/harder-weighted negs + stronger positive term so
    the affinity head recovers ridge recall (v2 under-connected at decode).
    """
    nodes = sample["nodes_xy"].to(device)
    edge_a = sample["edge_a"].to(device)
    edge_b = sample["edge_b"].to(device)
    if nodes.shape[0] < 2:
        return feat.new_zeros(())

    pos_term = None
    if edge_a.shape[0] > 0:
        pos_logits = model.edge_logits(feat, edge_a, edge_b)
        pos_term = torch.nn.functional.binary_cross_entropy_with_logits(
            pos_logits, torch.ones_like(pos_logits)
        )

    target_neg = max(int(round(edge_a.shape[0] * float(neg_ratio))), 8)
    edges_idx = sample["edges"].to(device) if sample["edges"].numel() else sample["edges"]
    na, nb, is_hard = _hard_negative_pairs(
        nodes,
        edges_idx if edges_idx.numel() else nodes.new_zeros((0, 2), dtype=torch.long),
        target_neg=target_neg,
        hard_frac=hard_neg_frac,
    )
    neg_term = None
    if na.shape[0] > 0:
        neg_logits = model.edge_logits(feat, na, nb)
        per = torch.nn.functional.binary_cross_entropy_with_logits(
            neg_logits, torch.zeros_like(neg_logits), reduction="none"
        )
        weights = torch.where(
            is_hard,
            torch.full_like(per, float(hard_neg_weight)),
            torch.ones_like(per),
        )
        neg_term = (per * weights).sum() / weights.sum().clamp_min(1.0)

    if pos_term is None and neg_term is None:
        return feat.new_zeros(())
    if pos_term is None:
        return neg_term
    if neg_term is None:
        return pos_term
    pw = float(pos_edge_weight)
    return (pw * pos_term + neg_term) / (pw + 1.0)


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    *,
    train: bool,
    interior_weight: float,
    boundary_weight: float,
    edge_loss_weight: float,
    pos_edge_weight: float = 1.75,
    hard_neg_frac: float = 0.4,
    hard_neg_weight: float = 1.15,
    neg_ratio: float = 3.0,
    density_reweight: bool = True,
    log_every: int = 100,
    scheduler=None,
) -> dict:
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
            loss_int = focal_heatmap_loss(
                logits[:, 0], heat[:, 0], density_reweight=density_reweight
            )
            loss_bnd = focal_heatmap_loss(logits[:, 1], heat[:, 1], density_reweight=False)
            loss_edge = edge_training_loss(
                model,
                out["feat"],
                sample,
                device,
                pos_edge_weight=pos_edge_weight,
                hard_neg_frac=hard_neg_frac,
                hard_neg_weight=hard_neg_weight,
                neg_ratio=neg_ratio,
            )
            loss = (
                interior_weight * loss_int
                + boundary_weight * loss_bnd
                + edge_loss_weight * loss_edge
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        total += float(loss.item())
        n += 1
        if log_every and n % log_every == 0:
            print(f"  step {n}: loss={total / n:.4f}", flush=True)
    return {"loss": total / max(n, 1), "n": n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--interior-weight", type=float, default=1.25)
    parser.add_argument("--boundary-weight", type=float, default=0.25)
    parser.add_argument("--edge-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--pos-edge-weight",
        type=float,
        default=1.75,
        help="Relative weight of positive edge BCE vs negatives (v3 connectivity).",
    )
    parser.add_argument(
        "--hard-neg-frac",
        type=float,
        default=0.4,
        help="Fraction of negatives that are hard chords (v2 used 0.7).",
    )
    parser.add_argument(
        "--hard-neg-weight",
        type=float,
        default=1.15,
        help="Per-sample weight multiplier for hard negatives.",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=3.0,
        help="Negatives per positive GT edge (v2 used 4).",
    )
    parser.add_argument("--sigma", type=float, default=1.25, help="Junction heatmap Gaussian σ.")
    parser.add_argument(
        "--density-reweight",
        dest="density_reweight",
        action="store_true",
        default=True,
        help="Inverse-density reweight on interior heatmap positives (default on).",
    )
    parser.add_argument(
        "--no-density-reweight",
        dest="density_reweight",
        action="store_false",
        help="Disable interior density reweight.",
    )
    parser.add_argument(
        "--truncate-prob",
        type=float,
        default=0.5,
        help="Train-time random crop truncation probability (creates boundary nodes).",
    )
    parser.add_argument("--aug-flip", action="store_true", help="Online horizontal flip.")
    parser.add_argument("--aug-jitter", action="store_true", help="Online color jitter.")
    parser.add_argument(
        "--aug-rotate-deg",
        type=float,
        default=0.0,
        help="Max |degrees| for mild online rotate (0 disables). v3 default via launcher: 8.",
    )
    parser.add_argument(
        "--dense-oversample",
        type=float,
        default=3.0,
        help="Sampler weight multiplier for dense tiles (1.0 = uniform).",
    )
    parser.add_argument("--dense-min-buildings", type=int, default=4)
    parser.add_argument("--dense-min-interior", type=int, default=40)
    parser.add_argument("--cosine-lr", action="store_true", help="Cosine anneal LR over epochs*steps.")
    parser.add_argument(
        "--cosine-eta-min-ratio",
        type=float,
        default=0.05,
        help="eta_min = lr * ratio under cosine schedule.",
    )
    parser.add_argument("--early-stop-patience", type=int, default=15, help="0 disables.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional prebuilt cache from build_cache.py")
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.cache_dir is not None:
        train_ds = CachedHeatDataset(
            args.cache_dir,
            sigma=args.sigma,
            image_size=args.image_size,
            aug_flip=args.aug_flip,
            aug_jitter=args.aug_jitter,
            aug_rotate_deg=args.aug_rotate_deg,
            seed=args.seed,
        )
        val_ds = CachedHeatDataset(
            args.val_cache_dir or args.cache_dir,
            sigma=args.sigma,
            image_size=args.image_size,
            aug_flip=False,
            aug_jitter=False,
            aug_rotate_deg=0.0,
            seed=args.seed + 1,
        )
        print(
            f"Using tile cache (no live COG): train={args.cache_dir} "
            f"val={args.val_cache_dir or args.cache_dir} sigma={args.sigma} "
            f"aug_flip={args.aug_flip} aug_jitter={args.aug_jitter} "
            f"aug_rotate_deg={args.aug_rotate_deg} density_reweight={args.density_reweight} "
            f"hard_neg_frac={args.hard_neg_frac} neg_ratio={args.neg_ratio} "
            f"pos_edge_weight={args.pos_edge_weight}",
            flush=True,
        )
    else:
        train_ds = HeatAdaptedDataset(
            "train",
            image_size=args.image_size,
            limit=args.limit_train,
            truncate_prob=args.truncate_prob,
            sigma=args.sigma,
        )
        # Val without truncation: matches building-centered inference crops.
        val_ds = HeatAdaptedDataset(
            "val",
            image_size=args.image_size,
            limit=args.limit_val,
            truncate_prob=0.0,
            sigma=args.sigma,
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

    train_sampler = None
    shuffle = True
    if args.cache_dir is not None and args.dense_oversample > 1.0 and hasattr(train_ds, "density_flags"):
        print("Building dense-tile sampler weights…", flush=True)
        flags = train_ds.density_flags(
            min_buildings=args.dense_min_buildings,
            min_interior=args.dense_min_interior,
        )
        weights = [float(args.dense_oversample) if f else 1.0 for f in flags]
        n_dense = sum(1 for f in flags if f)
        print(
            f"dense_tiles={n_dense}/{len(flags)} oversample_x={args.dense_oversample} "
            f"(buildings>={args.dense_min_buildings} or interiors>={args.dense_min_interior})",
            flush=True,
        )
        train_sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(train_ds, shuffle=shuffle, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    print(
        f"train={len(train_ds)} val={len(val_ds)} device={device} "
        f"L={args.interior_weight}*Lint + {args.boundary_weight}*Lbnd + {args.edge_loss_weight}*Ledge",
        flush=True,
    )

    model = HeatAdaptedNet(image_size=args.image_size).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = None
    if args.cosine_lr:
        # Per-step cosine over the full schedule (approx epochs * train_len).
        total_steps = max(1, args.epochs * len(train_loader))
        eta_min = args.lr * float(args.cosine_eta_min_ratio)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps, eta_min=eta_min)
        print(f"cosine LR: steps={total_steps} lr={args.lr} → {eta_min}", flush=True)

    epoch_kwargs = dict(
        interior_weight=args.interior_weight,
        boundary_weight=args.boundary_weight,
        edge_loss_weight=args.edge_loss_weight,
        pos_edge_weight=args.pos_edge_weight,
        hard_neg_frac=args.hard_neg_frac,
        hard_neg_weight=args.hard_neg_weight,
        neg_ratio=args.neg_ratio,
        density_reweight=args.density_reweight,
    )

    history = []
    best = float("inf")
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            optim,
            device,
            train=True,
            scheduler=scheduler,
            **epoch_kwargs,
        )
        va = run_epoch(
            model,
            val_loader,
            optim,
            device,
            train=False,
            **epoch_kwargs,
        )
        lr_now = float(optim.param_groups[0]["lr"])
        row = {"epoch": epoch, "train": tr, "val": va, "lr": lr_now, "elapsed_s": time.time() - t0}
        history.append(row)
        print(
            f"epoch {epoch}: train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} lr={lr_now:.6g}",
            flush=True,
        )
        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "val_loss": va["loss"],
        }
        torch.save(ckpt, args.output / "last.pt")
        if va["loss"] < best:
            best = va["loss"]
            bad_epochs = 0
            torch.save(ckpt, args.output / "best.pt")
        else:
            bad_epochs += 1
            if args.early_stop_patience > 0 and bad_epochs >= args.early_stop_patience:
                print(
                    f"early-stop at epoch {epoch} (patience={args.early_stop_patience}, best={best:.4f})",
                    flush=True,
                )
                break

    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Wrote checkpoints under {args.output} (best val_loss={best:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
