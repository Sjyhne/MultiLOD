"""Train the MultiLOD-adapted HEAT-style model.

Usage (Track A / v4a)::

    PYTHONPATH=. python baselines/lod2/heat_adapted/train.py \
        --epochs 60 --cache-dir .../train_full_mix_mb \
        --val-cache-dir .../val_full_all_mb \
        --output baselines/lod2/heat_adapted/checkpoints/run_gpu_mb_v4a
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.functional import (
    InterpolationMode,
    adjust_brightness,
    adjust_contrast,
    adjust_hue,
    adjust_saturation,
    gaussian_blur as tv_gaussian_blur,
    rotate as tv_rotate,
)

from baselines.common.metrics import edge_detection, match_nodes, node_detection
from baselines.common.tile_graph import NODE_INTERIOR
from baselines.lod2.heat_adapted.dataset import HeatAdaptedDataset
from baselines.lod2.heat_adapted.geometry import render_corner_heatmaps
from baselines.lod2.heat_adapted.model import (
    HeatAdaptedNet,
    focal_heatmap_loss,
    junction_peak_loss,
    junction_separation_loss,
    nms_peaks,
    score_edges,
)


def _color_jitter(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Light brightness / contrast / saturation jitter on a CHW float image in [0,1]."""
    out = image.clone()
    out = (out + float(rng.uniform(-0.08, 0.08))).clamp(0.0, 1.0)
    mean = out.mean(dim=(1, 2), keepdim=True)
    out = ((out - mean) * float(rng.uniform(0.85, 1.15)) + mean).clamp(0.0, 1.0)
    gray = out.mean(dim=0, keepdim=True)
    sat = float(rng.uniform(0.85, 1.15))
    out = (out * sat + gray * (1.0 - sat)).clamp(0.0, 1.0)
    return out


def _photo_aug(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """HEAT-style photometric aug: ColorJitter(p=0.8) + RandomGrayscale(p=0.2) + light blur(p=0.2)."""
    out = image.clone().clamp(0.0, 1.0)
    if rng.random() < 0.8:
        out = adjust_brightness(out, float(rng.uniform(0.75, 1.25)))
        out = adjust_contrast(out, float(rng.uniform(0.75, 1.25)))
        out = adjust_saturation(out, float(rng.uniform(0.75, 1.25)))
        out = adjust_hue(out, float(rng.uniform(-0.06, 0.06)))
    if rng.random() < 0.2:
        luma = 0.2989 * out[0:1] + 0.5870 * out[1:2] + 0.1140 * out[2:3]
        out = luma.expand_as(out).clone()
    if rng.random() < 0.2:
        sig = float(rng.uniform(0.3, 1.0))
        out = tv_gaussian_blur(out, kernel_size=[3, 3], sigma=[sig, sig])
    return out.clamp(0.0, 1.0)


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
    if sample.get("edge_a") is not None and sample["edge_a"].numel():
        ea = sample["edge_a"].clone()
        ea[:, 0] = (w - 1) - ea[:, 0]
        sample["edge_a"] = ea
    if sample.get("edge_b") is not None and sample["edge_b"].numel():
        eb = sample["edge_b"].clone()
        eb[:, 0] = (w - 1) - eb[:, 0]
        sample["edge_b"] = eb
    return sample


def _d4_transform_xy(xy: torch.Tensor, *, h: int, w: int, k: int) -> torch.Tensor:
    """Apply exact D4 dihedral transform ``k in 0..7`` to pixel coords ``(N, 2)``.

    Convention: optional horizontal flip (``k >= 4``), followed by ``rot = k % 4``
    counter-clockwise 90-degree rotations (matching ``torch.rot90(..., dims=(1, 2))``).
    Requires square images (``h == w``) for ``rot in (1, 3)``.
    """
    if xy.numel() == 0:
        return xy.clone()
    out = xy.clone()
    x = out[:, 0].clone()
    y = out[:, 1].clone()
    if (k // 4) == 1:
        x = (w - 1) - x
    rot = k % 4
    if rot == 1:
        # rot90 CCW: (r, c) -> (w - 1 - c, r), i.e. (x, y) -> (y, w - 1 - x)
        x, y = y, (w - 1) - x
    elif rot == 2:
        x, y = (w - 1) - x, (h - 1) - y
    elif rot == 3:
        # rot90 CW: (r, c) -> (c, h - 1 - r), i.e. (x, y) -> (h - 1 - y, x)
        x, y = (h - 1) - y, x
    out[:, 0] = x
    out[:, 1] = y
    return out


def _apply_d4(sample: dict, k: int) -> dict:
    """Exact D4 dihedral symmetry (8x views, zero interpolation blur, zero OOB drops)."""
    k = int(k) % 8
    if k == 0:
        return sample
    image = sample["image"]
    _, h, w = image.shape
    rot = k % 4
    if rot in (1, 3) and h != w:
        raise ValueError(f"D4 90/270 deg rotation requires square image, got {h}x{w}")
    sample = dict(sample)
    img = torch.flip(image, dims=[2]) if (k // 4) == 1 else image
    if rot > 0:
        img = torch.rot90(img, k=rot, dims=(1, 2))
    sample["image"] = img.contiguous()
    sample["nodes_xy"] = _d4_transform_xy(sample["nodes_xy"], h=h, w=w, k=k)
    if sample.get("edge_a") is not None and sample["edge_a"].numel():
        sample["edge_a"] = _d4_transform_xy(sample["edge_a"], h=h, w=w, k=k)
    if sample.get("edge_b") is not None and sample["edge_b"].numel():
        sample["edge_b"] = _d4_transform_xy(sample["edge_b"], h=h, w=w, k=k)
    return sample


def _remap_xy(xy: torch.Tensor, *, cx: float, cy: float, cos_a: float, sin_a: float) -> torch.Tensor:
    """Rotate pixel coords about (cx, cy); positive degrees = CCW on screen (y-down).

    Matches ``torchvision.transforms.functional.rotate(image, angle=+degrees)``.
    """
    if xy.numel() == 0:
        return xy
    x = xy[:, 0] - cx
    y = xy[:, 1] - cy
    # In image y-down coords, CCW rotation by +theta maps (x, y) -> (cos*x + sin*y, -sin*x + cos*y).
    xr = cos_a * x + sin_a * y
    yr = -sin_a * x + cos_a * y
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

    Online options:
    - re-render heatmaps at ``sigma`` from cached nodes
    - exact D4 dihedral symmetry (``aug_d4``) + HEAT photometric aug (``aug_photo``)
    - legacy options: ``aug_flip``, ``aug_jitter``, ``aug_rotate_deg``
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        sigma: float = 1.5,
        image_size: int = 256,
        aug_d4: bool = False,
        aug_photo: bool = False,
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
        self.aug_d4 = bool(aug_d4)
        self.aug_photo = bool(aug_photo)
        self.aug_flip = bool(aug_flip)
        self.aug_jitter = bool(aug_jitter)
        self.aug_rotate_deg = float(aug_rotate_deg)
        self.seed = int(seed)
        self._dense_flags: list[bool] | None = None

    def __len__(self) -> int:
        return len(self.files)

    def density_flags(
        self,
        *,
        min_buildings: int = 4,
        min_interior: int = 40,
    ) -> list[bool]:
        """True for tiles with >=min_buildings roofs or >=min_interior junctions."""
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
        sample = torch.load(self.files[index], map_location="cpu", weights_only=False)
        sample = dict(sample)
        rng = np.random.default_rng(self.seed + index * 10007 + int(time.time() * 1e3) % 100000)

        if self.aug_d4:
            sample = _apply_d4(sample, int(rng.integers(0, 8)))
        else:
            if self.aug_flip and rng.random() < 0.5:
                sample = _horizontal_flip(sample)
            if self.aug_rotate_deg > 0 and rng.random() < 0.5:
                deg = float(rng.uniform(-self.aug_rotate_deg, self.aug_rotate_deg))
                sample = _small_rotation(sample, deg)

        if self.aug_photo:
            sample["image"] = _photo_aug(sample["image"], rng)
        elif self.aug_jitter:
            sample["image"] = _color_jitter(sample["image"], rng)

        nodes = sample["nodes_xy"].numpy().astype(np.float32)
        kinds = sample["node_kind"].numpy().astype(np.int8)
        if len(kinds) == 0 and len(nodes):
            kinds = np.zeros((len(nodes),), dtype=np.int8)
        heat = render_corner_heatmaps(nodes, kinds, self.image_size, sigma=self.sigma)
        sample["heatmaps"] = torch.from_numpy(heat)

        edges = sample["edges"]
        if edges.numel() and sample["nodes_xy"].numel():
            nodes_t = sample["nodes_xy"]
            ea_idx = edges[:, 0].long()
            eb_idx = edges[:, 1].long()
            sample["edge_a"] = nodes_t[ea_idx]
            sample["edge_b"] = nodes_t[eb_idx]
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


_MINER_MAX_PAIRS = 8000


def _mine_negative_indices(
    nodes: torch.Tensor,
    edges_idx: torch.Tensor,
    *,
    target_neg: int,
    hard_frac: float = 0.4,
    generator: torch.Generator | None = None,
    max_pairs: int = _MINER_MAX_PAIRS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized hard + random negative mining on CPU tensors (legacy v3/PR #6 miner)."""
    n = int(nodes.shape[0])
    empty_idx = torch.zeros((0,), dtype=torch.long)
    empty_flag = torch.zeros((0,), dtype=torch.bool)
    if n < 2 or target_neg <= 0:
        return empty_idx, empty_idx, empty_flag

    nodes = nodes.detach()
    adj = torch.zeros((n, n), dtype=torch.bool)
    median_len = 32.0
    comps = torch.arange(n)
    if edges_idx.numel():
        ea = edges_idx[:, 0].long()
        eb = edges_idx[:, 1].long()
        valid = (ea >= 0) & (ea < n) & (eb >= 0) & (eb < n)
        ea, eb = ea[valid], eb[valid]
        if ea.numel():
            adj[ea, eb] = True
            adj[eb, ea] = True
            pos_lengths = torch.linalg.norm(nodes[ea] - nodes[eb], dim=1)
            median_len = float(np.median(pos_lengths.double().numpy()))
            comps = torch.tensor(
                _connected_components(n, list(zip(ea.tolist(), eb.tolist()))), dtype=torch.long
            )

    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        pi, pj = torch.triu_indices(n, n, offset=1)
    else:
        ri = torch.randint(0, n, (max_pairs,), generator=generator)
        rj = torch.randint(0, n, (max_pairs,), generator=generator)
        ok = ri != rj
        lo = torch.minimum(ri, rj)[ok]
        hi = torch.maximum(ri, rj)[ok]
        uniq = torch.unique(lo * n + hi)
        pi, pj = uniq // n, uniq % n
    keep = ~adj[pi, pj]
    pi, pj = pi[keep], pj[keep]

    n_hard = min(int(round(target_neg * hard_frac)), int(pi.numel()))
    if n_hard > 0:
        d = torch.linalg.norm(nodes[pi] - nodes[pj], dim=1).double()
        same = (comps[pi] == comps[pj]).double()
        length_match = torch.exp(-(d - median_len).abs() / max(median_len, 1.0))
        short_bonus = torch.exp(-d / max(median_len * 1.5, 1.0))
        score = 2.0 * same * short_bonus + length_match + 0.15 * same
        order = np.lexsort((pj.numpy(), pi.numpy(), score.numpy()))[::-1][:n_hard]
        order = torch.from_numpy(np.ascontiguousarray(order))
        hard_a, hard_b = pi[order], pj[order]
    else:
        hard_a = hard_b = empty_idx
    ia_parts, ib_parts = [hard_a], [hard_b]
    flags = [torch.ones((hard_a.numel(),), dtype=torch.bool)]
    taken = torch.minimum(hard_a, hard_b) * n + torch.maximum(hard_a, hard_b)

    need = target_neg - int(hard_a.numel())
    budget = target_neg * 40
    while need > 0 and budget > 0:
        m = min(budget, max(32, need * 4))
        budget -= m
        ri = torch.randint(0, n, (m,), generator=generator)
        rj = torch.randint(0, n, (m,), generator=generator)
        ok = (ri != rj) & ~adj[ri, rj]
        ri, rj = ri[ok], rj[ok]
        if ri.numel() == 0:
            continue
        key = torch.minimum(ri, rj) * n + torch.maximum(ri, rj)
        fresh = ~torch.isin(key, taken)
        ri, rj, key = ri[fresh], rj[fresh], key[fresh]
        if ri.numel() == 0:
            continue
        uniq, inv = torch.unique(key, return_inverse=True)
        first = torch.full((uniq.numel(),), ri.numel(), dtype=torch.long)
        first = first.scatter_reduce(0, inv, torch.arange(ri.numel()), reduce="amin")
        sel = torch.sort(first).values[:need]
        ri, rj, key = ri[sel], rj[sel], key[sel]
        ia_parts.append(ri)
        ib_parts.append(rj)
        flags.append(torch.zeros((ri.numel(),), dtype=torch.bool))
        taken = torch.cat([taken, key])
        need -= int(ri.numel())

    return torch.cat(ia_parts), torch.cat(ib_parts), torch.cat(flags)


def _hard_negative_pairs(
    nodes: torch.Tensor,
    edges_idx: torch.Tensor,
    *,
    target_neg: int,
    hard_frac: float = 0.4,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coordinate-returning wrapper around :func:`_mine_negative_indices`."""
    device = nodes.device
    ia, ib, is_hard = _mine_negative_indices(
        nodes.cpu(), edges_idx.cpu(), target_neg=target_neg, hard_frac=hard_frac, generator=generator
    )
    if ia.numel() == 0:
        return nodes.new_zeros((0, 2)), nodes.new_zeros((0, 2)), torch.zeros((0,), dtype=torch.bool, device=device)
    return nodes[ia.to(device)], nodes[ib.to(device)], is_hard.to(device)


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
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Legacy miner-based edge training loss (preserved for v3/PR #6 parity tests)."""
    nodes = sample["nodes_xy"].to(device)
    edge_a = sample["edge_a"].to(device)
    edge_b = sample["edge_b"].to(device)
    if nodes.shape[0] < 2:
        return feat.new_zeros(())

    pos_term = None
    if edge_a.shape[0] > 0:
        pos_logits = model.edge_logits(feat, edge_a, edge_b)
        pos_term = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))

    target_neg = max(int(round(edge_a.shape[0] * float(neg_ratio))), 8)
    nodes_cpu = sample["nodes_xy"].cpu()
    edges_cpu = sample["edges"].cpu() if sample["edges"].numel() else nodes_cpu.new_zeros((0, 2), dtype=torch.long)
    ia, ib, is_hard = _mine_negative_indices(
        nodes_cpu,
        edges_cpu,
        target_neg=target_neg,
        hard_frac=hard_neg_frac,
        generator=generator,
    )
    na = nodes[ia.to(device)]
    nb = nodes[ib.to(device)]
    is_hard = is_hard.to(device)
    neg_term = None
    if na.shape[0] > 0:
        neg_logits = model.edge_logits(feat, na, nb)
        per = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits), reduction="none")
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


def mix_pred_and_gt_corners(
    gt_nodes: torch.Tensor,
    gt_edges: torch.Tensor,
    junction_logits: torch.Tensor,
    *,
    image_size: int = 256,
    peak_thresh: float = 0.08,
    nms_kernel: int = 5,
    match_dist: float = 5.0,
    max_corners: int = 250,
    max_fp_corners: int = 80,
    gt_jitter_std: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Port of upstream HEAT's ``get_edge_label_mix_gt`` for live predicted + FP corner training.

    Extracts live predicted peaks from ``junction_logits.detach()`` (interior + boundary),
    greedily matches them 1-to-1 to GT corners within ``match_dist`` px:
    - Matched GT corners are replaced with the live predicted corner coordinates.
    - Unmatched GT corners receive mild Gaussian jitter (``gt_jitter_std``) so edge
      endpoints stay robust to 1-2 px localization noise from epoch 1.
    - Highest-confidence unmatched predicted peaks (FPs) are appended up to ``max_fp_corners``
      and ``max_corners``; all edges incident to FP corners are labeled 0 automatically.
    """
    device = gt_nodes.device
    n_gt = int(gt_nodes.shape[0])
    mixed_gt = gt_nodes.clone()

    heat = torch.sigmoid(junction_logits[0].detach())
    p_int = nms_peaks(heat[0], threshold=float(peak_thresh), nms_kernel=int(nms_kernel), topk=180)
    p_bnd = nms_peaks(heat[1], threshold=float(peak_thresh), nms_kernel=int(nms_kernel), topk=60)
    parts_xy = []
    parts_sc = []
    if p_int.shape[0] > 0:
        parts_xy.append(p_int)
        parts_sc.append(heat[0][p_int[:, 1].long(), p_int[:, 0].long()])
    if p_bnd.shape[0] > 0:
        parts_xy.append(p_bnd)
        parts_sc.append(heat[1][p_bnd[:, 1].long(), p_bnd[:, 0].long()])
    if parts_xy:
        pred_peaks = torch.cat(parts_xy, dim=0)
        pred_scores = torch.cat(parts_sc, dim=0)
        order_sc = torch.argsort(pred_scores, descending=True)
        pred_peaks = pred_peaks[order_sc]
    else:
        pred_peaks = gt_nodes.new_zeros((0, 2))

    n_pred = int(pred_peaks.shape[0])
    gt_matched = torch.zeros((n_gt,), dtype=torch.bool, device=device)
    pred_matched = torch.zeros((n_pred,), dtype=torch.bool, device=device)

    if n_gt > 0 and n_pred > 0:
        dist = torch.cdist(pred_peaks, gt_nodes)
        pi, gi = torch.where(dist <= float(match_dist))
        if pi.numel() > 0:
            order = torch.argsort(dist[pi, gi])
            pi_list = pi[order].cpu().tolist()
            gi_list = gi[order].cpu().tolist()
            used_p: set[int] = set()
            used_g: set[int] = set()
            mp: list[int] = []
            mg: list[int] = []
            for p_i, g_i in zip(pi_list, gi_list):
                if p_i in used_p or g_i in used_g:
                    continue
                used_p.add(p_i)
                used_g.add(g_i)
                mp.append(p_i)
                mg.append(g_i)
            if mp:
                mp_t = torch.tensor(mp, dtype=torch.long, device=device)
                mg_t = torch.tensor(mg, dtype=torch.long, device=device)
                mixed_gt[mg_t] = pred_peaks[mp_t]
                gt_matched[mg_t] = True
                pred_matched[mp_t] = True

    unmatched_gt = ~gt_matched
    if float(gt_jitter_std) > 0.0 and bool(unmatched_gt.any()):
        n_unm = int(unmatched_gt.sum().item())
        noise = torch.randn((n_unm, 2), generator=generator, dtype=mixed_gt.dtype).to(device) * float(gt_jitter_std)
        mixed_gt[unmatched_gt] = (mixed_gt[unmatched_gt] + noise).clamp(0.0, float(image_size - 1))

    fp_peaks = pred_peaks[~pred_matched]
    fp_budget = min(int(max_fp_corners), max(24, 2 * max(n_gt, 1)), max(0, int(max_corners) - n_gt))
    fp_sel = fp_peaks[:fp_budget]
    mixed_corners = torch.cat([mixed_gt, fp_sel], dim=0) if fp_sel.shape[0] > 0 else mixed_gt
    stats = {
        "n_gt": n_gt,
        "n_matched": int(gt_matched.sum().item()),
        "n_fp": int(fp_sel.shape[0]),
    }
    return mixed_corners, gt_edges, stats


def all_pairs_edge_loss(
    model: HeatAdaptedNet,
    feat: torch.Tensor,
    corners: torch.Tensor,
    gt_edges: torch.Tensor,
    *,
    max_edge_len_frac: float = 0.55,
    pos_weight: float = 3.0,
    ohem_hard_ratio: float = 8.0,
    ohem_rand_ratio: float = 4.0,
    max_neg_pairs: int = 8192,
    train: bool = True,
    generator: torch.Generator | None = None,
    stage2_pos_weight: float = 2.0,
    stage1_loss_weight: float = 0.5,
    stage2_loss_weight: float = 1.0,
    stage3_loss_weight: float = 0.5,
    stage_losses: dict[str, float] | None = None,
) -> torch.Tensor:
    """Vectorized GPU distance-gated all-pairs edge loss with calibrated pos_weight + OHEM.

    - Scores all positive GT edges + all distance-gated non-edges (``len <= max_edge_len_frac * W``)
      in a single vectorized forward pass on GPU (capped at ``max_neg_pairs`` on extreme tiles).
    - In train: applies OHEM (all positives + top ``ohem_hard_ratio * M_pos`` hardest negatives +
      ``ohem_rand_ratio * M_pos`` random negatives) with unified calibrated ``pos_weight``.
    - In val: 100% deterministic over all distance-gated pairs (zero RNG).
    - When ``model.edge_head == "transformer"`` (Track B / v4b): additionally runs Stage 2
      (top-K Image+Geometry Edge Transformer) and Stage 3 (weight-sharing Geometry-Only
      refinement pass) with auxiliary supervision across all three stages.
    """
    n = int(corners.shape[0])
    if n < 2:
        return feat.new_zeros(())
    device = corners.device

    adj = torch.zeros((n, n), dtype=torch.bool, device=device)
    if gt_edges.numel() > 0:
        ea = gt_edges[:, 0].long()
        eb = gt_edges[:, 1].long()
        valid = (ea >= 0) & (ea < n) & (eb >= 0) & (eb < n) & (ea != eb)
        ea, eb = ea[valid], eb[valid]
        if ea.numel() > 0:
            lo = torch.minimum(ea, eb)
            hi = torch.maximum(ea, eb)
            uniq = torch.unique(lo * n + hi)
            pos_i = torch.div(uniq, n, rounding_mode="floor")
            pos_j = uniq % n
            adj[pos_i, pos_j] = True
            adj[pos_j, pos_i] = True
        else:
            pos_i = pos_j = torch.zeros((0,), dtype=torch.long, device=device)
    else:
        pos_i = pos_j = torch.zeros((0,), dtype=torch.long, device=device)

    max_len = float(max_edge_len_frac) * float(model.image_size)
    dist = torch.cdist(corners.float(), corners.float())
    neg_mask = torch.triu((dist <= max_len) & ~adj, diagonal=1)
    neg_i, neg_j = torch.where(neg_mask)

    if neg_i.numel() > int(max_neg_pairs):
        m_all = int(neg_i.numel())
        if train:
            if generator is not None:
                sel = torch.randperm(m_all, generator=generator)[: int(max_neg_pairs)].to(device)
            else:
                sel = torch.randperm(m_all, device=device)[: int(max_neg_pairs)]
        else:
            # Deterministic: retain the closest negative pairs (hardest geometric chords).
            sel = torch.topk(dist[neg_i, neg_j], k=int(max_neg_pairs), largest=False, sorted=True).indices
        neg_i, neg_j = neg_i[sel], neg_j[sel]

    all_i = torch.cat([pos_i, neg_i], dim=0)
    all_j = torch.cat([pos_j, neg_j], dim=0)
    if all_i.numel() == 0:
        return feat.new_zeros(())

    is_transformer = model.edge_head == "transformer"
    if is_transformer:
        img_vec, scalar_geom, geom_in = model._extract_loi_and_geom(
            feat, corners[all_i], corners[all_j], include_pe=True
        )
        assert geom_in is not None
        all_logits = model.edge_mlp(torch.cat([img_vec, scalar_geom], dim=1)).squeeze(-1)
    else:
        all_logits = model.edge_logits(feat, corners[all_i], corners[all_j])

    all_logits_f32 = all_logits.float()
    m_pos = int(pos_i.numel())
    m_neg = int(neg_i.numel())
    pos_logits = all_logits_f32[:m_pos]
    neg_logits = all_logits_f32[m_pos:]

    loss_pos = (
        F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits), reduction="none")
        if m_pos > 0
        else all_logits_f32.new_zeros((0,))
    )
    loss_neg = (
        F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits), reduction="none")
        if m_neg > 0
        else all_logits_f32.new_zeros((0,))
    )

    m_neg_eff = m_neg
    if train and m_neg > 0 and (float(ohem_hard_ratio) > 0.0 or float(ohem_rand_ratio) > 0.0):
        base_n = max(m_pos, 1)
        k_hard = min(m_neg, max(int(round(float(ohem_hard_ratio) * base_n)), 64)) if ohem_hard_ratio > 0 else 0
        k_rand = min(m_neg - k_hard, max(int(round(float(ohem_rand_ratio) * base_n)), 32)) if ohem_rand_ratio > 0 else 0
        if k_hard + k_rand < m_neg:
            order = torch.argsort(loss_neg.detach(), descending=True)
            hard_idx = order[:k_hard]
            rest_idx = order[k_hard:]
            if k_rand > 0 and rest_idx.numel() > 0:
                if generator is not None:
                    r_sel = torch.randperm(int(rest_idx.numel()), generator=generator)[:k_rand].to(device)
                else:
                    r_sel = torch.randperm(int(rest_idx.numel()), device=device)[:k_rand]
                sel_idx = torch.cat([hard_idx, rest_idx[r_sel]], dim=0)
            else:
                sel_idx = hard_idx
            loss_neg = loss_neg[sel_idx]
            m_neg_eff = int(loss_neg.numel())

    pw = float(pos_weight)
    denom = pw * float(m_pos) + float(m_neg_eff)
    if denom <= 0.0:
        return feat.new_zeros(())
    loss_s1 = (pw * loss_pos.sum() + loss_neg.sum()) / denom

    if not is_transformer:
        return loss_s1

    # Stage 2 & Stage 3 candidate selection: top-K = min(max(3*N, 256), 1024) (+ all GT in train).
    m_total = int(all_i.numel())
    k_budget = model.stage2_budget(n, m_total)
    if train:
        pos_sel = torch.arange(m_pos, device=device, dtype=torch.long)
        k_neg_target = min(m_neg, max(k_budget - m_pos, min(128, m_neg)))
        if k_neg_target > 0:
            neg_s1 = neg_logits.detach()
            k_neg_hard = min(m_neg, int(round(0.8 * k_neg_target)))
            k_neg_rand = min(m_neg - k_neg_hard, k_neg_target - k_neg_hard)
            if k_neg_hard + k_neg_rand >= m_neg:
                neg_sel = torch.arange(m_neg, device=device, dtype=torch.long) + m_pos
            else:
                order_n = torch.argsort(neg_s1, descending=True)
                hard_n = order_n[:k_neg_hard]
                rest_n = order_n[k_neg_hard:]
                if k_neg_rand > 0 and rest_n.numel() > 0:
                    if generator is not None:
                        rn = torch.randperm(int(rest_n.numel()), generator=generator)[:k_neg_rand].to(device)
                    else:
                        rn = torch.randperm(int(rest_n.numel()), device=device)[:k_neg_rand]
                    neg_sel = torch.cat([hard_n, rest_n[rn]], dim=0) + m_pos
                else:
                    neg_sel = hard_n + m_pos
            top_idx = torch.cat([pos_sel, neg_sel], dim=0)
        else:
            top_idx = pos_sel
    else:
        # Deterministic validation matching inference.
        if k_budget < m_total:
            top_idx = torch.topk(all_logits_f32, k=k_budget, largest=True, sorted=True).indices
        else:
            top_idx = torch.arange(m_total, device=device, dtype=torch.long)

    if top_idx.numel() == 0:
        return loss_s1

    y_k = (top_idx < m_pos).float()
    img_k = img_vec[top_idx]
    geom_k = geom_in[top_idx]

    # Stage 2 (B2): Image + Geometry Edge Transformer (unconditioned -> matches inference).
    s2_logits = model.forward_stage2(img_k, geom_k)
    pw2 = float(stage2_pos_weight)
    w2 = torch.where(y_k > 0.5, torch.full_like(y_k, pw2), torch.ones_like(y_k))
    loss_s2 = (
        F.binary_cross_entropy_with_logits(s2_logits.float(), y_k, reduction="none") * w2
    ).sum() / w2.sum().clamp_min(1.0)

    # Stage 3 (B3): Weight-sharing Geometry-Only Refinement pass (zero image features).
    k_sel = int(top_idx.numel())
    if train:
        p_s2 = torch.sigmoid(s2_logits.detach().float())
        if generator is not None:
            u_tf = float(torch.rand((1,), generator=generator).item())
            u_mr = float(torch.rand((1,), generator=generator).item())
            u_mask = torch.rand((k_sel,), generator=generator).to(device)
        else:
            u_tf = float(torch.rand((1,), device=device).item())
            u_mr = float(torch.rand((1,), device=device).item())
            u_mask = torch.rand((k_sel,), device=device)
        # 50% GT teacher forcing (clean topology), 50% Stage-2 probabilities (noise robustness).
        p_src = y_k if u_tf < 0.5 else p_s2
        mask_ratio = 0.35 + 0.40 * u_mr
        is_masked = u_mask < mask_ratio
        if not bool(is_masked.any()):
            is_masked[0] = True
        vis = (~is_masked).float()
        cond_s3 = torch.stack([p_src * vis, (1.0 - p_src) * vis, 1.0 - vis], dim=-1)
        s3_logits = model.forward_stage3(geom_k, cond_s3)
        mask_w = torch.where(is_masked, torch.ones_like(y_k), torch.full_like(y_k, 0.25))
        w3 = w2 * mask_w
        loss_s3 = (
            F.binary_cross_entropy_with_logits(s3_logits.float(), y_k, reduction="none") * w3
        ).sum() / w3.sum().clamp_min(1.0)
    else:
        cond_s3 = model.build_stage3_cond(s2_logits)
        s3_logits = model.forward_stage3(geom_k, cond_s3)
        loss_s3 = (
            F.binary_cross_entropy_with_logits(s3_logits.float(), y_k, reduction="none") * w2
        ).sum() / w2.sum().clamp_min(1.0)

    if stage_losses is not None:
        stage_losses["s1"] = float(loss_s1.item())
        stage_losses["s2"] = float(loss_s2.item())
        stage_losses["s3"] = float(loss_s3.item())

    ws1 = float(stage1_loss_weight)
    ws2 = float(stage2_loss_weight)
    ws3 = float(stage3_loss_weight)
    w_sum = max(ws1 + ws2 + ws3, 1e-6)
    return (ws1 * loss_s1 + ws2 * loss_s2 + ws3 * loss_s3) / w_sum


def _interior_gt_from_sample(sample: dict) -> tuple[np.ndarray, np.ndarray]:
    nodes = sample["nodes_xy"].cpu().numpy()
    kinds = sample["node_kind"].cpu().numpy() if sample.get("node_kind") is not None else np.zeros((len(nodes),), dtype=np.int64)
    edges = sample["edges"].cpu().numpy() if sample.get("edges") is not None else np.zeros((0, 2), dtype=np.int64)
    keep = np.where(kinds == NODE_INTERIOR)[0]
    remap = {int(old): new for new, old in enumerate(keep.tolist())}
    gt_nodes = nodes[keep].astype(np.float64)
    gt_edges = []
    for a, b in edges:
        a_i, b_i = int(a), int(b)
        if a_i in remap and b_i in remap:
            gt_edges.append([remap[a_i], remap[b_i]])
    return gt_nodes, np.asarray(gt_edges, dtype=np.int64)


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
    focal_norm_pos: bool = False,
    peak_loss_weight: float = 0.0,
    peak_contrast_weight: float = 0.5,
    peak_contrast_radius: int = 3,
    peak_contrast_margin: float = 0.20,
    sep_loss_weight: float = 0.0,
    sep_min_dist: float = 4.0,
    sep_max_dist: float = 12.0,
    sep_margin: float = 0.18,
    sep_mid_ceiling: float = 0.28,
    edge_loss_mode: str = "miner",
    max_edge_len_frac: float = 0.55,
    all_pairs_pos_weight: float = 3.0,
    ohem_hard_ratio: float = 8.0,
    ohem_rand_ratio: float = 4.0,
    max_neg_pairs: int = 8192,
    mix_pred_corners: bool = False,
    mix_peak_thresh: float = 0.08,
    mix_match_dist: float = 5.0,
    mix_max_corners: int = 250,
    mix_max_fp: int = 80,
    mix_gt_jitter: float = 1.0,
    stage1_loss_weight: float = 0.5,
    stage2_loss_weight: float = 1.0,
    stage3_loss_weight: float = 0.5,
    stage2_pos_weight: float = 2.0,
    grad_accum: int = 1,
    grad_clip: float = 0.0,
    log_every: int = 100,
    scheduler=None,
    neg_generator: torch.Generator | None = None,
    neg_seed: int | None = None,
    eval_decode: bool = False,
    eval_decode_stride: int = 5,
    eval_decode_peak: float = 0.30,
    eval_decode_edge: float = 0.50,
    eval_decode_topk: int = 350,
    eval_decode_crossing_nms: bool = True,
    eval_decode_dist_px: float = 5.0,
) -> dict:
    """One pass over ``loader``."""
    model.train(train)
    total = 0.0
    total_int = 0.0
    total_bnd = 0.0
    total_edge = 0.0
    total_peak = 0.0
    total_sep = 0.0
    n = 0

    accum = max(1, int(grad_accum))
    accum_count = 0
    if train:
        optimizer.zero_grad(set_to_none=True)

    # Decoded micro-F1 accumulators (val only when eval_decode=True)
    n_tp = n_fp = n_fn = 0
    e_tp = e_fp = e_fn = 0
    decode_tiles = 0

    for batch in loader:
        sample = batch[0]
        generator = neg_generator
        if neg_seed is not None:
            generator = torch.Generator().manual_seed(int(neg_seed) + n)
        image = sample["image"].unsqueeze(0).to(device)
        heat = sample["heatmaps"].unsqueeze(0).to(device)
        with torch.set_grad_enabled(train):
            out = model(image)
            logits = out["junction_logits"]
            loss_int = focal_heatmap_loss(
                logits[:, 0],
                heat[:, 0],
                density_reweight=density_reweight,
                normalize_by_pos=focal_norm_pos,
            )
            loss_bnd = focal_heatmap_loss(
                logits[:, 1],
                heat[:, 1],
                density_reweight=False,
                normalize_by_pos=focal_norm_pos,
            )
            loss_peak = logits.new_zeros(())
            loss_sep = logits.new_zeros(())
            nodes_xy = sample["nodes_xy"].to(device)
            if sample.get("node_kind") is not None:
                kinds = sample["node_kind"].to(device)
            else:
                kinds = torch.zeros((nodes_xy.shape[0],), dtype=torch.long, device=device)
            if float(peak_loss_weight) > 0.0:
                loss_peak = junction_peak_loss(
                    logits,
                    nodes_xy,
                    kinds,
                    image_size=int(model.image_size),
                    interior_weight=1.0,
                    boundary_weight=0.5,
                    contrast_weight=float(peak_contrast_weight),
                    contrast_radius=int(peak_contrast_radius),
                    contrast_margin=float(peak_contrast_margin),
                )
            if float(sep_loss_weight) > 0.0:
                loss_sep = junction_separation_loss(
                    logits,
                    nodes_xy,
                    kinds,
                    image_size=int(model.image_size),
                    min_dist=float(sep_min_dist),
                    max_dist=float(sep_max_dist),
                    margin=float(sep_margin),
                    mid_ceiling=float(sep_mid_ceiling),
                    interior_weight=1.0,
                    boundary_weight=0.5,
                )
            if edge_loss_mode == "all_pairs":
                gt_nodes = sample["nodes_xy"].to(device)
                gt_edges = (
                    sample["edges"].to(device)
                    if sample["edges"].numel()
                    else torch.zeros((0, 2), dtype=torch.long, device=device)
                )
                if train and mix_pred_corners:
                    corners, edges_for_loss, _ = mix_pred_and_gt_corners(
                        gt_nodes,
                        gt_edges,
                        logits,
                        image_size=model.image_size,
                        peak_thresh=mix_peak_thresh,
                        match_dist=mix_match_dist,
                        max_corners=mix_max_corners,
                        max_fp_corners=mix_max_fp,
                        gt_jitter_std=mix_gt_jitter,
                        generator=generator,
                    )
                else:
                    corners, edges_for_loss = gt_nodes, gt_edges
                loss_edge = all_pairs_edge_loss(
                    model,
                    out["feat"],
                    corners,
                    edges_for_loss,
                    max_edge_len_frac=max_edge_len_frac,
                    pos_weight=all_pairs_pos_weight,
                    ohem_hard_ratio=ohem_hard_ratio,
                    ohem_rand_ratio=ohem_rand_ratio,
                    max_neg_pairs=max_neg_pairs,
                    train=train,
                    generator=generator,
                    stage1_loss_weight=stage1_loss_weight,
                    stage2_loss_weight=stage2_loss_weight,
                    stage3_loss_weight=stage3_loss_weight,
                    stage2_pos_weight=stage2_pos_weight,
                )
            else:
                loss_edge = edge_training_loss(
                    model,
                    out["feat"],
                    sample,
                    device,
                    pos_edge_weight=pos_edge_weight,
                    hard_neg_frac=hard_neg_frac,
                    hard_neg_weight=hard_neg_weight,
                    neg_ratio=neg_ratio,
                    generator=generator,
                )
            loss = (
                interior_weight * loss_int
                + boundary_weight * loss_bnd
                + edge_loss_weight * loss_edge
                + float(peak_loss_weight) * loss_peak
                + float(sep_loss_weight) * loss_sep
            )
            if train:
                (loss / float(accum)).backward()
                accum_count += 1
                if accum_count >= accum:
                    if float(grad_clip) > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    accum_count = 0

        if (not train) and eval_decode and (n % max(1, int(eval_decode_stride)) == 0):
            with torch.no_grad():
                h_int = torch.sigmoid(logits[0, NODE_INTERIOR])
                pred_corners = nms_peaks(
                    h_int,
                    threshold=float(eval_decode_peak),
                    nms_kernel=5,
                    topk=int(eval_decode_topk),
                )
                pred_edges = score_edges(
                    model,
                    out["feat"],
                    pred_corners,
                    float(eval_decode_edge),
                    max_len_frac=max_edge_len_frac,
                    crossing_nms=bool(eval_decode_crossing_nms),
                )
                pred_xy = pred_corners.detach().cpu().numpy().astype(np.float64)
                gt_xy, gt_e = _interior_gt_from_sample(sample)
                matches, _ = match_nodes(pred_xy, gt_xy, float(eval_decode_dist_px))
                nd = node_detection(pred_xy, gt_xy, float(eval_decode_dist_px))
                ed = edge_detection(pred_edges, gt_e, matches)
                n_tp += nd["tp"]
                n_fp += nd["fp"]
                n_fn += nd["fn"]
                e_tp += ed["tp"]
                e_fp += ed["fp"]
                e_fn += ed["fn"]
                decode_tiles += 1

        total += float(loss.item())
        total_int += float(loss_int.item())
        total_bnd += float(loss_bnd.item())
        total_edge += float(loss_edge.item())
        total_peak += float(loss_peak.item())
        total_sep += float(loss_sep.item())
        n += 1
        if log_every and n % log_every == 0:
            print(
                f"  step {n}: loss={total / n:.4f} (int={total_int / n:.4f} bnd={total_bnd / n:.4f} "
                f"edge={total_edge / n:.4f} peak={total_peak / n:.4f} sep={total_sep / n:.4f})",
                flush=True,
            )

    if train and accum_count > 0:
        if float(grad_clip) > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    denom = max(n, 1)
    result = {
        "loss": total / denom,
        "loss_int": total_int / denom,
        "loss_bnd": total_bnd / denom,
        "loss_edge": total_edge / denom,
        "loss_peak": total_peak / denom,
        "loss_sep": total_sep / denom,
        "n": n,
    }
    if (not train) and eval_decode and decode_tiles > 0:
        n_prec = 1.0 if (n_tp + n_fp) == 0 else n_tp / (n_tp + n_fp)
        n_rec = 1.0 if (n_tp + n_fn) == 0 else n_tp / (n_tp + n_fn)
        n_f1 = 0.0 if (n_prec + n_rec) == 0 else 2.0 * n_prec * n_rec / (n_prec + n_rec)
        e_prec = 1.0 if (e_tp + e_fp) == 0 else e_tp / (e_tp + e_fp)
        e_rec = 1.0 if (e_tp + e_fn) == 0 else e_tp / (e_tp + e_fn)
        e_f1 = 0.0 if (e_prec + e_rec) == 0 else 2.0 * e_prec * e_rec / (e_prec + e_rec)
        result.update(
            {
                "decode_tiles": decode_tiles,
                "node_f1": n_f1,
                "node_precision": n_prec,
                "node_recall": n_rec,
                "edge_f1": e_f1,
                "edge_precision": e_prec,
                "edge_recall": e_rec,
            }
        )
    return result


def checkpoint_image_size(ckpt: dict) -> int:
    """Image size that ``HeatAdaptedNet.from_checkpoint`` will build."""
    arch = ckpt.get("arch")
    if isinstance(arch, dict):
        return int(arch.get("image_size", 256))
    args = ckpt.get("args", {}) or {}
    return int(args.get("image_size", 256))


def should_decode_val(select_by: str, val_decode_every: int, epoch: int) -> bool:
    """Node- and edge-F1 selection need a decode on every validation epoch."""
    if select_by in ("edge_f1", "node_f1"):
        return True
    return int(val_decode_every) > 0 and (int(epoch) % int(val_decode_every) == 0)


def node_f1_checkpoint_improves(
    node_f1: float,
    edge_f1: float,
    best_node_f1: float,
    best_edge_f1: float,
) -> bool:
    """True when this epoch should replace ``best.pt`` under node-F1 selection."""
    return (node_f1 > best_node_f1) or (node_f1 == best_node_f1 and edge_f1 > best_edge_f1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional checkpoint to fine-tune. Architecture is taken from the checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)

    # Architecture (Track A v4a defaults; Track B v4b via --backbone resnet50_fpn --edge-head transformer;
    # SAM 2.1 via --backbone sam21_hiera_fpn --sam21-variant small|base_plus|...)
    parser.add_argument("--norm", choices=("gn", "bn"), default="gn")
    parser.add_argument(
        "--backbone",
        choices=("unet", "resnet50_fpn", "sam21_hiera_fpn"),
        default="unet",
    )
    parser.add_argument(
        "--pretrained-backbone",
        dest="pretrained_backbone",
        action="store_true",
        default=False,
        help="Load ImageNet (resnet50_fpn) or SAM 2.1 (sam21_hiera_fpn) pretrained weights.",
    )
    parser.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=0.1,
        help="LR multiplier on pretrained backbone (ResNet-50 / SAM 2.1 Hiera+FPN).",
    )
    parser.add_argument(
        "--sam21-variant",
        choices=("tiny", "small", "base_plus", "large"),
        default="small",
        help="SAM 2.1 Hiera size when backbone=sam21_hiera_fpn.",
    )
    parser.add_argument(
        "--sam21-checkpoint",
        type=str,
        default=None,
        help="Optional path to sam2.1_hiera_*.pt (defaults to baselines/.../checkpoints/sam21/).",
    )
    parser.add_argument("--edge-head", choices=("loi", "legacy", "transformer"), default="loi")
    parser.add_argument("--loi-points", type=int, default=11)
    parser.add_argument("--edge-feat-dim", type=int, default=64)
    parser.add_argument("--edge-hidden", type=int, default=192)
    parser.add_argument("--head-bias-init", type=float, default=-2.19)
    parser.add_argument("--fpn-dim", type=int, default=128)
    parser.add_argument("--transformer-dim", type=int, default=256)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--transformer-ffn-dim", type=int, default=512)
    parser.add_argument("--transformer-dropout", type=float, default=0.1)
    parser.add_argument("--stage2-k-mult", type=int, default=3)
    parser.add_argument("--stage2-k-min", type=int, default=256)
    parser.add_argument("--stage2-k-max", type=int, default=1024)
    parser.add_argument("--geom-pe-freqs", type=int, default=16)
    parser.add_argument("--refine-weight", type=float, default=0.35, help="Blend w for Stage-3 at inference.")
    parser.add_argument("--stage1-loss-weight", type=float, default=0.5)
    parser.add_argument("--stage2-loss-weight", type=float, default=1.0)
    parser.add_argument("--stage3-loss-weight", type=float, default=0.5)
    parser.add_argument("--stage2-pos-weight", type=float, default=2.0)

    # Loss weights & heatmap focal normalization
    parser.add_argument("--interior-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=0.25)
    parser.add_argument("--edge-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--peak-loss-weight",
        type=float,
        default=0.0,
        help="Weight of GT-junction peak BCE + local-contrast loss (0 disables).",
    )
    parser.add_argument("--peak-contrast-weight", type=float, default=0.5)
    parser.add_argument("--peak-contrast-radius", type=int, default=3)
    parser.add_argument("--peak-contrast-margin", type=float, default=0.20)
    parser.add_argument(
        "--sep-loss-weight",
        type=float,
        default=0.0,
        help="Weight of nearby-junction midpoint valley loss (0 disables).",
    )
    parser.add_argument("--sep-min-dist", type=float, default=4.0)
    parser.add_argument("--sep-max-dist", type=float, default=12.0)
    parser.add_argument("--sep-margin", type=float, default=0.18)
    parser.add_argument("--sep-mid-ceiling", type=float, default=0.28)
    parser.add_argument("--sigma", type=float, default=1.5, help="Junction heatmap Gaussian sigma.")
    parser.add_argument(
        "--focal-norm-pos",
        dest="focal_norm_pos",
        action="store_true",
        default=True,
        help="Normalize focal heatmap loss by N_pos (CenterNet standard, default on).",
    )
    parser.add_argument("--no-focal-norm-pos", dest="focal_norm_pos", action="store_false")
    parser.add_argument(
        "--density-reweight",
        dest="density_reweight",
        action="store_true",
        default=False,
        help="Density reweight on interior heatmap positives (default off in v4a).",
    )
    parser.add_argument("--no-density-reweight", dest="density_reweight", action="store_false")

    # Edge training mode: Track A all_pairs (default) vs legacy miner
    parser.add_argument("--edge-loss-mode", choices=("all_pairs", "miner"), default="all_pairs")
    parser.add_argument("--max-edge-len-frac", type=float, default=0.55)
    parser.add_argument("--all-pairs-pos-weight", type=float, default=3.0)
    parser.add_argument("--ohem-hard-ratio", type=float, default=8.0)
    parser.add_argument("--ohem-rand-ratio", type=float, default=4.0)
    parser.add_argument("--max-neg-pairs", type=int, default=8192)

    # Live predicted + FP corner mixing (A3)
    parser.add_argument("--mix-pred-corners", dest="mix_pred_corners", action="store_true", default=True)
    parser.add_argument("--no-mix-pred-corners", dest="mix_pred_corners", action="store_false")
    parser.add_argument("--mix-peak-thresh", type=float, default=0.08)
    parser.add_argument("--mix-match-dist", type=float, default=5.0)
    parser.add_argument("--mix-max-corners", type=int, default=250)
    parser.add_argument("--mix-max-fp", type=int, default=80)
    parser.add_argument("--mix-gt-jitter", type=float, default=1.0)

    # Legacy miner args (kept for backward compatibility)
    parser.add_argument("--pos-edge-weight", type=float, default=1.75)
    parser.add_argument("--hard-neg-frac", type=float, default=0.4)
    parser.add_argument("--hard-neg-weight", type=float, default=1.15)
    parser.add_argument("--neg-ratio", type=float, default=3.0)

    # Augmentation
    parser.add_argument("--truncate-prob", type=float, default=0.5)
    parser.add_argument("--aug-d4", action="store_true", help="Exact D4 dihedral symmetry (8x views).")
    parser.add_argument("--aug-photo", action="store_true", help="HEAT-style photometric augmentation.")
    parser.add_argument("--aug-flip", action="store_true", help="Legacy horizontal flip.")
    parser.add_argument("--aug-jitter", action="store_true", help="Legacy light color jitter.")
    parser.add_argument("--aug-rotate-deg", type=float, default=0.0, help="Legacy mild rotate (0 disables).")

    # Sampling & schedule
    parser.add_argument("--dense-oversample", type=float, default=2.0)
    parser.add_argument("--dense-min-buildings", type=int, default=4)
    parser.add_argument("--dense-min-interior", type=int, default=40)
    parser.add_argument("--cosine-lr", action="store_true", help="Cosine anneal LR over epochs*steps.")
    parser.add_argument("--cosine-eta-min-ratio", type=float, default=0.02)
    parser.add_argument("--early-stop-patience", type=int, default=15, help="0 disables.")

    # Checkpoint selection & fast val decode
    parser.add_argument("--select-by", choices=("edge_f1", "node_f1", "val_loss"), default="edge_f1")
    parser.add_argument("--val-decode-every", type=int, default=1)
    parser.add_argument("--val-decode-stride", type=int, default=5)
    parser.add_argument("--val-decode-peak", type=float, default=0.30)
    parser.add_argument("--val-decode-edge", type=float, default=0.50)
    parser.add_argument("--val-decode-topk", type=int, default=350)
    parser.add_argument("--val-decode-crossing-nms", dest="val_decode_crossing_nms", action="store_true", default=True)
    parser.add_argument("--no-val-decode-crossing-nms", dest="val_decode_crossing_nms", action="store_false")

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-neg-seed", type=int, default=12345)
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    init_ckpt = None
    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        ckpt_size = checkpoint_image_size(init_ckpt)
        if int(args.image_size) != ckpt_size:
            raise SystemExit(
                f"--init-from {args.init_from} image size {ckpt_size} "
                f"!= --image-size {int(args.image_size)}; refusing to train with mismatched targets"
            )

    if args.cache_dir is not None:
        train_ds = CachedHeatDataset(
            args.cache_dir,
            sigma=args.sigma,
            image_size=args.image_size,
            aug_d4=args.aug_d4,
            aug_photo=args.aug_photo,
            aug_flip=args.aug_flip,
            aug_jitter=args.aug_jitter,
            aug_rotate_deg=args.aug_rotate_deg,
            seed=args.seed,
        )
        val_ds = CachedHeatDataset(
            args.val_cache_dir or args.cache_dir,
            sigma=args.sigma,
            image_size=args.image_size,
            aug_d4=False,
            aug_photo=False,
            aug_flip=False,
            aug_jitter=False,
            aug_rotate_deg=0.0,
            seed=args.seed + 1,
        )
        if args.limit_train is not None:
            train_ds.files = train_ds.files[: int(args.limit_train)]
        if args.limit_val is not None:
            val_ds.files = val_ds.files[: int(args.limit_val)]
        print(
            f"Using tile cache: train={args.cache_dir} ({len(train_ds)}) val={args.val_cache_dir or args.cache_dir} ({len(val_ds)}) "
            f"sigma={args.sigma} norm={args.norm} backbone={args.backbone} pretrained={args.pretrained_backbone} "
            f"edge_head={args.edge_head}(loi={args.loi_points}) "
            f"edge_loss={args.edge_loss_mode}(pw={args.all_pairs_pos_weight},ohem={args.ohem_hard_ratio}/{args.ohem_rand_ratio}) "
            f"mix_pred={args.mix_pred_corners} aug_d4={args.aug_d4} aug_photo={args.aug_photo} "
            f"focal_norm_pos={args.focal_norm_pos} grad_accum={args.grad_accum} select_by={args.select_by}",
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
        print("Building dense-tile sampler weights...", flush=True)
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

    torch.manual_seed(args.seed)
    if init_ckpt is not None:
        model = HeatAdaptedNet.from_checkpoint(init_ckpt, device=device)
        print(f"fine-tune init from {args.init_from} epoch={init_ckpt.get('epoch')}", flush=True)
    else:
        head_bias = args.head_bias_init if args.focal_norm_pos else None
        model = HeatAdaptedNet(
            image_size=args.image_size,
            edge_hidden=args.edge_hidden,
            norm=args.norm,
            edge_head=args.edge_head,
            loi_points=args.loi_points,
            edge_feat_dim=args.edge_feat_dim,
            head_bias_init=head_bias,
            backbone=args.backbone,
            pretrained_backbone=args.pretrained_backbone,
            fpn_dim=args.fpn_dim,
            transformer_dim=args.transformer_dim,
            transformer_heads=args.transformer_heads,
            transformer_layers=args.transformer_layers,
            transformer_ffn_dim=args.transformer_ffn_dim,
            transformer_dropout=args.transformer_dropout,
            stage2_k_mult=args.stage2_k_mult,
            stage2_k_min=args.stage2_k_min,
            stage2_k_max=args.stage2_k_max,
            geom_pe_freqs=args.geom_pe_freqs,
            refine_weight=args.refine_weight,
            sam21_variant=args.sam21_variant,
            sam21_checkpoint=args.sam21_checkpoint,
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params={n_params:,} arch={model.arch_config()}", flush=True)

    optim_groups = model.param_groups(args.lr, backbone_lr_mult=args.backbone_lr_mult, weight_decay=args.weight_decay)
    optim = torch.optim.AdamW(optim_groups)
    scheduler = None
    if args.cosine_lr:
        steps_per_ep = math.ceil(len(train_loader) / max(1, int(args.grad_accum)))
        total_steps = max(1, args.epochs * steps_per_ep)
        eta_min = args.lr * float(args.cosine_eta_min_ratio)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps, eta_min=eta_min)
        print(f"cosine LR: opt_steps={total_steps} lr={args.lr} -> {eta_min}", flush=True)

    epoch_kwargs = dict(
        interior_weight=args.interior_weight,
        boundary_weight=args.boundary_weight,
        edge_loss_weight=args.edge_loss_weight,
        pos_edge_weight=args.pos_edge_weight,
        hard_neg_frac=args.hard_neg_frac,
        hard_neg_weight=args.hard_neg_weight,
        neg_ratio=args.neg_ratio,
        density_reweight=args.density_reweight,
        focal_norm_pos=args.focal_norm_pos,
        peak_loss_weight=args.peak_loss_weight,
        peak_contrast_weight=args.peak_contrast_weight,
        peak_contrast_radius=args.peak_contrast_radius,
        peak_contrast_margin=args.peak_contrast_margin,
        sep_loss_weight=args.sep_loss_weight,
        sep_min_dist=args.sep_min_dist,
        sep_max_dist=args.sep_max_dist,
        sep_margin=args.sep_margin,
        sep_mid_ceiling=args.sep_mid_ceiling,
        edge_loss_mode=args.edge_loss_mode,
        max_edge_len_frac=args.max_edge_len_frac,
        all_pairs_pos_weight=args.all_pairs_pos_weight,
        ohem_hard_ratio=args.ohem_hard_ratio,
        ohem_rand_ratio=args.ohem_rand_ratio,
        max_neg_pairs=args.max_neg_pairs,
        mix_pred_corners=args.mix_pred_corners,
        mix_peak_thresh=args.mix_peak_thresh,
        mix_match_dist=args.mix_match_dist,
        mix_max_corners=args.mix_max_corners,
        mix_max_fp=args.mix_max_fp,
        mix_gt_jitter=args.mix_gt_jitter,
        stage1_loss_weight=args.stage1_loss_weight,
        stage2_loss_weight=args.stage2_loss_weight,
        stage3_loss_weight=args.stage3_loss_weight,
        stage2_pos_weight=args.stage2_pos_weight,
        log_every=args.log_every,
    )

    train_neg_generator = torch.Generator().manual_seed(args.seed)

    history = []
    best_loss = float("inf")
    best_edge_f1 = -1.0
    best_node_f1 = -1.0
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr = run_epoch(
            model,
            train_loader,
            optim,
            device,
            train=True,
            grad_accum=args.grad_accum,
            grad_clip=args.grad_clip,
            scheduler=scheduler,
            neg_generator=train_neg_generator,
            **epoch_kwargs,
        )
        do_decode = should_decode_val(args.select_by, args.val_decode_every, epoch)
        va = run_epoch(
            model,
            val_loader,
            optim,
            device,
            train=False,
            neg_seed=args.val_neg_seed,
            eval_decode=do_decode,
            eval_decode_stride=args.val_decode_stride,
            eval_decode_peak=args.val_decode_peak,
            eval_decode_edge=args.val_decode_edge,
            eval_decode_topk=args.val_decode_topk,
            eval_decode_crossing_nms=args.val_decode_crossing_nms,
            **epoch_kwargs,
        )
        ep_s = time.time() - ep_t0
        lr_now = float(optim.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train": tr,
            "val": va,
            "lr": lr_now,
            "epoch_s": ep_s,
            "elapsed_s": time.time() - t0,
        }
        history.append(row)
        dec_str = ""
        if "edge_f1" in va:
            dec_str = (
                f" val_nF1={va['node_f1']:.4f}(P={va['node_precision']:.3f}/R={va['node_recall']:.3f})"
                f" val_eF1={va['edge_f1']:.4f}(P={va['edge_precision']:.3f}/R={va['edge_recall']:.3f})"
            )
        print(
            f"epoch {epoch}/{args.epochs} ({ep_s:.1f}s): "
            f"train_loss={tr['loss']:.4f}(int={tr['loss_int']:.3f},edge={tr['loss_edge']:.3f},peak={tr.get('loss_peak', 0.0):.3f},sep={tr.get('loss_sep', 0.0):.3f}) "
            f"val_loss={va['loss']:.4f}(int={va['loss_int']:.3f},edge={va['loss_edge']:.3f})"
            f"{dec_str} lr={lr_now:.6g}",
            flush=True,
        )
        ckpt = {
            "model": model.state_dict(),
            "arch": model.arch_config(),
            "epoch": epoch,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "val_loss": va["loss"],
            "val_node_f1": va.get("node_f1"),
            "val_edge_f1": va.get("edge_f1"),
        }
        torch.save(ckpt, args.output / "last.pt")

        best_loss = min(best_loss, float(va["loss"]))
        improved = False
        skip_selection = False
        if args.select_by == "edge_f1" and "edge_f1" in va:
            ef1 = float(va["edge_f1"])
            nf1 = float(va["node_f1"])
            if (ef1 > best_edge_f1) or (ef1 == best_edge_f1 and nf1 > best_node_f1):
                best_edge_f1 = ef1
                best_node_f1 = nf1
                improved = True
        elif args.select_by == "node_f1":
            if "node_f1" not in va:
                # Do not fall back to val loss: that can overwrite best.pt
                # with a checkpoint that was never scored on node F1.
                skip_selection = True
                print(
                    f"epoch {epoch}: skip checkpoint selection; node_f1 missing from validation",
                    flush=True,
                )
            else:
                nf1 = float(va["node_f1"])
                ef1 = float(va.get("edge_f1", -1.0))
                if node_f1_checkpoint_improves(nf1, ef1, best_node_f1, best_edge_f1):
                    best_edge_f1 = ef1
                    best_node_f1 = nf1
                    improved = True
        else:
            if float(va["loss"]) <= best_loss:
                improved = True

        if skip_selection:
            pass
        elif improved:
            bad_epochs = 0
            torch.save(ckpt, args.output / "best.pt")
        else:
            bad_epochs += 1
            if args.early_stop_patience > 0 and bad_epochs >= args.early_stop_patience:
                print(
                    f"early-stop at epoch {epoch} (patience={args.early_stop_patience}, "
                    f"best_eF1={best_edge_f1:.4f}, best_val_loss={best_loss:.4f})",
                    flush=True,
                )
                break

        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(
        f"Wrote checkpoints under {args.output} "
        f"(best_eF1={best_edge_f1:.4f}, best_nF1={best_node_f1:.4f}, best_val_loss={best_loss:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
