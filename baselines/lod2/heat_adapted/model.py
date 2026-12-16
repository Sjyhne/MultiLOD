"""HEAT-inspired dual-junction + edge model for MultiLOD tiles."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.lod2.heat_adapted.geometry import suppress_crossing_edges


def _make_norm(norm: str, channels: int) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "gn":
        groups = min(8, channels)
        while groups > 1 and (channels % groups) != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported norm={norm!r}; expected 'bn' or 'gn'")


class ConvNormAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, norm: str = "bn"):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=False),
            _make_norm(norm, cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Backward-compatible alias for earlier imports.
ConvBNAct = ConvNormAct


class HeatAdaptedNet(nn.Module):
    """Lightweight encoder-decoder with 2 junction heatmaps + edge affinity head.

    Supports two edge heads:
    - ``legacy`` (v2/v3 checkpoints): BatchNorm2d + stride-16 endpoint-only MLP.
    - ``loi`` (v4a Track A): GroupNorm + fused /4 & /8 decoder feature map +
      order-symmetric along-edge LoI pooling over ``loi_points`` points.
    """

    def __init__(
        self,
        image_size: int = 256,
        edge_hidden: int = 128,
        *,
        norm: str = "bn",
        edge_head: str = "legacy",
        loi_points: int = 11,
        edge_feat_dim: int = 64,
        head_bias_init: float | None = None,
    ):
        super().__init__()
        if edge_head not in ("legacy", "loi"):
            raise ValueError(f"Unsupported edge_head={edge_head!r}; expected 'legacy' or 'loi'")
        self.image_size = int(image_size)
        self.edge_hidden = int(edge_hidden)
        self.norm_type = str(norm)
        self.edge_head = str(edge_head)
        self.loi_points = int(loi_points)
        self.edge_feat_dim = int(edge_feat_dim)

        self.enc1 = ConvNormAct(3, 32, s=2, norm=norm)      # /2
        self.enc2 = ConvNormAct(32, 64, s=2, norm=norm)     # /4
        self.enc3 = ConvNormAct(64, 128, s=2, norm=norm)    # /8
        self.enc4 = ConvNormAct(128, 256, s=2, norm=norm)   # /16
        self.up3 = ConvNormAct(256 + 128, 128, norm=norm)   # /8
        self.up2 = ConvNormAct(128 + 64, 64, norm=norm)     # /4
        self.up1 = ConvNormAct(64 + 32, 64, norm=norm)      # /2
        self.head = nn.Conv2d(64, 2, kernel_size=1)         # interior, boundary

        if head_bias_init is not None:
            nn.init.constant_(self.head.bias, float(head_bias_init))

        if self.edge_head == "legacy":
            # local feat@A (256) + local feat@B (256) + norm xy A/B (4)
            # + relative geometry: dx, dy, length, cosθ, sinθ (5)
            self.edge_proj: nn.Module | None = None
            self.edge_mlp = nn.Sequential(
                nn.Linear(256 + 256 + 4 + 5, self.edge_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.edge_hidden, self.edge_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.edge_hidden, 1),
            )
        else:
            if self.loi_points < 2:
                raise ValueError(f"loi_points must be >= 2, got {self.loi_points}")
            # Fuse /4 (up2, 64ch) + upsampled /8 (up3, 128ch) into dedicated line features.
            self.edge_proj = nn.Sequential(
                ConvNormAct(64 + 128, self.edge_feat_dim, k=1, norm=norm),
                ConvNormAct(self.edge_feat_dim, self.edge_feat_dim, k=3, norm=norm),
            )
            self.register_buffer(
                "loi_t",
                torch.linspace(0.0, 1.0, self.loi_points).view(1, self.loi_points, 1),
                persistent=False,
            )
            # 6 symmetric LoI feature pools (6 * C) + 8 symmetric geometry scalars:
            # mid_x, mid_y, |dx|, |dy|, len, log_len, cos(2θ), sin(2θ)
            in_dim = 6 * self.edge_feat_dim + 8
            self.edge_mlp = nn.Sequential(
                nn.Linear(in_dim, self.edge_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.edge_hidden, self.edge_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.edge_hidden, 1),
            )

    def arch_config(self) -> dict[str, Any]:
        return {
            "image_size": self.image_size,
            "edge_hidden": self.edge_hidden,
            "norm": self.norm_type,
            "edge_head": self.edge_head,
            "loi_points": self.loi_points,
            "edge_feat_dim": self.edge_feat_dim,
        }

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict[str, Any],
        device: torch.device | str | None = None,
    ) -> "HeatAdaptedNet":
        """Reconstruct a legacy (v2/v3) or Track-A (v4a) model from a checkpoint dict."""
        state = ckpt["model"]
        arch = ckpt.get("arch")
        if isinstance(arch, dict):
            cfg = dict(arch)
        else:
            args = ckpt.get("args", {}) or {}
            is_bn = any(k.endswith(".running_mean") for k in state)
            is_loi = any(k.startswith("edge_proj.") for k in state)
            edge_hidden = int(state["edge_mlp.0.weight"].shape[0])
            cfg = {
                "image_size": int(args.get("image_size", 256)),
                "edge_hidden": edge_hidden,
                "norm": str(args.get("norm", "bn" if is_bn else "gn")),
                "edge_head": str(args.get("edge_head", "loi" if is_loi else "legacy")),
                "loi_points": int(args.get("loi_points", 11)),
                "edge_feat_dim": (
                    int(state["edge_proj.0.net.0.weight"].shape[0])
                    if "edge_proj.0.net.0.weight" in state
                    else int(args.get("edge_feat_dim", 64))
                ),
            }
        model = cls(
            image_size=int(cfg.get("image_size", 256)),
            edge_hidden=int(cfg.get("edge_hidden", 128)),
            norm=str(cfg.get("norm", "bn")),
            edge_head=str(cfg.get("edge_head", "legacy")),
            loi_points=int(cfg.get("loi_points", 11)),
            edge_feat_dim=int(cfg.get("edge_feat_dim", 64)),
        )
        model.load_state_dict(state, strict=True)
        if device is not None:
            model = model.to(device)
        return model

    def encode(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        return e1, e2, e3, e4

    def decode(self, e1, e2, e3, e4, *, return_maps: bool = False):
        x = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.up3(torch.cat([x, e3], dim=1))
        x = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.up2(torch.cat([x, e2], dim=1))
        x = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.up1(torch.cat([x, e1], dim=1))
        x = F.interpolate(d1, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        logits = self.head(x)
        if return_maps:
            return logits, d2, d3
        return logits

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        e1, e2, e3, e4 = self.encode(images)
        if self.edge_head == "loi":
            logits, d2, d3 = self.decode(e1, e2, e3, e4, return_maps=True)
            d3_up = F.interpolate(d3, size=d2.shape[-2:], mode="bilinear", align_corners=False)
            assert self.edge_proj is not None
            edge_feat = self.edge_proj(torch.cat([d2, d3_up], dim=1))
            return {"junction_logits": logits, "feat": edge_feat}
        logits = self.decode(e1, e2, e3, e4)
        return {"junction_logits": logits, "feat": e4}

    def _sample_feat(self, feat: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
        """Bilinear-sample encoder features at pixel corners → (N,C)."""
        assert feat.shape[0] == 1
        _, c, _, _ = feat.shape
        size = float(self.image_size)
        gx = (corners[:, 0] / size) * 2.0 - 1.0
        gy = (corners[:, 1] / size) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
        sampled = F.grid_sample(feat, grid, align_corners=False, mode="bilinear")
        return sampled.view(c, -1).transpose(0, 1)

    def _edge_logits_loi(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
    ) -> torch.Tensor:
        """Order-symmetric along-edge LoI pooling over /4 + /8 fused features."""
        if corners_a.shape[0] == 0:
            return feat.new_zeros((0,))
        # Canonicalize endpoint order by (y, x) so (A, B) and (B, A) are bit-identical.
        swap = (corners_a[:, 1] > corners_b[:, 1]) | (
            (corners_a[:, 1] == corners_b[:, 1]) & (corners_a[:, 0] > corners_b[:, 0])
        )
        pa = torch.where(swap.unsqueeze(1), corners_b, corners_a)
        pb = torch.where(swap.unsqueeze(1), corners_a, corners_b)

        # Sample K points evenly spaced along segment pa -> pb.
        t = self.loi_t.to(device=pa.device, dtype=pa.dtype)
        pts = pa.unsqueeze(1) + t * (pb - pa).unsqueeze(1)  # (N, K, 2)
        size = float(self.image_size)
        gx = ((pts[..., 0] + 0.5) / size) * 2.0 - 1.0
        gy = ((pts[..., 1] + 0.5) / size) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, N, K, 2)
        sampled = F.grid_sample(feat, grid, align_corners=False, mode="bilinear")  # (1, C, N, K)
        f = sampled.squeeze(0).permute(1, 0, 2)  # (N, C, K)

        f_end_mean = 0.5 * (f[:, :, 0] + f[:, :, -1])
        f_end_diff = (f[:, :, 0] - f[:, :, -1]).abs()
        f_mid = f[:, :, self.loi_points // 2]
        f_int = f[:, :, 1:-1] if self.loi_points > 2 else f
        f_int_mean = f_int.mean(dim=-1)
        f_int_max = f_int.amax(dim=-1)
        f_int_min = f_int.amin(dim=-1)

        a = pa / size
        b = pb / size
        mid_xy = 0.5 * (a + b)
        delta = b - a
        abs_delta = delta.abs()
        dist2 = (delta * delta).sum(dim=1, keepdim=True).clamp_min(1e-12)
        length = dist2.sqrt()
        log_len = torch.log(length + 1e-3)
        # Undirected orientation (cos 2θ, sin 2θ): smooth & invariant to flipping (A, B).
        cos_2t = (delta[:, 0:1] ** 2 - delta[:, 1:2] ** 2) / dist2
        sin_2t = (2.0 * delta[:, 0:1] * delta[:, 1:2]) / dist2

        inp = torch.cat(
            [
                f_end_mean,
                f_end_diff,
                f_mid,
                f_int_mean,
                f_int_max,
                f_int_min,
                mid_xy,
                abs_delta,
                length,
                log_len,
                cos_2t,
                sin_2t,
            ],
            dim=1,
        )
        return self.edge_mlp(inp).squeeze(-1)

    def edge_logits(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
    ) -> torch.Tensor:
        """Score candidate edges.

        ``feat``: (B,C,h,w), corners_*: (N,2) in image pixels for batch item 0.
        Returns (N,) logits.
        """
        assert feat.shape[0] == 1
        if corners_a.shape[0] == 0:
            return feat.new_zeros((0,))
        if self.edge_head == "loi":
            return self._edge_logits_loi(feat, corners_a, corners_b)
        fa = self._sample_feat(feat, corners_a)
        fb = self._sample_feat(feat, corners_b)
        size = float(self.image_size)
        a = corners_a / size
        b = corners_b / size
        delta = b - a
        length = torch.linalg.norm(delta, dim=1, keepdim=True).clamp_min(1e-6)
        cos_t = delta[:, 0:1] / length
        sin_t = delta[:, 1:2] / length
        inp = torch.cat([fa, fb, a, b, delta, length, cos_t, sin_t], dim=1)
        return self.edge_mlp(inp).squeeze(-1)


def focal_heatmap_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    *,
    density_reweight: bool = False,
    density_kernel: int = 9,
    density_power: float = 0.5,
    normalize_by_pos: bool = False,
) -> torch.Tensor:
    """Soft focal loss on heatmaps (logits vs [0,1] targets).

    When ``normalize_by_pos`` is True (CenterNet convention, Track A v4a),
    divides total loss by the number of positive pixels ``pos.sum()`` when
    positives exist (falling back to ``neg_loss.mean()`` on empty maps so
    all-negative boundary heatmaps never spike).

    When ``density_reweight`` is True, denser neighbourhoods receive a higher
    weight (fixed sign vs the inverted v3 ``dens^(-p)`` bug).
    """
    prob = torch.sigmoid(logits)
    eps = 1e-6
    pos = target.gt(0.5).float()
    neg = 1.0 - pos
    pos_loss = -pos * ((1 - prob) ** gamma) * torch.log(prob + eps)
    neg_loss = -neg * (prob ** gamma) * torch.log(1 - prob + eps)
    # down-weight easy background a bit more when target is soft gaussian
    soft_neg = (1.0 - target) ** 4
    neg_loss = neg_loss * soft_neg
    loss = pos_loss + neg_loss
    if density_reweight and bool(pos.any()):
        k = max(3, int(density_kernel) | 1)  # odd
        pad = k // 2
        if pos.ndim == 2:
            dens = F.avg_pool2d(pos[None, None], kernel_size=k, stride=1, padding=pad)[0, 0]
        elif pos.ndim == 3:
            dens = F.avg_pool2d(pos.unsqueeze(1), kernel_size=k, stride=1, padding=pad)[:, 0]
        else:
            raise ValueError(f"target must be HxW or BxHxW, got {tuple(target.shape)}")
        # dens in (0, 1]; denser neighbourhood -> larger weight (normalized to mean ~1 on pos)
        scale = dens.clamp_min(1.0 / (k * k)).pow(float(density_power))
        pos_mean = (scale * pos).sum() / pos.sum().clamp_min(1.0)
        weight = torch.where(pos > 0, scale / pos_mean.clamp_min(1e-6), torch.ones_like(loss))
        loss = loss * weight
    if normalize_by_pos:
        num_pos = pos.sum()
        if float(num_pos.item()) > 0.0:
            return loss.sum() / num_pos
        return neg_loss.mean()
    return loss.mean()


def nms_peaks(
    heat: torch.Tensor,
    *,
    threshold: float = 0.3,
    nms_kernel: int = 5,
    topk: int = 350,
) -> torch.Tensor:
    """Extract peaks from a single (H,W) heatmap → (K,2) xy in pixel coords."""
    if heat.ndim != 2:
        raise ValueError("heat must be HxW")
    h = heat[None, None]
    pooled = F.max_pool2d(h, kernel_size=nms_kernel, stride=1, padding=nms_kernel // 2)
    keep = (h == pooled) & (h > threshold)
    ys, xs = torch.where(keep[0, 0])
    if ys.numel() == 0:
        return torch.zeros((0, 2), device=heat.device)
    scores = heat[ys, xs]
    k = min(int(topk), int(scores.numel()))
    _, idx = torch.topk(scores, k)
    ys, xs = ys[idx], xs[idx]
    return torch.stack([xs.float(), ys.float()], dim=1)


def score_edges(
    model: HeatAdaptedNet,
    feat: torch.Tensor,
    corners: torch.Tensor,
    thresh: float,
    *,
    max_len_frac: float | None = None,
    crossing_nms: bool = False,
    chunk_size: int = 16384,
) -> list[list[int]]:
    """Vectorized all-pairs edge scoring with distance gating and optional crossing NMS."""
    n = int(corners.shape[0])
    if n < 2:
        return []
    if max_len_frac is None:
        max_len_frac = 0.55 if model.edge_head == "loi" else 0.65
    max_len = float(max_len_frac) * float(model.image_size)

    ii, jj = torch.triu_indices(n, n, offset=1, device=corners.device)
    dists = torch.linalg.norm(corners[ii] - corners[jj], dim=1)
    keep = dists <= max_len
    ii, jj = ii[keep], jj[keep]
    if ii.numel() == 0:
        return []

    ca = corners[ii]
    cb = corners[jj]
    if ii.numel() <= chunk_size:
        probs = torch.sigmoid(model.edge_logits(feat, ca, cb))
    else:
        parts = []
        for start in range(0, int(ii.numel()), chunk_size):
            end = start + chunk_size
            parts.append(torch.sigmoid(model.edge_logits(feat, ca[start:end], cb[start:end])))
        probs = torch.cat(parts, dim=0)

    sel = probs >= float(thresh)
    if not bool(sel.any()):
        return []
    sel_i = ii[sel].detach().cpu().tolist()
    sel_j = jj[sel].detach().cpu().tolist()
    edges = [[int(a), int(b)] for a, b in zip(sel_i, sel_j)]
    if crossing_nms and len(edges) > 1:
        sel_p = probs[sel].detach().cpu().numpy()
        edges = suppress_crossing_edges(corners.detach().cpu().numpy(), edges, sel_p)
    return edges
