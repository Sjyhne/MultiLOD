"""HEAT-inspired dual-junction + edge model for MultiLOD tiles."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HeatAdaptedNet(nn.Module):
    """Lightweight encoder–decoder with 2 junction heatmaps + edge affinity head.

    Not a line-by-line port of HEAT; same *ideas* (corner heat + edge scoring)
    with an explicit interior/boundary split for MultiLOD tile clipping.
    """

    def __init__(self, image_size: int = 256, edge_hidden: int = 128):
        super().__init__()
        self.image_size = image_size
        self.enc1 = ConvBNAct(3, 32, s=2)   # /2
        self.enc2 = ConvBNAct(32, 64, s=2)  # /4
        self.enc3 = ConvBNAct(64, 128, s=2) # /8
        self.enc4 = ConvBNAct(128, 256, s=2)  # /16
        self.up3 = ConvBNAct(256 + 128, 128)
        self.up2 = ConvBNAct(128 + 64, 64)
        self.up1 = ConvBNAct(64 + 32, 64)
        self.head = nn.Conv2d(64, 2, kernel_size=1)  # interior, boundary
        # local feat@A (256) + local feat@B (256) + norm xy A/B (4)
        # + relative geometry: dx, dy, length, cosθ, sinθ (5)
        self.edge_mlp = nn.Sequential(
            nn.Linear(256 + 256 + 4 + 5, edge_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(edge_hidden, edge_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(edge_hidden, 1),
        )

    def encode(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        return e1, e2, e3, e4

    def decode(self, e1, e2, e3, e4) -> torch.Tensor:
        x = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, e3], dim=1))
        x = F.interpolate(x, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, e2], dim=1))
        x = F.interpolate(x, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, e1], dim=1))
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return self.head(x)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        e1, e2, e3, e4 = self.encode(images)
        logits = self.decode(e1, e2, e3, e4)
        return {"junction_logits": logits, "feat": e4}

    def _sample_feat(self, feat: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
        """Bilinear-sample encoder features at pixel corners → (N,C)."""
        assert feat.shape[0] == 1
        _, c, h, w = feat.shape
        # corners in image pixels → [-1,1] grid for feat map
        size = float(self.image_size)
        gx = (corners[:, 0] / size) * 2.0 - 1.0
        gy = (corners[:, 1] / size) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
        sampled = F.grid_sample(feat, grid, align_corners=False, mode="bilinear")
        return sampled.view(c, -1).transpose(0, 1)

    def edge_logits(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
    ) -> torch.Tensor:
        """Score candidate edges.

        ``feat``: (B,C,h,w), corners_*: (N,2) in image pixels for batch item 0
        (training uses batch size 1). Returns (N,) logits.
        """
        assert feat.shape[0] == 1
        fa = self._sample_feat(feat, corners_a)
        fb = self._sample_feat(feat, corners_b)
        size = float(self.image_size)
        a = corners_a / size
        b = corners_b / size
        delta = b - a
        length = torch.linalg.norm(delta, dim=1, keepdim=True).clamp_min(1e-6)
        # unit direction → cosθ / sinθ in image space (x right, y down)
        cos_t = delta[:, 0:1] / length
        sin_t = delta[:, 1:2] / length
        # local endpoint features + norm coords + relative geometry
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
) -> torch.Tensor:
    """Soft focal loss on heatmaps (logits vs [0,1] targets).

    When ``density_reweight`` is on, positive pixels in crowded roofs get a
    higher weight via inverse local positive density (plan rank-3 lever).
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
        # dens ∈ (0,1]; denser neighbourhood → larger weight
        weight = torch.ones_like(loss)
        inv = dens.clamp_min(1.0 / (k * k)).pow(-float(density_power))
        weight = torch.where(pos > 0, inv, weight)
        loss = loss * weight
    return loss.mean()


def nms_peaks(
    heat: torch.Tensor,
    *,
    threshold: float = 0.3,
    nms_kernel: int = 5,
    topk: int = 150,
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
    vals, idx = torch.topk(scores, k)
    ys, xs = ys[idx], xs[idx]
    return torch.stack([xs.float(), ys.float()], dim=1)
