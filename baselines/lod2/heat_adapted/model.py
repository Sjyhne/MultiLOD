"""HEAT-inspired dual-junction + edge model for MultiLOD tiles."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import FrozenBatchNorm2d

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


def _canonicalize_pairs(
    corners_a: torch.Tensor,
    corners_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort each undirected edge's endpoints by ``(y, x)`` for bit-exact symmetry."""
    swap = (corners_a[:, 1] > corners_b[:, 1]) | (
        (corners_a[:, 1] == corners_b[:, 1]) & (corners_a[:, 0] > corners_b[:, 0])
    )
    pa = torch.where(swap.unsqueeze(1), corners_b, corners_a)
    pb = torch.where(swap.unsqueeze(1), corners_a, corners_b)
    return pa, pb


class HeatAdaptedNet(nn.Module):
    """Dual-junction + multi-stage edge affinity model for MultiLOD tiles.

    Supports:
    - ``backbone="unet"`` + ``edge_head="legacy"`` (v2/v3 checkpoints):
      scratch 4-conv UNet with BatchNorm2d + stride-16 endpoint-only MLP.
    - ``backbone="unet"`` + ``edge_head="loi"`` (v4a Track A):
      GroupNorm UNet + fused /4 & /8 decoder feature map + symmetric LoI MLP.
    - ``backbone="resnet50_fpn"`` + ``edge_head="transformer"`` (v4b Track B):
      ImageNet-pretrained ResNet-50 (FrozenBatchNorm2d) + GroupNorm FPN (B1),
      Stage-1 all-pairs LoI filter -> Stage-2 top-K Edge Transformer with
      edge-to-edge self-attention (B2), and Stage-3 weight-sharing geometry-only
      refinement pass (B3).
    - ``backbone="sam21_hiera_fpn"`` + ``edge_head="transformer"``:
      SAM 2.1 Hiera trunk + FPN neck (strides 4/8/16, SAM pretrained), same
      dual-class junction + multi-stage edge heads as Track B.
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
        backbone: str = "unet",
        pretrained_backbone: bool = False,
        fpn_dim: int = 128,
        transformer_dim: int = 256,
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        transformer_ffn_dim: int = 512,
        transformer_dropout: float = 0.1,
        stage2_k_mult: int = 3,
        stage2_k_min: int = 256,
        stage2_k_max: int = 1024,
        geom_pe_freqs: int = 16,
        refine_weight: float = 0.35,
        sam21_variant: str = "small",
        sam21_checkpoint: str | None = None,
    ):
        super().__init__()
        if backbone not in ("unet", "resnet50_fpn", "sam21_hiera_fpn"):
            raise ValueError(
                f"Unsupported backbone={backbone!r}; expected 'unet', 'resnet50_fpn', or 'sam21_hiera_fpn'"
            )
        if edge_head not in ("legacy", "loi", "transformer"):
            raise ValueError(
                f"Unsupported edge_head={edge_head!r}; expected 'legacy', 'loi', or 'transformer'"
            )
        if backbone in ("resnet50_fpn", "sam21_hiera_fpn") and edge_head == "legacy":
            raise ValueError(f"backbone={backbone!r} requires edge_head='loi' or 'transformer'")

        self.image_size = int(image_size)
        self.edge_hidden = int(edge_hidden)
        self.norm_type = str(norm)
        self.backbone_type = str(backbone)
        self.pretrained_backbone = bool(pretrained_backbone)
        self.fpn_dim = int(fpn_dim)
        self.edge_head = str(edge_head)
        self.loi_points = int(loi_points)
        self.edge_feat_dim = int(edge_feat_dim)
        self.transformer_dim = int(transformer_dim)
        self.transformer_heads = int(transformer_heads)
        self.transformer_layers = int(transformer_layers)
        self.transformer_ffn_dim = int(transformer_ffn_dim)
        self.transformer_dropout = float(transformer_dropout)
        self.stage2_k_mult = int(stage2_k_mult)
        self.stage2_k_min = int(stage2_k_min)
        self.stage2_k_max = int(stage2_k_max)
        self.geom_pe_freqs = int(geom_pe_freqs)
        self.refine_weight = float(refine_weight)
        self.sam21_variant = str(sam21_variant)
        self.sam21_checkpoint = sam21_checkpoint

        if self.backbone_type == "unet":
            self.enc1 = ConvNormAct(3, 32, s=2, norm=norm)      # /2
            self.enc2 = ConvNormAct(32, 64, s=2, norm=norm)     # /4
            self.enc3 = ConvNormAct(64, 128, s=2, norm=norm)    # /8
            self.enc4 = ConvNormAct(128, 256, s=2, norm=norm)   # /16
            self.up3 = ConvNormAct(256 + 128, 128, norm=norm)   # /8
            self.up2 = ConvNormAct(128 + 64, 64, norm=norm)     # /4
            self.up1 = ConvNormAct(64 + 32, 64, norm=norm)      # /2
            self.head = nn.Conv2d(64, 2, kernel_size=1)         # interior, boundary
            edge_proj_in_ch = 64 + 128
        elif self.backbone_type == "sam21_hiera_fpn":
            from baselines.lod2.heat_adapted.sam21 import (
                assert_sam21_image_size,
                build_sam21_image_encoder,
            )

            assert_sam21_image_size(self.image_size, variant=self.sam21_variant)
            # SAM 2.1 Hiera + FPN (scalp=1 → strides 4/8/16 @ 256-d).
            self.backbone = build_sam21_image_encoder(
                variant=self.sam21_variant,
                checkpoint=self.sam21_checkpoint,
                pretrained=pretrained_backbone,
            )
            self.register_buffer(
                "img_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "img_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            fpn_norm = "gn" if norm == "gn" else norm
            d = self.fpn_dim
            sam_d = 256
            # Light /2 stem (scratch) for crisp corner fusion, matching ResNet path.
            self.stem = ConvNormAct(3, 64, s=2, norm=fpn_norm)
            self.fpn_lat4 = ConvNormAct(sam_d, d, k=1, norm=fpn_norm)  # /16
            self.fpn_lat3 = ConvNormAct(sam_d, d, k=1, norm=fpn_norm)  # /8
            self.fpn_lat2 = ConvNormAct(sam_d, d, k=1, norm=fpn_norm)  # /4
            self.fpn_smooth4 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.fpn_smooth3 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.fpn_smooth2 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.corner_dec = nn.Sequential(
                ConvNormAct(d + 64, 64, k=3, norm=fpn_norm),
                ConvNormAct(64, 64, k=3, norm=fpn_norm),
            )
            self.head = nn.Conv2d(64, 2, kernel_size=1)
            edge_proj_in_ch = 2 * d
        else:
            # B1: ImageNet-pretrained ResNet-50 (FrozenBatchNorm2d) + GroupNorm FPN.
            weights = ResNet50_Weights.DEFAULT if pretrained_backbone else None
            r50 = resnet50(weights=weights, norm_layer=FrozenBatchNorm2d)
            # Keep only conv/residual stages (drop avgpool/fc to avoid unused params).
            self.backbone = nn.ModuleDict(
                {
                    "conv1": r50.conv1,
                    "bn1": r50.bn1,
                    "relu": r50.relu,
                    "maxpool": r50.maxpool,
                    "layer1": r50.layer1,
                    "layer2": r50.layer2,
                    "layer3": r50.layer3,
                    "layer4": r50.layer4,
                }
            )
            self.register_buffer(
                "img_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "img_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            fpn_norm = "gn" if norm == "gn" else norm
            d = self.fpn_dim
            self.fpn_lat5 = ConvNormAct(2048, d, k=1, norm=fpn_norm)
            self.fpn_lat4 = ConvNormAct(1024, d, k=1, norm=fpn_norm)
            self.fpn_lat3 = ConvNormAct(512, d, k=1, norm=fpn_norm)
            self.fpn_lat2 = ConvNormAct(256, d, k=1, norm=fpn_norm)
            self.fpn_smooth5 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.fpn_smooth4 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.fpn_smooth3 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            self.fpn_smooth2 = ConvNormAct(d, d, k=3, norm=fpn_norm)
            # Corner decoder fuses /4 FPN (p2) upsampled to /2 with /2 stem features (c1, 64ch).
            self.corner_dec = nn.Sequential(
                ConvNormAct(d + 64, 64, k=3, norm=fpn_norm),
                ConvNormAct(64, 64, k=3, norm=fpn_norm),
            )
            self.head = nn.Conv2d(64, 2, kernel_size=1)
            edge_proj_in_ch = 2 * d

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
            # Fuse /4 + upsampled /8 features into dedicated line features.
            self.edge_proj = nn.Sequential(
                ConvNormAct(edge_proj_in_ch, self.edge_feat_dim, k=1, norm=norm),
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

            if self.edge_head == "transformer":
                # B2 + B3: Two-stage top-K Edge Transformer + weight-sharing geom-only refinement.
                freqs = torch.logspace(0.0, math.log10(128.0), self.geom_pe_freqs) * math.pi
                self.register_buffer("geom_pe_freqs_buf", freqs, persistent=False)
                # 3 points (pa, pb, mid) * 4 * num_freqs (sin/cos x, sin/cos y) + 8 scalar geom
                geom_in_dim = 3 * 4 * self.geom_pe_freqs + 8
                d_model = self.transformer_dim
                self.geom_embed = nn.Sequential(
                    nn.Linear(geom_in_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                self.img_embed = nn.Sequential(
                    nn.Linear(6 * self.edge_feat_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                # Continuous simplex conditioning: [p * vis, (1 - p) * vis, 1 - vis]
                self.cond_proj = nn.Linear(3, d_model)
                # 0 = Stage 2 (image + geometry), 1 = Stage 3 (geometry-only refinement)
                self.branch_embed = nn.Embedding(2, d_model)

                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=self.transformer_heads,
                    dim_feedforward=self.transformer_ffn_dim,
                    dropout=self.transformer_dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.edge_transformer = nn.TransformerEncoder(
                    enc_layer,
                    num_layers=self.transformer_layers,
                    norm=nn.LayerNorm(d_model),
                    enable_nested_tensor=False,
                )
                self.edge_classifier = nn.Linear(d_model, 1)

    def arch_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "image_size": self.image_size,
            "edge_hidden": self.edge_hidden,
            "norm": self.norm_type,
            "edge_head": self.edge_head,
            "loi_points": self.loi_points,
            "edge_feat_dim": self.edge_feat_dim,
        }
        if self.backbone_type != "unet" or self.edge_head == "transformer":
            cfg.update(
                {
                    "backbone": self.backbone_type,
                    "pretrained_backbone": self.pretrained_backbone,
                    "fpn_dim": self.fpn_dim,
                    "transformer_dim": self.transformer_dim,
                    "transformer_heads": self.transformer_heads,
                    "transformer_layers": self.transformer_layers,
                    "transformer_ffn_dim": self.transformer_ffn_dim,
                    "transformer_dropout": self.transformer_dropout,
                    "stage2_k_mult": self.stage2_k_mult,
                    "stage2_k_min": self.stage2_k_min,
                    "stage2_k_max": self.stage2_k_max,
                    "geom_pe_freqs": self.geom_pe_freqs,
                    "refine_weight": self.refine_weight,
                }
            )
            if self.backbone_type == "sam21_hiera_fpn":
                cfg["sam21_variant"] = self.sam21_variant
                if self.sam21_checkpoint:
                    cfg["sam21_checkpoint"] = self.sam21_checkpoint
        return cfg

    def param_groups(
        self,
        base_lr: float,
        *,
        backbone_lr_mult: float = 0.1,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Build optimizer param groups with ``backbone_lr_mult`` on pretrained backbone."""
        if self.backbone_type in ("resnet50_fpn", "sam21_hiera_fpn") and abs(
            float(backbone_lr_mult) - 1.0
        ) > 1e-9:
            backbone_ids = {id(p) for p in self.backbone.parameters()}
            head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
            backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
            groups: list[dict[str, Any]] = [
                {"params": head_params, "lr": float(base_lr), "weight_decay": float(weight_decay), "name": "head"}
            ]
            if backbone_params:
                groups.append(
                    {
                        "params": backbone_params,
                        "lr": float(base_lr) * float(backbone_lr_mult),
                        "weight_decay": float(weight_decay),
                        "name": "backbone",
                    }
                )
            return groups
        return [
            {
                "params": [p for p in self.parameters() if p.requires_grad],
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
                "name": "all",
            }
        ]

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict[str, Any],
        device: torch.device | str | None = None,
    ) -> "HeatAdaptedNet":
        """Reconstruct a v2/v3 (legacy), v4a, v4b, or SAM2.1 model from checkpoint."""
        state = ckpt["model"]
        arch = ckpt.get("arch")
        if isinstance(arch, dict):
            cfg = dict(arch)
        else:
            args = ckpt.get("args", {}) or {}
            is_bn = any(k.endswith(".running_mean") for k in state)
            is_sam21 = any(k.startswith("backbone.trunk.") for k in state)
            is_r50 = (not is_sam21) and any(k.startswith("backbone.layer1.") for k in state)
            is_tf = any(k.startswith("edge_transformer.") for k in state)
            is_loi = any(k.startswith("edge_proj.") for k in state)
            edge_hidden = int(state["edge_mlp.0.weight"].shape[0])
            inferred_head = "transformer" if is_tf else ("loi" if is_loi else "legacy")
            inferred_bb = (
                "sam21_hiera_fpn"
                if is_sam21
                else ("resnet50_fpn" if is_r50 else "unet")
            )
            cfg = {
                "image_size": int(args.get("image_size", 256)),
                "edge_hidden": edge_hidden,
                "norm": str(args.get("norm", "gn" if (is_r50 or is_sam21) else ("bn" if is_bn else "gn"))),
                "backbone": str(args.get("backbone", inferred_bb)),
                "edge_head": str(args.get("edge_head", inferred_head)),
                "loi_points": int(args.get("loi_points", 11)),
                "edge_feat_dim": (
                    int(state["edge_proj.0.net.0.weight"].shape[0])
                    if "edge_proj.0.net.0.weight" in state
                    else int(args.get("edge_feat_dim", 64))
                ),
                "sam21_variant": str(args.get("sam21_variant", "small")),
            }
        model = cls(
            image_size=int(cfg.get("image_size", 256)),
            edge_hidden=int(cfg.get("edge_hidden", 128)),
            norm=str(cfg.get("norm", "bn")),
            edge_head=str(cfg.get("edge_head", "legacy")),
            loi_points=int(cfg.get("loi_points", 11)),
            edge_feat_dim=int(cfg.get("edge_feat_dim", 64)),
            backbone=str(cfg.get("backbone", "unet")),
            pretrained_backbone=False,
            fpn_dim=int(cfg.get("fpn_dim", 128)),
            transformer_dim=int(cfg.get("transformer_dim", 256)),
            transformer_heads=int(cfg.get("transformer_heads", 8)),
            transformer_layers=int(cfg.get("transformer_layers", 4)),
            transformer_ffn_dim=int(cfg.get("transformer_ffn_dim", 512)),
            transformer_dropout=float(cfg.get("transformer_dropout", 0.1)),
            stage2_k_mult=int(cfg.get("stage2_k_mult", 3)),
            stage2_k_min=int(cfg.get("stage2_k_min", 256)),
            stage2_k_max=int(cfg.get("stage2_k_max", 1024)),
            geom_pe_freqs=int(cfg.get("geom_pe_freqs", 16)),
            refine_weight=float(cfg.get("refine_weight", 0.35)),
            sam21_variant=str(cfg.get("sam21_variant", "small")),
            sam21_checkpoint=cfg.get("sam21_checkpoint"),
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

    def _forward_resnet50_fpn(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = self.img_mean.to(device=images.device, dtype=images.dtype)
        std = self.img_std.to(device=images.device, dtype=images.dtype)
        x = (images - mean) / std
        b = self.backbone
        c1 = b["relu"](b["bn1"](b["conv1"](x)))     # /2, 64ch
        c2 = b["layer1"](b["maxpool"](c1))          # /4, 256ch
        c3 = b["layer2"](c2)                        # /8, 512ch
        c4 = b["layer3"](c3)                        # /16, 1024ch
        c5 = b["layer4"](c4)                        # /32, 2048ch

        p5 = self.fpn_smooth5(self.fpn_lat5(c5))
        p4 = self.fpn_smooth4(
            self.fpn_lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.fpn_smooth3(
            self.fpn_lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fpn_smooth2(
            self.fpn_lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )

        # Crisp /2 corner heatmap head using /4 FPN p2 + /2 stem c1.
        p2_up = F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.corner_dec(torch.cat([p2_up, c1], dim=1))
        h_up = F.interpolate(d1, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        logits = self.head(h_up)

        # Crisp /4 edge feature map fusing /4 (p2) + upsampled /8 (p3).
        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        assert self.edge_proj is not None
        edge_feat = self.edge_proj(torch.cat([p2, p3_up], dim=1))
        return {"junction_logits": logits, "feat": edge_feat}

    def _forward_sam21_hiera_fpn(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = self.img_mean.to(device=images.device, dtype=images.dtype)
        std = self.img_std.to(device=images.device, dtype=images.dtype)
        x = (images - mean) / std
        # SAM FPN after scalp=1: [stride4, stride8, stride16], each 256-d.
        fpn = self.backbone(x)["backbone_fpn"]
        assert len(fpn) == 3, f"expected 3 FPN levels (4/8/16), got {len(fpn)}"
        s4, s8, s16 = fpn[0], fpn[1], fpn[2]

        p4 = self.fpn_smooth4(self.fpn_lat4(s16))
        p3 = self.fpn_smooth3(
            self.fpn_lat3(s8) + F.interpolate(p4, size=s8.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fpn_smooth2(
            self.fpn_lat2(s4) + F.interpolate(p3, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        )

        c1 = self.stem(x)  # /2, 64ch (scratch)
        p2_up = F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.corner_dec(torch.cat([p2_up, c1], dim=1))
        h_up = F.interpolate(d1, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        logits = self.head(h_up)

        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        assert self.edge_proj is not None
        edge_feat = self.edge_proj(torch.cat([p2, p3_up], dim=1))
        return {"junction_logits": logits, "feat": edge_feat}

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.backbone_type == "resnet50_fpn":
            return self._forward_resnet50_fpn(images)
        if self.backbone_type == "sam21_hiera_fpn":
            return self._forward_sam21_hiera_fpn(images)
        e1, e2, e3, e4 = self.encode(images)
        if self.edge_head in ("loi", "transformer"):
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

    def _sinusoidal_pe_2d(self, xy_norm: torch.Tensor) -> torch.Tensor:
        """Multi-frequency 2D sinusoidal PE for normalized coords in [0, 1] -> (N, 4*F)."""
        # Compute trig in fp32 for bit-exact precision under bf16 AMP.
        xy32 = xy_norm.float()
        freqs = self.geom_pe_freqs_buf.to(device=xy32.device, dtype=torch.float32)  # (F,)
        ang_x = xy32[:, 0:1] * freqs.unsqueeze(0)  # (N, F)
        ang_y = xy32[:, 1:2] * freqs.unsqueeze(0)  # (N, F)
        return torch.cat([ang_x.sin(), ang_x.cos(), ang_y.sin(), ang_y.cos()], dim=1)

    def _extract_loi_and_geom(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
        *,
        include_pe: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Extract canonical, order-symmetric LoI image features and edge geometry.

        All coordinate math runs in fp32 and starts from canonical ``(y, x)``
        endpoint ordering so ``(A, B)`` and ``(B, A)`` produce bit-identical
        outputs across every downstream stage.
        """
        pa, pb = _canonicalize_pairs(corners_a.float(), corners_b.float())

        t = self.loi_t.to(device=pa.device, dtype=torch.float32)
        pts = pa.unsqueeze(1) + t * (pb - pa).unsqueeze(1)  # (N, K, 2)
        size = float(self.image_size)
        gx = ((pts[..., 0] + 0.5) / size) * 2.0 - 1.0
        gy = ((pts[..., 1] + 0.5) / size) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).to(dtype=feat.dtype)  # (1, N, K, 2)
        sampled = F.grid_sample(feat, grid, align_corners=False, mode="bilinear")  # (1, C, N, K)
        f = sampled.squeeze(0).permute(1, 0, 2)  # (N, C, K)

        f_end_mean = 0.5 * (f[:, :, 0] + f[:, :, -1])
        f_end_diff = (f[:, :, 0] - f[:, :, -1]).abs()
        f_mid = f[:, :, self.loi_points // 2]
        f_int = f[:, :, 1:-1] if self.loi_points > 2 else f
        f_int_mean = f_int.mean(dim=-1)
        f_int_max = f_int.amax(dim=-1)
        f_int_min = f_int.amin(dim=-1)
        img_vec = torch.cat(
            [f_end_mean, f_end_diff, f_mid, f_int_mean, f_int_max, f_int_min],
            dim=1,
        )

        a = pa / size
        b = pb / size
        mid_xy = 0.5 * (a + b)
        delta = b - a
        abs_delta = delta.abs()
        dist2 = (delta * delta).sum(dim=1, keepdim=True).clamp_min(1e-12)
        length = dist2.sqrt()
        log_len = torch.log(length + 1e-3)
        cos_2t = (delta[:, 0:1] ** 2 - delta[:, 1:2] ** 2) / dist2
        sin_2t = (2.0 * delta[:, 0:1] * delta[:, 1:2]) / dist2
        scalar_geom = torch.cat(
            [mid_xy, abs_delta, length, log_len, cos_2t, sin_2t],
            dim=1,
        ).to(dtype=feat.dtype)

        geom_pe: torch.Tensor | None = None
        if include_pe:
            pe_a = self._sinusoidal_pe_2d(a)
            pe_b = self._sinusoidal_pe_2d(b)
            pe_mid = self._sinusoidal_pe_2d(mid_xy)
            geom_pe = torch.cat([pe_a, pe_b, pe_mid, scalar_geom.float()], dim=1).to(dtype=feat.dtype)
        return img_vec, scalar_geom, geom_pe

    def _edge_logits_loi(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
    ) -> torch.Tensor:
        """Order-symmetric along-edge LoI pooling over /4 + /8 fused features."""
        if corners_a.shape[0] == 0:
            return feat.new_zeros((0,))
        img_vec, scalar_geom, _ = self._extract_loi_and_geom(feat, corners_a, corners_b, include_pe=False)
        inp = torch.cat([img_vec, scalar_geom], dim=1)
        return self.edge_mlp(inp).squeeze(-1)

    def stage2_budget(self, num_nodes: int | None, num_pairs: int) -> int:
        """Compute Stage-2 top-K candidate budget: min(max(3*N, 256), 1024)."""
        if num_pairs <= 0:
            return 0
        if num_nodes is None:
            k = min(num_pairs, self.stage2_k_max)
        else:
            k = min(max(self.stage2_k_mult * int(num_nodes), self.stage2_k_min), self.stage2_k_max)
        return min(num_pairs, k)

    def forward_stage2(
        self,
        img_vec: torch.Tensor,
        geom_in: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 2 (B2): Image + Geometry Edge Transformer with edge-to-edge self-attention."""
        if img_vec.shape[0] == 0:
            return img_vec.new_zeros((0,))
        k = img_vec.shape[0]
        if cond is None:
            cond = img_vec.new_zeros((k, 3))
            cond[:, 2] = 1.0  # all unknown
        branch_tok = self.branch_embed.weight[0].to(dtype=img_vec.dtype).unsqueeze(0)
        tokens = (
            self.geom_embed(geom_in)
            + self.img_embed(img_vec)
            + self.cond_proj(cond.to(dtype=img_vec.dtype))
            + branch_tok
        )
        encoded = self.edge_transformer(tokens.unsqueeze(0)).squeeze(0)
        return self.edge_classifier(encoded).squeeze(-1)

    def forward_stage3(
        self,
        geom_in: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 3 (B3): Weight-sharing geometry-only refinement pass (zero image features)."""
        if geom_in.shape[0] == 0:
            return geom_in.new_zeros((0,))
        branch_tok = self.branch_embed.weight[1].to(dtype=geom_in.dtype).unsqueeze(0)
        tokens = (
            self.geom_embed(geom_in)
            + self.cond_proj(cond.to(dtype=geom_in.dtype))
            + branch_tok
        )
        encoded = self.edge_transformer(tokens.unsqueeze(0)).squeeze(0)
        return self.edge_classifier(encoded).squeeze(-1)

    @staticmethod
    def build_stage3_cond(
        s2_logits: torch.Tensor,
        *,
        high_thresh: float = 0.80,
        low_thresh: float = 0.10,
    ) -> torch.Tensor:
        """Deterministic Stage-3 conditioning from Stage-2 probabilities.

        Locks confident Stage-2 edges (``p >= high_thresh`` or ``p <= low_thresh``)
        and marks ambiguous edges as unknown ``(0, 0, 1)`` so Stage 3 uses pure
        geometry self-attention to close missing segments and suppress inconsistencies.
        """
        p_s2 = torch.sigmoid(s2_logits.float())
        vis = ((p_s2 >= float(high_thresh)) | (p_s2 <= float(low_thresh))).float()
        return torch.stack([p_s2 * vis, (1.0 - p_s2) * vis, 1.0 - vis], dim=-1)

    def edge_logits_multistage(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
        *,
        num_nodes: int | None = None,
        chunk_size: int = 16384,
    ) -> dict[str, torch.Tensor]:
        """Run full Track B 3-stage edge pipeline (Stage 1 -> top-K Stage 2 -> Stage 3)."""
        assert feat.shape[0] == 1
        m = int(corners_a.shape[0])
        if m == 0:
            empty = feat.new_zeros((0,))
            empty_idx = torch.zeros((0,), dtype=torch.long, device=feat.device)
            return {
                "s1_logits": empty,
                "s2_logits": empty,
                "s3_logits": empty,
                "final_logits": empty,
                "top_idx": empty_idx,
                "s2_top": empty,
                "s3_top": empty,
            }

        # Stage 1: fast all-pairs LoI scorer (chunked if very large).
        if m <= chunk_size:
            img_vec, scalar_geom, geom_in = self._extract_loi_and_geom(
                feat, corners_a, corners_b, include_pe=True
            )
            assert geom_in is not None
            s1_logits = self.edge_mlp(torch.cat([img_vec, scalar_geom], dim=1)).squeeze(-1)
            k = self.stage2_budget(num_nodes, m)
            if k < m:
                top_idx = torch.topk(s1_logits, k=k, largest=True, sorted=True).indices
            else:
                top_idx = torch.arange(m, device=feat.device, dtype=torch.long)
            img_k = img_vec[top_idx]
            geom_k = geom_in[top_idx]
        else:
            s1_parts = []
            for start in range(0, m, chunk_size):
                end = start + chunk_size
                iv, sg, _ = self._extract_loi_and_geom(
                    feat, corners_a[start:end], corners_b[start:end], include_pe=False
                )
                s1_parts.append(self.edge_mlp(torch.cat([iv, sg], dim=1)).squeeze(-1))
            s1_logits = torch.cat(s1_parts, dim=0)
            k = self.stage2_budget(num_nodes, m)
            if k < m:
                top_idx = torch.topk(s1_logits, k=k, largest=True, sorted=True).indices
            else:
                top_idx = torch.arange(m, device=feat.device, dtype=torch.long)
            img_k, _, geom_k = self._extract_loi_and_geom(
                feat, corners_a[top_idx], corners_b[top_idx], include_pe=True
            )
            assert geom_k is not None

        # Stage 2: image + geometry Edge Transformer over top-K candidates.
        s2_top = self.forward_stage2(img_k, geom_k)
        # Stage 3: weight-sharing geometry-only refinement conditioned on Stage 2 probs.
        cond_s3 = self.build_stage3_cond(s2_top)
        s3_top = self.forward_stage3(geom_k, cond_s3)

        w = float(self.refine_weight)
        final_top = (1.0 - w) * s2_top + w * s3_top

        prune_fill = -20.0
        s2_full = s2_top.new_full((m,), prune_fill)
        s3_full = s3_top.new_full((m,), prune_fill)
        final_full = final_top.new_full((m,), prune_fill)
        s2_full[top_idx] = s2_top
        s3_full[top_idx] = s3_top
        final_full[top_idx] = final_top

        return {
            "s1_logits": s1_logits,
            "s2_logits": s2_full,
            "s3_logits": s3_full,
            "final_logits": final_full,
            "top_idx": top_idx,
            "s2_top": s2_top,
            "s3_top": s3_top,
        }

    def edge_logits(
        self,
        feat: torch.Tensor,
        corners_a: torch.Tensor,
        corners_b: torch.Tensor,
        *,
        num_nodes: int | None = None,
        stage: str = "final",
    ) -> torch.Tensor:
        """Score candidate edges.

        ``feat``: (B,C,h,w), corners_*: (N,2) in image pixels for batch item 0.
        Returns (N,) logits.
        """
        assert feat.shape[0] == 1
        if corners_a.shape[0] == 0:
            return feat.new_zeros((0,))
        if self.edge_head == "transformer":
            ms = self.edge_logits_multistage(feat, corners_a, corners_b, num_nodes=num_nodes)
            key = f"{stage}_logits"
            if key not in ms:
                raise ValueError(f"Unsupported stage={stage!r}; expected 'final', 's1', 's2', or 's3'")
            return ms[key]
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
    logits = logits.float()
    target = target.float()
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


def _sample_map_at_xy(
    maps: torch.Tensor,
    xy: torch.Tensor,
    *,
    image_size: int,
) -> torch.Tensor:
    """Bilinear-sample ``(C,H,W)`` maps at pixel ``xy`` ``(N,2)`` → ``(N,C)``."""
    if xy.numel() == 0:
        return maps.new_zeros((0, maps.shape[0]))
    # Pixel coords: 0 is the first pixel centre, size-1 is the last.
    denom = float(max(int(image_size) - 1, 1))
    gx = (xy[:, 0] / denom) * 2.0 - 1.0
    gy = (xy[:, 1] / denom) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(
        maps.unsqueeze(0),
        grid,
        align_corners=True,
        mode="bilinear",
        padding_mode="border",
    )
    return sampled[0, :, :, 0].transpose(0, 1)


def junction_peak_loss(
    logits: torch.Tensor,
    nodes_xy: torch.Tensor,
    node_kind: torch.Tensor,
    *,
    image_size: int,
    interior_weight: float = 1.0,
    boundary_weight: float = 0.5,
    contrast_weight: float = 0.5,
    contrast_radius: int = 3,
    contrast_margin: float = 0.20,
) -> torch.Tensor:
    """Force a local heatmap peak at every GT junction.

    Focal heatmap loss already paints a Gaussian blob, but nearby junctions can
    merge into a ridge and decode then keeps one peak. This term:
    1. pulls the matching channel's logit toward 1 at each GT node, and
    2. requires that value to exceed the neighbourhood ring by ``contrast_margin``.
    Empty graphs return 0 so tiles with no clipped nodes stay well-defined.
    """
    if logits.ndim == 4:
        if logits.shape[0] != 1:
            raise ValueError(f"junction_peak_loss expects batch 1, got {tuple(logits.shape)}")
        logits = logits[0]
    if logits.ndim != 3 or logits.shape[0] != 2:
        raise ValueError(f"logits must be (2,H,W) or (1,2,H,W), got {tuple(logits.shape)}")
    if nodes_xy.numel() == 0:
        return logits.sum() * 0.0

    xy = nodes_xy.to(device=logits.device, dtype=logits.dtype).reshape(-1, 2)
    kinds = node_kind.to(device=logits.device).reshape(-1).long()
    if kinds.numel() != xy.shape[0]:
        kinds = torch.zeros((xy.shape[0],), dtype=torch.long, device=logits.device)

    sampled_logits = _sample_map_at_xy(logits, xy, image_size=image_size)
    ch = kinds.clamp(0, 1)
    node_logits = sampled_logits.gather(1, ch.view(-1, 1)).squeeze(1)
    pos = F.binary_cross_entropy_with_logits(node_logits, torch.ones_like(node_logits), reduction="none")

    heat = torch.sigmoid(logits)
    sampled_heat = _sample_map_at_xy(heat, xy, image_size=image_size)
    node_heat = sampled_heat.gather(1, ch.view(-1, 1)).squeeze(1)

    radius = max(2, int(contrast_radius))
    offsets: list[tuple[float, float]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            if (dx * dx + dy * dy) < 4:
                continue
            offsets.append((float(dx), float(dy)))
    if offsets:
        off = xy.new_tensor(offsets)
        neigh_xy = (xy[:, None, :] + off[None, :, :]).reshape(-1, 2)
        neigh_heat = _sample_map_at_xy(heat, neigh_xy, image_size=image_size)
        neigh_heat = neigh_heat.view(xy.shape[0], len(offsets), 2)
        neigh_sel = neigh_heat.gather(2, ch.view(-1, 1, 1).expand(-1, len(offsets), 1)).squeeze(2)
        ring_max = neigh_sel.max(dim=1).values
        contrast = F.relu(float(contrast_margin) - (node_heat - ring_max))
    else:
        contrast = torch.zeros_like(pos)

    weights = torch.where(
        ch == 1,
        torch.full_like(pos, float(boundary_weight)),
        torch.full_like(pos, float(interior_weight)),
    )
    per = pos + float(contrast_weight) * contrast
    return (per * weights).sum() / weights.sum().clamp_min(1.0)


def junction_separation_loss(
    logits: torch.Tensor,
    nodes_xy: torch.Tensor,
    node_kind: torch.Tensor,
    *,
    image_size: int,
    min_dist: float = 4.0,
    max_dist: float = 12.0,
    margin: float = 0.18,
    mid_ceiling: float = 0.28,
    interior_weight: float = 1.0,
    boundary_weight: float = 0.5,
) -> torch.Tensor:
    """Force a heat valley between nearby same-channel GT junctions.

    Sandvika graphs often place two junctions 4–12 px apart. A wide Gaussian
    (or a smoothed prediction) turns that pair into one ridge, and decode then
    keeps a single peak. For every same-channel pair in ``[min_dist, max_dist]``
    this term:
    1. pulls both endpoints up, and
    2. pushes the midpoint below ``min(endpoint heats) - margin`` and below
       ``mid_ceiling``.
    Pairs closer than ``min_dist`` are skipped: NMS cannot keep two peaks there.
    Empty graphs and tiles with no qualifying pair return 0.
    """
    if logits.ndim == 4:
        if logits.shape[0] != 1:
            raise ValueError(f"junction_separation_loss expects batch 1, got {tuple(logits.shape)}")
        logits = logits[0]
    if logits.ndim != 3 or logits.shape[0] != 2:
        raise ValueError(f"logits must be (2,H,W) or (1,2,H,W), got {tuple(logits.shape)}")
    if nodes_xy.numel() == 0:
        return logits.sum() * 0.0

    xy = nodes_xy.to(device=logits.device, dtype=logits.dtype).reshape(-1, 2)
    kinds = node_kind.to(device=logits.device).reshape(-1).long()
    if kinds.numel() != xy.shape[0]:
        kinds = torch.zeros((xy.shape[0],), dtype=torch.long, device=logits.device)
    kinds = kinds.clamp(0, 1)
    n = int(xy.shape[0])
    if n < 2:
        return logits.sum() * 0.0

    delta = xy[:, None, :] - xy[None, :, :]
    dist = torch.sqrt((delta * delta).sum(dim=-1).clamp_min(0.0))
    same = kinds[:, None] == kinds[None, :]
    triu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=logits.device), diagonal=1)
    pair_mask = triu & same & (dist >= float(min_dist)) & (dist <= float(max_dist))
    if not bool(pair_mask.any()):
        return logits.sum() * 0.0

    ia, ib = torch.where(pair_mask)
    xa = xy[ia]
    xb = xy[ib]
    mid = 0.5 * (xa + xb)
    ch = kinds[ia]

    heat = torch.sigmoid(logits)
    sampled = _sample_map_at_xy(heat, torch.cat([xa, xb, mid], dim=0), image_size=image_size)
    n_pair = int(ia.numel())
    heat_a = sampled[:n_pair].gather(1, ch.view(-1, 1)).squeeze(1)
    heat_b = sampled[n_pair : 2 * n_pair].gather(1, ch.view(-1, 1)).squeeze(1)
    heat_m = sampled[2 * n_pair :].gather(1, ch.view(-1, 1)).squeeze(1)

    endpoint_floor = torch.minimum(heat_a, heat_b)
    valley = F.relu(heat_m - (endpoint_floor - float(margin)))
    ceiling = F.relu(heat_m - float(mid_ceiling))
    # Keep both ends alive so a valley is not obtained by wiping the junctions.
    ends = F.relu(0.55 - heat_a) + F.relu(0.55 - heat_b)
    per = valley + ceiling + 0.5 * ends
    weights = torch.where(
        ch == 1,
        torch.full_like(per, float(boundary_weight)),
        torch.full_like(per, float(interior_weight)),
    )
    return (per * weights).sum() / weights.sum().clamp_min(1.0)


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
    edge_stage: str = "final",
) -> list[list[int]]:
    """Vectorized all-pairs edge scoring with distance gating and optional crossing NMS."""
    n = int(corners.shape[0])
    if n < 2:
        return []
    if max_len_frac is None:
        max_len_frac = 0.55 if model.edge_head in ("loi", "transformer") else 0.65
    max_len = float(max_len_frac) * float(model.image_size)

    ii, jj = torch.triu_indices(n, n, offset=1, device=corners.device)
    dists = torch.linalg.norm(corners[ii] - corners[jj], dim=1)
    keep = dists <= max_len
    ii, jj = ii[keep], jj[keep]
    if ii.numel() == 0:
        return []

    ca = corners[ii]
    cb = corners[jj]
    if model.edge_head == "transformer":
        ms = model.edge_logits_multistage(feat, ca, cb, num_nodes=n, chunk_size=chunk_size)
        key = f"{edge_stage}_logits"
        if key not in ms:
            raise ValueError(f"Unsupported edge_stage={edge_stage!r}")
        probs = torch.sigmoid(ms[key].float())
    elif ii.numel() <= chunk_size:
        probs = torch.sigmoid(model.edge_logits(feat, ca, cb).float())
    else:
        parts = []
        for start in range(0, int(ii.numel()), chunk_size):
            end = start + chunk_size
            parts.append(torch.sigmoid(model.edge_logits(feat, ca[start:end], cb[start:end]).float()))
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
