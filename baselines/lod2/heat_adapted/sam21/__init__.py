"""Vendored SAM 2.1 Hiera + FPN image encoder (Meta SAM2, Apache-2.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.ops import FrozenBatchNorm2d

from baselines.lod2.heat_adapted.sam21.hieradet import Hiera
from baselines.lod2.heat_adapted.sam21.image_encoder import FpnNeck, ImageEncoder
from baselines.lod2.heat_adapted.sam21.position_encoding import PositionEmbeddingSine

# Variant configs mirror facebookresearch/sam2 configs/sam2.1/*.yaml
SAM21_VARIANTS: dict[str, dict[str, Any]] = {
    "tiny": {
        "embed_dim": 96,
        "num_heads": 1,
        "stages": (1, 2, 7, 2),
        "global_att_blocks": (5, 7, 9),
        "window_pos_embed_bkg_spatial_size": (7, 7),
        "backbone_channel_list": [768, 384, 192, 96],
        "ckpt_name": "sam2.1_hiera_tiny.pt",
    },
    "small": {
        "embed_dim": 96,
        "num_heads": 1,
        "stages": (1, 2, 11, 2),
        "global_att_blocks": (7, 10, 13),
        "window_pos_embed_bkg_spatial_size": (7, 7),
        "backbone_channel_list": [768, 384, 192, 96],
        "ckpt_name": "sam2.1_hiera_small.pt",
    },
    "base_plus": {
        "embed_dim": 112,
        "num_heads": 2,
        "stages": (2, 3, 16, 3),  # Hiera defaults for base+
        "global_att_blocks": (12, 16, 20),
        "window_pos_embed_bkg_spatial_size": (14, 14),
        "backbone_channel_list": [896, 448, 224, 112],
        "ckpt_name": "sam2.1_hiera_base_plus.pt",
    },
    "large": {
        "embed_dim": 144,
        "num_heads": 2,
        "stages": (2, 6, 36, 4),
        "global_att_blocks": (23, 33, 43),
        "window_pos_embed_bkg_spatial_size": (7, 7),
        "window_spec": (8, 4, 16, 8),
        "backbone_channel_list": [1152, 576, 288, 144],
        "ckpt_name": "sam2.1_hiera_large.pt",
    },
}

DEFAULT_CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "sam21"

# PatchEmbed uses stride 4; Hiera stages pool ×2 three times → need multiple of 32.
SAM21_PATCH_STRIDE = 4
SAM21_MIN_STRIDE_PRODUCT = 32


def assert_sam21_image_size(image_size: int, *, variant: str = "small") -> None:
    """Validate that ``image_size`` yields integer Hiera/FPN feature maps.

    Positional-window tiling is robust to non-multiples of the window, but the
    FPN neck and LoI heads assume integer stride-4/8/16 maps, so the spatial
    size after patch-embed must be divisible by 8 (i.e. ``image_size % 32 == 0``).
    """
    size = int(image_size)
    if size <= 0 or size % SAM21_MIN_STRIDE_PRODUCT != 0:
        raise ValueError(
            f"sam21_hiera_fpn requires image_size divisible by {SAM21_MIN_STRIDE_PRODUCT} "
            f"(got {size}; variant={variant!r}). Use e.g. 256 or 320."
        )


def _freeze_bn(module: nn.Module) -> None:
    """Replace BatchNorm2d with FrozenBatchNorm2d (safe eval stats)."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features)
            frozen.load_state_dict(child.state_dict())
            setattr(module, name, frozen)
        else:
            _freeze_bn(child)


def build_sam21_image_encoder(
    variant: str = "small",
    *,
    checkpoint: str | Path | None = None,
    pretrained: bool = True,
    scalp: int = 1,
    d_model: int = 256,
) -> ImageEncoder:
    """Build SAM 2.1 Hiera trunk + FPN neck (strides 4/8/16 after scalp=1)."""
    if variant not in SAM21_VARIANTS:
        raise ValueError(f"Unknown sam21 variant={variant!r}; expected one of {sorted(SAM21_VARIANTS)}")
    cfg = SAM21_VARIANTS[variant]
    trunk_kwargs: dict[str, Any] = {
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "stages": cfg["stages"],
        "global_att_blocks": cfg["global_att_blocks"],
        "window_pos_embed_bkg_spatial_size": cfg["window_pos_embed_bkg_spatial_size"],
        "return_interm_layers": True,
    }
    if "window_spec" in cfg:
        trunk_kwargs["window_spec"] = cfg["window_spec"]
    trunk = Hiera(**trunk_kwargs)
    neck = FpnNeck(
        position_encoding=PositionEmbeddingSine(num_pos_feats=d_model, normalize=True),
        d_model=d_model,
        backbone_channel_list=list(cfg["backbone_channel_list"]),
        fpn_top_down_levels=[2, 3],
        fpn_interp_model="nearest",
    )
    encoder = ImageEncoder(trunk=trunk, neck=neck, scalp=int(scalp))
    _freeze_bn(encoder)

    if pretrained:
        ckpt_path = Path(checkpoint) if checkpoint else (DEFAULT_CKPT_DIR / cfg["ckpt_name"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"SAM 2.1 checkpoint not found at {ckpt_path}. "
                f"Download {cfg['ckpt_name']} from "
                "https://dl.fbaipublicfiles.com/segment_anything_2/092824/ "
                f"into {DEFAULT_CKPT_DIR}"
            )
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        enc_state = {}
        for k, v in state.items():
            if k.startswith("image_encoder."):
                enc_state[k[len("image_encoder.") :]] = v
        if not enc_state:
            # Already an image-encoder-only state dict
            enc_state = {k: v for k, v in state.items() if not k.startswith("sam_")}
        missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
        # Position encoding has no params; ignore missing buffers that are caches.
        missing = [m for m in missing if "position_encoding.cache" not in m]
        if unexpected:
            raise RuntimeError(f"Unexpected SAM21 encoder keys: {unexpected[:8]}...")
        if missing:
            raise RuntimeError(f"Missing SAM21 encoder keys: {missing[:8]}...")
    return encoder


__all__ = [
    "SAM21_VARIANTS",
    "build_sam21_image_encoder",
    "ImageEncoder",
    "Hiera",
]
