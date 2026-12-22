"""Unit tests for HEAT SAM 2.1 Hiera-FPN backbone."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from baselines.lod2.heat_adapted.model import HeatAdaptedNet


class Sam21ArchitectureTests(unittest.TestCase):
    def test_sam21_forward_shapes_no_pretrained(self):
        torch.manual_seed(0)
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="sam21_hiera_fpn",
            pretrained_backbone=False,
            sam21_variant="tiny",
            edge_head="transformer",
            loi_points=9,
            edge_feat_dim=32,
            edge_hidden=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
        )
        m.eval()
        x = torch.rand((1, 3, 64, 64))
        with torch.no_grad():
            out = m(x)
        self.assertEqual(tuple(out["junction_logits"].shape), (1, 2, 64, 64))
        self.assertEqual(tuple(out["feat"].shape), (1, 32, 16, 16))

    def test_sam21_checkpoint_roundtrip(self):
        torch.manual_seed(1)
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="sam21_hiera_fpn",
            pretrained_backbone=False,
            sam21_variant="tiny",
            edge_head="transformer",
            loi_points=7,
            edge_feat_dim=32,
            edge_hidden=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
        )
        ckpt = {"model": m.state_dict(), "arch": m.arch_config(), "args": {}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "t.pt"
            torch.save(ckpt, path)
            loaded = HeatAdaptedNet.from_checkpoint(torch.load(path, map_location="cpu", weights_only=False))
        self.assertEqual(loaded.backbone_type, "sam21_hiera_fpn")
        self.assertEqual(loaded.sam21_variant, "tiny")
        x = torch.rand((1, 3, 64, 64))
        m.eval()
        loaded.eval()
        with torch.no_grad():
            a = m(x)["junction_logits"]
            b = loaded(x)["junction_logits"]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_param_groups_backbone_lr(self):
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="sam21_hiera_fpn",
            pretrained_backbone=False,
            sam21_variant="tiny",
            edge_head="transformer",
            fpn_dim=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
        )
        groups = m.param_groups(1e-3, backbone_lr_mult=0.1)
        names = {g["name"] for g in groups}
        self.assertEqual(names, {"head", "backbone"})
        bb = next(g for g in groups if g["name"] == "backbone")
        self.assertAlmostEqual(bb["lr"], 1e-4)

    def test_rejects_non_multiple_of_32(self):
        with self.assertRaises(ValueError):
            HeatAdaptedNet(
                image_size=300,
                norm="gn",
                backbone="sam21_hiera_fpn",
                pretrained_backbone=False,
                sam21_variant="tiny",
                edge_head="transformer",
                fpn_dim=64,
                transformer_dim=128,
                transformer_heads=4,
                transformer_layers=2,
            )

    def test_pos_embed_tile_crop_non_multiple_window(self):
        """Pos-embed broadcast must handle H/W that are not multiples of the window."""
        from baselines.lod2.heat_adapted.sam21.hieradet import Hiera

        trunk = Hiera(
            embed_dim=96,
            num_heads=1,
            stages=(1, 2, 7, 2),
            global_att_blocks=(5, 7, 9),
            window_pos_embed_bkg_spatial_size=(7, 7),
        )
        # 75 % 8 != 0 — previous floor-tile path raised a size mismatch.
        pe = trunk._get_pos_embed((75, 75))
        self.assertEqual(tuple(pe.shape), (1, 75, 75, 96))


if __name__ == "__main__":
    unittest.main()
