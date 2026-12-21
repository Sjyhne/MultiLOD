"""Unit tests for HEAT Track B (v4b): ResNet-50-FPN + Edge Transformer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from baselines.lod2.heat_adapted.model import HeatAdaptedNet, score_edges
from baselines.lod2.heat_adapted.train import all_pairs_edge_loss, run_epoch
from experiments.heat_v3_eval.eval_ckpts import _load_model


class V4bArchitectureTests(unittest.TestCase):
    def test_resnet_fpn_forward_shapes(self):
        torch.manual_seed(0)
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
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

    def test_symmetric_multistage_and_stage_blend(self):
        torch.manual_seed(1)
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
            loi_points=7,
            edge_feat_dim=32,
            edge_hidden=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
            refine_weight=0.35,
        )
        m.eval()
        with torch.no_grad():
            feat = m(torch.rand((1, 3, 64, 64)))["feat"]
            a = torch.tensor([[10.0, 12.0], [40.0, 50.0]])
            b = torch.tensor([[30.0, 14.0], [22.0, 48.0]])
            ms_ab = m.edge_logits_multistage(feat, a, b, num_nodes=2)
            ms_ba = m.edge_logits_multistage(feat, b, a, num_nodes=2)
            self.assertTrue(torch.allclose(ms_ab["s1_logits"], ms_ba["s1_logits"], atol=1e-5))
            self.assertTrue(torch.allclose(ms_ab["final_logits"], ms_ba["final_logits"], atol=1e-5))
            w = float(m.refine_weight)
            blended = (1.0 - w) * ms_ab["s2_top"] + w * ms_ab["s3_top"]
            self.assertTrue(torch.allclose(ms_ab["final_logits"][ms_ab["top_idx"]], blended, atol=1e-5))

    def test_stage2_budget(self):
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
            stage2_k_mult=3,
            stage2_k_min=256,
            stage2_k_max=1024,
        )
        self.assertEqual(m.stage2_budget(100, 5000), 300)
        self.assertEqual(m.stage2_budget(20, 5000), 256)
        self.assertEqual(m.stage2_budget(400, 5000), 1024)
        self.assertEqual(m.stage2_budget(100, 200), 200)

    def test_transformer_all_pairs_loss_finite_with_stages(self):
        torch.manual_seed(2)
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
            loi_points=9,
            edge_feat_dim=32,
            edge_hidden=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
        )
        m.train()
        feat = m(torch.rand((1, 3, 64, 64)))["feat"]
        corners = torch.tensor(
            [[8.0, 8.0], [48.0, 8.0], [48.0, 48.0], [8.0, 48.0], [28.0, 28.0]],
            dtype=torch.float32,
        )
        edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        stage_losses: dict[str, float] = {}
        loss = all_pairs_edge_loss(
            m,
            feat,
            corners,
            edges,
            train=True,
            stage_losses=stage_losses,
        )
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(float(loss.item()), 0.0)
        for key in ("s1", "s2", "s3"):
            self.assertIn(key, stage_losses)
            self.assertTrue(math.isfinite(stage_losses[key]))

    def test_param_groups_backbone_lr_mult(self):
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
        )
        groups = m.param_groups(1e-3, backbone_lr_mult=0.1)
        self.assertEqual(len(groups), 2)
        lrs = {g["name"]: g["lr"] for g in groups}
        self.assertAlmostEqual(lrs["head"], 1e-3)
        self.assertAlmostEqual(lrs["backbone"], 1e-4)

    def test_v4b_checkpoint_roundtrip(self):
        torch.manual_seed(0)
        x = torch.rand((1, 3, 64, 64))
        a = torch.tensor([[8.0, 8.0], [12.0, 40.0]])
        b = torch.tensor([[50.0, 16.0], [45.0, 50.0]])
        model = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
            loi_points=9,
            edge_feat_dim=32,
            edge_hidden=64,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
        )
        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v4b.pt"
            torch.save(
                {"model": model.state_dict(), "arch": model.arch_config(), "epoch": 1, "args": {"image_size": 64}},
                p,
            )
            loaded, _ = _load_model(p, torch.device("cpu"))
            self.assertEqual(loaded.backbone_type, "resnet50_fpn")
            self.assertEqual(loaded.edge_head, "transformer")
            with torch.no_grad():
                o1, o2 = model(x), loaded(x)
                self.assertTrue(torch.allclose(o1["junction_logits"], o2["junction_logits"], atol=1e-5))
                self.assertTrue(
                    torch.allclose(
                        model.edge_logits(o1["feat"], a, b, stage="final"),
                        loaded.edge_logits(o2["feat"], a, b, stage="final"),
                        atol=1e-5,
                    )
                )

    def test_v4a_still_loads_after_v4b_code(self):
        """Ensure v4a arch inference path in from_checkpoint is unchanged."""
        torch.manual_seed(0)
        v4a = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=9, edge_feat_dim=32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v4a.pt"
            torch.save({"model": v4a.state_dict(), "arch": v4a.arch_config(), "epoch": 1}, p)
            loaded, _ = _load_model(p, torch.device("cpu"))
            self.assertEqual(loaded.edge_head, "loi")
            self.assertEqual(loaded.backbone_type, "unet")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_score_edges_transformer_cuda(self):
        m = HeatAdaptedNet(
            image_size=64,
            norm="gn",
            backbone="resnet50_fpn",
            pretrained_backbone=False,
            edge_head="transformer",
            loi_points=7,
            edge_feat_dim=32,
            transformer_dim=128,
            transformer_heads=4,
            transformer_layers=2,
            fpn_dim=64,
        ).cuda()
        m.eval()
        with torch.no_grad():
            out = m(torch.rand((1, 3, 64, 64)).cuda())
            corners = torch.tensor([[10.0, 10.0], [50.0, 12.0], [48.0, 50.0], [12.0, 48.0]], device="cuda")
            edges = score_edges(m, out["feat"], corners, 0.3, crossing_nms=True, edge_stage="final")
        self.assertIsInstance(edges, list)


if __name__ == "__main__":
    unittest.main()