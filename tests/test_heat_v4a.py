"""Unit tests for HEAT Track A (v4a) upgrades and v2/v3 backward compatibility.

Run with:
    PYTHONPATH=. python -m unittest tests.test_heat_v4a tests.test_heat_hard_negative_miner -v
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baselines.lod2.heat_adapted.geometry import (
    render_corner_heatmaps,
    segments_strictly_intersect,
    suppress_crossing_edges,
)
from baselines.lod2.heat_adapted.model import (
    HeatAdaptedNet,
    focal_heatmap_loss,
    nms_peaks,
    score_edges,
)
from baselines.lod2.heat_adapted.train import (
    _apply_d4,
    _photo_aug,
    _small_rotation,
    all_pairs_edge_loss,
    mix_pred_and_gt_corners,
    run_epoch,
)
from experiments.heat_v3_eval.eval_ckpts import _load_model


class D4AndAugmentationTests(unittest.TestCase):
    def test_d4_exact_image_and_coordinate_alignment(self):
        size = 32
        img = torch.zeros((3, size, size), dtype=torch.float32)
        pts = [(3, 7), (25, 4), (19, 28), (0, 31), (11, 14)]
        colors = [
            (1.0, 0.2, 0.1),
            (0.2, 1.0, 0.3),
            (0.1, 0.4, 1.0),
            (0.9, 0.9, 0.2),
            (0.8, 0.3, 0.9),
        ]
        for (x, y), rgb in zip(pts, colors):
            img[:, y, x] = torch.tensor(rgb)

        nodes = torch.tensor(pts, dtype=torch.float32)
        edges = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 4]], dtype=torch.long)
        sample = {
            "image": img,
            "nodes_xy": nodes,
            "node_kind": torch.tensor([0, 0, 1, 0, 1], dtype=torch.long),
            "edges": edges,
            "edge_a": nodes[edges[:, 0]],
            "edge_b": nodes[edges[:, 1]],
        }

        seen_coords = set()
        for k in range(8):
            aug = _apply_d4(sample, k)
            self.assertEqual(tuple(aug["image"].shape), (3, size, size))
            aug_nodes = aug["nodes_xy"]
            self.assertEqual(aug_nodes.shape, nodes.shape)
            seen_coords.add(tuple(tuple(row) for row in aug_nodes.tolist()))

            for i, rgb in enumerate(colors):
                x_new = int(round(float(aug_nodes[i, 0].item())))
                y_new = int(round(float(aug_nodes[i, 1].item())))
                self.assertGreaterEqual(x_new, 0)
                self.assertLess(x_new, size)
                self.assertGreaterEqual(y_new, 0)
                self.assertLess(y_new, size)
                pix = aug["image"][:, y_new, x_new].tolist()
                for c_idx in range(3):
                    self.assertAlmostEqual(pix[c_idx], rgb[c_idx], places=6, msg=f"D4 k={k} node={i}")

            # edge_a / edge_b remain exact matches to nodes_xy[edges]
            self.assertTrue(torch.equal(aug["edge_a"], aug_nodes[edges[:, 0]]))
            self.assertTrue(torch.equal(aug["edge_b"], aug_nodes[edges[:, 1]]))

        # All 8 D4 symmetries produce distinct coordinate layouts for asymmetric points
        self.assertEqual(len(seen_coords), 8)

    def test_fixed_rotation_sign_matches_tv_rotate(self):
        size = 64
        img = torch.zeros((3, size, size), dtype=torch.float32)
        # Put a bright Gaussian blob at (50, 20)
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        blob = torch.exp(-((xx - 50.0) ** 2 + (yy - 20.0) ** 2) / (2.0 * 1.5 ** 2))
        img[0] = blob
        nodes = torch.tensor([[50.0, 20.0]], dtype=torch.float32)
        sample = {
            "image": img,
            "nodes_xy": nodes,
            "node_kind": torch.tensor([0], dtype=torch.long),
            "edges": torch.zeros((0, 2), dtype=torch.long),
        }
        for deg in (8.0, -8.0, 15.0, -15.0):
            rot = _small_rotation(sample, deg)
            flat_idx = int(rot["image"][0].argmax().item())
            peak_y, peak_x = divmod(flat_idx, size)
            pred_x, pred_y = rot["nodes_xy"][0].tolist()
            err = math.hypot(peak_x - pred_x, peak_y - pred_y)
            self.assertLess(err, 1.5, f"deg={deg}: image peak=({peak_x},{peak_y}) vs node=({pred_x:.1f},{pred_y:.1f})")

    def test_photo_aug_bounds_and_finite(self):
        rng = np.random.default_rng(42)
        img = torch.rand((3, 64, 64))
        for _ in range(10):
            out = _photo_aug(img, rng)
            self.assertEqual(out.shape, img.shape)
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)


class FocalLossAndNormTests(unittest.TestCase):
    def test_focal_normalize_by_pos_and_empty_map(self):
        logits = torch.full((1, 64, 64), -2.0, requires_grad=True)
        # Empty target (e.g. untruncated tile boundary channel) must not spike
        empty_target = torch.zeros((1, 64, 64))
        loss_empty = focal_heatmap_loss(logits, empty_target, normalize_by_pos=True)
        self.assertTrue(bool(torch.isfinite(loss_empty)))
        self.assertLess(loss_empty.item(), 0.1)

        # Target with corners produces O(0.1 - 5.0) loss rather than O(0.005)
        nodes = np.array([[16.0, 16.0], [32.0, 32.0], [48.0, 48.0]], dtype=np.float32)
        kinds = np.array([0, 0, 0], dtype=np.int8)
        heat = torch.from_numpy(render_corner_heatmaps(nodes, kinds, 64, sigma=1.5))[0:1]
        loss_pos = focal_heatmap_loss(logits, heat, normalize_by_pos=True)
        loss_mean = focal_heatmap_loss(logits, heat, normalize_by_pos=False)
        self.assertGreater(loss_pos.item(), loss_mean.item() * 10.0)
        loss_pos.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_density_reweight_prefers_dense_over_isolated(self):
        # Dense cluster vs isolated corner: fixed density_reweight gives higher loss
        # when the dense cluster is wrong than when the isolated corner is wrong.
        dense_nodes = np.array([[20.0, 20.0], [23.0, 20.0], [20.0, 23.0], [23.0, 23.0]], dtype=np.float32)
        iso_nodes = np.array([[50.0, 50.0]], dtype=np.float32)
        all_nodes = np.vstack([dense_nodes, iso_nodes])
        kinds = np.zeros((len(all_nodes),), dtype=np.int8)
        heat = torch.from_numpy(render_corner_heatmaps(all_nodes, kinds, 64, sigma=1.5))[0:1]

        # Make dense cluster miss while isolated is perfect, vs vice versa (equal number of missed pixels)
        logits_miss_dense = torch.full((1, 64, 64), -6.0)
        logits_miss_dense[0, 50, 50] = 6.0
        logits_miss_dense[0, 20:24, 20:24] = 6.0
        logits_miss_dense[0, 21, 21] = -2.0  # 1 bad pixel inside dense cluster

        logits_miss_iso = torch.full((1, 64, 64), -6.0)
        logits_miss_iso[0, 20:24, 20:24] = 6.0
        logits_miss_iso[0, 50, 50] = -2.0  # 1 bad pixel at isolated corner

        l_dense = focal_heatmap_loss(logits_miss_dense, heat, density_reweight=True)
        l_iso = focal_heatmap_loss(logits_miss_iso, heat, density_reweight=True)
        self.assertGreater(float(l_dense), float(l_iso))

    def test_groupnorm_safe_at_bs1(self):
        model = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=11, edge_feat_dim=64)
        for m in model.modules():
            self.assertNotIsInstance(m, torch.nn.BatchNorm2d)
        x = torch.rand((1, 3, 64, 64))
        model.train()
        out_train = model(x)
        model.eval()
        out_eval = model(x)
        # GroupNorm has zero train/eval batch-stat drift!
        self.assertTrue(torch.allclose(out_train["junction_logits"], out_eval["junction_logits"], atol=1e-6))
        self.assertTrue(torch.allclose(out_train["feat"], out_eval["feat"], atol=1e-6))


class LoIEdgeHeadTests(unittest.TestCase):
    def _check_symmetry(self, device: torch.device):
        torch.manual_seed(0)
        model = HeatAdaptedNet(
            image_size=64, edge_hidden=128, norm="gn", edge_head="loi", loi_points=11, edge_feat_dim=64
        ).to(device)
        model.eval()
        img = torch.rand((1, 3, 64, 64), device=device)
        out = model(img)
        feat = out["feat"]
        # /4 resolution for image_size=64 -> 16x16
        self.assertEqual(tuple(feat.shape), (1, 64, 16, 16))

        # Random + horizontal (dy=0) + vertical (dx=0) + diagonal pairs
        a = torch.tensor(
            [[5.2, 10.4], [10.0, 20.0], [30.0, 5.0], [55.1, 58.3], [12.0, 12.0]],
            device=device,
        )
        b = torch.tensor(
            [[48.7, 31.2], [45.0, 20.0], [30.0, 50.0], [8.4, 9.2], [12.0, 40.0]],
            device=device,
        )
        with torch.no_grad():
            lab = model.edge_logits(feat, a, b)
            lba = model.edge_logits(feat, b, a)
        self.assertTrue(torch.equal(lab, lba), f"max diff={(lab - lba).abs().max().item()}")

    def test_edge_logit_symmetry_cpu(self):
        self._check_symmetry(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_edge_logit_symmetry_cuda(self):
        self._check_symmetry(torch.device("cuda"))

    def test_loi_uses_interior_segment_features(self):
        torch.manual_seed(1)
        model = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=11, edge_feat_dim=32)
        model.eval()
        feat = torch.zeros((1, 32, 16, 16))
        a = torch.tensor([[4.0, 32.0]])
        b = torch.tensor([[60.0, 32.0]])
        with torch.no_grad():
            l0 = model.edge_logits(feat, a, b).clone()
            # Perturb ONLY the midpoint cell (x=32 -> grid col 8, y=32 -> grid row 8), leaving endpoints untouched
            feat_mid = feat.clone()
            feat_mid[:, :, 8, 8] = 5.0
            l1 = model.edge_logits(feat_mid, a, b)
        self.assertNotAlmostEqual(float(l0.item()), float(l1.item()), places=4)


class LiveCornerMixingAndAllPairsLossTests(unittest.TestCase):
    def test_mix_pred_and_gt_corners_matches_replaces_and_appends_fps(self):
        size = 64
        gt_nodes = torch.tensor([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0]], dtype=torch.float32)
        gt_edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

        # Construct junction logits with:
        # - a peak at (12, 11) -> dist ~2.24 px from GT 0 (should MATCH & replace GT 0)
        # - a strong FP peak at (25, 50) -> far from all GT (should be APPENDED as FP)
        # - a boundary FP peak at (55, 55) -> far from all GT (should be APPENDED as FP)
        j_logits = torch.full((1, 2, size, size), -6.0)
        j_logits[0, 0, 11, 12] = 4.0  # matched to GT 0
        j_logits[0, 0, 50, 25] = 3.0  # FP interior
        j_logits[0, 1, 55, 55] = 2.5  # FP boundary

        mixed, edges_out, stats = mix_pred_and_gt_corners(
            gt_nodes,
            gt_edges,
            j_logits,
            image_size=size,
            peak_thresh=0.1,
            match_dist=5.0,
            max_corners=50,
            max_fp_corners=20,
            gt_jitter_std=0.0,
        )
        self.assertEqual(stats["n_gt"], 3)
        self.assertEqual(stats["n_matched"], 1)
        self.assertEqual(stats["n_fp"], 2)
        self.assertEqual(mixed.shape, (5, 2))
        self.assertTrue(torch.equal(edges_out, gt_edges))
        # GT 0 replaced with predicted peak (12, 11)
        self.assertTrue(torch.allclose(mixed[0], torch.tensor([12.0, 11.0])))
        # Unmatched GT 1 and 2 preserved (jitter=0)
        self.assertTrue(torch.allclose(mixed[1], gt_nodes[1]))
        self.assertTrue(torch.allclose(mixed[2], gt_nodes[2]))
        # FP peaks appended in descending confidence order
        self.assertTrue(torch.allclose(mixed[3], torch.tensor([25.0, 50.0])))
        self.assertTrue(torch.allclose(mixed[4], torch.tensor([55.0, 55.0])))

    def test_all_pairs_loss_ohem_and_deterministic_val(self):
        torch.manual_seed(0)
        model = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=9, edge_feat_dim=32)
        img = torch.rand((1, 3, 64, 64))
        out = model(img)
        feat = out["feat"]

        g = torch.Generator().manual_seed(7)
        corners = torch.rand((40, 2), generator=g) * 63.0
        gt_edges = torch.tensor([[i, (i + 1) % 20] for i in range(20)], dtype=torch.long)

        # Deterministic validation (repeated calls identical even with max_neg_pairs cap)
        with torch.no_grad():
            v1 = all_pairs_edge_loss(model, feat, corners, gt_edges, train=False, max_neg_pairs=100)
            v2 = all_pairs_edge_loss(model, feat, corners, gt_edges, train=False, max_neg_pairs=100)
        self.assertEqual(float(v1.item()), float(v2.item()))
        self.assertTrue(bool(torch.isfinite(v1)))

        # Train mode with OHEM + gradient check
        loss = all_pairs_edge_loss(
            model,
            feat,
            corners,
            gt_edges,
            train=True,
            pos_weight=3.0,
            ohem_hard_ratio=4.0,
            ohem_rand_ratio=2.0,
            generator=torch.Generator().manual_seed(11),
        )
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        grads = [p.grad for p in model.edge_mlp.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(bool(torch.isfinite(gr).all()) for gr in grads))

        # Degenerate: 0 GT edges (all FP corners) still gives finite negative loss
        with torch.no_grad():
            l_fp = all_pairs_edge_loss(
                model, feat.detach(), corners[:10], torch.zeros((0, 2), dtype=torch.long), train=True
            )
        self.assertTrue(bool(torch.isfinite(l_fp)))
        self.assertGreater(float(l_fp.item()), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_all_pairs_loss_cuda_matches_cpu(self):
        torch.manual_seed(2)
        m_cpu = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=9, edge_feat_dim=32)
        m_cpu.eval()
        m_gpu = HeatAdaptedNet(image_size=64, norm="gn", edge_head="loi", loi_points=9, edge_feat_dim=32).cuda()
        m_gpu.load_state_dict(m_cpu.state_dict())
        m_gpu.eval()

        img = torch.rand((1, 3, 64, 64))
        corners = torch.rand((30, 2)) * 63.0
        gt_edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        with torch.no_grad():
            l_cpu = all_pairs_edge_loss(m_cpu, m_cpu(img)["feat"], corners, gt_edges, train=False)
            l_gpu = all_pairs_edge_loss(m_gpu, m_gpu(img.cuda())["feat"], corners.cuda(), gt_edges.cuda(), train=False)
        self.assertAlmostEqual(float(l_cpu.item()), float(l_gpu.item()), places=4)


class CrossingNMSTests(unittest.TestCase):
    def test_segments_intersect_and_crossing_nms(self):
        # Square with two crossing diagonals (0-2 and 1-3)
        corners = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        self.assertTrue(segments_strictly_intersect(corners[0], corners[2], corners[1], corners[3]))
        self.assertFalse(segments_strictly_intersect(corners[0], corners[1], corners[2], corners[3]))

        edges = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]]
        scores = [0.95, 0.94, 0.93, 0.92, 0.80, 0.70]
        kept = suppress_crossing_edges(corners, edges, scores)
        # All 4 boundary edges (sharing endpoints) + higher-scoring diagonal [0, 2] kept; [1, 3] dropped
        self.assertIn([0, 1], kept)
        self.assertIn([1, 2], kept)
        self.assertIn([2, 3], kept)
        self.assertIn([3, 0], kept)
        self.assertIn([0, 2], kept)
        self.assertNotIn([1, 3], kept)


class CheckpointBackwardCompatTests(unittest.TestCase):
    def test_roundtrip_legacy_and_v4a_checkpoints(self):
        torch.manual_seed(0)
        x = torch.rand((1, 3, 64, 64))
        a = torch.tensor([[8.0, 8.0], [12.0, 40.0]])
        b = torch.tensor([[50.0, 16.0], [45.0, 50.0]])

        with tempfile.TemporaryDirectory() as tmp:
            # Legacy v2/v3 style checkpoint (no "arch" key, BN + stride-16 endpoint MLP)
            legacy = HeatAdaptedNet(image_size=64, edge_hidden=128, norm="bn", edge_head="legacy")
            legacy.eval()
            p_leg = Path(tmp) / "legacy.pt"
            torch.save({"model": legacy.state_dict(), "epoch": 10, "args": {"image_size": 64}, "val_loss": 0.4}, p_leg)
            loaded_leg, _ = _load_model(p_leg, torch.device("cpu"))
            self.assertEqual(loaded_leg.norm_type, "bn")
            self.assertEqual(loaded_leg.edge_head, "legacy")
            with torch.no_grad():
                o1, o2 = legacy(x), loaded_leg(x)
                self.assertTrue(torch.allclose(o1["junction_logits"], o2["junction_logits"]))
                self.assertTrue(
                    torch.allclose(legacy.edge_logits(o1["feat"], a, b), loaded_leg.edge_logits(o2["feat"], a, b))
                )

            # v4a Track A checkpoint (GroupNorm + LoI head + arch metadata)
            v4a = HeatAdaptedNet(
                image_size=64, edge_hidden=192, norm="gn", edge_head="loi", loi_points=11, edge_feat_dim=64
            )
            v4a.eval()
            p_v4a = Path(tmp) / "v4a.pt"
            torch.save(
                {"model": v4a.state_dict(), "arch": v4a.arch_config(), "epoch": 5, "args": {"image_size": 64}},
                p_v4a,
            )
            loaded_v4a, _ = _load_model(p_v4a, torch.device("cpu"))
            self.assertEqual(loaded_v4a.norm_type, "gn")
            self.assertEqual(loaded_v4a.edge_head, "loi")
            self.assertEqual(loaded_v4a.loi_points, 11)
            with torch.no_grad():
                o1, o2 = v4a(x), loaded_v4a(x)
                self.assertTrue(torch.allclose(o1["junction_logits"], o2["junction_logits"]))
                self.assertTrue(
                    torch.allclose(v4a.edge_logits(o1["feat"], a, b), loaded_v4a.edge_logits(o2["feat"], a, b))
                )

    def test_real_v2_and_v3_checkpoints_load_and_score(self):
        ckpt_root = Path("/raid/home/sandej17/MultiLOD/baselines/lod2/heat_adapted/checkpoints")
        for run_name in ("run_gpu_mb_v2", "run_gpu_mb_v3"):
            p = ckpt_root / run_name / "best.pt"
            if not p.is_file():
                continue
            model, ckpt = _load_model(p, torch.device("cpu"))
            self.assertEqual(model.norm_type, "bn")
            self.assertEqual(model.edge_head, "legacy")
            x = torch.rand((1, 3, 256, 256))
            with torch.no_grad():
                out = model(x)
                self.assertEqual(tuple(out["junction_logits"].shape), (1, 2, 256, 256))
                self.assertEqual(tuple(out["feat"].shape), (1, 256, 16, 16))
                corners = nms_peaks(torch.sigmoid(out["junction_logits"][0, 0]), threshold=0.1, topk=32)
                _ = score_edges(model, out["feat"], corners, 0.5, crossing_nms=True)

    def test_run_epoch_v4a_with_eval_decode_and_grad_accum(self):
        torch.manual_seed(0)
        size = 64
        samples = []
        for s in range(3):
            nodes = torch.tensor([[12.0, 12.0], [48.0, 12.0], [48.0, 48.0], [12.0, 48.0]], dtype=torch.float32)
            kinds = torch.zeros((4,), dtype=torch.long)
            edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
            heat = torch.from_numpy(render_corner_heatmaps(nodes.numpy(), kinds.numpy(), size, sigma=1.5))
            samples.append(
                [
                    {
                        "image": torch.rand((3, size, size)),
                        "heatmaps": heat,
                        "nodes_xy": nodes,
                        "node_kind": kinds,
                        "edges": edges,
                        "edge_a": nodes[edges[:, 0]],
                        "edge_b": nodes[edges[:, 1]],
                    }
                ]
            )
        model = HeatAdaptedNet(
            image_size=size, edge_hidden=64, norm="gn", edge_head="loi", loi_points=9, edge_feat_dim=32,
            head_bias_init=-2.19,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        tr = run_epoch(
            model, samples, opt, torch.device("cpu"),
            train=True, interior_weight=1.0, boundary_weight=0.25, edge_loss_weight=1.0,
            density_reweight=False, focal_norm_pos=True, edge_loss_mode="all_pairs",
            mix_pred_corners=True, grad_accum=2, grad_clip=1.0, log_every=0,
        )
        self.assertTrue(math.isfinite(tr["loss"]))
        va = run_epoch(
            model, samples, opt, torch.device("cpu"),
            train=False, interior_weight=1.0, boundary_weight=0.25, edge_loss_weight=1.0,
            density_reweight=False, focal_norm_pos=True, edge_loss_mode="all_pairs",
            eval_decode=True, eval_decode_stride=1, eval_decode_topk=350, log_every=0,
        )
        self.assertIn("edge_f1", va)
        self.assertIn("node_f1", va)
        self.assertEqual(va["decode_tiles"], 3)


if __name__ == "__main__":
    unittest.main()
