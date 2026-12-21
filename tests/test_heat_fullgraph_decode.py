"""Unit tests for full-graph GT / decode helpers."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR
from experiments.heat_decode_sweep.sweep_decode import (
    _full_gt,
    _interior_gt,
    decode_setting,
    decode_setting_full,
)


class _DummyModel:
    image_size = 256
    edge_head = "loi"

    def edge_logits(self, feat, ca, cb):  # noqa: ANN001
        # Prefer short pairs: score = 1 - normalized length (rough).
        d = torch.linalg.norm(ca - cb, dim=1)
        return 2.0 - d / 64.0


class FullGraphHelpersTest(unittest.TestCase):
    def test_full_gt_keeps_boundary(self) -> None:
        sample = {
            "nodes_xy": torch.tensor([[10.0, 10.0], [0.0, 20.0], [30.0, 0.0]], dtype=torch.float32),
            "node_kind": torch.tensor([NODE_INTERIOR, NODE_BOUNDARY, NODE_BOUNDARY], dtype=torch.int64),
            "edges": torch.tensor([[0, 1], [0, 2], [1, 2]], dtype=torch.int64),
        }
        nodes, edges, kinds = _full_gt(sample)
        self.assertEqual(len(nodes), 3)
        self.assertEqual(len(edges), 3)
        self.assertEqual(int((kinds == NODE_BOUNDARY).sum()), 2)
        int_n, int_e = _interior_gt(sample)
        self.assertEqual(len(int_n), 1)
        self.assertEqual(len(int_e), 0)

    def test_decode_setting_full_concatenates_channels(self) -> None:
        heat = torch.zeros(2, 32, 32)
        heat[NODE_INTERIOR, 8, 8] = 0.9
        heat[NODE_INTERIOR, 20, 12] = 0.8
        heat[NODE_BOUNDARY, 0, 16] = 0.95
        heat[NODE_BOUNDARY, 31, 10] = 0.7
        feat = torch.zeros(1, 4, 8, 8)
        model = _DummyModel()
        corners, edges, thr, kinds = decode_setting_full(
            model,
            heat,
            feat,
            peak_thresh=0.3,
            edge_thresh=0.0,
            topk=10,
            nms_kernel=3,
            rel_frac=0.0,
            crossing_nms=False,
        )
        self.assertEqual(len(corners), 4)
        self.assertEqual(int((kinds == NODE_INTERIOR).sum()), 2)
        self.assertEqual(int((kinds == NODE_BOUNDARY).sum()), 2)
        self.assertGreaterEqual(len(edges), 1)
        # Interior-only decode must not include border peaks.
        c_int, e_int, _ = decode_setting(
            model,
            heat,
            feat,
            peak_thresh=0.3,
            edge_thresh=0.0,
            topk=10,
            nms_kernel=3,
            rel_frac=0.0,
            crossing_nms=False,
        )
        self.assertEqual(len(c_int), 2)
        self.assertTrue(np.allclose(c_int, corners[kinds == NODE_INTERIOR]))


if __name__ == "__main__":
    unittest.main()
