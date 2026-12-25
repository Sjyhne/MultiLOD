"""Unit tests for nearby-junction midpoint valley supervision."""

from __future__ import annotations

import unittest

import torch

from baselines.lod2.heat_adapted.model import junction_separation_loss, nms_peaks


class JunctionSeparationLossTests(unittest.TestCase):
    def test_empty_graph_is_zero(self):
        logits = torch.zeros((1, 2, 32, 32), requires_grad=True)
        loss = junction_separation_loss(
            logits,
            torch.zeros((0, 2)),
            torch.zeros((0,), dtype=torch.long),
            image_size=32,
        )
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_close_pairs_below_min_dist_are_ignored(self):
        nodes = torch.tensor([[10.0, 16.0], [12.0, 16.0]])
        kinds = torch.tensor([0, 0])
        logits = torch.zeros((2, 32, 32), requires_grad=True)
        loss = junction_separation_loss(logits, nodes, kinds, image_size=32, min_dist=4.0)
        self.assertEqual(float(loss.detach()), 0.0)

    def test_two_peaks_beat_a_merged_ridge(self):
        nodes = torch.tensor([[10.0, 16.0], [18.0, 16.0]])
        kinds = torch.tensor([0, 0])
        two_peaks = torch.full((2, 32, 32), -5.0)
        two_peaks[0, 16, 10] = 6.0
        two_peaks[0, 16, 18] = 6.0
        ridge = torch.full((2, 32, 32), -5.0)
        ridge[0, 16, 10:19] = 6.0
        loss_peaks = junction_separation_loss(two_peaks, nodes, kinds, image_size=32)
        loss_ridge = junction_separation_loss(ridge, nodes, kinds, image_size=32)
        self.assertLess(float(loss_peaks), float(loss_ridge))

    def test_other_channel_pair_is_ignored(self):
        nodes = torch.tensor([[10.0, 16.0], [18.0, 16.0]])
        kinds = torch.tensor([0, 1])
        ridge = torch.full((2, 32, 32), -5.0)
        ridge[0, 16, 10:19] = 6.0
        ridge[1, 16, 10:19] = 6.0
        loss = junction_separation_loss(ridge, nodes, kinds, image_size=32)
        self.assertEqual(float(loss.detach()), 0.0)

    def test_loss_decreases_when_optimized(self):
        torch.manual_seed(0)
        logits = torch.full((1, 2, 32, 32), -2.0, requires_grad=True)
        nodes = torch.tensor([[10.0, 16.0], [18.0, 16.0]])
        kinds = torch.tensor([0, 0])
        opt = torch.optim.SGD([logits], lr=1.8)
        start = float(junction_separation_loss(logits, nodes, kinds, image_size=32).detach())
        for _ in range(40):
            opt.zero_grad()
            loss = junction_separation_loss(logits, nodes, kinds, image_size=32)
            loss.backward()
            opt.step()
        end = float(junction_separation_loss(logits, nodes, kinds, image_size=32).detach())
        self.assertLess(end, start)
        heat = torch.sigmoid(logits[0, 0]).detach()
        peaks = nms_peaks(heat, threshold=0.3, nms_kernel=5, topk=10)
        self.assertGreaterEqual(int(peaks.shape[0]), 2)
        mid = float(heat[16, 14])
        left = float(heat[16, 10])
        right = float(heat[16, 18])
        self.assertLess(mid, min(left, right))


if __name__ == "__main__":
    unittest.main()
