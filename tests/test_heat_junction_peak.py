"""Unit tests for GT-junction peak supervision."""

from __future__ import annotations

import unittest

import torch

from baselines.lod2.heat_adapted.model import junction_peak_loss, nms_peaks


class JunctionPeakLossTests(unittest.TestCase):
    def test_empty_graph_is_zero(self):
        logits = torch.zeros((1, 2, 32, 32), requires_grad=True)
        loss = junction_peak_loss(
            logits,
            torch.zeros((0, 2)),
            torch.zeros((0,), dtype=torch.long),
            image_size=32,
        )
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_peak_at_gt_beats_flat_or_shifted_heat(self):
        nodes = torch.tensor([[8.0, 8.0], [20.0, 20.0]])
        kinds = torch.tensor([0, 1])
        peaked = torch.full((2, 32, 32), -4.0)
        peaked[0, 8, 8] = 6.0
        peaked[1, 20, 20] = 6.0
        flat = torch.full((2, 32, 32), -4.0)
        shifted = torch.full((2, 32, 32), -4.0)
        shifted[0, 8, 12] = 6.0
        shifted[1, 20, 24] = 6.0
        loss_peak = junction_peak_loss(peaked, nodes, kinds, image_size=32)
        loss_flat = junction_peak_loss(flat, nodes, kinds, image_size=32)
        loss_shift = junction_peak_loss(shifted, nodes, kinds, image_size=32)
        self.assertLess(float(loss_peak), float(loss_flat))
        self.assertLess(float(loss_peak), float(loss_shift))

    def test_ridge_between_nearby_junctions_is_penalized(self):
        nodes = torch.tensor([[10.0, 16.0], [16.0, 16.0]])
        kinds = torch.tensor([0, 0])
        two_peaks = torch.full((2, 32, 32), -5.0)
        two_peaks[0, 16, 10] = 6.0
        two_peaks[0, 16, 16] = 6.0
        ridge = torch.full((2, 32, 32), -5.0)
        ridge[0, 16, 10:17] = 6.0
        loss_peaks = junction_peak_loss(two_peaks, nodes, kinds, image_size=32, contrast_margin=0.2)
        loss_ridge = junction_peak_loss(ridge, nodes, kinds, image_size=32, contrast_margin=0.2)
        self.assertLess(float(loss_peaks), float(loss_ridge))

    def test_loss_decreases_when_optimized(self):
        torch.manual_seed(0)
        logits = torch.full((1, 2, 32, 32), -2.0, requires_grad=True)
        nodes = torch.tensor([[12.0, 12.0], [22.0, 18.0]])
        kinds = torch.tensor([0, 0])
        opt = torch.optim.SGD([logits], lr=1.5)
        start = float(junction_peak_loss(logits, nodes, kinds, image_size=32).detach())
        for _ in range(25):
            opt.zero_grad()
            loss = junction_peak_loss(logits, nodes, kinds, image_size=32)
            loss.backward()
            opt.step()
        end = float(junction_peak_loss(logits, nodes, kinds, image_size=32).detach())
        self.assertLess(end, start)
        heat = torch.sigmoid(logits[0, 0]).detach()
        peaks = nms_peaks(heat, threshold=0.3, nms_kernel=5, topk=10)
        self.assertGreaterEqual(int(peaks.shape[0]), 2)


if __name__ == "__main__":
    unittest.main()
