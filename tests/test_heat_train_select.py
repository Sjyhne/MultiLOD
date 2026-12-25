"""Unit tests for HEAT checkpoint selection and fine-tune image size."""

from __future__ import annotations

import unittest

from baselines.lod2.heat_adapted.train import (
    checkpoint_image_size,
    node_f1_checkpoint_improves,
    should_decode_val,
)


class HeatTrainSelectTests(unittest.TestCase):
    def test_node_f1_selection_decodes_every_epoch(self):
        self.assertTrue(should_decode_val("node_f1", 0, 1))
        self.assertTrue(should_decode_val("node_f1", 2, 1))
        self.assertTrue(should_decode_val("node_f1", 2, 2))
        self.assertTrue(should_decode_val("edge_f1", 0, 3))
        self.assertFalse(should_decode_val("val_loss", 0, 1))
        self.assertFalse(should_decode_val("val_loss", 2, 1))
        self.assertTrue(should_decode_val("val_loss", 2, 2))

    def test_node_f1_tie_break_uses_selected_checkpoint_edge_f1(self):
        best_node = -1.0
        best_edge = -1.0
        history = [(0.50, 0.40), (0.60, 0.30), (0.60, 0.35)]
        selected = []
        for node_f1, edge_f1 in history:
            if node_f1_checkpoint_improves(node_f1, edge_f1, best_node, best_edge):
                best_node = node_f1
                best_edge = edge_f1
                selected.append((node_f1, edge_f1))
        self.assertEqual(selected, history)
        self.assertEqual(best_edge, 0.35)

    def test_checkpoint_image_size_prefers_arch(self):
        self.assertEqual(checkpoint_image_size({"arch": {"image_size": 320}, "args": {"image_size": 256}}), 320)
        self.assertEqual(checkpoint_image_size({"args": {"image_size": 192}}), 192)
        self.assertEqual(checkpoint_image_size({}), 256)


if __name__ == "__main__":
    unittest.main()
