"""Parity / determinism tests for the vectorized HEAT hard-negative miner.

Run with: ``PYTHONPATH=. python -m unittest tests.test_heat_hard_negative_miner -v``
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from baselines.lod2.heat_adapted.model import HeatAdaptedNet
from baselines.lod2.heat_adapted.train import (
    _connected_components,
    _hard_negative_pairs,
    _mine_negative_indices,
    edge_training_loss,
    run_epoch,
)

# --- per-pair reference implementation (verbatim from v3 / PR #5, commit 025cf11) ---

def reference_hard_negative_pairs(
    nodes: torch.Tensor,
    edges_idx: torch.Tensor,
    *,
    target_neg: int,
    hard_frac: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mine hard non-edges among GT corners + fill with random negatives.

    Hard candidates: same connected component, not a GT edge, preferring
    short / length-matched chords (diagonals / near-miss ridges).

    Returns ``(na, nb, is_hard)`` where ``is_hard`` marks the hard subset
    (v3: lower hard_frac than v2 to avoid under-connected graphs).
    """
    n = int(nodes.shape[0])
    empty = nodes.new_zeros((0, 2))
    empty_flag = nodes.new_zeros((0,), dtype=torch.bool)
    if n < 2 or target_neg <= 0:
        return empty, empty, empty_flag

    gt_set: set[frozenset[int]] = set()
    edge_list: list[tuple[int, int]] = []
    pos_lengths: list[float] = []
    if edges_idx.numel():
        for a, b in edges_idx.tolist():
            ia, ib = int(a), int(b)
            gt_set.add(frozenset((ia, ib)))
            edge_list.append((ia, ib))
            pos_lengths.append(float(torch.linalg.norm(nodes[ia] - nodes[ib]).item()))

    comps = _connected_components(n, edge_list)
    median_len = float(np.median(pos_lengths)) if pos_lengths else 32.0

    # Score all non-edge pairs (cap for dense tiles).
    candidates: list[tuple[float, int, int]] = []
    max_pairs = min(n * (n - 1) // 2, 8000)
    # Prefer sampling neighborhood by distance for dense n
    if n * (n - 1) // 2 <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = np.random.default_rng()
        pairs = []
        seen: set[frozenset[int]] = set()
        for _ in range(max_pairs):
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i == j:
                continue
            key = frozenset((i, j))
            if key in seen or key in gt_set:
                continue
            seen.add(key)
            pairs.append((min(i, j), max(i, j)))

    for i, j in pairs:
        key = frozenset((i, j))
        if key in gt_set:
            continue
        d = float(torch.linalg.norm(nodes[i] - nodes[j]).item())
        # Prefer same-component short chords and length-matched non-edges
        same = 1.0 if comps[i] == comps[j] else 0.0
        length_match = math.exp(-abs(d - median_len) / max(median_len, 1.0))
        short_bonus = math.exp(-d / max(median_len * 1.5, 1.0))
        score = 2.0 * same * short_bonus + length_match + 0.15 * same
        candidates.append((score, i, j))

    candidates.sort(reverse=True)
    n_hard = min(int(round(target_neg * hard_frac)), len(candidates))
    chosen: list[tuple[int, int]] = [(i, j) for _, i, j in candidates[:n_hard]]
    hard_flags = [True] * len(chosen)
    chosen_set = {frozenset(p) for p in chosen}

    # Random fill
    tries = 0
    while len(chosen) < target_neg and tries < target_neg * 40:
        tries += 1
        i = int(torch.randint(0, n, (1,)).item())
        j = int(torch.randint(0, n, (1,)).item())
        if i == j:
            continue
        key = frozenset((i, j))
        if key in gt_set or key in chosen_set:
            continue
        chosen_set.add(key)
        chosen.append((i, j))
        hard_flags.append(False)

    if not chosen:
        return empty, empty, empty_flag
    na = torch.stack([nodes[i] for i, _ in chosen])
    nb = torch.stack([nodes[j] for _, j in chosen])
    is_hard = torch.tensor(hard_flags, device=nodes.device, dtype=torch.bool)
    return na, nb, is_hard


def reference_edge_loss(model, feat, sample, device, *, pos_edge_weight, hard_neg_frac, hard_neg_weight, neg_ratio):
    nodes = sample["nodes_xy"].to(device)
    edge_a = sample["edge_a"].to(device)
    edge_b = sample["edge_b"].to(device)
    pos_term = None
    if edge_a.shape[0] > 0:
        pos_logits = model.edge_logits(feat, edge_a, edge_b)
        pos_term = torch.nn.functional.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
    target_neg = max(int(round(edge_a.shape[0] * float(neg_ratio))), 8)
    na, nb, is_hard = reference_hard_negative_pairs(
        nodes, sample["edges"].to(device), target_neg=target_neg, hard_frac=hard_neg_frac
    )
    neg_logits = model.edge_logits(feat, na, nb)
    per = torch.nn.functional.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits), reduction="none")
    weights = torch.where(is_hard, torch.full_like(per, float(hard_neg_weight)), torch.ones_like(per))
    neg_term = (per * weights).sum() / weights.sum().clamp_min(1.0)
    pw = float(pos_edge_weight)
    return (pw * pos_term + neg_term) / (pw + 1.0)


def make_graph(n: int, seed: int, extent: float = 256.0):
    g = torch.Generator().manual_seed(seed)
    nodes = torch.rand((n, 2), generator=g) * extent
    # ring edges + a few chords, grouped into several components
    edges = []
    comp = 8
    for c0 in range(0, n, comp):
        idx = list(range(c0, min(c0 + comp, n)))
        for k in range(len(idx)):
            if len(idx) > 2:
                edges.append((idx[k], idx[(k + 1) % len(idx)]))
        if len(idx) > 5:
            edges.append((idx[0], idx[3]))
    return nodes, torch.tensor(edges, dtype=torch.long)


def make_sample(n: int, seed: int, size: int = 64):
    nodes, edges = make_graph(n, seed, extent=float(size))
    g = torch.Generator().manual_seed(seed + 1)
    return {
        "image": torch.rand((3, size, size), generator=g),
        "heatmaps": torch.rand((2, size, size), generator=g).pow(8),
        "nodes_xy": nodes,
        "edges": edges,
        "edge_a": nodes[edges[:, 0]],
        "edge_b": nodes[edges[:, 1]],
    }


def pair_keys(ia, ib, n):
    return (torch.minimum(ia, ib) * n + torch.maximum(ia, ib)).tolist()


def coords_to_index(nodes, na):
    d = torch.cdist(na.double(), nodes.double())
    return d.argmin(dim=1)


class MinerParityTests(unittest.TestCase):
    def test_hard_selection_matches_reference_small_tile(self):
        for seed in range(5):
            nodes, edges = make_graph(48, seed)
            ref_a, ref_b, ref_hard = reference_hard_negative_pairs(nodes, edges, target_neg=90, hard_frac=1.0)
            ia, ib, is_hard = _mine_negative_indices(nodes, edges, target_neg=90, hard_frac=1.0)
            self.assertTrue(torch.equal(nodes[ia], ref_a))
            self.assertTrue(torch.equal(nodes[ib], ref_b))
            self.assertTrue(torch.equal(is_hard, ref_hard))

    def test_hard_prefix_counts_and_ratio_match_reference(self):
        nodes, edges = make_graph(64, 7)
        target, frac = 80, 0.4
        ref_a, ref_b, ref_hard = reference_hard_negative_pairs(nodes, edges, target_neg=target, hard_frac=frac)
        ia, ib, is_hard = _mine_negative_indices(nodes, edges, target_neg=target, hard_frac=frac)
        n_hard = int(round(target * frac))
        self.assertEqual(int(ref_hard.sum()), n_hard)
        self.assertEqual(int(is_hard.sum()), n_hard)
        self.assertEqual(ia.numel(), ref_a.shape[0])
        self.assertTrue(torch.equal(nodes[ia[:n_hard]], ref_a[:n_hard]))
        self.assertTrue(torch.equal(nodes[ib[:n_hard]], ref_b[:n_hard]))

    def test_dense_tile_structural_invariants(self):
        # n=200 -> 19900 pairs > 8000 cap -> sampled-candidate branch
        nodes, edges = make_graph(200, 3)
        n = nodes.shape[0]
        target, frac = 120, 0.4
        gt = set(pair_keys(edges[:, 0], edges[:, 1], n))
        for seed in range(3):
            gen = torch.Generator().manual_seed(seed)
            ia, ib, is_hard = _mine_negative_indices(nodes, edges, target_neg=target, hard_frac=frac, generator=gen)
            keys = pair_keys(ia, ib, n)
            self.assertEqual(len(keys), target)
            self.assertEqual(len(set(keys)), target, "duplicate unordered pair")
            self.assertFalse(set(keys) & gt, "GT edge returned as negative")
            self.assertTrue(bool((ia != ib).all()))
            self.assertEqual(int(is_hard.sum()), int(round(target * frac)))
            self.assertTrue(bool(is_hard[: int(is_hard.sum())].all()))

    def test_hard_pairs_are_short_same_component_chords(self):
        nodes, edges = make_graph(60, 11)
        comps = torch.tensor(_connected_components(60, edges.tolist()))
        ia, ib, is_hard = _mine_negative_indices(nodes, edges, target_neg=100, hard_frac=0.4)
        hard = is_hard.nonzero().squeeze(1)
        easy = (~is_hard).nonzero().squeeze(1)
        same_hard = (comps[ia[hard]] == comps[ib[hard]]).float().mean()
        same_easy = (comps[ia[easy]] == comps[ib[easy]]).float().mean()
        self.assertGreater(float(same_hard), float(same_easy))
        len_hard = torch.linalg.norm(nodes[ia[hard]] - nodes[ib[hard]], dim=1).mean()
        len_easy = torch.linalg.norm(nodes[ia[easy]] - nodes[ib[easy]], dim=1).mean()
        self.assertLess(float(len_hard), float(len_easy))

    def test_degenerate_inputs(self):
        nodes = torch.rand((1, 2))
        ia, ib, h = _mine_negative_indices(nodes, torch.zeros((0, 2), dtype=torch.long), target_neg=8)
        self.assertEqual(ia.numel(), 0)
        nodes = torch.rand((3, 2))
        full = torch.tensor([[0, 1], [1, 2], [0, 2]])
        ia, ib, h = _mine_negative_indices(nodes, full, target_neg=8)  # no negatives exist
        self.assertEqual(ia.numel(), 0)
        ia, ib, h = _mine_negative_indices(nodes, torch.zeros((0, 2), dtype=torch.long), target_neg=8)
        self.assertEqual(ia.numel(), 3)  # only 3 unordered pairs exist

    def test_wrapper_matches_index_api(self):
        nodes, edges = make_graph(40, 2)
        g1 = torch.Generator().manual_seed(5)
        g2 = torch.Generator().manual_seed(5)
        na, nb, h = _hard_negative_pairs(nodes, edges, target_neg=50, hard_frac=0.4, generator=g1)
        ia, ib, h2 = _mine_negative_indices(nodes, edges, target_neg=50, hard_frac=0.4, generator=g2)
        self.assertTrue(torch.equal(na, nodes[ia]))
        self.assertTrue(torch.equal(nb, nodes[ib]))
        self.assertTrue(torch.equal(h, h2))

    def test_seeded_generator_is_reproducible_and_seed_sensitive(self):
        nodes, edges = make_graph(200, 4)
        def run(seed):
            ia, ib, _ = _mine_negative_indices(
                nodes, edges, target_neg=100, hard_frac=0.4, generator=torch.Generator().manual_seed(seed)
            )
            return ia, ib
        a1, b1 = run(1)
        a2, b2 = run(1)
        a3, b3 = run(2)
        self.assertTrue(torch.equal(a1, a2) and torch.equal(b1, b2))
        self.assertFalse(torch.equal(a1, a3) and torch.equal(b1, b3))


class EdgeLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = HeatAdaptedNet(image_size=64)
        self.model.eval()

    def _feat(self, sample):
        with torch.no_grad():
            return self.model(sample["image"].unsqueeze(0))["feat"]

    def test_edge_loss_equivalent_to_reference_when_negatives_deterministic(self):
        kw = dict(pos_edge_weight=1.75, hard_neg_frac=1.0, hard_neg_weight=1.15, neg_ratio=3.0)
        for seed in range(4):
            sample = make_sample(40, seed)
            feat = self._feat(sample)
            with torch.no_grad():
                new = edge_training_loss(self.model, feat, sample, "cpu", **kw)
                ref = reference_edge_loss(self.model, feat, sample, "cpu", **kw)
            self.assertAlmostEqual(float(new), float(ref), places=6)

    def test_edge_loss_mixed_negatives_close_to_reference(self):
        # random-fill part differs by RNG stream; the loss must still be in the same range.
        kw = dict(pos_edge_weight=1.75, hard_neg_frac=0.4, hard_neg_weight=1.15, neg_ratio=3.0)
        sample = make_sample(64, 9)
        feat = self._feat(sample)
        with torch.no_grad():
            ref = np.mean([float(reference_edge_loss(self.model, feat, sample, "cpu", **kw)) for _ in range(30)])
            new = np.mean(
                [
                    float(edge_training_loss(self.model, feat, sample, "cpu", generator=torch.Generator().manual_seed(s), **kw))
                    for s in range(30)
                ]
            )
        self.assertLess(abs(new - ref), 0.05 * ref)

    def test_validation_pass_is_deterministic(self):
        loader = [[make_sample(n, s)] for s, n in enumerate((24, 40, 70, 130))]
        kw = dict(
            interior_weight=1.25,
            boundary_weight=0.25,
            edge_loss_weight=1.0,
            log_every=0,
            density_reweight=False,
        )
        v1 = run_epoch(self.model, loader, None, "cpu", train=False, neg_seed=777, **kw)["loss"]
        v2 = run_epoch(self.model, loader, None, "cpu", train=False, neg_seed=777, **kw)["loss"]
        v3 = run_epoch(self.model, loader, None, "cpu", train=False, neg_seed=778, **kw)["loss"]
        unseeded = {run_epoch(self.model, loader, None, "cpu", train=False, **kw)["loss"] for _ in range(3)}
        self.assertEqual(v1, v2)
        self.assertNotEqual(v1, v3)
        self.assertGreater(len(unseeded), 1, "unseeded val should jitter (sanity check of the old behaviour)")

    def test_train_generator_reproducible(self):
        loader = [[make_sample(n, s)] for s, n in enumerate((24, 40, 70))]
        kw = dict(interior_weight=1.25, boundary_weight=0.25, edge_loss_weight=1.0, log_every=0, density_reweight=False)

        def run(seed):
            torch.manual_seed(0)
            model = HeatAdaptedNet(image_size=64)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            return run_epoch(model, loader, opt, "cpu", train=True, neg_generator=torch.Generator().manual_seed(seed), **kw)["loss"]

        self.assertEqual(run(3), run(3))
        self.assertNotEqual(run(3), run(4))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_matches_cpu(self):
        kw = dict(pos_edge_weight=1.75, hard_neg_frac=1.0, hard_neg_weight=1.15, neg_ratio=3.0)
        sample = make_sample(50, 1)
        feat = self._feat(sample)
        with torch.no_grad():
            cpu = edge_training_loss(self.model, feat, sample, "cpu", **kw)
            m = HeatAdaptedNet(image_size=64).cuda()
            m.load_state_dict(self.model.state_dict())
            m.eval()
            cuda = edge_training_loss(m, feat.cuda(), sample, "cuda", **kw)
        self.assertAlmostEqual(float(cpu), float(cuda), places=4)


if __name__ == "__main__":
    unittest.main()
