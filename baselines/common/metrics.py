"""Single source of truth for baseline metrics.

The core roof metric is **graph detection without depth**: given predicted and
ground-truth roof-structure graphs, did the model recover the right nodes
(junctions) and edges? Nodes are matched in 2D within a distance threshold;
edges are scored through that node matching. Depth (z) is ignored -- any z
component on the input points is dropped.

This single implementation is shared by:
- LOD0.5 (detailed roof geometry in 2D), and
- LOD2  (same graph; depth is evaluated separately, see ``node_z_error``).

Kept stdlib-only (math only) so ``eval.py`` can score predictions without the
ML dependencies in ``baselines/requirements.txt``. The graphs are per-building
and small, so pure Python is sufficient.
"""

from __future__ import annotations

import math

# HEAT outdoor default (woodfrog/heat metrics/get_metric.py). Use when
# ``coord_space`` is ``"pixel"``; see baselines/common/projection.py.
DEFAULT_NODE_DIST_THRESH_PX = 8.0


def _xy(point) -> tuple[float, float]:
    """Take the (x, y) of a point, dropping any z."""
    return float(point[0]), float(point[1])


def _include_edge(edge, edge_filter: str) -> bool:
    if edge_filter == "all":
        return True
    if edge_filter != "real":
        raise ValueError(f"Unknown edge_filter: {edge_filter}")
    if len(edge) < 3 or not isinstance(edge[2], dict):
        return True
    attributes = edge[2]
    segment_kind = attributes.get("segment_kind")
    component_type = attributes.get("component_type")
    if segment_kind == "artificial":
        return False
    if isinstance(component_type, str) and component_type.startswith("artificial"):
        return False
    return True


def _normalize_edges(edges, edge_filter: str = "real") -> set[frozenset]:
    """Edges as undirected ``frozenset({i, j})`` values; ignore attributes.

    Dataset edges are stored as ``[source_index, target_index, attributes]``.
    Predicted edges may use the shorter ``[source_index, target_index]`` form.
    By default, synthetic closure/support edges are filtered out because the
    image-space LOD0.5 benchmark asks whether visible/source roof edges were
    detected. Use ``edge_filter="all"`` when closed-face topology is the target.
    """
    out: set[frozenset] = set()
    for edge in edges:
        if len(edge) < 2:
            continue
        if not _include_edge(edge, edge_filter):
            continue
        a, b = edge[0], edge[1]
        if int(a) != int(b):
            out.add(frozenset((int(a), int(b))))
    return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision/recall/F1 with the no-positives conventions made explicit."""
    precision = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
    recall = 1.0 if (tp + fn) == 0 else tp / (tp + fn)
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def match_nodes(pred_nodes, gt_nodes, dist_thresh: float):
    """Greedy one-to-one node matching in 2D under ``dist_thresh``.

    Returns ``(matches, dists)`` where ``matches`` is a list of
    ``(pred_index, gt_index)`` pairs (closest-first, each node used once) and
    ``dists`` the corresponding match distances.
    """
    pred = [_xy(p) for p in pred_nodes]
    gt = [_xy(p) for p in gt_nodes]
    if not pred or not gt:
        return [], []

    candidates: list[tuple[float, int, int]] = []
    for i, (px, py) in enumerate(pred):
        for j, (gx, gy) in enumerate(gt):
            d = math.hypot(px - gx, py - gy)
            if d <= dist_thresh:
                candidates.append((d, i, j))
    candidates.sort(key=lambda t: t[0])

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matches: list[tuple[int, int]] = []
    dists: list[float] = []
    for d, i, j in candidates:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
        matches.append((i, j))
        dists.append(d)
    return matches, dists


def node_detection(pred_nodes, gt_nodes, dist_thresh: float) -> dict:
    """Node-detection precision/recall/F1 (plus mean matched distance)."""
    matches, dists = match_nodes(pred_nodes, gt_nodes, dist_thresh)
    tp = len(matches)
    fp = len(list(pred_nodes)) - tp
    fn = len(list(gt_nodes)) - tp
    result = _prf(tp, fp, fn)
    result["mean_match_dist"] = (sum(dists) / len(dists)) if dists else 0.0
    return result


def edge_detection(pred_edges, gt_edges, matches, edge_filter: str = "real") -> dict:
    """Edge-detection precision/recall/F1, scored through the node matching.

    A predicted edge is correct only if both endpoints matched ground-truth
    nodes and the resulting ground-truth pair is a real ground-truth edge.
    """
    pred_to_gt = {p: g for p, g in matches}
    gt_edge_set = _normalize_edges(gt_edges, edge_filter=edge_filter)
    pred_edge_set = _normalize_edges(pred_edges, edge_filter=edge_filter)

    tp_gt_edges: set[frozenset] = set()
    fp = 0
    for edge in pred_edge_set:
        a, b = tuple(edge)
        if a in pred_to_gt and b in pred_to_gt:
            mapped = frozenset((pred_to_gt[a], pred_to_gt[b]))
            if mapped in gt_edge_set:
                tp_gt_edges.add(mapped)
                continue
        fp += 1

    tp = len(tp_gt_edges)
    fn = len(gt_edge_set) - tp
    return _prf(tp, fp, fn)


def roof_graph_metrics(
    pred_nodes,
    pred_edges,
    gt_nodes,
    gt_edges,
    dist_thresh: float = DEFAULT_NODE_DIST_THRESH_PX,
    edge_filter: str = "real",
) -> dict:
    """Combined node + edge detection for one building (depth ignored).

    ``dist_thresh`` is in the units of the evaluation space. Image baselines use
    pixel coordinates on a fixed crop (default 8 px, HEAT outdoor). CRS-only
    baselines should pass an explicit meter threshold.
    """
    matches, _ = match_nodes(pred_nodes, gt_nodes, dist_thresh)
    nodes = node_detection(pred_nodes, gt_nodes, dist_thresh)
    edges = edge_detection(pred_edges, gt_edges, matches, edge_filter=edge_filter)
    return {
        "node_precision": nodes["precision"],
        "node_recall": nodes["recall"],
        "node_f1": nodes["f1"],
        "edge_precision": edges["precision"],
        "edge_recall": edges["recall"],
        "edge_f1": edges["f1"],
        "dist_thresh": dist_thresh,
        "edge_filter": edge_filter,
    }


def node_z_error(pred_nodes, gt_nodes, matches) -> dict:
    """LOD2-only: height (z) error over already-matched node pairs.

    Use the node matching from ``roof_graph_metrics``/``match_nodes`` so depth is
    scored only where the 2D graph was actually recovered. Nodes must carry a z
    component.
    """
    deltas = [
        float(pred_nodes[p][2]) - float(gt_nodes[g][2])
        for p, g in matches
        if len(pred_nodes[p]) > 2 and len(gt_nodes[g]) > 2
    ]
    if not deltas:
        return {"z_mae": 0.0, "z_rmse": 0.0, "n": 0}
    mae = sum(abs(d) for d in deltas) / len(deltas)
    rmse = math.sqrt(sum(d * d for d in deltas) / len(deltas))
    return {"z_mae": mae, "z_rmse": rmse, "n": len(deltas)}
