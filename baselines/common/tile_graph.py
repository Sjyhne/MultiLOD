"""Clip roof-structure graphs to uniform-ground tiles (training-style GT)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from baselines.common.projection import ImageView

NODE_INTERIOR = 0
NODE_BOUNDARY = 1


@dataclass
class TileGraph:
    """All structure graphs visible in one tile, in network pixel coordinates."""

    nodes_xy: np.ndarray  # (N, 2) float32
    edges: np.ndarray  # (E, 2) int64
    node_kind: np.ndarray  # (N,) int8 — interior vs boundary
    building_ids: list[str]  # one entry per merged building component


def _inside(x: float, y: float, w: float, h: float, eps: float = 1e-5) -> bool:
    return -eps <= x <= w + eps and -eps <= y <= h + eps


def _on_boundary(x: float, y: float, w: float, h: float, eps: float = 1e-4) -> bool:
    if not _inside(x, y, w, h, eps=eps * 10):
        return False
    return abs(x) <= eps or abs(x - w) <= eps or abs(y) <= eps or abs(y - h) <= eps


def clip_segment_to_rect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    w: float,
    h: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang–Barsky clip of segment ``p0–p1`` to ``[0, w] × [0, h]``."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0

    def clip(p: float, q: float) -> bool:
        nonlocal t0, t1
        if abs(p) < 1e-12:
            return q >= 0
        r = q / p
        if p < 0:
            if r > t1:
                return False
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return False
            if r < t1:
                t1 = r
        return True

    if not clip(-dx, x0):
        return None
    if not clip(dx, w - x0):
        return None
    if not clip(-dy, y0):
        return None
    if not clip(dy, h - y0):
        return None

    return (
        (x0 + t0 * dx, y0 + t0 * dy),
        (x0 + t1 * dx, y0 + t1 * dy),
    )


def clip_graph_to_tile(
    nodes_xy: np.ndarray,
    edges: np.ndarray,
    *,
    width: float,
    height: float,
    merge_eps: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip a graph to a tile rectangle; add boundary nodes where edges exit."""
    if len(nodes_xy) == 0:
        empty_e = np.zeros((0, 2), dtype=np.int64)
        return (
            np.zeros((0, 2), dtype=np.float32),
            empty_e,
            np.zeros((0,), dtype=np.int8),
        )

    nodes_xy = np.asarray(nodes_xy, dtype=np.float32)
    edges = np.asarray(edges, dtype=np.int64)

    out_nodes: list[tuple[float, float]] = []
    out_kind: list[int] = []
    out_edges: list[tuple[int, int]] = []
    index: dict[tuple[int, int], int] = {}

    def _key(x: float, y: float) -> tuple[int, int]:
        return (int(round(x / merge_eps)), int(round(y / merge_eps)))

    def _add_node(x: float, y: float) -> int:
        kind = NODE_BOUNDARY if _on_boundary(x, y, width, height) else NODE_INTERIOR
        key = _key(x, y)
        if key in index:
            idx = index[key]
            if kind == NODE_BOUNDARY and out_kind[idx] == NODE_INTERIOR:
                out_kind[idx] = NODE_BOUNDARY
            return idx
        idx = len(out_nodes)
        index[key] = idx
        out_nodes.append((float(x), float(y)))
        out_kind.append(kind)
        return idx

    for i, j in edges:
        if i < 0 or j < 0 or i >= len(nodes_xy) or j >= len(nodes_xy) or i == j:
            continue
        p0 = (float(nodes_xy[i, 0]), float(nodes_xy[i, 1]))
        p1 = (float(nodes_xy[j, 0]), float(nodes_xy[j, 1]))
        clipped = clip_segment_to_rect(p0, p1, width, height)
        if clipped is None:
            continue
        a, b = clipped
        if math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6:
            if _inside(a[0], a[1], width, height):
                _add_node(a[0], a[1])
            continue
        ia = _add_node(a[0], a[1])
        ib = _add_node(b[0], b[1])
        if ia != ib:
            out_edges.append((ia, ib))

    # Keep interior nodes with no crossing edges (isolated junctions inside tile).
    for x, y in nodes_xy:
        if _inside(float(x), float(y), width, height) and not _on_boundary(
            float(x), float(y), width, height
        ):
            _add_node(float(x), float(y))

    if not out_nodes:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros((0,), dtype=np.int8),
        )

    return (
        np.asarray(out_nodes, dtype=np.float32),
        np.asarray(out_edges, dtype=np.int64),
        np.asarray(out_kind, dtype=np.int8),
    )


def _graph_intersects_tile(nodes_xy: np.ndarray, edges: np.ndarray, w: float, h: float) -> bool:
    for x, y in nodes_xy:
        if _inside(float(x), float(y), w, h):
            return True
    for i, j in edges:
        if i < 0 or j < 0 or i >= len(nodes_xy) or j >= len(nodes_xy):
            continue
        p0 = (float(nodes_xy[i, 0]), float(nodes_xy[i, 1]))
        p1 = (float(nodes_xy[j, 0]), float(nodes_xy[j, 1]))
        if clip_segment_to_rect(p0, p1, w, h) is not None:
            return True
    return False


def _building_may_intersect_tile(
    outline: dict[str, Any],
    structure: dict[str, Any],
    view: ImageView,
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> bool:
    """Fast centroid-in-tile test before full structure projection."""
    import sys

    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))

    from multilod_project import (  # noqa: E402
        aerial_project_point,
        as_xyz,
        primary_outline_rings,
    )

    margin = max(8.0, 0.15 * view.crop_side)
    left = view.crop_left - margin
    right = view.crop_left + view.crop_side + margin
    top = view.crop_top - margin
    bottom = view.crop_top + view.crop_side + margin

    def _in_tile(px: float, py: float) -> bool:
        return left <= px <= right and top <= py <= bottom

    for node in structure.get("nodes") or []:
        projected = aerial_project_point(
            as_xyz(node), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        if projected is not None and _in_tile(projected[0], projected[1]):
            return True

    rings, _ = primary_outline_rings(outline)
    for point in rings[0] if rings else []:
        projected = aerial_project_point(
            as_xyz(point), image_meta, settings, pixel_size_mm, ppa_x_mm, ppa_y_mm
        )
        if projected is not None and _in_tile(projected[0], projected[1]):
            return True
    return False


def _project_building_graph_to_view(
    structure: dict[str, Any],
    view: ImageView,
    image_meta: dict[str, float],
    settings: dict[str, Any],
    pixel_size_mm: float,
    ppa_x_mm: float,
    ppa_y_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    import sys

    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))

    from multilod_project import project_structure_aerial  # noqa: E402

    proj_nodes, proj_edges = project_structure_aerial(
        structure,
        image_meta,
        settings,
        pixel_size_mm,
        ppa_x_mm,
        ppa_y_mm,
    )
    if not proj_nodes:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.int64)
    nodes = np.asarray(
        [
            [(x - view.crop_left) * view.scale, (y - view.crop_top) * view.scale]
            for x, y in proj_nodes
        ],
        dtype=np.float32,
    )
    return nodes, np.asarray(proj_edges, dtype=np.int64)


def iter_building_graphs_in_view(
    city_dir: Path,
    view: ImageView,
    *,
    building_ids: list[str] | None = None,
    clip_to_tile: bool = True,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Return clipped structure graphs per building visible in ``view``."""
    import sys

    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))

    from multilod_project import (  # noqa: E402
        aerial_pixel_size_mm,
        load_json,
        principal_point_offsets_mm,
    )

    city_dir = Path(city_dir)
    settings = load_json(city_dir / "settings.json")
    image_meta = settings[view.image_id]
    pixel_size_mm = aerial_pixel_size_mm(city_dir, settings, None)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_dir, settings)

    structure_all = load_json(city_dir / "roof_structure.json")
    outline_all = load_json(city_dir / "roof_outline.json")
    if building_ids is None:
        building_ids = list(structure_all.keys())

    w = float(view.image_size)
    h = float(view.image_size)
    graphs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    for bid in building_ids:
        structure = structure_all.get(bid)
        outline = outline_all.get(bid)
        if not structure or not outline:
            continue
        if not _building_may_intersect_tile(
            outline,
            structure,
            view,
            image_meta,
            settings,
            pixel_size_mm,
            ppa_x_mm,
            ppa_y_mm,
        ):
            continue
        nodes, edges = _project_building_graph_to_view(
            structure,
            view,
            image_meta,
            settings,
            pixel_size_mm,
            ppa_x_mm,
            ppa_y_mm,
        )
        if clip_to_tile:
            if not _graph_intersects_tile(nodes, edges, w, h):
                continue
            nodes, edges, kinds = clip_graph_to_tile(nodes, edges, width=w, height=h)
        else:
            kinds = np.zeros((len(nodes),), dtype=np.int8)
        if len(nodes) == 0:
            continue
        graphs.append((bid, nodes, edges, kinds))
    return graphs


def collect_tile_graphs(
    city_dir: Path,
    view: ImageView,
    *,
    building_ids: list[str] | None = None,
) -> TileGraph:
    """Project and clip all structures visible in ``view`` (training-style GT)."""
    merged_nodes: list[np.ndarray] = []
    merged_edges: list[np.ndarray] = []
    merged_kind: list[np.ndarray] = []
    merged_buildings: list[str] = []

    for bid, nodes, edges, kinds in iter_building_graphs_in_view(
        city_dir, view, building_ids=building_ids, clip_to_tile=True
    ):
        merged_nodes.append(nodes)
        merged_edges.append(edges)
        merged_kind.append(kinds)
        merged_buildings.append(bid)

    if not merged_nodes:
        return TileGraph(
            nodes_xy=np.zeros((0, 2), dtype=np.float32),
            edges=np.zeros((0, 2), dtype=np.int64),
            node_kind=np.zeros((0,), dtype=np.int8),
            building_ids=[],
        )

    all_nodes: list[np.ndarray] = []
    all_edges: list[np.ndarray] = []
    all_kind: list[np.ndarray] = []
    offset = 0
    for nodes, edges, kind in zip(merged_nodes, merged_edges, merged_kind):
        all_nodes.append(nodes)
        if len(edges):
            all_edges.append(edges + offset)
        all_kind.append(kind)
        offset += len(nodes)

    return TileGraph(
        nodes_xy=np.vstack(all_nodes),
        edges=np.vstack(all_edges) if all_edges else np.zeros((0, 2), dtype=np.int64),
        node_kind=np.concatenate(all_kind),
        building_ids=merged_buildings,
    )


def _point_segment_distance(
    point: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
) -> float:
    seg = seg_end - seg_start
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq <= 1e-12:
        return float(np.hypot(*(point - seg_start)))
    t = float(np.clip(np.dot(point - seg_start, seg) / seg_len_sq, 0.0, 1.0))
    projection = seg_start + t * seg
    return float(np.hypot(*(point - projection)))


def _segment_segment_distance(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> float:
    return min(
        _point_segment_distance(a0, b0, b1),
        _point_segment_distance(a1, b0, b1),
        _point_segment_distance(b0, a0, a1),
        _point_segment_distance(b1, a0, a1),
    )


def _edge_components(edges: np.ndarray, n_nodes: int) -> list[list[int]]:
    parent = list(range(n_nodes))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i, j in edges:
        union(int(i), int(j))

    grouped: dict[int, list[int]] = {}
    for edge_idx, (i, _j) in enumerate(edges):
        root = find(int(i))
        grouped.setdefault(root, []).append(edge_idx)
    return list(grouped.values())


def drop_isolated_far_edges(
    nodes: np.ndarray,
    edges: np.ndarray,
    kinds: np.ndarray | None = None,
    *,
    min_sep_px: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Drop single-edge components that are far from all other structure edges."""
    if len(edges) == 0 or len(nodes) == 0:
        return nodes, edges, kinds

    components = _edge_components(edges, len(nodes))
    if len(components) <= 1 and len(components[0]) != 1:
        return nodes, edges, kinds

    keep_mask = np.ones((len(edges),), dtype=bool)
    for comp_idx, comp_edges in enumerate(components):
        if len(comp_edges) != 1:
            continue
        min_dist = float("inf")
        edge_i, edge_j = (int(edges[comp_edges[0]][0]), int(edges[comp_edges[0]][1]))
        a0, a1 = nodes[edge_i], nodes[edge_j]
        for other_idx, other_edges in enumerate(components):
            if other_idx == comp_idx:
                continue
            for other_edge in other_edges:
                b0 = nodes[int(edges[other_edge][0])]
                b1 = nodes[int(edges[other_edge][1])]
                min_dist = min(min_dist, _segment_segment_distance(a0, a1, b0, b1))
        if min_dist > min_sep_px:
            keep_mask[comp_edges[0]] = False

    kept_edges = edges[keep_mask]
    if len(kept_edges) == 0:
        empty_nodes = np.zeros((0, 2), dtype=nodes.dtype)
        empty_kinds = np.zeros((0,), dtype=kinds.dtype) if kinds is not None else None
        return empty_nodes, np.zeros((0, 2), dtype=np.int64), empty_kinds

    used = np.unique(kept_edges.reshape(-1))
    remap = {int(old): new for new, old in enumerate(used)}
    reindexed_nodes = nodes[used]
    reindexed_edges = np.asarray(
        [[remap[int(i)], remap[int(j)]] for i, j in kept_edges],
        dtype=np.int64,
    )
    reindexed_kinds = kinds[used] if kinds is not None else None
    return reindexed_nodes, reindexed_edges, reindexed_kinds
