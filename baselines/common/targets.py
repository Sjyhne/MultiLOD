"""Ground-truth target extraction for MultiLOD LOD tasks.

Targets are read from the relative roof products used by the frozen splits
(``relative_roof_outline.json``, ``relative_roof_structure.json``).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

# Coordinate equality in map CRS (meters). Do not use ``np.allclose`` on large
# absolute easting/northing values — rtol would swallow multi-metre gaps.
_COORD_TOL_M = 0.05


def _ring_xy(ring: list[list[float]]) -> np.ndarray:
    """Convert a coordinate ring to ``(N, 2)`` float32."""
    if not ring:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([[float(p[0]), float(p[1])] for p in ring], dtype=np.float32)


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _nearest_node_index(point: np.ndarray, nodes_xy: np.ndarray) -> int:
    return int(np.argmin(np.hypot(nodes_xy[:, 0] - point[0], nodes_xy[:, 1] - point[1])))


def _structure_adjacency(edges: list[Any], n_nodes: int) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(n_nodes)]
    for edge in edges or []:
        if len(edge) < 2:
            continue
        i, j = int(edge[0]), int(edge[1])
        if 0 <= i < n_nodes and 0 <= j < n_nodes:
            adjacency[i].append(j)
            adjacency[j].append(i)
    return adjacency


def _shortest_path_indices(adjacency: list[list[int]], start: int, end: int) -> list[int] | None:
    if start == end:
        return [start]
    seen = {start}
    queue: deque[tuple[int, list[int]]] = deque([(start, [start])])
    while queue:
        node, path = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor in seen:
                continue
            next_path = path + [neighbor]
            if neighbor == end:
                return next_path
            seen.add(neighbor)
            queue.append((neighbor, next_path))
    return None


def _is_suspicious_footprint_gap(open_xy: np.ndarray) -> bool:
    if len(open_xy) < 3:
        return False
    gap = _dist2d(open_xy[0], open_xy[-1])
    seg_lens = [_dist2d(open_xy[i], open_xy[i + 1]) for i in range(len(open_xy) - 1)]
    median_seg = float(sorted(seg_lens)[len(seg_lens) // 2])
    return gap > max(median_seg * 5.0, 1.0)


def heal_open_ring_from_structure(
    open_xy: np.ndarray,
    structure: dict[str, Any],
    *,
    coord_tol_m: float = _COORD_TOL_M,
) -> np.ndarray:
    """Bridge a large outline gap by walking the roof-structure graph.

    Outline ``exterior`` rings are sometimes missing one or more perimeter
    edges even though the same vertices exist in ``relative_roof_structure``.
    When the last→first chord is suspiciously long, append structure nodes
    along the shortest graph path from the last outline vertex back to the
    first before closing the ring.
    """
    if not _is_suspicious_footprint_gap(open_xy):
        return open_xy

    nodes_xy = _ring_xy(structure.get("nodes") or [])
    if len(nodes_xy) == 0:
        return open_xy

    adjacency = _structure_adjacency(structure.get("edges"), len(nodes_xy))
    start_idx = _nearest_node_index(open_xy[0], nodes_xy)
    end_idx = _nearest_node_index(open_xy[-1], nodes_xy)
    path = _shortest_path_indices(adjacency, end_idx, start_idx)
    if path is None or len(path) < 2:
        return open_xy

    bridge: list[np.ndarray] = []
    for node_idx in path[1:]:
        point = nodes_xy[node_idx]
        if bridge and _dist2d(point, bridge[-1]) <= coord_tol_m:
            continue
        if _dist2d(point, open_xy[-1]) <= coord_tol_m:
            continue
        bridge.append(point)

    if not bridge:
        return open_xy
    return np.vstack([open_xy, np.asarray(bridge, dtype=np.float32)])


def close_ring_xy(ring: np.ndarray, tol_m: float = _COORD_TOL_M) -> np.ndarray:
    """Close an open footprint ring by adding the last→first edge.

    Outline products store exterior/hole rings without repeating the first
    vertex. For LOD0/LOD1 polygons we treat them as implicitly closed.
    """
    if len(ring) < 3:
        return ring
    gap = _dist2d(ring[0], ring[-1])
    if gap <= tol_m:
        return ring
    return np.vstack([ring, ring[0:1]]).astype(np.float32, copy=False)


def prepare_footprint_xy(
    outline: dict[str, Any],
    structure: dict[str, Any],
) -> np.ndarray:
    """Return a closed footprint ring, healing large gaps from structure."""
    footprint = outline.get("exterior_2d") or outline.get("exterior") or []
    open_xy = _ring_xy(footprint)
    healed = heal_open_ring_from_structure(open_xy, structure)
    return close_ring_xy(healed)


def _ring_xyz(ring: list[list[float]]) -> np.ndarray:
    """Convert a coordinate ring to ``(N, 3)`` float32."""
    if not ring:
        return np.zeros((0, 3), dtype=np.float32)
    out = []
    for p in ring:
        z = float(p[3]) if len(p) >= 4 else float(p[2]) if len(p) >= 3 else 0.0
        out.append([float(p[0]), float(p[1]), z])
    return np.asarray(out, dtype=np.float32)


def _normalize_edges(edges: list[Any]) -> np.ndarray:
    pairs: list[list[int]] = []
    for edge in edges or []:
        if len(edge) >= 2:
            pairs.append([int(edge[0]), int(edge[1])])
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def extract_lod0_target(outline: dict[str, Any], structure: dict[str, Any]) -> dict[str, Any]:
    """LOD0: 2D footprint without height."""
    holes = outline.get("holes") or []
    return {
        "footprint_xy": prepare_footprint_xy(outline, structure),
        "holes_xy": [close_ring_xy(_ring_xy(hole)) for hole in holes if hole],
    }


def extract_lod0_5_target(outline: dict[str, Any], structure: dict[str, Any]) -> dict[str, Any]:
    """LOD0.5: 2D roof-structure graph without height.

    The outline footprint and roof planes are already encoded in the structure
    graph, so only ``relative_roof_structure.json`` is used as the target.
    """
    del outline
    nodes = structure.get("nodes") or []
    return {
        "nodes_xy": _ring_xy(nodes),
        "edges": _normalize_edges(structure.get("edges")),
    }


def _lod1_roof_height(outline: dict[str, Any]) -> float:
    """Single roof height above local ground for a prismatic LOD1 block.

    Relative roof files store structure node ``z`` as elevation minus a per-building
    ground reference, so mean node ``z`` is not a physical height. The outline
    ``height`` field is the mean ``roof_z - ground_z`` over the footprint exterior.
    """
    height = outline.get("height")
    if height is not None:
        return float(height)
    deltas: list[float] = []
    for point in outline.get("exterior") or []:
        if len(point) >= 4:
            deltas.append(float(point[3]) - float(point[2]))
        elif len(point) >= 3:
            deltas.append(float(point[2]))
    if not deltas:
        raise ValueError("LOD1 target requires outline height or exterior z values")
    return float(np.mean(deltas))


def extract_lod1_target(outline: dict[str, Any], structure: dict[str, Any]) -> dict[str, Any]:
    """LOD1: 2D footprint plus one roof height above local ground."""
    holes = outline.get("holes") or []
    return {
        "footprint_xy": prepare_footprint_xy(outline, structure),
        "holes_xy": [close_ring_xy(_ring_xy(hole)) for hole in holes if hole],
        "roof_height": _lod1_roof_height(outline),
    }


def extract_lod2_target(outline: dict[str, Any], structure: dict[str, Any]) -> dict[str, Any]:
    """LOD2: 3D roof-structure graph with per-node height.

    Roof-plane geometry lives in the structure graph; the outline is not a
    separate target at this LOD.
    """
    del outline
    return {
        "nodes_xyz": _ring_xyz(structure.get("nodes") or []),
        "edges": _normalize_edges(structure.get("edges")),
    }


TARGET_EXTRACTORS = {
    "lod0": extract_lod0_target,
    "lod0_5": extract_lod0_5_target,
    "lod1": extract_lod1_target,
    "lod2": extract_lod2_target,
}
