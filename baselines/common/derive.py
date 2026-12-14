"""Derive lower LOD targets/predictions from an LOD2 roof-structure graph.

Official protocol: methods submit LOD2 only. LOD0.5 / LOD0 / LOD1 scores are
computed from the same graph with frozen rules:

- LOD0.5: drop node z
- LOD0: convex hull of node (x, y) as a single footprint ring
- LOD1: same footprint + median node z as ``roof_height``

Cascade evaluation should score these derived predictions against GT derived
from the ground-truth LOD2 graph with the **same** rules (not outline-based
LOD0/LOD1), so a perfect LOD2 yields perfect derived scores.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from baselines.common.targets import close_ring_xy


def _nodes_xyz(nodes: Sequence[Sequence[float]]) -> np.ndarray:
    if nodes is None:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(list(nodes), dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"nodes must be (N, 2+) array-like, got shape {arr.shape}")
    if arr.shape[1] == 2:
        z = np.zeros((arr.shape[0], 1), dtype=np.float64)
        arr = np.hstack([arr, z])
    return arr[:, :3]


def _edges_list(edges: Sequence[Sequence[int]] | None) -> list[list[int]]:
    if edges is None:
        return []
    out: list[list[int]] = []
    for edge in edges:
        if len(edge) < 2:
            continue
        a, b = int(edge[0]), int(edge[1])
        if a != b:
            out.append([a, b])
    return out


def footprint_from_nodes_xy(nodes_xy: np.ndarray) -> list[np.ndarray]:
    """Convex-hull footprint ring(s) from plan-view nodes. Empty if < 3 points."""
    if len(nodes_xy) < 3:
        return []
    try:
        from shapely.geometry import MultiPoint
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "LOD2 derive-down footprint requires shapely. "
            "Install baselines/requirements.txt."
        ) from exc

    geom = MultiPoint([tuple(p) for p in nodes_xy]).convex_hull
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        coords = np.asarray(geom.exterior.coords, dtype=np.float32)
        return [close_ring_xy(coords)]
    # Degenerate hull (LineString / Point): no areal footprint
    return []


def derive_from_lod2(lod2: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return derived ``lod0``, ``lod0_5``, ``lod1`` payloads from an LOD2 dict."""
    nodes = _nodes_xyz(lod2.get("nodes_xyz") or lod2.get("nodes") or [])
    edges = _edges_list(lod2.get("edges"))
    nodes_xy = nodes[:, :2].astype(np.float32, copy=False)
    footprints = footprint_from_nodes_xy(nodes_xy)
    zs = nodes[:, 2]
    roof_height = float(np.median(zs)) if len(zs) else 0.0

    lod0_5 = {
        "nodes_xy": nodes_xy,
        "edges": np.asarray(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64),
    }
    lod0 = {
        "footprint_xy": footprints[0] if footprints else np.zeros((0, 2), dtype=np.float32),
        "footprints_xy": footprints,
        "holes_xy": [],
    }
    lod1 = {
        **lod0,
        "roof_height": roof_height,
    }
    return {"lod0": lod0, "lod0_5": lod0_5, "lod1": lod1}


def lod2_payload_from_structure(structure: dict[str, Any]) -> dict[str, Any]:
    """LOD2 prediction/GT-shaped dict from a relative roof-structure record."""
    nodes = structure.get("nodes") or []
    nodes_xyz = []
    for p in nodes:
        if len(p) >= 3:
            nodes_xyz.append([float(p[0]), float(p[1]), float(p[2])])
        elif len(p) >= 2:
            nodes_xyz.append([float(p[0]), float(p[1]), 0.0])
    return {
        "nodes_xyz": nodes_xyz,
        "edges": _edges_list(structure.get("edges")),
    }
