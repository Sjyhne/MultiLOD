"""Building-centered tiles with clipped 2-class roof graphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from baselines.common.data import iter_split_buildings, load_roof_structure
from baselines.common.derive import lod2_payload_from_structure
from baselines.common.projection import DEFAULT_IMAGE_SIZE, build_image_view
from baselines.common.tile_graph import NODE_BOUNDARY, NODE_INTERIOR, clip_graph_to_tile
from baselines.lod2.heat_adapted.geometry import clip_structure_to_view, render_corner_heatmaps


def _truncate_sample(
    image: np.ndarray,
    nodes_xy: np.ndarray,
    edges: np.ndarray,
    *,
    image_size: int,
    rng: np.random.Generator,
    min_keep: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Building-aware truncation so the roof exits the frame (boundary nodes).

    Default centered crops almost never clip. We cut through the node bbox on a
    random side so edges cross the tile boundary and ``clip_graph_to_tile``
    inserts ``NODE_BOUNDARY`` junctions.
    """
    if len(nodes_xy) >= 2:
        minx, miny = nodes_xy.min(axis=0)
        maxx, maxy = nodes_xy.max(axis=0)
        # Expand slightly so we start from a padded building window
        pad = 0.05 * image_size
        minx, miny = max(0.0, minx - pad), max(0.0, miny - pad)
        maxx, maxy = min(float(image_size), maxx + pad), min(float(image_size), maxy + pad)
        side = int(rng.integers(0, 4))  # 0=left cut, 1=right, 2=top, 3=bottom
        cut = float(rng.uniform(0.25, 0.55))  # fraction of building extent removed
        x0, y0, x1, y1 = 0.0, 0.0, float(image_size), float(image_size)
        if side == 0:  # keep right part of building
            x0 = minx + cut * (maxx - minx)
        elif side == 1:  # keep left
            x1 = maxx - cut * (maxx - minx)
        elif side == 2:  # keep bottom
            y0 = miny + cut * (maxy - miny)
        else:  # keep top
            y1 = maxy - cut * (maxy - miny)
        # Also clamp to image
        x0 = float(np.clip(x0, 0, image_size - 2))
        y0 = float(np.clip(y0, 0, image_size - 2))
        x1 = float(np.clip(x1, x0 + 2, image_size))
        y1 = float(np.clip(y1, y0 + 2, image_size))
    else:
        # Fallback: side crop of the image
        cut = float(rng.uniform(0.15, 0.35))
        x0, y0, x1, y1 = 0.0, 0.0, float(image_size), float(image_size)
        side = int(rng.integers(0, 4))
        if side == 0:
            x0 = cut * image_size
        elif side == 1:
            x1 = (1.0 - cut) * image_size
        elif side == 2:
            y0 = cut * image_size
        else:
            y1 = (1.0 - cut) * image_size

    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    x0 = min(max(x0, 0), image_size - 2)
    y0 = min(max(y0, 0), image_size - 2)
    x1 = max(x1, x0 + 2)
    y1 = max(y1, y0 + 2)

    crop = image[:, y0:y1, x0:x1]
    # resize back to image_size with nearest for labels via coord remap
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow required") from exc

    chw = np.transpose(crop, (1, 2, 0))  # HWC
    pil = Image.fromarray((chw * 255.0).astype(np.uint8))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    pil = pil.resize((image_size, image_size), resampling)
    image_out = np.ascontiguousarray(np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0)

    w = float(x1 - x0)
    h = float(y1 - y0)
    if len(nodes_xy) == 0:
        empty_e = np.zeros((0, 2), dtype=np.int64)
        empty_k = np.zeros((0,), dtype=np.int8)
        return image_out, np.zeros((0, 2), dtype=np.float32), empty_e, empty_k

    # map into crop then scale to image_size
    mapped = nodes_xy.copy()
    mapped[:, 0] = (mapped[:, 0] - x0) * (image_size / w)
    mapped[:, 1] = (mapped[:, 1] - y0) * (image_size / h)
    nodes_c, edges_c, kinds = clip_graph_to_tile(
        mapped.astype(np.float32),
        edges.astype(np.int64),
        width=float(image_size),
        height=float(image_size),
    )
    return image_out, nodes_c, edges_c, kinds


class HeatAdaptedDataset(Dataset):
    """One sample = aerial crop + dual junction heatmaps + edge list + kinds."""

    def __init__(
        self,
        split: str,
        *,
        image_size: int = DEFAULT_IMAGE_SIZE,
        sigma: float = 2.0,
        limit: int | None = None,
        relative: bool = True,
        truncate_prob: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.split = split
        self.image_size = image_size
        self.sigma = sigma
        self.relative = relative
        self.truncate_prob = float(truncate_prob)
        self.seed = int(seed)
        self.records: list[tuple[str, str, Path]] = []
        for city, bid, city_dir in iter_split_buildings(split):
            self.records.append((city, bid, city_dir))
            if limit is not None and len(self.records) >= limit:
                break
        self._structure_cache: dict[Path, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _structure(self, city_dir: Path) -> dict[str, Any]:
        if city_dir not in self._structure_cache:
            self._structure_cache[city_dir] = load_roof_structure(city_dir, relative=self.relative)
        return self._structure_cache[city_dir]

    def __getitem__(self, index: int) -> dict[str, Any]:
        city, building_id, city_dir = self.records[index]
        structure = self._structure(city_dir)[building_id]
        lod2 = lod2_payload_from_structure(structure)
        nodes_xyz = np.asarray(lod2["nodes_xyz"], dtype=np.float64)
        edges = np.asarray(lod2["edges"], dtype=np.int64) if lod2["edges"] else np.zeros((0, 2), dtype=np.int64)

        view = build_image_view(city_dir, building_id, image_size=self.image_size)
        ground = float(structure.get("ground_reference_z", 0.0))
        nodes_abs = nodes_xyz.copy()
        if len(nodes_abs):
            nodes_abs[:, 2] = nodes_abs[:, 2] + ground

        pix_nodes, pix_edges, kinds = clip_structure_to_view(nodes_abs, edges, view, city_dir)
        image = np.ascontiguousarray(view.image.transpose(2, 0, 1)).astype(np.float32) / 255.0

        rng = np.random.default_rng(self.seed + index * 10007)
        if self.truncate_prob > 0 and rng.random() < self.truncate_prob:
            image, pix_nodes, pix_edges, kinds = _truncate_sample(
                image, pix_nodes, pix_edges, image_size=self.image_size, rng=rng
            )

        heat = render_corner_heatmaps(pix_nodes, kinds, self.image_size, sigma=self.sigma)

        edge_a = []
        edge_b = []
        for a, b in pix_edges:
            edge_a.append(pix_nodes[int(a)])
            edge_b.append(pix_nodes[int(b)])

        return {
            "city": city,
            "building_id": building_id,
            "city_dir": str(city_dir),
            "image": torch.from_numpy(image),
            "heatmaps": torch.from_numpy(heat),
            "nodes_xy": torch.from_numpy(pix_nodes.astype(np.float32)),
            "node_kind": torch.from_numpy(kinds.astype(np.int64)),
            "edges": torch.from_numpy(pix_edges.astype(np.int64)),
            "edge_a": torch.from_numpy(np.asarray(edge_a, dtype=np.float32)) if edge_a else torch.zeros((0, 2)),
            "edge_b": torch.from_numpy(np.asarray(edge_b, dtype=np.float32)) if edge_b else torch.zeros((0, 2)),
            "n_interior": int((kinds == NODE_INTERIOR).sum()) if len(kinds) else 0,
            "n_boundary": int((kinds == NODE_BOUNDARY).sum()) if len(kinds) else 0,
            "ground_reference_z": ground,
            "view": {
                "image_id": view.image_id,
                "image_path": view.image_path,
                "crop_left": view.crop_left,
                "crop_top": view.crop_top,
                "crop_side": view.crop_side,
                "scale": view.scale,
                "image_size": view.image_size,
            },
        }
