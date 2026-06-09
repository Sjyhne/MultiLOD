#!/usr/bin/env python3
"""Visualize one building sample for each LOD task."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TOOLS_ROOT = REPO_ROOT / "tools"
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from baselines.common.datasets import BuildingRecord, MultiLODTaskDataset, TASK_NAMES
from multilod_project import (
    aerial_pixel_size_mm,
    aerial_projection,
    as_xyz,
    combined_bbox,
    crop_bounds,
    load_json,
    principal_point_offsets_mm,
    project_rings_aerial,
    project_structure_aerial,
)


@dataclass(frozen=True)
class AerialCrop:
    image: np.ndarray
    left: int
    top: int
    image_id: str
    settings: dict[str, Any]
    image_meta: dict[str, float]
    pixel_size_mm: float
    ppa_x_mm: float
    ppa_y_mm: float


def _to_numpy(value: torch.Tensor | list[torch.Tensor]) -> np.ndarray | list[np.ndarray]:
    if isinstance(value, list):
        return [arr.detach().cpu().numpy() for arr in value]
    return value.detach().cpu().numpy()


def _plot_polygon(ax, ring: np.ndarray, *, facecolor, edgecolor: str, alpha: float, zorder: int = 2):
    if len(ring) < 3:
        return
    ax.add_patch(
        Polygon(
            ring,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.2,
            alpha=alpha,
            zorder=zorder,
        )
    )


def _plot_graph(ax, nodes: np.ndarray, edges: np.ndarray, *, node_color, edge_color: str, node_size: float = 10):
    if len(edges):
        segments = []
        for i, j in edges:
            if 0 <= i < len(nodes) and 0 <= j < len(nodes):
                segments.append([nodes[i], nodes[j]])
        if segments:
            ax.add_collection(
                LineCollection(segments, colors=edge_color, linewidths=1.0, alpha=0.85, zorder=3)
            )
    if len(nodes):
        ax.scatter(nodes[:, 0], nodes[:, 1], s=node_size, c=node_color, zorder=4, linewidths=0)


def _set_xy_limits(ax, arrays: list[np.ndarray]):
    points = [arr for arr in arrays if len(arr)]
    if not points:
        return
    xy = np.vstack(points)
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    pad_x = max((xmax - xmin) * 0.08, 1.0)
    pad_y = max((ymax - ymin) * 0.08, 1.0)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal", adjustable="box")


def _roof_z_lookup(abs_ring: list[list[float]]) -> dict[tuple[float, float], float]:
    lookup: dict[tuple[float, float], float] = {}
    for point in abs_ring:
        x, y, z = as_xyz(point)
        lookup[(round(x, 4), round(y, 4))] = z
    return lookup


def _xy_to_xyz_ring(xy: np.ndarray, abs_ring: list[list[float]]) -> list[list[float]]:
    lookup = _roof_z_lookup(abs_ring)
    defaults = [z for z in lookup.values()] or [0.0]
    default_z = float(np.mean(defaults))
    ring_3d: list[list[float]] = []
    for x, y in xy:
        z = lookup.get((round(float(x), 4), round(float(y), 4)))
        if z is None:
            nearest = min(
                lookup.items(),
                key=lambda item: (item[0][0] - float(x)) ** 2 + (item[0][1] - float(y)) ** 2,
            )
            z = nearest[1]
        ring_3d.append([float(x), float(y), float(z)])
    return ring_3d


def _project_ring_3d(ring_3d: list[list[float]], crop: AerialCrop) -> np.ndarray:
    projected = project_rings_aerial(
        [ring_3d],
        crop.image_meta,
        crop.settings,
        crop.pixel_size_mm,
        crop.ppa_x_mm,
        crop.ppa_y_mm,
    )
    if not projected:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(
        [[x - crop.left, y - crop.top] for x, y in projected[0]],
        dtype=np.float32,
    )


def prepare_aerial_crop(city_dir: Path, building_id: str, *, padding: int = 180) -> tuple[AerialCrop, dict[str, Any], dict[str, Any]]:
    image_path, image_id, abs_outline, abs_structure, geometry, _plane_rings = aerial_projection(
        city_dir,
        building_id,
        "best",
        None,
    )
    bbox = combined_bbox(geometry, "both")
    if bbox is None:
        raise SystemExit("No projected geometry available for aerial visualization")
    settings = load_json(city_dir / "settings.json")
    with Image.open(image_path) as source:
        left, top, right, bottom = crop_bounds(bbox, source.width, source.height, padding, 512)
        crop = source.crop((left, top, right, bottom)).convert("RGB")
    return (
        AerialCrop(
            image=np.asarray(crop),
            left=left,
            top=top,
            image_id=image_id,
            settings=settings,
            image_meta=settings[image_id],
            pixel_size_mm=aerial_pixel_size_mm(city_dir, settings, None),
            ppa_x_mm=principal_point_offsets_mm(city_dir, settings)[0],
            ppa_y_mm=principal_point_offsets_mm(city_dir, settings)[1],
        ),
        abs_outline,
        abs_structure,
    )


def _show_aerial(ax, crop: AerialCrop):
    ax.imshow(crop.image)
    ax.set_xlim(0, crop.image.shape[1])
    ax.set_ylim(crop.image.shape[0], 0)
    ax.axis("off")


def plot_lod0(ax, target: dict, title: str, *, aerial: AerialCrop | None = None, abs_outline: dict[str, Any] | None = None):
    footprint = _to_numpy(target["footprint_xy"])
    holes = _to_numpy(target["holes_xy"])
    if aerial is not None and abs_outline is not None:
        _show_aerial(ax, aerial)
        footprint = _project_ring_3d(_xy_to_xyz_ring(footprint, abs_outline.get("exterior") or []), aerial)
        holes = [
            _project_ring_3d(_xy_to_xyz_ring(hole, abs_hole), aerial)
            for hole, abs_hole in zip(holes, abs_outline.get("holes") or [])
        ]
    _plot_polygon(ax, footprint, facecolor="#4cc9f0", edgecolor="#ffd60a", alpha=0.55)
    for hole in holes:
        _plot_polygon(ax, hole, facecolor="none", edgecolor="#e63946", alpha=1.0)
    if aerial is None:
        _set_xy_limits(ax, [footprint, *holes])
        ax.grid(True, alpha=0.25)
    ax.set_title(title)


def plot_lod0_5(
    ax,
    target: dict,
    title: str,
    *,
    aerial: AerialCrop | None = None,
    abs_outline: dict[str, Any] | None = None,
    abs_structure: dict[str, Any] | None = None,
):
    del abs_outline
    nodes = _to_numpy(target["nodes_xy"])
    edges = _to_numpy(target["edges"])
    if aerial is not None and abs_structure is not None:
        _show_aerial(ax, aerial)
        proj_nodes, proj_edges = project_structure_aerial(
            abs_structure,
            aerial.image_meta,
            aerial.settings,
            aerial.pixel_size_mm,
            aerial.ppa_x_mm,
            aerial.ppa_y_mm,
        )
        nodes = np.asarray([[x - aerial.left, y - aerial.top] for x, y in proj_nodes], dtype=np.float32)
        edges = np.asarray(proj_edges, dtype=np.int64)
    _plot_graph(ax, nodes, edges, node_color="#e63946", edge_color="#4cc9f0", node_size=8)
    if aerial is None:
        _set_xy_limits(ax, [nodes])
        ax.grid(True, alpha=0.25)
    ax.set_title(title)


def plot_lod1(ax, target: dict, title: str, *, aerial: AerialCrop | None = None, abs_outline: dict[str, Any] | None = None):
    footprint = _to_numpy(target["footprint_xy"])
    holes = _to_numpy(target["holes_xy"])
    height = float(_to_numpy(target["roof_height"]))
    if aerial is not None and abs_outline is not None:
        _show_aerial(ax, aerial)
        footprint = _project_ring_3d(_xy_to_xyz_ring(footprint, abs_outline.get("exterior") or []), aerial)
        holes = [
            _project_ring_3d(_xy_to_xyz_ring(hole, abs_hole), aerial)
            for hole, abs_hole in zip(holes, abs_outline.get("holes") or [])
        ]
    _plot_polygon(ax, footprint, facecolor="#f4a261", edgecolor="#ffd60a", alpha=0.6)
    for hole in holes:
        _plot_polygon(ax, hole, facecolor="none", edgecolor="#e63946", alpha=1.0)
    if aerial is None:
        _set_xy_limits(ax, [footprint, *holes])
        ax.grid(True, alpha=0.25)
    ax.set_title(f"{title}\nroof height above ground = {height:.2f} m")


def plot_lod2(
    ax,
    target: dict,
    title: str,
    *,
    aerial: AerialCrop | None = None,
    abs_outline: dict[str, Any] | None = None,
    abs_structure: dict[str, Any] | None = None,
):
    del abs_outline
    nodes = _to_numpy(target["nodes_xyz"])
    edges = _to_numpy(target["edges"])
    node_z = nodes[:, 2] if len(nodes) else np.array([])
    if aerial is not None and abs_structure is not None:
        _show_aerial(ax, aerial)
        proj_nodes, proj_edges = project_structure_aerial(
            abs_structure,
            aerial.image_meta,
            aerial.settings,
            aerial.pixel_size_mm,
            aerial.ppa_x_mm,
            aerial.ppa_y_mm,
        )
        nodes = np.asarray(
            [[x - aerial.left, y - aerial.top, rel_z] for (x, y), rel_z in zip(proj_nodes, node_z[: len(proj_nodes)])],
            dtype=np.float32,
        )
        edges = np.asarray(proj_edges, dtype=np.int64)
        node_z = nodes[:, 2]
    _plot_graph(ax, nodes[:, :2], edges, node_color="#1d3557", edge_color="#ffd60a", node_size=6)
    if len(nodes):
        sc = ax.scatter(nodes[:, 0], nodes[:, 1], c=node_z, s=14, cmap="viridis", zorder=5, linewidths=0)
        if aerial is None:
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="node z (m)")
    if aerial is None:
        _set_xy_limits(ax, [nodes[:, :2] if len(nodes) else np.zeros((0, 2))])
        ax.grid(True, alpha=0.25)
    ax.set_title(title)


PLOTTERS = {
    "lod0": plot_lod0,
    "lod0_5": plot_lod0_5,
    "lod1": plot_lod1,
    "lod2": plot_lod2,
}


def _render_grid(
    *,
    record: BuildingRecord,
    aerial: AerialCrop | None,
    abs_outline: dict[str, Any] | None,
    abs_structure: dict[str, Any] | None,
    suptitle: str,
    output: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for ax, task in zip(axes.ravel(), TASK_NAMES):
        dataset = MultiLODTaskDataset(task, "train", buildings=[record])
        sample = dataset[0]
        title = f"{task.upper()} — {sample['city']} / {sample['building_id']}"
        if aerial is None:
            PLOTTERS[task](ax, sample["target"], title)
        elif task in {"lod0_5", "lod2"}:
            PLOTTERS[task](
                ax,
                sample["target"],
                title,
                aerial=aerial,
                abs_outline=abs_outline,
                abs_structure=abs_structure,
            )
        else:
            PLOTTERS[task](
                ax,
                sample["target"],
                title,
                aerial=aerial,
                abs_outline=abs_outline,
            )
    fig.suptitle(suptitle, fontsize=14, y=0.98)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="bergen_tt14544")
    parser.add_argument("--building-id", default="191158")
    parser.add_argument("--output", type=Path, default=Path("baselines/sample_visualization.png"))
    parser.add_argument(
        "--aerial-output",
        type=Path,
        default=Path("baselines/sample_visualization_aerial.png"),
    )
    parser.add_argument("--padding", type=int, default=180, help="Crop padding around the building in pixels.")
    args = parser.parse_args()

    city_dir = REPO_ROOT / "dataset" / args.city
    record = BuildingRecord(city=args.city, building_id=args.building_id, city_dir=city_dir)
    if not city_dir.is_dir():
        raise SystemExit(f"City folder not found: {city_dir}")

    _render_grid(
        record=record,
        aerial=None,
        abs_outline=None,
        abs_structure=None,
        suptitle="MultiLOD LOD target samples (relative coordinates)",
        output=args.output,
    )

    aerial, abs_outline, abs_structure = prepare_aerial_crop(city_dir, args.building_id, padding=args.padding)
    _render_grid(
        record=record,
        aerial=aerial,
        abs_outline=abs_outline,
        abs_structure=abs_structure,
        suptitle=f"MultiLOD LOD targets on aerial COG ({aerial.image_id})",
        output=args.aerial_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
