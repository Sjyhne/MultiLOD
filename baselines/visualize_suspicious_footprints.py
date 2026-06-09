#!/usr/bin/env python3
"""Visualize footprint closing gaps on aerial crops with all in-frame structure graphs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TOOLS_ROOT = REPO_ROOT / "tools"
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from baselines.common.data import dataset_root, load_roof_outline, load_roof_structure
from baselines.common.projection import COORD_SPACE_PIXEL, ImageView, _clamp_square_crop
from baselines.common.targets import close_ring_xy, heal_open_ring_from_structure, prepare_footprint_xy
from baselines.common.tile_graph import (
    NODE_BOUNDARY,
    drop_isolated_far_edges,
    iter_building_graphs_in_view,
)
from multilod_project import aerial_projection, ring_bbox  # noqa: E402


@dataclass(frozen=True)
class AerialPanel:
    image: np.ndarray
    view: ImageView
    footprint_open_xy: np.ndarray


def _city_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("*_*") if (p / "settings.json").is_file())


def _ring_xy(ring: list) -> np.ndarray:
    if not ring:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray([[float(p[0]), float(p[1])] for p in ring], dtype=np.float64)


def _analyze_ring(ring: list) -> dict | None:
    if len(ring) < 3:
        return None
    xy = _ring_xy(ring)
    explicit_gap = float(np.hypot(*(xy[0] - xy[-1])))
    seg_lens = [float(np.hypot(*(xy[i + 1] - xy[i]))) for i in range(len(xy) - 1)]
    median_seg = float(sorted(seg_lens)[len(seg_lens) // 2])
    return {
        "explicit_gap": explicit_gap,
        "median_seg": median_seg,
        "max_seg": max(seg_lens),
        "n": len(xy),
        "suspicious": explicit_gap > max(median_seg * 5, 1.0),
    }


def _find_suspicious(*, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    root = dataset_root()
    for city_dir in _city_dirs(root):
        outlines = load_roof_outline(city_dir, relative=True)
        for building_id, outline in outlines.items():
            ring = outline.get("exterior_2d") or outline.get("exterior") or []
            info = _analyze_ring(ring)
            if not info or not info["suspicious"]:
                continue
            records.append(
                {
                    "city": city_dir.name,
                    "city_dir": city_dir,
                    "building_id": building_id,
                    **info,
                }
            )
    records.sort(key=lambda r: r["explicit_gap"], reverse=True)
    if limit is not None:
        records = records[:limit]
    return records


def _pick_diverse_samples(records: list[dict], n: int) -> list[dict]:
    if len(records) <= n:
        return records
    picks: list[dict] = []
    seen: set[str] = set()

    def add(rec: dict) -> None:
        key = f"{rec['city']}:{rec['building_id']}"
        if key not in seen:
            seen.add(key)
            picks.append(rec)

    for rec in records[:2]:
        add(rec)
    for rec in sorted(records, key=lambda r: r["n"])[:2]:
        add(rec)
    for rec in sorted(records, key=lambda r: abs(r["n"] - 20)):
        if len(picks) >= n:
            break
        add(rec)
    for rec in records:
        if len(picks) >= n:
            break
        add(rec)
    return picks[:n]


def _prepare_aerial_panel(
    city_dir: Path,
    building_id: str,
    *,
    panel_size: int = 512,
    padding: int = 160,
) -> AerialPanel | None:
    image_path, image_id, _outline, _structure, geometry, _planes = aerial_projection(
        city_dir,
        building_id,
        "best",
        None,
    )
    if not geometry.outline_rings:
        return None
    ring = geometry.outline_rings[0]
    bbox = ring_bbox([ring])
    if bbox is None:
        return None

    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    side = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) + 2 * padding

    with Image.open(image_path) as source:
        left, top, crop_side = _clamp_square_crop(
            cx,
            cy,
            int(max(side, panel_size // 2)),
            source.width,
            source.height,
        )
        crop = source.crop((left, top, left + crop_side, top + crop_side)).convert("RGB")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        if crop_side != panel_size:
            crop = crop.resize((panel_size, panel_size), resampling)
        image = np.asarray(crop, dtype=np.uint8)

    scale = panel_size / float(crop_side)
    open_xy = np.asarray(
        [[(x - left) * scale, (y - top) * scale] for x, y in ring],
        dtype=np.float64,
    )
    view = ImageView(
        image=image,
        image_size=panel_size,
        coord_space=COORD_SPACE_PIXEL,
        image_id=image_id,
        image_path=str(image_path),
        crop_left=left,
        crop_top=top,
        crop_side=crop_side,
        scale=scale,
        tile_mode="footprint_viz",
        tile_center_px=(cx, cy),
    )
    return AerialPanel(image=image, view=view, footprint_open_xy=open_xy)


def _draw_graph(
    ax,
    nodes: np.ndarray,
    edges: np.ndarray,
    *,
    edge_color: str,
    node_color: str,
    linewidth: float,
    node_size: float,
    kinds: np.ndarray | None = None,
    boundary_color: str | None = None,
    zedge: int = 3,
    znode: int = 4,
) -> None:
    if len(edges):
        segments = []
        for i, j in edges:
            if 0 <= i < len(nodes) and 0 <= j < len(nodes):
                segments.append([nodes[i], nodes[j]])
        if segments:
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=edge_color,
                    linewidths=linewidth,
                    alpha=0.9,
                    zorder=zedge,
                )
            )
    if len(nodes) == 0:
        return
    if kinds is None:
        ax.scatter(
            nodes[:, 0],
            nodes[:, 1],
            s=node_size,
            c=node_color,
            zorder=znode,
            linewidths=0,
        )
        return
    interior = kinds != NODE_BOUNDARY
    boundary = kinds == NODE_BOUNDARY
    if interior.any():
        ax.scatter(
            nodes[interior, 0],
            nodes[interior, 1],
            s=node_size,
            c=node_color,
            zorder=znode,
            linewidths=0,
        )
    if boundary.any():
        ax.scatter(
            nodes[boundary, 0],
            nodes[boundary, 1],
            s=node_size * 1.2,
            c=boundary_color or "#ffd60a",
            marker="s",
            zorder=znode + 1,
            linewidths=0.3,
            edgecolors="#222222",
        )


def _plot_footprint_on_aerial(ax, record: dict, *, panel_size: int) -> dict | None:
    panel = _prepare_aerial_panel(
        record["city_dir"],
        record["building_id"],
        panel_size=panel_size,
    )
    if panel is None:
        return None

    anchor_id = record["building_id"]
    xy = panel.footprint_open_xy
    outline = load_roof_outline(record["city_dir"], relative=True)[anchor_id]
    structure = load_roof_structure(record["city_dir"], relative=True)[anchor_id]
    healed_closed = prepare_footprint_xy(outline, structure)
    healed_open = heal_open_ring_from_structure(xy.astype(np.float32), structure)
    naive_closed = close_ring_xy(xy.astype(np.float32))

    ax.imshow(panel.image)

    graphs = iter_building_graphs_in_view(record["city_dir"], panel.view, clip_to_tile=True)
    n_other = 0
    for bid, nodes, edges, kinds in graphs:
        if bid == anchor_id:
            continue
        nodes, edges, kinds = drop_isolated_far_edges(nodes, edges, kinds)
        if len(edges) == 0:
            continue
        _draw_graph(
            ax,
            nodes,
            edges,
            edge_color="#b8c0ff",
            node_color="#8d99ae",
            linewidth=0.9,
            node_size=10,
            kinds=kinds,
            boundary_color="#adb5bd",
            zedge=2,
            znode=3,
        )
        n_other += 1

    anchor_graphs = iter_building_graphs_in_view(
        record["city_dir"],
        panel.view,
        building_ids=[anchor_id],
        clip_to_tile=False,
    )
    if anchor_graphs:
        _, anodes, aedges, akinds = anchor_graphs[0]
        anodes, aedges, akinds = drop_isolated_far_edges(anodes, aedges, akinds)
        if len(aedges):
            _draw_graph(
                ax,
                anodes,
                aedges,
                edge_color="#ff7b00",
                node_color="#ff7b00",
                linewidth=1.6,
                node_size=16,
                kinds=akinds,
                zedge=5,
                znode=6,
            )

    ax.add_patch(
        Polygon(
            naive_closed,
            closed=True,
            facecolor="#4cc9f0",
            edgecolor="none",
            alpha=0.18,
            zorder=7,
        )
    )
    if len(healed_closed) != len(naive_closed) or not np.allclose(
        healed_closed, naive_closed, atol=0.05
    ):
        ax.add_patch(
            Polygon(
                healed_closed,
                closed=True,
                fill=False,
                edgecolor="#2dc653",
                linewidth=2.6,
                linestyle="-",
                zorder=10,
            )
        )
    segments = [[xy[i], xy[i + 1]] for i in range(len(xy) - 1)]
    if segments:
        ax.add_collection(
            LineCollection(segments, colors="#00d4ff", linewidths=2.2, zorder=8)
        )
    if len(healed_open) > len(xy):
        bridge_segments = [
            [healed_open[i], healed_open[i + 1]]
            for i in range(len(xy) - 1, len(healed_open) - 1)
        ]
        ax.add_collection(
            LineCollection(
                bridge_segments,
                colors="#2dc653",
                linewidths=2.8,
                zorder=9,
            )
        )
    ax.plot(
        [xy[-1, 0], xy[0, 0]],
        [xy[-1, 1], xy[0, 1]],
        linestyle="--",
        color="#e63946",
        linewidth=2.0,
        zorder=9,
    )
    ax.scatter(xy[0, 0], xy[0, 1], s=55, c="#2dc653", edgecolors="white", linewidths=0.4, zorder=10)
    ax.scatter(xy[-1, 0], xy[-1, 1], s=55, c="#e63946", edgecolors="white", linewidths=0.4, zorder=10)
    ax.scatter(xy[1:-1, 0], xy[1:-1, 1], s=14, c="#ffd60a", zorder=9, linewidths=0)

    short = record["city"].split("_")[0]
    ax.set_title(
        f"{short} · {anchor_id}\n"
        f"gap {record['explicit_gap']:.1f} m · "
        f"{n_other + 1} graphs in crop",
        fontsize=9,
    )
    ax.set_xlim(0, panel_size)
    ax.set_ylim(panel_size, 0)
    ax.axis("off")
    return {"n_graphs_in_crop": n_other + 1, "n_neighbor_graphs": n_other}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=9, help="Number of examples to plot.")
    parser.add_argument("--panel-size", type=int, default=512, help="Aerial panel size in pixels.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "baselines" / "suspicious_footprint_gaps.png",
    )
    args = parser.parse_args()

    records = _find_suspicious()
    samples = _pick_diverse_samples(records, args.n)
    if not samples:
        raise SystemExit("No suspicious footprints found.")

    cols = 3
    rows = int(math.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(
        "Footprint closing gaps vs structure-guided healing\n"
        "Gray = neighbors · orange = anchor structure · cyan = raw outline · "
        "red dashed = naive close · green = structure-healed ring",
        fontsize=11,
        y=0.98,
    )

    meta_rows: list[dict] = []
    for ax, record in zip(axes, samples):
        stats = _plot_footprint_on_aerial(ax, record, panel_size=args.panel_size)
        meta_rows.append(
            {
                "city": record["city"],
                "building_id": record["building_id"],
                "explicit_gap_m": record["explicit_gap"],
                "median_seg_m": record["median_seg"],
                "n_vertices": record["n"],
                **(stats or {}),
            }
        )
    for ax in axes[len(samples) :]:
        ax.axis("off")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(meta_rows, indent=2) + "\n")
    print(f"Wrote {args.output}")
    print(f"Wrote {meta_path}")
    print(f"Total suspicious footprints in dataset: {len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
