#!/usr/bin/env python3
"""Visualize footprint cases with outline↔structure coordinate offsets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TOOLS_ROOT = REPO_ROOT / "tools"
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from baselines.common.data import dataset_root, load_roof_outline, load_roof_structure
from baselines.common.projection import ImageView
from baselines.common.targets import (
    _dist2d,
    _nearest_node_index,
    _ring_xy,
    close_ring_xy,
    heal_open_ring_from_structure,
    prepare_footprint_xy,
)
from baselines.common.tile_graph import drop_isolated_far_edges, iter_building_graphs_in_view
from baselines.visualize_suspicious_footprints import _draw_graph, _prepare_aerial_panel
from multilod_project import (  # noqa: E402
    aerial_pixel_size_mm,
    aerial_project_point,
    as_xyz,
    load_building,
    load_json,
    principal_point_offsets_mm,
)


def _find_offset_cases(*, residual_gap_m: float = 0.05, min_offset_m: float = 1.0) -> list[dict]:
    from baselines.common.targets import _is_suspicious_footprint_gap

    records: list[dict] = []
    root = dataset_root()
    for city_dir in sorted(p for p in root.glob("*_*") if (p / "settings.json").is_file()):
        outlines = load_roof_outline(city_dir, relative=True)
        structures = load_roof_structure(city_dir, relative=True)
        for building_id, outline in outlines.items():
            ring = outline.get("exterior_2d") or outline.get("exterior") or []
            open_xy = _ring_xy(ring)
            if not _is_suspicious_footprint_gap(open_xy):
                continue
            structure = structures[building_id]
            nodes = _ring_xy(structure.get("nodes") or [])
            offsets = [
                _dist2d(vertex, nodes[_nearest_node_index(vertex, nodes)]) for vertex in open_xy
            ]
            healed_open = heal_open_ring_from_structure(open_xy, structure)
            post_gap = _dist2d(healed_open[0], healed_open[-1])
            max_offset = max(offsets) if offsets else 0.0
            if post_gap <= residual_gap_m and max_offset < min_offset_m:
                continue
            n_struct_nodes = len(structure.get("nodes") or [])
            records.append(
                {
                    "city": city_dir.name,
                    "city_dir": city_dir,
                    "building_id": building_id,
                    "gap_m": _dist2d(open_xy[0], open_xy[-1]),
                    "post_heal_gap_m": post_gap,
                    "max_offset_m": max_offset,
                    "mean_offset_m": float(np.mean(offsets)) if offsets else 0.0,
                    "n_bad_offsets": sum(1 for d in offsets if d > 0.05),
                    "n_struct_nodes": n_struct_nodes,
                    "is_stub_structure": n_struct_nodes <= 2,
                }
            )
    # Show real wireframe cases first; stub outlines (2-node structure) last.
    records.sort(
        key=lambda r: (
            r["is_stub_structure"],
            -r["post_heal_gap_m"],
            -r["max_offset_m"],
        )
    )
    return records


def _source_point_for_xy(
    xy: np.ndarray,
    abs_exterior: list[list[float]],
    abs_structure_nodes: list[list[float]],
) -> list[float]:
    """Match map-CRS xy to an absolute outline/structure point (for roof z)."""
    best: list[float] | None = None
    best_dist = float("inf")
    for point in abs_exterior + abs_structure_nodes:
        dist = float(np.hypot(point[0] - xy[0], point[1] - xy[1]))
        if dist < best_dist:
            best_dist = dist
            best = point
    if best is None:
        raise ValueError(f"No absolute geometry point for {xy}")
    return best


def _project_map_ring_to_panel(
    ring_map: np.ndarray,
    abs_exterior: list[list[float]],
    abs_structure_nodes: list[list[float]],
    view: ImageView,
    city_dir: Path,
) -> np.ndarray:
    """Project map-CRS ring vertices into the panel pixel frame."""
    settings = load_json(city_dir / "settings.json")
    image_meta = settings[view.image_id]
    pixel_size_mm = aerial_pixel_size_mm(city_dir, settings, None)
    ppa_x_mm, ppa_y_mm = principal_point_offsets_mm(city_dir, settings)

    panel_xy: list[list[float]] = []
    for xy in ring_map:
        src = _source_point_for_xy(xy, abs_exterior, abs_structure_nodes)
        projected = aerial_project_point(
            as_xyz(src),
            image_meta,
            settings,
            pixel_size_mm,
            ppa_x_mm,
            ppa_y_mm,
        )
        if projected is None:
            continue
        panel_xy.append(
            [
                (projected[0] - view.crop_left) * view.scale,
                (projected[1] - view.crop_top) * view.scale,
            ]
        )
    return np.asarray(panel_xy, dtype=np.float64)


def _plot_case(ax, record: dict, *, panel_size: int) -> None:
    city_dir = record["city_dir"]
    building_id = record["building_id"]
    outline = load_roof_outline(city_dir, relative=True)[building_id]
    structure = load_roof_structure(city_dir, relative=True)[building_id]

    ring = outline.get("exterior_2d") or outline.get("exterior") or []
    panel = _prepare_aerial_panel(city_dir, building_id, panel_size=panel_size, padding=160)
    if panel is None:
        ax.set_title(f"{record['city']} · {building_id}\n(projection failed)")
        ax.axis("off")
        return

    abs_outline, abs_structure = load_building(city_dir, building_id, relative=False)
    abs_exterior = abs_outline.get("exterior") or []
    abs_structure_nodes = abs_structure.get("nodes") or []
    panel_xy = panel.footprint_open_xy

    healed_closed_map = prepare_footprint_xy(outline, structure)
    healed_panel = _project_map_ring_to_panel(
        healed_closed_map,
        abs_exterior,
        abs_structure_nodes,
        panel.view,
        city_dir,
    )
    naive_panel = _project_map_ring_to_panel(
        close_ring_xy(_ring_xy(ring)),
        abs_exterior,
        abs_structure_nodes,
        panel.view,
        city_dir,
    )
    n_struct_nodes = len(structure.get("nodes") or [])
    is_stub = record.get("is_stub_structure", n_struct_nodes <= 2)

    ax.imshow(panel.image)

    drew_structure = False
    graphs = iter_building_graphs_in_view(
        city_dir, panel.view, building_ids=[building_id], clip_to_tile=False
    )
    if graphs:
        _, nodes, edges, kinds = graphs[0]
        nodes, edges, kinds = drop_isolated_far_edges(nodes, edges, kinds)
        if len(edges):
            drew_structure = True
            _draw_graph(
                ax,
                nodes,
                edges,
                edge_color="#ff7b00",
                node_color="#ff7b00",
                linewidth=1.4,
                node_size=14,
                kinds=kinds,
                zedge=4,
                znode=5,
            )

    if is_stub and not drew_structure:
        ax.text(
            0.5,
            0.04,
            "stub structure (2 nodes) — no wireframe to draw",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7,
            color="#e63946",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#e63946", "pad": 2},
            zorder=11,
        )

    ax.add_patch(
        Polygon(
            naive_panel,
            closed=True,
            facecolor="#4cc9f0",
            edgecolor="#00b4d8",
            alpha=0.15,
            linewidth=1.2,
            zorder=6,
        )
    )
    ax.add_patch(
        Polygon(
            healed_panel,
            closed=True,
            fill=False,
            edgecolor="#2dc653",
            linewidth=2.4,
            zorder=9,
        )
    )
    if len(panel_xy):
        ax.scatter(panel_xy[:, 0], panel_xy[:, 1], s=18, c="#ffd60a", zorder=10, linewidths=0)

    short = record["city"].split("_")[0]
    ax.set_title(
        f"{short} · {building_id}\n"
        f"offset max {record['max_offset_m']:.2f} m · "
        f"post-heal gap {record['post_heal_gap_m']:.2f} m · "
        f"{record['n_bad_offsets']} loose verts · "
        f"{'STUB' if is_stub else f'{n_struct_nodes} struct nodes'}",
        fontsize=8,
    )
    ax.set_xlim(0, panel_size)
    ax.set_ylim(panel_size, 0)
    ax.axis("off")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-size", type=int, default=512)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "baselines" / "footprint_offset_cases.png",
    )
    args = parser.parse_args()

    records = _find_offset_cases()
    if not records:
        raise SystemExit("No offset cases found.")

    cols = 3
    rows = int(math.ceil(len(records) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(
        "Footprint outline↔structure offset cases (wireframe cases first, stubs last)\n"
        "Cyan = naive close · green = healed · yellow = outline verts · "
        "orange = structure (lonely far edges omitted)",
        fontsize=11,
        y=0.98,
    )

    for ax, record in zip(axes, records):
        _plot_case(ax, record, panel_size=args.panel_size)
    for ax in axes[len(records) :]:
        ax.axis("off")

    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "city_dir"} for r in records],
            indent=2,
        )
        + "\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {args.output}")
    print(f"Wrote {meta_path}")
    print(f"Cases shown: {len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
