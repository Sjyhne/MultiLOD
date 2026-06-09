#!/usr/bin/env python3
"""Compare tile sampling strategies across all cities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.common.data import dataset_root, load_split
from baselines.common.projection import (
    BENCHMARK_GSD_REF_M_PER_PX,
    DEFAULT_FIXED_TILE_PX,
    build_fixed_pixel_tile_view,
    build_native_tile_view,
    build_uniform_ground_tile_view,
    resolve_uniform_ground_size_m,
)
from baselines.common.tile_graph import NODE_BOUNDARY, collect_tile_graphs

TOOLS_ROOT = REPO_ROOT / "tools"
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))



def _city_building_id(city: str) -> str:
    for split in ("val", "train"):
        buildings = load_split(split).get(city) or []
        if buildings:
            return buildings[0]
    raise SystemExit(f"No buildings in split for city {city}")


def _all_cities() -> list[str]:
    split_meta = json.loads(
        (REPO_ROOT / "baselines" / "splits" / "multilod__train.json").read_text()
    )
    return split_meta["city_assignment"]["train"] + split_meta["city_assignment"]["val"]


def _draw_tile_graph(ax, graph, *, node_size: float) -> None:
    nodes = graph.nodes_xy
    edges = graph.edges
    kinds = graph.node_kind
    if len(edges):
        segments = []
        for i, j in edges:
            if 0 <= i < len(nodes) and 0 <= j < len(nodes):
                segments.append([nodes[i], nodes[j]])
        if segments:
            ax.add_collection(
                LineCollection(
                    segments,
                    colors="#00d4ff",
                    linewidths=1.0,
                    alpha=0.85,
                    zorder=3,
                )
            )
    if len(nodes):
        interior = kinds != NODE_BOUNDARY
        boundary = kinds == NODE_BOUNDARY
        if interior.any():
            ax.scatter(
                nodes[interior, 0],
                nodes[interior, 1],
                s=node_size,
                c="#ff4d6d",
                zorder=4,
                linewidths=0,
            )
        if boundary.any():
            ax.scatter(
                nodes[boundary, 0],
                nodes[boundary, 1],
                s=node_size * 1.35,
                c="#ffd60a",
                marker="s",
                zorder=5,
                linewidths=0.4,
                edgecolors="#1a1a1a",
            )


def _draw_tile(ax, view, graph, title: str) -> None:
    ax.imshow(view.image)
    _draw_tile_graph(ax, graph, node_size=max(6, view.image_size / 22))
    ax.set_xlim(0, view.image_size)
    ax.set_ylim(view.image_size, 0)
    ax.axis("off")
    ax.set_title(title, fontsize=9, pad=6)


def _render_grid(
    *,
    cities: list[str],
    columns: list[tuple[str, callable]],
    suptitle: str,
    out_png: Path,
    out_json: Path,
) -> None:
    root = dataset_root()
    ncols = len(columns)
    fig, axes = plt.subplots(
        len(cities),
        ncols,
        figsize=(4.2 * ncols, 2.4 * len(cities)),
        gridspec_kw={"wspace": 0.05, "hspace": 0.35},
    )
    if len(cities) == 1:
        axes = np.asarray([axes])
    if ncols == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle(suptitle, fontsize=11, y=0.995)
    for col, (header, _) in enumerate(columns):
        axes[0, col].text(
            0.5,
            1.15,
            header,
            transform=axes[0, col].transAxes,
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    rows: list[dict] = []
    for row, city in enumerate(cities):
        city_dir = root / city
        building_id = _city_building_id(city)
        short = city.split("_")[0]
        record: dict = {"city": city, "building_id": building_id}

        for col, (_, builder) in enumerate(columns):
            view = builder(city_dir, building_id)
            graph = collect_tile_graphs(city_dir, view)
            n_boundary = int((graph.node_kind == NODE_BOUNDARY).sum())
            resize = "upscale" if view.scale > 1 else "downscale"
            title = (
                f"{short} · anchor {building_id}\n"
                f"{view.ground_size_m:.1f} m · {len(graph.building_ids)} bldgs · "
                f"{len(graph.nodes_xy)} nodes ({n_boundary} boundary)"
            )
            if view.tile_mode != "uniform_ground" and abs(view.scale - 1.0) < 1e-3:
                title = (
                    f"{short} · anchor {building_id}\n"
                    f"{view.crop_side}px · {len(graph.building_ids)} bldgs · "
                    f"{len(graph.nodes_xy)} nodes ({n_boundary} boundary)"
                )
            elif view.tile_mode == "uniform_ground":
                title += f"\n{view.crop_side}px→{view.image_size} ({resize} ×{view.scale:.2f})"
            _draw_tile(axes[row, col], view, graph, title)
            record[f"col_{col}"] = {
                "gsd_m_per_px": view.gsd_native_m_per_px,
                "native_crop_px": view.crop_side,
                "network_size": view.image_size,
                "scale": view.scale,
                "ground_size_m": view.ground_size_m,
                "n_buildings": len(graph.building_ids),
                "n_nodes": int(len(graph.nodes_xy)),
                "n_edges": int(len(graph.edges)),
                "n_boundary_nodes": n_boundary,
            }

        rows.append(record)

    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out_json.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {out_png}")
    print(f"Wrote {out_json}")


def compare_ground_vs_fixed() -> None:
    ground_m = resolve_uniform_ground_size_m(256)

    def uniform_256(city_dir, building_id):
        return build_uniform_ground_tile_view(city_dir, building_id, image_size=256)

    def fixed_256(city_dir, building_id):
        return build_fixed_pixel_tile_view(city_dir, building_id, tile_px=256, image_size=256)

    _render_grid(
        cities=_all_cities(),
        columns=[
            (f"Uniform {ground_m:.1f} m → 256", uniform_256),
            (f"Fixed {DEFAULT_FIXED_TILE_PX} px → 256", fixed_256),
        ],
        suptitle=(
            f"Training-style GT: all graphs in tile + boundary nodes (yellow)\n"
            f"Left: {ground_m:.1f} m uniform  |  Right: 256 px native on COG"
        ),
        out_png=REPO_ROOT / "baselines" / "ground_tile_comparison.png",
        out_json=REPO_ROOT / "baselines" / "ground_tile_comparison.json",
    )


def compare_uniform_ground() -> None:
    ground_m = resolve_uniform_ground_size_m(256)

    def uniform_256(city_dir, building_id):
        return build_uniform_ground_tile_view(city_dir, building_id, image_size=256)

    _render_grid(
        cities=_all_cities(),
        columns=[
            (f"{ground_m:.1f} m ground → 256×256", uniform_256),
        ],
        suptitle=(
            f"Training-style GT · uniform {ground_m:.1f} m (=256×{BENCHMARK_GSD_REF_M_PER_PX}) · "
            f"all buildings in tile · red=interior nodes · yellow=boundary"
        ),
        out_png=REPO_ROOT / "baselines" / "ground_tile_uniform_ground.png",
        out_json=REPO_ROOT / "baselines" / "ground_tile_uniform_ground.json",
    )


def compare_256_vs_512() -> None:
    ground_256 = resolve_uniform_ground_size_m(256)
    ground_512 = resolve_uniform_ground_size_m(512)

    def uniform_256(city_dir, building_id):
        return build_uniform_ground_tile_view(city_dir, building_id, image_size=256)

    def uniform_512(city_dir, building_id):
        return build_uniform_ground_tile_view(city_dir, building_id, image_size=512)

    _render_grid(
        cities=_all_cities(),
        columns=[
            (f"{ground_256:.1f} m → 256×256", uniform_256),
            (f"{ground_512:.1f} m → 512×512", uniform_512),
        ],
        suptitle=(
            f"Training-style GT · ground = network × {BENCHMARK_GSD_REF_M_PER_PX} m/px\n"
            f"256→{ground_256:.1f} m  |  512→{ground_512:.1f} m · all graphs + boundary nodes"
        ),
        out_png=REPO_ROOT / "baselines" / "ground_tile_256_vs_512.png",
        out_json=REPO_ROOT / "baselines" / "ground_tile_256_vs_512.json",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("both", "ground-vs-fixed", "256-vs-512", "uniform-ground", "all"),
        default="all",
        help="Which comparison figure(s) to write.",
    )
    args = parser.parse_args()

    if args.mode in ("both", "ground-vs-fixed", "all"):
        compare_ground_vs_fixed()
    if args.mode in ("256-vs-512", "all"):
        compare_256_vs_512()
    if args.mode in ("uniform-ground", "all"):
        compare_uniform_ground()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
