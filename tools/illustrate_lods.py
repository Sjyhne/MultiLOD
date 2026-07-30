#!/usr/bin/env python3
"""Render a side-by-side 3D illustration of the four MultiLOD task levels.

For a single building it draws, in one consistent oblique (parallel) 3D
projection, the geometry each task is scored against:

    LOD0    2D footprint polygon (plan-view outline, no height).
    LOD0.5  detailed roof geometry projected flat: roof-plane polygons and the
            roof-structure graph, on the ground plane, no z.
    LOD1    prismatic block: footprint extruded to a single roof height.
    LOD2    full 3D roof: pitched roof planes + the 3D roof-structure graph.

Output is a standalone SVG (vector, git-friendly). Pure standard library so it
stays consistent with the rest of tools/ -- no numpy/matplotlib required.

Usage:
    python tools/illustrate_lods.py \
        --city dataset/bergen_tt14544 --building 288775 \
        --out docs/figures/lod_progression.svg
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
GROUND_FILL = (238, 241, 244)
GROUND_STROKE = (205, 213, 222)
FOOT_FILL = (207, 226, 243)
FOOT_STROKE = (43, 108, 176)
FLATROOF_FILL = (246, 221, 198)
FLATROOF_STROKE = (181, 101, 29)
WALL_RGB = (226, 219, 208)
ROOF_RGB = (230, 150, 96)
GRAPH_EDGE = (90, 45, 12)
GRAPH_NODE = (138, 75, 30)

LIGHT = (-0.35, -0.45, 0.82)  # direction toward the light source


def _norm(v):
    m = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / m for c in v)


LIGHT = _norm(LIGHT)


def rgb(c):
    return "#%02x%02x%02x" % (max(0, min(255, int(c[0]))),
                              max(0, min(255, int(c[1]))),
                              max(0, min(255, int(c[2]))))


def shade(base, normal):
    """Simple lambert shading: modulate base rgb by light incidence."""
    intensity = 0.58 + 0.42 * max(0.0, sum(a * b for a, b in zip(normal, LIGHT)))
    return tuple(c * intensity for c in base)


def face_normal(pts):
    if len(pts) < 3:
        return (0.0, 0.0, 1.0)
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = pts[0], pts[1], pts[2]
    u = (bx - ax, by - ay, bz - az)
    v = (cx - ax, cy - ay, cz - az)
    n = (u[1] * v[2] - u[2] * v[1],
         u[2] * v[0] - u[0] * v[2],
         u[0] * v[1] - u[1] * v[0])
    return _norm(n)


# ---------------------------------------------------------------------------
# Projection: oblique parallel projection (axonometric)
# ---------------------------------------------------------------------------
def make_projector(az_deg=-35.0, el_deg=22.0):
    az, el = math.radians(az_deg), math.radians(el_deg)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    def proj(p):
        x, y, z = p
        X = x * ca + y * sa
        Y = -x * sa + y * ca
        sx = X
        sy = Y * se + z * ce       # world-up on screen (larger = higher)
        depth = Y * ce - z * se    # larger = farther from viewer
        return sx, sy, depth

    return proj


# ---------------------------------------------------------------------------
# Geometry extraction / normalisation
# ---------------------------------------------------------------------------
def load_building(city: Path, bid: str):
    def pick(name_rel, name_abs):
        for n in (name_rel, name_abs):
            p = city / n
            if p.exists():
                return json.load(open(p))
        raise FileNotFoundError(f"missing {name_rel}/{name_abs} in {city}")

    outline = pick("relative_roof_outline.json", "roof_outline.json")
    struct = pick("relative_roof_structure.json", "roof_structure.json")
    if bid not in outline:
        raise KeyError(f"building {bid} not in roof outline")
    return outline[bid], struct.get(bid)


def normalise(o, s, zexag=1.0):
    """Center footprint at origin, set ground (min z) to 0.

    ``zexag`` exaggerates heights for legibility -- roof pitches of a few metres
    over a ~15 m footprint read almost flat in a true-scale oblique view. This
    is a presentation-only factor and is annotated on the figure.
    """
    ext = o["exterior"]
    cx = sum(p[0] for p in ext) / len(ext)
    cy = sum(p[1] for p in ext) / len(ext)

    # Datum = the building's lowest point (over footprint, roof planes and roof
    # nodes), placed on z=0. Robust across the dataset's inconsistent ground_z/
    # roof_z conventions; the model simply rests on the ground plane.
    zs = [p[2] for p in ext] + [p[3] for p in ext]
    zs += [p[3] for poly in o.get("polygons", []) for p in poly["exterior"]]
    if s:
        zs += [n[2] for n in s["nodes"]]
    z0 = min(zs)

    def fx(x):
        return x - cx

    def fy(y):
        return y - cy

    def fz(z):
        return (z - z0) * zexag

    foot = [(fx(p[0]), fy(p[1])) for p in ext]
    foot_groundroof = [(fx(p[0]), fy(p[1]), fz(p[2]), fz(p[3])) for p in ext]

    roof_planes = []
    for poly in o.get("polygons", []):
        roof_planes.append([(fx(p[0]), fy(p[1]), fz(p[3])) for p in poly["exterior"]])

    nodes, edges = [], []
    if s:
        nodes = [(fx(n[0]), fy(n[1]), fz(n[2])) for n in s["nodes"]]
        edges = s["edges"]

    # Eaves = the roof edge along the footprint (wall top) = the lowest footprint
    # roof_z. In this dataset the roof usually meets the terrain at the footprint
    # (eaves ~ 0, no explicit walls); we only draw walls when eaves is meaningful.
    eaves = min((p[3] for p in foot_groundroof), default=0.0)
    roof_zs = [v[2] for pl in roof_planes for v in pl] or [n[2] for n in nodes]
    ridge = max(roof_zs) if roof_zs else 0.0
    # LOD1 single representative height: eaves/ridge midpoint gives a flat-topped
    # block that clearly sits between the footprint and the full roof.
    mid = (eaves + ridge) / 2

    return {
        "foot": foot,
        "foot_gr": foot_groundroof,
        "roof_planes": roof_planes,
        "nodes": nodes,
        "edges": edges,
        "eaves": max(eaves, 0.0),
        "ridge": ridge,
        "mid": max(mid, 0.0),
    }


# ---------------------------------------------------------------------------
# Per-LOD scene assembly. Each scene = (faces, lines, nodes2d-flag)
#   face = (pts3d, base_rgb, stroke_rgb, stroke_w, shaded?)
#   line = (a3d, b3d, rgb, width)
# ---------------------------------------------------------------------------
def ground_quad(g, pad=2.0):
    xs = [p[0] for p in g["foot"]]
    ys = [p[1] for p in g["foot"]]
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    return [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]


def walls(foot, top, bottom=0.0):
    out = []
    n = len(foot)
    for i in range(n):
        ax, ay = foot[i]
        bx, by = foot[(i + 1) % n]
        out.append([(ax, ay, bottom), (bx, by, bottom),
                    (bx, by, top), (ax, ay, top)])
    return out


def scene_lod0(g):
    faces = [(ground_quad(g), GROUND_FILL, GROUND_STROKE, 1.0, False)]
    foot3 = [(x, y, 0.0) for x, y in g["foot"]]
    faces.append((foot3, FOOT_FILL, FOOT_STROKE, 2.2, False))
    return faces, []


def scene_lod05(g):
    faces = [(ground_quad(g), GROUND_FILL, GROUND_STROKE, 1.0, False)]
    foot3 = [(x, y, 0.0) for x, y in g["foot"]]
    faces.append((foot3, FOOT_FILL, FOOT_STROKE, 1.6, False))
    # roof-plane polygons flattened to z=0
    for pl in g["roof_planes"]:
        flat = [(x, y, 0.0) for x, y, _ in pl]
        faces.append((flat, FLATROOF_FILL, FLATROOF_STROKE, 1.2, False))
    # roof-structure graph flattened. Vertical connections collapse to stubs in
    # plan view and carry no 2D meaning, so drop them here.
    lines = []
    for e in g["edges"]:
        meta = e[2] if len(e) > 2 and isinstance(e[2], dict) else {}
        if meta.get("component_type") == "vertical_connection":
            continue
        a = g["nodes"][e[0]]
        b = g["nodes"][e[1]]
        lines.append(((a[0], a[1], 0.0), (b[0], b[1], 0.0), GRAPH_EDGE, 1.4))
    return faces, lines


def scene_lod1(g):
    faces = [(ground_quad(g), GROUND_FILL, GROUND_STROKE, 1.0, False)]
    h = g["mid"]
    for w in walls(g["foot"], h):
        faces.append((w, WALL_RGB, (150, 144, 134), 1.0, True))
    top = [(x, y, h) for x, y in g["foot"]]
    faces.append((top, FLATROOF_FILL, FLATROOF_STROKE, 1.4, True))
    return faces, []


def scene_lod2(g):
    faces = [(ground_quad(g), GROUND_FILL, GROUND_STROKE, 1.0, False)]
    if g["eaves"] > 0.3:  # explicit walls only when the model has them
        for w in walls(g["foot"], g["eaves"]):
            faces.append((w, WALL_RGB, (150, 144, 134), 1.0, True))
    for pl in g["roof_planes"]:
        faces.append((pl, ROOF_RGB, (138, 75, 30), 1.0, True))
    lines = []
    for e in g["edges"]:
        a, b = g["nodes"][e[0]], g["nodes"][e[1]]
        lines.append((a, b, GRAPH_EDGE, 1.2))
    return faces, lines


# 2x2 grid, row-major cell order:
#     LOD0.5 | LOD2
#     LOD0   | LOD1
GRID = [scene_lod05, scene_lod2, scene_lod0, scene_lod1]
GRID_COLS = 2


# ---------------------------------------------------------------------------
# SVG rendering
# ---------------------------------------------------------------------------
def render(g, out_path: Path, building_id: str, city_name: str, proj, zexag=1.0,
           axes=True):

    # First pass: project everything across every scene to get common bounds.
    allpts = []
    scenes = []
    for fn in GRID:
        faces, lines = fn(g)
        scenes.append((faces, lines))
        for pts, *_ in faces:
            allpts += pts
        for a, b, *_ in lines:
            allpts += [a, b]
    projected = [proj(p) for p in allpts]
    minx = min(q[0] for q in projected)
    maxx = max(q[0] for q in projected)
    miny = min(q[1] for q in projected)
    maxy = max(q[1] for q in projected)
    spanx = (maxx - minx) or 1.0
    spany = (maxy - miny) or 1.0

    panel = 320          # cell width
    pad = 22
    vpad = 18            # vertical breathing room above/below content per cell
    inner = panel - 2 * pad
    scale = min(inner / spanx, inner / spany)
    draw_w = spanx * scale
    draw_h = spany * scale
    cell_h = draw_h + 2 * vpad  # cell height hugs the (wide, short) content

    rows = (len(GRID) + GRID_COLS - 1) // GRID_COLS
    grid_w = panel * GRID_COLS
    grid_h = cell_h * rows

    # Margins reserve room for the conceptual axes (left = detail, bottom = 2D->3D).
    ML = 60 if axes else 0   # left  (y-axis)
    MB = 56 if axes else 0   # bottom (x-axis)
    MT = MR = 10 if axes else 0

    def to_screen(p, col, row):
        sx, sy, _ = proj(p)
        px = (sx - minx) * scale + (panel - draw_w) / 2 + col * panel + ML
        py = (maxy - sy) * scale + vpad + row * cell_h + MT
        return px, py

    W = ML + grid_w + MR
    H = MT + grid_h + MB
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" '
        f'viewBox="0 0 {W:.0f} {H:.0f}" '
        f'font-family="Helvetica,Arial,sans-serif">',
        f'<rect width="{W:.0f}" height="{H:.0f}" fill="white"/>',
    ]
    if axes:
        AX = "#475569"          # axis colour
        x0 = ML - 14            # vertical axis sits just left of the grid
        y0 = MT + grid_h + 14   # horizontal axis sits just below the grid
        x_end = ML + grid_w
        y_top = MT + 2
        svg += [
            '<defs><marker id="arr" markerWidth="9" markerHeight="9" '
            'refX="7" refY="3" orient="auto">'
            f'<path d="M0,0 L7,3 L0,6 Z" fill="{AX}"/></marker></defs>',
            # y-axis: increasing detail, pointing up
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y_top:.1f}" '
            f'stroke="{AX}" stroke-width="1.6" marker-end="url(#arr)"/>',
            f'<text x="{x0 - 10:.1f}" y="{MT + grid_h / 2:.1f}" fill="{AX}" '
            f'font-size="14" text-anchor="middle" '
            f'transform="rotate(-90 {x0 - 10:.1f} {MT + grid_h / 2:.1f})">'
            'increasing detail</text>',
            # x-axis: 2D -> 3D, pointing right
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x_end:.1f}" y2="{y0:.1f}" '
            f'stroke="{AX}" stroke-width="1.6" marker-end="url(#arr)"/>',
            f'<text x="{ML + grid_w / 2:.1f}" y="{y0 + 26:.1f}" fill="{AX}" '
            f'font-size="14" text-anchor="middle">2D &#8594; 3D</text>',
        ]

    for idx, (faces, lines) in enumerate(scenes):
        col, row = idx % GRID_COLS, idx // GRID_COLS
        # painter's algorithm: sort faces far -> near by mean depth
        ordered = sorted(
            faces,
            key=lambda f: sum(proj(p)[2] for p in f[0]) / len(f[0]),
            reverse=True,
        )
        for pts, base, stroke, sw, shaded in ordered:
            fill = shade(base, face_normal(pts)) if shaded else base
            pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in
                            (to_screen(p, col, row) for p in pts))
            svg.append(
                f'<polygon points="{pstr}" fill="{rgb(fill)}" '
                f'stroke="{rgb(stroke)}" stroke-width="{sw}" '
                f'stroke-linejoin="round"/>'
            )
        # graph edges on top
        for a, b, lcol, lw in lines:
            ax, ay = to_screen(a, col, row)
            bx, by = to_screen(b, col, row)
            svg.append(
                f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" '
                f'stroke="{rgb(lcol)}" stroke-width="{lw}" stroke-linecap="round"/>'
            )
        # graph nodes for the graph-bearing scenes
        if lines:
            seen = set()
            for a, b, *_ in lines:
                for p in (a, b):
                    key = (round(p[0], 3), round(p[1], 3), round(p[2], 3))
                    if key in seen:
                        continue
                    seen.add(key)
                    nx, ny = to_screen(p, col, row)
                    svg.append(
                        f'<circle cx="{nx:.2f}" cy="{ny:.2f}" r="2.1" '
                        f'fill="{rgb(GRAPH_NODE)}"/>'
                    )

    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg))
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default="dataset/bergen_tt14544", type=Path)
    ap.add_argument("--building", default="207078")
    ap.add_argument("--out", default="docs/figures/lod_progression.svg", type=Path)
    ap.add_argument("--az", type=float, default=-55.0)
    ap.add_argument("--el", type=float, default=18.0)
    ap.add_argument("--zexag", type=float, default=1.8,
                    help="presentation-only height exaggeration factor")
    ap.add_argument("--no-axes", dest="axes", action="store_false",
                    help="omit the detail / 2D->3D conceptual axes")
    args = ap.parse_args()

    o, s = load_building(args.city, args.building)
    g = normalise(o, s, zexag=args.zexag)
    proj = make_projector(args.az, args.el)
    out = render(g, args.out, args.building, args.city.name.split("_")[0], proj,
                 zexag=args.zexag, axes=args.axes)
    print(f"wrote {out}  (eaves={g['eaves']:.1f}m ridge={g['ridge']:.1f}m "
          f"planes={len(g['roof_planes'])} nodes={len(g['nodes'])})")


if __name__ == "__main__":
    main()
