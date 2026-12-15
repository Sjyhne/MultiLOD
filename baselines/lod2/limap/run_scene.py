"""Run LIMAP on a MultiLOD-exported scene (triangulation or COPC-guided)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
_LIMAP_ROOT = _REPO_ROOT / "third_party" / "limap"


def _default_cfg(mode: str, detector: str) -> Path:
    if mode == "geometry_guided":
        name = "default_cpu.yaml" if detector == "lsd" else "default.yaml"
        return _LIMAP_ROOT / "cfgs" / "geometry_guided_line_reconstruction" / name
    name = "default_cpu.yaml" if detector == "lsd" else "default.yaml"
    return _LIMAP_ROOT / "cfgs" / "structure_triangulation" / name


def run_triangulation(
    *,
    model_path: Path,
    image_path: Path,
    output_dir: Path,
    config_file: Path,
    max_image_dim: int | None,
    extra_args: list[str],
) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "limap.cli.automatic_point_line_triangulation",
        "-m",
        str(model_path),
        "-i",
        str(image_path),
        "-o",
        str(output_dir),
        "-c",
        str(config_file),
    ]
    if max_image_dim is not None:
        cmd.extend(["--max_image_dim", str(max_image_dim)])
    cmd.extend(extra_args)
    print("Running:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    # Ensure LIMAP can resolve relative config base_config_file paths.
    env["PYTHONPATH"] = (
        str(_LIMAP_ROOT / "src")
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    subprocess.check_call(cmd, cwd=str(_LIMAP_ROOT), env=env)
    return output_dir / "final_model"


def run_geometry_guided(
    *,
    model_path: Path,
    image_path: Path,
    output_dir: Path,
    depth_dir: Path,
    config_file: Path,
    max_image_dim: int | None,
    n_visible_views: int,
    skip_exists: bool,
) -> Path:
    """COPC-depth guided line reconstruction (no dense SfM rebuild)."""
    from dacite import Config, from_dict
    import pycolmap
    import limap.runners
    import limap.util.config as cfgutils
    import limap.estimators.bundle_adjustment as ba

    sys.path.insert(0, str(_HERE))
    from copc_support import make_depth_readers

    # LIMAP YAML base_config_file paths are relative to the limap repo root.
    prev_cwd = Path.cwd()
    os.chdir(_LIMAP_ROOT)
    try:
        cfg = cfgutils.load_config(
            str(config_file),
            default_path=str(
                _LIMAP_ROOT
                / "cfgs"
                / "geometry_guided_line_reconstruction"
                / "default.yaml"
            ),
        )
    finally:
        os.chdir(prev_cwd)
    cfg["output_dir"] = str(output_dir)
    if max_image_dim is not None:
        cfg["max_image_dim"] = max_image_dim
    cfg["n_visible_views"] = n_visible_views
    cfg["skip_exists"] = skip_exists
    # Tiny MultiLOD smoke scenes rarely have 4+ views; relax merge threshold.
    if "n_neighbors" not in cfg or cfg.get("n_neighbors", 100) > 20:
        cfg["n_neighbors"] = 20
    recon = pycolmap.Reconstruction(str(model_path))
    id_to_name = {int(i): img.name for i, img in recon.images.items()}
    depth_readers = make_depth_readers(depth_dir, id_to_name)

    BAOptions = ba.PointLineBundleAdjustmentOptions
    options = from_dict(
        data_class=limap.runners.GeometryGuidedLineReconstructionOptions,
        data=cfg,
        config=Config(strict=False, cast=[Path], type_hooks={BAOptions: BAOptions}),
    )
    # Property returns a deepcopy — assign back so cache_file sticks.
    fit_opts = options.fitting
    fit_opts.cache_file = Path(output_dir) / "fitted_lines3d.npy"
    options.fitting = fit_opts
    # Aerial COPC-guided fits are often single-view; loosen 3D linker a bit.
    merge_opts = options.merging
    merge_opts.linker3d_options.th_angle = 15.0
    merge_opts.linker3d_options.th_overlap = 0.001
    merge_opts.linker3d_options.score_th = 0.25
    options.merging = merge_opts

    out = limap.runners.line_reconstruction_with_depth_maps(
        options,
        Path(image_path),
        Path(model_path),
        Path(output_dir),
        depth_readers,
    )
    return Path(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run LIMAP on an exported MultiLOD scene")
    p.add_argument(
        "--scene-dir",
        type=Path,
        required=True,
        help="Directory from export_scene.py (images/, sparse/, optional depth/)",
    )
    p.add_argument(
        "--mode",
        choices=("triangulation", "geometry_guided"),
        default="geometry_guided",
        help=(
            "geometry_guided uses COPC depth (preferred when surface-class "
            "COPC is available). triangulation runs automatic_point_line_triangulation."
        ),
    )
    p.add_argument(
        "--detector",
        choices=("lsd", "deeplsd"),
        default="deeplsd",
        help="2D line detector (deeplsd preferred for aerial; lsd = CPU fallback)",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--config-file", type=Path, default=None)
    p.add_argument("--max-image-dim", type=int, default=1600)
    p.add_argument(
        "--n-visible-views",
        type=int,
        default=1,
        help=(
            "Min views for a kept 3D line after merging. Use 1 for COPC "
            "geometry-guided smoke (per-view depth lifts); 2+ for triangulation."
        ),
    )
    p.add_argument("--skip-exists", action="store_true")
    p.add_argument(
        "--cuda-device",
        type=str,
        default=None,
        help="Sets CUDA_VISIBLE_DEVICES (prefer 5/6/7 on cair-gpu15)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    scene = args.scene_dir.resolve()
    images = scene / "images"
    sparse = scene / "sparse"
    depth = scene / "depth"
    if not images.is_dir() or not sparse.is_dir():
        raise SystemExit(f"Scene missing images/ or sparse/: {scene}")

    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)

    out = (args.output_dir or (scene / f"limap_{args.mode}_{args.detector}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Resolve before runners chdir into third_party/limap (relative --config-file
    # would otherwise be reinterpreted against that tree).
    cfg = (args.config_file or _default_cfg(args.mode, args.detector)).resolve()
    if not cfg.is_file():
        raise SystemExit(f"Config not found: {cfg}")

    summary: dict[str, Any] = {
        "scene_dir": str(scene),
        "mode": args.mode,
        "detector": args.detector,
        "config_file": str(cfg),
        "copc_depth_used": False,
    }

    if args.mode == "geometry_guided":
        if not depth.is_dir():
            raise SystemExit(
                "geometry_guided requires depth/ from export_scene.py "
                "(surface-class COPC). Re-export without --no-copc, or use "
                "--mode triangulation."
            )
        final = run_geometry_guided(
            model_path=sparse,
            image_path=images,
            output_dir=out,
            depth_dir=depth,
            config_file=cfg,
            max_image_dim=args.max_image_dim,
            n_visible_views=args.n_visible_views,
            skip_exists=args.skip_exists,
        )
        summary["copc_depth_used"] = True
        summary["final_model"] = str(final)
    else:
        final = run_triangulation(
            model_path=sparse,
            image_path=images,
            output_dir=out,
            config_file=cfg,
            max_image_dim=args.max_image_dim,
            extra_args=[
                f"--_image_description.line_detection.detector_method={args.detector}",
                f"--n_visible_views={args.n_visible_views}",
            ],
        )
        summary["final_model"] = str(final)
        # Note whether COPC points were seeded into the sparse model.
        meta_path = sparse / "multilod_export_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            summary["colmap_seeded_points3d"] = meta.get("n_points3d", 0)

    (out / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
