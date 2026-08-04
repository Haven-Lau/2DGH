"""Strip runaway needle splats out of an already-trained PLY. No retraining, no GPU.

Nothing prunes after densify_until_iter, so late-training checkpoints accumulate
enormous high-aspect-ratio surfels. This removes them post hoc.

    python scripts/prune_giants.py output/ship_beta_0-04_0-25/point_cloud/iteration_30000/point_cloud.ply
    python scripts/prune_giants.py <ply> --size-factor 0.1 --aniso 50 --out cleaned.ply

Scene extent is read from the run's cameras.json (same definition training uses), so
point at a PLY inside an output folder and the thresholds match the training-time cull.
"""

import os
import sys
import json
import argparse
import numpy as np
from plyfile import PlyData, PlyElement


def find_cameras_json(ply_path):
    """Walk up from point_cloud/iteration_N/point_cloud.ply to the run folder."""
    d = os.path.dirname(os.path.abspath(ply_path))
    for _ in range(4):
        cand = os.path.join(d, "cameras.json")
        if os.path.isfile(cand):
            return cand
        d = os.path.dirname(d)
    return None


def scene_radius(ply_path):
    cam = find_cameras_json(ply_path)
    if cam is None:
        return None
    with open(cam) as f:
        cams = json.load(f)
    centers = np.array([c["position"] for c in cams], dtype=np.float64)
    return float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max() * 1.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("--out", default=None, help="default: <input>_pruned.ply")
    ap.add_argument("--size-factor", type=float, default=0.1,
                    help="cull if max scale > factor * scene radius (training uses 0.1)")
    ap.add_argument("--aniso", type=float, default=0.0,
                    help="cull if scale ratio exceeds this (0 = off)")
    ap.add_argument("--extent", type=float, default=None,
                    help="override scene radius instead of reading cameras.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ply = PlyData.read(args.ply)
    el = ply.elements[0]
    n = len(el.data)

    scale_names = sorted([p.name for p in el.properties if p.name.startswith("scale_")],
                         key=lambda s: int(s.split("_")[-1]))
    scale = np.exp(np.stack([np.asarray(el[s]) for s in scale_names], axis=1).astype(np.float64))
    smax, smin = scale.max(axis=1), scale.min(axis=1)

    extent = args.extent if args.extent is not None else scene_radius(args.ply)
    if extent is None:
        print("! no cameras.json found and no --extent given; falling back to the 99.9th "
              "percentile of splat size as a scale reference")
        extent = float(np.percentile(smax, 99.9)) * 10

    mask = np.zeros(n, dtype=bool)
    if args.size_factor > 0:
        big = smax > args.size_factor * extent
        mask |= big
        print(f"  oversized (> {args.size_factor} x {extent:.3f} = "
              f"{args.size_factor * extent:.3f}): {int(big.sum())}")
    if args.aniso > 0:
        needle = (smax / np.maximum(smin, 1e-12)) > args.aniso
        mask |= needle
        print(f"  anisotropy > {args.aniso:g}:1: {int(needle.sum())}")

    print(f"\n{args.ply}\n  {n} splats -> removing {int(mask.sum())} "
          f"({100 * mask.mean():.4f}%), keeping {n - int(mask.sum())}")
    if mask.any():
        print(f"  largest removed: {smax[mask].max():.3f}   "
              f"largest kept: {smax[~mask].max():.3f}")

    if args.dry_run or not mask.any():
        if not mask.any():
            print("  nothing to prune")
        return

    out = args.out or args.ply.replace(".ply", "_pruned.ply")
    kept = el.data[~mask]
    PlyData([PlyElement.describe(kept, "vertex")]).write(out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
