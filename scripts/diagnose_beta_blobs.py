"""Diagnose large high-beta background blobs in trained 2DGS(+beta) models.

Reads point_cloud.ply checkpoints straight from an output folder and asks:
  1. Where does beta actually go?  (unbounded / unclamped in our fork)
  2. Do the biggest splats carry anomalous beta?
  3. Does the population grow after densify_until_iter, when nothing prunes?

Usage (from the repo root):
    python scripts/diagnose_beta_blobs.py output/ship_beta_0-04_0-25 [more folders...]
    python scripts/diagnose_beta_blobs.py output/*beta*
"""

import os
import sys
import json
import math
import numpy as np
from plyfile import PlyData

# Thresholds mirroring the training-time culls we care about.
BIG_POINT_FACTOR = 0.1      # gaussian_model.densify_and_prune: scale > 0.1 * extent
OPACITY_CULL = 0.05         # arguments.OptimizationParams.opacity_cull
DENSIFY_UNTIL = 15_000      # after this, nothing prunes at all
BETA_TOPHAT = 8.0           # beta above this is >99% top-hat
BETA_NAN_RISK = 60.0        # powf(rho, beta/2-1) overflow onset in backward.cu


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_ply(path):
    """Return dict of decoded (activated) per-Gaussian attributes."""
    el = PlyData.read(path).elements[0]
    names = set(el.data.dtype.names)

    xyz = np.stack([el["x"], el["y"], el["z"]], axis=1).astype(np.float64)
    opacity_raw = np.asarray(el["opacity"], dtype=np.float64)
    beta = np.asarray(el["beta"], dtype=np.float64) if "beta" in names else None

    scale_names = sorted([n for n in names if n.startswith("scale_")],
                         key=lambda s: int(s.split("_")[-1]))
    scale_raw = np.stack([np.asarray(el[n]) for n in scale_names], axis=1).astype(np.float64)

    dc = np.stack([el["f_dc_0"], el["f_dc_1"], el["f_dc_2"]], axis=1).astype(np.float64)

    return {
        "xyz": xyz,
        "opacity": sigmoid(opacity_raw),
        "beta": beta,                       # raw: get_beta returns _beta unactivated
        "scale": np.exp(scale_raw),         # world units, [N,2] for surfels
        "rgb": np.clip(dc * 0.28209479177387814 + 0.5, 0, 1),
        "n": xyz.shape[0],
    }


def scene_norm(folder):
    """Replicate getNerfppNorm from cameras.json: (center, radius)."""
    cam_path = os.path.join(folder, "cameras.json")
    if not os.path.isfile(cam_path):
        return None, None
    with open(cam_path) as f:
        cams = json.load(f)
    centers = np.array([c["position"] for c in cams], dtype=np.float64)
    avg = centers.mean(axis=0)
    radius = np.linalg.norm(centers - avg, axis=1).max() * 1.1
    return avg, radius


def iter_checkpoints(folder):
    pc = os.path.join(folder, "point_cloud")
    if not os.path.isdir(pc):
        return []
    out = []
    for d in os.listdir(pc):
        if d.startswith("iteration_"):
            p = os.path.join(pc, d, "point_cloud.ply")
            if os.path.isfile(p):
                out.append((int(d.split("_")[1]), p))
    return sorted(out)


def pct(x, q):
    return float(np.percentile(x, q)) if x.size else float("nan")


def summarize(g, center, radius):
    """One row of population statistics."""
    beta = g["beta"]
    size = g["scale"].max(axis=1)              # largest surfel semi-axis, world units
    dist = np.linalg.norm(g["xyz"] - center, axis=1)
    big = size > BIG_POINT_FACTOR * radius     # would have been culled during densification
    visible = g["opacity"] > OPACITY_CULL

    row = {
        "n": g["n"],
        "beta_p50": pct(beta, 50), "beta_p99": pct(beta, 99),
        "beta_max": float(beta.max()), "beta_min": float(beta.min()),
        "beta_gt8": int((beta > BETA_TOPHAT).sum()),
        "beta_gt60": int((beta > BETA_NAN_RISK).sum()),
        "beta_lt1": int((beta < 1.0).sum()),
        "beta_le0": int((beta <= 0.0).sum()),
        "size_p99": pct(size, 99), "size_max": float(size.max()),
        "big": int(big.sum()),
        "big_and_visible": int((big & visible).sum()),
        "blob": int((big & visible & (beta > BETA_TOPHAT)).sum()),
        "nonfinite": int((~np.isfinite(beta)).sum() + (~np.isfinite(size)).sum()),
        "radius": radius,
        "_beta": beta, "_size": size, "_dist": dist,
        "_opacity": g["opacity"], "_xyz": g["xyz"], "_rgb": g["rgb"],
    }
    return row


def spearman(a, b):
    """Rank correlation without scipy."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    denom = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def report_scene(folder):
    ckpts = iter_checkpoints(folder)
    if not ckpts:
        print(f"  (no checkpoints in {folder})")
        return None

    center, radius = scene_norm(folder)
    print(f"\n{'='*100}\n{folder}")
    if radius is None:
        print("  no cameras.json - falling back to point-cloud centroid/extent")
    else:
        print(f"  scene radius (cameras_extent) = {radius:.3f}   "
              f"big-point cull threshold = {BIG_POINT_FACTOR * radius:.3f}")

    hdr = (f"{'iter':>7} {'N':>9} {'beta p50':>9} {'beta p99':>9} {'beta max':>9} "
           f"{'b>8':>7} {'b>60':>6} {'b<1':>7} {'size p99':>9} {'size max':>9} "
           f"{'big':>6} {'BLOBS':>6}")
    print("\n" + hdr)
    print("-" * len(hdr))

    rows = []
    for it, path in ckpts:
        g = load_ply(path)
        if g["beta"] is None:
            print(f"{it:>7}  (no beta column - not a beta model)")
            continue
        c = center if center is not None else np.median(g["xyz"], axis=0)
        r = radius if radius is not None else float(
            np.linalg.norm(g["xyz"] - c, axis=1).max())
        row = summarize(g, c, r)
        row["iter"] = it
        rows.append(row)
        mark = " *" if it > DENSIFY_UNTIL else "  "
        print(f"{it:>7}{mark}{row['n']:>7} {row['beta_p50']:>9.3f} {row['beta_p99']:>9.3f} "
              f"{row['beta_max']:>9.2f} {row['beta_gt8']:>7} {row['beta_gt60']:>6} "
              f"{row['beta_lt1']:>7} {row['size_p99']:>9.4f} {row['size_max']:>9.4f} "
              f"{row['big']:>6} {row['blob']:>6}")

    if not rows:
        return None
    print("  (* = checkpoint past densify_until_iter; no pruning happens after that)")

    last = rows[-1]
    beta, size, dist = last["_beta"], last["_size"], last["_dist"]
    opac = last["_opacity"]

    print(f"\n  correlations @ iter {last['iter']} (spearman):")
    print(f"    beta vs log(size)     {spearman(beta, np.log(size + 1e-12)):+.3f}")
    print(f"    beta vs opacity       {spearman(beta, opac):+.3f}")
    print(f"    beta vs dist-to-centre{spearman(beta, dist):+.3f}")
    print(f"    log(size) vs dist     {spearman(np.log(size + 1e-12), dist):+.3f}")

    # Conditional distributions: is high beta concentrated in the big splats?
    k = max(1, last["n"] // 100)
    big_idx = np.argsort(size)[-k:]
    print(f"\n  top 1% largest splats (n={k}) vs population:")
    print(f"    beta   median {np.median(beta[big_idx]):8.3f}  vs {np.median(beta):8.3f}")
    print(f"    opacity median{np.median(opac[big_idx]):8.3f}  vs {np.median(opac):8.3f}")
    print(f"    dist   median {np.median(dist[big_idx]):8.3f}  vs {np.median(dist):8.3f}"
          f"   (scene radius {last['radius']:.3f})")

    hi = beta > BETA_TOPHAT
    if hi.sum():
        print(f"\n  the beta>{BETA_TOPHAT:g} population (n={int(hi.sum())}):")
        print(f"    size   median {np.median(size[hi]):8.4f}  vs {np.median(size):8.4f}")
        print(f"    opacity median{np.median(opac[hi]):8.3f}  vs {np.median(opac):8.3f}")
        print(f"    dist   median {np.median(dist[hi]):8.3f}  vs {np.median(dist):8.3f}")

    # Worst offenders: big, opaque, far out. Rank by screen-relevant footprint.
    score = size * opac
    order = np.argsort(score)[::-1][:15]
    print(f"\n  top 15 offenders by (size x opacity) @ iter {last['iter']}:")
    print(f"    {'size':>9} {'beta':>8} {'opac':>6} {'dist/R':>7} {'rgb':>17}  xyz")
    for i in order:
        rgb = last["_rgb"][i]
        print(f"    {size[i]:>9.4f} {beta[i]:>8.3f} {opac[i]:>6.3f} "
              f"{dist[i]/last['radius']:>7.2f} "
              f"({rgb[0]:.2f},{rgb[1]:.2f},{rgb[2]:.2f})  "
              f"[{last['_xyz'][i][0]:+.2f} {last['_xyz'][i][1]:+.2f} {last['_xyz'][i][2]:+.2f}]")

    return rows


def quat_to_normal(q):
    """2DGS surfel normal = third column of R(q). q is (r,x,y,z), unnormalized."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([2 * (x * z + r * y),
                     2 * (y * z - r * x),
                     1 - 2 * (x * x + y * y)], axis=1)


def deep_dive(folder, top_n=10):
    """Why are the giants invisible to training but visible in novel views?"""
    ckpts = iter_checkpoints(folder)
    if not ckpts:
        return
    it, path = ckpts[-1]
    el = PlyData.read(path).elements[0]
    names = set(el.data.dtype.names)

    xyz = np.stack([el["x"], el["y"], el["z"]], axis=1).astype(np.float64)
    scale = np.exp(np.stack([el["scale_0"], el["scale_1"]], axis=1).astype(np.float64))
    quat = np.stack([el[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    opacity_raw = np.asarray(el["opacity"], dtype=np.float64)
    beta = np.asarray(el["beta"], dtype=np.float64) if "beta" in names else np.full(len(xyz), np.nan)

    with open(os.path.join(folder, "cameras.json")) as f:
        cams = json.load(f)
    cam_pos = np.array([c["position"] for c in cams], dtype=np.float64)
    cam_rot = np.array([c["rotation"] for c in cams], dtype=np.float64)   # C2W
    W, H = cams[0]["width"], cams[0]["height"]
    fx, fy = cams[0]["fx"], cams[0]["fy"]

    size = scale.max(axis=1)
    order = np.argsort(size)[::-1][:top_n]
    normals = quat_to_normal(quat[order])

    print(f"\n{'='*100}\n{folder}  @ iter {it} - anatomy of the {top_n} largest splats "
          f"({len(cams)} cameras)\n")
    print(f"  {'scale_0':>9} {'scale_1':>9} {'aniso':>7} {'beta':>7} {'opac_raw':>9} "
          f"{'|cos| med':>10} {'|cos| max':>10} {'in-view %':>10} {'lit %':>7}")
    for k, i in enumerate(order):
        d = xyz[i] - cam_pos
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cosang = np.abs(d @ normals[k])                      # 0 = perfectly edge-on

        p_cam = np.einsum("cij,cj->ci", cam_rot.transpose(0, 2, 1), xyz[i] - cam_pos)
        z = p_cam[:, 2]
        u = fx * p_cam[:, 0] / np.where(z != 0, z, 1e-9) + W / 2
        v = fy * p_cam[:, 1] / np.where(z != 0, z, 1e-9) + H / 2
        in_view = (z > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        lit = in_view & (cosang > 0.05)

        print(f"  {scale[i,0]:>9.4f} {scale[i,1]:>9.4f} "
              f"{scale[i].max()/max(scale[i].min(),1e-12):>7.1f} {beta[i]:>7.2f} "
              f"{opacity_raw[i]:>9.2f} {np.median(cosang):>10.4f} {cosang.max():>10.4f} "
              f"{100*in_view.mean():>9.1f}% {100*lit.mean():>6.1f}%")

    # Are the giants one degenerate cluster or independent accidents?
    pts = xyz[order]
    c = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - c)
    print(f"\n  giant-set geometry: centroid [{c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}]  "
          f"singular values {sv[0]:.3f} / {sv[1]:.3f} / {sv[2]:.3f}")
    print(f"    -> {'COPLANAR (a slab)' if sv[2] < 0.05 * sv[0] else 'not coplanar'};"
          f" plane normal [{vt[2][0]:+.2f} {vt[2][1]:+.2f} {vt[2][2]:+.2f}]")
    align = np.abs(normals @ normals[0])
    print(f"    normal agreement with largest: median {np.median(align):.3f}, "
          f"min {align.min():.3f}")
    print(f"    median |cos| to camera rig for the whole giant set: "
          f"{np.median([np.abs(((xyz[i]-cam_pos)/np.linalg.norm(xyz[i]-cam_pos,axis=1,keepdims=True)) @ normals[k]).mean() for k, i in enumerate(order)]):.4f}")


def main(folders):
    all_rows = {}
    for folder in folders:
        folder = folder.rstrip("/")
        rows = report_scene(folder)
        if rows:
            all_rows[os.path.basename(folder)] = rows

    if len(all_rows) > 1:
        print(f"\n{'='*100}\nCROSS-SCENE: growth of the blob population "
              f"across the densify_until_iter={DENSIFY_UNTIL} boundary\n")
        print(f"{'scene':<28} {'iter':>7} {'N':>9} {'beta>8':>8} {'big':>7} {'BLOBS':>7} {'beta max':>9}")
        print("-" * 78)
        for name, rows in all_rows.items():
            for r in rows:
                print(f"{name:<28} {r['iter']:>7} {r['n']:>9} {r['beta_gt8']:>8} "
                      f"{r['big']:>7} {r['blob']:>7} {r['beta_max']:>9.2f}")
            print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [os.path.join("output", d) for d in sorted(os.listdir("output"))
                if "beta" in d]
    main(args)
