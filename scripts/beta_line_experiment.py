"""
Beta line-up experiment.

Builds a synthetic PLY: N identical 2D splats in a straight row along world X,
differing only in beta. Renders it from several angles.

The point of the setup: every splat gets an identical screen-space tile
footprint, because the rasterizer sizes that footprint from a hardcoded 3-sigma
cutoff that ignores beta (forward.cu, compute_aabb / getRect). Only the fill
inside that footprint depends on beta. Low beta therefore paints the whole
tile rectangle and is truncated at its edge.

    python scripts/beta_line_experiment.py --outdir output/beta_line/before
"""

import os
import sys
import math
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from gaussian_renderer import render
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.sh_utils import RGB2SH

BETAS = [0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0]
SPACING = 2.0
SPLAT_SCALE = 0.3
OPACITY = 0.99
DIST = 13.0
WIDTH, HEIGHT = 1800, 700
FOVX = math.radians(60.0)


class Pipe:
    convert_SHs_python = False
    compute_cov3D_python = False
    depth_ratio = 0.0
    debug = False


def build_gaussians(betas, sh_degree=3):
    """One splat per beta, lined up along X, lying in the world XY plane."""
    n = len(betas)
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz[:, 0] = (np.arange(n) - (n - 1) / 2.0) * SPACING

    # Identity quaternion -> splat spans local XY, normal along +Z.
    rots = np.zeros((n, 4), dtype=np.float32)
    rots[:, 0] = 1.0

    # exp is the scale activation, so store log.
    scales = np.full((n, 2), math.log(SPLAT_SCALE), dtype=np.float32)

    # sigmoid is the opacity activation, so store the logit.
    opacities = np.full((n, 1), math.log(OPACITY / (1.0 - OPACITY)), dtype=np.float32)

    # White splats read clearly against a black background.
    rgb = torch.ones((n, 3), dtype=torch.float32)
    f_dc = RGB2SH(rgb).numpy().reshape(n, 1, 3)
    f_rest = np.zeros((n, (sh_degree + 1) ** 2 - 1, 3), dtype=np.float32)

    g = GaussianModel(sh_degree)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float, device="cuda")
    g._xyz = t(xyz)
    g._features_dc = t(f_dc)
    g._features_rest = t(f_rest)
    g._opacity = t(opacities)
    g._beta = t(np.asarray(betas, dtype=np.float32).reshape(n, 1))
    g._scaling = t(scales)
    g._rotation = t(rots)
    g.active_sh_degree = 0  # DC only
    g.max_radii2D = torch.zeros(n, device="cuda")
    return g


def look_at_camera(cam_pos, target=(0.0, 0.0, 0.0)):
    """MiniCam looking at `target`, using the COLMAP x-right/y-down/z-forward frame."""
    C = np.asarray(cam_pos, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - C
    z /= np.linalg.norm(z)
    world_up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(z, world_up)) > 0.999:  # degenerate straight-down view
        world_up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, world_up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)

    R = np.stack([x, y, z], axis=1)  # camera-to-world rotation, axes as columns
    T = -R.T @ C                     # world-to-camera translation

    znear, zfar = 0.01, 100.0
    focal_x = WIDTH / (2.0 * math.tan(FOVX * 0.5))
    fovy = 2.0 * math.atan(HEIGHT / (2.0 * focal_x))

    w2c = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=FOVX, fovY=fovy).transpose(0, 1).cuda()
    return MiniCam(WIDTH, HEIGHT, fovy, FOVX, znear, zfar,
                   w2c, (w2c.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0))


def orbit_pos(azimuth_deg, elevation_deg, dist=DIST):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
            dist * math.cos(el) * math.cos(az))


VIEWS = [
    ("face_on",   0.0,  0.0),
    ("elev30",    0.0, 30.0),
    ("elev60",    0.0, 60.0),
    ("az35",     35.0, 15.0),
]


def _font(size):
    for name in ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except IOError:
            pass
    return ImageFont.load_default()


def annotate(img, betas, view_name, tag):
    draw = ImageDraw.Draw(img)
    font = _font(22)
    n = len(betas)
    for i, b in enumerate(betas):
        # Splat centres are evenly spaced in screen X on the face-on view; for
        # tilted views this is only approximate, but the ordering still holds.
        x = int(img.width * (i + 0.5) / n)
        draw.text((x, 8), f"b={b:g}", font=font, fill=(255, 220, 80),
                  anchor="ma", stroke_width=2, stroke_fill=(0, 0, 0))
    draw.text((10, img.height - 34), f"{tag}  |  {view_name}", font=_font(24),
              fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def main():
    parser = ArgumentParser()
    parser.add_argument("--outdir", default="output/beta_line/before")
    parser.add_argument("--tag", default="before fix")
    parser.add_argument("--gain", default=1.0, type=float,
                        help="brightness multiplier applied before saving, to expose faint halos")
    parser.add_argument("--betas", default="", type=str,
                        help="comma-separated beta values; defaults to the standard sweep")
    args = parser.parse_args()

    betas = [float(x) for x in args.betas.split(",")] if args.betas else BETAS

    os.makedirs(args.outdir, exist_ok=True)
    g = build_gaussians(betas)

    ply_path = os.path.join(args.outdir, "beta_line.ply")
    g.save_ply(ply_path)
    print(f"wrote {ply_path}  ({len(betas)} splats, betas {betas})")

    bg = torch.zeros(3, device="cuda")
    pipe = Pipe()

    for name, az, el in VIEWS:
        cam = look_at_camera(orbit_pos(az, el))
        with torch.no_grad():
            out = render(cam, g, pipe, bg)["render"]
        img = (out.clamp(0, 1) * args.gain).clamp(0, 1)
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        pil = annotate(Image.fromarray(arr), betas, name, args.tag)
        path = os.path.join(args.outdir, f"{name}.png")
        pil.save(path)
        print(f"  {path}")


if __name__ == "__main__":
    main()
