"""Build a synthetic PLY of identical splats differing only in beta, and render it.

The kernel in forward.cu is G = exp(-0.5 * rho^(beta/2)), i.e. exp(-0.5 * r^beta) in
Mahalanobis radius r. beta=2 is the standard Gaussian; beta -> large is a top hat,
beta < 1 is a cusp. Everything else about these splats (scale, opacity, colour,
orientation) is held constant so the render shows the kernel shape alone.

Usage:
    python beta_lineup.py                       # build PLY + render all views
    python beta_lineup.py --betas 0.5 2 8 32    # custom lineup
"""
import math
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData, PlyElement

from gaussian_renderer import render
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.sh_utils import RGB2SH

DEFAULT_BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0]


class Pipe:
    convert_SHs_python = False
    compute_cov3D_python = False
    depth_ratio = 0.0
    debug = False


def build_ply(path, betas, radius, spacing, opacity, sh_degree=3):
    """One splat per beta, in a row along +X, all facing +Z."""
    n = len(betas)
    xs = (np.arange(n) - (n - 1) / 2.0) * spacing

    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz[:, 0] = xs
    normals = np.zeros((n, 3), dtype=np.float32)

    # Uniform white; DC-only SH so the colour is view independent.
    rgb = torch.full((n, 3), 0.85)
    f_dc = RGB2SH(rgb).numpy().astype(np.float32)              # (n, 3), one coeff per channel
    f_rest = np.zeros((n, 3 * ((sh_degree + 1) ** 2 - 1)), dtype=np.float32)

    # Raw (pre-activation) values: opacity is sigmoid, scale is exp, beta is raw.
    opacities = np.full((n, 1), math.log(opacity / (1 - opacity)), dtype=np.float32)
    betas_arr = np.array(betas, dtype=np.float32).reshape(n, 1)
    scale = np.full((n, 2), math.log(radius), dtype=np.float32)
    rotation = np.zeros((n, 4), dtype=np.float32)
    rotation[:, 0] = 1.0                                        # identity quat -> disc in the XY plane

    attrs = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    attrs += [f'f_dc_{i}' for i in range(3)]
    attrs += [f'f_rest_{i}' for i in range(f_rest.shape[1])]
    attrs += ['opacity', 'beta', 'scale_0', 'scale_1', 'rot_0', 'rot_1', 'rot_2', 'rot_3']

    data = np.concatenate([xyz, normals, f_dc, f_rest, opacities, betas_arr, scale, rotation], axis=1)
    elements = np.empty(n, dtype=[(a, 'f4') for a in attrs])
    elements[:] = list(map(tuple, data))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)
    return xs


def make_camera(elev_deg, dist, width, height, fov_deg, uid):
    """Orbit about the X axis (the axis the splats are lined up on), looking at the origin."""
    t = math.radians(elev_deg)
    center = np.array([0.0, dist * math.sin(t), dist * math.cos(t)])

    forward = -center / np.linalg.norm(center)
    right = np.array([1.0, 0.0, 0.0])
    down = np.cross(forward, right)

    R = np.stack([right, down, forward], axis=1)                # camera-to-world rotation
    T = -R.T @ center                                           # world-to-view translation

    fov = math.radians(fov_deg)
    return Camera(colmap_id=uid, R=R, T=T, FoVx=fov, FoVy=fov,
                  image=torch.zeros(3, height, width), gt_alpha_mask=None,
                  image_name=f"elev{elev_deg:g}", uid=uid)


def annotate(img, cam, xs, betas, elev_deg):
    """Label each splat with its beta at its projected pixel position."""
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, img.size[1] // 45))
        big = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, img.size[1] // 35))
    except IOError:
        font = big = ImageFont.load_default()

    P = cam.full_proj_transform.cpu().numpy()
    W, H = img.size
    for x, b in zip(xs, betas):
        clip = np.array([x, 0.0, 0.0, 1.0]) @ P
        if clip[3] <= 0:
            continue
        ndc = clip[:3] / clip[3]
        px = (ndc[0] + 1) * W / 2
        py = (ndc[1] + 1) * H / 2
        draw.text((px, py - H * 0.13), f"b={b:g}", font=font, fill=(255, 230, 120),
                  anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))

    draw.text((12, 10), f"elevation {elev_deg:g} deg", font=big, fill=(255, 255, 255),
              stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def main():
    ap = ArgumentParser()
    ap.add_argument("--betas", type=float, nargs="+", default=DEFAULT_BETAS)
    ap.add_argument("--out_dir", default="output/beta_lineup")
    ap.add_argument("--radius", type=float, default=0.4)
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--opacity", type=float, default=0.95)
    ap.add_argument("--dist", type=float, default=9.0)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--res", type=int, default=1000)
    ap.add_argument("--elevations", type=float, nargs="+", default=[0, 30, 60, 80, 89])
    args = ap.parse_args()

    ply_path = os.path.join(args.out_dir, "beta_lineup.ply")
    xs = build_ply(ply_path, args.betas, args.radius, args.spacing, args.opacity)
    print(f"wrote {len(args.betas)} splats -> {ply_path}")

    gaussians = GaussianModel(3)
    gaussians.load_ply(ply_path)
    print("betas in model:", gaussians.get_beta.flatten().tolist())

    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")
    img_dir = os.path.join(args.out_dir, "renders")
    os.makedirs(img_dir, exist_ok=True)

    for i, elev in enumerate(args.elevations):
        cam = make_camera(elev, args.dist, args.res, args.res, args.fov, i)
        with torch.no_grad():
            out = render(cam, gaussians, pipe, bg)["render"]
        arr = (out.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img = annotate(Image.fromarray(arr), cam, xs, args.betas, elev)
        path = os.path.join(img_dir, f"elev_{int(elev):02d}.png")
        img.save(path)
        print("rendered", path)


if __name__ == "__main__":
    main()
