"""Per-splat error attribution: what is each Gaussian actually contributing, and how
much of the error does it own?

Scale is a proxy. This measures the thing scale was standing in for.

The rendered image is  I_p = sum_i w_ip * c_i   with  w_ip = alpha_ip * T_ip, the
blending weight the rasterizer already computes. Two autograd identities follow, so
none of this needs a CUDA change:

    d/dc_i  sum_p I_p                 =  sum_p w_ip                 = contribution C_i
    d/dc_i  sum_p |resid_p|.detach() * I_p =  sum_p w_ip |resid_p|  = blame B_i

From those:
    B_i / C_i    error density - the fraction of what it covers that it gets wrong.
                 This is the criterion; it separates "big and correct" from "big and wrong".
    C_i / area_i contribution per unit of geometric claim. Near zero means the splat is
                 enormous and doing nothing - invisible to training, visible in novel views.
    support_i    number of views it meaningfully contributes to. Low support + large
                 extent = unconstrained in every direction those views don't cover.

Usage (from the repo root):
    python scripts/splat_stats.py -m output/ship_eval_control --iteration 30000 --split test
    python scripts/splat_stats.py -m output/ship_eval_control --split test --save stats.npz
"""

import os
import sys
import torch
import numpy as np
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.sh_utils import eval_sh
from utils.image_utils import psnr

SUPPORT_EPS = 1e-3   # per-view contribution above which a splat counts as "supported"


def splat_colors(pc, cam):
    """Replicate the rasterizer's SH evaluation so override_color reproduces the
    normal render exactly, but as a leaf we can read gradients from."""
    shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
    dir_pp = pc.get_xyz - cam.camera_center.repeat(pc.get_features.shape[0], 1)
    dir_pp = dir_pp / dir_pp.norm(dim=1, keepdim=True)
    sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp)
    return torch.clamp_min(sh2rgb + 0.5, 0.0).detach()


@torch.enable_grad()
def accumulate(pc, cams, pipe, bg):
    n = pc.get_xyz.shape[0]
    contrib = torch.zeros(n, device="cuda")
    blame = torch.zeros(n, device="cuda")
    support = torch.zeros(n, device="cuda")

    for cam in cams:
        base = splat_colors(pc, cam)
        gt = torch.clamp(cam.original_image.cuda(), 0, 1)

        # pass 1: contribution
        col = base.clone().requires_grad_(True)
        img = render(cam, pc, pipe, bg, override_color=col)["render"]
        img.sum().backward()
        c_view = col.grad[:, 0].detach()          # identical across channels
        contrib += c_view
        support += (c_view > SUPPORT_EPS).float()

        # pass 2: blame, weighted by the residual this render actually produced
        resid = (torch.clamp(img.detach(), 0, 1) - gt).abs()
        col2 = base.clone().requires_grad_(True)
        img2 = render(cam, pc, pipe, bg, override_color=col2)["render"]
        (img2 * resid).sum().backward()
        blame += col2.grad.detach().sum(dim=1)

    return contrib, blame, support


@torch.no_grad()
def mean_psnr(pc, cams, pipe, bg):
    return float(np.mean([psnr(torch.clamp(render(c, pc, pipe, bg)["render"], 0, 1),
                               torch.clamp(c.original_image.cuda(), 0, 1)).mean().item()
                          for c in cams]))


def main():
    parser = ArgumentParser(description="Per-splat contribution / blame attribution")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", default="test", choices=["test", "train"],
                        help="which cameras to attribute against; 'test' needs an --eval run")
    parser.add_argument("--top", default=15, type=int)
    parser.add_argument("--verify", default=8, type=int,
                        help="leave-one-out check on the worst N by blame density")
    parser.add_argument("--save", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    dataset, pipe = model.extract(args), pipeline.extract(args)
    pc = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, pc, load_iteration=args.iteration, shuffle=False)
    bg = torch.tensor([1., 1., 1.] if dataset.white_background else [0., 0., 0.], device="cuda")

    cams = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    if not cams:
        raise SystemExit(f"no {args.split} cameras - was this trained with --eval?")

    extent = scene.cameras_extent
    scaling = pc.get_scaling.detach()
    size = scaling.max(dim=1).values
    area = scaling[:, 0] * scaling[:, 1]
    beta = pc.get_beta.detach().squeeze(1)
    opacity = pc.get_opacity.detach().squeeze(1)

    contrib, blame, support = accumulate(pc, cams, pipe, bg)
    density = blame / contrib.clamp_min(1e-12)
    claim = contrib / area.clamp_min(1e-12)

    n = len(size)
    print(f"\n{dataset.model_path}  |  {n} splats, {len(cams)} {args.split} views, "
          f"scene radius {extent:.3f}")
    print(f"  contribution: median {contrib.median():.4g}, zero-contribution splats "
          f"{int((contrib <= 1e-8).sum())} ({100*(contrib <= 1e-8).float().mean():.2f}%)")
    print(f"  view support: median {support.median():.0f}/{len(cams)}, "
          f"splats supported by <=1 view {int((support <= 1).sum())}")

    oversized = size > 0.1 * extent
    if oversized.any():
        print(f"\n  the {int(oversized.sum())} oversized splats (the scale heuristic's targets):")
        print(f"    median contribution {contrib[oversized].median():.4g} "
              f"vs {contrib.median():.4g} for the cloud")
        print(f"    median blame density {density[oversized].median():.4g} "
              f"vs {density.median():.4g}")
        print(f"    median view support  {support[oversized].median():.0f}/{len(cams)}")

    order = torch.argsort(blame, descending=True)[:args.top]
    print(f"\n  worst {args.top} by total blame:")
    print(f"    {'blame':>10} {'contrib':>10} {'density':>9} {'contrib/area':>13} {'supp':>8} "
          f"{'size':>9} {'beta':>7} {'opac':>6}")
    for i in order.tolist():
        print(f"    {blame[i]:>10.4g} {contrib[i]:>10.4g} {density[i]:>9.4f} "
              f"{claim[i]:>13.4g} {support[i]:>4.0f}/{len(cams):<3} {size[i]:>9.4f} "
              f"{beta[i]:>7.2f} {opacity[i]:>6.3f}")

    # Splats that deposit nothing into any training view cannot affect a training render,
    # so removing them is free by construction. This is the prune the opacity cull was
    # groping for -- it keeps low-opacity splats that are actually doing work.
    dead = contrib <= 1e-8
    thin = support <= 1
    print(f"\n  candidate prunes by contribution (vs the opacity cull's 25826 on this model):")
    print(f"    zero contribution      {int(dead.sum()):>7}  ({100*dead.float().mean():.2f}%)")
    print(f"    supported by <=1 view  {int(thin.sum()):>7}  ({100*thin.float().mean():.2f}%)")
    print(f"    either                 {int((dead|thin).sum()):>7}  "
          f"({100*(dead|thin).float().mean():.2f}%)")

    if args.verify > 0:
        base = mean_psnr(pc, cams, pipe, bg)
        saved = pc._opacity.data.clone()
        print(f"\n  leave-one-out on the {args.split} split (baseline PSNR {base:.4f}):")
        for i in order[:args.verify].tolist():
            pc._opacity.data[i] = -1e4
            d = mean_psnr(pc, cams, pipe, bg) - base
            pc._opacity.data.copy_(saved)
            print(f"    blame {blame[i]:>10.4g}  size {size[i]:>8.3f}  ->  dPSNR {d:+.4f}")

        worst = order[:args.verify]
        pc._opacity.data[worst] = -1e4
        d = mean_psnr(pc, cams, pipe, bg) - base
        pc._opacity.data.copy_(saved)
        print(f"    all {len(worst)} together                     ->  dPSNR {d:+.4f}")

        for label, mask in (("zero-contribution", dead), ("<=1-view support", thin),
                            ("oversized (scale heuristic)", oversized)):
            if mask.any():
                pc._opacity.data[mask] = -1e4
                d = mean_psnr(pc, cams, pipe, bg) - base
                pc._opacity.data.copy_(saved)
                print(f"    prune all {label:<28} ({int(mask.sum()):>6}) ->  dPSNR {d:+.4f}")

    if getattr(args, "save", None):
        np.savez(args.save, contrib=contrib.cpu().numpy(), blame=blame.cpu().numpy(),
                 density=density.cpu().numpy(), support=support.cpu().numpy(),
                 size=size.cpu().numpy(), beta=beta.cpu().numpy(),
                 opacity=opacity.cpu().numpy(), area=area.cpu().numpy(),
                 claim=claim.cpu().numpy(), extent=extent)
        print(f"\n  saved {args.save}")


if __name__ == "__main__":
    main()
