"""Score candidate prune rules: build them from TRAIN statistics only, judge them by
what they do to HELD-OUT PSNR.

A rule is only deployable if it can be evaluated during training, so every rule here
reads stats_train.npz. The scoring reads the test cameras, which is exactly the
information a rule is not allowed to use.

    python scripts/validate_prune_rule.py -m output/eval_sweep/lego
    python scripts/validate_prune_rule.py -m output/eval_sweep/lego --iteration 30000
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
from utils.image_utils import psnr


def rules(tr, extent):
    """All masks are functions of training-split statistics only."""
    c, d, s = tr["contrib"], tr["density"], tr["support"]
    size, beta, opac = tr["size"], tr["beta"], tr["opacity"]
    q = lambda a, p: float(np.percentile(a, p))

    dead = c <= 1e-8
    anom = (c > q(c, 99)) & (d < q(d, 10)) & (s < q(s, 25))
    big = size > 0.1 * extent
    return {
        "size > 0.1*extent (current heuristic)": big,
        "size > 0.05*extent":                    size > 0.05 * extent,
        "size > 0.2*extent":                     size > 0.2 * extent,
        # Does the blame statistic make the size rule safer on scenes that legitimately
        # contain large surfels? Only useful if it beats plain size somewhere.
        "size rule & density < median":          big & (d < q(d, 50)),
        "size rule & support < p25":             big & (s < q(s, 25)),
        "zero contribution":                     dead,
        "support <= 1 view":                     s <= 1,
        "anomalous (c>p99 & dens<p10 & sup<p25)": anom,
        "anomalous, loose (c>p95 & dens<p25)":   (c > q(c, 95)) & (d < q(d, 25)),
        "saturated slab (opac>.99 & beta>8 & c>p99)": (opac > 0.99) & (beta > 8) & (c > q(c, 99)),
        "size rule + zero contribution":         big | dead,
        # beta is stored raw (get_beta applies no activation), so it can cross zero.
        # exp(-0.5*rho^(beta/2)) with beta<0 inverts the kernel: transparent core,
        # opaque halo out to the culling radius.
        "beta < 0 (inverted kernel)":            beta < 0,
        "beta < 1":                              beta < 1,
        "beta < 1 or size > 0.05*extent":        (beta < 1) | (size > 0.05 * extent),
    }


@torch.no_grad()
def mean_psnr(pc, cams, pipe, bg):
    return float(np.mean([psnr(torch.clamp(render(c, pc, pipe, bg)["render"], 0, 1),
                               torch.clamp(c.original_image.cuda(), 0, 1)).mean().item()
                          for c in cams]))


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    dataset, pipe = model.extract(args), pipeline.extract(args)
    tr_path = os.path.join(dataset.model_path, "stats_train.npz")
    if not os.path.isfile(tr_path):
        raise SystemExit(f"missing {tr_path} - run splat_stats.py --split train --save first")
    tr = np.load(tr_path)

    pc = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, pc, load_iteration=args.iteration, shuffle=False)
    bg = torch.tensor([1., 1., 1.] if dataset.white_background else [0., 0., 0.], device="cuda")
    test, train = scene.getTestCameras(), scene.getTrainCameras()
    if not test:
        raise SystemExit("no test cameras - this model was not trained with --eval")

    base_te, base_tr = mean_psnr(pc, test, pipe, bg), mean_psnr(pc, train, pipe, bg)
    n = pc.get_xyz.shape[0]
    print(f"\n{dataset.model_path}  {n} splats   test PSNR {base_te:.4f}   train PSNR {base_tr:.4f}")
    print(f"\n  {'rule':<45} {'pruned':>8} {'%':>6} {'dPSNR test':>11} {'dPSNR train':>12}")
    print(f"  {'-'*45} {'-'*8} {'-'*6} {'-'*11} {'-'*12}")

    saved = pc._opacity.data.clone()
    results = {}
    for name, mask in rules(tr, float(tr["extent"])).items():
        m = torch.from_numpy(np.asarray(mask)).cuda()
        k = int(m.sum())
        if k == 0:
            print(f"  {name:<45} {0:>8} {'-':>6} {'-':>11} {'-':>12}")
            continue
        pc._opacity.data[m] = -1e4
        d_te = mean_psnr(pc, test, pipe, bg) - base_te
        d_tr = mean_psnr(pc, train, pipe, bg) - base_tr
        pc._opacity.data.copy_(saved)
        results[name] = (k, d_te, d_tr)
        print(f"  {name:<45} {k:>8} {100*k/n:>5.2f}% {d_te:>+11.4f} {d_tr:>+12.4f}")

    # Repair instead of remove: clamping beta back into a sane range keeps the splat
    # and its coverage, so it cannot open a hole the way pruning can.
    saved_beta = pc._beta.data.clone()
    print(f"\n  {'beta clamp (repair, nothing removed)':<45} {'affected':>8} {'%':>6} "
          f"{'dPSNR test':>11} {'dPSNR train':>12}")
    for lo, hi in [(1.0, 8.0), (1.0, 64.0), (0.5, 1e9)]:
        beta = pc.raw_to_beta(pc._beta.data)
        k = int(((beta < lo) | (beta > hi)).sum())
        pc.clamp_beta(lo, hi)
        d_te = mean_psnr(pc, test, pipe, bg) - base_te
        d_tr = mean_psnr(pc, train, pipe, bg) - base_tr
        pc._beta.data.copy_(saved_beta)
        print(f"  {f'clamp beta to [{lo}, {hi:g}]':<45} {k:>8} {100*k/n:>5.2f}% "
              f"{d_te:>+11.4f} {d_tr:>+12.4f}")

    if results:
        best = max(results.items(), key=lambda kv: kv[1][1])
        print(f"\n  best for held-out PSNR: {best[0]}  "
              f"({best[1][0]} splats, {best[1][1]:+.4f} dB test)")


if __name__ == "__main__":
    main()
