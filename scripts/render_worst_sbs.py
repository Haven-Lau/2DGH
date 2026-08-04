"""Render GT | render | abs-error side-by-sides for the worst-scoring views of a
trained 2DGS model, scored with nerfbaselines' exact metric implementations
(sRGB-uint8 quantized PSNR / dm-pix SSIM / AlexNet LPIPS).

Takes a --ply path (inside a standard <model_path>/point_cloud/iteration_N/point_cloud.ply
layout) and derives model_path + iteration from it, then loads cfg_args from
model_path for the renderer's pipeline/model params (sh_degree, images, resolution,
white_background, sharpen_factor, border_pad_mode, ...). --source_path overrides the
training data path recorded in cfg_args, in case the recordings dir has moved.

Ranks over the held-out test split (--eval runs). If the model has no test split
(trained without --eval), falls back to all views and prints a warning.

Usage (from the repo root):
    python scripts/render_worst_sbs.py \
        --ply output/lego_test/point_cloud/iteration_20000/point_cloud.ply \
        --source_path /home/nero/code/real-ty/recordings/nerf_synthetic/lego \
        --psnr --ssim -n 5 --outdir worst_sbs/lego_test_20k
"""
import os
import sys
import json
import argparse

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "_vendor"))

import numpy as np
import torch
from PIL import Image, ImageDraw

from arguments import ModelParams, PipelineParams
from scene import Scene
from gaussian_renderer import render, GaussianModel
from nerfbaselines import metrics as nbm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply", required=True,
                   help="Path to <model_path>/point_cloud/iteration_N/point_cloud.ply")
    p.add_argument("--source_path", required=True,
                   help="Path to the training data (colmap/nerf_synthetic scene dir). "
                        "Overrides the source_path recorded in cfg_args.")
    p.add_argument("--psnr", action="store_true", help="Rank worst offenders by PSNR (ascending)")
    p.add_argument("--ssim", action="store_true", help="Rank worst offenders by SSIM (ascending)")
    p.add_argument("-n", type=int, default=5, help="Number of worst offenders to render (default 5)")
    p.add_argument("--outdir", required=True, help="Output directory for side-by-side renders")
    p.add_argument("--white_background", action="store_true", default=None,
                   help="Override white_background (default: use cfg_args)")
    args = p.parse_args()
    if not args.psnr and not args.ssim:
        p.error("specify at least one of --psnr / --ssim")
    return args


def resolve_model(ply_path):
    ply_path = os.path.abspath(ply_path)
    iter_dir = os.path.dirname(ply_path)              # .../point_cloud/iteration_N
    pc_dir = os.path.dirname(iter_dir)                 # .../point_cloud
    model_path = os.path.dirname(pc_dir)                # model dir
    iter_name = os.path.basename(iter_dir)
    if not iter_name.startswith("iteration_"):
        raise ValueError(f"Expected .../point_cloud/iteration_N/point_cloud.ply, got {ply_path}")
    iteration = int(iter_name.split("_")[1])
    return model_path, iteration


def load_cfg_args(model_path):
    from argparse import Namespace
    cfg_path = os.path.join(model_path, "cfg_args")
    with open(cfg_path) as f:
        return eval(f.read(), {"Namespace": Namespace})


def to_uint8_float(t):
    a = (t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return a, a.astype(np.float32) / 255.0


def draw_panel(name, gt8, pred8, err8, psnr, ssim, lpips):
    PAD, BAR = 8, 34
    H, W = gt8.shape[:2]
    strip = Image.new("RGB", (W * 3 + PAD * 2, H + BAR), (255, 255, 255))
    for k, im in enumerate((gt8, pred8, err8)):
        strip.paste(Image.fromarray(im), (k * (W + PAD), BAR))
    d = ImageDraw.Draw(strip)
    d.text((2, 4), f"{name}  GT", fill=(0, 0, 0))
    d.text((2, 18), f"PSNR {psnr:.3f}  SSIM {ssim:.4f}  LPIPS {lpips:.4f}", fill=(0, 0, 0))
    d.text((W + PAD + 2, 4), "render", fill=(0, 0, 0))
    d.text((2 * (W + PAD) + 2, 4), "abs error (x3 gain)", fill=(0, 0, 0))
    return strip


def contact_sheet(panels, out_path):
    if not panels:
        return
    PAD = 8
    w = max(p.width for p in panels)
    h = sum(p.height for p in panels) + PAD * (len(panels) - 1)
    sheet = Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height + PAD
    sheet.save(out_path)
    return out_path


def main():
    args = parse_args()
    model_path, iteration = resolve_model(args.ply)
    cfg = load_cfg_args(model_path)

    parser = argparse.ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    ns = parser.parse_args([])
    for k, v in vars(cfg).items():
        setattr(ns, k, v)
    ns.source_path = args.source_path
    ns.model_path = model_path
    if args.white_background is not None:
        ns.white_background = args.white_background

    dataset, pipe = model.extract(ns), pipeline.extract(ns)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                      dtype=torch.float32, device="cuda")

    test_cams = scene.getTestCameras()
    cams = test_cams if test_cams else scene.getTrainCameras()
    if not test_cams:
        print("WARNING: model has no test split (trained without --eval); "
              "ranking over ALL views instead of a holdout.", file=sys.stderr)

    print(f"model_path={model_path}  iteration={iteration}  #gaussians={gaussians.get_xyz.shape[0]}  "
          f"#views={len(cams)} ({'test' if test_cams else 'all'})")

    per_image = []
    for cam in cams:
        with torch.no_grad():
            pred = render(cam, gaussians, pipe, bg)["render"].clamp(0, 1)
        gt = cam.original_image.cuda().clamp(0, 1)
        p8, pf = to_uint8_float(pred)
        g8, gf = to_uint8_float(gt)
        mse = nbm.mse(pf[None], gf[None])
        rec = {
            "name": cam.image_name,
            "psnr": float(nbm.psnr(mse)[0]),
            "ssim": float(nbm.ssim(gf[None], pf[None])[0]),
            "lpips": float(np.asarray(nbm.lpips(gf[None], pf[None])).reshape(-1)[0]),
        }
        rec["_gt8"], rec["_pred8"] = g8, p8
        per_image.append(rec)
        print(f"  {cam.image_name:16s} psnr={rec['psnr']:.3f} ssim={rec['ssim']:.4f} lpips={rec['lpips']:.4f}",
              flush=True)

    summary = {}
    for k in ("psnr", "ssim", "lpips"):
        vals = [r[k] for r in per_image]
        summary[k] = {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                      "min": float(np.min(vals)), "max": float(np.max(vals))}
    print("\nSummary over", len(per_image), "views:")
    for k, s in summary.items():
        print(f"  {k:6s} mean={s['mean']:.4f} median={s['median']:.4f} min={s['min']:.4f} max={s['max']:.4f}")

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump({"model_path": model_path, "iteration": iteration, "split": "test" if test_cams else "all",
                   "summary": summary,
                   "per_image": [{k: v for k, v in r.items() if not k.startswith("_")} for r in per_image]},
                   f, indent=2)

    metrics_to_run = [m for m, on in (("psnr", args.psnr), ("ssim", args.ssim)) if on]
    for metric in metrics_to_run:
        worst = sorted(per_image, key=lambda r: r[metric])[: args.n]
        sub = os.path.join(args.outdir, f"worst_by_{metric}")
        os.makedirs(sub, exist_ok=True)
        panels = []
        for r in worst:
            err = np.abs(r["_pred8"].astype(np.float32) - r["_gt8"].astype(np.float32)) / 255.0
            err8 = np.clip(err.mean(-1) * 3 * 255, 0, 255).astype(np.uint8)
            err8 = np.stack([err8] * 3, -1)
            strip = draw_panel(r["name"], r["_gt8"], r["_pred8"], err8, r["psnr"], r["ssim"], r["lpips"])
            out = os.path.join(sub, f"{r['name']}_sbs.png")
            strip.save(out)
            panels.append(strip)
            print(f"[worst {metric}] {r['name']} psnr={r['psnr']:.3f} ssim={r['ssim']:.4f} -> {out}")
        sheet_path = contact_sheet(panels, os.path.join(sub, f"worst_{args.n}_{metric}_contact_sheet.png"))
        if sheet_path:
            print(f"  contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
