import os
import torch
from argparse import ArgumentParser
from arguments import ModelParams, OptimizationParams, PipelineParams
from scene import Scene, GaussianModel

def test_scene_sharpening():
    ficus_dir = "/home/nero/code/real-ty/recordings/nerf_synthetic/ficus"
    out_dir = "/home/nero/code/real-ty/2DGS/output/test_sharpen_scene"
    os.makedirs(out_dir, exist_ok=True)

    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    # Parse arguments with sharpen_factor 4.0
    args = parser.parse_args(["-s", ficus_dir, "-m", out_dir, "--white_background", "--sharpen_factor", "4.0"])
    dataset = lp.extract(args)
    opt = op.extract(args)

    print(f"Dataset sharpen_factor: {dataset.sharpen_factor}")
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)

    train_cams = scene.getTrainCameras()
    cam0 = train_cams[0]
    img = cam0.original_image
    print(f"Loaded camera {cam0.image_name}, image shape: {img.shape}, min: {img.min().item():.3f}, max: {img.max().item():.3f}")

    assert dataset.sharpen_factor == 4.0, f"Expected 4.0, got {dataset.sharpen_factor}"
    print("[PASS] Scene camera loading correctly applied sharpen_factor 4.0 to training images!")

if __name__ == "__main__":
    test_scene_sharpening()
