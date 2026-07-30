import torch
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from scene import Scene
from arguments import ModelParams, PipelineParams, OptimizationParams
from argparse import ArgumentParser

def test_beta_grad():
    print("Testing beta gradient flow on real scene...")
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # Set mock dataset path
    args = parser.parse_args(["-s", "/home/nero/code/real-ty/recordings/nerf_synthetic/chair"])
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)
    
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    
    cam = scene.getTrainCameras()[0]
    bg = torch.ones(3, device="cuda")
    render_pkg = render(cam, gaussians, pipe, bg)
    img = render_pkg["render"]
    
    gt = cam.original_image.cuda()
    loss = (img - gt).square().sum()
    loss.backward()
    
    beta_grad = gaussians._beta.grad
    print("Radii max:", render_pkg["radii"].max().item())
    print("Beta grad shape:", beta_grad.shape if beta_grad is not None else None)
    print("Beta grad mean:", beta_grad.abs().mean().item() if beta_grad is not None else None)
    print("Beta grad min/max:", beta_grad.min().item() if beta_grad is not None else None, beta_grad.max().item() if beta_grad is not None else None)
    
    if beta_grad is not None and beta_grad.abs().sum() > 0:
        print("\nSUCCESS: Beta parameter is receiving NON-ZERO gradients!")
    else:
        print("\nFAILURE: Beta parameter is NOT receiving gradients!")

if __name__ == "__main__":
    test_beta_grad()
