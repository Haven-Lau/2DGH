import os
import torch
import sys
from scene import Scene
from scene.gaussian_model import GaussianModel
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_renderer import render

parser = ArgumentParser(description='Check Hermite Gradient')
lp = ModelParams(parser)
op = OptimizationParams(parser)
pp = PipelineParams(parser)
args, _ = parser.parse_known_args()

args.source_path = '/home/nero/code/real-ty/recordings/dl3dv_sample/cbd44beb04f9c98f2d2c5affff89a6e0a72c25f1aa0c6f660fbd9e4d26702f8b/colmap'
args.model_path = 'output/cbd44beb_2dgh'
args.images = 'images_2'
args.sh_degree = 3

gaussians = GaussianModel(args.sh_degree)
gaussians.load_ply(os.path.join(args.model_path, 'point_cloud/iteration_15000/point_cloud.ply'))

scene = Scene(args, gaussians, load_iteration=15000, shuffle=False)
gaussians.training_setup(op.extract(args))
gaussians.active_hermite_rank = 1  
gaussians.activate_hermite_lr(1e-3)

viewpoint_cam = scene.getTrainCameras()[0]
bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
background = torch.tensor(bg_color, dtype=torch.float32, device='cuda')

render_pkg = render(viewpoint_cam, gaussians, pp.extract(args), background)
image = render_pkg['render']
gt_image = viewpoint_cam.original_image.cuda()

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()
    
Ll1 = l1_loss(image, gt_image)
Ll1.backward()

h_grad = gaussians._hermite_u.grad
if h_grad is not None:
    print(f'\nHermite_U rank 1 grad mean abs: {h_grad[:, 1].abs().mean().item():.8e}, max: {h_grad[:, 1].abs().max().item():.8e}')
else:
    print(f'\nHermite_U has NO gradients!')

o_grad = gaussians._opacity.grad
print(f'Opacity grad mean abs: {o_grad.abs().mean().item():.8e}, max: {o_grad.abs().max().item():.8e}')
