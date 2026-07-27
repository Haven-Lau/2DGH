import os
import torch
import sys
from scene.gaussian_model import GaussianModel
from argparse import ArgumentParser
from arguments import ModelParams

parser = ArgumentParser()
lp = ModelParams(parser)
args, _ = parser.parse_known_args()

args.sh_degree = 3
gaussians = GaussianModel(args.sh_degree)
gaussians.load_ply('output/cbd44beb_2dgh/point_cloud/iteration_17000/point_cloud.ply')

hu = gaussians.get_hermite_u
if hu.shape[1] > 1:
    print('Max c0:', torch.max(torch.abs(hu[:, 0])).item())
    print('Mean c0:', torch.mean(torch.abs(hu[:, 0])).item())
    print('Max c1:', torch.max(torch.abs(hu[:, 1])).item())
    print('Mean c1:', torch.mean(torch.abs(hu[:, 1])).item())
    if hu.shape[1] > 2:
        print('Max c2:', torch.max(torch.abs(hu[:, 2])).item())
        print('Mean c2:', torch.mean(torch.abs(hu[:, 2])).item())
