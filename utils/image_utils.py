#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def gradient_map(image):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().unsqueeze(0).unsqueeze(0).cuda()/4
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().unsqueeze(0).unsqueeze(0).cuda()/4
    
    grad_x = torch.cat([F.conv2d(image[i].unsqueeze(0), sobel_x, padding=1) for i in range(image.shape[0])])
    grad_y = torch.cat([F.conv2d(image[i].unsqueeze(0), sobel_y, padding=1) for i in range(image.shape[0])])
    magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2)
    magnitude = magnitude.norm(dim=0, keepdim=True)

    return magnitude

def colormap(map, cmap="turbo"):
    colors = torch.tensor(plt.cm.get_cmap(cmap).colors).to(map.device)
    map = (map - map.min()) / (map.max() - map.min())
    map = (map * 255).round().long().squeeze()
    map = colors[map].permute(2,0,1)
    return map

def render_net_image(render_pkg, render_items, render_mode, camera):
    output = render_items[render_mode].lower()
    if output == 'alpha':
        net_image = render_pkg["rend_alpha"]
    elif output == 'normal':
        net_image = render_pkg["rend_normal"]
        net_image = (net_image+1)/2
    elif output == 'depth':
        net_image = render_pkg["surf_depth"]
    elif output == 'edge':
        net_image = gradient_map(render_pkg["render"])
    elif output == 'curvature':
        net_image = render_pkg["rend_normal"]
        net_image = (net_image+1)/2
        net_image = gradient_map(net_image)
    else:
        net_image = render_pkg["render"]

    if net_image.shape[0]==1:
        net_image = colormap(net_image)
    return net_image

def apply_sharpening(image_tensor, factor=1.0, pad_mode='zero'):
    """
    Applies sharpening filter to an image tensor of shape [C, H, W] or [B, C, H, W] in [0, 1] range.
    """
    if factor <= 0.0:
        return image_tensor

    is_3d = (image_tensor.dim() == 3)
    img = image_tensor.unsqueeze(0) if is_3d else image_tensor
    channels = img.shape[1]

    kernel = torch.tensor([
        [0.0, -factor, 0.0],
        [-factor, 1.0 + 4.0 * factor, -factor],
        [0.0, -factor, 0.0]
    ], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    kernel = kernel.repeat(channels, 1, 1, 1)

    if pad_mode == 'zero':
        sharpened = F.conv2d(img, kernel, padding=1, groups=channels)
    else:
        sharpened = F.conv2d(F.pad(img, (1, 1, 1, 1), mode=pad_mode), kernel, groups=channels)
    sharpened = torch.clamp(sharpened, 0.0, 1.0)

    return sharpened.squeeze(0) if is_3d else sharpened