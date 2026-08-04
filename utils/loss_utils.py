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
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def contrast_edge_loss(network_output, gt, eps=1e-6, pad_mode='zero'):
    """
    Computes contrast-weighted edge loss between rendered image and ground truth.
    Supports [C, H, W] or [B, C, H, W] tensors.
    """
    if network_output.dim() == 3:
        img1 = network_output.unsqueeze(0)
        img2 = gt.unsqueeze(0)
    else:
        img1 = network_output
        img2 = gt

    channel = img1.size(1)
    
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=img1.device).view(1, 1, 3, 3) / 4.0
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=img1.device).view(1, 1, 3, 3) / 4.0

    sobel_x = sobel_x.repeat(channel, 1, 1, 1)
    sobel_y = sobel_y.repeat(channel, 1, 1, 1)

    if pad_mode == 'zero':
        # Original behaviour. Note this invents an edge all the way around the frame
        # wherever the image is non-zero at the border - measured at 37-50x the interior
        # edge magnitude on a white background, and contrast_weight then up-weights it.
        grad1_x = F.conv2d(img1, sobel_x, padding=1, groups=channel)
        grad1_y = F.conv2d(img1, sobel_y, padding=1, groups=channel)
        grad2_x = F.conv2d(img2, sobel_x, padding=1, groups=channel)
        grad2_y = F.conv2d(img2, sobel_y, padding=1, groups=channel)
    else:
        p1 = F.pad(img1, (1, 1, 1, 1), mode=pad_mode)
        p2 = F.pad(img2, (1, 1, 1, 1), mode=pad_mode)
        grad1_x = F.conv2d(p1, sobel_x, groups=channel)
        grad1_y = F.conv2d(p1, sobel_y, groups=channel)
        grad2_x = F.conv2d(p2, sobel_x, groups=channel)
        grad2_y = F.conv2d(p2, sobel_y, groups=channel)

    mag1 = torch.sqrt(grad1_x ** 2 + grad1_y ** 2 + eps)
    mag2 = torch.sqrt(grad2_x ** 2 + grad2_y ** 2 + eps)

    # Weight edge magnitude loss by target contrast (local gradient strength relative to mean)
    contrast_weight = mag2 / (mag2.mean() + eps)
    loss_mag = (torch.abs(mag1 - mag2) * contrast_weight).mean()
    loss_grad = (torch.abs(grad1_x - grad2_x) + torch.abs(grad1_y - grad2_y)).mean()

    return loss_mag + loss_grad


