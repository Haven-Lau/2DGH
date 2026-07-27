import os
import sys
import math
import time
import io
import queue
import threading
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# Async Visualization Worker Thread & Global State
# ==============================================================================
LATEST_VIS_IMAGE_JPEG = None
VIS_LOCK = threading.Lock()
VIS_QUEUE = queue.Queue(maxsize=1)

STATS_LOG = {
    'iter': [],
    'loss_std': [],
    'loss_sub': [],
    'psnr_std': [],
    'psnr_sub': [],
    'ssim_std': [],
    'ssim_sub': [],
    'active_neg_count': [],
    'active_pos_count': [],
    'mean_beta': [],
}

def vis_worker_func():
    global LATEST_VIS_IMAGE_JPEG
    while True:
        try:
            data = VIS_QUEUE.get(timeout=1.0)
            if data is None:
                break
            (target_img, std_render, sub_render, means_pos, means_neg_all, neg_active, pos_active, betas, iteration, loss_std, loss_sub, psnr_std, psnr_sub, ssim_std_val, ssim_sub_val, n_std_active) = data
            
            jpeg_bytes = generate_vis_frame_internal(
                target_img, std_render, sub_render, means_pos, means_neg_all, neg_active, pos_active, betas,
                iteration, loss_std, loss_sub, psnr_std, psnr_sub, ssim_std_val, ssim_sub_val, n_std_active
            )
            with VIS_LOCK:
                LATEST_VIS_IMAGE_JPEG = jpeg_bytes
            VIS_QUEUE.task_done()
        except queue.Empty:
            continue

VIS_THREAD = threading.Thread(target=vis_worker_func, daemon=True)
VIS_THREAD.start()

class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global LATEST_VIS_IMAGE_JPEG
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Dynamic Subtractive Super-Gaussian vs Standard 2DGS</title>
                <meta http-equiv="refresh" content="1">
                <style>
                    body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
                    h1 { color: #38bdf8; text-align: center; margin-bottom: 5px; }
                    .subtitle { text-align: center; color: #94a3b8; font-size: 0.95em; margin-bottom: 20px; }
                    .container { display: flex; flex-direction: column; align-items: center; gap: 20px; }
                    .card { background-color: #1e293b; border-radius: 12px; padding: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); text-align: center; }
                    img { max-width: 100%; border-radius: 8px; border: 1px solid #334155; }
                    .legend { display: flex; justify-content: center; gap: 15px; margin-top: 10px; font-weight: bold; }
                    .slot0 { color: #ef4444; } .slot1 { color: #a855f7; } .slot2 { color: #ec4899; } .slot3 { color: #f97316; }
                </style>
            </head>
            <body>
                <h1>Dynamic Subtractive Super-Gaussian vs 2DGS</h1>
                <div class="subtitle">Fully Unconstrained Dynamic Splat Growth for Standard 2DGS & Subtractive Model</div>
                <div class="legend">
                    <span>Pos Center: <span style="color:#10b981">Green</span></span> |
                    <span>Sub 0: <span class="slot0">Red</span></span> |
                    <span>Sub 1: <span class="slot1">Purple</span></span> |
                    <span>Sub 2: <span class="slot2">Pink</span></span> |
                    <span>Sub 3: <span class="slot3">Orange</span></span>
                </div>
                <div class="container">
                    <div class="card">
                        <img src="/live_frame.jpg" id="vis_frame" alt="Live Optimization View">
                    </div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        elif self.path == '/live_frame.jpg':
            with VIS_LOCK:
                img_data = LATEST_VIS_IMAGE_JPEG
            if img_data is not None:
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                self.end_headers()
                self.wfile.write(img_data)
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return

def start_visualization_server(port=8080):
    server = HTTPServer(('0.0.0.0', port), DashboardHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[Visualizer] Dashboard live at http://localhost:{port}")
    return server

# ==============================================================================
# Fast Structural Similarity (SSIM) Metric Implementation
# ==============================================================================
def compute_ssim_tensor(img1, img2, window_size=11):
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2
    
    img1 = img1.unsqueeze(0)
    img2 = img2.unsqueeze(0)
    
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size//2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

# ==============================================================================
# Analytical 2x2 Matrix Inversion
# ==============================================================================
def fast_inv_cov_2x2(Cov):
    a = Cov[:, 0, 0]
    b = Cov[:, 0, 1]
    c = Cov[:, 1, 0]
    d = Cov[:, 1, 1]
    det = a * d - b * c + 1e-6
    inv_det = 1.0 / det
    
    row0 = torch.stack([d * inv_det, -b * inv_det], dim=-1)
    row1 = torch.stack([-c * inv_det, a * inv_det], dim=-1)
    return torch.stack([row0, row1], dim=-2)

# ==============================================================================
# Scenic Target Generator (Mountain Silhouette, Sunset Sun, Sky & Clouds)
# ==============================================================================
def create_synthetic_target(shape_type='scenic', size=256, device='cuda'):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, size, device=device),
        torch.linspace(-1, 1, size, device=device),
        indexing='ij'
    )
    img = torch.zeros(size, size, 3, device=device)

    if shape_type == 'scenic':
        sky_t = (y + 1.0) * 0.5
        r_sky = 0.15 + 0.8 * sky_t
        g_sky = 0.10 + 0.4 * torch.sin(sky_t * math.pi)
        b_sky = 0.45 * (1.0 - sky_t)
        img = torch.stack([r_sky, g_sky, b_sky], dim=-1)

        r_sun = torch.sqrt((x - 0.2)**2 + (y + 0.2)**2)
        sun_mask = r_sun <= 0.25
        img[sun_mask] = torch.tensor([1.0, 0.85, 0.25], device=device)

        m1 = -0.35 + 0.45 * torch.abs(torch.sin(3.5 * (x + 0.6))) - 0.2 * (x + 0.6)**2
        m2 = -0.25 + 0.55 * torch.abs(torch.cos(2.8 * (x - 0.2)))
        mountain_height = torch.maximum(m1, m2)
        mountain_mask = y >= mountain_height
        
        m_color = torch.tensor([0.08, 0.06, 0.12], device=device)
        img[mountain_mask] = m_color

        c1 = ((x + 0.5)**2 / 0.12 + (y + 0.6)**2 / 0.02) <= 1.0
        c2 = ((x - 0.4)**2 / 0.15 + (y + 0.75)**2 / 0.025) <= 1.0
        cloud_mask = (c1 | c2) & (~mountain_mask)
        img[cloud_mask] = torch.tensor([0.95, 0.75, 0.82], device=device)

    return img.permute(2, 0, 1)

# ==============================================================================
# Dynamic Standard 2D Gaussian Model (Grows & Densifies Dynamically!)
# ==============================================================================
class Standard2DGaussians(nn.Module):
    def __init__(self, max_primitives=200, init_primitives=20, target_img=None, img_size=256, device='cuda'):
        super().__init__()
        self.max_primitives = max_primitives
        self.img_size = img_size
        self.device = device

        y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, img_size, device=device),
            torch.linspace(-1, 1, img_size, device=device),
            indexing='ij'
        )
        self.register_buffer('pts', torch.stack([x_grid, y_grid], dim=-1))

        if target_img is not None:
            mask = (target_img.sum(dim=0) > 0.05)
            y_coords, x_coords = torch.where(mask)
            if len(y_coords) > 0:
                indices = torch.randint(0, len(y_coords), (max_primitives,), device=device)
                init_x = (x_coords[indices].float() / (img_size - 1)) * 2.0 - 1.0
                init_y = (y_coords[indices].float() / (img_size - 1)) * 2.0 - 1.0
                means_init = torch.stack([init_x, init_y], dim=-1)
            else:
                means_init = torch.rand(max_primitives, 2, device=device) * 1.6 - 0.8
        else:
            means_init = torch.rand(max_primitives, 2, device=device) * 1.6 - 0.8

        self.means = nn.Parameter(means_init)
        self.log_scales = nn.Parameter(torch.full((max_primitives, 2), -1.5, device=device))
        self.rotations = nn.Parameter(torch.rand(max_primitives, device=device) * 2 * math.pi)
        self.raw_opacities = nn.Parameter(torch.full((max_primitives,), 0.5, device=device))
        self.raw_colors = nn.Parameter(torch.rand(max_primitives, 3, device=device))

        active_mask = torch.zeros(max_primitives, dtype=torch.bool, device=device)
        active_mask[:init_primitives] = True
        self.register_buffer('active', active_mask)

    def render(self):
        H = W = self.img_size
        scales = torch.exp(self.log_scales.clamp(-3.5, 1.0))
        opacities = torch.sigmoid(self.raw_opacities)
        colors = torch.sigmoid(self.raw_colors)

        cos_r = torch.cos(self.rotations)
        sin_r = torch.sin(self.rotations)
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r, cos_r], dim=-1)
        ], dim=-2)

        S = torch.diag_embed(scales)
        M = torch.bmm(R, S)
        Cov = torch.bmm(M, M.transpose(-1, -2)) + 1e-5 * torch.eye(2, device=self.device).unsqueeze(0)
        Cov_inv = fast_inv_cov_2x2(Cov)

        diff = self.pts.unsqueeze(2) - self.means.view(1, 1, self.max_primitives, 2)
        diff_reshaped = diff.view(-1, self.max_primitives, 2)
        mahalanobis = torch.sum(diff_reshaped.unsqueeze(-2) * torch.matmul(diff_reshaped.unsqueeze(-2), Cov_inv.unsqueeze(0)), dim=-1).squeeze(-1).view(H, W, self.max_primitives)

        densities = opacities.view(1, 1, -1) * torch.exp(-0.5 * torch.clamp(mahalanobis, min=0.0))
        active_mask = self.active.view(1, 1, -1)
        densities = torch.where(active_mask, densities, torch.zeros_like(densities))

        comp_img = torch.zeros(H, W, 3, device=self.device)
        accum_alpha = torch.zeros(H, W, 1, device=self.device)

        for i in range(self.max_primitives):
            alpha = densities[:, :, i:i+1].clamp(0, 0.99)
            weight = alpha * (1.0 - accum_alpha)
            comp_img = comp_img + weight * colors[i]
            accum_alpha = accum_alpha + weight

        return comp_img.permute(2, 0, 1)

    def adaptive_densify(self, current_render, target_img):
        with torch.no_grad():
            error_map = torch.abs(current_render - target_img).mean(dim=0)
            max_err, max_idx = torch.max(error_map.view(-1), dim=0)
            if max_err < 0.05:
                return

            inactive = torch.where(~self.active)[0]
            if len(inactive) > 0:
                idx = inactive[0]
                H, W = self.img_size, self.img_size
                py = max_idx // W
                px = max_idx % W

                self.means[idx] = torch.tensor([(px.float() / (W - 1)) * 2.0 - 1.0, (py.float() / (H - 1)) * 2.0 - 1.0], device=self.device)
                self.raw_colors[idx] = target_img[:, py, px]
                self.log_scales[idx] = torch.tensor([-1.8, -1.8], device=self.device)
                self.raw_opacities[idx] = 1.0
                self.active[idx] = True

# ==============================================================================
# Subtractive Super-Gaussian Model
# ==============================================================================
class SubtractiveGeneralizedExponential2D(nn.Module):
    def __init__(self, max_pos_primitives=40, max_sub_per_pos=4, init_pos_primitives=12, target_img=None, img_size=256, device='cuda', learnable_beta=True, initial_beta=2.0):
        super().__init__()
        self.max_pos = max_pos_primitives
        self.max_sub = max_sub_per_pos
        self.img_size = img_size
        self.device = device
        self.learnable_beta = learnable_beta

        y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, img_size, device=device),
            torch.linspace(-1, 1, img_size, device=device),
            indexing='ij'
        )
        self.register_buffer('pts', torch.stack([x_grid, y_grid], dim=-1))

        if target_img is not None:
            mask = (target_img.sum(dim=0) > 0.05)
            y_coords, x_coords = torch.where(mask)
            if len(y_coords) > 0:
                indices = torch.randint(0, len(y_coords), (max_pos_primitives,), device=device)
                init_x = (x_coords[indices].float() / (img_size - 1)) * 2.0 - 1.0
                init_y = (y_coords[indices].float() / (img_size - 1)) * 2.0 - 1.0
                means_init = torch.stack([init_x, init_y], dim=-1)
            else:
                means_init = torch.rand(max_pos_primitives, 2, device=device) * 1.6 - 0.8
        else:
            means_init = torch.rand(max_pos_primitives, 2, device=device) * 1.6 - 0.8

        self.means_pos = nn.Parameter(means_init)
        
        init_scales = torch.full((max_pos_primitives, 2), -1.5, device=device)
        init_scales[::2, 0] = -0.7
        init_scales[1::2, 1] = -0.7
        self.log_scales_pos = nn.Parameter(init_scales)

        self.rotations = nn.Parameter(torch.rand(max_pos_primitives, device=device) * 2 * math.pi)
        self.raw_opacities_pos = nn.Parameter(torch.full((max_pos_primitives,), 2.5, device=device))
        self.raw_colors = nn.Parameter(torch.rand(max_pos_primitives, 3, device=device))

        init_raw_beta = float(np.log(np.exp(initial_beta - 1.0) - 1.0 + 1e-5)) if initial_beta > 1.0 else 0.0
        if learnable_beta:
            self.raw_betas = nn.Parameter(torch.full((max_pos_primitives,), init_raw_beta, device=device))
        else:
            self.register_buffer('raw_betas', torch.full((max_pos_primitives,), init_raw_beta, device=device))

        self.offset_local_x = nn.Parameter(torch.rand(max_pos_primitives, max_sub_per_pos, device=device) * 1.6 - 0.8)
        self.offset_local_y = nn.Parameter(torch.rand(max_pos_primitives, max_sub_per_pos, device=device) * 1.6 - 0.8)
        self.raw_scale_ratio_neg = nn.Parameter(torch.full((max_pos_primitives, max_sub_per_pos, 2), 1.735, device=device))
        self.raw_opacities_neg = nn.Parameter(torch.full((max_pos_primitives, max_sub_per_pos), 2.0, device=device))

        pos_act = torch.zeros(max_pos_primitives, dtype=torch.bool, device=device)
        pos_act[:init_pos_primitives] = True
        neg_act = torch.zeros(max_pos_primitives, max_sub_per_pos, dtype=torch.bool, device=device)
        neg_act[:init_pos_primitives, :2] = True

        self.register_buffer('pos_active', pos_act)
        self.register_buffer('neg_active', neg_act)

    def get_betas(self):
        return F.softplus(self.raw_betas) + 1.0

    def evaluate_generalized_kernel_fast(self, mahalanobis, opacity, betas):
        scaled_m = 0.5 * torch.clamp(mahalanobis, min=0.0, max=40.0)
        b = betas.view(1, 1, -1)
        power_term = torch.pow(scaled_m + 1e-7, b)
        return opacity.view(1, 1, -1) * torch.exp(-power_term)

    def render(self, return_primitives_info=False):
        H = W = self.img_size

        scales_pos = torch.exp(self.log_scales_pos.clamp(-3.8, 1.0))
        opacities_pos = torch.sigmoid(self.raw_opacities_pos)
        colors = torch.sigmoid(self.raw_colors) * 0.85 + 0.15
        betas = self.get_betas()

        cos_r = torch.cos(self.rotations)
        sin_r = torch.sin(self.rotations)
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r, cos_r], dim=-1)
        ], dim=-2)

        S_pos = torch.diag_embed(scales_pos)
        M_pos = torch.bmm(R, S_pos)
        Cov_pos = torch.bmm(M_pos, M_pos.transpose(-1, -2)) + 1e-5 * torch.eye(2, device=self.device).unsqueeze(0)
        Cov_pos_inv = fast_inv_cov_2x2(Cov_pos)

        diff_pos = self.pts.unsqueeze(2) - self.means_pos.view(1, 1, self.max_pos, 2)
        diff_pos_flat = diff_pos.view(-1, self.max_pos, 2)
        m_pos = torch.sum(diff_pos_flat.unsqueeze(-2) * torch.matmul(diff_pos_flat.unsqueeze(-2), Cov_pos_inv.unsqueeze(0)), dim=-1).squeeze(-1).view(H, W, self.max_pos)
        
        densities_pos = self.evaluate_generalized_kernel_fast(m_pos, opacities_pos, betas)
        pos_active_mask = self.pos_active.view(1, 1, -1)
        densities_pos = torch.where(pos_active_mask, densities_pos, torch.zeros_like(densities_pos))

        total_sub_density = torch.zeros(H, W, self.max_pos, device=self.device)
        means_neg_all = torch.zeros(self.max_pos, self.max_sub, 2, device=self.device)

        for k in range(self.max_sub):
            off_loc = torch.stack([self.offset_local_x[:, k], self.offset_local_y[:, k]], dim=-1)
            off_world = torch.bmm(R, (off_loc * scales_pos).unsqueeze(-1)).squeeze(-1)
            means_neg_k = self.means_pos + off_world
            means_neg_all[:, k] = means_neg_k.detach()

            scale_ratios_neg_k = torch.sigmoid(self.raw_scale_ratio_neg[:, k]) * 0.75 + 0.15
            scales_neg_k = scales_pos * scale_ratios_neg_k
            opacities_neg_k = torch.sigmoid(self.raw_opacities_neg[:, k])

            S_neg_k = torch.diag_embed(scales_neg_k)
            M_neg_k = torch.bmm(R, S_neg_k)
            Cov_neg_k = torch.bmm(M_neg_k, M_neg_k.transpose(-1, -2)) + 1e-5 * torch.eye(2, device=self.device).unsqueeze(0)
            Cov_neg_k_inv = fast_inv_cov_2x2(Cov_neg_k)

            diff_neg_k = self.pts.unsqueeze(2) - means_neg_k.view(1, 1, self.max_pos, 2)
            diff_neg_k_flat = diff_neg_k.view(-1, self.max_pos, 2)
            m_neg_k = torch.sum(diff_neg_k_flat.unsqueeze(-2) * torch.matmul(diff_neg_k_flat.unsqueeze(-2), Cov_neg_k_inv.unsqueeze(0)), dim=-1).squeeze(-1).view(H, W, self.max_pos)
            
            d_neg_k = self.evaluate_generalized_kernel_fast(m_neg_k, opacities_neg_k, betas)
            
            slot_k_active = (self.neg_active[:, k] & self.pos_active).view(1, 1, -1)
            d_neg_k_eff = torch.where(slot_k_active, d_neg_k, torch.zeros_like(d_neg_k))
            total_sub_density = total_sub_density + d_neg_k_eff

        diff_density = densities_pos - total_sub_density
        paired_opacities = torch.clamp(diff_density, min=0.0)

        comp_img = torch.zeros(H, W, 3, device=self.device)
        accum_alpha = torch.zeros(H, W, 1, device=self.device)

        for i in range(self.max_pos):
            alpha = paired_opacities[:, :, i:i+1].clamp(0, 0.99)
            weight = alpha * (1.0 - accum_alpha)
            comp_img = comp_img + weight * colors[i]
            accum_alpha = accum_alpha + weight

        ret_img = comp_img.permute(2, 0, 1)

        if return_primitives_info:
            return ret_img, self.means_pos.detach(), means_neg_all, self.neg_active.detach(), betas.detach(), self.pos_active.detach(), m_pos.detach()
        return ret_img

    def compute_regularization_loss(self):
        op_neg = torch.sigmoid(self.raw_opacities_neg)
        bimodal_penalty = torch.mean(op_neg * (1.0 - op_neg))
        scales_pos = torch.exp(self.log_scales_pos.clamp(-3.8, 1.0))
        scale_coverage_reward = -0.01 * torch.mean(scales_pos)
        return 0.01 * bimodal_penalty + scale_coverage_reward

    def split_large_primitive(self, parent_idx, reset_subs=True):
        with torch.no_grad():
            inactive_indices = torch.where(~self.pos_active)[0]
            if len(inactive_indices) == 0:
                return False

            child_idx = inactive_indices[0]

            scales = torch.exp(self.log_scales_pos[parent_idx])
            major_axis = 0 if scales[0] > scales[1] else 1
            major_val = scales[major_axis]

            cos_r = math.cos(self.rotations[parent_idx].item())
            sin_r = math.sin(self.rotations[parent_idx].item())
            dir_vec = torch.tensor([cos_r, sin_r] if major_axis == 0 else [-sin_r, cos_r], device=self.device)

            offset = 0.5 * major_val * dir_vec

            self.means_pos[parent_idx] = self.means_pos[parent_idx] + offset
            self.log_scales_pos[parent_idx, major_axis] = math.log(major_val / 1.6)

            self.means_pos[child_idx] = self.means_pos[parent_idx] - 2.0 * offset
            self.log_scales_pos[child_idx] = self.log_scales_pos[parent_idx].clone()
            self.rotations[child_idx] = self.rotations[parent_idx].clone()
            self.raw_opacities_pos[child_idx] = self.raw_opacities_pos[parent_idx].clone()
            self.raw_colors[child_idx] = self.raw_colors[parent_idx].clone()
            self.raw_betas[child_idx] = self.raw_betas[parent_idx].clone()

            if reset_subs:
                self.raw_opacities_neg[parent_idx] = 2.0
                self.raw_opacities_neg[child_idx] = 2.0

            self.pos_active[child_idx] = True
            self.neg_active[child_idx, 0] = True
            print(f"[Interior Error Splitter] Split Spanning Kernel #{parent_idx.item()} into Child Kernel #{child_idx.item()}!")
            return True

    def adaptive_interior_error_split(self, m_pos, current_render, target_img):
        with torch.no_grad():
            error_map = torch.abs(current_render - target_img).mean(dim=0)
            scales_max = torch.exp(self.log_scales_pos).max(dim=-1)[0]

            active_indices = torch.where(self.pos_active)[0]
            for p_idx in active_indices:
                if scales_max[p_idx] > 0.08:
                    support_mask = (m_pos[:, :, p_idx] <= 2.0)
                    if support_mask.any():
                        mean_interior_err = error_map[support_mask].mean().item()
                        ops_sub = torch.sigmoid(self.raw_opacities_neg[p_idx])
                        half_opacity_stuck = ((ops_sub > 0.3) & (ops_sub < 0.7) & self.neg_active[p_idx]).any().item()

                        if mean_interior_err > 0.06 or half_opacity_stuck:
                            self.split_large_primitive(p_idx, reset_subs=True)

            fg_target_mask = (target_img.sum(dim=0) > 0.05)
            fg_error = torch.where(fg_target_mask, error_map, torch.zeros_like(error_map))

            max_err, max_idx = torch.max(fg_error.view(-1), dim=0)
            if max_err < 0.07:
                return

            H, W = self.img_size, self.img_size
            py = max_idx // W
            px = max_idx % W

            err_x = (px.float() / (W - 1)) * 2.0 - 1.0
            err_y = (py.float() / (H - 1)) * 2.0 - 1.0
            err_pos = torch.tensor([err_x, err_y], device=self.device)

            inactive_pos = torch.where(~self.pos_active)[0]
            if len(inactive_pos) > 0:
                idx = inactive_pos[0]
                self.means_pos[idx] = err_pos
                self.raw_colors[idx] = target_img[:, py, px]
                self.log_scales_pos[idx] = torch.tensor([-1.2, -2.5], device=self.device)
                self.raw_opacities_pos[idx] = 2.5
                self.pos_active[idx] = True
                self.neg_active[idx, 0] = True
                print(f"[Dynamic Spawner] Spawned Primitive #{idx.item()} at ({px.item()}, {py.item()})")

    def prune_useless_primitives(self, opacity_threshold=0.01):
        with torch.no_grad():
            opacities_pos = torch.sigmoid(self.raw_opacities_pos)
            to_prune = (opacities_pos < opacity_threshold) & self.pos_active

            if to_prune.any():
                self.pos_active[to_prune] = False
                self.neg_active[to_prune] = False
                print(f"[Gentle Pruner] Pruned {to_prune.sum().item()} near-zero opacity primitives.")

# ==============================================================================
# Helper Visualization Generator
# ==============================================================================
def safe_int_coord(val, max_val):
    if np.isnan(val) or np.isinf(val):
        return 0
    return int(np.clip((val + 1.0) * 0.5 * max_val, 0, max_val - 1))

SUB_SLOT_COLORS_BGR = [
    (0, 0, 255),    # Slot 0 = Red
    (180, 0, 180),  # Slot 1 = Purple
    (255, 105, 180),# Slot 2 = Pink
    (0, 140, 255),  # Slot 3 = Orange
]

def generate_vis_frame_internal(target_img, std_render, sub_render, means_pos, means_neg_all, neg_active, pos_active, betas, iteration, loss_std, loss_sub, psnr_std, psnr_sub, ssim_std_val, ssim_sub_val, n_std_active):
    target_np = (target_img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    std_np = (std_render.permute(1, 2, 0).detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    sub_np = (sub_render.permute(1, 2, 0).detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    diff = np.abs(sub_np.astype(float) - target_np.astype(float)).mean(axis=2).astype(np.uint8)
    diff_colored = cv2.applyColorMap(diff * 4, cv2.COLORMAP_JET)

    vector_map = sub_np.copy()
    H, W, _ = vector_map.shape
    for i in range(len(means_pos)):
        if pos_active[i]:
            px = safe_int_coord(means_pos[i, 0].item(), W)
            py = safe_int_coord(means_pos[i, 1].item(), H)
            cv2.circle(vector_map, (px, py), 4, (0, 255, 0), -1)
            
            for k in range(means_neg_all.shape[1]):
                if neg_active[i, k]:
                    nx = safe_int_coord(means_neg_all[i, k, 0].item(), W)
                    ny = safe_int_coord(means_neg_all[i, k, 1].item(), H)
                    
                    slot_color = SUB_SLOT_COLORS_BGR[k % len(SUB_SLOT_COLORS_BGR)]
                    cv2.circle(vector_map, (nx, ny), 3, slot_color, -1)
                    cv2.line(vector_map, (px, py), (nx, ny), slot_color, 1, cv2.LINE_AA)

    active_betas = betas[pos_active]
    mean_b = active_betas.mean().item() if len(active_betas) > 0 else 2.0
    active_pos_count = pos_active.sum().item()
    total_active_subs = (neg_active & pos_active.unsqueeze(-1)).sum().item()
    total_sub_prims = active_pos_count + total_active_subs

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor='#0f172a')
    for ax in axes.ravel():
        ax.set_facecolor('#0f172a')
        ax.axis('off')

    axes[0, 0].imshow(cv2.cvtColor(target_np, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Ground Truth (Scenic Sunset & Mountain Ridge)", color='#38bdf8', fontsize=12, fontweight='bold')

    # DYNAMIC UNCONSTRAINED STANDARD 2DGS ACTIVE COUNT DISPLAYED LIVE
    axes[0, 1].imshow(cv2.cvtColor(std_np, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Standard 2DGS ({n_std_active} Active Splats)\nSSIM: {ssim_std_val:.4f} | PSNR: {psnr_std:.2f} dB", color='#f43f5e', fontsize=12, fontweight='bold')

    # SUBTRACIVE PRIMITIVE COUNT DISPLAYED LIVE
    axes[0, 2].imshow(cv2.cvtColor(sub_np, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title(f"Subtractive Super-Gaussian ({active_pos_count} Pos + {total_active_subs} Sub = {total_sub_prims} Total)\nSSIM: {ssim_sub_val:.4f} | PSNR: {psnr_sub:.2f} dB", color='#10b981', fontsize=12, fontweight='bold')

    axes[1, 0].imshow(cv2.cvtColor(diff_colored, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Subtractive Error Heatmap", color='#94a3b8', fontsize=11)

    axes[1, 1].imshow(cv2.cvtColor(vector_map, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("Subtractor Slots (Red=0, Purple=1, Pink=2, Orange=3)", color='#eab308', fontsize=11)

    ax_curve = axes[1, 2]
    ax_curve.axis('on')
    ax_curve.tick_params(colors='#94a3b8')
    for spine in ax_curve.spines.values():
        spine.set_color('#334155')

    if len(STATS_LOG['iter']) > 0:
        ax_curve.plot(STATS_LOG['iter'], STATS_LOG['ssim_std'], label=f'Standard 2DGS SSIM ({n_std_active})', color='#f43f5e', linewidth=2)
        ax_curve.plot(STATS_LOG['iter'], STATS_LOG['ssim_sub'], label=f'Subtractive SSIM ({total_sub_prims})', color='#10b981', linewidth=2)
        ax_curve.set_xlabel('Iteration', color='#94a3b8')
        ax_curve.set_ylabel('SSIM Score', color='#94a3b8')
        ax_curve.set_title(f"SSIM Structural Convergence (Iter {iteration})", color='#38bdf8', fontsize=11)
        ax_curve.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', loc='lower right')

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='jpg', dpi=100, facecolor='#0f172a')
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

# ==============================================================================
# Main Optimization & Benchmark Routine
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Unconstrained Dynamic Subtractive vs 2DGS Benchmark")
    parser.add_argument("--shape", type=str, default="scenic", choices=["scenic", "grid_2x2", "slits_and_holes"])
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--max_pos", type=int, default=40)
    parser.add_argument("--max_sub", type=int, default=4)
    parser.add_argument("--init_pos", type=int, default=12)
    parser.add_argument("--init_beta", type=float, default=2.0)
    parser.add_argument("--learnable_beta", action="store_true", default=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Dynamic Benchmark] Operating on device: {device}")
    print(f"[Dynamic Benchmark] Standard 2DGS and Subtractive models both densify dynamically!")

    start_visualization_server(port=args.port)

    target = create_synthetic_target(shape_type=args.shape, size=args.resolution, device=device)

    # Standard 2DGS starts with 20 splats and grows dynamically up to 200 max!
    std_model = Standard2DGaussians(max_primitives=200, init_primitives=20, target_img=target, img_size=args.resolution, device=device)
    sub_model = SubtractiveGeneralizedExponential2D(
        max_pos_primitives=args.max_pos,
        max_sub_per_pos=args.max_sub,
        init_pos_primitives=args.init_pos,
        target_img=target,
        img_size=args.resolution,
        device=device,
        learnable_beta=args.learnable_beta,
        initial_beta=args.init_beta
    )

    opt_std = torch.optim.Adam(std_model.parameters(), lr=0.015)
    
    param_groups = [
        {'params': [sub_model.means_pos, sub_model.rotations, sub_model.raw_opacities_pos, sub_model.raw_colors], 'lr': 0.015},
        {'params': [sub_model.log_scales_pos], 'lr': 0.035},
        {'params': [sub_model.offset_local_x, sub_model.offset_local_y, sub_model.raw_scale_ratio_neg], 'lr': 0.03},
        {'params': [sub_model.raw_opacities_neg], 'lr': 0.04}
    ]
    if args.learnable_beta:
        param_groups.append({'params': [sub_model.raw_betas], 'lr': 0.01})

    opt_sub = torch.optim.Adam(param_groups)

    print("\n" + "="*110)
    print(f"{'Iter':<6} | {'Std SSIM':<10} | {'Sub SSIM':<10} | {'Std PSNR':<10} | {'Sub PSNR':<10} | {'Std Prims':<10} | {'Sub Pos Prims':<14} | {'Sub Active Subs':<15}")
    print("="*110)

    start_time = time.time()

    for i in range(1, args.iterations + 1):
        opt_std.zero_grad()
        std_render = std_model.render()
        loss_std = F.mse_loss(std_render, target)
        loss_std.backward()
        opt_std.step()

        opt_sub.zero_grad()
        sub_render, means_pos, means_neg_all, neg_active, betas, pos_active, m_pos = sub_model.render(return_primitives_info=True)
        img_loss_sub = F.mse_loss(sub_render, target)
        reg_loss = sub_model.compute_regularization_loss()
        
        total_loss_sub = img_loss_sub + reg_loss
        total_loss_sub.backward()

        if i >= 80 and i % 100 == 0:
            std_model.adaptive_densify(std_render.detach(), target)
            sub_model.adaptive_interior_error_split(m_pos, sub_render.detach(), target)

        opt_sub.step()

        if i % 1000 == 0:
            sub_model.prune_useless_primitives(opacity_threshold=0.01)

        with torch.no_grad():
            psnr_std = -10.0 * math.log10(loss_std.item() + 1e-8)
            psnr_sub = -10.0 * math.log10(img_loss_sub.item() + 1e-8)
            
            ssim_std_val = compute_ssim_tensor(std_render.detach(), target)
            ssim_sub_val = compute_ssim_tensor(sub_render.detach(), target)

            active_betas = betas[pos_active]
            mean_b = active_betas.mean().item() if len(active_betas) > 0 else 2.0
            total_subs = (neg_active & pos_active.unsqueeze(-1)).sum().item()
            total_sub_prims = pos_active.sum().item() + total_subs
            std_active_count = std_model.active.sum().item()

        if i % 50 == 0 or i == 1 or i == args.iterations:
            active_pos_count = pos_active.sum().item()
            print(f"{i:<6} | {ssim_std_val:<10.4f} | {ssim_sub_val:<10.4f} | {psnr_std:<10.2f} | {psnr_sub:<10.2f} | {std_active_count:<10} | {active_pos_count:<14} | {total_subs:<15}")

            STATS_LOG['iter'].append(i)
            STATS_LOG['loss_std'].append(loss_std.item())
            STATS_LOG['loss_sub'].append(img_loss_sub.item())
            STATS_LOG['psnr_std'].append(psnr_std)
            STATS_LOG['psnr_sub'].append(psnr_sub)
            STATS_LOG['ssim_std'].append(ssim_std_val)
            STATS_LOG['ssim_sub'].append(ssim_sub_val)
            STATS_LOG['active_neg_count'].append(total_subs)
            STATS_LOG['active_pos_count'].append(active_pos_count)
            STATS_LOG['mean_beta'].append(mean_b)

            if not VIS_QUEUE.full():
                VIS_QUEUE.put_nowait((
                    target.detach(), std_render.detach(), sub_render.detach(),
                    means_pos.detach(), means_neg_all.detach(), neg_active.detach(), pos_active.detach(), betas.detach(),
                    i, loss_std.item(), img_loss_sub.item(), psnr_std, psnr_sub, ssim_std_val, ssim_sub_val, std_active_count
                ))

    total_time = time.time() - start_time
    print("="*110)
    print(f"[Benchmark Finished] Total time: {total_time:.2f}s")
    print(f"Final Standard 2DGS SSIM ({std_active_count} Splats): {ssim_std_val:.4f} | PSNR: {psnr_std:.2f} dB")
    print(f"Final Subtractive SSIM ({active_pos_count} Pos + {total_subs} Sub = {total_sub_prims} Prims): {ssim_sub_val:.4f} | PSNR: {psnr_sub:.2f} dB")
    print("="*110)

    VIS_QUEUE.put(None)
    VIS_THREAD.join()

    os.makedirs("output_prototype_2d", exist_ok=True)
    final_frame_path = os.path.join("output_prototype_2d", f"final_dynamic_2dgs_{args.resolution}.jpg")
    with open(final_frame_path, "wb") as f:
        f.write(LATEST_VIS_IMAGE_JPEG)
    print(f"[Artifact Saved] Final comparison frame written to: {final_frame_path}")

if __name__ == "__main__":
    main()
