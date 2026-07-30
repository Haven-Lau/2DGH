import os
import sys
import math
import time
import io
import queue
import threading
import argparse
import copy
import json
import socket
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

# ==============================================================================
# Async Visualization Worker Thread & Global State
# ==============================================================================
def create_initial_placeholder_jpeg():
    try:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')
        ax.text(0.5, 0.55, "🚀 Gaussian Scale-Space 2DGS Initializing...", color='#38bdf8', fontsize=18, fontweight='bold', ha='center', va='center')
        ax.text(0.5, 0.42, "Gaussian Blur Multiscale Benchmark Stream starting shortly", color='#94a3b8', fontsize=12, ha='center', va='center')
        ax.axis('off')
        buf = io.BytesIO()
        plt.savefig(buf, format='jpeg')
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return b""

LATEST_VIS_IMAGE_JPEG = create_initial_placeholder_jpeg()
VIS_LOCK = threading.Lock()
VIS_QUEUE = queue.Queue(maxsize=1)

STATS_LOG = {
    'iter': [],
    'loss_std': [],
    'loss_gen': [],
    'psnr_std': [],
    'psnr_gen': [],
    'ssim_std': [],
    'ssim_gen': [],
    'std_count': [],
    'gen_count': [],
    'mean_beta': [],
    'min_beta': [],
    'max_beta': []
}

def generate_vis_frame_internal(stage_target_img, std_render, gen_render, betas, iteration,
                                loss_std, loss_gen, psnr_std, psnr_gen, ssim_std_val, ssim_gen_val,
                                n_std_active, n_gen_active, gen_stage_str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=100)
    fig.patch.set_facecolor('#0f172a')

    for ax in axes.flat:
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_color('#334155')

    stage_target_np = stage_target_img.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
    std_np = std_render.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
    gen_np = gen_render.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()

    if stage_target_np.shape[:2] != gen_np.shape[:2]:
        stage_target_np = cv2.resize(stage_target_np, (gen_np.shape[1], gen_np.shape[0]), interpolation=cv2.INTER_LINEAR)

    # 1. Target Image at Current Blur Scale
    axes[0, 0].imshow(stage_target_np)
    axes[0, 0].set_title(f"Target Image ({gen_stage_str})", color='#38bdf8', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    # 2. Standard 2DGS Render (Fixed Beta = 1.0, Raw Target Baseline)
    axes[0, 1].imshow(std_np)
    axes[0, 1].set_title(f"Standard 2DGS (Fixed β=1.0, Raw Target)\nPSNR: {psnr_std:.2f} dB | SSIM: {ssim_std_val:.4f} | Splats: {n_std_active}",
                         color='#10b981', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    # 3. Hierarchical Generalized 2DGS Render (Gaussian Blur Scale-Space + Learnable Beta)
    axes[0, 2].imshow(gen_np)
    mean_b = betas.mean().item() if len(betas) > 0 else 1.0
    min_b = betas.min().item() if len(betas) > 0 else 1.0
    max_b = betas.max().item() if len(betas) > 0 else 1.0
    axes[0, 2].set_title(f"Gaussian Scale-Space Gen 2DGS ({gen_stage_str})\nPSNR: {psnr_gen:.2f} dB | SSIM: {ssim_gen_val:.4f} | Splats: {n_gen_active}",
                         color='#a855f7', fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    # 4. 2D Error Loss Heatmap against Current Stage Blurred Target
    err_map = np.abs(gen_np - stage_target_np).mean(axis=-1)
    axes[1, 0].imshow(err_map, cmap='inferno', vmin=0.0, vmax=0.25)
    axes[1, 0].set_title(f"2D Error Loss Map ({gen_stage_str})\nMean L1 Error: {err_map.mean():.4f}", color='#38bdf8', fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    # 5. Beta Exponent Histogram / Distribution
    if len(betas) > 0:
        b_vals = betas.cpu().numpy()
        axes[1, 1].hist(b_vals, bins=25, color='#a855f7', alpha=0.85, edgecolor='#0f172a')
        axes[1, 1].axvline(1.0, color='#10b981', linestyle='--', linewidth=2, label='Standard β = 1.0')
        axes[1, 1].axvline(mean_b, color='#f59e0b', linestyle='-', linewidth=2, label=f'Mean β = {mean_b:.2f}')
        axes[1, 1].set_title(f"Learned β Distribution ({gen_stage_str})\nMin: {min_b:.2f} | Mean: {mean_b:.2f} | Max: {max_b:.2f}", color='#38bdf8', fontsize=11)
        axes[1, 1].set_xlabel("Shape Parameter β", color='#94a3b8')
        axes[1, 1].set_ylabel("Primitive Count", color='#94a3b8')
        axes[1, 1].legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', fontsize=9)
    else:
        axes[1, 1].text(0.5, 0.5, "No Active Primitives", color='#f8fafc', ha='center', va='center')
        axes[1, 1].set_title("Beta Distribution", color='#38bdf8', fontsize=11)

    # 6. Training Convergence Curves (PSNR vs Raw Target)
    if len(STATS_LOG['iter']) > 0:
        iters = STATS_LOG['iter']
        axes[1, 2].plot(iters, STATS_LOG['psnr_std'], label='Std 2DGS PSNR', color='#10b981', linewidth=1.8)
        axes[1, 2].plot(iters, STATS_LOG['psnr_gen'], label='Scale-Space Gen PSNR', color='#a855f7', linewidth=1.8)
        axes[1, 2].set_title(f"PSNR Convergence vs Raw Target (Iter {iteration})", color='#38bdf8', fontsize=11)
        axes[1, 2].set_xlabel("Iteration", color='#94a3b8')
        axes[1, 2].set_ylabel("PSNR (dB)", color='#94a3b8')
        axes[1, 2].legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc', fontsize=9)
        axes[1, 2].grid(True, linestyle=':', alpha=0.3, color='#475569')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='jpeg')
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def vis_worker_func():
    global LATEST_VIS_IMAGE_JPEG
    while True:
        try:
            data = VIS_QUEUE.get(timeout=1.0)
            if data is None:
                break
            (stage_target_img, std_render, gen_render, betas, iteration,
             loss_std, loss_gen, psnr_std, psnr_gen, ssim_std_val, ssim_gen_val,
             n_std_active, n_gen_active, gen_stage_str) = data

            jpeg_bytes = generate_vis_frame_internal(
                stage_target_img, std_render, gen_render, betas, iteration,
                loss_std, loss_gen, psnr_std, psnr_gen, ssim_std_val, ssim_gen_val,
                n_std_active, n_gen_active, gen_stage_str
            )
            with VIS_LOCK:
                LATEST_VIS_IMAGE_JPEG = jpeg_bytes
            VIS_QUEUE.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"[Vis Worker Error]: {e}")
            traceback.print_exc()
            continue

VIS_THREAD = threading.Thread(target=vis_worker_func, daemon=True)
VIS_THREAD.start()

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global LATEST_VIS_IMAGE_JPEG
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            local_ip = get_local_ip()
            port = self.server.server_port
            html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Gaussian Scale-Space Hierarchical 2DGS Dashboard</title>
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <style>
                    body {{ font-family: 'Segoe UI', system-ui, sans-serif; background-color: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }}
                    h1 {{ color: #38bdf8; text-align: center; margin: 0 0 5px 0; font-size: 1.8rem; }}
                    .subtitle {{ text-align: center; color: #94a3b8; font-size: 0.95rem; margin-bottom: 15px; }}
                    .net-info {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px 15px; text-align: center; font-family: monospace; font-size: 0.9rem; color: #38bdf8; margin: 0 auto 20px auto; max-width: 600px; }}
                    .container {{ display: flex; flex-direction: column; align-items: center; gap: 20px; }}
                    .card {{ background-color: #1e293b; border-radius: 12px; padding: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); text-align: center; max-width: 100%; }}
                    img {{ width: 100%; max-width: 1100px; border-radius: 8px; border: 1px solid #334155; display: block; }}
                </style>
                <script>
                    function updateImage() {{
                        const img = document.getElementById('live-stream');
                        if (img) {{
                            const nextImg = new Image();
                            nextImg.onload = function() {{
                                img.src = nextImg.src;
                            }};
                            nextImg.src = '/live_frame.jpg?t=' + new Date().getTime();
                        }}
                    }}
                    setInterval(updateImage, 350);
                </script>
            </head>
            <body>
                <h1>🚀 Gaussian Scale-Space Hierarchical 2DGS</h1>
                <div class="subtitle">Comparing Baseline Standard 2DGS (Raw Target) vs Scale-Space Generalized 2DGS (Progressive Blur + Gradient Edge Splitting)</div>
                <div class="net-info">📡 Live Stream Broadcast: http://{local_ip}:{port}/live_frame.jpg</div>
                <div class="container">
                    <div class="card">
                        <img id="live-stream" src="/live_frame.jpg" alt="Live Benchmark Stream">
                    </div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        elif self.path.startswith('/live_frame.jpg'):
            with VIS_LOCK:
                img_data = LATEST_VIS_IMAGE_JPEG
            self.send_response(200)
            self.send_header('Content-type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Length', str(len(img_data)))
            self.end_headers()
            self.wfile.write(img_data)
        else:
            self.send_error(404)

def start_visualization_server(port=8080):
    def run_server():
        server_address = ('', port)
        httpd = HTTPServer(server_address, DashboardHandler)
        local_ip = get_local_ip()
        print(f"[Vis Dashboard] Real-Time Dashboard available at:")
        print(f"  👉 Local:   http://localhost:{port}")
        print(f"  👉 Network: http://{local_ip}:{port}")
        httpd.serve_forever()

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

# ==============================================================================
# Helper Utilities & Metrics
# ==============================================================================
def apply_gaussian_blur(target_tensor, sigma):
    if sigma <= 0.0:
        return target_tensor
    img_np = target_tensor.permute(1, 2, 0).detach().cpu().numpy()
    ksize = int(math.ceil(sigma * 4.0)) | 1
    blurred_np = cv2.GaussianBlur(img_np, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return torch.from_numpy(blurred_np).permute(2, 0, 1).to(target_tensor.device)

def compute_sobel_gradients(img_tensor):
    rgb = img_tensor[:3]
    gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    gray = gray.unsqueeze(0).unsqueeze(0)

    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img_tensor.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=img_tensor.device).view(1, 1, 3, 3)

    gx = F.conv2d(gray, sobel_x, padding=1).squeeze()
    gy = F.conv2d(gray, sobel_y, padding=1).squeeze()
    return gx, gy

def compute_ssim_tensor(img1, img2, window_size=11):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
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
# Target Image Dataset Generator
# ==============================================================================
def create_synthetic_target(shape_type='real_astronaut', size=256, device='cuda'):
    if shape_type.startswith('real_'):
        import skimage.data as sd
        real_name = shape_type.replace('real_', '')
        if real_name == 'astronaut':
            raw_img = sd.astronaut()
        elif real_name == 'coffee':
            raw_img = sd.coffee()
        elif real_name in ['cat', 'chelsea']:
            raw_img = sd.chelsea()
        elif real_name == 'rocket':
            raw_img = sd.rocket()
        elif real_name == 'camera':
            raw_img = sd.camera()
            if raw_img.ndim == 2:
                raw_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
        elif real_name == 'coins':
            raw_img = sd.coins()
            if raw_img.ndim == 2:
                raw_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
        else:
            raw_img = sd.astronaut()

        raw_resized = cv2.resize(raw_img, (size, size), interpolation=cv2.INTER_AREA)
        img_np = raw_resized.astype(np.float32) / 255.0
        img_rgb_t = torch.from_numpy(img_np).to(device)
        alpha_t = torch.ones(size, size, 1, device=device)
        target_4ch = torch.cat([img_rgb_t, alpha_t], dim=-1).permute(2, 0, 1).clamp(0.0, 1.0)
        return target_4ch

    y, x = torch.meshgrid(
        torch.linspace(-1, 1, size, device=device),
        torch.linspace(-1, 1, size, device=device),
        indexing='ij'
    )
    img_rgb = torch.ones(size, size, 3, device=device)
    alpha = torch.zeros(size, size, 1, device=device)

    if shape_type == 'circle':
        mask = (x**2 + y**2) <= 0.35
        img_rgb[mask] = torch.tensor([0.2, 0.7, 0.9], device=device)
        alpha[mask] = 1.0
    elif shape_type == 'square':
        mask = (torch.abs(x) <= 0.45) & (torch.abs(y) <= 0.45)
        img_rgb[mask] = torch.tensor([0.9, 0.3, 0.2], device=device)
        alpha[mask] = 1.0
    elif shape_type == 'star':
        angle = torch.atan2(y, x)
        r = torch.sqrt(x**2 + y**2)
        star_r = 0.35 + 0.15 * torch.cos(5 * angle)
        mask = r <= star_r
        img_rgb[mask] = torch.tensor([0.95, 0.85, 0.1], device=device)
        alpha[mask] = 1.0

    target_rgba = torch.cat([img_rgb, alpha], dim=-1)
    return target_rgba.permute(2, 0, 1)

# ==============================================================================
# Standard 2D Gaussian Model (Fixed Beta = 1.0, Standard 2DGS Baseline)
# ==============================================================================
class Standard2DGaussians(nn.Module):
    def __init__(self, max_primitives=300, init_primitives=30, target_img=None, img_size=256, device='cuda', learnable_beta=False, init_beta=1.0):
        super().__init__()
        self.max_primitives = max_primitives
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
            target_alpha = target_img[3] if target_img.shape[0] >= 4 else torch.ones_like(target_img[0])
            mask = (target_alpha > 0.5)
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

        if target_img is not None:
            H, W = target_img.shape[1], target_img.shape[2]
            px = ((means_init[:, 0] + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
            py = ((means_init[:, 1] + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
            sampled_colors = target_img[:3, py, px].T.clamp(1e-4, 1.0 - 1e-4)
        else:
            sampled_colors = torch.full((max_primitives, 3), 0.5, device=device)

        self.raw_colors = nn.Parameter(torch.logit(sampled_colors))

        target_softplus = max(0.01, init_beta - 0.2)
        init_raw_beta = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
        if learnable_beta:
            self.raw_betas = nn.Parameter(torch.full((max_primitives,), init_raw_beta, device=device))
        else:
            self.register_buffer('raw_betas', torch.full((max_primitives,), init_raw_beta, device=device))

        active_mask = torch.zeros(max_primitives, dtype=torch.bool, device=device)
        active_mask[:init_primitives] = True
        self.register_buffer('active', active_mask)

        # Positional gradient tracking buffers for standard 2DGS densification
        self.register_buffer('means_grad_accum', torch.zeros(max_primitives, 1, device=device))
        self.register_buffer('means_grad_denom', torch.zeros(max_primitives, 1, device=device))

        # Register gradient hook on means
        if self.means.requires_grad:
            self.means.register_hook(self._hook_means_grad)

    def _hook_means_grad(self, grad):
        if grad is not None:
            with torch.no_grad():
                grad_norm = grad.detach().norm(dim=-1, keepdim=True)
                self.means_grad_accum[self.active] += grad_norm[self.active]
                self.means_grad_denom[self.active] += 1.0

    def get_betas(self):
        if hasattr(self, 'learnable_beta') and self.learnable_beta:
            return F.softplus(self.raw_betas) + 0.2
        return torch.ones_like(self.raw_betas)

    def clamp_betas(self, max_beta_val=8.0):
        with torch.no_grad():
            if hasattr(self, 'learnable_beta') and self.learnable_beta:
                betas = self.get_betas()
                overshoot = betas > max_beta_val
                if overshoot.any():
                    target_softplus = max(0.01, max_beta_val - 0.2)
                    clamped_raw = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
                    self.raw_betas[overshoot] = clamped_raw

    def render(self, target_size=None):
        H = W = target_size if target_size is not None else self.img_size
        if self.pts.shape[0] != H or self.pts.shape[1] != W:
            y_grid, x_grid = torch.meshgrid(
                torch.linspace(-1, 1, H, device=self.device),
                torch.linspace(-1, 1, W, device=self.device),
                indexing='ij'
            )
            grid_pts = torch.stack([x_grid, y_grid], dim=-1)
        else:
            grid_pts = self.pts

        active_indices = torch.where(self.active)[0]
        n_active = len(active_indices)
        if n_active == 0:
            bg = torch.ones(H, W, 4, device=self.device)
            return bg.permute(2, 0, 1)

        scales = torch.exp(self.log_scales[active_indices].clamp(-3.8, 1.0))
        opacities = torch.sigmoid(self.raw_opacities[active_indices])
        colors = torch.sigmoid(self.raw_colors[active_indices])
        rots = self.rotations[active_indices]

        cos_r = torch.cos(rots)
        sin_r = torch.sin(rots)
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r, cos_r], dim=-1)
        ], dim=-2)

        S = torch.diag_embed(scales)
        M = torch.bmm(R, S)
        Cov = torch.bmm(M, M.transpose(-1, -2)) + 1e-5 * torch.eye(2, device=self.device).unsqueeze(0)
        Cov_inv = fast_inv_cov_2x2(Cov)

        diff = grid_pts.unsqueeze(2) - self.means[active_indices].view(1, 1, n_active, 2)
        
        # Fast closed-form vectorized 2D Mahalanobis distance calculation
        a = Cov_inv[:, 0, 0]
        b = Cov_inv[:, 0, 1]
        d = Cov_inv[:, 1, 1]
        dx = diff[..., 0]
        dy = diff[..., 1]
        mahalanobis = a * (dx ** 2) + 2.0 * b * (dx * dy) + d * (dy ** 2)

        if hasattr(self, 'learnable_beta') and self.learnable_beta:
            all_betas = self.get_betas()
            betas = all_betas[active_indices]
            scaled_m = 0.5 * torch.clamp(mahalanobis, min=0.0, max=40.0)
            b_view = betas.view(1, 1, -1)
            power_term = torch.pow(scaled_m + 1e-7, b_view)
            densities = opacities.view(1, 1, -1) * torch.exp(-power_term)
        else:
            densities = opacities.view(1, 1, -1) * torch.exp(-0.5 * torch.clamp(mahalanobis, min=0.0))

        # Fully vectorized front-to-back alpha compositing (replaces sequential Python loop)
        alpha = densities.clamp(0.0, 0.99)
        one_minus_alpha = 1.0 - alpha
        cum_one_minus_alpha = torch.cumprod(one_minus_alpha, dim=-1)

        transmittance = torch.cat([
            torch.ones(H, W, 1, device=self.device),
            cum_one_minus_alpha[:, :, :-1]
        ], dim=-1)

        weights = alpha * transmittance
        comp_img = torch.matmul(weights, colors)
        accum_alpha = 1.0 - cum_one_minus_alpha[:, :, -1:]

        bg = torch.ones(H, W, 3, device=self.device)
        comp_rgb = comp_img + (1.0 - accum_alpha) * bg
        comp_rgba = torch.cat([comp_rgb, accum_alpha], dim=-1)

        return comp_rgba.permute(2, 0, 1)

    def _reset_optimizer_state(self, optimizer, indices):
        if optimizer is None:
            return
        if isinstance(indices, int):
            idx_tensor = torch.tensor([indices], device=self.device, dtype=torch.long)
        elif isinstance(indices, torch.Tensor):
            idx_tensor = indices.detach().to(device=self.device, dtype=torch.long)
        else:
            idx_tensor = torch.tensor(indices, device=self.device, dtype=torch.long)

        for group in optimizer.param_groups:
            for p in group['params']:
                if p in optimizer.state:
                    state = optimizer.state[p]
                    if 'exp_avg' in state:
                        state['exp_avg'][idx_tensor] = 0.0
                    if 'exp_avg_sq' in state:
                        state['exp_avg_sq'][idx_tensor] = 0.0

    def split_large_primitive(self, parent_idx, optimizer=None):
        with torch.no_grad():
            inactive_indices = torch.where(~self.active)[0]
            if len(inactive_indices) == 0:
                return False

            child_idx = inactive_indices[0]
            scales = torch.exp(self.log_scales[parent_idx])
            major_axis = 0 if scales[0] > scales[1] else 1
            major_val = scales[major_axis]

            cos_r = math.cos(self.rotations[parent_idx].item())
            sin_r = math.sin(self.rotations[parent_idx].item())
            dir_vec = torch.tensor([cos_r, sin_r] if major_axis == 0 else [-sin_r, cos_r], device=self.device)

            offset = 0.5 * major_val * dir_vec

            self.means[parent_idx] = (self.means[parent_idx] + offset).clamp(-0.98, 0.98)
            self.log_scales[parent_idx, major_axis] = math.log(major_val / 1.6)

            self.means[child_idx] = (self.means[parent_idx] - 2.0 * offset).clamp(-0.98, 0.98)
            self.log_scales[child_idx] = self.log_scales[parent_idx].clone()
            self.rotations[child_idx] = self.rotations[parent_idx].clone()
            self.raw_opacities[child_idx] = self.raw_opacities[parent_idx].clone()
            self.raw_colors[child_idx] = self.raw_colors[parent_idx].clone()
            self.raw_betas[child_idx] = self.raw_betas[parent_idx].clone()
            self.active[child_idx] = True

            self._reset_optimizer_state(optimizer, [parent_idx, child_idx])
            return True

    def adaptive_densify(self, current_render=None, target_img=None, grad_threshold=0.0002, scale_threshold=0.05, optimizer=None):
        """
        Adaptive Densification for Standard 2DGS (Error-guided or Positional Gradient based):
        - If current_render and target_img are provided, uses error-guided densification (splits large splats in high-error areas & spawns positive splats in missing foreground areas).
        - Otherwise, uses average positional gradient magnitude with split/clone.
        """
        with torch.no_grad():
            if current_render is not None and target_img is not None:
                render_rgb = current_render[:3]
                target_rgb = target_img[:3]
                target_alpha = target_img[3:4] if target_img.shape[0] >= 4 else torch.ones_like(target_rgb[:1])

                under_accum_error = F.relu(render_rgb - target_rgb).mean(dim=0)
                over_accum_error = F.relu(target_rgb - render_rgb).mean(dim=0)

                under_accum_error = torch.where(target_alpha.squeeze(0) > 0.5, under_accum_error, torch.zeros_like(under_accum_error))
                total_error = under_accum_error + over_accum_error

                scales_max = torch.exp(self.log_scales).max(dim=-1)[0]
                active_indices = torch.where(self.active)[0]
                for p_idx in active_indices:
                    if scales_max[p_idx] > 0.08:
                        diff = self.pts - self.means[p_idx]
                        dist_sq = (diff**2).sum(dim=-1)
                        support_mask = (dist_sq <= (2.0 * scales_max[p_idx])**2)
                        if support_mask.any():
                            mean_err = total_error[support_mask].mean().item()
                            if mean_err > 0.06:
                                self.split_large_primitive(p_idx, optimizer=optimizer)

                max_err, max_idx = torch.max(under_accum_error.view(-1), dim=0)
                if max_err >= 0.05:
                    inactive = torch.where(~self.active)[0]
                    if len(inactive) > 0:
                        idx = inactive[0]
                        H, W = self.img_size, self.img_size
                        py = max_idx // W
                        px = max_idx % W

                        self.means[idx] = torch.tensor([(px.float() / (W - 1)) * 2.0 - 1.0, (py.float() / (H - 1)) * 2.0 - 1.0], device=self.device)
                        t_rgb = target_rgb[:, py, px].clamp(1e-4, 1.0 - 1e-4)
                        self.raw_colors[idx] = torch.logit(t_rgb)
                        self.log_scales[idx] = torch.tensor([-2.5, -2.5], device=self.device)
                        self.rotations[idx] = 0.0
                        self.raw_opacities[idx] = 1.0
                        if hasattr(self, 'learnable_beta') and self.learnable_beta:
                            target_softplus = 0.8
                            self.raw_betas[idx] = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
                        self.active[idx] = True
                        self._reset_optimizer_state(optimizer, idx)
            else:
                denom = torch.clamp(self.means_grad_denom, min=1.0)
                avg_grad = (self.means_grad_accum / denom).squeeze(-1)

                scales_max = torch.exp(self.log_scales).max(dim=-1)[0]
                selected = self.active & (avg_grad >= grad_threshold)
                selected_indices = torch.where(selected)[0].tolist()

                for p_idx in selected_indices:
                    inactive = torch.where(~self.active)[0]
                    if len(inactive) == 0:
                        break

                    if scales_max[p_idx] > scale_threshold:
                        self.split_large_primitive(p_idx, optimizer=optimizer)
                    else:
                        child_idx = inactive[0]
                        shift = (torch.rand(2, device=self.device) * 2.0 - 1.0) * 0.01
                        self.means[child_idx] = (self.means[p_idx] + shift).clamp(-0.98, 0.98)
                        self.log_scales[child_idx] = self.log_scales[p_idx].clone()
                        self.rotations[child_idx] = self.rotations[p_idx].clone()
                        self.raw_opacities[child_idx] = self.raw_opacities[p_idx].clone()
                        self.raw_colors[child_idx] = self.raw_colors[p_idx].clone()
                        self.raw_betas[child_idx] = self.raw_betas[p_idx].clone()
                        self.active[child_idx] = True
                        self._reset_optimizer_state(optimizer, child_idx)

                self.means_grad_accum.zero_()
                self.means_grad_denom.zero_()

    def prune_useless_primitives(self, target_img=None, opacity_threshold=0.005, optimizer=None):
        """
        Standard 2DGS Reference Pruning (from subtractive_2d_prototype.py):
        Deactivates primitives with:
        1. Opacity < opacity_threshold (0.005)
        2. Out-of-bounds position (|x| > 1.25 or |y| > 1.25)
        3. Center position in transparent background (center_alpha < 0.5)
        """
        with torch.no_grad():
            opacities = torch.sigmoid(self.raw_opacities)
            oob = (torch.abs(self.means[:, 0]) > 1.25) | (torch.abs(self.means[:, 1]) > 1.25)

            to_prune = ((opacities < opacity_threshold) | oob) & self.active

            if target_img is not None and target_img.shape[0] >= 4:
                target_alpha = target_img[3:4]
                H, W = self.img_size, self.img_size
                px = ((self.means[:, 0] + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
                py = ((self.means[:, 1] + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
                center_alpha = target_alpha[0, py, px]
                bg_center = (center_alpha < 0.5) & self.active
                to_prune = to_prune | bg_center

            if to_prune.any():
                pruned_indices = torch.where(to_prune)[0].tolist()
                self.active[to_prune] = False
                self._reset_optimizer_state(optimizer, pruned_indices)


# ==============================================================================
# Error-Gated Hybrid Scale-Space Generalized 2DGS
# ==============================================================================
class Generalized2DGaussians(nn.Module):
    def __init__(self, max_primitives=300, init_primitives=30, target_img=None, img_size=256, device='cuda', init_beta=1.0, lock_beta=False):
        super().__init__()
        self.max_primitives = max_primitives
        self.img_size = img_size
        self.device = device
        self.lock_beta = lock_beta

        y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, img_size, device=device),
            torch.linspace(-1, 1, img_size, device=device),
            indexing='ij'
        )
        self.register_buffer('pts', torch.stack([x_grid, y_grid], dim=-1))

        if target_img is not None:
            target_alpha = target_img[3] if target_img.shape[0] >= 4 else torch.ones_like(target_img[0])
            mask = (target_alpha > 0.5)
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
        self.log_scales = nn.Parameter(torch.full((max_primitives, 2), -1.2, device=device))
        self.rotations = nn.Parameter(torch.rand(max_primitives, device=device) * 2 * math.pi)
        self.raw_opacities = nn.Parameter(torch.full((max_primitives,), 0.6, device=device))

        if target_img is not None:
            H, W = target_img.shape[1], target_img.shape[2]
            px = ((means_init[:, 0] + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
            py = ((means_init[:, 1] + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
            sampled_colors = target_img[:3, py, px].T.clamp(1e-4, 1.0 - 1e-4)
        else:
            sampled_colors = torch.full((max_primitives, 3), 0.5, device=device)

        self.raw_colors = nn.Parameter(torch.logit(sampled_colors))

        target_softplus = max(0.01, init_beta - 0.2)
        init_raw_beta = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
        self.raw_betas = nn.Parameter(torch.full((max_primitives,), init_raw_beta, device=device))

        active_mask = torch.zeros(max_primitives, dtype=torch.bool, device=device)
        active_mask[:init_primitives] = True
        self.register_buffer('active', active_mask)

    def get_betas(self):
        if hasattr(self, 'lock_beta') and self.lock_beta:
            return torch.ones_like(self.raw_betas)
        return F.softplus(self.raw_betas) + 0.2

    def clamp_betas(self, max_beta_val=12.0):
        with torch.no_grad():
            betas = self.get_betas()
            overshoot = betas > max_beta_val
            if overshoot.any():
                target_softplus = max(0.01, max_beta_val - 0.2)
                clamped_raw = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
                self.raw_betas[overshoot] = clamped_raw

    def render(self, target_size=None):
        H = W = target_size if target_size is not None else self.img_size
        if self.pts.shape[0] != H or self.pts.shape[1] != W:
            y_grid, x_grid = torch.meshgrid(
                torch.linspace(-1, 1, H, device=self.device),
                torch.linspace(-1, 1, W, device=self.device),
                indexing='ij'
            )
            grid_pts = torch.stack([x_grid, y_grid], dim=-1)
        else:
            grid_pts = self.pts

        active_indices = torch.where(self.active)[0]
        n_active = len(active_indices)
        all_betas = self.get_betas()

        if n_active == 0:
            bg = torch.ones(H, W, 4, device=self.device)
            return bg.permute(2, 0, 1), all_betas.detach()

        scales = torch.exp(self.log_scales[active_indices].clamp(-3.8, 1.0))
        opacities = torch.sigmoid(self.raw_opacities[active_indices])
        colors = torch.sigmoid(self.raw_colors[active_indices])
        betas = all_betas[active_indices]
        rots = self.rotations[active_indices]

        cos_r = torch.cos(rots)
        sin_r = torch.sin(rots)
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r, cos_r], dim=-1)
        ], dim=-2)

        S = torch.diag_embed(scales)
        M = torch.bmm(R, S)
        Cov = torch.bmm(M, M.transpose(-1, -2)) + 1e-5 * torch.eye(2, device=self.device).unsqueeze(0)
        Cov_inv = fast_inv_cov_2x2(Cov)

        diff = grid_pts.unsqueeze(2) - self.means[active_indices].view(1, 1, n_active, 2)
        
        # Fast closed-form vectorized 2D Mahalanobis distance calculation
        a = Cov_inv[:, 0, 0]
        b = Cov_inv[:, 0, 1]
        d = Cov_inv[:, 1, 1]
        dx = diff[..., 0]
        dy = diff[..., 1]
        mahalanobis = a * (dx ** 2) + 2.0 * b * (dx * dy) + d * (dy ** 2)

        scaled_m = 0.5 * torch.clamp(mahalanobis, min=0.0, max=40.0)
        b_view = betas.view(1, 1, -1)
        power_term = torch.pow(scaled_m + 1e-7, b_view)
        densities = opacities.view(1, 1, -1) * torch.exp(-power_term)

        # Fully vectorized front-to-back alpha compositing (replaces sequential Python loop)
        alpha = densities.clamp(0.0, 0.99)
        one_minus_alpha = 1.0 - alpha
        cum_one_minus_alpha = torch.cumprod(one_minus_alpha, dim=-1)

        transmittance = torch.cat([
            torch.ones(H, W, 1, device=self.device),
            cum_one_minus_alpha[:, :, :-1]
        ], dim=-1)

        weights = alpha * transmittance
        comp_img = torch.matmul(weights, colors)
        accum_alpha = 1.0 - cum_one_minus_alpha[:, :, -1:]

        bg = torch.ones(H, W, 3, device=self.device)
        comp_rgb = comp_img + (1.0 - accum_alpha) * bg
        comp_rgba = torch.cat([comp_rgb, accum_alpha], dim=-1)

        return comp_rgba.permute(2, 0, 1), all_betas.detach()

    def upscale_scale_space_split(self, target_img_blurred, sigma_blur, grad_threshold=0.04, stage_index=1):
        """
        Error-Gated Hybrid Transition Handler:
        - Only splits/clones primitives with HIGH LOCAL RENDERING ERROR!
        - Leaves well-fitted clean splats 100% untouched.
        """
        with torch.no_grad():
            H, W = self.img_size, self.img_size
            render_curr, _ = self.render(target_size=H)
            target_rgb_np = target_img_blurred[:3].detach().cpu().numpy()
            render_rgb_np = render_curr[:3].detach().cpu().numpy()

            err_map_np = np.abs(render_rgb_np - target_rgb_np).mean(axis=0)

            gx, gy = compute_sobel_gradients(target_img_blurred)
            gx_np = gx.detach().cpu().numpy()
            gy_np = gy.detach().cpu().numpy()

            pixel_threshold = max(2.0, 1.2 * sigma_blur)

            active_mask_np = self.active.detach().cpu().numpy()
            active_indices = np.where(active_mask_np)[0].tolist()

            means_np = self.means.detach().cpu().numpy()
            scales_np = torch.exp(self.log_scales).detach().cpu().numpy()
            rots_np = self.rotations.detach().cpu().numpy()
            opacs_np = torch.sigmoid(self.raw_opacities).detach().cpu().numpy()
            colors_np = torch.sigmoid(self.raw_colors).detach().cpu().numpy()
            betas_np = self.raw_betas.detach().cpu().numpy()

            split_count = 0

            for p_idx in active_indices:
                scales = scales_np[p_idx]
                pixel_radius = np.max(scales) * (W / 2.0)

                if pixel_radius > pixel_threshold:
                    mx, my = means_np[p_idx, 0], means_np[p_idx, 1]
                    px_int = int(round((mx + 1.0) * 0.5 * (W - 1)))
                    py_int = int(round((my + 1.0) * 0.5 * (H - 1)))
                    px_int = max(0, min(W - 1, px_int))
                    py_int = max(0, min(H - 1, py_int))

                    # ERROR GATE: Check local L1 reconstruction error around primitive center
                    y_min, y_max = max(0, py_int - 2), min(H, py_int + 3)
                    x_min, x_max = max(0, px_int - 2), min(W, px_int + 3)
                    local_err = err_map_np[y_min:y_max, x_min:x_max].mean()

                    # Skip primitives sitting on low-error clean regions
                    err_gate_thresh = 0.035 if stage_index <= 1 else 0.025
                    if local_err < err_gate_thresh:
                        continue  # Splat is already well-fitted! LEAVE IT UNTOUCHED!

                    if hasattr(self, 'lock_beta') and self.lock_beta:
                        # In lock_beta mode, use stock 2DGS major-axis splitting rule
                        if self.split_large_primitive(p_idx):
                            split_count += 1
                        continue

                    inactive_indices = np.where(~active_mask_np)[0]
                    if len(inactive_indices) < 1:
                        continue

                    c_indices = [p_idx, inactive_indices[0]]

                    g_x = gx_np[py_int, px_int]
                    g_y = gy_np[py_int, px_int]
                    mag = math.sqrt(g_x**2 + g_y**2)

                    parent_alpha = opacs_np[p_idx]
                    child_alpha = 1.0 - math.sqrt(max(1e-4, 1.0 - parent_alpha))
                    child_alpha = max(0.05, min(0.95, child_alpha))
                    raw_child_opac = math.log(child_alpha / (1.0 - child_alpha + 1e-6))

                    parent_color = colors_np[p_idx]

                    if stage_index <= 1:
                        # COARSE STAGE: Directional Splitting (scale / 1.6)
                        if mag < grad_threshold:
                            major_axis = 0 if scales[0] > scales[1] else 1
                            major_val = scales[major_axis]
                            rot = rots_np[p_idx]
                            cos_r, sin_r = math.cos(rot), math.sin(rot)
                            dir_vec = np.array([cos_r, sin_r] if major_axis == 0 else [-sin_r, cos_r], dtype=np.float32)

                            offset = 0.5 * major_val * dir_vec
                            child_means = [
                                np.clip(means_np[p_idx] + offset, -0.98, 0.98),
                                np.clip(means_np[p_idx] - offset, -0.98, 0.98)
                            ]
                            child_log_scale = self.log_scales[p_idx].detach().cpu().numpy().copy()
                            child_log_scale[major_axis] = math.log(major_val / 1.6)
                            child_rot = rot
                        else:
                            tx, ty = -g_y / (mag + 1e-6), g_x / (mag + 1e-6)
                            child_rot = math.atan2(ty, tx)

                            major_val = np.max(scales)
                            minor_val = np.min(scales)
                            offset = 0.5 * major_val * np.array([tx, ty], dtype=np.float32)

                            child_means = [
                                np.clip(means_np[p_idx] + offset, -0.98, 0.98),
                                np.clip(means_np[p_idx] - offset, -0.98, 0.98)
                            ]
                            child_log_scale = np.array([math.log(major_val / 1.5), math.log(minor_val / 2.0)], dtype=np.float32)
                    else:
                        # FINE STAGES (Stage 2 & 3): Selective Opacity-Preserving Cloning (scale PRESERVED!)
                        rot = rots_np[p_idx]
                        if mag >= grad_threshold:
                            tx, ty = -g_y / (mag + 1e-6), g_x / (mag + 1e-6)
                            drift_dir = np.array([tx, ty], dtype=np.float32)
                        else:
                            cos_r, sin_r = math.cos(rot), math.sin(rot)
                            drift_dir = np.array([cos_r, sin_r], dtype=np.float32)

                        offset = 0.25 * np.max(scales) * drift_dir
                        child_means = [
                            means_np[p_idx].copy(),  # Parent stays in place!
                            np.clip(means_np[p_idx] + offset, -0.98, 0.98)  # Child drifts slightly
                        ]
                        child_log_scale = self.log_scales[p_idx].detach().cpu().numpy().copy()  # Scale preserved!
                        child_rot = rot

                    for k, c_idx in enumerate(c_indices):
                        child_mean = child_means[k]
                        self.means[c_idx] = torch.tensor(child_mean, device=self.device)
                        self.log_scales[c_idx] = torch.tensor(child_log_scale, device=self.device)
                        self.rotations[c_idx] = float(child_rot)
                        self.raw_opacities[c_idx] = float(raw_child_opac)
                        self.raw_betas[c_idx] = float(betas_np[p_idx])

                        c_px = int(round((child_mean[0] + 1.0) * 0.5 * (W - 1)))
                        c_py = int(round((child_mean[1] + 1.0) * 0.5 * (H - 1)))
                        c_px = max(0, min(W - 1, c_px))
                        c_py = max(0, min(H - 1, c_py))

                        sampled_rgb = np.clip(target_rgb_np[:, c_py, c_px], 1e-4, 1.0 - 1e-4)
                        nudged_color = np.clip(0.85 * parent_color + 0.15 * sampled_rgb, 1e-4, 1.0 - 1e-4)
                        self.raw_colors[c_idx] = torch.logit(torch.tensor(nudged_color, device=self.device))
                        self.active[c_idx] = True
                        active_mask_np[c_idx] = True

                    split_count += 1

            return split_count

    def split_large_primitive(self, parent_idx):
        with torch.no_grad():
            inactive_indices = torch.where(~self.active)[0]
            if len(inactive_indices) == 0:
                return False

            child_idx = inactive_indices[0]
            scales = torch.exp(self.log_scales[parent_idx])
            major_axis = 0 if scales[0] > scales[1] else 1
            major_val = scales[major_axis]

            cos_r = math.cos(self.rotations[parent_idx].item())
            sin_r = math.sin(self.rotations[parent_idx].item())
            dir_vec = torch.tensor([cos_r, sin_r] if major_axis == 0 else [-sin_r, cos_r], device=self.device)

            offset = 0.5 * major_val * dir_vec

            self.means[parent_idx] = self.means[parent_idx] + offset
            self.log_scales[parent_idx, major_axis] = math.log(major_val / 1.6)

            self.means[child_idx] = self.means[parent_idx] - 2.0 * offset
            self.log_scales[child_idx] = self.log_scales[parent_idx].clone()
            self.rotations[child_idx] = self.rotations[parent_idx].clone()
            self.raw_opacities[child_idx] = self.raw_opacities[parent_idx].clone()
            self.raw_colors[child_idx] = self.raw_colors[parent_idx].clone()
            self.raw_betas[child_idx] = self.raw_betas[parent_idx].clone()
            self.active[child_idx] = True
            return True

    def adaptive_densify(self, current_render, target_img, is_stage_zero=False):
        with torch.no_grad():
            render_rgb = current_render[:3]
            target_rgb = target_img[:3]
            target_alpha = target_img[3:4]

            under_accum_error = F.relu(render_rgb - target_rgb).mean(dim=0)
            over_accum_error = F.relu(target_rgb - render_rgb).mean(dim=0)
            under_accum_error = torch.where(target_alpha.squeeze(0) > 0.5, under_accum_error, torch.zeros_like(under_accum_error))

            scale_thresh = 0.04 if is_stage_zero else 0.08
            scales_max = torch.exp(self.log_scales).max(dim=-1)[0]
            to_split = self.active & (scales_max > scale_thresh)
            split_indices = torch.where(to_split)[0].tolist()

            for p_idx in split_indices[:6]:
                self.split_large_primitive(p_idx)

            max_err, max_idx = torch.max(under_accum_error.view(-1), dim=0)
            max_err_thresh = 0.03 if is_stage_zero else 0.05
            if max_err < max_err_thresh:
                return

            inactive = torch.where(~self.active)[0]
            if len(inactive) > 0:
                idx = inactive[0]
                H, W = self.img_size, self.img_size
                py = max_idx // W
                px = max_idx % W

                self.means[idx] = torch.tensor([(px.float() / (W - 1)) * 2.0 - 1.0, (py.float() / (H - 1)) * 2.0 - 1.0], device=self.device)
                t_rgb = target_rgb[:, py, px].clamp(1e-4, 1.0 - 1e-4)
                self.raw_colors[idx] = torch.logit(t_rgb)
                self.log_scales[idx] = torch.tensor([-1.8, -1.8] if is_stage_zero else [-2.5, -2.5], device=self.device)
                self.rotations[idx] = 0.0
                self.raw_opacities[idx] = 1.0
                target_softplus = 0.8
                self.raw_betas[idx] = float(np.log(np.exp(target_softplus) - 1.0 + 1e-6))
                self.active[idx] = True

    def prune_useless_primitives(self, target_img=None, opacity_threshold=0.03):
        with torch.no_grad():
            opacities = torch.sigmoid(self.raw_opacities)
            oob = (torch.abs(self.means[:, 0]) > 1.25) | (torch.abs(self.means[:, 1]) > 1.25)
            to_prune = ((opacities < opacity_threshold) | oob) & self.active

            if target_img is not None:
                target_alpha = target_img[3:4]
                H, W = self.img_size, self.img_size
                px = ((self.means[:, 0] + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
                py = ((self.means[:, 1] + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
                center_alpha = target_alpha[0, py, px]
                bg_center = (center_alpha < 0.5) & self.active
                to_prune = to_prune | bg_center

            if to_prune.any():
                self.active[to_prune] = False

# ==============================================================================
# Main Benchmark Driver
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Gaussian Blur Scale-Space Hierarchical 2DGS Benchmark")
    parser.add_argument("--shape", type=str, default="real_astronaut", help="Target image")
    parser.add_argument("--iterations", type=int, default=2000, help="Number of optimization iterations")
    parser.add_argument("--resolution", type=int, default=256, help="Target resolution (e.g. 256)")
    parser.add_argument("--max_primitives", type=int, default=300, help="Maximum primitive capacity")
    parser.add_argument("--init_primitives", type=int, default=30, help="Initial active primitive count")
    parser.add_argument("--init_beta", type=float, default=1.0, help="Initial beta exponent value")
    parser.add_argument("--lr_beta", type=float, default=0.012, help="Learning rate for shape parameter beta")
    parser.add_argument("--port", type=int, default=8080, help="Visualization server port")
    parser.add_argument("--lock_beta", action="store_true", help="Lock beta shape parameter to 1.0 for testing multi-stage scale-space vs regular training")
    parser.add_argument("--std_learnable_beta", action="store_true", help="Enable learnable shape parameter beta for standard 2DGS model")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n" + "="*110)
    print(f"  🚀 [GAUSSIAN BLUR SCALE-SPACE HIERARCHICAL 2DGS BENCHMARK]")
    print(f"  Device: {device} | Port: {args.port} | Canvas Resolution: {args.resolution}x{args.resolution} | Lock Beta=1.0: {args.lock_beta} | Std Learnable Beta: {args.std_learnable_beta}")
    print(f"  - Standard 2DGS (Baseline): Continuous training at Raw Target {args.resolution}x{args.resolution}")
    print(f"  - Generalized 2DGS (New): Error-Gated Transitions + Strict Stage 0 Stabilization (σ = 8.0px -> 4.0px -> 2.0px -> 0.0px)")
    print("="*110 + "\n")

    start_visualization_server(port=args.port)

    for k in STATS_LOG.keys():
        STATS_LOG[k].clear()

    target_full = create_synthetic_target(shape_type=args.shape, size=args.resolution, device=device)

    sigma_schedule = [8.0, 4.0, 2.0, 0.0]
    beta_max_schedule = [1.5, 2.5, 4.0, 12.0]
    render_res_schedule = [max(64, args.resolution // 4), max(128, args.resolution // 2), args.resolution, args.resolution]

    target_pyramid = []
    for s, r in zip(sigma_schedule, render_res_schedule):
        if r != args.resolution:
            t_res = F.interpolate(target_full.unsqueeze(0), size=(r, r), mode='area').squeeze(0)
            target_pyramid.append(apply_gaussian_blur(t_res, sigma=s * (r / float(args.resolution))))
        else:
            target_pyramid.append(apply_gaussian_blur(target_full, sigma=s))

    # Stage budget allocation: 15% Stage 0 (300 steps), 10% Stage 1 (200 steps), 12% Stage 2 (240 steps), 63% Stage 3 (1260 steps)
    stage_steps = [
        int(args.iterations * 0.15),
        int(args.iterations * 0.10),
        int(args.iterations * 0.12),
        args.iterations - int(args.iterations * 0.37)
    ]
    stage_boundaries = np.cumsum(stage_steps).tolist()

    std_model = Standard2DGaussians(
        max_primitives=args.max_primitives,
        init_primitives=args.init_primitives,
        target_img=target_full,
        img_size=args.resolution,
        device=device,
        learnable_beta=args.std_learnable_beta,
        init_beta=args.init_beta
    )

    current_stage = 0
    gen_model = Generalized2DGaussians(
        max_primitives=args.max_primitives,
        init_primitives=args.init_primitives,
        target_img=target_pyramid[0],
        img_size=render_res_schedule[0],
        device=device,
        init_beta=args.init_beta,
        lock_beta=args.lock_beta
    )

    def create_opt_std():
        param_groups = [
            {'params': [std_model.means, std_model.rotations, std_model.raw_opacities, std_model.raw_colors], 'lr': 0.015},
            {'params': [std_model.log_scales], 'lr': 0.035}
        ]
        if args.std_learnable_beta:
            param_groups.append({'params': [std_model.raw_betas], 'lr': args.lr_beta})
        return torch.optim.Adam(param_groups)

    opt_std = create_opt_std()

    def create_opt_gen():
        return torch.optim.Adam([
            {'params': [gen_model.means, gen_model.rotations, gen_model.raw_opacities, gen_model.raw_colors], 'lr': 0.015},
            {'params': [gen_model.log_scales], 'lr': 0.035},
            {'params': [gen_model.raw_betas], 'lr': args.lr_beta}
        ])

    opt_gen = create_opt_gen()

    print(f"{'Iter':<6} | {'Stage':<14} | {'Std SSIM':<10} | {'Gen SSIM':<10} | {'Std PSNR':<10} | {'Gen PSNR':<10} | {'Std Prims':<10} | {'Gen Prims':<10} | {'Mean β':<8}")
    print("-" * 118)

    start_time = time.time()
    recent_gen_losses = []

    for i in range(1, args.iterations + 1):
        trigger_next_stage = False
        if current_stage < len(sigma_schedule) - 1:
            stage_start_iter = 0 if current_stage == 0 else stage_boundaries[current_stage - 1]
            iters_in_stage = i - stage_start_iter
            if i > stage_boundaries[current_stage]:
                trigger_next_stage = True
            elif len(recent_gen_losses) >= 20:
                # Fast stage exit thresholds: Stage 0 min 100 iters; Stage 1 & 2 min 30 iters
                min_stage_iters = 100 if current_stage == 0 else 30
                var_thresh = 0.003 if current_stage == 0 else 0.010
                if iters_in_stage >= min_stage_iters:
                    loss_window = recent_gen_losses[-20:]
                    loss_var = (max(loss_window) - min(loss_window)) / (min(loss_window) + 1e-6)
                    if loss_var < var_thresh:
                        trigger_next_stage = True

        if trigger_next_stage:
            current_stage += 1
            next_sigma = sigma_schedule[current_stage]
            target_next = target_pyramid[current_stage]
            gen_model.img_size = render_res_schedule[current_stage]
            recent_gen_losses.clear()

            active_before = gen_model.active.sum().item()
            splits_done = gen_model.upscale_scale_space_split(target_next, sigma_blur=next_sigma, grad_threshold=0.04, stage_index=current_stage)
            active_after = gen_model.active.sum().item()

            opt_gen = create_opt_gen()
            action_name = "Directional Split" if current_stage <= 1 else "Error-Gated Clone"
            print(f"\n⚡ [SCALE-SPACE TRANSITION -> Stage {current_stage}: σ={next_sigma:.1f}px] Mode: {action_name} | Splats updated: {splits_done} | Active splats: {active_before} -> {active_after}\n")

        current_sigma = sigma_schedule[current_stage]
        stage_target = target_pyramid[current_stage]
        stage_res = render_res_schedule[current_stage]
        stage_str = f"Stage {current_stage}: σ={current_sigma:.1f}px"

        # 1. Step Standard 2DGS Model
        opt_std.zero_grad()
        std_render = std_model.render()
        loss_std_rgb = F.mse_loss(std_render[:3], target_full[:3])
        loss_std_alpha = F.l1_loss(std_render[3:4], target_full[3:4])
        loss_std = loss_std_rgb + 0.2 * loss_std_alpha
        loss_std.backward()
        opt_std.step()

        if args.std_learnable_beta:
            std_model.clamp_betas(max_beta_val=8.0)

        # 2. Step Hierarchical Scale-Space Generalized 2DGS Model
        opt_gen.zero_grad()
        gen_render, betas = gen_model.render(target_size=stage_res)
        loss_gen_rgb = F.mse_loss(gen_render[:3], stage_target[:3])
        loss_gen_alpha = F.l1_loss(gen_render[3:4], stage_target[3:4])
        loss_gen = loss_gen_rgb + 0.2 * loss_gen_alpha
        loss_gen.backward()
        opt_gen.step()

        recent_gen_losses.append(loss_gen.item())
        if len(recent_gen_losses) > 30:
            recent_gen_losses.pop(0)

        gen_model.clamp_betas(max_beta_val=beta_max_schedule[current_stage])

        # Standard 2DGS: Error-guided densification (every 35 steps), pruning (every 100 steps)
        if i >= 25 and i <= int(args.iterations * 0.85) and i % 35 == 0:
            std_model.adaptive_densify(std_render.detach(), target_full, optimizer=opt_std)

        if i % 100 == 0:
            std_model.prune_useless_primitives(target_img=target_full, opacity_threshold=0.005, optimizer=opt_std)

        # Generalized 2DGS: Scale-space stage-dependent schedule
        gen_densify_freq = 25 if current_stage == 0 else 60
        if i >= 25 and i % gen_densify_freq == 0:
            gen_model.adaptive_densify(gen_render.detach(), stage_target, is_stage_zero=(current_stage == 0))

        if i % 100 == 0:
            gen_model.prune_useless_primitives(target_img=stage_target, opacity_threshold=0.03)

        # 4. Metrics & Visualization
        if i % 10 == 0 or i == 1 or i == args.iterations:
            with torch.no_grad():
                gen_render_full, betas_full = gen_model.render(target_size=args.resolution)

                psnr_std = -10.0 * math.log10(loss_std_rgb.item() + 1e-8)
                gen_raw_loss = F.mse_loss(gen_render_full[:3], target_full[:3]).item()
                psnr_gen = -10.0 * math.log10(gen_raw_loss + 1e-8)

                ssim_std_val = compute_ssim_tensor(std_render[:3].detach(), target_full[:3])
                ssim_gen_val = compute_ssim_tensor(gen_render_full[:3].detach(), target_full[:3])

                active_gen = gen_model.active
                active_betas = betas_full[active_gen]
                mean_b = active_betas.mean().item() if len(active_betas) > 0 else 1.0
                min_b = active_betas.min().item() if len(active_betas) > 0 else 1.0
                max_b = active_betas.max().item() if len(active_betas) > 0 else 1.0

                n_std_active = std_model.active.sum().item()
                n_gen_active = active_gen.sum().item()

                print(f"{i:<6} | {stage_str:<14} | {ssim_std_val:<10.4f} | {ssim_gen_val:<10.4f} | {psnr_std:<10.2f} | {psnr_gen:<10.2f} | {n_std_active:<10} | {n_gen_active:<10} | {mean_b:<8.3f}")

                STATS_LOG['iter'].append(i)
                STATS_LOG['loss_std'].append(loss_std.item())
                STATS_LOG['loss_gen'].append(loss_gen.item())
                STATS_LOG['psnr_std'].append(psnr_std)
                STATS_LOG['psnr_gen'].append(psnr_gen)
                STATS_LOG['ssim_std'].append(ssim_std_val)
                STATS_LOG['ssim_gen'].append(ssim_gen_val)
                STATS_LOG['std_count'].append(n_std_active)
                STATS_LOG['gen_count'].append(n_gen_active)
                STATS_LOG['mean_beta'].append(mean_b)
                STATS_LOG['min_beta'].append(min_b)
                STATS_LOG['max_beta'].append(max_b)

                if not VIS_QUEUE.full():
                    VIS_QUEUE.put_nowait((
                        stage_target[:3].detach(),
                        std_render[:3].detach(),
                        gen_render_full[:3].detach(),
                        active_betas.detach(), i, loss_std.item(), loss_gen.item(),
                        psnr_std, psnr_gen, ssim_std_val, ssim_gen_val,
                        n_std_active, n_gen_active, stage_str
                    ))

    total_time = time.time() - start_time
    print("-" * 118)
    print(f"[Benchmark Finished] Total time: {total_time:.2f}s")
    print(f"Final Standard 2DGS (Raw Target Baseline)     -> SSIM: {ssim_std_val:.4f} | PSNR: {psnr_std:.2f} dB | Active Splats: {n_std_active}")
    print(f"Final Scale-Space Generalized 2DGS (New)       -> SSIM: {ssim_gen_val:.4f} | PSNR: {psnr_gen:.2f} dB | Active Splats: {n_gen_active}")
    print(f"Final Beta Exponent Statistics                 -> Mean β: {mean_b:.3f} | Min β: {min_b:.3f} | Max β: {max_b:.3f}")
    print("=" * 118)

    output_dir = "output_prototype_2d"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    final_frame_path = os.path.join(output_dir, f"v2_scalespace_{args.shape}_{timestamp}.jpg")
    latest_frame_path = os.path.join(output_dir, "latest_v2_result.jpg")

    if LATEST_VIS_IMAGE_JPEG is not None:
        with open(final_frame_path, "wb") as f:
            f.write(LATEST_VIS_IMAGE_JPEG)
        with open(latest_frame_path, "wb") as f:
            f.write(LATEST_VIS_IMAGE_JPEG)
        print(f"[Artifact Saved] Results saved to: {final_frame_path}")

if __name__ == "__main__":
    main()
