# Implementation Plan - 2D Subtractive Gaussian Prototype & Real-Time Visualizer

We will build a 2D prototyping framework inside the `2DGS/` repository (on branch `2dgs_neg`) using the `2dgs` conda environment. This script will test the **Subtractive 2D Gaussian Pair** (Plane-Constrained Asymmetric DoG) against baseline 2D Gaussians on sharp geometric shapes (squares, triangles, polygons).

Real-time visualization and interactive debugging will be provided via an embedded live Web Dashboard (`http://localhost:8080`) and frame saving.

---

## Workspace & Environment Context
- **Repository Path**: `/home/nero/code/real-ty/2DGS`
- **Git Branch**: `2dgs_neg`
- **Conda Environment**: `2dgs` (`/home/nero/miniconda3/envs/2dgs`)

---

## User Review Required

> [!IMPORTANT]
> **Key Architectural Decisions in 2D Prototype:**
> 1. **Relaxed Opacity Clamping**: To eliminate zero-gradient dead zones where \(G_- \ge G_+\), we will test `Softplus` and `Smooth ReLU` functions for paired opacity: \(\alpha_{\text{pair}} = \text{Softplus}_\beta(G_+ - G_-)\).
> 2. **Relative Offset Parameterization**: The negative offset \(\mathbf{\delta}\) is parameterized in normalized local coordinates \((u_0, v_0) \in [-1, 1]^2\) relative to the scale of \(G_+\), ensuring \(G_-\) stays within the local plane neighborhood of \(G_+\).
> 3. **Rule Implementations**:
>    - **Shared Tangents/Rotation**: \(G_+\) and \(G_-\) share rotation angle \(\theta\).
>    - **Gradient-Driven Spawning**: Spawns \(G_-\) at the positional gradient \(\nabla_{\mathbf{\mu}} L\) of \(G_+\).
>    - **1,000-Iter Pruning**: Every 1,000 iterations, inactive/useless \(G_-\) primitives are pruned, reverting the pair back to a standard Gaussian.
> 4. **Real-Time Visualizer**: A lightweight HTTP web server embedded in the script will stream live training updates to `http://localhost:8080` showing side-by-side renders, error maps, primitive position vectors, and loss curves.

---

## Proposed Changes

### [NEW] [subtractive_2d_prototype.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/subtractive_2d_prototype.py)
A standalone Python prototype script implementing:
1. `Standard2DGaussianSet`: Baseline set of standard 2D Gaussians.
2. `Subtractive2DGaussianSet`: Paired \(G_+\) and \(G_-\) primitives sharing rotation \(\theta\), with relative offsets, separate scales, and opacities.
3. **Differentiable 2D Tile/Rasterizer**: Vectorized PyTorch implementation of 2D splat composition for fast gradient propagation.
4. **Synthetic Test Shapes**: High-resolution 256x256 targets:
   - Sharp Solid Square
   - Sharp Triangle / Polygon
   - High-contrast Circle & Composite Shapes
5. **Real-Time Dashboard**:
   - Built-in HTTP server listening on port 8080.
   - Serves live HTML dashboard displaying:
     - Target image
     - Standard 2DGS render vs Subtractive 2DGS render
     - Absolute Error Heatmaps
     - Splat vector overlay (showing \(G_+\) centroids and \(G_-\) offset vectors)
     - Live PSNR / SSIM / Loss graphs
6. **Adaptive Spawning & Pruning**:
   - Initializes \(G_-\) at positional gradient \(\nabla_{\mathbf{\mu}} L\).
   - Prunes weak \(G_-\) every 1,000 iterations.

---

## Verification Plan

### Automated Benchmark Execution
- Run `python subtractive_2d_prototype.py --target square --iterations 3000 --num_primitives 32 --port 8080` using `2dgs` conda env in WSL.
- Compare baseline (32 Gaussians) vs Subtractive (16 pairs = 32 Gaussians max, pruned to essential pairs).

### Real-Time & Manual Verification
- Open `http://localhost:8080` in browser to observe real-time splat adaptation, edge alignment, and loss convergence.
- Save side-by-side comparison images and training summary to `2DGS/output_prototype_2d/`.
