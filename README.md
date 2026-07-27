# 2DGH: 2D Gaussian-Hermite Splatting

Official PyTorch & CUDA implementation for **2D Gaussian-Hermite Splatting (2DGH)**, built on top of [2D Gaussian Splatting (2DGS)](https://github.com/hbb1/2d-gaussian-splatting).

[Paper (arXiv:2408.16982)](https://arxiv.org/abs/2408.16982) | [List of Known Issues](list_of_issues.md) | [Base 2DGS Repo](https://github.com/hbb1/2d-gaussian-splatting)

---

## 📌 Overview

Standard 2D Gaussian Splatting (2DGS) models scenes using 2D flat disk primitives with standard radially-symmetric Gaussian decay:
$$\alpha_{\text{2DGS}}(u, v) = o \cdot \exp\left(-\frac{u^2 + v^2}{2}\right)$$

While 2DGS offers fast rendering and geometrically accurate surface alignment, its radially symmetric Gaussian kernel cannot represent sharp edges, non-convex boundaries, or high-frequency anisotropic shape deformations.

**2DGH** resolves this limitation by introducing a **Gaussian-Hermite Polynomial Expansion** bounded by a **Gaussian-Like (GL) Activation function**. This allows each 2D primitive to deform into arbitrary high-order shapes while maintaining valid opacity values in $[0, 1]$ for differentiable rasterization.

### Core Mathematical Formulation

1. **Gaussian-Hermite Kernel**:
   $$\psi(u, v) = P_N(u) \cdot P_M(v) \cdot \exp\left(-\frac{u^2 + v^2}{2}\right)$$
   where $P_N(u) = \sum_{n=0}^{N} c_n H_n(u)$ and $P_M(v) = \sum_{m=0}^{M} d_m H_m(v)$ are 1D Physicist's Hermite expansions ($N=M=9$).

2. **Gaussian-Like (GL) Activation**:
   To constrain the unbounded Hermite kernel to $[0, 1]$:
   $$A(u, v) = \exp\left(-\sigma \cdot |1 - \psi(u,v)|\right) \quad (\sigma = 5.0)$$
   $$\alpha(u, v) = \min\left(0.99, \alpha_{\text{base}} \cdot A(u, v)\right)$$

3. **Progressive Rank Schedule**:
   - **Iter 0–15,000**: Standard 2DGS densification & optimization (`active_hermite_rank = -1`).
   - **Iter 15,000**: Freeze densification. Activate GL kernel (`active_hermite_rank = 0`) and Hermite optimizer (`hermite_lr = 1e-3`).
   - **Iter 15,000–30,000**: Unlock one higher Hermite rank every 1,000 iterations up to max rank 9.

---

## ⚙️ Installation & Setup Instructions

### Prerequisites
- Linux with NVIDIA GPU (CUDA 11.8+ or 12.x supported)
- Conda environment manager

### Step 1: Clone Repository
```bash
git clone --recursive https://github.com/real-ty/2DGS.git
cd 2DGS
```

### Step 2: Environment Setup
Create and activate the Anaconda environment:
```bash
conda env create --file environment.yml
conda activate surfel_splatting
```

### Step 3: Compile Custom CUDA Surfel Rasterizer
Build and install the customized CUDA surfel rasterizer (which includes the 2DGH forward & backward kernels):
```bash
pip install submodules/diff-surfel-rasterization
```

---

## 🚀 Quickstart & Usage

### 1. Training a Scene
To train a model on COLMAP datasets or Synthetic NeRF scenes:
```bash
python train.py -s <path_to_dataset> -m output/2dgh_experiment
```

Key 2DGH Hyperparameters (configured in `arguments/__init__.py` or passed via CLI):
- `--start_hermite_iter` (default: `15000`): Iteration to switch from 2DGS to 2DGH.
- `--hermite_lr` (default: `1e-3`): Base learning rate for Hermite coefficients $c_n, d_m$.
- `--max_hermite_rank` (default: `9`): Maximum Hermite expansion order.
- `--hermite_rank_interval` (default: `1000`): Iterations between unlocking consecutive ranks.

### 2. Rendering & Mesh Extraction
To render views and extract 3D meshes from a trained 2DGH model:
```bash
# Bounded mesh extraction (e.g. Synthetic / DTU scenes)
python render.py -s <path_to_dataset> -m output/2dgh_experiment

# Unbounded mesh extraction (e.g. MipNeRF360 scenes)
python render.py -s <path_to_dataset> -m output/2dgh_experiment --unbounded --mesh_res 1024
```

---

## ⚠️ Known Issues & Implementation Instability

Through empirical evaluation of the 2DGH training trajectory, we identified **three primary instability issues** during high-rank Hermite optimization. For a detailed mathematical diagnosis and proposed fixes, see [list_of_issues.md](list_of_issues.md).

### Visual Training Progression Overview

| Iteration 10,000 (Baseline 2DGS) | Iteration 15,000 (Domain Shock) | Iteration 22,000 (Gradient Artifacts) | Iteration 30,000 (Sprinkle Dots) |
| :---: | :---: | :---: | :---: |
| <img src="assets/issues/iter_10k_render.png" width="180" alt="Iter 10k Render" /> | <img src="assets/issues/iter_15k_domain_shock.png" width="180" alt="Iter 15k Shock" /> | <img src="assets/issues/iter_22k_gradient_explosion.png" width="180" alt="Iter 22k Explosion" /> | <img src="assets/issues/iter_30k_sprinkle_dots.png" width="180" alt="Iter 30k Sprinkle Dots" /> |

### Issue 1: Domain Shock at Iteration 15,000 (GL Activation Switch)
- **Symptom**: Switching from standard 2DGS decay $\alpha = o \cdot \exp(-0.5\rho)$ to GL activation $\alpha = o \cdot \exp(-5|1-\psi|)$ at iteration 15,000 causes an instant 80–90% drop in off-center splat opacity.
- **Visual Impact**: Sudden haziness, opacity drop, and surface normal artifacts immediately following step 15,000.
- **Potential Fixes**:
  - Enable GL activation from iteration 0 so splat opacities naturally optimize under GL decay.
  - Zero-initialize higher-rank Hermite coefficients ($c_{k\ge1}=0, d_{k\ge1}=0$).

### Issue 2: High-Rank Gradient Explosion (Collapse at 22k–25k)
- **Symptom**: Physicist's Hermite derivatives scale linearly with rank ($H'_k(x) = 2k H_{k-1}(x)$). Uniform learning rates across all ranks cause higher-order Hermite terms to over-steer.
- **Visual Impact**: Degraded rendering quality and polynomial instability beyond iteration 22,000.
- **Potential Fixes**:
  - Apply rank-decayed learning rates ($\eta_k = \eta_{\text{base}} \cdot 0.5^k$).
  - Smooth rank warm-up over a 300-step linear transition window.

### Issue 3: Scale Shrinking & High-Frequency Noise Fitting ("Sprinkle Dots")
- **Symptom**: When splat scales shrink ($s_u, s_v \to 0$), local UV coordinates span wider numerical ranges, allowing high-rank Hermite polynomials to oscillate rapidly in microscopic regions and fit high-frequency image noise.
- **Visual Impact**: Splats disintegrate into tiny, rapidly-oscillating "sprinkle dots" near iterations 24k–30k.
- **Potential Fixes**:
  - Implement scale-dependent Hermite regularization ($\mathcal{L}_{\text{hermite}} \propto c_k^2 / s^2$) to band-limit tiny primitives to smooth Gaussians.

---

## 📚 Citations & Acknowledgements

If you use 2DGH or 2DGS in your research, please cite the following works:

```bibtex
@article{2dgh2024,
    title={2DGH: 2D Gaussian-Hermite Splatting},
    author={Anonymous},
    journal={arXiv preprint arXiv:2408.16982},
    year={2024}
}

@inproceedings{Huang2DGS2024,
    title={2D Gaussian Splatting for Geometrically Accurate Radiance Fields},
    author={Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
    booktitle={SIGGRAPH 2024 Conference Papers},
    year={2024}
}
```
