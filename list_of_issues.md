# 2DGH Training Instability: Problem Diagnosis & Technical Fixes

## Executive Summary & Overview of Findings

Through systematic analysis of the 2DGH training dynamics, we have identified **three primary mechanisms** driving the observed degradation (haziness at 15k, peak at 20k, and catastrophic collapse into sprinkle-dots at 24k+):

1. **Domain Shock at Iteration 15,000 (Switching to GL Activation)**
2. **Unscaled Learning Rates & Gradient Explosion across Higher Hermite Ranks**
3. **Spatial Scale Shrinking & High-Frequency Noise Fitting (Sprinkle Dots)**

### Training Progression Overview

| Iteration 10,000 (Baseline) | Iteration 16,000 (Domain Shock) | Iteration 22,000 (Gradient Explosion) | Iteration 30,000 (Sprinkle Dots) |
| :---: | :---: | :---: | :---: |
| <img src="assets/issues/iter_10k_render.png" width="180" alt="Iter 10k Render" /> | <img src="assets/issues/iter_16k_domain_shock.png" width="180" alt="Iter 16k Shock" /> | <img src="assets/issues/iter_22k_gradient_explosion.png" width="180" alt="Iter 22k Explosion" /> | <img src="assets/issues/iter_30k_sprinkle_dots.png" width="180" alt="Iter 30k Sprinkle Dots" /> |

---

## Problem 1: Domain Shock at Iteration 15,000

### Root Cause
From iteration 0 to 14,999, standard 2DGS optimizes primitive positions, scales, and opacities under the standard Gaussian opacity formula:
$$\alpha_{\text{2DGS}} = o \cdot \exp\left(-\frac{1}{2}\rho\right) = o \cdot G$$

At iteration 15,000, switching to Gaussian-like (GL) activation changes the opacity formula to:
$$\alpha_{\text{GL}} = o \cdot \exp\left(-5 |1 - G|\right)$$

### Visual Artifacts

<div align="center">
  <img src="assets/issues/iter_10k_render.png" width="300" alt="Iter 10k Render (Pre-GL)" />
  <img src="assets/issues/iter_16k_domain_shock.png" width="300" alt="Iter 16k Render (Post-GL Shock)" />
</div>
<p align="center"><em>Left: Iter 10k baseline 2DGS. Right: Iter 16k immediately following GL activation switch at 15k, showing widespread opacity drop and haziness.</em></p>

### Mathematical Impact
At the center of a primitive ($G = 1$), both formulas yield $\alpha = o$. However, off-center:
- Where $G = 0.5$: $\alpha_{\text{2DGS}} = 0.5 o$, whereas $\alpha_{\text{GL}} = \exp(-2.5) o \approx 0.082 o$ (an **83.6% instant drop** in opacity!).
- Where $G = 0.2$: $\alpha_{\text{2DGS}} = 0.2 o$, whereas $\alpha_{\text{GL}} = \exp(-4.0) o \approx 0.018 o$ (a **91% instant drop**!).

Because all primitives were shaped for standard Gaussian decay, switching formulas at 15,000 iters instantly shrinks the effective visible area of every single splat by 80–90%. This creates immediate **widespread transparency, haziness, and surface normal artifacts**.

### Proposed Fix 1A: Enable GL Activation from Iteration 0
If GL activation is used from iteration 0, 2DGS will naturally optimize Gaussian scales, positions, and opacities under the GL decay profile during the entire 0–15k densification phase. When rank 1 unlocks at 15,000, there is **zero domain shock**.

### Proposed Fix 1B: Zero-Initialization of Higher Ranks
Ensure $c_k = 0, d_k = 0$ for all $k \ge 1$ at initialization so that activating higher ranks introduces zero discontinuity.

---

## Problem 2: High-Rank Gradient Explosion (Collapse at 22k–25k)

### Root Cause
Higher-order probabilist's Hermite polynomials $He_k(x)$ have derivatives $He'_k(x) = k \cdot He_{k-1}(x)$. As rank $k$ increases:
1. Their derivatives scale linearly with $k$.
2. The number of roots/oscillations increases.

Currently, all ranks $k \in \{1 \dots 6\}$ share the exact same learning rate $\eta_{\text{hermite}}$. Consequently, higher-rank coefficients receive unscaled updates, causing higher-rank Hermite terms to over-steer and blow up `psi` values far away from 1.

### Visual Degradation

<div align="center">
  <img src="assets/issues/iter_22k_gradient_explosion.png" width="320" alt="Iter 22k Render (Gradient Explosion)" />
</div>
<p align="center"><em>Iter 22k: Unscaled Hermite learning rates cause high-order polynomial over-steering and visual degradation.</em></p>

### Proposed Fix 2A: Rank-Decayed Learning Rates
Scale the learning rate of rank $k$ inversely with rank:
$$\eta_k = \eta_{\text{base}} \cdot \gamma^k \quad \text{or} \quad \eta_k = \frac{\eta_{\text{base}}}{k!}$$
where $\gamma \approx 0.5$. Higher ranks receive finer, more conservative updates.

### Proposed Fix 2B: Smooth Rank Warm-Up
When rank $k$ is unlocked at iteration $15000 + k \cdot 1000$, linearly ramp its effective weight $w_k(t) \in [0, 1]$ over a 300-iteration window rather than step-discontinuously activating it.

---

## Problem 3: Scale Shrinking & High-Frequency Noise Fitting ("Sprinkle Dots")

### Root Cause
In 2DGS, when a primitive's scale $s_u, s_v$ shrinks, the local UV coordinate $u = x / s_u$ spans a wider numeric range for the same screen-space area. 

When high-rank Hermite terms $He_k(u)$ are active on a tiny splat ($s \to 0$), the polynomial oscillates rapidly within a microscopic screen-space region. The optimization takes advantage of this high degree of freedom to fit high-frequency image noise by shrinking splats into tiny, rapidly-oscillating "sprinkle dots".

### Visual Artifacts

<div align="center">
  <img src="assets/issues/iter_30k_sprinkle_dots.png" width="300" alt="Iter 30k Render (Sprinkle Dots)" />
  <img src="assets/issues/iter_30k_surf_normal.png" width="300" alt="Iter 30k Surface Normal (High Frequency Noise)" />
</div>
<p align="center"><em>Left: Iter 30k render showing splat collapse into tiny sprinkle dots. Right: Surface normal map showing high-frequency noise fitting.</em></p>

### Proposed Fix 3A: Scale-Dependent Hermite Regularization (Band-Limiting)
Penalize high-rank Hermite coefficients on small primitives by weighting the Hermite loss inversely with scale:
$$\mathcal{L}_{\text{hermite}} = \lambda_{\text{hermite}} \sum_{i} \sum_{k=1}^{K} k^2 \left( \frac{c_{i,k}^2}{s_{u,i}^2 + \epsilon} + \frac{d_{i,k}^2}{s_{v,i}^2 + \epsilon} \right)$$
This enforces a physical band-limit: **only large/medium primitives are allowed to deform using high-rank Hermite terms**, while small primitives are forced to remain smooth rank-0 Gaussians.

---

## Summary of Action Plan

| Component | Current Implementation | Proposed Fix |
|---|---|---|
| **GL Activation Timing** | Switched on at iter 15,000 | **Option A**: Use GL activation from iter 0<br>**Option B**: Smooth opacity transition if starting at 15k |
| **Hermite LR per Rank** | Flat `hermite_lr = 5e-3` for all ranks | **Rank decay**: $\eta_k = \text{base\_lr} \cdot (0.5)^k$ |
| **Rank Activation** | Hard step at every 1000 iters | **Soft warm-up**: linear ramp over 300 steps per rank |
| **Scale-Hermite Coupling** | Uncoupled L2 penalty | **Scale-dependent penalty**: $\mathcal{L} \propto c_k^2 / s^2$ to prevent tiny splat noise-fitting |
