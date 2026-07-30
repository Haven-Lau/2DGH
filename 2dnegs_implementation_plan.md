# Subtractive Negative Gaussians in 2DGS — Full Integration Plan

Bring the validated **Intra-Splat Co-Planar Subtractive Super-Gaussian** architecture from [subtractive_2d_prototype.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/subtractive_2d_prototype.py) into the production 2DGS pipeline, modifying both the Python training code and the CUDA rasterizer kernel.

## Background & Motivation

The [2dnegs experiments](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/2dnegs_experiments.md) demonstrated that binding $K$ subtractive sub-Gaussians to each positive surfel primitive—sharing its tangent plane and orientation—yields **+3.2 dB PSNR** improvements on sharp geometric boundaries while using fewer primitives. The core operation is:

$$\alpha_{\text{paired},i}(\mathbf{p}) = \max\!\left(0, \; D_{+,i}(\mathbf{p}) - \sum_{k=1}^K D_{-,i,k}(\mathbf{p})\right)$$

where subtractor positions are parameterized as local offsets in the surfel's tangent $(u,v)$ coordinate system, and density profiles use a learnable generalized exponential (Super-Gaussian) shape exponent $\beta$.

---

## User Review Required

> [!IMPORTANT]
> **Architectural Decision: Where to compute subtraction.** Two main approaches:
> 1. **CUDA Kernel Integration** — Compute $\max(0, G_+ - \sum G_-)$ inside `forward.cu` / `backward.cu` during per-pixel tile rasterization. This is the highest performance path but requires significant CUDA work.
> 2. **Python Pre-composition** — Expand each positive surfel into $(1+K)$ rasterizer entries (the positive + $K$ subtractors), pass subtractor metadata alongside, and let the CUDA kernel read the subtractor data inline. This approach modifies the CUDA kernel less aggressively.
>
> **Recommendation**: Option 2 (Python pre-composition with lighter CUDA modifications). This keeps the tile sorting, binning, and memory management untouched, while the CUDA kernel just needs to recognize "subtractor" entries and accumulate them within each parent's alpha computation. We pre-compute subtractor world positions, covariances, and opacities in Python, then pack them as extra surfel entries with a special flag.

> [!WARNING]
> **Super-Gaussian $\beta$ exponent**: The existing CUDA kernel uses a standard Gaussian $\exp(-0.5\rho)$. Adding a per-primitive $\beta$ exponent changes this to $\exp(-(0.5\rho)^\beta)$. This changes the gradient flow through the backward kernel. Do you want:
> - **(A)** Full learnable $\beta$ per primitive from the start (requires backward kernel changes)?
> - **(B)** Fixed $\beta = 1.0$ initially (standard Gaussian, no CUDA backward changes for $\beta$), adding learnable $\beta$ in a follow-up?

## Open Questions

> [!IMPORTANT]
> 1. **Number of subtractor slots $K$**: The prototype uses $K=4$. For 3D scenes with millions of surfels, this means up to $4\times$ more parameters per surfel. Would you prefer to start with $K=2$ for memory efficiency and expand later?
> 2. **Activation schedule**: Should subtractors be active from iteration 0, or only spawn after an initial warm-up period (e.g., after `densify_from_iter = 500`)?
> 3. **Branch strategy**: Should this be implemented on the existing `2dgs_neg` branch, or a new branch?

---

## Proposed Changes

The implementation is organized into 5 components, ordered by dependency:

---

### Component 1: GaussianModel — Subtractor Parameters

Extend [gaussian_model.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/scene/gaussian_model.py) to store per-surfel subtractor state.

#### [MODIFY] [gaussian_model.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/scene/gaussian_model.py)

**New parameters** added to `__init__` and `create_from_pcd`:

| Parameter | Shape | Description |
|---|---|---|
| `_neg_offset_uv` | `[N, K, 2]` | Subtractor offset in parent surfel's local tangent $(u,v)$ space, normalized to $[-1.5, 1.5]$ |
| `_neg_scale_ratio` | `[N, K, 2]` | Raw scale ratio (sigmoid → $[0.15, 0.90]$ of parent scale) |
| `_neg_opacity` | `[N, K, 1]` | Raw logit opacity for each subtractor slot |
| `_neg_active` | `[N, K]` (buffer) | Boolean mask — which slots are active |
| `_raw_beta` | `[N, 1]` | Raw learnable Super-Gaussian shape exponent per surfel |

**New properties**:
- `get_neg_offset_uv` — returns clamped offsets
- `get_neg_scale_ratio` — returns `sigmoid(_neg_scale_ratio) * 0.75 + 0.15`
- `get_neg_opacity` — returns `sigmoid(_neg_opacity)`
- `get_beta` — returns `softplus(_raw_beta) + 1.0`

**Modified methods**:
- `create_from_pcd()` — Initialize all subtractor slots as inactive, $\beta$ raw values at `softplus_inverse(1.0)` (standard Gaussian)
- `training_setup()` — Add optimizer param groups for `neg_offset_uv` (lr=0.030), `neg_scale_ratio` (lr=0.030), `neg_opacity` (lr=0.040), `raw_beta` (lr=0.010)
- `densification_postfix()` / `cat_tensors_to_optimizer()` — Handle concatenation of subtractor tensors when cloning/splitting
- `_prune_optimizer()` / `prune_points()` — Prune subtractor tensors alongside parent surfels
- `save_ply()` / `load_ply()` — Serialize/deserialize subtractor parameters and $\beta$
- `capture()` / `restore()` — Include subtractor state in checkpoints

---

### Component 2: Subtractor World-Space Expansion (Python)

Add a method to compute subtractor world positions and covariances from parent surfel parameters, then expand the rasterizer input arrays.

#### [MODIFY] [gaussian_model.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/scene/gaussian_model.py)

**New method `expand_with_subtractors()`**:
```python
def expand_with_subtractors(self):
    """
    Computes world-space positions, scales, rotations for active subtractors
    and returns expanded tensors ready for the rasterizer.
    
    For each active subtractor slot (i, k):
      pos_neg = pos_parent + R_parent @ (offset_uv * scale_parent_tangent)
      scale_neg = scale_parent * scale_ratio_neg
      rotation_neg = rotation_parent  (shared orientation)
    
    Returns:
      expanded_xyz: [N + N_active_neg, 3]
      expanded_scales: [N + N_active_neg, 2]  
      expanded_rotations: [N + N_active_neg, 4]
      expanded_opacity: [N + N_active_neg, 1] — negatives have neg opacity
      expanded_features: [N + N_active_neg, ...]
      expanded_beta: [N + N_active_neg, 1]
      is_subtractor: [N + N_active_neg] — boolean mask
      parent_ids: [N_active_neg] — maps each subtractor to its parent index
    """
```

Key design: subtractor entries are appended after all positive entries. The rasterizer receives them as regular surfels but with a **negative sign flag** packed into the opacity or a separate buffer.

---

### Component 3: Renderer — Paired Alpha Composition

#### [MODIFY] [__init__.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/gaussian_renderer/__init__.py)

Modify `render()` to:
1. Call `pc.expand_with_subtractors()` to get expanded arrays
2. Pass the `is_subtractor` mask and `parent_ids` to the rasterizer as additional buffers
3. Pass per-primitive `beta` values to the rasterizer

The rasterizer call gains new arguments:
```python
rasterizer(
    means3D=expanded_xyz,
    means2D=expanded_screenspace_points,
    opacities=expanded_opacity,
    scales=expanded_scales,
    rotations=expanded_rotations,
    # NEW:
    betas=expanded_beta,           # [N_total, 1] — Super-Gaussian exponent
    subtractor_flags=is_subtractor, # [N_total] — bool mask
    parent_ids=parent_map,          # [N_total] — parent index (-1 for positives)
)
```

---

### Component 4: CUDA Rasterizer — Per-Pixel Subtraction

This is the core CUDA modification. The key insight from the prototype: subtraction happens **within each parent primitive's alpha** before global front-to-back compositing.

#### Strategy: Two-Pass Per-Tile Accumulation

Within each tile, for each pixel, the kernel currently iterates sorted surfels front-to-back and alpha-blends. We modify this to:

1. **During the per-surfel loop**: When encountering a subtractor entry, accumulate its density contribution into a per-parent buffer instead of directly blending.
2. **When encountering the parent positive surfel**: Compute $\alpha_{\text{paired}} = \max(0, D_+ - D_{\text{sub,total}})$ and use that for blending.

However, this requires subtractors to appear **before** their parent in depth-sort order, which isn't guaranteed. A simpler approach:

#### Chosen Strategy: Inline Subtraction via Pre-sorted Parent-Child Groups

Sort subtractors to appear immediately after their parent in the tile's sorted list. During rendering:
- When processing a **positive** surfel: check the next entries for subtractors belonging to this parent, evaluate their densities at the current pixel, subtract, and clamp.

#### Files Modified:

##### [MODIFY] [rasterize_points.cu](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.cu)
- Add new tensor arguments: `betas`, `subtractor_flags`, `parent_ids`
- Pass them through to `CudaRasterizer::Rasterizer::forward()` and `backward()`
- Add gradient output tensors: `dL_dbetas`

##### [MODIFY] [rasterizer_impl.cu](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.cu)
- Allocate per-Gaussian `beta` buffer in `GeometryState`
- Pass `betas` and subtractor metadata through the pipeline

##### [MODIFY] [forward.cu](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.cu)
- **`preprocessCUDA`**: Store `beta` values into geometry buffer, store subtractor flags
- **`renderCUDA`**: Modify the per-pixel loop:
  ```cuda
  // Current: alpha = min(0.99f, opa * exp(-0.5f * rho));
  // New:
  float power = -powf(0.5f * rho, beta);  // Super-Gaussian
  float density = opa * expf(power);
  
  if (is_subtractor) {
      // Accumulate into parent's subtraction buffer
      sub_accum[parent_id] += density;
      continue;  // Don't blend subtractors directly
  } else {
      // Apply accumulated subtraction
      float effective_alpha = max(0.0f, min(0.99f, density - sub_accum[my_id]));
      // ... proceed with alpha blending using effective_alpha
  }
  ```

##### [MODIFY] [backward.cu](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.cu)
- Backpropagate gradients through `max(0, D+ - D_sub)`:
  - $\frac{\partial \alpha_{\text{paired}}}{\partial D_+} = \mathbb{1}[\alpha_{\text{paired}} > 0]$
  - $\frac{\partial \alpha_{\text{paired}}}{\partial D_{-,k}} = -\mathbb{1}[\alpha_{\text{paired}} > 0]$
- Backpropagate through Super-Gaussian: $\frac{\partial}{\partial \beta} \exp(-(0.5\rho)^\beta) = -\ln(0.5\rho) \cdot (0.5\rho)^\beta \cdot \exp(-(0.5\rho)^\beta)$

##### [MODIFY] [__init__.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/diff_surfel_rasterization/__init__.py)
- Add `betas`, `subtractor_flags`, `parent_ids` to `GaussianRasterizationSettings`
- Update `_RasterizeGaussians.forward()` and `backward()` to pass/receive new tensors
- Add `grad_betas` to backward return

##### [MODIFY] [rasterizer.h](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer.h) / [forward.h](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.h) / [backward.h](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.h) / [rasterizer_impl.h](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.h)
- Update function signatures to include new parameters

---

### Component 5: Training Loop — Subtractor Densification & Regularization

#### [MODIFY] [train.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/train.py)

Add to the training loop:
1. **Regularization losses** (from prototype):
   - **Bimodal penalty**: $L_{\text{bimodal}} = 0.01 \cdot \text{mean}(\sigma_{\text{neg}} (1 - \sigma_{\text{neg}}))$
   - **Scale coverage reward**: $L_{\text{scale}} = -0.01 \cdot \text{mean}(s_{\text{pos}})$
   - **Opacity sparsity decay**: $L_{\text{sparsity}} = 0.0005 \cdot (\text{mean}(\sigma_+) + \text{mean}(\sigma_-))$
2. **Subtractor activation schedule**: Start spawning subtractors after iteration `densify_from_iter` (500)
3. **Subtractor pruning**: Every `densification_interval`, prune inactive subtractor slots ($\sigma_{\text{neg}} < 0.05$ or offset magnitude > 2.0)

#### [MODIFY] [gaussian_model.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/scene/gaussian_model.py)

Add new densification methods:
- `activate_subtractor_slots()` — Spawns subtractors at positions of high over-accumulation error (from prototype's `adaptive_interior_error_split`)
- `prune_subtractor_slots()` — Deactivates low-opacity or out-of-bounds subtractor slots
- `compute_subtractor_regularization()` — Returns regularization loss terms

#### [MODIFY] [__init__.py](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/arguments/__init__.py)

Add new `OptimizationParams`:

| Parameter | Default | Description |
|---|---|---|
| `max_subtractor_slots` | `4` | $K$ — max subtractor slots per surfel |
| `neg_offset_lr` | `0.030` | LR for subtractor offsets |
| `neg_opacity_lr` | `0.040` | LR for subtractor opacities |
| `neg_scale_ratio_lr` | `0.030` | LR for subtractor scale ratios |
| `beta_lr` | `0.010` | LR for Super-Gaussian $\beta$ exponent |
| `lambda_bimodal` | `0.01` | Bimodal penalty weight |
| `lambda_sparsity` | `0.0005` | Opacity sparsity decay weight |
| `subtractor_spawn_iter` | `500` | Iteration to start spawning subtractors |
| `init_beta` | `1.0` | Initial $\beta$ (1.0 = standard Gaussian) |

---

## Implementation Order

```mermaid
graph TD
    A["1. GaussianModel params<br/>(gaussian_model.py)"] --> B["2. expand_with_subtractors()<br/>(gaussian_model.py)"]
    B --> C["3. Renderer modifications<br/>(gaussian_renderer/__init__.py)"]
    C --> D["4. CUDA kernel changes<br/>(forward.cu, backward.cu, etc.)"]
    D --> E["5. Training loop integration<br/>(train.py, arguments)"]
    E --> F["6. Rebuild & Test"]
```

Suggested phasing:
1. **Phase 1 (Python-only, no CUDA changes)**: Implement Components 1–2 and test with a "soft" Python-side subtraction that pre-composes the alpha before sending to the existing rasterizer. This validates the parameter management, optimizer handling, and densification logic without touching CUDA.
2. **Phase 2 (CUDA integration)**: Implement Components 3–4 for full per-pixel CUDA subtraction with backward gradients.
3. **Phase 3 (Training integration)**: Implement Component 5 with regularization losses and subtractor spawning.

---

## Verification Plan

### Automated Tests
```bash
# Rebuild CUDA rasterizer after kernel changes
cd 2DGS/submodules/diff-surfel-rasterization && pip install -e .

# Run training on a simple bounded scene with subtractive Gaussians
python train.py -s /path/to/dataset -m output/sub_test --max_subtractor_slots 4 --init_beta 2.0

# Verify gradient flow — no NaN/Inf in subtractor parameter gradients
python -c "import torch; torch.autograd.set_detect_anomaly(True); ..."
```

### Manual Verification
- Compare renders with/without subtractors on the tetrahedron dataset
- Inspect TensorBoard for subtractor count, $\beta$ distribution, and subtractor opacity histograms
- Verify depth and normal maps are coherent with subtractive surfels
- Profile memory usage: ensure $K=4$ subtractor expansion doesn't exceed GPU memory on large scenes
