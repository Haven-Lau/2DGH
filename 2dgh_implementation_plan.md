# 2DGH Implementation Plan — Gaussian-Hermite Kernel for 2DGS

Based on [2DGH: 2D Gaussian-Hermite Splatting](https://arxiv.org/html/2408.16982v1) (arXiv 2408.16982v1).

---

## Background

2DGS uses standard 2D Gaussians: `alpha = min(0.99, opa * exp(-0.5 * rho))` where `rho = u² + v²` in UV-space. This is radially symmetric and decays smoothly — it can't represent sharp edges, non-convex boundaries, or step-like cutoffs at object silhouettes.

**2DGH** replaces this kernel with a **Gaussian-Hermite polynomial expansion** bounded by a **Gaussian-like (GL) activation**, enabling each 2D primitive to deform into high-frequency anisotropic shapes while staying in [0,1] for alpha blending.

---

## Mathematical Formulation

> [!IMPORTANT]
> All formulas below use the **physicist's Hermite convention** consistently, matching the paper's Rodrigues formula in §3.2.

### 1. Physicist's Hermite Polynomials

Defined by the Rodrigues formula:
$$H_k(x) = (-1)^k e^{x^2} \frac{d^k}{dx^k} e^{-x^2}$$

Computed via recurrence:
$$H_0(x) = 1,\quad H_1(x) = 2x,\quad H_{k+1}(x) = 2x\,H_k(x) - 2k\,H_{k-1}(x)$$

Derivative identity:
$$H'_k(x) = 2k\,H_{k-1}(x)$$

### 2. 2DGH Kernel

In the local UV coordinate system (obtained via ray-splat intersection), the kernel is:

$$\psi(u, v) = P_N(u) \cdot P_M(v) \cdot \exp\!\left(-\frac{u^2 + v^2}{2}\right)$$

where:
$$P_N(u) = \sum_{n=0}^{N} c_n H_n(u), \qquad P_M(v) = \sum_{m=0}^{M} d_m H_m(v)$$

- $c_n$, $d_m$: optimizable real-valued coefficients per primitive (total: 2×(N+1) = 20 extra floats per Gaussian)
- $N = M = 9$ (max rank, paper §3.2)
- When $c_0 = 1,\; c_{1..9} = 0,\; d_0 = 1,\; d_{1..9} = 0$: kernel reduces to the original 2DGS Gaussian

### 3. Gaussian-Like (GL) Activation

To clamp the kernel output to [0, 1] (paper §3.3, Eq. 14):
$$A(u, v) = \exp\!\left(-\sigma \cdot |1 - \psi(u,v)|\right)$$

with $\sigma = 5.0$ (constant hyperparameter, not optimized).

**Key property**: When $\psi = 1$ (identity Gaussian at center, $c_0=d_0=1$), $A = \exp(0) = 1.0$. This ensures a smooth, continuous transition from standard 2DGS to 2DGH at iteration 15,000.

Effective opacity:
$$\alpha(u, v) = \min\!\left(0.99,\; \alpha_{\text{base}} \cdot A(u, v)\right)$$

where $\alpha_{\text{base}} = \texttt{sigmoid}(\texttt{raw\_opacity})$ — same as existing 2DGS opacity.

### 4. Backward Pass Gradients

Let $\delta = \dfrac{\partial \mathcal{L}}{\partial \alpha} \cdot \alpha_{\text{base}} \cdot \dfrac{\partial A}{\partial \psi}$ where:

$$\frac{\partial A}{\partial \psi} = A \cdot \sigma \cdot \text{sgn}(1 - \psi)$$

(since $\frac{d}{d\psi}[-\sigma|1-\psi|] = \sigma \cdot \text{sgn}(1-\psi)$, with $\text{sgn}(0) = 0$)

**Gradient w.r.t. base opacity:**
$$\frac{\partial \mathcal{L}}{\partial \alpha_{\text{base}}} = \frac{\partial \mathcal{L}}{\partial \alpha} \cdot A$$

**Gradient w.r.t. Hermite coefficients:**
$$\frac{\partial \mathcal{L}}{\partial c_n} = \delta \cdot H_n(u) \cdot P_M(v) \cdot G_{uv} \qquad \frac{\partial \mathcal{L}}{\partial d_m} = \delta \cdot P_N(u) \cdot H_m(v) \cdot G_{uv}$$

where $G_{uv} = \exp\!\left(-\frac{u^2+v^2}{2}\right)$.

**Gradient w.r.t. UV coordinates** (feeds back into existing 2DGS chain rule for position/rotation/scale):
$$\frac{\partial \psi}{\partial u} = \left[P'_N(u) - u\,P_N(u)\right] P_M(v)\, G_{uv}$$
$$\frac{\partial \psi}{\partial v} = P_N(u) \left[P'_M(v) - v\,P_M(v)\right] G_{uv}$$

where $P'_N(u) = \sum_{n=1}^{N} c_n \cdot 2n \cdot H_{n-1}(u)$ (physicist's derivative).

---

## Training Schedule (Paper §4.2)

1. **Iterations 1–15,000**: Train with standard 2DGS (`active_hermite_rank = -1`, densification, clone/split/prune active). Rasterizer executes vanilla 2DGS kernel.
2. **Iteration 15,000**: Freeze primitive count (no more densification). Set `active_hermite_rank = 0` to enable 2DGH GL activation kernel and activate Hermite coefficient optimizer (`hermite_lr = 1e-3`).
3. **Every 1,000 iterations after 15,000**: Increase active Hermite rank by 1, up to max rank 9.
4. **Total iterations: 30,000** (same as default 2DGS).

---

## Proposed Changes

### Component 1: CUDA Render Kernels

These are the core changes — where the kernel evaluation actually happens.

---

#### [MODIFY] [forward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.cu)

**1a. Add `__device__` Hermite evaluation helper** (new function, ~20 lines):
```cuda
__device__ inline void evalHermite(
    float x, int active_rank,
    const float* coeffs,       // pointer to c_0..c_N for this primitive
    float& P_val,              // output: P_N(x) = sum c_n * H_n(x)
    float& P_deriv             // output: P'_N(x) = sum c_n * H'_n(x)
) {
    float H_prev = 1.0f;       // H_0
    float H_curr = 2.0f * x;   // H_1
    P_val = coeffs[0] * H_prev;
    P_deriv = 0.0f;
    if (active_rank >= 1) {
        P_val += coeffs[1] * H_curr;
        P_deriv += coeffs[1] * 2.0f; // H'_1 = 2*1*H_0 = 2
    }
    for (int k = 2; k <= active_rank; k++) {
        float H_next = 2.0f * x * H_curr - 2.0f * (k-1) * H_prev;
        P_val += coeffs[k] * H_next;
        P_deriv += coeffs[k] * 2.0f * k * H_curr; // H'_k = 2k*H_{k-1}
        H_prev = H_curr;
        H_curr = H_next;
    }
}
```

**1b. Add Hermite data to `renderCUDA` shared memory** (~L294–299):
- Add `hermite_u` and `hermite_v` global pointers as kernel arguments
- Add `active_hermite_rank` as kernel argument
- Add `__shared__ float collected_hermite_u[BLOCK_SIZE * 10]` and `collected_hermite_v[BLOCK_SIZE * 10]` to shared memory block

**1c. Fetch Hermite coefficients in the collective load** (~L330–340):
```cuda
for (int h = 0; h < active_hermite_rank + 1; h++) {
    collected_hermite_u[block.thread_rank() * 10 + h] = hermite_u[coll_id * 10 + h];
    collected_hermite_v[block.thread_rank() * 10 + h] = hermite_v[coll_id * 10 + h];
}
```

**1d. Replace kernel evaluation** (~L362–386):

Currently:
```cuda
float rho3d = (s.x * s.x + s.y * s.y);
// ... low pass filter ...
float rho = min(rho3d, rho2d);
float power = -0.5f * rho;
if (power > 0.0f) continue;
float alpha = min(0.99f, opa * exp(power));
```

Replace with:
```cuda
float rho3d = (s.x * s.x + s.y * s.y);
float2 d = {xy.x - pixf.x, xy.y - pixf.y};
float rho2d = FilterInvSquare * (d.x * d.x + d.y * d.y);

float alpha;
bool use_3d = (rho3d <= rho2d);
if (use_3d) {
    // 2DGH kernel: evaluate in UV space
    float Pu, Pu_d, Pv, Pv_d;
    const float* hu = &collected_hermite_u[j * 10];
    const float* hv = &collected_hermite_v[j * 10];
    evalHermite(s.x, active_hermite_rank, hu, Pu, Pu_d);
    evalHermite(s.y, active_hermite_rank, hv, Pv, Pv_d);
    float G = expf(-0.5f * rho3d);
    float psi = Pu * Pv * G;
    float A = expf(-5.0f * fabsf(1.0f - psi)); // GL activation (Eq. 14), sigma=5
    alpha = min(0.99f, opa * A);
} else {
    // Low-pass filter path (unchanged)
    float power = -0.5f * rho2d;
    if (power > 0.0f) continue;
    alpha = min(0.99f, opa * exp(power));
}
if (alpha < 1.0f / 255.0f) continue;
```

**1e. Update `FORWARD::render()` signature** (~L450–481) to accept new pointers:
```cpp
void FORWARD::render(
    ...,
    const float* hermite_u,     // [P x 10]
    const float* hermite_v,     // [P x 10]
    int active_hermite_rank,
    ...);
```

#### [MODIFY] [forward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.h)

Update `FORWARD::render()` declaration to match new signature (add `hermite_u`, `hermite_v`, `active_hermite_rank` parameters).

---

#### [MODIFY] [backward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.cu)

**2a. Add same `evalHermite` device function** (or include from a shared header).

**2b. Add Hermite data to `renderCUDA` backward kernel** — same shared memory pattern as forward.

**2c. Add `dL_dhermite_u` and `dL_dhermite_v` output pointers** to backward `renderCUDA` kernel arguments.

**2d. Replace backward kernel evaluation** (~L310–443):

Currently at the `rho3d <= rho2d` branch (L399):
```cuda
const float dL_dG = nor_o.w * dL_dalpha;
// ... gradient w.r.t. transMat via dL_ds ...
atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);
```

Replace the `rho3d <= rho2d` branch with 2DGH backward:
```cuda
if (use_3d) {
    // Recompute forward values
    float Pu, Pu_d, Pv, Pv_d;
    evalHermite(s.x, active_hermite_rank, hu, Pu, Pu_d);
    evalHermite(s.y, active_hermite_rank, hv, Pv, Pv_d);
    float G = expf(-0.5f * rho3d);
    float psi = Pu * Pv * G;
    float A_val = expf(-5.0f * fabsf(1.0f - psi)); // GL activation (Eq. 14)

    // dA/dpsi = A * sigma * sgn(1 - psi)
    float sign_1_minus_psi = (1.0f - psi > 0.0f) ? 1.0f : ((1.0f - psi < 0.0f) ? -1.0f : 0.0f);
    float dA_dpsi = A_val * 5.0f * sign_1_minus_psi;

    // delta = dL/dalpha * opa * dA/dpsi
    float delta = dL_dalpha * opa * dA_dpsi;

    // Gradients w.r.t. Hermite coefficients
    for (int n = 0; n <= active_hermite_rank; n++) {
        float Hn_u = evalHn(s.x, n); // evaluate H_n(u) individually
        atomicAdd(&dL_dhermite_u[global_id * 10 + n], delta * Hn_u * Pv * G);
    }
    for (int m = 0; m <= active_hermite_rank; m++) {
        float Hm_v = evalHn(s.y, m);
        atomicAdd(&dL_dhermite_v[global_id * 10 + m], delta * Pu * Hm_v * G);
    }

    // Gradient w.r.t. opacity
    atomicAdd(&(dL_dopacity[global_id]), A_val * dL_dalpha);

    // Gradient w.r.t. UV (s.x, s.y) → feeds into existing transMat chain
    float dpsi_du = (Pu_d - s.x * Pu) * Pv * G;
    float dpsi_dv = Pu * (Pv_d - s.y * Pv) * G;
    float dL_du = delta * dpsi_du;
    float dL_dv = delta * dpsi_dv;

    // Map UV gradients to transMat gradients (same chain rule as existing code)
    const float2 dL_ds = {dL_du + dL_dz * Tw.x, dL_dv + dL_dz * Tw.y};
    // ... (rest of transMat gradient chain same as existing L405-L429)
}
```

**2e. Update `BACKWARD::render()` signature** (~L691–734) to accept `hermite_u`, `hermite_v`, `active_hermite_rank`, `dL_dhermite_u`, `dL_dhermite_v`.

#### [MODIFY] [backward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.h)

Update `BACKWARD::render()` declaration to match new signature.

---

### Component 2: CUDA Plumbing (Dispatch Layer)

These files pass data between PyTorch tensors and the CUDA kernels.

---

#### [MODIFY] [rasterizer.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer.h)

Update `Rasterizer::forward()` signature (L31–54) to add:
```cpp
const float* hermite_u,
const float* hermite_v,
int active_hermite_rank,
```

Update `Rasterizer::backward()` signature (L56–86) to add:
```cpp
const float* hermite_u,
const float* hermite_v,
int active_hermite_rank,
float* dL_dhermite_u,
float* dL_dhermite_v,
```

#### [MODIFY] [rasterizer_impl.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.cu)

**Forward** (L198–341): Add Hermite params to `Rasterizer::forward()` signature, pass them through to `FORWARD::render()` call at L324.

**Backward** (L346–448): Add Hermite params to `Rasterizer::backward()` signature, pass them through to `BACKWARD::render()` call at L399.

#### [MODIFY] [rasterize_points.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.h)

Add `hermite_u`, `hermite_v`, `active_hermite_rank` to `RasterizeGaussiansCUDA()` (L19–38).

Add `hermite_u`, `hermite_v`, `active_hermite_rank` + return `dL_dhermite_u`, `dL_dhermite_v` in `RasterizeGaussiansBackwardCUDA()` (L40–63).

#### [MODIFY] [rasterize_points.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.cu)

**Forward** (L39–134):
- Add `hermite_u`, `hermite_v`, `active_hermite_rank` params to `RasterizeGaussiansCUDA`.
- Pass `.data<float>()` pointers through to `CudaRasterizer::Rasterizer::forward()`.

**Backward** (L136–233):
- Add `hermite_u`, `hermite_v`, `active_hermite_rank` params.
- Allocate `dL_dhermite_u = torch::zeros({P, 10}, ...)` and `dL_dhermite_v = torch::zeros({P, 10}, ...)`.
- Pass through to `CudaRasterizer::Rasterizer::backward()`.
- Add both to the return tuple (grows from 8-tuple to 10-tuple).

#### [MODIFY] [ext.cpp](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/ext.cpp)

No signature changes needed here — pybind11 auto-deduces from the C++ function signatures. But verify it compiles after the `.h` changes.

---

### Component 3: Python Wrapper

#### [MODIFY] [\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/diff_surfel_rasterization/__init__.py)

**3a. Update `GaussianRasterizationSettings`** (L158–170) — add fields:
```python
class GaussianRasterizationSettings(NamedTuple):
    ...
    hermite_u: torch.Tensor     # [P, 10]
    hermite_v: torch.Tensor     # [P, 10]
    active_hermite_rank: int
```

**3b. Update `rasterize_gaussians()` and `_RasterizeGaussians`** — add `hermite_u`, `hermite_v` as separate tensor args (so autograd can track them).

**3c. Update `_RasterizeGaussians.forward()`** (L46–98):
- Add `hermite_u`, `hermite_v` to the args tuple passed to `_C.rasterize_gaussians`.
- Save `hermite_u`, `hermite_v` for backward via `ctx.save_for_backward`.

**3d. Update `_RasterizeGaussians.backward()`** (L100–156):
- Add `hermite_u`, `hermite_v`, `active_hermite_rank` to the args passed to `_C.rasterize_gaussians_backward`.
- Unpack the 10-tuple return (was 8-tuple), extracting `grad_hermite_u`, `grad_hermite_v`.
- Return these two new grads in the `grads` tuple.

**3e. Update `GaussianRasterizer.forward()`** (L188–222):
- Accept `hermite_u=None`, `hermite_v=None` keyword args.
- Pass them through to `rasterize_gaussians()`.

---

### Component 4: Gaussian Model & Rendering Pipeline

#### [MODIFY] [gaussian_model.py](file:///home/nero/code/real-ty/2DGS/scene/gaussian_model.py)

**4a. Add attributes** in `__init__()` (L44–59):
```python
self._hermite_u = torch.empty(0)  # [P, 10]
self._hermite_v = torch.empty(0)  # [P, 10]
self.active_hermite_rank = 0
self.max_hermite_rank = 9
```

**4b. Add properties:**
```python
@property
def get_hermite_u(self):
    return self._hermite_u

@property
def get_hermite_v(self):
    return self._hermite_v
```

**4c. Add `oneupHermiteRank()`:**
```python
def oneupHermiteRank(self):
    if self.active_hermite_rank < self.max_hermite_rank:
        self.active_hermite_rank += 1
```

**4d. Update `create_from_pcd()`** (L124–146):
- After creating other params, initialize:
```python
hermite_u = torch.zeros((N, 10), device="cuda")
hermite_u[:, 0] = 1.0  # c_0 = 1 → identity Gaussian
hermite_v = torch.zeros((N, 10), device="cuda")
hermite_v[:, 0] = 1.0
self._hermite_u = nn.Parameter(hermite_u.requires_grad_(True))
self._hermite_v = nn.Parameter(hermite_v.requires_grad_(True))
```

**4e. Update `training_setup()`** (L148–166):
- Add Hermite params to optimizer (initially lr=0, switched on later):
```python
{'params': [self._hermite_u], 'lr': 0.0, "name": "hermite_u"},
{'params': [self._hermite_v], 'lr': 0.0, "name": "hermite_v"},
```

**4f. Add `activate_hermite_lr()`** method:
```python
def activate_hermite_lr(self, hermite_lr):
    for group in self.optimizer.param_groups:
        if group["name"] in ("hermite_u", "hermite_v"):
            group["lr"] = hermite_lr
```

**4g. Update `capture()` and `restore()`** (L61–93):
- Add `self._hermite_u`, `self._hermite_v`, `self.active_hermite_rank`, `self.max_hermite_rank` to the capture tuple and restore.

**4h. Update PLY I/O:**
- `construct_list_of_attributes()` (L176–188): append `hermite_u_0..9` and `hermite_v_0..9`.
- `save_ply()` (L190–207): add `hermite_u` and `hermite_v` to `np.concatenate`.
- `load_ply()` (L214–255): load `hermite_u_i`, `hermite_v_i` fields; if missing (legacy PLY), default to identity.

**4i. Update densification methods:**
- `densification_postfix()` (L328–346): add `new_hermite_u`, `new_hermite_v` to dict and reassignment.
- `densify_and_split()` (L348–372): replicate `self._hermite_u[selected]` and `self._hermite_v[selected]` for new points.
- `densify_and_clone()` (L374–387): copy Hermite params for cloned points.
- `prune_points()` (L290–304): add `self._hermite_u = optimizable_tensors["hermite_u"]` and same for v.

#### [MODIFY] [gaussian_renderer/\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/gaussian_renderer/__init__.py)

Update `render()` (L19–158):
- Pass Hermite data to `GaussianRasterizationSettings`:
```python
raster_settings = GaussianRasterizationSettings(
    ...,
    hermite_u=pc.get_hermite_u,
    hermite_v=pc.get_hermite_v,
    active_hermite_rank=pc.active_hermite_rank,
)
```
- Pass `hermite_u` and `hermite_v` to `rasterizer()` call (L97–106).

---

### Component 5: Training & CLI

#### [MODIFY] [arguments/\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/arguments/__init__.py)

Add to `OptimizationParams` (L73–95):
```python
self.hermite_lr = 1e-3
self.max_hermite_rank = 9
self.start_hermite_iter = 15000
self.hermite_rank_interval = 1000
```

#### [MODIFY] [train.py](file:///home/nero/code/real-ty/2DGS/train.py)

Add to the training loop (L54–144):

```python
# At iteration 15000: switch to 2DGH mode and activate Hermite optimization
if iteration == opt.start_hermite_iter:
    gaussians.active_hermite_rank = 0
    gaussians.activate_hermite_lr(opt.hermite_lr)

# Coarse-to-fine rank schedule
if iteration >= opt.start_hermite_iter and \
   (iteration - opt.start_hermite_iter) % opt.hermite_rank_interval == 0:
    gaussians.oneupHermiteRank()
```

> [!IMPORTANT]
> The existing `densify_until_iter` default is already `15_000` (see [arguments/\_\_init\_\_.py L93](file:///home/nero/code/real-ty/2DGS/arguments/__init__.py#L93)), which matches the paper's schedule. No change needed — densification naturally stops at iteration 15,000.

#### [MODIFY] [render.py](file:///home/nero/code/real-ty/2DGS/render.py)

The `Scene` + `GaussianModel` handles PLY loading, and `render()` passes through Hermite params. As long as `gaussian_model.py` and `gaussian_renderer/__init__.py` are updated, `render.py` should work without changes. However, verify that the `GaussianModel` constructor doesn't require `max_hermite_rank` — if so, add it.

---

## Full File Checklist

| # | File | Component | Change Type |
|---|---|---|---|
| 1 | [forward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.cu) | CUDA kernel | New evalHermite, replace kernel eval |
| 2 | [forward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.h) | CUDA kernel | Signature update |
| 3 | [backward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.cu) | CUDA kernel | Backward gradients for Hermite |
| 4 | [backward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.h) | CUDA kernel | Signature update |
| 5 | [rasterizer.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer.h) | Dispatch | API signature update |
| 6 | [rasterizer_impl.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.cu) | Dispatch | Pass-through plumbing |
| 7 | [rasterize_points.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.h) | Bindings | Tensor signature update |
| 8 | [rasterize_points.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.cu) | Bindings | Tensor plumbing + grad allocation |
| 9 | [ext.cpp](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/ext.cpp) | Bindings | Verify compiles (auto-deduced) |
| 10 | [\_\_init\_\_.py (diff_surfel)](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/diff_surfel_rasterization/__init__.py) | Python wrapper | Autograd + settings |
| 11 | [gaussian_model.py](file:///home/nero/code/real-ty/2DGS/scene/gaussian_model.py) | Model | Params, PLY, densification |
| 12 | [\_\_init\_\_.py (renderer)](file:///home/nero/code/real-ty/2DGS/gaussian_renderer/__init__.py) | Renderer | Pass Hermite to rasterizer |
| 13 | [\_\_init\_\_.py (arguments)](file:///home/nero/code/real-ty/2DGS/arguments/__init__.py) | Config | CLI hyperparameters |
| 14 | [train.py](file:///home/nero/code/real-ty/2DGS/train.py) | Training | Rank schedule, LR activation |

---

## Verification Plan

### Build Verification
```bash
cd 2DGS/submodules/diff-surfel-rasterization
pip install -e .
```
Must compile without errors. Watch for:
- CUDA register spilling (shared memory for 10×BLOCK_SIZE extra floats per u/v)
- Template instantiation mismatches in backward/forward

### Smoke Test — Identity Equivalence
Train 100 iterations with `--max_hermite_rank 0`. Output PSNR should match vanilla 2DGS exactly (since $c_0=1, d_0=1$ with rank 0 reduces to original kernel).

### Full Training
```bash
python train.py -s <path_to_synthetic_dataset>/chair \
    --model_path outputs/chair_2dgh \
    --iterations 30000
```

### Quantitative Comparison
- Compare PSNR, SSIM, LPIPS against vanilla 2DGS on Synthetic NeRF
- Compare Chamfer Distance on extracted mesh
- Expected: improvements on Synthetic NeRF, possibly mixed on DTU (per paper §4.3)

### Overhead Measurement
- Measure GPU memory increase (expect ~20 extra floats × 4 bytes per Gaussian)
- Measure training speed impact from Hermite evaluation in render loop
