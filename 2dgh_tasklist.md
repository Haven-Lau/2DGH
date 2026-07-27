# 2DGH Implementation Task List

Detailed breakdown of [2dgh_implementation_plan.md](file:///home/nero/code/real-ty/2DGS/2dgh_implementation_plan.md).
Tasks are ordered by dependency — complete each component top-to-bottom before moving to the next.

---

## Phase 0: Preparation

- [ ] **0.1** Create a git branch: `git checkout -b feature/2dgh`
- [ ] **0.2** Verify vanilla 2DGS compiles and runs a short smoke test (50 iters) to establish baseline
- [ ] **0.3** Record baseline PSNR on a synthetic scene (e.g. `chair`) for later comparison

---

## Phase 1: CUDA Render Kernels (forward + backward)

> These are the core mathematical changes. Everything else is plumbing.

### 1A: Forward Kernel

- [x] **1A.1** Create shared Hermite helper header
  - File: `cuda_rasterizer/hermite.h` (NEW)
  - Add `#pragma once`, includes
  - Implement `__device__ inline void evalHermite(float x, int active_rank, const float* coeffs, float& P_val, float& P_deriv)` using physicist's recurrence: $H_0=1, H_1=2x, H_{k+1}=2xH_k - 2kH_{k-1}$
  - Implement `__device__ inline float evalHn(float x, int n)` — evaluate a single $H_n(x)$ (needed for per-coefficient backward gradients)

- [x] **1A.2** Update `forward.h` — `FORWARD::render()` signature
  - File: [forward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.h) L53–68
  - Add parameters: `const float* hermite_u`, `const float* hermite_v`, `int active_hermite_rank`

- [x] **1A.3** Update `renderCUDA` kernel template signature
  - File: [forward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/forward.cu) ~L252–272
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank` as kernel arguments
  - Add `#include "hermite.h"`

- [x] **1A.4** Add shared memory for Hermite coefficients
  - File: forward.cu ~L294–299
  - Add: `__shared__ float collected_hermite_u[BLOCK_SIZE * 10];`
  - Add: `__shared__ float collected_hermite_v[BLOCK_SIZE * 10];`

- [x] **1A.5** Add Hermite coefficient fetch in collective load block
  - File: forward.cu ~L330–340
  - Inside `if (range.x + progress < range.y)` block:
  - Add bounds check `if (coll_id < P)` before copying `hermite_u[coll_id * 10 + h]` → `collected_hermite_u[thread_rank * 10 + h]`
  - Loop `for (int h = 0; h <= min(max(0, active_hermite_rank), 9); h++)`
  - Same for `hermite_v`

- [x] **1A.6** Replace Gaussian kernel evaluation with 2DGH kernel
  - File: forward.cu L362–386
  - Current: `float power = -0.5f * rho; ... alpha = min(0.99f, opa * exp(power));`
  - New: check `if (active_hermite_rank < 0)`:
    - **Pre-15k 2DGS mode (`active_hermite_rank < 0`)**: run standard 2DGS kernel `alpha = min(0.99f, opa * exp(power))`
    - **Post-15k 2DGH mode (`active_hermite_rank >= 0`)**: branch on `rho3d <= rho2d`:
      - **3D path**: call `evalHermite` for u and v, compute `psi = Pu * Pv * G`, apply GL activation `A = exp(-5 * |1 - psi|)`, set `alpha = min(0.99f, opa * A)`
      - **2D low-pass path**: keep existing `exp(-0.5f * rho2d)` unchanged

- [x] **1A.7** Update `FORWARD::render()` wrapper function
  - File: forward.cu L450–481
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank` to signature and pass through to `renderCUDA<<<>>>` call

- [x] **1A.8** Compile test — forward only
  - Temporarily stub backward changes
  - Run `pip install -e .` in diff-surfel-rasterization to verify forward compiles

### 1B: Backward Kernel

- [x] **1B.1** Update `backward.h` — `BACKWARD::render()` signature
  - File: [backward.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.h) L23–43
  - Add: `const float* hermite_u`, `const float* hermite_v`, `int active_hermite_rank`, `float* dL_dhermite_u`, `float* dL_dhermite_v`

- [x] **1B.2** Update backward `renderCUDA` kernel template signature
  - File: [backward.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/backward.cu) ~L190–240
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank`, `dL_dhermite_u`, `dL_dhermite_v` as kernel arguments
  - Add `#include "hermite.h"`

- [x] **1B.3** Add shared memory for Hermite coefficients in backward kernel
  - File: backward.cu (same pattern as forward)
  - Add `__shared__ float collected_hermite_u[BLOCK_SIZE * 10]` and `collected_hermite_v[BLOCK_SIZE * 10]`

- [x] **1B.4** Add Hermite coefficient fetch in backward collective load
  - File: backward.cu (same pattern as forward 1A.5)
  - Add bounds check `if (coll_id < P)` before reading `hermite_u` / `hermite_v` into shared memory

- [x] **1B.5** Replace backward kernel evaluation in `rho3d <= rho2d` branch
  - File: backward.cu L399–443
  - Currently: `const float dL_dG = nor_o.w * dL_dalpha;` → transMat gradients → `atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);`
  - If `active_hermite_rank < 0`: execute standard 2DGS backward chain
  - If `active_hermite_rank >= 0`: execute 2DGH backward path:
     - [x] **1B.5a** Re-evaluate forward: call `evalHermite` for u, v; compute `psi`, `A_val = exp(-5|1-psi|)`
     - [x] **1B.5b** Compute `dA/dpsi = A * 5 * sgn(1 - psi)`
    - [x] **1B.5c** Compute `delta = dL_dalpha * opa * dA_dpsi`
    - [x] **1B.5d** Accumulate Hermite coefficient gradients:
      - Loop `n = 0..active_rank`: `atomicAdd(&dL_dhermite_u[id*10+n], delta * H_n(u) * Pv * G)`
      - Loop `m = 0..active_rank`: `atomicAdd(&dL_dhermite_v[id*10+m], delta * Pu * H_m(v) * G)`
    - [x] **1B.5e** Compute opacity gradient: `atomicAdd(&dL_dopacity[id], A * dL_dalpha)`
    - [x] **1B.5f** Compute UV gradients for transMat chain:
      - `dpsi_du = (Pu_d - u*Pu) * Pv * G`
      - `dpsi_dv = Pu * (Pv_d - v*Pv) * G`
      - `dL_ds = {delta * dpsi_du + dL_dz * Tw.x, delta * dpsi_dv + dL_dz * Tw.y}`
    - [x] **1B.5g** Keep existing transMat gradient chain (L405–429) using the new `dL_ds`

- [x] **1B.6** Keep `rho2d < rho3d` branch unchanged (low-pass filter path)

- [x] **1B.7** Update `BACKWARD::render()` wrapper function
  - File: backward.cu L691–734
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank`, `dL_dhermite_u`, `dL_dhermite_v` to signature and pass to `renderCUDA<<<>>>`

- [x] **1B.8** Compile test — full forward + backward
  - `pip install -e .`

---

## Phase 2: CUDA Dispatch Plumbing

> These files connect PyTorch tensors ↔ raw CUDA pointers. Mechanical signature changes.

- [x] **2.1** Update `rasterizer.h` — `Rasterizer::forward()` signature
  - File: [rasterizer.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer.h) L31–54
  - Add: `const float* hermite_u`, `const float* hermite_v`, `int active_hermite_rank`

- [x] **2.2** Update `rasterizer.h` — `Rasterizer::backward()` signature
  - File: rasterizer.h L56–86
  - Add: `const float* hermite_u`, `const float* hermite_v`, `int active_hermite_rank`, `float* dL_dhermite_u`, `float* dL_dhermite_v`

- [x] **2.3** Update `rasterizer_impl.cu` — `Rasterizer::forward()` implementation
  - File: [rasterizer_impl.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.cu) L198–341
  - Add Hermite params to function signature
  - Pass `hermite_u`, `hermite_v`, `active_hermite_rank` through to `FORWARD::render()` call at L324–339

- [x] **2.4** Update `rasterizer_impl.cu` — `Rasterizer::backward()` implementation
  - File: rasterizer_impl.cu L346–448
  - Add Hermite params to function signature
  - Pass through to `BACKWARD::render()` call at L399–420

- [x] **2.5** Update `rasterize_points.h` — forward function declaration
  - File: [rasterize_points.h](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.h) L18–38
  - Add: `const torch::Tensor& hermite_u`, `const torch::Tensor& hermite_v`, `const int active_hermite_rank`

- [x] **2.6** Update `rasterize_points.h` — backward function declaration
  - File: rasterize_points.h L40–63
  - Add same input params + expand return tuple from 8 to 10 tensors (add `dL_dhermite_u`, `dL_dhermite_v`)

- [x] **2.7** Update `rasterize_points.cu` — `RasterizeGaussiansCUDA()` forward
  - File: [rasterize_points.cu](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/rasterize_points.cu) L39–134
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank` params
  - Add `CHECK_INPUT(hermite_u); CHECK_INPUT(hermite_v);`
  - Pass `.data<float>()` pointers to `CudaRasterizer::Rasterizer::forward()` at L107–131

- [x] **2.8** Update `rasterize_points.cu` — `RasterizeGaussiansBackwardCUDA()` backward
  - File: rasterize_points.cu L136–233
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank` params
  - Allocate gradient tensors: `dL_dhermite_u = torch::zeros({P, 10}, ...)`, `dL_dhermite_v = torch::zeros({P, 10}, ...)`
  - Pass through to `CudaRasterizer::Rasterizer::backward()` at L199–229
  - Update return tuple (L232): add `dL_dhermite_u`, `dL_dhermite_v`

- [x] **2.9** Verify `ext.cpp` compiles (no manual changes needed — pybind11 auto-deduces)
  - File: [ext.cpp](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/ext.cpp)

- [x] **2.10** Full compile test
  - `cd 2DGS/submodules/diff-surfel-rasterization && pip install -e .`
  - Must succeed with zero errors

---

## Phase 3: Python Wrapper (`diff_surfel_rasterization`)

- [x] **3.1** Update `GaussianRasterizationSettings` NamedTuple
  - File: [\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/submodules/diff-surfel-rasterization/diff_surfel_rasterization/__init__.py) L158–170
  - Add fields: `hermite_u: torch.Tensor`, `hermite_v: torch.Tensor`, `active_hermite_rank: int`

- [x] **3.2** Update `rasterize_gaussians()` function signature
  - File: same, L21–42
  - Add `hermite_u`, `hermite_v` as tensor arguments (tracked by autograd)

- [x] **3.3** Update `_RasterizeGaussians.forward()`
  - File: same, L44–98
  - Add `hermite_u`, `hermite_v` to `ctx.save_for_backward` (L97)
  - Add `hermite_u`, `hermite_v`, `active_hermite_rank` to the `args` tuple passed to `_C.rasterize_gaussians` (L60–80)

- [x] **3.4** Update `_RasterizeGaussians.backward()`
  - File: same, L100–156
  - Retrieve saved `hermite_u`, `hermite_v` from `ctx.saved_tensors`
  - Add to `args` passed to `_C.rasterize_gaussians_backward` (L109–130)
  - Unpack 10-tuple return (was 8): extract `grad_hermite_u`, `grad_hermite_v`
  - Add to `grads` tuple (L144–154) — now 11 elements (was 9, adding 2 Hermite grads)

- [x] **3.5** Update `GaussianRasterizer.forward()`
  - File: same, L188–222
  - Add keyword args `hermite_u=None`, `hermite_v=None`
  - Pass through to `rasterize_gaussians()` call (L212–222)

- [x] **3.6** Python import test
  - `python -c "from diff_surfel_rasterization import GaussianRasterizationSettings; print('OK')"`

---

## Phase 4: Gaussian Model & Renderer

### 4A: GaussianModel

- [x] **4A.1** Add Hermite attributes to `__init__()`
  - File: [gaussian_model.py](file:///home/nero/code/real-ty/2DGS/scene/gaussian_model.py) L44–59
  - Add: `self._hermite_u = torch.empty(0)`, `self._hermite_v = torch.empty(0)`
  - Add: `self.active_hermite_rank = -1` (pre-15k baseline mode; set $\ge 0$ post-15k), `self.max_hermite_rank = 9`

- [x] **4A.2** Add properties
  - `get_hermite_u` → returns `self._hermite_u`
  - `get_hermite_v` → returns `self._hermite_v`

- [x] **4A.3** Add `oneupHermiteRank()` method
  - Increment `self.active_hermite_rank` if below `self.max_hermite_rank`

- [x] **4A.4** Add `activate_hermite_lr(hermite_lr)` method
  - Loop optimizer param groups, set lr for groups named `"hermite_u"` and `"hermite_v"`

- [x] **4A.5** Update `create_from_pcd()`
  - File: L124–146
  - After existing param creation, init `_hermite_u` and `_hermite_v` as `nn.Parameter`:
    - Shape `(N, 10)`, zeros everywhere, column 0 set to 1.0

- [x] **4A.6** Update `training_setup()`
  - File: L148–166
  - Add to optimizer param list `l`:
    - `{'params': [self._hermite_u], 'lr': 0.0, "name": "hermite_u"}`
    - `{'params': [self._hermite_v], 'lr': 0.0, "name": "hermite_v"}`

- [x] **4A.7** Update `capture()` and `restore()`
  - File: L61–93
  - Add `self._hermite_u`, `self._hermite_v`, `self.active_hermite_rank`, `self.max_hermite_rank` to the capture tuple
  - Restore them in `restore()`

- [x] **4A.8** Update `construct_list_of_attributes()`
  - File: L176–188
  - Append `'hermite_u_0'` through `'hermite_u_9'` and `'hermite_v_0'` through `'hermite_v_9'`

- [x] **4A.9** Update `save_ply()`
  - File: L190–207
  - Add `self._hermite_u.detach().cpu().numpy()` and `self._hermite_v` to `np.concatenate`

- [x] **4A.10** Update `load_ply()`
  - File: L214–255
  - Try loading `hermite_u_0..9` and `hermite_v_0..9` fields
  - If not present (legacy PLY): default to identity (col 0 = 1, rest = 0)
  - Assign to `self._hermite_u` and `self._hermite_v` as `nn.Parameter`

- [x] **4A.11** Update `densification_postfix()`
  - File: L328–346
  - Add `"hermite_u": new_hermite_u`, `"hermite_v": new_hermite_v` to dict `d`
  - Reassign `self._hermite_u` and `self._hermite_v` from `optimizable_tensors`

- [x] **4A.12** Update `densify_and_split()`
  - File: L348–372
  - Add: `new_hermite_u = self._hermite_u[selected_pts_mask].repeat(N, 1)`
  - Add: `new_hermite_v = self._hermite_v[selected_pts_mask].repeat(N, 1)`
  - Pass to `densification_postfix()`

- [x] **4A.13** Update `densify_and_clone()`
  - File: L374–387
  - Add: `new_hermite_u = self._hermite_u[selected_pts_mask]`
  - Add: `new_hermite_v = self._hermite_v[selected_pts_mask]`
  - Pass to `densification_postfix()`

- [x] **4A.14** Update `prune_points()`
  - File: L290–304
  - Add: `self._hermite_u = optimizable_tensors["hermite_u"]`
  - Add: `self._hermite_v = optimizable_tensors["hermite_v"]`

### 4B: Renderer

- [x] **4B.1** Update `render()` in `gaussian_renderer/__init__.py`
  - File: [\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/gaussian_renderer/__init__.py) L37–51
  - Add to `GaussianRasterizationSettings(...)`:
    - `hermite_u=pc.get_hermite_u`
    - `hermite_v=pc.get_hermite_v`
    - `active_hermite_rank=pc.active_hermite_rank`

- [x] **4B.2** Update `rasterizer()` call
  - File: same, L97–106
  - Pass `hermite_u=pc.get_hermite_u`, `hermite_v=pc.get_hermite_v` to the rasterizer forward call

---

## Phase 5: Training Loop & Arguments

- [x] **5.1** Add CLI hyperparameters to `OptimizationParams`
  - File: [arguments/\_\_init\_\_.py](file:///home/nero/code/real-ty/2DGS/arguments/__init__.py) L73–95
  - Add:
    - `self.hermite_lr = 1e-3`
    - `self.max_hermite_rank = 9`
    - `self.start_hermite_iter = 15000`
    - `self.hermite_rank_interval = 1000`

- [x] **5.2** Add Hermite LR activation & rank start to training loop
  - File: [train.py](file:///home/nero/code/real-ty/2DGS/train.py) ~L58 (after `gaussians.update_learning_rate`)
  - Add:
    ```python
    if iteration == opt.start_hermite_iter:
        gaussians.active_hermite_rank = 0
        gaussians.activate_hermite_lr(opt.hermite_lr)
    ```

- [x] **5.3** Add Hermite rank schedule to training loop
  - File: train.py ~L61 (near SH degree increase)
  - Add:
    ```python
    if iteration >= opt.start_hermite_iter and \
       (iteration - opt.start_hermite_iter) % opt.hermite_rank_interval == 0:
        gaussians.oneupHermiteRank()
    ```

- [x] **5.4** Pass `max_hermite_rank` to GaussianModel constructor (if needed)
  - File: train.py L34
  - Consider: `gaussians = GaussianModel(dataset.sh_degree, max_hermite_rank=opt.max_hermite_rank)`
  - Or set after construction: `gaussians.max_hermite_rank = opt.max_hermite_rank`

---

## Phase 6: Verification

### 6A: Build

- [x] **6A.1** Clean rebuild of CUDA extension
  ```bash
  cd 2DGS/submodules/diff-surfel-rasterization
  pip install -e . --no-build-isolation
  ```

- [x] **6A.2** Verify Python import
  ```bash
  python -c "from diff_surfel_rasterization import GaussianRasterizer; print('OK')"
  ```

### 6B: Identity Equivalence Test

- [ ] **6B.1** Train 200 iters with `--max_hermite_rank 0`
  - With rank 0, `P_N(u) = c_0 * H_0(u) = 1` at center (u=0), so `psi(0,0) = 1 * 1 * exp(0) = 1`
  - GL activation: `A = exp(-5 * |1 - 1|) = exp(0) = 1.0` → identity behavior ✓
  - **Expected**: should behave identically to vanilla 2DGS (verify same PSNR within floating point tolerance)

> [!NOTE]
> With the corrected GL activation `exp(-σ|1-ψ|)`, the identity test should pass cleanly: at rank 0 with c₀=d₀=1, the activation evaluates to 1.0 at the Gaussian center, exactly matching vanilla 2DGS behavior. No bypass flag needed.

### 6C: Training Test

- [ ] **6C.1** Run full 30k training on Synthetic NeRF `chair`
  ```bash
  python train.py -s <path>/chair --model_path outputs/chair_2dgh --iterations 30000
  ```

- [ ] **6C.2** Compare PSNR/SSIM/LPIPS vs. vanilla 2DGS baseline (from Phase 0)

- [ ] **6C.3** Extract mesh and compute Chamfer Distance
  ```bash
  python render.py --model_path outputs/chair_2dgh --skip_test
  ```

### 6D: Checkpoint Compatibility

- [ ] **6D.1** Save a 2DGH checkpoint at 30k
- [ ] **6D.2** Load it with `render.py` and verify rendering works
- [ ] **6D.3** Load a legacy vanilla 2DGS PLY — verify Hermite fields default to identity

---

## Dependency Graph

```
Phase 0 (prep)
    │
    ▼
Phase 1A (forward.cu) ──────┐
    │                        │
Phase 1B (backward.cu) ◄─────  (shares hermite.h)
    │
    ▼
Phase 2 (dispatch plumbing: rasterizer.h → rasterizer_impl.cu → rasterize_points.cu/.h)
    │
    ▼
Phase 3 (Python wrapper: diff_surfel_rasterization/__init__.py)
    │
    ▼
Phase 4A (gaussian_model.py) ──► Phase 4B (gaussian_renderer/__init__.py)
    │                                │
    ▼                                ▼
Phase 5 (train.py + arguments/__init__.py)
    │
    ▼
Phase 6 (verification)
```
