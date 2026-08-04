# Random Seeding + Random Splitting for 2DGS(+β) — Implementation Plan

**Branch:** `2dgs_exploration` (off `2dgs_neg` @ `3c45e64`)
**Upstream reference:** [Chengbo-Wang/Exploration-for-GS](https://github.com/Chengbo-Wang/Exploration-for-GS)
**Date:** 2026-07-31

---

## 1. What the reference actually does

Two gradient-independent ("exploration") densification operators bolted onto vanilla 3DGS, to escape what the
authors call the *Blur Trap*:

| Operator | Targets | Mechanism | Reference default |
|---|---|---|---|
| **Random seeding** (`seed_explore`) | *Far-side* blur trap — distant structure (sky, mountains, skyline) never gets enough depth gradient to densify | Sample N brand-new Gaussians uniformly in a box around the point cloud, random RGB, scale/opacity modulated by distance | `num=100`, `interval=100`, `until=15000` |
| **Random splitting** (`split_explore`) | *Near-side* blur trap — 2D-gradient saturation on big near-camera Gaussians (foliage, clutter) | Sample N Gaussians with probability ∝ `mean(scaling)`, split each into 2 smaller ones, delete the parent | `num=20`, `interval=1`, `until=15000` |

Neither operator looks at gradients. Seeding also **raises the world-space prune threshold from `0.1×extent` to
`10.0×extent`**, otherwise fresh large seeds are culled before they can be optimized. That last detail is not
cosmetic — it is what makes seeding work at all, and it is also the single most dangerous change for us (§5.1).

Reference code layout (all self-contained in `gaussian_exploration/`):
`config.py` (dataclass + YAML + `sys.argv` sniffing for `--explore_cfg`), `densify_util.py` (seed sampling and new-Gaussian
parameter synthesis), `exploration_model.py` (`GaussianExploreModel(GaussianModel)` with `explore_step`, `seed_explore`,
`split_explore`, and an overridden `densify_and_prune`).

---

## 2. Why it doesn't drop in — our fork's deltas

Our [scene/gaussian_model.py](scene/gaussian_model.py) has diverged from the 3DGS model the reference subclasses:

| # | Delta | Where | Consequence |
|---|---|---|---|
| D1 | **`_beta` is a 7th optimized parameter** (per-Gaussian exponent in `exp(-d^β)`, rasterizer-side) | [gaussian_model.py:53](scene/gaussian_model.py:53), [:346](scene/gaussian_model.py:346) | Every `densification_postfix` call needs `new_beta`. Reference's call sites pass `new_tmp_radii` instead → immediate `TypeError`. |
| D2 | **No `tmp_radii`** | our `prune_points`/`densify_and_prune` | Delete all `tmp_radii` plumbing from ported code; do **not** re-introduce it. |
| D3 | **`_scaling` is `[N,2]`, not `[N,3]`** (surfels) | [:142](scene/gaussian_model.py:142) | Seed synthesis must emit `[N,2]`. Split sampling must zero-pad the 3rd axis so offsets stay *in the surfel plane* — cf. [densify_and_split:378](scene/gaussian_model.py:378). Reference's `torch.normal(mean=zeros(3), std=stds)` on 2-vectors is a shape error, and even reshaped would push children off the surface. |
| D4 | **`densify_and_prune(max_grad, min_opacity, extent, max_screen_size)`** — no `radii` argument | [:411](scene/gaussian_model.py:411), called at [train.py:158](train.py:158) | Override must match *our* signature. |
| D5 | **`densification_postfix` zeroes `xyz_gradient_accum` / `denom` / `max_radii2D`** for the whole cloud | [:364-366](scene/gaussian_model.py:364) | With `split interval=1` this wipes densification statistics *every iteration*, so the normal gradient-driven `densify_and_clone`/`densify_and_split` at [train.py:156](train.py:156) sees a 1-sample average instead of a 100-sample one. This silently guts baseline densification. See §3.2 — this is the most important correctness issue in the port. |
| D6 | **Scene has `cameras_extent` but not the scene center**; reference measures "distance" as `‖xyz‖` from the *world origin* | [scene/\_\_init\_\_.py:69](scene/__init__.py:69) | Only correct for origin-centred scenes (NeRF-synthetic). On our COLMAP captures (mipnerf360, kaggle-garage) the origin is arbitrary, so the distance-modulated scale/opacity heuristic is meaningless. Fix by carrying `nerf_normalization["translate"]` through as a scene centre. |
| D7 | Config is auto-loaded by sniffing `sys.argv` for `--explore_cfg` | reference `config.py` | Our repo already parametrizes everything through `OptimizationParams` (`beta_lr`, `lambda_contrast_edge`, `sharpen_factor`…), and `cfg_args` logging depends on it. Use argparse, not the YAML/argv-sniffing machinery. |

---

## 3. Design decisions

### 3.1 Subclass, not surgery
Add `gaussian_exploration/` as a package and a `GaussianExploreModel(GaussianModel)` subclass; `train.py` picks the
class based on a flag. `--explore_mode none` must construct plain `GaussianModel` and reproduce current `2dgs_neg`
behaviour **bit-for-bit** — that is our control arm, and it should be verified by a short identical-seed run before
any experiment is trusted.

### 3.2 Preserve densification statistics (deviation from reference)
Override `densification_postfix` in the subclass to **pad** the stats tensors instead of resetting them:

```python
n_new = new_xyz.shape[0]
self.xyz_gradient_accum = torch.cat([self.xyz_gradient_accum, torch.zeros((n_new, 1), device="cuda")])
self.denom            = torch.cat([self.denom,            torch.zeros((n_new, 1), device="cuda")])
self.max_radii2D      = torch.cat([self.max_radii2D,      torch.zeros((n_new,),   device="cuda")])
```

Rationale: with `split interval=1`, resetting means `grads = accum/denom` at [gaussian_model.py:412](scene/gaussian_model.py:412)
is computed over a *single* iteration, so `densify_grad_threshold=0.0002` (tuned for a 100-iteration mean) no longer
means what it means in the baseline. Padding keeps gradient densification intact and makes the comparison honest.
Expose as `--explore_preserve_stats` (default **on**) so we can A/B it against faithful-reference behaviour.

### 3.3 Distance is measured from the scene centre, not the origin
Store `self.scene_center` on `Scene` from `scene_info.nerf_normalization["translate"]` (it is `-center`, so negate),
pass it into the model at `create_from_pcd` time or into `explore_step`, and use `‖xyz − center‖` everywhere the
reference uses `‖xyz‖`. Without this, D6 makes seeding effectively random-scale on all our COLMAP scenes.

### 3.4 Hard caps
Reference `split_only` adds ~+20 Gaussians *per iteration* for 15 000 iterations (net +N per step, parents deleted)
→ up to ~+300 k Gaussians, on a model that carries an extra `_beta` param and a heavier rasterizer. Add
`--explore_max_points` (default e.g. 3 000 000): all operators become no-ops above it, with one warning line.

---

## 4. Implementation steps

### Step 1 — `gaussian_exploration/densify_util.py`
Port `sampling_seed` / `new_gaussian_parameter` with these changes:
* `new_scaling` → `[N,2]`, `torch.ones((num, 2), device="cuda") * scaling_inverse_activation(...)` (D3).
* `scale_per_dist = torch.mean(self.get_scaling / dist)` where `dist = ‖xyz − scene_center‖.clamp_min(eps)` (D3+D6).
* **Clamp before `log`**: `scaling_inverse_activation` is `torch.log` — a seed landing at the scene centre gives
  `log(0) = -inf` → NaN parameters that propagate through the optimizer. `clamp_min(1e-8)` on the argument.
* Emit `new_beta = torch.full((num, 1), 2.0)` matching the `create_from_pcd` default at [:146](scene/gaussian_model.py:146) (D1).
* Drop `new_tmp_radii` (D2).
* Return the dict keyed to *our* `densification_postfix` argument names (`new_opacities`, `new_beta`).

Two upstream bugs **not** to port:
* `sampling_seed` computes a box of the right *size* from `min/max` but recentres it on `mean(xyz)` — so it is not
  the bounding box it claims to be. Sample the actual AABB (`min + rand*(max-min)`); with a heavy-tailed COLMAP
  cloud, also consider a percentile AABB (e.g. 1st/99th) so a handful of far outliers don't blow the box up.
* `random_noise` mode does `mean_gaussians[torch.randperm(num_sample)]`, which permutes indices `0..num_sample-1`
  and therefore always jitters the *first* `num_sample` Gaussians rather than a random subset. Use
  `torch.randint(0, N, (num_sample,))`.

### Step 2 — `gaussian_exploration/exploration_model.py`
`GaussianExploreModel(GaussianModel)` with:
* `explore_step(iteration, densify_from_iter, cameras_extent)` — same gating as the reference
  (`iteration > densify_from_iter and iteration < until and iteration % interval == 0`), one branch per operator.
* `seed_explore(...)` — calls the util, then `densification_postfix(...)`; guard on `num > 0` and on the point cap.
* `split_explore(...)` — sampling probability `∝ mean(get_scaling, dim=-1)`, then the *2DGS* split math copied from
  [densify_and_split:377-390](scene/gaussian_model.py:377): zero-pad `stds` to 3 columns, sample, rotate, offset,
  divide scaling by `0.8*N`, inherit `_features_*`, `_opacity`, **and `_beta`**; then `prune_points` the parents with
  the padded mask. Guard `num_samples ≤ N_points` for `multinomial(replacement=False)`.
* `densify_and_prune(max_grad, min_opacity, extent, max_screen_size)` — our 4-arg signature (D4), identical to the
  base except the world-space prune factor at [:421](scene/gaussian_model.py:421) becomes
  `self._explore_cfg.big_point_threshold` when seeding is enabled.
* the padded `densification_postfix` override from §3.2.

### Step 3 — arguments
Add to `OptimizationParams` in [arguments/\_\_init\_\_.py](arguments/__init__.py):
`explore_mode` (`"none"|"seed"|"split"|"both"`), `explore_seed_num=100`, `explore_seed_interval=100`,
`explore_seed_until=15000`, `explore_big_point_threshold=10.0`, `explore_split_num=20`, `explore_split_interval=1`,
`explore_split_until=15000`, `explore_preserve_stats=True`, `explore_max_points=3000000`.
These land in `cfg_args` automatically via `prepare_output_and_logger`, so every run is self-describing —
no separate YAML plumbing needed.

### Step 4 — `train.py`
```python
GM = GaussianExploreModel if opt.explore_mode != "none" else GaussianModel
gaussians = GM(dataset.sh_degree, opt)          # cfg read from OptimizationParams
```
and inside the existing `if iteration < opt.densify_until_iter:` block at [train.py:152](train.py:152), after the
`densify_and_prune` call:
```python
if opt.explore_mode != "none":
    gaussians.explore_step(iteration, opt.densify_from_iter, scene.cameras_extent)
```
Order matters: exploring *after* prune means new seeds survive at least until the next prune cycle.
Also add `total_points` is already logged; add a TB scalar for seeds/splits added per step so we can see the operator
firing.

### Step 5 — `Scene`
Store `self.scene_center = -np.array(scene_info.nerf_normalization["translate"])` alongside `cameras_extent`
at [scene/\_\_init\_\_.py:69](scene/__init__.py:69) and hand it to the model (§3.3).

### Step 6 — smoke tests
* `--explore_mode none` vs current `main`-branch train for 500 iters, fixed seed → identical PSNR/point count.
* `--explore_mode seed --iterations 1000` → point count steps up by exactly `explore_seed_num` every 100 iters, no NaNs.
* `--explore_mode split --iterations 1000` → point count grows ~`+num` per iteration, `_beta` tensor stays the same
  length as `_xyz` (this is exactly the class of bug that bit us before — see the `prune_points`/`_beta` `IndexError`
  in [2d_beta_summary.md](2d_beta_summary.md)).
* `save_ply` → `load_ply` round-trip after exploration, since PLY attribute count depends on `_scaling.shape[1]`.

---

## 5. Risks specific to *our* system

### 5.1 The `10.0 × extent` prune threshold vs. surface reconstruction — biggest risk
Raising the world-space cull from `0.1×extent` to `10×extent` lets enormous surfels survive. In 3DGS these are
harmless background blobs that improve novel-view PSNR. In 2DGS they are *surfaces*: they will show up in the TSDF
mesh extraction (`render.py --skip_mesh` off / `utils/mesh_utils.py`) as sheets across the scene, and they interact
badly with the depth-distortion (`lambda_dist`) and normal-consistency (`lambda_normal`) regularizers that only
switch on at iterations 3000/7000 ([train.py:93-94](train.py:93)). Mitigations to test in this order:
1. intermediate thresholds (`0.5`, `1.0`, `2.0` × extent) rather than the reference `10.0`;
2. a **seed grace period** — tag seed birth iteration, exempt seeds from the big-point cull for ~500 iterations,
   then re-apply the normal `0.1×extent` rule. Strictly better than a global relaxation and cheap to implement
   (one `int32` buffer that rides along in `prune_points`/`densification_postfix`).

### 5.2 β interaction
New seeds start at `β=2` (ordinary Gaussian). Split children inherit the parent's β. Neither is obviously right —
a freshly seeded surfel with a learned-sharp β from elsewhere would be worse, so inheritance-on-split /
default-on-seed is the conservative choice, but watch `beta_lr=0.01` pulling new Gaussians around quickly.
If β drifts to extreme values on seeds, clamp β for the first few hundred iterations of a seed's life.

### 5.3 Opacity reset collision
`opacity_reset_interval=3000` clamps *all* opacities to 0.01, below `opacity_cull=0.05`. Seeds born shortly before a
reset get ~0 iterations to earn their opacity back before the next prune. Consider skipping the seed step within
~200 iterations after a reset, or measure how many seeds actually survive (log survival rate — worth a TB scalar).

### 5.4 Scene selection — the method may simply not apply to most of our data
The Blur Trap is an *unbounded-scene* phenomenon. `nerf_synthetic/*` (chair, lego, materials — where most of our
current outputs live) is bounded, white-background, and has neither a far-side nor a near-side trap. Testing there
will show noise or a regression, not a result. Use `recordings/mipnerf360/{garden,stump,bicycle,treehill}` —
`stump`/`treehill` for far-side (sky/background), `garden`/`bicycle` for near-side (foliage) — plus
`recordings/kaggle-garage` as our own capture.

### 5.5 Cost
`split interval=1` adds a `multinomial` + tensor-concat + `prune_points` on *every* iteration; `prune_points` and
`cat_tensors_to_optimizer` rebuild all 7 parameter tensors and their Adam state each call. Expect a meaningful
iteration-time regression on top of the point-count growth. Measure `iter_time` (already logged) before drawing
quality conclusions per unit wall-clock.

---

## 6. Experiment matrix

| Run | `explore_mode` | Notes |
|---|---|---|
| A (control) | `none` | must match current `2dgs_neg` exactly |
| B | `seed` | reference defaults, `big_point_threshold=10.0` |
| B′ | `seed` | `big_point_threshold ∈ {0.5, 1.0}` — the surfel-safe variant (§5.1) |
| C | `split` | `num=20, interval=1` |
| C′ | `split` | `num=200, interval=10` — same budget, 10× less overhead (§5.5) |
| D | `both` | reference `base.yaml` |
| E | ablation | D with `--explore_preserve_stats` flipped (§3.2) |

Scenes: `stump`, `garden`, `kaggle-garage`. Metrics: PSNR/SSIM/LPIPS via [metrics.py](metrics.py), plus point count,
peak VRAM, mean `iter_time`, final `rend_dist`/`normal_loss`, **and an extracted mesh for each run** — a PSNR win
that destroys the mesh is not a win for this fork.

---

## 7. Open questions

1. Do we want exploration to interact with the negative/subtractive Gaussian work on this branch, or stay orthogonal
   for now? (Plan above assumes orthogonal — seeds are ordinary positive Gaussians.)
2. Keep the reference's YAML config surface for compatibility with their `full_eval.py`, or go argparse-only (§ Step 3
   assumes argparse-only)?
3. Is 15 000 the right `until` for us given `densify_until_iter=15000` already, or should exploration stop earlier so
   the last 15 k iterations are pure refinement?
