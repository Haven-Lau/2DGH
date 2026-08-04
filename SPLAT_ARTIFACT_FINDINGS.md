# Giant / blob splat artifacts in 2DGS+β — what we found

Investigation log, originally written on `2dgs_exploration`, 2026-08-01/02, kept in sync
on `2dgs_beta`. Written for someone picking this up cold. Plain language, findings first,
dead ends clearly marked.

This copy describes the fixes as shipped on `2dgs_beta` (all committed — see
[`FORK_CHANGES.md`](FORK_CHANGES.md) "Status on this branch"). The one-time sweep
scripts that produced the data below (`run_eval_sweep.sh`, `run_fix_sweep.sh`,
`run_needle_ablation.sh`, `run_nonormal_sweep.sh`, `run_config_matrix.sh`,
`run_ramp_sweep.sh`) and the subtractive negative-Gaussian research track are
`2dgs_exploration`-only.

---

## 1. The problem in one paragraph

Trained models grow a small number of badly broken splats — a few dozen out of a few
hundred thousand. They are invisible in most training views and very visible in novel
views and in the PLY when you look at it. They come in **two kinds**, and no scene we
tested had both:

- **Needles** — enormous thin surfels, up to 40× the whole scene radius, aspect ratios
  up to 187:1, opacity saturated at 1.0. Seen in ship and mic.
- **Inverted blobs** — splats whose `β` went **negative**. The kernel is
  `exp(-0.5 · ρ^(β/2))`, so a negative β flips it inside out: transparent in the middle,
  opaque everywhere out to the culling radius. Seen in lego and drums.

![Stock-rasterizer render of a single splat across negative and small-positive β: the
kernel inverts to a solid disc at β<0, and gets a sharper cusp as β→0.5 from above
](beta-bug-screenshots/1.png)

Four of the eight nerf_synthetic scenes (chair, ficus, hotdog, materials) barely get
either.

---

## 2. What causes it

**The normal-consistency loss (`lambda_normal`).** This is established, not a guess.

The evidence:

1. **Onset is exact.** `lambda_normal` was hard-switched on at iteration 7000
   (`lambda_normal = opt.lambda_normal if iteration > 7000 else 0.0`). In two independent
   runs, `max_scale` sat flat at 0.23–0.25 for six thousand iterations, then:

   | iter | max_scale | normal_loss |
   |---|---|---|
   | 7000 | 0.242 | 0.000000 |
   | 7100 | 0.359 | 0.038577 |
   | 7200 | 1.388 | 0.035988 |
   | 7300 | 2.552 | 0.034862 |

2. **Turning it off stops the growth dead.** With `--lambda_normal 0`, max_scale went
   15.3 → 8.8 → 8.8 and stayed flat, while the control went 19.2 → 57.1 → 137.3.

3. **It is the only loss term pushing growth.** Measured gradient on `_scaling` over 30
   views (negative = grows the splat):

   | term | giants | rest of cloud |
   |---|---|---|
   | L1 | +1.85e-4 | −3.7e-8 |
   | DSSIM | +3.38e-4 | +1.9e-7 |
   | **normal** | **−5.10e-4** | −1.7e-7 |
   | contrast edge | +2.14e-5 | +3.6e-8 |

**Why nothing stops it.** Three things line up:

- The normal loss rewards large flat surfels — a bigger coplanar surfel matches the
  depth-derived normal over a wider area.
- In **uniform-colour regions** the photometric loss has nothing to say, so it never
  pushes back. (Every giant we inspected had SH colour clamped to a flat value.) This is
  not about black vs white background — the splat just re-fits to whatever the uniform
  region is. Confirmed empirically by the user: switching to white background didn't help,
  the error splats simply turned white.
- **Nothing bounds `β` anywhere in the codebase.** `get_beta` returns `_beta` raw, no
  activation, no clamp, no cull. So it can walk through zero and invert the kernel.

**Why it gets worse after iteration 15000.** At `densify_until_iter` the size cull, the
opacity cull *and* `reset_opacity` all stop at once, because they all live inside
`if iteration < opt.densify_until_iter`. Nothing contains anything after that point.

**`reset_opacity` is protective, not causal.** Disabling it made everything ~8× worse
(max_scale 19.75 vs 2.31, inverted splats 10780 vs 420) and the cloud exploded to 2.9M
splats vs 323k. It looks like a nuisance parameter and is load-bearing.

---

## 3. What actually works

**Window the normal loss: give it early, switch it off later.** Best result measured.

The original discovery was `needle_ablation/H_nonormal`: train 20 000 iterations *with*
the normal loss, then resume for 10 000 with `--lambda_normal 0`. The surfels keep the
orientation the regulariser gave them, and stop being pushed to grow by it.

Replicated on all 8 scenes (`output/nonormal_sweep/`):

| scene | baseline | β-clamp + late-prune + ramp | **normal windowed** |
|---|---|---|---|
| chair | 33.270 | 33.290 | **33.296** |
| drums | 21.525 | 24.718 | **25.228** |
| ficus | 35.539 | 35.536 | **35.693** |
| hotdog | 36.217 | 36.216 | **36.312** |
| lego | 20.086 | 33.793 | **33.867** |
| materials | 29.045 | 29.090 | 29.080 |
| mic | 32.821 | 33.225 | **33.365** |
| ship | 29.621 | 29.999 | **30.226** |
| **mean PSNR** | 29.765 | 31.984 | **32.133** |
| **mean SSIM** | 0.9382 | 0.9610 | **0.9617** |

**The surprising part:** the windowed runs still contain the giant splats — lego keeps a
23.9-unit splat and 192 splats with β<1, with no clamping and no pruning — and score
better anyway. At iteration 20 000 the lego baseline already had a 22.7-unit splat and was
fine; by 30 000 the same run had grown it to 186 and collapsed to 20 dB.

**So the harm is the ongoing growth pressure, not the accumulated size.** Cut the pressure
and the photometric term cleans up around what is already there. This is why pruning and
clamping — which attack the accumulated state — are the wrong lever.

### Single-pass windowing is better still, and the model SELF-REPAIRS

Verified in `output/window_sweep/` — one continuous run with `--normal_until_iter 20000`,
no clamp, no pruning:

| scene | variant | PSNR | median | SSIM | max scale | β<1 |
|---|---|---|---|---|---|---|
| lego | baseline | 20.086 | 14.367 | 0.8400 | 186.200 | 180 |
| lego | two-stage resume | 33.867 | 35.267 | 0.9719 | 23.931 | 192 |
| lego | **single-pass** | **35.035** | **35.562** | **0.9787** | **0.406** | **31** |
| materials | baseline | 29.045 | 29.013 | 0.9511 | 0.147 | 1 |
| materials | **single-pass** | **29.147** | **29.124** | **0.9520** | **0.132** | 1 |
| ship | baseline | 29.621 | 30.334 | 0.8777 | 52.014 | 67 |
| ship | two-stage | **30.226** | 30.553 | 0.8863 | 7.156 | 71 |
| ship | single-pass | 30.197 | 30.460 | 0.8859 | 23.132 | 54 |

**Lego ends at max scale 0.406** — a normal surfel — with no clamping and no pruning. At
iteration 20000 that same run had the giants (~22.7, same as baseline). Over the next
10000 iterations with the normal loss off, **they shrank back down on their own.** The
photometric loss repairs them once the growth pressure is gone.

The two-stage resume did *not* get this — it froze the giants at 23.9. Resuming from a
`.ply` wipes Adam's state, and with it the momentum that drives the correction. **Prefer
single continuous runs.**

### Visual inspection of window_sweep (user, primary data — trust over the metrics)

Exact command that produced these:

```bash
python train.py -s <REC>/<scene> -m output/window_sweep/<scene> \
  --iterations 30000 --lambda_contrast_edge 0.04 --sharpen_factor 0.1 \
  --eval --quiet --normal_until_iter 20000 --beta_clamp_max 0
```

Single continuous run, no resume. Only delta from baseline is the normal-loss window.
Nothing clamped, pruned or split. NOTE: `--eval` means these trained on 100 images, not
the 300 the older non-eval models used.

| scene | verdict by eye |
|---|---|
| lego | **clean surface, no background error** — the target result |
| materials | slightly **worse** surface consistency than baseline |
| ship | 3 large high-β background splats at 20k and 30k, **but not at 10k** |

Consequences:

- **Self-repair is scene-dependent, not general.** Lego's giants shrank 22.7 → 0.406 after
  the window closed; ship's only went 52.0 → 23.1 and stayed visible. Do not assume the
  photometric loss will clean up after the pressure is removed.
- **Ship argues for closing the window earlier** (`normal10k`) — at 10k it was still clean,
  by 20k the splats had consolidated.
- **Windowing has a real cost on scenes that never break.** Materials lost surface quality
  for no benefit; it never had the pathology to begin with. A single global cutoff is
  probably wrong — consider scene-dependent, or weakening rather than removing
  (`halfnormal`) on clean scenes.

➡️ Consequence for the 20000-iteration protocol: the window must leave enough iterations
for repair afterwards. 10000 was enough here, so in a 20k run prefer `--normal_until_iter
10000` (10k of repair) over 15000 (only 5k). Config `normal10k` in the matrix.

---

## 3b. The user's visual anchor (important)

Confirmed by eye across all the pre-debugging models: **splats are CLEAN at iteration 5000
and mostly clean at 10000.** Degradation is a late-training phenomenon in every scene.

This lines up exactly with the timeline — `lambda_normal` switches on at 7000, artifacts
appear from 7100, and everything gets worse after 15000 when all culling stops. It also
sets the real goal:

> **keep refining past 10000 without the background creeping in.**

Experiments now run to **20000 iterations, not 30000** — the problem appears between 5000
and 10000 and quality barely moves after 20000. The LR schedule is left at its 30000-step
default, so the first 20000 iterations match the existing 30k runs and
`output/eval_sweep/<scene>/point_cloud/iteration_20000` stays directly comparable.

That reframes the target. We are not trying to repair a broken model; we are trying to
preserve a model that is already good at 10k while continuing to add detail. Any candidate
fix should be judged on whether the 30k result still looks like the 10k one, only sharper.

### Tested: is the normal loss paying for background fill?

`normal_error = 1 - (rend_normal · surf_normal)`. In an empty pixel both terms are ~0, so
the error is **1.0, the maximum**, and the only way to reduce it is to put a splat there —
which in a uniform region is photometrically free. That looked like a clean mechanical
explanation for background creep.

**It did not survive testing.** Restricting the normal loss to surface pixels
(`--normal_mask_alpha 0.5`) cut the loss magnitude as predicted (0.0114 vs 0.0360 at 7200)
but did **not** prevent the onset — max_scale still went 0.220 → 0.656 → 2.019 across
iterations 7000–7200, versus 0.242 → 0.359 → 1.388 for stock. Likely because the giants
live where alpha is already high, so they sit inside the mask and the mask grows with them.

Evidence is thin (one scene, 7300 iterations) and the flag is still available, but the
empty-pixel term is not the driver.

## 4. Dead ends — do not re-run these

Recorded so nobody repeats them.

| Hypothesis | Result |
|---|---|
| Alpha-clamp gradient bug (`alpha = min(0.99, opa·G)` with the backward ignoring the clamp) | Real bug, fixed behind `CLAMP_AWARE_ALPHA_GRAD` in `config.h`, **zero effect** (226.08 vs 184.95 max_scale). The clamp only bites for ρ ≲ 0.57 — a small part of the footprint. |
| Adam transient off the discontinuous `lambda_normal` step | Ramping the term in only delays onset ~200 iterations. Pressure is sustained, not a transient. |
| Per-splat blame / contribution / view-support as a prune criterion | **Worse than plain scale.** A "density < median" guard *excluded the worst offenders* on lego (+0.26 dB instead of +10.28), because the bad splats have error density above median. Loose variants destroyed 0.5–3.3 dB. |
| Ramping `lambda_normal` (`--normal_ramp_iters`) | **Actively harmful.** It was the only thing that touched materials/ficus/chair/hotdog in `fix_sweep` (0–3 splats pruned, 0 β clamped there) and those scenes visibly degraded. Do not use. |
| White background instead of black | No help. Error splats just turn white. |
| Opacity cull in late pruning | Removed 25 826 splats where the size cull needed 48, and turned dark regions transparent. Now off by default (`late_prune_opacity=0`). |

Also refuted: the claim that in-window growth was "arithmetically impossible" under Adam.
Adam's `lr` step bound is an equilibrium property; 1.5–3× `lr` under a non-stationary
objective is normal.

---

## 5. ⚠️ PSNR is unreliable for this problem

Demonstrated, not suspected:

- **A single splat moved test PSNR by 0.0594 dB**; eleven splats (0.005% of the cloud) by
  0.1182 dB. A metric that a dozen primitives can swing is not measuring the reconstruction.
- **Materials showed SSIM +0.0001 and PSNR +0.045 while visibly degrading.** The metrics
  are blind to the surface-consistency problems that matter here.
- Improvements can be extremely uneven. Drums: mean +3.19 dB but **median +0.32**, with
  94/200 views improving >1 dB and 33/200 getting worse. Lego was genuinely broad
  (median +19.4, SSIM +0.136) but you cannot tell which case you have from the mean.

**Judge these models by looking at the PLY and the rendered surfaces.** Use PSNR/SSIM only
as a coarse sanity check, and always look at the per-view distribution, never the mean
alone.

---

## 6. Code changes on this branch

All committed. `2dgs_beta` carries the flags, fixes and TensorBoard scalars below;
`2dgs_exploration` additionally has the one-time sweep scripts that produced the data
in this document (§7).

**Bug fixes (keep):**
- `train.py` — `training_setup()` now runs *after* `load_ply()`. Previously resuming from
  a `.ply` silently trained nothing: `load_ply` rebinds the parameters, so the optimizer
  kept updating orphaned tensors. This is why `materials_beta_0-04_0-1` iteration 20000 and
  30000 are byte-identical.
- `scene/gaussian_model.py` — `load_ply` now resizes `max_radii2D`.
- `train.py` — pruning happens before `scene.save()`, so saved PLYs don't carry a whole
  prune interval of regrowth.
- `cuda_rasterizer/forward.cu` + `rasterizer_impl.cu` — bound the AABB radius before the
  `(int)` cast, signed rect arithmetic, `num_rendered < 0` backstop. Fixes the intermittent
  `illegal memory access` crash (and the driver TDR / host reboot it caused) on mipnerf360.
  **See §8d** — the traceback blames `point_utils.py`, which is innocent. Uncommitted as of
  2026-08-04; needs a clean rebuild to take effect.

**Diagnostics:**
- `train.py` — `DIAG_TILES=1` env var prints per-iteration `r_max` / `n_neg` / tile-instance
  totals. Off and free by default. Keep it: it is the only way to see §8d coming.

**New options (all default to original behaviour unless noted):**

| flag | default | what it does |
|---|---|---|
| `--normal_until_iter` | 0 (off) | switch `lambda_normal` off after this iteration — **the fix that works**, use 20000 |
| `--normal_from_iter` | 7000 | when the normal loss starts (was hardcoded) |
| `--normal_ramp_iters` | 0 (off) | ramp instead of step — **harmful, don't use** |
| `--beta_clamp_min/max` | 1.0 / 64.0 | **ON by default.** Stops β inverting. Do not tighten the max to 8 — chair and mic lose ~1.3 dB |
| `--late_prune_interval` | 0 (off) | cull oversized splats past `densify_until_iter` |
| `--late_prune_size_factor` | 0.05 | cull threshold, × `cameras_extent` |
| `--late_prune_opacity` | 0 (off) | opacity cull — leave off, it makes holes |
| `--normal_mask_alpha` | 0 (off) | restrict normal loss to surface pixels — tested, does not stop onset |
| `--late_clamp_scale` | 0 (off) | bound scale in place instead of deleting |
| `--late_split_interval` | 0 (off) | subdivide oversized splats instead of deleting |
| `--beta_param` | `direct` | `inv` optimizes γ = 1/β so footprint growth is geometrically uniform and β cannot invert — see §8c |
| `--beta_gamma_lr` | 0.0025 | β lr for `inv` mode only; `--beta_lr` does **not** apply there |

**TensorBoard `health/*` scalars** added: `max_scale`, `n_oversized`, `max_aniso`,
`max_beta`, `min_beta`, `n_beta_lt1`, `max_opacity_raw`, `mean_opacity`.

**Rasterizer, three `config.h` toggles:**
- `CLAMP_AWARE_ALPHA_GRAD` — does nothing measurable (226.08 vs 184.95 max_scale — worse,
  not better) — **off** (stock behaviour). `2dgs_exploration`'s installed build predates
  that revert and has it at 1; if you rebuild there and want to compare, flip it back
  knowingly.
- `BETA_AWARE_CUTOFF` — **on**, training-safe. Fixes the footprint-truncation bug in §8b.
- `BETA_COMPACT_SUPPORT` — **off**, render-only (needs a `backward.cu` change to be
  trainable). See §8b.

---

## 7. Tools

On `2dgs_beta` the reusable diagnostic scripts live in `scripts/`, run as
`python scripts/<name>.py ...` from the repo root. The two sweep drivers are
`2dgs_exploration`-only (they produced the data in §8, not something you need to
re-run to use β).

| script | what it does |
|---|---|
| `scripts/diagnose_beta_blobs.py` | β / size / anisotropy distributions across a run's checkpoints; flags oversized splats and prints the worst offenders |
| `scripts/splat_stats.py` | per-splat contribution and blame via autograd (no CUDA change needed); leave-one-out ΔPSNR |
| `scripts/validate_prune_rule.py` | scores candidate prune rules built from train statistics against held-out PSNR |
| `scripts/prune_giants.py` | strips oversized splats out of a trained PLY, no retraining |
| `scripts/render_worst_sbs.py` | GT \| render \| abs-error side-by-sides for the worst-scoring views, scored with nerfbaselines' PSNR/SSIM/LPIPS |
| `scripts/beta_line_experiment.py` | synthetic PLY of N splats in a row differing only in β, rendered from 4 angles — isolates kernel/footprint behaviour with no training involved (`--betas`, `--tag`, `--outdir`) |
| `scripts/beta_line_compare.py` | stacks two `beta_line_experiment.py` output dirs into before/after sheets |
| `run_eval_sweep.sh` *(2dgs_exploration only)* | trains all 8 scenes with `--eval` + dumps stats |
| `run_needle_ablation.sh` *(2dgs_exploration only)* | the original 4-arm ablation on ship |

All need the `2dgs` conda env: `/home/nero/miniconda3/envs/2dgs/bin/python`.

---

## 8. Data on disk

| directory | what it is |
|---|---|
| `output/eval_sweep/` | 8 scenes, `--eval`, stock config — **the baseline** |
| `output/fix_sweep/` | 8 scenes, ramp + β clamp + late prune (ramp makes this a bad config) |
| `output/nonormal_sweep/` | 8 scenes, normal loss windowed at 20k — **the best result** |
| `output/needle_ablation/` | ship, 8 arms incl. `H_nonormal` (visually cleanest ship) |
| `output/rootcause/` | lego, 3 arms isolating the iteration-7000 trigger |
| `output/window_sweep/` | single-pass `--normal_until_iter 20000` verification |

⚠️ Any model trained without `--eval` has its test images in the training set — the
nerf_synthetic loader folds `transforms_test.json` into training when `eval=False`. Numbers
from those models are not generalisation numbers.

---

## 8b. β is truncated by a β-blind footprint, in both renderers

**2026-08-04.** Separate from the giant-splat problem, but it distorts every visual
comparison of β, so read this before judging a low-β result by eye.

### The kernel and its real support

`alpha = opa * exp(-0.5 * rho^(β/2))`, `rho` = squared Mahalanobis distance. The radius
at which that reaches the 1/255 cull threshold is

```
c(β) = (2 * ln(255 * opa))^(1/β)        ~= 11.06^(1/β) at opa = 0.99
```

| β | 0.25 | 0.5 | 1 | 2 | 4 | 8 | 64 |
|---|---|---|---|---|---|---|---|
| c(β) | 14963 | 122 | 11.1 | 3.33 | 1.82 | 1.35 | 1.04 |

β = 2 is the *only* value for which 3σ is the right support. Below 2 the true support
explodes; above 2 it shrinks below 3σ and nothing is lost.

### Both renderers clip at a fixed, β-independent radius

| | where the support is decided | clip radius | clip shape | alpha still present at the clip |
|---|---|---|---|---|
| CUDA | `forward.cu` `preprocessCUDA`, `cutoff = 3.0f`; `compute_aabb` → `getRect` | rho = 9 | **axis-aligned square, quantized to 16px tiles** | β=2: 1.1%, β=1: 22%, β=0.5: 42% |
| spark | `splatFragment.glsl`, `if (z2 > adjustedStdDev*adjustedStdDev) discard`, `maxStdDev = sqrt(8)` | rho = 8 | **circle** | β=2: 1.8%, β=1: 24%, β=0.5: 43% |

Two extra CUDA details that make it worse than the numbers suggest: `radius` is a single
scalar (`max(extent.x, extent.y)`), so the footprint is a *square* even for an anisotropic
splat; and the per-pixel blend loop has **no radius test at all** (`if (power > 0.0f)
continue` can never fire, since `rho >= 0`), so every pixel in the tile rectangle is
blended and the splat stops dead at the rectangle edge.

**This is why the same low-β PLY shows a blocky square halo in the CUDA renders and a
clean-edged disc in spark.** Same disease, different clip geometry. spark clips slightly
tighter (rho 8 vs 9). High β is not clipped in either renderer — at β=64 the support is
1.04σ, well inside both.

**The spark side is fixed** (2026-08-04) — `../spark/FORK_CHANGES.md` §1b, plan and
implementation notes in `../spark/BETA_FOOTPRINT_FIX_PLAN.md`. Spark is a viewer with no
backward pass, so a forward fix there was the whole job: `betaStdDev()` sizes the quad
from β (capped at 12σ), `betaFalloffCompact()` renormalizes the kernel to reach zero at
that radius. Gated on `enableBeta`, so non-β content is untouched. Code-verified, not yet
visually verified.

**The CUDA side is now fixed for sizing, not for renormalization** (see below) — so a
low-β splat rendered by `train.py` and the same splat in the web viewer still don't show
*exactly* the same footprint (CUDA truncates at the cutoff, spark renormalizes to zero
there), even though neither one clips to a small square anymore. Compare the two via
`scripts/beta_line_experiment.py`, or accept the small remaining difference until
`BETA_COMPACT_SUPPORT` gets a matching `backward.cu` change.

Reproduce with `scripts/beta_line_experiment.py`: N splats in a row, identical but for β.
`output/beta_line/{before,after,negative}`. Negative β inverts the kernel outright —
transparent core, fully opaque everywhere else, filling the whole footprint (same
mechanism as the §1 screenshot above).

### Fixed (2026-08-04, shipped on `2dgs_beta`)

The footprint-sizing half of this is fixed and **on by default**: `BETA_AWARE_CUTOFF` in
`cuda_rasterizer/config.h`, default **1**. Sizes the tile footprint from
`beta_cutoff(β, opa)` (capped at `MAX_CUTOFF 12.0`) instead of the hardcoded 3σ.

The key move that makes it training-safe without touching `backward.cu`: the beta-aware
size only drives a new `tile_radii[]`, used solely for tiling/`duplicateWithKeys`.
`radii[]` — the value `train.py` accumulates into `max_radii2D` and prunes on — stays the
old beta-blind 3σ statistic, computed separately. `backward.cu` only ever gates on
`radii[idx] > 0` and derives per-pixel gradients from `rho`, with no reference to any
cutoff, so a differently-sized (but correctly differentiated) pixel set needed no backward
change. Also cheaper on typical trained models — above β=2.188 the honest cutoff is
*smaller* than stock 3.0: measured mean tile-area multiplier 0.18× on `drums_sharp` (β
median 9.7), 0.21× on `lego_sharp`, 0.35× on `ficus`, against 2.06× on
`stump_edge_sharpen` (β median 1.9, unbounded scene, unclamped) where the low-β tail
dominates.

Rendered with the shipped default (`BETA_AWARE_CUTOFF=1`, `BETA_COMPACT_SUPPORT=0`), over
`β = 1..16` — the clamped range `--beta_clamp_min/max` actually allows in training — no
hard-edged squares anywhere in it:

![Shipped default over the clamped range (β>=1): smooth discs, no clipped squares](beta-bug-screenshots/4.png)

The renormalization half is **still off, still render-only**: `BETA_COMPACT_SUPPORT`
(the old `BETA_AWARE_CUTOFF`'s other job, split out), default **0**. Rescales the kernel
to reach exactly zero at the cutoff (`G' = (G - G_cut) / (1 - G_cut)`) instead of just
truncating there. Unlike the sizing fix, this one *does* change per-pixel color, so
`backward.cu` would need to reconstruct the same renormalized kernel to stay correct —
not done. Verified visually pre-split, before the training-safety fix separated the two
concerns (stock `cutoff=3.0` vs cutoff **+** compact support combined):

Single view (`face_on`):

![Before/after beta-aware cutoff + compact support, face-on view, β=0.25..8](beta-bug-screenshots/2.png)

Across camera angles (`face_on`, `elev30`, `elev60`, `az35`):

![Before/after beta-aware cutoff + compact support across four camera angles](beta-bug-screenshots/3.png)

⚠️ **Do not train with `BETA_COMPACT_SUPPORT=1`.** `backward.cu` still reconstructs the
un-windowed `G = exp(-0.5*rho^(β/2))`, so forward and backward would disagree and
gradients would be wrong. `BETA_AWARE_CUTOFF` alone (the shipped default) has no such
problem.

⚠️ **`config.h` edits alone do not trigger a rebuild.** setuptools keys off `.cu`
timestamps and does not track headers. `pip install` will report success and reuse stale
objects. `rm -rf submodules/diff-surfel-rasterization/build` first (back it up rather
than deleting if you want to compare before/after — that's how the screenshots above were
produced). This also means any past flip of `CLAMP_AWARE_ALPHA_GRAD` or `BETA_AWARE_CUTOFF`
that was not accompanied by a `.cu` edit may never have taken effect.

---

## 8c. β reparameterization: `--beta_param inv`

**2026-08-04.** β is a bad coordinate to run gradient descent in. Since
`ln c = ln(11.06)/β = 2.4036/β`, the support radius responds to a fixed β step by wildly
different amounts across the range — and Adam does *not* absorb this, because it holds the
step size constant in **parameter** units, which is exactly the wrong uniformity:

| β | 8 | 4 | 2 | 1 | 0.5 |
|---|---|---|---|---|---|
| Δc for a 0.01 step in β | 0.0005 | 0.003 | 0.020 | 0.27 | 11.7 |

~23000× spread. A splat at β=0.6 is one bad step from β=0.5 and a 40× footprint.

**`--beta_param inv` optimizes γ = 1/β instead.** `ln c = 2.4036 · γ` exactly, so a
constant step moves the footprint by a constant *factor* anywhere in the range. The clamp
becomes γ ∈ [1/64, 1], and since γ never has to approach zero to reach any valid β, the
kernel **cannot invert by gradient descent** — the negative-β failure is structurally
unreachable rather than clamped after the fact.

No CUDA change: `get_beta` returns `1/γ` and autograd supplies the chain rule. **The PLY
always stores β**, both modes, so viewers, `diagnose_beta_blobs.py` and cross-mode loading
all keep working.

Verified (`get_beta` round-trip; PLY β column; all four save/load mode combinations;
**rendered image bit-identical** between modes at equal β; `dL/dγ = -(1/γ²)·dL/dβ` to
1.2e-5; `clamp_beta` projects correctly in both spaces; `d(ln c)/dγ = 2.4036` constant
over β = 1…32).

Status: **works, lightly tested.** ship at `--beta_param inv` looked fine to the user and
β stayed inside [1, 64]. lego 2000-iter smoke pair (not a real comparison — 2000 iters,
one scene, PSNR at this length is noise):

| | test PSNR | β p25 | β p50 | β p75 | β p99 |
|---|---|---|---|---|---|
| direct | 28.50 | 3.89 | 5.04 | 6.08 | 8.79 |
| inv | 28.12 | 4.53 | 7.88 | 14.62 | 64.0 |

⚠️ **`inv` mode reads `beta_gamma_lr`, not `beta_lr`.** They are separate knobs; changing
`beta_lr` has no effect on an `inv` run. γ spans 0.98 where β spans 63, so the original
`beta_gamma_lr = 0.0025` traversed the whole range in ~390 steps against ~6300 for β —
which is why β runs much higher in the table above and ~1% of splats pin at the ceiling.

**Current default is `beta_gamma_lr = 1e-4`**, set 2026-08-04 to match traversal time
rather than local step size. The lego table above predates it and was measured at 0.0025 —
**re-measure before drawing any conclusion from it.** The ship `inv` run the user checked
visually was also at 0.0025.

⚠️ `.pth` checkpoints store the raw tensor without the mode. Resume with the same
`--beta_param` you trained with.

---

## 8d. `illegal memory access` crashes: the AABB radius overflows `int`

**2026-08-04.** Fixed. Symptom is a `RuntimeError: CUDA error: an illegal memory access was
encountered` with a traceback pointing at `point_utils.py:10`, `(view.world_view_transform.T).inverse()`.
**That line is innocent** — it is a cuSOLVER call and therefore the first *synchronizing*
op after the rasterizer, so it inherits an error raised asynchronously in a CUDA kernel
launched earlier. Ignore the traceback location entirely.

### The chain

1. A surfel seen near edge-on gives a degenerate homography and `compute_aabb` diverges.
   Radii of 1e7–1e9 px on a 1245×825 frame are **routine, from iteration 50 onward** — this
   is endemic to 2DGS, not something β or this fork introduced.
2. Normally harmless: `getRect` clamps the rectangle to the tile grid, so a large radius
   costs nothing.
3. Fatal when `radii[idx] = (int)radius` in `forward.cu` **overflows to negative** once
   radius crosses `INT_MAX` (2.147e9).
4. A negative radius inverts the rect in `getRect` — `rect_min` clamps up to `grid.x`,
   `rect_max` clamps down to `0`.
5. `rect_min`/`rect_max` are `uint2`, so `rect_max - rect_min` **underflows to ~4.29e9**
   instead of 0. The `== 0` early-out does not fire, because the wrapped product is nonzero.
6. That one splat injects billions of phantom tile instances into the prefix sum,
   `num_rendered` comes back garbage, `BinningState` is undersized, and `duplicateWithKeys`
   writes far out of bounds.

Consequences beyond the Python traceback: the OOB writes trigger a **display driver TDR**
(black flash), and in the worst observed case took Windows down entirely. It looks exactly
like a hardware fault and is not one — do not go chasing PSU, undervolt, or VRAM temps.

### Why it is intermittent

It needs one unlucky splat to cross `INT_MAX` in one particular frame, so the same command
can run 30k clean and then die at 4860. Bigger scenes fail more: mipnerf360 crashed
repeatedly while nerf_synthetic never did, because 800×800 with ~300k splats rarely produces
an extreme enough projection. **Failure to reproduce proves nothing here.**

### Diagnosing it

`DIAG_TILES=1` in `train.py` (off by default, free when unset) prints per-iteration
`r_max` / `n_neg` / tile-instance totals from the returned `radii`. The signature is
`r_max` climbing through a fraction of `INT_MAX` in the iterations before the crash:

```
[DIAG 5378] *** NEGATIVE/NEAR-OVERFLOW RADIUS *** max=1122287744 (0.52x INT_MAX)
[DIAG 5479] *** NEGATIVE/NEAR-OVERFLOW RADIUS *** max=1694976256 (0.79x INT_MAX)
[DIAG 5525] *** NEGATIVE/NEAR-OVERFLOW RADIUS *** max=1902731392 (0.89x INT_MAX)
                                          <- crash at 5580
```

`n_neg` stays 0 even at the crash: the iteration that finally crosses is the one that dies,
so Python never receives its `radii`. Use `PYTHONUNBUFFERED=1` — `tqdm.write` goes to
block-buffered stdout when redirected, and a TDR loses the buffer.

⚠️ **Tile-instance overflow was investigated and is NOT the cause.** `num_rendered` really
is a signed `int` read from a `uint32` sum, so >2^31 instances would corrupt it — but
measured peak on stump is 8.1e6, **0.4% of the threshold**. Do not re-run this analysis.

### The fix

`forward.cu` `preprocessCUDA`, before the cast:

```cpp
if (!isfinite(radius) || radius <= 0.0f) return;
radius = min(radius, (float)max(W, H));
```

plus signed rect arithmetic (`int rect_w/rect_h`, early-out on `<= 0`) feeding
`tiles_touched`, and a `num_rendered < 0` throw in `rasterizer_impl.cu` as a loud backstop
instead of silent corruption.

**Not purely behaviour-preserving.** The clamp changes nothing — `getRect` clamped anyway —
but the `isfinite` guard *culls* NaN-extent splats that were previously painted across their
whole clamped rectangle. Measured tile instances at iter 50 halved (2,047,267 → 956,481).
Those splats were rendering as full-frame blocky garbage, so this is plausibly a fix for the
giant-splat artifact too, but that is **not verified** — every pre-fix mipnerf360 run crashed,
so there is no completed baseline to compare quality against.

Verified: stump `images_4` 30k clean, `r_max` pinned at 1245 = `max(W,H)` for the whole run,
zero warnings, PSNR 27.95, `output/stump_fixed`. Pre-fix binary backed up at
`~/rasterizer_backup_2026-08-04/`.

⚠️ That run was built with `CLAMP_AWARE_ALPHA_GRAD 1`, before the revert to 0 later the same
day (`d4c1162`). The radius fix is independent of that flag, so the crash fix carries over —
but **the 27.95 PSNR was measured under flag = 1** and is not a baseline for the current
build. There is still no pre-fix mipnerf360 baseline at any flag value, because every
pre-fix run crashed.

⚠️ Rebuild with `rm -rf submodules/diff-surfel-rasterization/build` and
`pip install --no-build-isolation ...` — see §8b on headers, and note that plain
`pip install` fails outright because the isolated build env has no `torch`.

---

## 9. Open questions

1. Does single-pass `--normal_until_iter 20000` match the two-stage resume? (Adam state.)
   Verification was mid-flight in `output/window_sweep/` — check it.
2. What is the best cutoff? 20000 came from a checkpoint that happened to exist, not from
   reasoning. 12k and 15k are untested.
3. Is windowing better than decaying the normal loss smoothly?
4. Everything here is nerf_synthetic — eight object-centric scenes with near-identical
   scale statistics. mipnerf360 is untested and is where a threshold like
   `0.05 × cameras_extent` is most likely to break.
5. `lambda_dist` has the same hardcoded step pattern (`if iteration > 3000`) and is
   currently inert at 0.0 — it would produce the same problem if enabled.
