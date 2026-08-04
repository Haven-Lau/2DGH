# Changes in this fork

This is `2dgs_beta` — the curated, "keep this working" branch. It's forked
from `2dgs_exploration` (itself layered on `2dgs_neg` and upstream 2D
Gaussian Splatting plus community README additions, merge-base `335ad61`)
and carries everything needed to train and render the learnable
per-Gaussian shape exponent β (generalized exponential / GEF kernel) on
2DGS, fully committed. It deliberately drops:

- the one-time investigation sweep scripts (`run_eval_sweep.sh`,
  `run_fix_sweep.sh`, `run_needle_ablation.sh`, `run_nonormal_sweep.sh`,
  `run_ramp_sweep.sh`, `run_config_matrix.sh`) that produced the data
  behind [`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md),
- the standalone subtractive "negative Gaussian" research prototype (§2
  below — never merged into the CUDA pipeline, orthogonal to β),
- and one-off ad hoc verification scripts (`test_beta.py`, `verify_beta.py`,
  `test_opts.py`, `test_contrast_edge_sharpening.py`,
  `test_scene_sharpen_loading.py`).

All of the above still live on `2dgs_exploration`, which is the full
research history this branch was distilled from.

## 1. Learnable per-Gaussian shape exponent β (production feature)

Generalizes the fixed Gaussian kernel `exp(-d)` into a super/sub-Gaussian
kernel `exp(-d^β)` with a learnable exponent per primitive — β > 1 gives a
flatter, boxier top with a sharper edge falloff; β < 1 gives a sharper peak
with heavier tails; β = 2 is exactly the standard Gaussian. This is wired all
the way through the real training/rendering pipeline, not just prototyped:

- **CUDA rasterizer** (`submodules/diff-surfel-rasterization`): forward and
  backward kernels evaluate and backprop through β
  (`cuda_rasterizer/forward.cu:401` and friends: `alpha = opacity * exp(-0.5 *
  rho^(beta/2))`). Committed in the submodule (`5b50d96`, "Add learnable
  per-Gaussian shape exponent (beta) and Hermite kernel support"), plus
  follow-up commits adding three `config.h` toggles: `CLAMP_AWARE_ALPHA_GRAD`
  (off — measured zero effect), `BETA_AWARE_CUTOFF` (**on** — sizes the tile
  footprint from the real β-dependent cutoff instead of a beta=2-only
  hardcoded 3σ, training-safe), `BETA_COMPACT_SUPPORT` (off — the
  render-only kernel renormalization `BETA_AWARE_CUTOFF` used to also do;
  needs a `backward.cu` change before it's trainable). See §8b of
  [`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md) for why.
- [`scene/gaussian_model.py`](scene/gaussian_model.py) — `_beta` added as a
  full optimizable parameter: init, densify/split/clone, prune, PLY save/load
  (with a backward-compatible default of `2.0` for PLYs with no `beta`
  column), optimizer param group.
- [`gaussian_renderer/__init__.py`](gaussian_renderer/__init__.py) — passes
  `betas=pc.get_beta` into the rasterizer call.
- [`arguments/__init__.py`](arguments/__init__.py) — `beta_lr` hyperparameter.
- Validated by training `nerf_synthetic/chair` for 15,000 iterations
  end-to-end, and by the full `nerf_synthetic` sweeps in
  [`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md) (the training
  journal for that first run, `2d_beta_summary.md`, is exploration-only —
  see `2dgs_exploration`).
- Trained β is genuinely non-trivial on some runs (e.g.
  `output/hotdog_beta_0-04_0-25`: mean 3.19, range 1.10–11.47) but exactly
  `2.0` everywhere on others (`chair_15k`, `lego_2dgs_beta`) — those runs never
  actually pushed β away from standard Gaussian, so β rendering is a no-op on
  them.

Nothing in the raw kernel stops β from going negative, which inverts it —
transparent core, opaque everywhere else out to the cull radius:

![Negative β inverts the kernel: transparent core, opaque halo, growing with |β|](beta-bug-screenshots/1.png)

`--beta_clamp_min/max` (default `1.0`/`64.0`, **on by default**) exists
specifically to keep training from reaching this region — see
[`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md) §1 for how this
shows up in real trained scenes (lego, drums) and §8c for `--beta_param inv`,
a reparameterization that makes the negative region structurally
unreachable rather than clamped after the fact.

## 2. Subtractive "negative Gaussian" splatting (2D research prototype, not on this branch)

A standalone, non-CUDA research track exploring **paired positive/negative
Gaussians** (`α = max(0, G+ − ΣG−)`) to carve sharp edges/holes without
needle-thin splats. Kept separate from the β work above — never merged into
the CUDA pipeline; it's 2D-only prototyping. **The source and planning docs
for this live only on `2dgs_exploration`**, not on `2dgs_beta`.

- `subtractive_2d_prototype.py` (1566 lines) —
  v1: G+ paired with K=4 subtractor slots, gradient-driven spawning, periodic
  pruning, live web dashboard on port 8080.
- `subtractive_2d_v2.py` (1320 lines) — v2: **removed
  the subtractors** to isolate whether learnable β alone fixes real-photo
  fitting (subtraction destabilized alpha blending on photographic textures
  like `astronaut`/`coffee`/`camera`).
- Results in `2dnegs_experiments.md`: +3.2 dB PSNR
  over standard 2DGS on synthetic shapes, plus a chronological log of
  "error structure tensor" spawning, aspect-ratio fixes, and a 50x speedup
  pass on the prototype's PyTorch loop.
- Planning docs: `2dnegs.md`, `2dnegs_implementation_plan.md`, `v2_summary.md`.
- **Not ported into the 3D CUDA rasterizer** — the docs list this explicitly
  as the next step, not yet taken.

## 3. Training/rendering pipeline improvements

- [`utils/loss_utils.py`](utils/loss_utils.py) — Sobel-based
  `contrast_edge_loss`, wired into [`train.py`](train.py) via
  `lambda_contrast_edge`.
- [`utils/image_utils.py`](utils/image_utils.py) +
  [`utils/camera_utils.py`](utils/camera_utils.py) — optional sharpening
  filter applied to GT images at load time (`sharpen_factor`).
- [`train.py`](train.py) — live PSNR (EMA) logging, resume training directly
  from a `.ply` checkpoint (not just `.pth`), more frequent test/save
  iterations.
- [`render.py`](render.py) — rewritten `--render_path` to stream a 720-frame,
  2000×2000 "2-loop" orbit video (zoom in on the second loop) straight to disk
  as JPEG instead of buffering in RAM — fixes a ~46 GB RAM blowup / WSL crash
  that the naive `GaussianExtractor.reconstruction()` accumulation caused.
- [`utils/mesh_utils.py`](utils/mesh_utils.py) — same streaming-to-disk fix
  for mesh/image export, dropped redundant GT-image dumping, PNG → JPEG.
- [`scene/colmap_loader.py`](scene/colmap_loader.py) /
  [`scene/dataset_readers.py`](scene/dataset_readers.py) — broadened
  supported COLMAP camera models (SIMPLE_RADIAL, RADIAL, OPENCV — not just
  PINHOLE), needed for this pipeline's real-world captures.

## 4. Tooling & scripts

- [`web_viewer.py`](web_viewer.py) — standalone MJPEG live web viewer with
  orbit-camera mouse controls, bridging to `train.py`'s `network_gui` socket
  (port 6009), CSV metrics logging (`viewer_metrics.csv`).
- [`run_colmap.py`](run_colmap.py) — `pycolmap`-based automated SfM
  preprocessing helper.
- [`render_orbit_frames.py`](render_orbit_frames.py),
  [`render_sharpen_comparison.py`](render_sharpen_comparison.py) — auxiliary
  render/comparison scripts.
- `scripts/` — reusable β/giant-splat diagnostic tools, run as
  `python scripts/<name>.py ...` from the repo root:
  - [`scripts/splat_stats.py`](scripts/splat_stats.py) — per-splat
    contribution/blame via autograd, leave-one-out ΔPSNR.
  - [`scripts/diagnose_beta_blobs.py`](scripts/diagnose_beta_blobs.py) —
    β/size/anisotropy distributions across a run's checkpoints.
  - [`scripts/prune_giants.py`](scripts/prune_giants.py) — strips oversized
    splats out of a trained PLY, no retraining.
  - [`scripts/validate_prune_rule.py`](scripts/validate_prune_rule.py) —
    scores candidate prune rules against held-out PSNR.
  - [`scripts/render_worst_sbs.py`](scripts/render_worst_sbs.py) — GT |
    render | error side-by-sides for the worst-scoring views.
  - [`scripts/beta_line_experiment.py`](scripts/beta_line_experiment.py),
    [`scripts/beta_line_compare.py`](scripts/beta_line_compare.py) —
    synthetic PLY of splats differing only in β, isolates kernel/footprint
    behaviour with no training involved.

  See [`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md) §7 for what
  each one is for. The one-time investigation sweep scripts these tools
  supported (`run_eval_sweep.sh`, `run_fix_sweep.sh`, etc.) and the ad hoc
  verification scripts (`test_beta.py`, `verify_beta.py`, ...) are
  exploration-only — see `2dgs_exploration`.

## 5. `compress_splat.py` — compression for the web viewer

Quantizes a trained PLY (positions to float16, log-scale to uint8, rotation
to normalized int8, opacity to activated uint8, SH DC/rest to range-clamped
int8, β to log-quantized uint8; drops always-zero normals entirely) and
gzips the result into a bespoke `.bgsz` container. Built specifically because
β has no slot in any standard splat interchange format (`.spz`, `.ksplat`,
...), so there was no compatibility to lose by making this project-specific.

```bash
python3 compress_splat.py output/<run>/point_cloud/iteration_30000/point_cloud.ply
```

Measured on real files from this repo: ~6.2–6.5x smaller than the source PLY,
with position error <0.03%, activated opacity <0.2%, β <1% relative — the
decoder lives in the paired [`real-ty/spark`](../spark) fork (see that repo's
`FORK_CHANGES.md`) and was verified to round-trip through Spark's actual WASM
PLY decoder with exact splat-count preservation before being wired into the
viewer. The original `.ply` is untouched — `.bgsz` is an additional artifact
for upload, not a replacement.

## Status on this branch

Everything above is fully committed — no stray uncommitted submodule state,
no untracked stubs:

- `submodules/diff-surfel-rasterization` is pinned to a commit that includes
  the β/Hermite forward+backward kernels (`5b50d96`) plus the
  `CLAMP_AWARE_ALPHA_GRAD`/`BETA_AWARE_CUTOFF` config.h toggles, both
  reverted to `0` (off, matching upstream/stock behaviour) on this branch —
  see [`SPLAT_ARTIFACT_FINDINGS.md`](SPLAT_ARTIFACT_FINDINGS.md) §4 and §8b.
- `submodules/simple-knn` is pinned normally (`f155ec0`); it can *look*
  dirty in `git status` because that repo's own build leaves untracked
  `build/`/`*.egg-info` litter inside itself, but the gitlink itself never
  moves.
- `compress_splat.py`, `web_viewer.py`, `run_colmap.py` and the rest of §4
  are tracked, ordinary files.

After pulling/checking out this branch, rebuild the rasterizer extension —
setuptools keys off `.cu` file timestamps and does not track header-only
changes like `config.h`, so a stale `pip install` can silently reuse old
objects:

```bash
rm -rf submodules/diff-surfel-rasterization/build
pip install --no-build-isolation -e submodules/diff-surfel-rasterization
```
