# Changes in this fork

This branch (`2dgs_neg`) sits on top of upstream 2D Gaussian Splatting plus
community README additions (merge-base `335ad61`). Everything below is local
work, spanning three commits (`63cd8e1`, `2d6225c`, `8e50bdc`, 2026-07-28 to
2026-07-31) plus uncommitted work described at the end.

## 1. Learnable per-Gaussian shape exponent β (production feature)

Generalizes the fixed Gaussian kernel `exp(-d)` into a super/sub-Gaussian
kernel `exp(-d^β)` with a learnable exponent per primitive — β > 1 gives a
flatter, boxier top with a sharper edge falloff; β < 1 gives a sharper peak
with heavier tails; β = 2 is exactly the standard Gaussian. This is wired all
the way through the real training/rendering pipeline, not just prototyped:

- **CUDA rasterizer** (`submodules/diff-surfel-rasterization`): forward and
  backward kernels evaluate and backprop through β
  (`cuda_rasterizer/forward.cu:401` and friends: `alpha = opacity * exp(-0.5 *
  rho^(beta/2))`). **Currently uncommitted in the submodule** — see
  "Uncommitted / unfinished work" below.
- [`scene/gaussian_model.py`](scene/gaussian_model.py) — `_beta` added as a
  full optimizable parameter: init, densify/split/clone, prune, PLY save/load
  (with a backward-compatible default of `2.0` for PLYs with no `beta`
  column), optimizer param group.
- [`gaussian_renderer/__init__.py`](gaussian_renderer/__init__.py) — passes
  `betas=pc.get_beta` into the rasterizer call.
- [`arguments/__init__.py`](arguments/__init__.py) — `beta_lr` hyperparameter.
- Validated by training `nerf_synthetic/chair` for 15,000 iterations
  end-to-end (see [`2d_beta_summary.md`](2d_beta_summary.md)).
- Trained β is genuinely non-trivial on some runs (e.g.
  `output/hotdog_beta_0-04_0-25`: mean 3.19, range 1.10–11.47) but exactly
  `2.0` everywhere on others (`chair_15k`, `lego_2dgs_beta`) — those runs never
  actually pushed β away from standard Gaussian, so β rendering is a no-op on
  them.

## 2. Subtractive "negative Gaussian" splatting (2D research prototype)

A standalone, non-CUDA research track exploring **paired positive/negative
Gaussians** (`α = max(0, G+ − ΣG−)`) to carve sharp edges/holes without
needle-thin splats. Kept separate from the β work above — this branch
(`2dgs_neg`) never merged the subtractive work into the CUDA pipeline; it's
2D-only prototyping.

- [`subtractive_2d_prototype.py`](subtractive_2d_prototype.py) (1566 lines) —
  v1: G+ paired with K=4 subtractor slots, gradient-driven spawning, periodic
  pruning, live web dashboard on port 8080.
- [`subtractive_2d_v2.py`](subtractive_2d_v2.py) (1320 lines) — v2: **removed
  the subtractors** to isolate whether learnable β alone fixes real-photo
  fitting (subtraction destabilized alpha blending on photographic textures
  like `astronaut`/`coffee`/`camera`).
- Results in [`2dnegs_experiments.md`](2dnegs_experiments.md): +3.2 dB PSNR
  over standard 2DGS on synthetic shapes, plus a chronological log of
  "error structure tensor" spawning, aspect-ratio fixes, and a 50x speedup
  pass on the prototype's PyTorch loop.
- Planning docs: [`2dnegs.md`](2dnegs.md),
  [`2dnegs_implementation_plan.md`](2dnegs_implementation_plan.md),
  [`v2_summary.md`](v2_summary.md).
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
- `test_beta.py`, `verify_beta.py`, `test_contrast_edge_sharpening.py`,
  `test_scene_sharpen_loading.py`, `test_opts.py` — verification scripts for
  the β and sharpening features.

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

## Uncommitted / unfinished work

- The CUDA kernel changes that actually implement β
  (`cuda_rasterizer/backward.cu`, `forward.cu`, `rasterizer_impl.cu`, etc., ~430
  lines) live **uncommitted** inside the `diff-surfel-rasterization`
  submodule, plus an untracked `cuda_rasterizer/hermite.h` stub — neither is
  currently safe against a stray `git submodule` reset or a fresh clone.
- `submodules/simple-knn` is untracked/reinitialized locally, not pinned.
- `compress_splat.py` (this session's addition) is untracked in git.
