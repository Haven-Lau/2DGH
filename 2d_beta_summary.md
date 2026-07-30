# Summary of Today's Work & Development Journey

## 1. Overview of Key Accomplishments
1. **Generalized Exponential 2DGS with Learnable $\beta$**:
   - Integrated a per-Gaussian learnable parameter $\beta$ into the 2D Gaussian Splatting formulation ($\exp(-d^\beta)$).
   - Modified the custom C++/CUDA rasterizer (`diff-surfel-rasterization`) forward and backward kernels.
   - Updated `GaussianModel` to track, optimize, densify, prune, save, and load $\beta$ via PLY files.

2. **Custom Web Viewer & Real-Time Monitoring**:
   - Built a lightweight Python bridge (`web_viewer.py`) streaming MJPEG frames on port `5000` via socket communication (port `6009`).
   - Implemented Exponential Moving Average (EMA) **PSNR calculation** in `train.py` and displayed point counts, loss, and PSNR on the browser HUD overlay.
   - Persistent CSV logging of all training metrics over time (`viewer_metrics.csv`).

3. **15,000 Iteration Model Training**:
   - Successfully trained the `nerf_synthetic/chair` dataset for 15,000 iterations using the new $\beta$-enabled model.

4. **Ultra-Lean 2K 2-Loop Trajectory Video Renderer**:
   - Rendered 2000x2000 high-resolution videos over 720 frames.
   - Customized orbit path with 2 loops: Loop 1 (360° normal distance) $\rightarrow$ Loop 2 (360° with smooth 2x zoom-in).
   - Designed a zero-RAM streaming pipeline that saves rendered frames directly to JPEG on disk without memory leaks.

---

## 2. Terminal Commands Executed

### Model Training (15,000 Iterations)
```bash
wsl -d Ubuntu bash -i -c "conda activate 2dgs && cd /home/nero/code/real-ty/2DGS && python train.py -s /home/nero/code/real-ty/recordings/nerf_synthetic/chair -m output/chair_15k --iterations 15000"
```

### Real-Time Web Viewer Bridge
```bash
wsl -d Ubuntu bash -i -c "conda activate 2dgs && cd /home/nero/code/real-ty/2DGS && python web_viewer.py"
```

### High-Resolution 2K Video Rendering
```bash
wsl -d Ubuntu bash -i -c "conda activate 2dgs && cd /home/nero/code/real-ty/2DGS && python render.py -m output/chair_15k -s /home/nero/code/real-ty/recordings/nerf_synthetic/chair --render_path --skip_train --skip_test --skip_mesh"
```

---

## 3. Pain Points & Technical Challenges Solved

> [!WARNING]
> **Challenge 1: `IndexError` during Gaussian Densification & Pruning**
> - **Symptom**: `train.py` crashed when pruning points after learning rate steps.
> - **Root Cause**: `GaussianModel.prune_points()` did not include `self._beta` in the indexing replacement dictionary.
> - **Fix**: Added `self._beta` to `replace_tensor_to_optimizer` inside `scene/gaussian_model.py`.

> [!CAUTION]
> **Challenge 2: Severe RAM Ballooning & WSL Crashes during 2K Video Rendering**
> - **Symptom**: WSL crashed when generating 720 frames at 2000x2000 resolution.
> - **Root Cause**:
>   1. `generate_path()` performed `deepcopy()` on 720 camera objects, duplicating memory structures.
>   2. `GaussianExtractor.reconstruction()` accumulated 720 rendered 2000x2000 PyTorch tensors in RAM list (`self.rgbmaps`), requiring **~46 GB of RAM**.
> - **Fix**:
>   1. Refactored `render.py` to modify **1 camera object in-place**.
>   2. Streamed rendered frames **directly to disk as JPEG (`quality=95`)**.
>   3. Explicitly invoked `del` on PyTorch tensors and `torch.cuda.empty_cache()` every iteration, locking RAM usage under **100 MB**.

> [!NOTE]
> **Challenge 3: Browser Web Viewer Camera Drifting**
> - **Symptom**: The custom browser viewer drifted continuously even when the mouse was not being dragged.
> - **Root Cause**: Mouse events fired un-debounced `fetch` calls faster than HTTP responses returned, creating a backlog of outdated movements.
> - **Fix**: Refactored the JS client in `web_viewer.py` to accumulate deltas and use `requestAnimationFrame` to decouple event firing from HTTP request resolution.

> [!NOTE]
> **Challenge 4: PyTorch `RuntimeError` on Tensor Conversion**
> - **Symptom**: `RuntimeError: Can't call numpy() on Tensor that requires grad.`
> - **Fix**: Wrapped the streaming loop in `with torch.no_grad():` and explicitly called `.detach().cpu().numpy()`.

---

## 4. Generated Artifacts & Files

- **Final Trained PLY Model**: `output/chair_15k/point_cloud/iteration_15000/point_cloud.ply`
- **[2K 2-Loop Color Video](file://wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/output/chair_15k/traj/ours_15000/render_traj_2k_2loops_color.mp4)**
- **Metrics Log**: `viewer_metrics.csv`
- **Web Viewer Script**: `web_viewer.py`
