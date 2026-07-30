# 🚀 Subtractive 2DGS V2: Generalized 2DGS (Learnable Beta) Comprehensive Summary

This document provides a complete technical, mathematical, and operational summary of **Subtractive 2DGS V2** implemented in [`subtractive_2d_v2.py`](file:///wsl.localhost/Ubuntu/home/nero/code/real-ty/2DGS/subtractive_2d_v2.py).

---

## 📐 1. Motivation & Decoupling Rationale

In the initial prototype (`subtractive_2d_prototype.py`), positive Gaussians ($G_+$) were coupled with $K=4$ subtractor slots ($G_-$). While this carved sharp, razor-flat edges on simple vector shapes (circles, squares, holes, scenic vector art), it over-parameterized and destabilized alpha blending on complex real-world photographic textures (`astronaut`, `coffee`, `camera`).

### Key Innovation in V2:
Subtractor slots ($G_-$) were **completely removed** to isolate the **per-primitive learnable shape parameter $\beta_i$** (Generalized Exponential / Super-Gaussian density kernel). This allows us to strictly evaluate whether flexible kernel profile falloffs alone solve standard 2DGS photo-fitting limitations.

---

## 🧮 2. Core Mathematical Formulation

### Standard 2DGS Kernel ($\beta = 1.0$ Fixed):
Standard 2DGS evaluates density via an exponential squared-distance profile:
\[
d_i(\mathbf{p}) = o_i \cdot \exp\left(-\frac{1}{2} m_i(\mathbf{p})\right)
\]
Where $m_i(\mathbf{p}) = (\mathbf{p} - \mathbf{\mu}_i)^T \mathbf{\Sigma}_i^{-1} (\mathbf{p} - \mathbf{\mu}_i)$ is the 2D Mahalanobis distance.

### Generalized 2DGS Kernel (Learnable $\beta_i$):
Each primitive $i$ carries its own learnable shape exponent $\beta_i \in (0.2, \infty)$:
\[
d_i(\mathbf{p}) = o_i \cdot \exp\left(-\left(0.5 \cdot m_i(\mathbf{p})\right)^{\beta_i}\right)
\]

- **When $\beta_i = 1.0$**: Exactly standard 2DGS.
- **When $\beta_i > 1.0$**: Super-Gaussian profile (flatter top, boxy profile, sharp falloff at edges).
- **When $\beta_i < 1.0$**: Sub-Gaussian profile (spiky peaked center, heavy-tailed falloff).

### Parameterization & Smooth Initialization:
To enforce numerical stability and start identically to standard 2DGS at step 1:
\[
\beta_i = \text{Softplus}(\text{raw\_beta}_i) + 0.2
\]
Initial $\text{raw\_beta}_i$ is set to $\ln(\exp(0.8) - 1) \approx 0.2034$, ensuring $\beta_i = 1.0$ at initialization.

---

## 🛠️ 3. Key Architecture & Visualizer Upgrades

### A. Zero-Jank SPA Real-Time Dashboard
- **Background Image Preloading**: Replaced native page reloads with JavaScript `new Image()` preloading every 350ms, eliminating white flashes, page flickers, and scroll position loss.
- **Instant Pre-Rendered Placeholder**: `LATEST_VIS_IMAGE_JPEG` is initialized immediately upon module load with a styled JPEG ("🚀 Optimization Initializing..."). `/live_frame.jpg` returns `200 OK` on step 0, eliminating `404 Not Found` image errors.

### B. Network & Mobile Device Access
- **Automatic IP Discovery**: Detects host local network IP (`get_local_ip()`).
- **Multi-Device Live Stream**: Broadcasts on `0.0.0.0`, allowing phones, tablets, or laptops on the same Wi-Fi network to monitor live training at `http://<LOCAL_IP>:<PORT>`.

### C. Thread-Safe Matplotlib Rendering
- **Thread-Isolated Rendering**: Uses explicit Matplotlib figure instances (`FigureCanvasAgg`) to guarantee thread safety across PyTorch optimization and visualization worker threads.
- **Comprehensive Traceback Logging**: Worker thread exceptions print complete tracebacks (`traceback.print_exc()`), preventing silent worker thread crashes.

---

## ⚡ 4. Execution & Usage Guide

### Recommended Benchmark Command:
```bash
python subtractive_2d_v2.py --shape real_astronaut --iterations 2000 --resolution 256 --port 8080
```

### Supported Target Datasets (`--shape`):
- **Real Photographic Images**: `real_astronaut`, `real_coffee`, `real_camera`, `real_cat`, `real_rocket`, `real_coins` (loaded automatically via `skimage.data`).
- **Synthetic Geometric Targets**: `circle`, `square`, `thin_rectangle`, `l_shape`, `circle_hole`, `square_hole`, `thin_slits`, `star`, `overlapping_disks`, `layered_composition`, `color_grid`, `stained_glass`, `scenic`.

### Command Line Flags:
| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--shape` | `str` | `real_astronaut` | Target dataset shape or photographic image |
| `--iterations` | `int` | `2000` | Optimization steps |
| `--resolution` | `int` | `256` | Rendering resolution ($N \times N$) |
| `--max_primitives` | `int` | `300` | Maximum primitive capacity |
| `--init_primitives` | `int` | `30` | Initial active primitives |
| `--init_beta` | `float` | `1.0` | Initial $\beta$ value (1.0 = standard Gaussian) |
| `--lr_beta` | `float` | `0.012` | Learning rate for shape parameter $\beta_i$ |
| `--port` | `int` | `8080` | Visualization dashboard HTTP port |

---

## 📊 5. Output Artifacts & Metrics Tracked

### Metrics Computed:
1. **SSIM**: Structural Similarity Index.
2. **PSNR**: Peak Signal-to-Noise Ratio (dB).
3. **Active Primitive Counts**: Monitored per model.
4. **Learned $\beta$ Statistics**: Min, Mean, Max shape exponents.
5. **L1 Error Difference Map**: Visualizing pixel-level improvements (Blue = Generalized is better, Red = Standard is better).

### Output Directories:
- **Web Dashboard**: `http://localhost:8080` or `http://<LOCAL_IP>:8080`
- **Saved High-Res Artifacts**: `output_prototype_2d/v2_benchmark_<shape>_<timestamp>.jpg` and `output_prototype_2d/latest_v2_result.jpg`.
