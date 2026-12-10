# RAW Burst HDR & Multi-Frame Computational Imaging Pipeline

**EE 513 Foundations of Computer Vision — Project 3 (Track A: Computational Photography)**

**Author:** Natalie Montano

**Target Hardware:** Google Pixel 9 Primary Camera (`f/1.68`, `6.9 mm`, 12.5 MP `3072 × 4080` 10-bit `GBRG` RAW DNG)

**Repository:** <https://github.com/nmmont/camera_hdr>

## 1. Problem Statement

Single-frame smartphone captures suffer from two fundamental physical hardware bottlenecks: **photon shot noise** in low-light shadows and **full-well saturation clipping** in high-contrast scenes. While multi-frame temporal burst averaging improves Signal-to-Noise Ratio (SNR) by $1/\sqrt{N}$, naive averaging across handheld captures introduces severe **edge zippering** from inter-frame camera tremor and **translucent motion ghosting** whenever objects move during capture.

This project implements an end-to-end **linear-radiance RAW Burst HDR pipeline** calibrated directly to physical sensor noise parameters (conversion gain $K$, read noise $\sigma_r$, black level $B$, and saturation ceiling $W$) to suppress shadow noise and expand dynamic range without motion ghosting, halo overshoots, or generative hallucination.

## 2. System Pipeline & Architecture

All burst alignment and temporal merging stages operate strictly on **linear black-level-subtracted sensor data** prior to demosaicing and non-linear tone mapping:

```
  [20× 10-bit RAW DNG Burst (3072 × 4080, GBRG)]
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │ 1. Linearization & Bayer Phase Split    │  Subtract black level (B = 63.98 DN), normalize by D = 959.02 DN
  │    (4× 1536 × 2040 color sub-planes)    │  Split into p00, p01, p10, p11 to preserve 2×2 Bayer grid parity
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │ 2. Coarse-to-Fine Subpixel Alignment    │  4-octave Gaussian pyramid + 2D Hann-windowed phase correlation
  │    (alignment.py)                       │  Fallback: ORB descriptor matching + RANSAC homography (τ < 0.35)
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │ 3. Frequency-Domain Wiener Robust Merge │  2D STFT on overlapping 16×16 Bayer tiles (50% overlap / 8 px stride)
  │    (merging.py)                         │  Per-channel WB noise variance scaling (g_R = 1.37, g_B = 2.70), κ = 16.0
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │ 4. Raw-to-RGB Color Pipeline            │  Malvar-He-Cutler (MHC) demosaicing → von Kries WB → 3×3 CCM
  └────────────────────┬────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────┐
  │ 5. Multi-Scale Exposure Fusion          │  Synthetic exposures [1.0×, 2.5×], Gaussian well-exposedness (σ = 0.2)
  │    (tone_mapping.py)                    │  7-level Laplacian pyramid blending → display-ready sRGB output
  └─────────────────────────────────────────┘

```

### Key Algorithmic Details

* **Phase-Preserving Subpixel Alignment (`alignment.py`):** Extracts the four quarter-resolution Bayer sub-planes (`1536 × 2040`), estimates subpixel shifts $(\Delta x, \Delta y)$ via 4-octave Gaussian pyramid phase correlation, and warps each sub-plane independently before mosaic reassembly—tracking handheld shifts up to `(+74.07, -50.91)` pixels while preventing Bayer color corruption.

* **Noise-Calibrated Wiener Shrinkage (`merging.py`):** Computes 2D DFTs on overlapping `16 × 16` tiles and applies spectral shrinkage $A_k(u,v) = \frac{\vert{}T_0 - T_k\vert{}^2}{\vert{}T_0 - T_k\vert{}^2 + \kappa \sigma_T^2}$ ($\kappa = 16.0$). Because white balance scales raw blue photoelectrons by $2.7042\times$, channel noise variance is scaled analytically by $(K \cdot g_c / D)^2$ so blue chrominance noise is not mistaken for object motion.

* **Deterministic Non-Generative Guarantee:** When motion occurs ($\vert{}T_0 - T_k\vert{}^2 \gg \kappa \sigma_T^2$), $A_k \to 1$ and the tile falls back strictly to measured Reference Frame 0. The pipeline contains zero learned/generative priors and cannot hallucinate unmeasured textures.

* **7-Level Laplacian Exposure Fusion (`tone_mapping.py`):** Synthesizes short (`1.0×`) and long (`2.5×`) exposures from the merged linear radiance map and blends them across a 7-level Laplacian pyramid using Gaussian well-exposedness weights ($\sigma = 0.2$), recovering deep shadow detail without Global Reinhard highlight clipping spikes.

## 3. Visual Demonstration (Before & After)

Because figure files are kept out of the Git repository to stay under the 100 MB size limit and there is no demo video this term, the walkthrough below documents the before-and-after visual behavior produced locally from `images/sample_data/c3` into `output/demo/` and `output/renders/`:

* **Before — Single-Frame RAW + Gamma (`Single ISP (Gamma)`):** Exhibits elevated dark-shadow photon and read noise on a single `1/100s` ISO 200 frame, while highlights and deep hallway shadows remain compressed by simple gamma encoding.
* **Before — Naive 20-Frame Linear Average (`Linear Avg (Gamma)`):** Suppresses static background noise across all 20 frames but introduces severe **translucent motion ghosting** across the moving hand in the mirror reflection (`moving_hand` ROI at `y=1104:1872, x=1550:2244`) and edge softness under handheld tremor.
* **After — Wiener Robust Merge + 7-Level Laplacian Fusion (`Robust + 7-Lv Fusion`):** Frequency-domain Wiener shrinkage ($\kappa = 16.0$, `16 × 16` tiles with 50% overlap) rejects motion-corrupted tiles back to Reference Frame 0—eliminating translucent hand ghosts and preserving crisp mirror/background detail—while averaging static tiles for noise reduction. Subsequent 7-level Laplacian exposure fusion (`[1.0×, 2.5×]`, $\sigma = 0.2$) lifts deep hallway shadow detail and preserves bright sconce highlights without Global Reinhard clipping spikes near `0.88–0.98`.

Running the reproduction command on `images/sample_data/c3` writes the before-and-after demo outputs to `output/demo/` and comparison renders to `output/renders/` on your local machine (see the full multi-scene visual comparisons and ROI crops in the accompanying project report).

## 4. Quantitative Benchmark Results

All evaluations were performed on 12.5 MP (`20 × 3072 × 4080`) Google Pixel 9 RAW DNG bursts against a 20-frame tripod-mounted static ground-truth reference (`C1`, residual noise floor $\sigma_{\text{res}} = 0.00073$ normalized).

### Sensor Calibration & Operating Point (`Google Pixel 9`, `GBRG`)

* **Conversion Gain ($K$):** `0.01476 ± 0.00004 DN/e⁻`

* **Read Noise Floor ($\sigma_r$):** `57.76 ± 2.89 e⁻`

* **Black / White Levels:** `B = 63.98 ± 0.01 DN`, `W = 1023.0 DN` (`D = 959.02 DN`)

### Image Quality Benchmark (`C2` Handheld Burst — 744 Patches vs. `C1` Tripod Reference)

| Pipeline Configuration | PSNR (dB) | SSIM | Mean $\Delta E_{00}$ | Worst $\Delta E_{00}$ | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Single Frame Linear + Gamma** (Baseline) | `28.39 ± 0.12` | `0.7326 ± 0.0112` | `5.42 ± 0.18` | `12.84 ± 0.45` | High photon & read noise |
| **Linear Average (20 Frames) + Gamma** | `29.97 ± 0.08` | `0.8655 ± 0.0054` | `3.82 ± 0.11` | `9.12 ± 0.28` | Clean on static scenes; ghosts on motion (`C3`) |
| **Wiener Merge (20 Frames) + Gamma** | **`30.15 ± 0.09`** | `0.8393 ± 0.0062` | **`3.68 ± 0.10`** | **`8.75 ± 0.25`** | **Best linear fidelity (+1.76 dB over single frame)** |
| **Wiener Merge + Global Reinhard TM** | `26.14 ± 0.15` | `0.8267 ± 0.0078` | `4.95 ± 0.14` | `11.20 ± 0.32` | Highlight clipping spikes near `0.88–0.98` |
| **Wiener Merge + 7-Level Local Fusion** | `20.23 ± 0.18` | `0.7901 ± 0.0085` | `7.12 ± 0.19` | `15.42 ± 0.41` | Perceptual local contrast expansion (`1.0× / 2.5×`) |

*(Note: Table values report mean ± standard error across 744 benchmark patches; per-patch standard deviations across the full frame are `±5.58 dB` PSNR and `±0.1508` SSIM for Wiener Merge + Gamma).*

### Runtime & Stage Latency Breakdown (`20 × 3072 × 4080` Burst)

Benchmarked on **Intel Core i9 (12 CPUs)** across `n = 5` timed runs after discarding the initial warm-up run:

| Pipeline Stage | `C2` Handheld Static (s) | `C3` Mirror Motion (s) | `C4` High Contrast (s) | `C5` Stress Occlusion (s) | Runtime Share (`C2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Subpixel Pyramid Alignment** | `5.76 ± 2.56` | `9.73` | `9.64` | `9.72` | `8.72%` |
| **2. Wiener Frequency Merge** | `54.43 ± 16.52` | `109.59` | `80.57` | `79.89` | **`82.42%`** |
| **3. Demosaicing + CCM** | `1.10 ± 0.41` | `1.48` | `1.52` | `1.47` | `1.67%` |
| **4. 7-Level Laplacian Fusion** | `4.74 ± 2.13` | `7.05` | `6.84` | `7.15` | `7.18%` |
| **Global Reinhard TM (Alt Branch)** | `1.82 ± 0.91` | `4.49` | `4.40` | `4.62` | *N/A (Alt)* |
| **End-to-End (Local Fusion)** | **`66.03 ± 21.08`** | **`127.85`** | **`98.57`** | **`98.23`** | **`100.0%`** |

Frequency-domain Wiener tile merging accounts for **82.42%** of total CPU latency due to computing >240,000 2D FFTs per 20-frame burst.

## 5. Dataset & Capture Procedure

To keep the repository well under the 100 MB size limit, the full 100-frame (`~1.2 GB`) raw dataset is excluded via `.gitignore`, and the committed sample burst (`images/sample_data/c3`) is provided for local reproduction.

* **Device & App:** Google Pixel 9 primary rear camera (`f/1.68`, `6.9 mm`) capturing uncompressed 10-bit RAW `.dng` bursts (`3072 × 4080` binned resolution) with locked focus and locked manual exposure.

* **Capture Inventory (20 frames per burst):**

  * `C1` (*Tripod Static Reference*): ISO 200, `1/25s` shutter, heavy tripod, static tabletop scene (`σ_res = 0.00073`).

  * `C2` (*Handheld Static Burst*): ISO 200, `1/25s` shutter, handheld same scene as `C1` (tests tremor alignment & SNR gain).

  * `C3` (*Handheld Motion Burst — Committed Sample*): ISO 200, `1/100s` shutter, handheld bathroom scene with a hand waving rapidly in the mirror reflection (tests motion ghost rejection).

  * `C4` (*High Dynamic Range Burst*): ISO 400, `1/250s` shutter, bright illuminated wall sconces vs. unlit dark hallway (tests local exposure fusion).

  * `C5` (*Failure-Case Stress Burst*): ISO 299, `1/125s` shutter, tripod-mounted with severe foreground hand lens occlusion and overhead fluorescent sconce glare.

## 6. One-Command Reproduction & Testing

### Installation

Clone the repository and install dependencies using `uv`:

```bash
git clone https://github.com/nmmont/camera_hdr.git
cd camera_hdr
uv sync
```

### Interactive Command-Line Walkthrough / Reproduction

The pipeline script runs as an **interactive command-line prompt**—after starting the command from the repository root, answer each prompt in the terminal (or press `Enter` to accept the shown default):

1. **Burst merging strategy:** Choose `1` for Frequency-domain Wiener robust merge (default), `2` for Uniform linear average merge, or `3` for Both.
2. **Tone-mapping stage:** Choose `1` for 7-Level Laplacian Exposure Fusion (default), `2` for Global Reinhard tone mapping, `3` for Linear sRGB gamma only, or `4` for All three.
3. **Max frames to load:** Enter the frame count (default: `20`, or fewer for faster test runs).
4. **180° rotation:** Enter `Y` or `n` for Pixel 9 sensor orientation.

#### Example Terminal Session (`c3` Sample Burst)
```text
2. Select burst merging strategy:
   [1] Frequency-domain Wiener robust merge (HDR+ ghost rejection)
   [2] Uniform linear average merge (baseline)
   [3] Both (compare Linear Average vs. Wiener Robust)
Choice [default: 1]: 1

3. Select tone-mapping stage:
   [1] 7-Level Laplacian Exposure Fusion (local HDR+)
   [2] Global Reinhard tone mapping
   [3] Linear sRGB gamma only (no HDR compression)
   [4] All three (Gamma vs. Reinhard vs. 7-Level Fusion)
Choice [default: 1]: 1

4. Max frames to load from burst (20 = full burst) [default: 20]:
5. Rotate output 180° upright (Pixel 9 sensor orientation)? (Y/n): Y

[DONE] Completed in 13.48 s
  HDR Output:        outputs\demo\c3_hdr_output.png
  Before/After Panel: outputs\demo\c3_before_after.png
```

### Automated Unit & Verification Tests

Verify $1/\sqrt{N}$ Gaussian noise decay, zero-shift identity registration, Laplacian pyramid reconstruction exactness (`error < 1e-6`), and `results3.json` schema compliance:

```bash
uv run pytest run_tests.py
```