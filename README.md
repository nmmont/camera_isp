# Raw-to-RGB Image Signal Processor (ISP) & Evaluation Framework

This repository contains a modular, from-scratch **Raw-to-RGB Image Signal Processor (ISP)** and evaluation framework calibrated for the **Google Pixel 9** primary camera sensor. The pipeline transforms uncalibrated, noisy 10-bit Bayer mosaic DNG captures into display-referred sRGB photographs and feature-preserved inputs for downstream computer vision models.

---

## 1. Problem Statement

Consumer digital cameras convert physical photons into digital numbers via an Image Signal Processor (ISP). Designing an open-source, mathematically rigorous ISP requires solving several fundamental imaging problems:

1. **Hardware Calibration & Physics**: Sensor raw readings carry dark pedestal offsets, vignetting attenuation, non-uniform pixel defects, and non-unit channel sensitivities that must be corrected in linear light.
2. **Color Reconstruction & Demosaicing**: Single-channel Bayer mosaic readings (50% G, 25% R, 25% B) must be interpolated into 3-channel RGB without introducing edge zippering or false-color chromatic fringing.
3. **Sensor Noise Modeling & Denoising**: Poisson photon shot noise and electronic read noise severely degrade low-light scenes. We compare classical spatial patch methods (**Non-Local Means**) against a learned **3-layer Residual Convolutional Neural Network (U-Net)** trained on a calibrated sensor noise model.
4. **Deployment Efficiency**: Profiling execution bottlenecks on full-resolution ($4080 \times 3072$ px) frames and exporting neural denoisers to **ONNX Runtime** format.
5. **Human vs. Machine Vision Trade-offs**: Quantifying how display-referred stages (sRGB gamma tone mapping, sharpening) affect deep object detectors (`torchvision` Faster R-CNN) compared to minimal linear raw representations.

---

## 2. Hardware Calibration Profile (Google Pixel 9)

Every stage of the restoration chain is anchored by physical sensor constants calibrated during Project 1:

| Parameter | Calibrated Value | Physical Description |
| :--- | :--- | :--- |
| **Black Level Pedestal ($B$)** | $63.98 \pm 0.01$ DN | Sensor dark voltage offset (10-bit scale: $0–1023$ DN) |
| **White Saturation Ceiling ($W$)** | $1023.0$ DN | Usable linear dynamic range ceiling ($959.02$ DN) |
| **Conversion Gain ($K$)** | $0.014762 \pm 0.000037$ DN/e⁻ | Electron-to-DN scaling factor ($67.74$ e⁻/DN) |
| **Read Noise Floor ($\sigma_r$)** | $57.76 \pm 2.89$ e⁻ ($0.853$ DN) | ADC / electronic readout Gaussian noise floor |
| **CFA Pattern** | `GBRG` Bayer Mosaic | $2 \times 2$ Color Filter Array layout |
| **White Balance Gains ($g_R, g_G, g_B$)** | $(1.3718, 1.0000, 2.7042)$ | Calibrated von Kries channel neutralizer gains |
| **Color Correction Matrix ($\mathbf{M}_{\text{CCM}}$)** | $\begin{bmatrix} 1.1323 & 0.6410 & 0.3815 \\ -0.1091 & 2.3368 & 0.0538 \\ -0.0606 & -1.9705 & 3.8475 \end{bmatrix}$ | Least-squares fit mapping camera RGB to XYZ D50 & sRGB D65 |

---

## 3. Image Capture & Data Collection Methodology

All dataset captures were acquired on a rigid tripod mount using a Google Pixel 9 primary camera under controlled indoor lighting:

* **Multi-Exposure Dark Frames**: Sequence of zero-exposure and long-exposure ($1/1000\text{s}$ to $16\text{s}$) dark captures used to isolate stuck/dead pixels and measure thermal dark current slope ($0.000010\text{ DN/s/px}$).
* **Flat-Field Calibration Captures**: Uniform light box captures at base ISO used to compute per-Bayer-channel ($R, G_1, G_2, B$) 2D vignetting gain maps.
* **Multi-Frame Bursts**:
  * 20-frame static bursts at **Low ISO (22)**, **Mid ISO (200)**, and **High ISO (800)**. Subpixel-aligned via Phase Correlation and averaged to suppress shot/read noise by $\sqrt{20} \approx 4.47\times$ (residual reference noise floor: $1.17 \pm 0.25$ DN).
  * **Mid-ISO Exposure Ladder**: Shutter speed sweep ($1/30\text{s}, 1/60\text{s}, 1/100\text{s}, 1/200\text{s}, 1/300\text{s}$) containing 20 DNGs each for exposure-dependent demosaicing evaluation.
  * **Detail Scene Burst**: 20 DNGs of 1 high-detail scene at base ISO 22 and mid-exposure, used for demosaicing zippering analysis and stage ablation experiments.
* **Clean Training Set**: 10 diverse base-ISO clean photographs (unclipped, $<0.5\%$ saturation) used to sample $1,500$ patches ($128 \times 128$) for synthetic Poisson-Gaussian noise injection.
* **Object Detection Scenes**: 13 paired DNG RAW + stock Phone JPEG captures of indoor desktop scenes containing COCO object classes.

---

## 4. Pipeline Architecture (9-Stage Sequential Execution)

```
[Raw Bayer DNG]
       │
       ▼
 1. Black Level Subtraction (B = 63.98 DN) & Normalization [0.0, 1.0]
       │
       ▼
 2. Defective & Hot Pixel Correction (3x3 Per-Channel Median Filter)
       │
       ▼
 3. Per-Channel Lens Shading Correction (R, G1, G2, B Flat Gains)
       │
       ▼
 4. Pre-Demosaic White Balance (g_R, g_G, g_B von Kries Diagonal Scaling)
       │
       ▼
 5. Demosaicing (Bilinear vs. Malvar-He-Cutler Gradient Correction)
       │
       ▼
 6. Linear Space Denoising (Classical NLM vs. Compact Residual U-Net)
       │
       ▼
 7. Color Correction Matrix (3x3 Camera RGB -> XYZ D50 -> sRGB D65)
       │
       ▼
 8. sRGB Piecewise Tone Curve Mapping (IEC 61966-2-1 Gamma)
       │
       ▼
 9. Unsharp Masking Sharpening (Gaussian High-Pass Filter in sRGB)
       │
       ▼
[Display-Ready sRGB Image / Object Detector Input]
```

---

## 5. Quantitative Results Summary

### 5.1 Demosaicing Performance (Re-Mosaicked Burst Ground Truth)
Evaluated against a $2 \times 2$ block quarter-resolution re-mosaicked 20-frame burst reference (eliminating single-frame noise bias):

| Method | PSNR (dB) | SSIM | PSNR Gain vs. Bilinear |
| :--- | :---: | :---: | :---: |
| **Bilinear Interpolation** | $46.31 \pm 2.30\text{ dB}$ | $0.9832 \pm 0.0084$ | Baseline |
| **Malvar-He-Cutler (MHC)** | $\mathbf{47.23 \pm 2.73\text{ dB}}$ | $\mathbf{0.9849 \pm 0.0093}$ | $\mathbf{+0.92\text{ dB}}$ |

### 5.2 Pipeline Stage Ablation & Order Sensitivity
Quantifying the mathematical cost of removing or reordering individual ISP stages against the full baseline pipeline:

| Experiment | Description | Output PSNR | PSNR Cost ($\Delta\text{PSNR}$) | Color Error ($\Delta E_{00}$) |
| :--- | :--- | :---: | :---: | :---: |
| **Full Baseline ISP** | Complete 9-stage pipeline | $30.72\text{ dB}$ | $0.00\text{ dB}$ | $4.99$ |
| **No Black Level Subtraction** | Pedestal ($63.98\text{ DN}$) left in raw data | $10.07\text{ dB}$ | **$-20.65 \pm 0.03\text{ dB}$** | $+32.52$ |
| **No Lens Shading Correction** | Omitted flat-field vignetting gains | $18.50\text{ dB}$ | **$-12.22 \pm 0.03\text{ dB}$** | $+9.63$ |
| **Post-Demosaic White Balance** | Moved WB after MHC color interpolation | $29.12\text{ dB}$ | **$-1.60 \pm 0.03\text{ dB}$** | $+0.69$ |

### 5.3 Denoising Benchmark (ISO 800 Held-Out Real Burst)
Evaluated on 4 held-out real ISO 800 burst frames against a 20-frame averaged ground truth reference:

| Method | PSNR (dB) | SSIM | LPIPS Distance (Lower = Better) |
| :--- | :---: | :---: | :---: |
| **Noisy Single Frame (ISO 800)** | $39.35 \pm 0.05\text{ dB}$ | $0.9412 \pm 0.0012$ | $0.2115 \pm 0.0082$ |
| **Classical Non-Local Means (NLM)** | $\mathbf{42.73 \pm 0.20\text{ dB}}$ | $\mathbf{0.9789 \pm 0.0004}$ | $\mathbf{0.0884 \pm 0.0005}$ |
| **Learned Compact Residual U-Net** | $41.40 \pm 0.06\text{ dB}$ | $0.9479 \pm 0.0005$ | $0.1614 \pm 0.0051$ |

### 5.4 Deployment Latency Profiling
Benchmark results on CPU (Intel/AMD Host System):

| Scope / Stage | Image Size | Execution Latency | Fraction of Runtime |
| :--- | :---: | :---: | :---: |
| **ONNX Learned Stage** | $512 \times 512\text{ px}$ tile | $31.68 \pm 2.46\text{ ms}$ | — |
| **Full ISP Pipeline** | $4080 \times 3072\text{ px}$ Full Res | $\mathbf{8424.17 \pm 4287.41\text{ ms}}$ | $\mathbf{100.00\%}$ |
| **Slowest Stage (Denoising)** | $4080 \times 3072\text{ px}$ Full Res | $4354.12\text{ ms}$ | $\mathbf{51.69 \pm 17.59\%}$ |

### 5.5 Downstream Object Detection (Faster R-CNN, Confidence Threshold = 0.5)
Evaluating 13 test scenes on `torchvision fasterrcnn_resnet50_fpn`:

| Pipeline Variant | Total Detections | Mean Confidence | $F_1$ Agreement vs. Phone JPEG |
| :--- | :---: | :---: | :---: |
| **Phone JPEG Reference** | $53$ | $0.736 \pm 0.021$ | Baseline ($1.000$) |
| **My Full Custom ISP** | $40$ | $0.756 \pm 0.026$ | $\mathbf{0.5957 \pm 0.0952}$ ($59.6\%$) |
| **Minimal Linear RAW** | $32$ | $\mathbf{0.771 \pm 0.026}$ | $0.4505 \pm 0.0933$ ($45.1\%$) |

---

## 6. Reproduction Guide (`run_isp`)

### 6.1 Environment Setup with `uv`

Clone the repository and sync the virtual environment using [`uv`](https://github.com/astral-sh/uv):

```bash
# Clone the repository
git clone <YOUR_REPOSITORY_URL>
cd camera_isp

# Sync dependencies with uv
uv sync

# Install package in editable mode so src/ imports resolve without setting PYTHONPATH
uv pip install -e .
```

### 6.2 Executing the Full Pipeline Benchmark

Run the full end-to-end ISP processing, training, evaluation, ONNX export, and object detector suite:

```bash
# Run the complete ISP execution pipeline
uv run --group learning python -m raw_to_rgb_isp.main
```

### 6.3 Generating Figures

To regenerate all evaluation figures and export the markdown report:

```bash
# Run report generator
uv run python -m raw_to_rgb_isp.report_generator
```
And run all of isp_pipeline_walkthrough.ipynb for the plots/charts.

### 6.4 Runnable ISP

To generate an output png from this ISP. Locate the capture in image/sample/ to test that this runs.

```bash
# Run the ISP pipeline
uv run python -m raw_to_rgb_isp.run_isp
```

---

## 7. Core Function Unit & System Test Suite (`run_tests.py`)

The repository includes a self-contained unit test suite in `src/raw_to_rgb_isp/run_tests.py` that validates core numerical invariants, demosaicing precision, pipeline boundary conditions, and metric guarantees.

### 7.1 Executing the Test Suite

Run the test suite directly with Python or `uv`:

```bash
# Run unit test suite directly
python -m raw_to_rgb_isp.run_tests

# Or via uv
uv run python -m raw_to_rgb_isp.run_tests
```

---

## 8. Repository Structure (`project_2_folder_structure`)

```
camera_isp/
├── images/
│   ├── burst/                      # Fixed camera scene bursts
│   │   ├── high_iso/               # 20 DNGs of 1 scene at high ISO (ISO 800, 1/100s)
│   │   ├── low_iso/                # 20 DNGs of 1 scene at low ISO (ISO 87, 1/15s)
│   │   ├── mid_iso/                # 20 DNGs of 1 scene at middle ISO (ISO 350, 1/60s)
│   │   └── mid_iso_ladder/         # Mid ISO exposure ladder sweep (ISO 350)
│   │        ├── 1_30/              # 20 DNGs (1/30s)
│   │        ├── 1_60/              # 20 DNGs (1/60s)
│   │        ├── 1_100/             # 20 DNGs (1/100s)
│   │        ├── 1_200/             # 20 DNGs (1/200s)
│   │        └── 1_300/             # 20 DNGs (1/300s)
│   ├── detail/                     # 20 DNGs of 1 high-detail scene at base ISO 22 (1/2s)
│   ├── dark_frames/                # 30 DNGs (ISO 22, Exposure: ['1/1005s', '1/10s', '1/39695s', '1/501s', '16.0s', '2.0s'], from Project 1)
│   ├── flat_fields/                # 2 DNGs (ISO 22, 1s, from Project 1)
│   ├── train_clean/                # 10 clean training DNGs (ISO 22, various exposures)
│   └── objects/                    # 13 DNGs and 13 JPEGs of objects
├── models/
│   ├── denoiser_best.pt            # Trained PyTorch model weights
│   └── denoiser.onnx               # Exported ONNX artifact for Part C inference
├── outputs/
│   ├── results2.json               # Final metrics conforming strictly to results2.template.json
│   ├── isp_report.md               # Auto-generated quantitative summary
│   └── figures/                    # Saved full-res image crops, ablation comparisons, & latency/detector charts
├── src/
│   └── raw_to_rgb_isp/
│       ├── __init__.py             # Package exports for the ISP toolkit
│       ├── main.py                 # CLI entrypoint: Part A (ISP + ablations), Part B (eval), Part C (ONNX + detector), & results2.json export
│       ├── utils.py                # Reused DNG metadata/EXIF parser, Project 1 results.json loader, & results2.json exporter
│       ├── isp_preprocessing.py    # Black level subtraction, saturation clipping, dark-frame hot/stuck pixel map, shading, & pre-demosaic WB
│       ├── demosaic.py             # From-scratch Bilinear and Malvar-He-Cutler (MHC) demosaicing, & 2x2 burst-averaged re-mosaic GT builder
│       ├── denoising_classical.py  # Edge-aware classical denoisers (NLM, Guided, Bilateral) & burst-averaging reference builder
│       ├── color_and_tone.py      # CCM application (from Project 1), tone curve mapping, & unsharp masking
│       ├── pipeline.py            # Configurable stage-chaining orchestrator (supports normal, minimal raw, and stage-ablation runs)
│       ├── noise_dataset.py       # Synthetic Poisson-Gaussian noise injector & PyTorch Dataset/DataLoader
│       ├── denoiser_net.py        # Compact U-Net PyTorch model architecture, training loop, and checkpoint utilities
│       ├── denoise_eval.py        # PSNR evaluating demosaic
│       ├── deployment.py          # PyTorch-to-ONNX exporter, onnxruntime wrapper, & CPU/GPU latency benchmarker
│       ├── detector_eval.py       # Pretrained object detector wrapper (Faster R-CNN), IoU + class matching, & 3-way pipeline comparison
│       ├── metrics.py             # PSNR, SSIM, LPIPS perceptual metric, & residual burst noise estimation
│       ├── plots.py               # Side-by-side crops, latency charts, & detector comparison plots
│       ├── run_tests.py           # Run tests for core functions
│       └── report_generator.py    # Automated Markdown summary report compiler from results2.json
├── data/
│   └── camera_characterization.json          # Calibrated Project 1 constants
├── config.yaml                     # Configuration & paths to Project 1 results.json, captures, & hyperparameters
├── isp_pipeline_walkthrough.ipynb  # Interactive notebook for visual inspection of crops, training diagnostics, & stage comparisons
└── README.md                       # Problem statement, method overview, results table, & reproduction instructions
```

