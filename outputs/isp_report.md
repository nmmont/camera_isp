# Project 2 Computational ISP Evaluation Report

## 1. System Overview & Hardware Target
- **Camera Device**: Google Pixel 9
- **Project 1 Reference Repository**: https://github.com/nmmont/camera_characterization/

## 2. Part A: Demosaicing & Stage Ablation Summary
- **Demosaic Reference**: 2x2 block quarter resolution of the averaged burst, re-mosaicked
- **Bilinear Demosaic PSNR**: 46.31 ± 2.30 dB
- **MHC Demosaic PSNR**: 47.23 ± 2.73 dB
- **Bilinear SSIM**: 0.9832
- **MHC SSIM**: 0.9849

### Stage Ablations (PSNR Drop Costs)
1. **No Black Level**: Removed black level subtraction (63.98 DN pedestal left in) -> Cost: 20.65 dB
2. **No Lens Shading**: Removed per-channel flat-field vignetting correction -> Cost: 12.22 dB
3. **Post-Demosaic WB**: Moved white balance after MHC demosaicing -> Cost: 1.60 dB

## 3. Part B: Classical vs. Learned Denoising Benchmark
- **Denoise Reference**: mean of N aligned frames of a static scene
- **Classical Method (non-local means) PSNR**: 42.73 dB
- **Learned U-Net PSNR**: 41.40 dB
- **Perceptual Metric (LPIPS)**: Classical: 0.0884 | Learned: 0.1614

## 4. Part C: Deployment Latency & Object Detection
- **Export Format**: ONNX
- **PyTorch CPU Latency**: 31.68 ms
- **Detector Model**: torchvision fasterrcnn_resnet50_fpn
- **Detector IoU Agreement (My ISP vs. Phone JPEG)**: 0.5957
- **Detector IoU Agreement (Minimal Raw vs. Phone JPEG)**: 0.4505
