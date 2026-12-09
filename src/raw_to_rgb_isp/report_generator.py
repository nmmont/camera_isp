import os

def generate_markdown_report(results2: dict, output_path: str = 'outputs/isp_report.md'):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    report = f"""# Project 2 Computational ISP Evaluation Report

## 1. System Overview & Hardware Target
- **Camera Device**: {results2.get('camera', 'Google Pixel 9')}
- **Project 1 Reference Repository**: {results2.get('project1_repository_url', 'EE513-Project-1')}

## 2. Part A: Demosaicing & Stage Ablation Summary
- **Demosaic Reference**: {results2.get('demosaic_reference', '2x2 block quarter resolution of averaged burst')}
- **Bilinear Demosaic PSNR**: {results2.get('demosaic_psnr_bilinear_db', [0.0, 0.0])[0]:.2f} ± {results2.get('demosaic_psnr_bilinear_db', [0.0, 0.0])[1]:.2f} dB
- **MHC Demosaic PSNR**: {results2.get('demosaic_psnr_mhc_db', [0.0, 0.0])[0]:.2f} ± {results2.get('demosaic_psnr_mhc_db', [0.0, 0.0])[1]:.2f} dB
- **Bilinear SSIM**: {results2.get('demosaic_ssim_bilinear', [0.0, 0.0])[0]:.4f}
- **MHC SSIM**: {results2.get('demosaic_ssim_mhc', [0.0, 0.0])[0]:.4f}

### Stage Ablations (PSNR Drop Costs)
1. **{results2.get('ablation_stage_1_name', 'Black Level')}**: {results2.get('ablation_stage_1_change', '')} -> Cost: {results2.get('ablation_stage_1_psnr_cost_db', [0.0, 0.0])[0]:.2f} dB
2. **{results2.get('ablation_stage_2_name', 'White Balance Order')}**: {results2.get('ablation_stage_2_change', '')} -> Cost: {results2.get('ablation_stage_2_psnr_cost_db', [0.0, 0.0])[0]:.2f} dB
3. **{results2.get('ablation_stage_3_name', 'Lens Shading')}**: {results2.get('ablation_stage_3_change', '')} -> Cost: {results2.get('ablation_stage_3_psnr_cost_db', [0.0, 0.0])[0]:.2f} dB

## 3. Part B: Classical vs. Learned Denoising Benchmark
- **Denoise Reference**: {results2.get('denoise_reference', 'Mean of N aligned burst frames')}
- **Classical Method ({results2.get('denoise_classical_method', 'NLM')}) PSNR**: {results2.get('denoise_psnr_classical_db', [0.0, 0.0])[0]:.2f} dB
- **Learned U-Net PSNR**: {results2.get('denoise_psnr_learned_db', [0.0, 0.0])[0]:.2f} dB
- **Perceptual Metric ({results2.get('perceptual_metric_name', 'LPIPS')})**: Classical: {results2.get('perceptual_classical', [0.0, 0.0])[0]:.4f} | Learned: {results2.get('perceptual_learned', [0.0, 0.0])[0]:.4f}

## 4. Part C: Deployment Latency & Object Detection
- **Export Format**: {results2.get('export_format', 'ONNX')}
- **PyTorch CPU Latency**: {results2.get('latency_learned_stage_cpu_ms', [0.0, 0.0])[0]:.2f} ms
- **Detector Model**: {results2.get('detector_model', 'Faster R-CNN')}
- **Detector IoU Agreement (My ISP vs. Phone JPEG)**: {results2.get('detector_agreement_my_isp_vs_phone', [0.0, 0.0])[0]:.4f}
- **Detector IoU Agreement (Minimal Raw vs. Phone JPEG)**: {results2.get('detector_agreement_raw_minimal_vs_phone', [0.0, 0.0])[0]:.4f}
"""
    with open(output_path, 'w') as f:
        f.write(report)
    print(f"Generated Markdown report at {output_path}")
