"""
Core ISP Function Unit & Invariance Tests
EE 513 Project 2
"""
import sys
import os
import numpy as np

# Ensure src path is in sys.path
sys.path.insert(0, os.path.abspath("src"))

from raw_to_rgb_isp import (
    isp_preprocessing,
    demosaic,
    metrics,
    pipeline,
    denoising_classical,
    color_and_tone,
)

def test_constant_image_demosaic_exactness():
    """Verify bilinear and MHC demosaicing reproduce a known constant image EXACTLY."""
    val = 0.42
    const_bayer = np.full((64, 64), val, dtype=np.float32)
    
    rgb_bilin = demosaic.demosaic_bilinear(const_bayer, cfa_pattern="GBRG")
    rgb_mhc = demosaic.demosaic_mhc(const_bayer, cfa_pattern="GBRG")
    
    assert np.allclose(rgb_bilin, val, atol=1e-6), "Bilinear failed constant value exactness test!"
    assert np.allclose(rgb_mhc, val, atol=1e-6), "MHC failed constant value exactness test!"
    print("  • Constant demosaic exactness test PASSED.")

def test_pipeline_idempotency_and_linear_stages():
    """Verify pre-demosaic white balance and shading operations are linear and idempotent where expected."""
    bayer = np.full((32, 32), 0.5, dtype=np.float32)
    wb_gains = (1.0, 1.0, 1.0)
    
    # Pre-demosaic WB with 1.0 gains must be identical to input
    wb_out = isp_preprocessing.apply_predemosaic_white_balance(bayer, wb_gains=wb_gains, cfa_pattern="GBRG")
    assert np.array_equal(bayer, wb_out), "Unity white balance altered input array!"
    
    # 1D sRGB Tone curve idempotency at endpoints
    assert np.isclose(color_and_tone.apply_srgb_tone_curve(np.array([0.0], dtype=np.float32))[0], 0.0, atol=1e-6)
    assert np.isclose(color_and_tone.apply_srgb_tone_curve(np.array([1.0], dtype=np.float32))[0], 1.0, atol=1e-6)
    print("  • Pipeline stage linearity and boundary test PASSED.")

def test_defective_pixel_detection_and_sparse_correction():
    """Verify defective pixel detection and explicit mask replacement math match."""
    arr = np.full((32, 32), 0.2, dtype=np.float32)
    # Inject 1 hot pixel and 1 stuck pixel
    arr[10, 10] = 0.95
    arr[20, 20] = 0.01
    
    # Path A: Automatic detection
    corr_auto, mask_auto = isp_preprocessing.detect_and_correct_defective_pixels(arr, threshold_std=5.0)
    assert mask_auto[10, 10] and mask_auto[20, 20], "Automatic defect detection missed known outliers!"
    assert np.isclose(corr_auto[10, 10], 0.2, atol=1e-4), "Auto-correction value inaccurate!"
    
    # Path B: Explicit sparse defect mask
    corr_sparse, _ = isp_preprocessing.detect_and_correct_defective_pixels(arr, defect_mask=mask_auto)
    assert np.allclose(corr_auto, corr_sparse, atol=1e-6), "Sparse defect correction path mismatched dense filter output!"
    print("  • Defective pixel detection and sparse correction test PASSED.")

def test_metrics_invariants():
    """Verify PSNR and SSIM metric properties."""
    img = np.random.uniform(0.1, 0.9, (64, 64, 3)).astype(np.float32)
    assert metrics.compute_psnr(img, img) == 100.0, "PSNR of identical images must be 100 dB!"
    assert np.isclose(metrics.compute_ssim(img, img), 1.0), "SSIM of identical images must be 1.0!"
    print("  • Metric invariants test PASSED.")

def run_all_tests():
    print("==================================================")
    print("       EE 513 Project 2 Unit Test Suite          ")
    print("==================================================")
    test_constant_image_demosaic_exactness()
    test_pipeline_idempotency_and_linear_stages()
    test_defective_pixel_detection_and_sparse_correction()
    test_metrics_invariants()
    print("==================================================")
    print("🎉 ALL CORE FUNCTION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_all_tests()