import numpy as np
import cv2
import numpy as np
from scipy.ndimage import sobel



XYZ_D50_TO_LINEAR_SRGB = np.array([
    [ 3.1338561, -1.6168667, -0.4906146],
    [-0.9787684,  1.9161415,  0.0334540],
    [ 0.0719453, -0.2289914,  1.4052427],
], dtype=np.float32)

def apply_ccm(
    rgb: np.ndarray,
    ccm_3x3: list | np.ndarray,
    ccm_outputs_xyz: bool = True,
    exposure_scale: float = 0.45,
) -> np.ndarray:
    """
    Applies calibrated 3x3 CCM from Project 1, converts D50 XYZ -> Linear sRGB (D65),
    applies exposure scale, and clips output to [0.0, 1.0].
    """
    M = np.array(ccm_3x3, dtype=np.float32)
    if ccm_outputs_xyz:
        M = XYZ_D50_TO_LINEAR_SRGB @ M

    shaped = rgb.reshape(-1, 3)
    corrected = (shaped @ M.T) * float(exposure_scale)
    return np.clip(corrected.reshape(rgb.shape), 0.0, 1.0)

def apply_srgb_tone_curve(rgb: np.ndarray) -> np.ndarray:
    """Applies official IEC 61966-2-1 sRGB electro-optical transfer function (EOTF)."""
    img = np.clip(rgb, 0.0, 1.0)
    low_mask = img <= 0.0031308
    out = np.empty_like(img)
    out[low_mask] = 12.92 * img[low_mask]
    out[~low_mask] = 1.055 * (img[~low_mask] ** (1.0 / 2.4)) - 0.055
    return np.clip(out, 0.0, 1.0)

def apply_unsharp_mask(rgb: np.ndarray, sigma: float = 1.0, amount: float = 0.5) -> np.ndarray:
    """Applies Gaussian high-pass sharpening to luminance channel (or RGB) safely."""
    rgb_clamped = np.clip(rgb, 0.0, 1.0)
    blurred = cv2.GaussianBlur(rgb_clamped, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = rgb_clamped + amount * (rgb_clamped - blurred)
    return np.clip(sharpened, 0.0, 1.0)


def report_isp_stage_stats(pre_ccm, post_ccm, toned, sharpened, roi_y, roi_x):
    # Extract the same 200x200 ROI for local sharpening & noise analysis
    t_crop = toned[roi_y, roi_x]
    s_crop = sharpened[roi_y, roi_x]
    delta = s_crop - t_crop
    abs_delta = np.abs(delta)

    # Helper for perceived luminance (Rec. 709 weights)
    def luma(img):
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    # Gradient magnitude (acutance proxy) on the ROI
    def mean_gradient(img):
        lum = luma(img)
        gx = sobel(lum, axis=1)
        gy = sobel(lum, axis=0)
        return np.mean(np.hypot(gx, gy))

    print("=== FULL-FRAME COLOR & TONE STATISTICS ===")
    for name, arr in [("Pre-CCM (Linear)", pre_ccm), ("Post-CCM (Linear)", post_ccm), ("Toned (sRGB)", toned), ("Sharpened (sRGB)", sharpened)]:
        y = luma(arr)
        low_clip = np.mean(arr <= 0.0) * 100
        high_clip = np.mean(arr >= 1.0) * 100
        print(f"{name:<18} | Mean Luma: {y.mean():.4f} | p1–p99: [{np.percentile(y, 1):.4f}, {np.percentile(y, 99):.4f}] | Clip (0/1): {low_clip:.3f}% / {high_clip:.3f}%")

    print("\n=== 200x200 ROI SHARPENING & ACUTANCE STATISTICS ===")
    grad_before = mean_gradient(t_crop)
    grad_after = mean_gradient(s_crop)
    grad_gain = ((grad_after - grad_before) / grad_before) * 100

    # Estimate flat-region noise via pixels with tiny gradient (bottom 20% of edge energy)
    lum_t = luma(t_crop)
    edge_map = np.hypot(sobel(lum_t, axis=1), sobel(lum_t, axis=0))
    flat_mask = edge_map < np.percentile(edge_map, 20)
    flat_std_before = np.std(lum_t[flat_mask])
    flat_std_after = np.std(luma(s_crop)[flat_mask])

    print(f"High-Pass |Delta| Mean : {abs_delta.mean():.5f}")
    print(f"High-Pass |Delta| p99  : {np.percentile(abs_delta, 99):.5f}")
    print(f"High-Pass |Delta| Max  : {abs_delta.max():.5f}")
    print(f"Mean Edge Gradient     : {grad_before:.5f} -> {grad_after:.5f} ({grad_gain:+.2f}%)")
    print(f"Flat-Region Noise Std  : {flat_std_before:.5f} -> {flat_std_after:.5f} ({((flat_std_after - flat_std_before) / flat_std_before) * 100:+.2f}%)")


