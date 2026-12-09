import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as skimage_ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

_lpips_model = None


def compute_psnr(
    img_test: np.ndarray, img_ref: np.ndarray, crop_border: int = 4, data_range: float = 1.0
) -> float:
    """Computes Peak Signal-to-Noise Ratio (PSNR) with customizable data_range."""
    if crop_border > 0 and img_test.shape[0] > 2 * crop_border and img_test.shape[1] > 2 * crop_border:
        test = img_test[crop_border:-crop_border, crop_border:-crop_border]
        ref = img_ref[crop_border:-crop_border, crop_border:-crop_border]
    else:
        test, ref = img_test, img_ref

    mse = float(np.mean((test.astype(np.float64) - ref.astype(np.float64)) ** 2))
    if mse == 0.0:
        return 100.0
    return float(10.0 * np.log10((float(data_range) ** 2) / mse))


def compute_ssim(
    img_test: np.ndarray, img_ref: np.ndarray, crop_border: int = 4, data_range: float = 1.0
) -> float:
    """Computes Structural Similarity Index (SSIM)."""
    if crop_border > 0 and img_test.shape[0] > 2 * crop_border and img_test.shape[1] > 2 * crop_border:
        test = img_test[crop_border:-crop_border, crop_border:-crop_border]
        ref = img_ref[crop_border:-crop_border, crop_border:-crop_border]
    else:
        test, ref = img_test, img_ref
    return float(skimage_ssim(test, ref, data_range=data_range, channel_axis=-1))


def compute_lpips(img_test: np.ndarray, img_ref: np.ndarray, apply_srgb_gamma: bool = True) -> float:
    """
    Computes AlexNet LPIPS perceptual distance.
    FIX: Evaluates in sRGB gamma-encoded space matching AlexNet training distribution.
    """
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        _lpips_model.eval()

    t_arr = np.clip(img_test.astype(np.float32), 0.0, 1.0)
    r_arr = np.clip(img_ref.astype(np.float32), 0.0, 1.0)

    if apply_srgb_gamma:
        # Standard IEC 61966-2-1 sRGB gamma curve
        t_arr = np.where(t_arr <= 0.0031308, 12.92 * t_arr, 1.055 * (t_arr ** (1.0 / 2.4)) - 0.055)
        r_arr = np.where(r_arr <= 0.0031308, 12.92 * r_arr, 1.055 * (r_arr ** (1.0 / 2.4)) - 0.055)
        t_arr = np.clip(t_arr, 0.0, 1.0)
        r_arr = np.clip(r_arr, 0.0, 1.0)

    t_test = torch.from_numpy(t_arr.transpose(2, 0, 1)).unsqueeze(0).float()
    t_ref = torch.from_numpy(r_arr.transpose(2, 0, 1)).unsqueeze(0).float()

    with torch.no_grad():
        return float(_lpips_model(t_test, t_ref).item())


def evaluate_denoiser_suite(
    noisy_crops: list, classical_crops: list, learned_crops: list, gt_crops: list
) -> dict:
    """Computes [mean, std] summary metrics across crops/frames."""
    stats = {
        k: []
        for k in [
            "psnr_noisy", "psnr_classical", "psnr_learned",
            "ssim_noisy", "ssim_classical", "ssim_learned",
            "lpips_noisy", "lpips_classical", "lpips_learned",
        ]
    }
    for n_im, c_im, l_im, g_im in zip(noisy_crops, classical_crops, learned_crops, gt_crops):
        stats["psnr_noisy"].append(compute_psnr(n_im, g_im, data_range=1.0))
        stats["psnr_classical"].append(compute_psnr(c_im, g_im, data_range=1.0))
        stats["psnr_learned"].append(compute_psnr(l_im, g_im, data_range=1.0))

        stats["ssim_noisy"].append(compute_ssim(n_im, g_im, data_range=1.0))
        stats["ssim_classical"].append(compute_ssim(c_im, g_im, data_range=1.0))
        stats["ssim_learned"].append(compute_ssim(l_im, g_im, data_range=1.0))

        stats["lpips_noisy"].append(compute_lpips(n_im, g_im, apply_srgb_gamma=True))
        stats["lpips_classical"].append(compute_lpips(c_im, g_im, apply_srgb_gamma=True))
        stats["lpips_learned"].append(compute_lpips(l_im, g_im, apply_srgb_gamma=True))

    summary = {}
    for k, vals in stats.items():
        arr = np.array(vals, dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        summary[k] = [float(np.mean(arr)), std]
    return summary

def run_stability_and_failure_diagnostics(
    predict_fn,
    clean_crop: np.ndarray,
    full_clean_rgb: np.ndarray,
    add_noise_fn,
    crop_size: int = 128,
    seed: int = 123,
) -> dict:
    """
    Ports HW7 Q12-Q14 to RGB:
      1. Spatial spread across 8 random crops vs. 5 noise draws on 1 fixed crop.
      2. Mismatched high noise level (ISO 8x).
      3. Spatially correlated noise (Gaussian blur sigma=1.0 px on noise).
    """
    rng = np.random.default_rng(seed)
    h, w, _ = full_clean_rgb.shape

    # 1. 8 spatial crops
    spatial_psnrs = []
    for _ in range(8):
        y = int(rng.integers(0, h - crop_size + 1))
        x = int(rng.integers(0, w - crop_size + 1))
        c_gt = full_clean_rgb[y : y + crop_size, x : x + crop_size]
        c_in = add_noise_fn(c_gt, iso_multiplier=2.0, seed=int(rng.integers(0, 1e6)))
        c_out = predict_fn(c_in)
        spatial_psnrs.append(compute_psnr(c_out, c_gt))

    # 2. 5 noise draws on 1 fixed crop
    fixed_psnrs = []
    for i in range(5):
        f_in = add_noise_fn(clean_crop, iso_multiplier=2.0, seed=seed + i)
        f_out = predict_fn(f_in)
        fixed_psnrs.append(compute_psnr(f_out, clean_crop))

    # 3. Mismatched high noise (8x ISO)
    mismatch_in = add_noise_fn(clean_crop, iso_multiplier=8.0, seed=seed + 50)
    mismatch_out = predict_fn(mismatch_in)

    # 4. Spatially correlated noise (simulates demosaic noise correlation)
    raw_n = rng.normal(0.0, 0.05, clean_crop.shape).astype(np.float32)
    corr_n = cv2.GaussianBlur(raw_n, (0, 0), sigmaX=1.0, sigmaY=1.0)
    corr_n = corr_n * (0.05 / max(float(np.std(corr_n)), 1e-6))
    corr_in = np.clip(clean_crop + corr_n, 0.0, 1.0).astype(np.float32)
    corr_out = predict_fn(corr_in)

    return {
        "spatial_8_crops_psnr": [float(np.mean(spatial_psnrs)), float(np.std(spatial_psnrs, ddof=1))],
        "fixed_5_draws_psnr": [float(np.mean(fixed_psnrs)), float(np.std(fixed_psnrs, ddof=1))],
        "mismatch_noise_in_psnr": compute_psnr(mismatch_in, clean_crop),
        "mismatch_noise_out_psnr": compute_psnr(mismatch_out, clean_crop),
        "correlated_noise_in_psnr": compute_psnr(corr_in, clean_crop),
        "correlated_noise_out_psnr": compute_psnr(corr_out, clean_crop),
        "crops": {
            "clean": clean_crop,
            "mismatch_in": mismatch_in,
            "mismatch_out": mismatch_out,
            "correlated_in": corr_in,
            "correlated_out": corr_out,
        },
    }

