import numpy as np
import cv2

def denoise_nlm(rgb: np.ndarray, h_param: float = 0.05, template_window_size: int = 7, search_window_size: int = 21) -> np.ndarray:
    rgb_uint8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    denoised_uint8 = cv2.fastNlMeansDenoisingColored(
        rgb_uint8, None, h_param * 255.0, h_param * 255.0, template_window_size, search_window_size
    )
    return denoised_uint8.astype(np.float32) / 255.0


def denoise_guided(rgb: np.ndarray, radius: int = 4, eps: float = 1e-4) -> np.ndarray:
    """Edge-preserving guided filter in native float32 linear space."""
    img = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    ksize = (2 * radius + 1, 2 * radius + 1)
    
    if img.ndim == 2:
        channels = [img]
    else:
        channels = [img[:, :, c] for c in range(img.shape[2])]

    out_channels = []
    for I in channels:
        mean_I = cv2.boxFilter(I, -1, ksize, borderType=cv2.BORDER_REPLICATE)
        mean_II = cv2.boxFilter(I * I, -1, ksize, borderType=cv2.BORDER_REPLICATE)
        var_I = mean_II - mean_I * mean_I

        a = var_I / (var_I + eps)
        b = mean_I - a * mean_I

        mean_a = cv2.boxFilter(a, -1, ksize, borderType=cv2.BORDER_REPLICATE)
        mean_b = cv2.boxFilter(b, -1, ksize, borderType=cv2.BORDER_REPLICATE)
        out_channels.append(mean_a * I + mean_b)

    out = np.dstack(out_channels) if img.ndim == 3 else out_channels[0]
    return np.clip(out, 0.0, 1.0)


def denoise_bilateral(rgb: np.ndarray, d: int = 5, sigma_color: float = 0.1, sigma_space: float = 5.0) -> np.ndarray:
    rgb_uint8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(rgb_uint8, d=d, sigmaColor=sigma_color * 255.0, sigmaSpace=sigma_space)
    return denoised.astype(np.float32) / 255.0


def align_bayer_burst(burst_stack) -> tuple[np.ndarray, dict]:
    """
    Aligns raw Bayer frames to frame 0 using Hann-windowed phase correlation on a green
    subplane, snapping shifts to EVEN integers so GBRG Bayer phase is preserved.
    """
    burst_stack = np.asarray(burst_stack, dtype=np.float32)
    n, h, w = burst_stack.shape
    ref_g = burst_stack[0, 0::2, 0::2]
    gh, gw = ref_g.shape
    hann = cv2.createHanningWindow((gw, gh), cv2.CV_32F)
    ref_win = ref_g * hann

    aligned = [burst_stack[0].copy()]
    raw_shifts = []
    even_shifts = []

    for i in range(1, n):
        mov_g = burst_stack[i, 0::2, 0::2]
        (dx_g, dy_g), _ = cv2.phaseCorrelate(ref_win, mov_g * hann)
        dx_full = 2.0 * dx_g
        dy_full = 2.0 * dy_g
        raw_shifts.append(float(np.hypot(dx_full, dy_full)))

        dx_even = int(round(dx_full / 2.0) * 2)
        dy_even = int(round(dy_full / 2.0) * 2)
        even_shifts.append(float(np.hypot(dx_even, dy_even)))

        M = np.array([[1.0, 0.0, float(dx_even)], [0.0, 1.0, float(dy_even)]], dtype=np.float32)
        warped = cv2.warpAffine(
            burst_stack[i], M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101
        )
        aligned.append(warped)

    aligned_stack = np.stack(aligned, axis=0)
    stats = {
        "n_frames": int(n),
        "median_subpixel_shift_px": float(np.median(raw_shifts)) if raw_shifts else 0.0,
        "max_subpixel_shift_px": float(np.max(raw_shifts)) if raw_shifts else 0.0,
        "median_applied_even_shift_px": float(np.median(even_shifts)) if even_shifts else 0.0,
    }
    return aligned_stack, stats


def build_burst_reference_and_noise_floor(
    aligned_stack: np.ndarray,
    black_level: float = 63.9841,
    white_level: float = 1023.0,
) -> tuple[np.ndarray, dict]:
    """
    Averages N aligned frames into a clean reference and computes single-frame vs.
    residual reference noise (STD and robust MAD / 0.6745) in both normalized and DN.
    """
    aligned_stack = np.asarray(aligned_stack, dtype=np.float32)
    n = aligned_stack.shape[0]
    span = white_level - black_level
    clean_bayer = np.mean(aligned_stack, axis=0).astype(np.float32)

    f0 = (aligned_stack[0, 0::2, 0::2].astype(np.float64) - black_level) / span
    f1 = (aligned_stack[1, 0::2, 0::2].astype(np.float64) - black_level) / span
    diff = (f0 - f1) / np.sqrt(2.0)

    sigma_std_norm = float(np.std(diff))
    mad = float(np.median(np.abs(diff - np.median(diff))))
    sigma_mad_norm = mad / 0.6745

    res_std_norm = sigma_std_norm / np.sqrt(n)
    res_mad_norm = sigma_mad_norm / np.sqrt(n)

    noise_stats = {
        "n_frames": int(n),
        "single_frame_std_norm": sigma_std_norm,
        "single_frame_mad_norm": sigma_mad_norm,
        "single_frame_std_dn": sigma_std_norm * span,
        "single_frame_mad_dn": sigma_mad_norm * span,
        "residual_std_norm": res_std_norm,
        "residual_mad_norm": res_mad_norm,
        "residual_std_dn": res_std_norm * span,
        "residual_mad_dn": res_mad_norm * span,
        "residual_uncertainty_dn": abs(res_std_norm - res_mad_norm) * span,
    }
    return clean_bayer, noise_stats
