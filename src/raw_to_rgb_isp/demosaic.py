import os
import glob
import numpy as np
import rawpy
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from raw_to_rgb_isp import isp_preprocessing

def align_bayer_burst_even(burst_stack: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Aligns burst frames to frame 0 using even-pixel shifts to preserve GBRG CFA phase."""
    stack = np.asarray(burst_stack, dtype=np.float32)
    n, h, w = stack.shape
    if n <= 1:
        return stack

    ref_g = stack[0, 0::2, 0::2]
    gh, gw = ref_g.shape
    hann = cv2.createHanningWindow((gw, gh), cv2.CV_32F)
    ref_win = ref_g * hann

    aligned = [stack[0].copy()]
    for i in range(1, n):
        mov_g = stack[i, 0::2, 0::2]
        (dx_g, dy_g), _ = cv2.phaseCorrelate(ref_win, mov_g * hann)
        dx_even = int(round((2.0 * dx_g) / 2.0) * 2)
        dy_even = int(round((2.0 * dy_g) / 2.0) * 2)

        mat = np.array(
            [[1.0, 0.0, float(dx_even)], [0.0, 1.0, float(dy_even)]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            stack[i],
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        aligned.append(warped)

    return np.stack(aligned, axis=0)

def demosaic_bilinear(bayer: np.ndarray, cfa_pattern: str = "GBRG") -> np.ndarray:
    """
    Bilinear demosaicing using normalized 2D spatial convolution filters with boundary mask normalization.
    """
    rows, cols = bayer.shape
    pattern = cfa_pattern.upper()

    r_plane = np.zeros((rows, cols), dtype=np.float32)
    r_mask = np.zeros((rows, cols), dtype=np.float32)
    g_plane = np.zeros((rows, cols), dtype=np.float32)
    g_mask = np.zeros((rows, cols), dtype=np.float32)
    b_plane = np.zeros((rows, cols), dtype=np.float32)
    b_mask = np.zeros((rows, cols), dtype=np.float32)

    if pattern == "GBRG":
        g_plane[0::2, 0::2] = bayer[0::2, 0::2]; g_mask[0::2, 0::2] = 1.0
        b_plane[0::2, 1::2] = bayer[0::2, 1::2]; b_mask[0::2, 1::2] = 1.0
        r_plane[1::2, 0::2] = bayer[1::2, 0::2]; r_mask[1::2, 0::2] = 1.0
        g_plane[1::2, 1::2] = bayer[1::2, 1::2]; g_mask[1::2, 1::2] = 1.0
    elif pattern == "RGGB":
        r_plane[0::2, 0::2] = bayer[0::2, 0::2]; r_mask[0::2, 0::2] = 1.0
        g_plane[0::2, 1::2] = bayer[0::2, 1::2]; g_mask[0::2, 1::2] = 1.0
        g_plane[1::2, 0::2] = bayer[1::2, 0::2]; g_mask[1::2, 0::2] = 1.0
        b_plane[1::2, 1::2] = bayer[1::2, 1::2]; b_mask[1::2, 1::2] = 1.0

    kernel_full = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]], dtype=np.float32) / 4.0
    kernel_cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32) / 4.0

    channels = [
        ("R", r_plane, r_mask, kernel_full),
        ("G", g_plane, g_mask, kernel_cross),
        ("B", b_plane, b_mask, kernel_full),
    ]

    res = {}
    for name, plane, mask, kernel in channels:
        num = cv2.filter2D(plane, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        den = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        res[name] = num / np.maximum(den, 1e-9)

    if pattern == "GBRG":
        res["G"][0::2, 0::2] = bayer[0::2, 0::2]
        res["B"][0::2, 1::2] = bayer[0::2, 1::2]
        res["R"][1::2, 0::2] = bayer[1::2, 0::2]
        res["G"][1::2, 1::2] = bayer[1::2, 1::2]
    elif pattern == "RGGB":
        res["R"][0::2, 0::2] = bayer[0::2, 0::2]
        res["G"][0::2, 1::2] = bayer[0::2, 1::2]
        res["G"][1::2, 0::2] = bayer[1::2, 0::2]
        res["B"][1::2, 1::2] = bayer[1::2, 1::2]

    return np.clip(np.dstack([res["R"], res["G"], res["B"]]), 0.0, 1.0)


def demosaic_mhc(bayer: np.ndarray, cfa_pattern: str = "GBRG") -> np.ndarray:
    """
    Malvar, He, and Cutler (MHC) gradient-corrected linear demosaicing from homework_code.txt.
    """
    rendered_image = demosaic_bilinear(bayer, cfa_pattern)
    pattern = cfa_pattern.upper()

    f_green = np.array([
        [0,  0, -1,  0,  0],
        [0,  0,  2,  0,  0],
        [-1, 2,  4,  2, -1],
        [0,  0,  2,  0,  0],
        [0,  0, -1,  0,  0]
    ], dtype=np.float32) / 8.0

    f_red_h = np.array([
        [0,  0, 0.5,  0, 0],
        [0, -1,   0, -1, 0],
        [-1, 4,   5,  4, -1],
        [0, -1,   0, -1, 0],
        [0,  0, 0.5,  0, 0]
    ], dtype=np.float32) / 8.0

    f_red_v = np.array([
        [0,    0, -1, 0,    0],
        [0,   -1,  4, -1,   0],
        [0.5,  0,  5, 0,  0.5],
        [0,   -1,  4, -1,   0],
        [0,    0, -1, 0,    0]
    ], dtype=np.float32) / 8.0

    f_diagonal = np.array([
        [0,  0, -3, 0,  0],
        [0,  4,  0, 4,  0],
        [-3, 0, 12, 0, -3],
        [0,  4,  0, 4,  0],
        [0,  0, -3, 0,  0]
    ], dtype=np.float32) / 16.0

    green_filtered = cv2.filter2D(bayer, -1, f_green,    borderType=cv2.BORDER_REPLICATE)
    red_h_filtered = cv2.filter2D(bayer, -1, f_red_h,    borderType=cv2.BORDER_REPLICATE)
    red_v_filtered = cv2.filter2D(bayer, -1, f_red_v,    borderType=cv2.BORDER_REPLICATE)
    diag_filtered  = cv2.filter2D(bayer, -1, f_diagonal, borderType=cv2.BORDER_REPLICATE)

    if pattern == "RGGB":
        rendered_image[0::2, 0::2, 1] = green_filtered[0::2, 0::2]
        rendered_image[1::2, 1::2, 1] = green_filtered[1::2, 1::2]

        rendered_image[0::2, 1::2, 0] = red_h_filtered[0::2, 1::2]
        rendered_image[1::2, 0::2, 0] = red_v_filtered[1::2, 0::2]
        rendered_image[0::2, 1::2, 2] = red_v_filtered[0::2, 1::2]
        rendered_image[1::2, 0::2, 2] = red_h_filtered[1::2, 0::2]

        rendered_image[1::2, 1::2, 0] = diag_filtered[1::2, 1::2]
        rendered_image[0::2, 0::2, 2] = diag_filtered[0::2, 0::2]
    elif pattern == "GBRG":
        rendered_image[1::2, 0::2, 1] = green_filtered[1::2, 0::2]
        rendered_image[0::2, 1::2, 1] = green_filtered[0::2, 1::2]

        rendered_image[0::2, 0::2, 0] = red_v_filtered[0::2, 0::2]
        rendered_image[0::2, 0::2, 2] = red_h_filtered[0::2, 0::2]

        rendered_image[1::2, 1::2, 0] = red_h_filtered[1::2, 1::2]
        rendered_image[1::2, 1::2, 2] = red_v_filtered[1::2, 1::2]

        rendered_image[0::2, 1::2, 0] = diag_filtered[0::2, 1::2]
        rendered_image[1::2, 0::2, 2] = diag_filtered[1::2, 0::2]

    return np.clip(rendered_image, 0.0, 1.0)

def load_burst_bayer_stack(burst_dir: str) -> list[np.ndarray]:
    """Loads all raw DNG Bayer arrays from a static burst directory without case-insensitive duplicates."""
    all_paths = (
        glob.glob(os.path.join(burst_dir, "*.dng"))
        + glob.glob(os.path.join(burst_dir, "*.DNG"))
    )
    # Deduplicate on case-insensitive filesystems (e.g., Windows)
    unique_paths = sorted({os.path.abspath(p).lower(): p for p in all_paths}.values())
    if not unique_paths:
        raise FileNotFoundError(f"No .dng files found in {burst_dir}")

    stack = []
    for p in unique_paths:
        with rawpy.imread(p) as raw:
            stack.append(raw.raw_image_visible.astype(np.float32))
    return stack


def align_and_check_bayer_burst(
    burst_stack: np.ndarray | list[np.ndarray],
    apply_alignment: bool = True,
    max_allowed_shift_px: float = 2.0,
    label: str | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Measures frame-to-frame shift via Hann-windowed Phase Correlation and
    OpenCV ECC (MOTION_TRANSLATION) on the top-left Bayer sub-plane,
    optionally aligns using CFA-preserving even-pixel shifts, and flags motion.
    """
    burst_arr = np.asarray(burst_stack, dtype=np.float32)
    if burst_arr.ndim != 3:
        raise ValueError(f"Expected 3D burst stack (N, H, W), got shape {burst_arr.shape}")

    n, h, w = burst_arr.shape
    ref_sub = burst_arr[0, 0::2, 0::2]
    ref_norm = (ref_sub - ref_sub.mean()) / (ref_sub.std() + 1e-6)
    sh, sw = ref_sub.shape
    hann = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
    ref_win = ref_norm * hann

    pc_shifts = []
    ecc_shifts = []
    aligned_frames = [burst_arr[0]]


    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)

    for i in range(1, n):
        mov_sub = burst_arr[i, 0::2, 0::2]
        mov_norm = (mov_sub - mov_sub.mean()) / (mov_sub.std() + 1e-6)

        # 1. Phase Correlation shift (scaled x2 back to full-res Bayer pixels)
        (dx_sub, dy_sub), _ = cv2.phaseCorrelate(ref_win, mov_norm * hann)
        dx_pc, dy_pc = dx_sub * 2.0, dy_sub * 2.0
        pc_shifts.append(float(np.hypot(dx_pc, dy_pc)))

        # 2. ECC Translational Displacement (initialized with phase correlation)
        warp_mat = np.array([[1.0, 0.0, dx_sub], [0.0, 1.0, dy_sub]], dtype=np.float32)

        try:
            _, warp_mat = cv2.findTransformECC(
                ref_norm, mov_norm, warp_mat, cv2.MOTION_TRANSLATION, criteria
            )
            dx_ecc = float(warp_mat[0, 2] * 2.0)
            dy_ecc = float(warp_mat[1, 2] * 2.0)
        except cv2.error:
            dx_ecc, dy_ecc = dx_pc, dy_pc
        ecc_shifts.append(float(np.hypot(dx_ecc, dy_ecc)))

        # 3. CFA-safe alignment (even integer shift keeps GBRG/RGGB phase intact)
        if apply_alignment:
            sx = int(2 * round(dx_ecc / 2.0))
            sy = int(2 * round(dy_ecc / 2.0))
            shifted = np.roll(burst_arr[i], shift=(sy, sx), axis=(0, 1))
            aligned_frames.append(shifted)
        else:
            aligned_frames.append(burst_arr[i])

    stats = {
        "pc_median_px": float(np.median(pc_shifts)),
        "pc_max_px": float(np.max(pc_shifts)),
        "ecc_median_px": float(np.median(ecc_shifts)),
        "ecc_max_px": float(np.max(ecc_shifts)),
    }

    prefix = label if label else "Burst Check"
    print(
        f"[{prefix}] PhaseCorr -> median: {stats['pc_median_px']:.4f} px, "
        f"max: {stats['pc_max_px']:.4f} px | "
        f"ECC -> median: {stats['ecc_median_px']:.4f} px, "
        f"max: {stats['ecc_max_px']:.4f} px"
    )
    if stats["ecc_max_px"] > max_allowed_shift_px:
        print(f"WARNING: Max ECC displacement ({stats['ecc_max_px']:.2f} px) exceeds {max_allowed_shift_px} px!")

    return np.stack(aligned_frames, axis=0), stats


def build_burst_averaged_remosaic_reference(
    burst_bayer_list: list[np.ndarray],
    black_level: float = 63.9841,
    white_level: float = 1023.0,
    defect_mask=None,
    shading_map: np.ndarray = None,
    wb_gains: tuple = (1.3718, 1.0, 2.7042),
    cfa_pattern: str = "GBRG",
    label: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1. Averages N static raw frames to reduce noise by sqrt(N).
    2. Applies black-level normalization, defect correction, per-channel lens shading, and pre-demosaic WB.
    3. Collapses each 2x2 Bayer block into true un-interpolated quarter-res RGB ground truth.
    4. Re-mosaics that quarter-res RGB back into a 2D Bayer grid for demosaic benchmarking.
    """

    arr_stack = np.asarray(burst_bayer_list, dtype=np.float32)
    if arr_stack.size == 0 or arr_stack.ndim < 2:
        raise ValueError("Empty burst list provided.")

    aligned_stack, _ = align_and_check_bayer_burst(burst_bayer_list, apply_alignment=True, label=label)
    avg_bayer = np.mean(aligned_stack, axis=0).astype(np.float32)
    span = max(float(white_level) - float(black_level), 1e-5)
    norm = np.clip((avg_bayer - float(black_level)) / span, 0.0, 1.0)
    norm_corr, _ = isp_preprocessing.detect_and_correct_defective_pixels(norm, defect_mask=defect_mask)
    norm_shaded = norm_corr * np.asarray(shading_map, dtype=np.float32) if shading_map is not None else norm_corr


    pattern = cfa_pattern.strip().upper()
    r_gain, g_gain, b_gain = (float(g) for g in wb_gains)
    wb = norm_shaded.copy()
    if pattern == "GBRG":
        wb[0::2, 0::2] *= g_gain
        wb[0::2, 1::2] *= b_gain
        wb[1::2, 0::2] *= r_gain
        wb[1::2, 1::2] *= g_gain
    elif pattern == "RGGB":
        wb[0::2, 0::2] *= r_gain
        wb[0::2, 1::2] *= g_gain
        wb[1::2, 0::2] *= g_gain
        wb[1::2, 1::2] *= b_gain
    else:
        raise ValueError(f"Unsupported CFA pattern: {cfa_pattern}")

    wb = np.clip(wb, 0.0, 1.0)

    h4 = (wb.shape[0] // 4) * 4
    w4 = (wb.shape[1] // 4) * 4
    b = wb[:h4, :w4]

    if pattern == "GBRG":
        g1, b_ch = b[0::2, 0::2], b[0::2, 1::2]
        r_ch, g2 = b[1::2, 0::2], b[1::2, 1::2]
    elif pattern == "RGGB":
        r_ch, g1 = b[0::2, 0::2], b[0::2, 1::2]
        g2, b_ch = b[1::2, 0::2], b[1::2, 1::2]

    gt_rgb = np.dstack([r_ch, 0.5 * (g1 + g2), b_ch]).astype(np.float32)

    qh, qw, _ = gt_rgb.shape
    remosaic_bayer = np.zeros((qh, qw), dtype=np.float32)
    if pattern == "GBRG":
        remosaic_bayer[0::2, 0::2] = gt_rgb[0::2, 0::2, 1]
        remosaic_bayer[0::2, 1::2] = gt_rgb[0::2, 1::2, 2]
        remosaic_bayer[1::2, 0::2] = gt_rgb[1::2, 0::2, 0]
        remosaic_bayer[1::2, 1::2] = gt_rgb[1::2, 1::2, 1]
    elif pattern == "RGGB":
        remosaic_bayer[0::2, 0::2] = gt_rgb[0::2, 0::2, 0]
        remosaic_bayer[0::2, 1::2] = gt_rgb[0::2, 1::2, 1]
        remosaic_bayer[1::2, 0::2] = gt_rgb[1::2, 0::2, 1]
        remosaic_bayer[1::2, 1::2] = gt_rgb[1::2, 1::2, 2]

    return gt_rgb, remosaic_bayer


def evaluate_demosaic_methods_on_bursts(
    burst_dirs: dict[str, str],
    black_level: float = 63.9841,
    white_level: float = 1023.0,
    defect_mask=None,
    shading_map: np.ndarray = None,
    wb_gains: tuple = (1.3718, 1.0, 2.7042),
    cfa_pattern: str = "GBRG",
    border_crop: int = 4,
) -> dict:
    """
    Runs Bilinear vs. MHC demosaicing across all burst folders (e.g. low_iso, mid_iso, high_iso)
    and returns per-burst metrics plus pooled [mean, std] pairs for results2.json.
    """
    per_burst = {}
    bilin_psnrs, bilin_ssims = [], []
    mhc_psnrs, mhc_ssims = [], []

    for label, b_dir in burst_dirs.items():
        if not os.path.exists(b_dir):
            print(f"[SKIP] Burst directory not found: {b_dir}")
            continue

        
        stack = load_burst_bayer_stack(b_dir)

        gt_rgb, remosaic_bayer = build_burst_averaged_remosaic_reference(
            burst_bayer_list=stack,
            black_level=black_level,
            white_level=white_level,
            defect_mask=defect_mask,
            shading_map=shading_map,
            wb_gains=wb_gains,
            cfa_pattern=cfa_pattern,
            label=label,
        )

        pred_bilin = demosaic_bilinear(remosaic_bayer, cfa_pattern=cfa_pattern)
        pred_mhc = demosaic_mhc(remosaic_bayer, cfa_pattern=cfa_pattern)

        sl = slice(border_crop, -border_crop)
        gt_eval = gt_rgb[sl, sl]
        bilin_eval = pred_bilin[sl, sl]
        mhc_eval = pred_mhc[sl, sl]

        psnr_b = float(peak_signal_noise_ratio(gt_eval, bilin_eval, data_range=1.0))
        ssim_b = float(structural_similarity(gt_eval, bilin_eval, channel_axis=-1, data_range=1.0))

        psnr_m = float(peak_signal_noise_ratio(gt_eval, mhc_eval, data_range=1.0))
        ssim_m = float(structural_similarity(gt_eval, mhc_eval, channel_axis=-1, data_range=1.0))

        bilin_psnrs.append(psnr_b)
        bilin_ssims.append(ssim_b)
        mhc_psnrs.append(psnr_m)
        mhc_ssims.append(ssim_m)

        per_burst[label] = {
            "n_frames": len(stack),
            "bilinear_psnr_db": psnr_b,
            "bilinear_ssim": ssim_b,
            "mhc_psnr_db": psnr_m,
            "mhc_ssim": ssim_m,
            "psnr_gain_db": psnr_m - psnr_b,
        }

    def _mean_std(vals: list[float]) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr)) if len(arr) > 0 else float("nan")
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return [round(mean, 4), round(std, 4)]

    return {
        "per_burst": per_burst,
        "bilinear_psnr_db": _mean_std(bilin_psnrs),
        "bilinear_ssim": _mean_std(bilin_ssims),
        "mhc_psnr_db": _mean_std(mhc_psnrs),
        "mhc_ssim": _mean_std(mhc_ssims),
        "psnr_gain_db": _mean_std([m - b for m, b in zip(mhc_psnrs, bilin_psnrs)]),
    }